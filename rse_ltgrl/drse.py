"""Directional relational-state evolution and propagation."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoding import CalendarEncoder, HistoricalEncoder
from .ltgta import LTGTA
from .tase import TASE

class DirectionalRelationalState(nn.Module):
    """Infer directional association weights and continuous persistence."""

    def __init__(self, channels: int, relation_dim: int=32, num_regimes: int=8, transition_gate_bias: float=-2.0, duration_enabled: bool=True):
        super().__init__()
        if relation_dim < 1 or num_regimes < 2:
            raise ValueError('relation_dim must be positive and num_regimes must be >= 2')
        self.relation_dim = relation_dim
        self.num_regimes = num_regimes
        self.duration_enabled = bool(duration_enabled)
        self.relation_projection = nn.Conv2d(channels, relation_dim, kernel_size=1)
        self.out_prototypes = nn.Parameter(torch.empty(num_regimes, relation_dim))
        self.in_prototypes = nn.Parameter(torch.empty(num_regimes, relation_dim))
        nn.init.xavier_uniform_(self.out_prototypes)
        nn.init.xavier_uniform_(self.in_prototypes)
        gate_input_dim = 2 * relation_dim + num_regimes + 1
        self.transition_gate = nn.Sequential(nn.Linear(gate_input_dim, relation_dim), nn.ReLU(), nn.Linear(relation_dim, 1))
        nn.init.constant_(self.transition_gate[-1].bias, transition_gate_bias)

    def _membership(self, node_state, prototypes):
        node_state = F.normalize(node_state, p=2, dim=-1, eps=1e-08)
        prototypes = F.normalize(prototypes, p=2, dim=-1, eps=1e-08)
        logits = torch.einsum('bnd,kd->bnk', node_state, prototypes)
        return torch.softmax(logits * math.sqrt(self.relation_dim), dim=-1)

    def forward(self, history):
        z_seq = self.relation_projection(history).permute(0, 3, 2, 1)
        (batch_size, steps, nodes, _) = z_seq.shape
        if steps < 1:
            raise ValueError('At least one historical step is required')
        z_prev = z_seq[:, 0]
        p_out = self._membership(z_prev, self.out_prototypes)
        p_in = self._membership(z_prev, self.in_prototypes)
        transition_states = []
        duration_states = []
        duration = z_seq.new_ones(batch_size, nodes, 1)
        for step in range(1, steps):
            z_now = z_seq[:, step]
            delta_z = z_now - z_prev
            p_prev = 0.5 * (p_out + p_in)
            if self.duration_enabled:
                duration_input = torch.log1p(duration) / math.log1p(float(steps))
            else:
                duration_input = z_now.new_zeros(batch_size, nodes, 1)
            gate_input = torch.cat([F.layer_norm(z_now, (self.relation_dim,)), F.layer_norm(delta_z, (self.relation_dim,)), p_prev, duration_input], dim=-1)
            transition = torch.sigmoid(self.transition_gate(gate_input))
            candidate_out = self._membership(z_now, self.out_prototypes)
            candidate_in = self._membership(z_now, self.in_prototypes)
            p_out = (1.0 - transition) * p_out + transition * candidate_out
            p_in = (1.0 - transition) * p_in + transition * candidate_in
            next_duration = (duration + 1.0).clamp_max(float(steps))
            duration = (1.0 - transition) * next_duration + transition
            transition_states.append(transition.squeeze(-1))
            duration_states.append(duration.squeeze(-1))
            z_prev = z_now
        if transition_states:
            transition_sequence = torch.stack(transition_states, dim=-1)
        else:
            transition_sequence = z_seq.new_empty(batch_size, nodes, 0)
        if self.duration_enabled and duration_states:
            duration_sequence = torch.stack(duration_states, dim=-1)
        elif self.duration_enabled:
            duration_sequence = z_seq.new_empty(batch_size, nodes, 0)
        else:
            duration_sequence = None
        if duration_sequence is None or duration_sequence.size(-1) == 0:
            final_duration = z_seq.new_zeros(batch_size, nodes, 1)
        else:
            final_duration = duration_sequence[..., -1:].contiguous()
        return (p_out, p_in, transition_sequence, duration_sequence, final_duration)

class RelationalPropagation(nn.Module):
    """Compute P_out B_r P_in^T V without materializing an N x N graph."""

    def __init__(self, num_regimes: int, num_nodes: int):
        super().__init__()
        initial = torch.eye(num_regimes) / float(num_nodes)
        self.relation_interaction = nn.Parameter(initial)

    def forward(self, value, p_out, p_in):
        latent = torch.einsum('bnk,bcnt->bkct', p_in, value)
        latent = torch.einsum('kl,blct->bkct', self.relation_interaction, latent)
        return torch.einsum('bnk,bkct->bcnt', p_out, latent)

class HorizonCorrection(nn.Module):
    """Predict a guarded relation residual for every node and horizon."""

    def __init__(self, channels: int, relation_dim: int, output_len: int, horizon_dim: int=16, gate_bias: float=-2.0, dropout: float=0.1):
        super().__init__()
        if horizon_dim < 1:
            raise ValueError('horizon_dim must be positive')
        self.output_len = output_len
        self.horizon_dim = horizon_dim
        self.gate_relation_projection = nn.Conv2d(channels, relation_dim, kernel_size=1)
        self.horizon_embedding = nn.Embedding(output_len, horizon_dim)
        nn.init.xavier_uniform_(self.horizon_embedding.weight)
        self.horizon_gate = nn.Sequential(nn.Linear(relation_dim + 1 + horizon_dim, relation_dim), nn.ReLU(), nn.Linear(relation_dim, 1))
        nn.init.constant_(self.horizon_gate[-1].bias, gate_bias)
        self.residual_head = nn.Sequential(nn.Conv2d(channels, channels, kernel_size=1), nn.ReLU(), nn.Dropout(dropout), nn.Conv2d(channels, output_len, kernel_size=1))
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def forward(self, relation_feature, final_duration, history_steps: int):
        (batch_size, _, nodes, _) = relation_feature.shape
        relation_context = self.gate_relation_projection(relation_feature)
        relation_context = relation_context.squeeze(-1).transpose(1, 2)
        duration_context = torch.log1p(final_duration) / math.log1p(float(history_steps))
        horizon_ids = torch.arange(self.output_len, device=relation_feature.device)
        horizon_context = self.horizon_embedding(horizon_ids)
        horizon_context = horizon_context.view(1, 1, self.output_len, self.horizon_dim)
        horizon_context = horizon_context.expand(batch_size, nodes, -1, -1)
        node_context = relation_context.unsqueeze(2).expand(-1, -1, self.output_len, -1)
        duration_context = duration_context.unsqueeze(2).expand(-1, -1, self.output_len, -1)
        gate_input = torch.cat([node_context, duration_context, horizon_context], dim=-1)
        horizon_gate = torch.sigmoid(self.horizon_gate(gate_input)).squeeze(-1)
        residual = self.residual_head(relation_feature)
        correction = horizon_gate.permute(0, 2, 1).unsqueeze(-1) * residual
        return (correction, residual, horizon_gate)

class RelationalForecastPath(nn.Module):
    """Directional relational state and horizon-conditioned correction."""
    supports_relation_aux = True
    transition_mode = 'duration_aware_late_correction'

    def __init__(self, device, input_dim=3, channels=64, num_nodes=170, input_len=12, output_len=12, dropout=0.1, num_regimes=8, relation_dim=32, horizon_dim=16, transition_gate_bias=-2.0, horizon_gate_bias=-2.0, disable_relation=False, duration_enabled=True, horizon_only_control=False, rank=16):
        super().__init__()
        self.input_len = input_len
        self.network_channel = 2 * channels
        self.history_encoder = HistoricalEncoder(input_dim, channels, dropout)
        self.calendar_encoder = CalendarEncoder(channels)
        self.tconv = LTGTA(channels, dropout, rank)
        self.SpatialBlock = TASE(self.network_channel, num_nodes, dropout, rank)
        self.fc_st = nn.Conv2d(self.network_channel, self.network_channel, kernel_size=1)
        self.regression_layer = nn.Conv2d(self.network_channel, output_len, kernel_size=1)
        self.num_regimes = num_regimes
        self.relation_dim = relation_dim
        self.horizon_dim = horizon_dim
        self.disable_relation = bool(disable_relation)
        self.duration_enabled = bool(duration_enabled)
        self.horizon_only_control = bool(horizon_only_control)
        self.relation_regime = DirectionalRelationalState(channels, relation_dim=relation_dim, num_regimes=num_regimes, transition_gate_bias=transition_gate_bias, duration_enabled=duration_enabled)
        self.relation_propagation = RelationalPropagation(num_regimes=num_regimes, num_nodes=num_nodes)
        self.relation_feature = nn.Sequential(nn.Conv2d(self.network_channel, self.network_channel, kernel_size=1), nn.ReLU(), nn.Dropout(dropout))
        self.late_correction = HorizonCorrection(channels=self.network_channel, relation_dim=relation_dim, output_len=output_len, horizon_dim=horizon_dim, gate_bias=horizon_gate_bias, dropout=dropout)

    def forward(self, history_data, return_aux=False, relation_scale=1.0):
        if not 0.0 <= float(relation_scale) <= 1.0:
            raise ValueError('relation_scale must be in [0, 1]')
        encoded_history = self.history_encoder(history_data)
        (p_out, p_in, transition_gate, duration_sequence, final_duration) = self.relation_regime(encoded_history)
        temporal_summary = self.tconv(encoded_history)
        temporal_embedding = self.calendar_encoder(history_data)
        spatial_input = torch.cat([temporal_summary, temporal_embedding], dim=1)
        base_representation = self.SpatialBlock(spatial_input) + self.fc_st(spatial_input)
        base_prediction = self.regression_layer(base_representation)
        if self.horizon_only_control:
            branch_input = base_representation
            gate_duration = base_prediction.new_zeros(base_prediction.size(0), base_prediction.size(2), 1)
        else:
            branch_input = self.relation_propagation(spatial_input, p_out, p_in)
            gate_duration = final_duration
        relation_feature = self.relation_feature(branch_input)
        (correction, raw_residual, horizon_gate) = self.late_correction(relation_feature, gate_duration, self.input_len)
        applied_scale = 0.0 if self.disable_relation else float(relation_scale)
        applied_correction = applied_scale * correction
        prediction = base_prediction + applied_correction
        if not return_aux:
            return prediction
        base_norm = base_prediction.reshape(base_prediction.size(0), -1).norm(dim=1)
        correction_norm = applied_correction.reshape(applied_correction.size(0), -1).norm(dim=1)
        aux = {'p_out': p_out, 'p_in': p_in, 'transition_gate': transition_gate, 'duration': duration_sequence, 'duration_final': gate_duration.squeeze(-1), 'horizon_gate': horizon_gate, 'raw_relation_residual': raw_residual, 'relation_scale': base_prediction.new_tensor(applied_scale), 'effective_relation_ratio': correction_norm / base_norm.clamp_min(1e-12), 'base_prediction': base_prediction}
        return (prediction, aux)
__all__ = ['RelationalForecastPath', 'DirectionalRelationalState', 'RelationalPropagation', 'HorizonCorrection']
