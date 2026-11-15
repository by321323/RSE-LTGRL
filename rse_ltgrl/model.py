"""The complete RSE-LTGRL model; no competing-model training variants."""
import torch
from torch import nn
from .drse import RelationalForecastPath
from .ltgta import LTGTA
from .tase import TASE


class RSELTGRL(nn.Module):
    def __init__(self, device='cpu', input_dim=3, channels=128, num_nodes=170,
                 input_len=12, output_len=12, dropout=.1, variant='RSE-LTGRL', rank=16):
        super().__init__()
        if variant != 'RSE-LTGRL' or rank != 16 or dropout != .1:
            raise ValueError('Use the complete RSE-LTGRL configuration')
        if input_dim != 3 or input_len != 12 or output_len != 12:
            raise ValueError('RSE-LTGRL expects 3 input channels and 12 input/output steps')
        self.variant = 'RSE-LTGRL'
        self.net = RelationalForecastPath(
            device, input_dim, channels, num_nodes, input_len, output_len, dropout,
            num_regimes=8, relation_dim=32, horizon_dim=16,
            transition_gate_bias=-2., horizon_gate_bias=-2.,
            disable_relation=False, duration_enabled=True, horizon_only_control=False)
        # Keep initialization RNG and checkpoint tensor names compatible.
        with torch.random.fork_rng(devices=[]):
            self.net.tconv = LTGTA(self.net.tconv, channels, rank)
        with torch.random.fork_rng(devices=[]):
            self.net.SpatialBlock = TASE(self.net.SpatialBlock, 2 * channels, rank)

    def forward(self, history_data):
        """Map standardized [batch, 3, sensors, 12] to [batch, 12, sensors, 1]."""
        return self.net(history_data)

    def gate_training_record(self):
        return {
            'ltgta_output_weight_l2': float(self.net.tconv.gate.mlp[-1].weight.detach().norm()),
            'tase_output_weight_l2': float(self.net.SpatialBlock.gate.mlp[-1].weight.detach().norm()),
            'drse_output_weight_l2': float(self.net.late_correction.residual_head[-1].weight.detach().norm()),
        }

    def parameter_record(self):
        ltgta = sum(p.numel() for p in self.net.tconv.gate.parameters())
        tase = sum(p.numel() for p in self.net.SpatialBlock.gate.parameters())
        drse = sum(p.numel() for n, p in self.net.named_parameters()
                   if n.startswith(('relation_regime.', 'relation_propagation.',
                                    'relation_feature.', 'late_correction.')))
        return dict(model='RSE-LTGRL', variant=self.variant,
                    total_parameters=sum(p.numel() for p in self.parameters()),
                    additional_parameters=drse + ltgta + tase,
                    DRSE_parameters=drse, LTGTA_gate_parameters=ltgta,
                    TASE_gate_parameters=tase, relation_patterns=8,
                    relation_dim=32, horizon_embedding_dim=16, gate_rank=16,
                    all_parameters_trainable=all(p.requires_grad for p in self.parameters()))
