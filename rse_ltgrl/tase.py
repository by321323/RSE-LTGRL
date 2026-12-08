"""Transformation-Aware Spatial Encoder."""
import torch
from torch import nn


class TransformationGate(nn.Module):
    def __init__(self, channels, rank=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(3 * channels, rank, 1), nn.GELU(),
                                 nn.Conv2d(rank, channels, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, transformed, previous):
        interaction = transformed * previous
        return 2 * torch.sigmoid(self.mlp(torch.cat([transformed, previous, interaction], dim=1)))


class TASE(nn.Module):
    def __init__(self, channels, num_nodes, dropout, rank=16):
        super().__init__()
        self.spatial_attention = nn.MultiheadAttention(
            channels, num_heads=2, dropout=dropout, batch_first=True
        )
        self.normalize = nn.LayerNorm(channels)
        self.transform = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.GELU())
        self.weight = nn.Parameter(torch.ones(channels, num_nodes, 1))
        self.gate = TransformationGate(channels, rank)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs):
        nodes = inputs.squeeze(-1).transpose(1, 2)
        messages, _ = self.spatial_attention(nodes, nodes, nodes, need_weights=False)
        context = self.normalize(nodes + messages)
        previous = self.dropout(context.transpose(1, 2).unsqueeze(-1))
        transformed = previous + self.transform(previous)
        gate = self.gate(transformed, previous)
        return self.dropout(transformed + transformed * self.weight * gate)
