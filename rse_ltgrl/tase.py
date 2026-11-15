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
    def __init__(self, spatial_operators, channels, rank=16):
        super().__init__()
        for name, module in spatial_operators.named_children():
            self.add_module(name, module)
        self.register_parameter('weight', spatial_operators.weight)
        self.gate = TransformationGate(channels, rank)

    def forward(self, inputs):
        x = self.glu1(inputs) + inputs
        x = self.dyt1(x)
        x = x + self.dgcn(x)
        previous = self.dropout1(x)
        transformed = self.glu2(previous) + previous
        gate = self.gate(transformed, previous)
        weighted = transformed * self.weight
        refined = weighted * gate + transformed
        return self.dropout2(self.dyt2(refined))
