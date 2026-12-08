"""Local Trajectory-Guided Temporal Aggregation."""
import torch
from torch import nn
from torch.nn import functional as F


class TrajectoryGate(nn.Module):
    def __init__(self, channels, rank=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(4 * channels, rank, 1), nn.GELU(),
                                 nn.Conv2d(rank, channels, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, history, aggregate):
        if history.shape[-1] != 12:
            raise ValueError('A 12-step hidden history is required')
        last = history[..., -1:]
        delta = last - history[..., -2:-1]
        curvature = delta - (history[..., -2:-1] - history[..., -3:-2])
        return 2 * torch.sigmoid(self.mlp(torch.cat([aggregate, last, delta, curvature], dim=1)))


class LTGTA(nn.Module):
    def __init__(self, channels, dropout, rank=16):
        super().__init__()
        self.tcn = nn.Sequential(*(
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=(1, 4)),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            for _ in range(4)
        ))
        self.gate = TrajectoryGate(channels, rank)

    def forward(self, history):
        aggregate = self.tcn(F.pad(history, (1, 0, 0, 0)))
        return aggregate + self.gate(history, aggregate) * history[..., -1:]
