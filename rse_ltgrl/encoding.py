"""Traffic history and calendar encoders for the standalone model."""

from torch import nn
from torch.nn import functional as F


class HistoricalEncoder(nn.Module):
    def __init__(self, input_dim, channels, dropout):
        super().__init__()
        self.input_projection = nn.Conv2d(input_dim, channels, kernel_size=1)
        self.temporal_filter = nn.Conv2d(channels, channels, kernel_size=(1, 3))
        self.dropout = nn.Dropout(dropout)

    def forward(self, history):
        projected = self.input_projection(history)
        padded = F.pad(projected, (2, 0, 0, 0), mode="replicate")
        return projected + self.dropout(F.gelu(self.temporal_filter(padded)))


class CalendarEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.day = nn.Embedding(288, channels)
        self.week = nn.Embedding(7, channels)
        nn.init.xavier_uniform_(self.day.weight)
        nn.init.xavier_uniform_(self.week.weight)

    def forward(self, history):
        day = (history[:, 1, :, -1] * self.day.num_embeddings).long()
        week = (history[:, 2, :, -1] * self.week.num_embeddings).long()
        day = day.clamp(0, self.day.num_embeddings - 1)
        week = week.clamp(0, self.week.num_embeddings - 1)
        return (self.day(day) + self.week(week)).transpose(1, 2).unsqueeze(-1)
