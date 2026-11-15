"""Explicit CPU/CUDA device selection."""
from __future__ import annotations
from pathlib import Path
import torch

def resolve_device(requested: str) -> torch.device:
    requested = requested.lower()
    if requested == 'auto':
        requested = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if requested.startswith('cuda') and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA was requested but this PyTorch installation cannot use CUDA. Install a CUDA-enabled PyTorch build on the training server or pass --device cpu.')
    device = torch.device(requested)
    if device.type == 'cuda' and device.index is not None:
        if device.index >= torch.cuda.device_count():
            raise RuntimeError(f'Requested {device}, but only {torch.cuda.device_count()} CUDA device(s) are visible')
    return device
