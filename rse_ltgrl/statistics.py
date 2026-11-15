"""Training-only normalization statistics."""
import json
from pathlib import Path
from suite_io import sha as sha256


def read_statistics(path, scaler=None):
    stats = json.loads(Path(path).read_text(encoding='utf8'))
    if scaler is not None:
        if abs(stats['global_mean'] - scaler.mean) > 1e-5 or abs(stats['global_std'] - scaler.std) > 1e-5:
            raise RuntimeError('Statistics disagree with the training-input scaler')
    return stats
