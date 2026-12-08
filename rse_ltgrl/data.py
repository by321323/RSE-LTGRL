from __future__ import annotations

import os

import numpy as np
import torch


class DataLoader:
    """Small NumPy batch loader that pads by index instead of copying a dataset."""

    def __init__(self, xs, ys, batch_size, pad_with_last_sample=True):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if len(xs) != len(ys) or len(xs) == 0:
            raise ValueError("x and y must be non-empty and have the same sample count")

        self.batch_size = batch_size
        self.xs = xs
        self.ys = ys
        indices = np.arange(len(xs), dtype=np.int64)
        if pad_with_last_sample:
            num_padding = (batch_size - (len(xs) % batch_size)) % batch_size
            if num_padding:
                indices = np.concatenate(
                    [indices, np.full(num_padding, len(xs) - 1, dtype=np.int64)]
                )
        self.indices = indices
        self.size = len(indices)
        self.num_batch = self.size // self.batch_size
        self.current_ind = 0

    def shuffle(self):
        self.indices = self.indices[np.random.permutation(self.size)]

    def get_iterator(self):
        self.current_ind = 0

        def _wrapper():
            while self.current_ind < self.num_batch:
                start = self.batch_size * self.current_ind
                end = self.batch_size * (self.current_ind + 1)
                batch_indices = self.indices[start:end]
                yield self.xs[batch_indices], self.ys[batch_indices]
                self.current_ind += 1

        return _wrapper()


class StandardScaler:
    def __init__(self, mean, std):
        if not np.isfinite(std) or std <= 0:
            raise ValueError(f"Training standard deviation must be positive, got {std}")
        self.mean = float(mean)
        self.std = float(std)

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def _load_split(dataset_dir, category):
    path = os.path.join(dataset_dir, category + ".npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Prepared split not found: {path}. Run python run.py --prepare-only first."
        )
    with np.load(path, allow_pickle=False) as archive:
        if "x" not in archive or "y" not in archive:
            raise KeyError(f"{path} must contain 'x' and 'y' arrays")
        x = np.asarray(archive["x"], dtype=np.float32)
        y = np.asarray(archive["y"], dtype=np.float32)
    if x.ndim != 4 or y.ndim != 4:
        raise ValueError(f"{path}: expected 4-D x/y arrays, got {x.shape} and {y.shape}")
    return x, y


def load_dataset(
    dataset_dir,
    batch_size,
    valid_batch_size=None,
    test_batch_size=None,
    expected_nodes=None,
    include_test=False,
):
    valid_batch_size = valid_batch_size or batch_size
    test_batch_size = test_batch_size or batch_size
    data = {}
    categories = ("train", "val", "test") if include_test else ("train", "val")
    for category in categories:
        data["x_" + category], data["y_" + category] = _load_split(
            dataset_dir, category
        )

    if expected_nodes is not None:
        for category in categories:
            nodes = data["x_" + category].shape[2]
            if nodes != expected_nodes:
                raise ValueError(
                    f"{category} split has {nodes} nodes; expected {expected_nodes}"
                )
    if data["x_train"].shape[-1] != 3:
        raise ValueError(
            f"Model expects 3 input features, got {data['x_train'].shape[-1]}"
        )

    scaler = StandardScaler(
        mean=data["x_train"][..., 0].mean(),
        std=data["x_train"][..., 0].std(),
    )
    for category in categories:
        data["x_" + category][..., 0] = scaler.transform(
            data["x_" + category][..., 0]
        )

    data["train_loader"] = DataLoader(
        data["x_train"], data["y_train"], batch_size
    )
    data["val_loader"] = DataLoader(
        data["x_val"], data["y_val"], valid_batch_size
    )
    if include_test:
        data["test_loader"] = DataLoader(
            data["x_test"], data["y_test"], test_batch_size
        )
    data["scaler"] = scaler
    return data


def _masked_values(pred, true, mask_value):
    if mask_value is None:
        return pred, true
    mask = torch.gt(true, mask_value)
    return torch.masked_select(pred, mask), torch.masked_select(true, mask)


def MAE_torch(pred, true, mask_value=None):
    pred, true = _masked_values(pred, true, mask_value)
    return torch.mean(torch.abs(true - pred))


def MAPE_torch(pred, true, mask_value=None):
    pred, true = _masked_values(pred, true, mask_value)
    return torch.mean(torch.abs((true - pred) / true))


def RMSE_torch(pred, true, mask_value=None):
    pred, true = _masked_values(pred, true, mask_value)
    return torch.sqrt(torch.mean((pred - true) ** 2))


def WMAPE_torch(pred, true, mask_value=None):
    pred, true = _masked_values(pred, true, mask_value)
    return torch.sum(torch.abs(pred - true)) / torch.sum(torch.abs(true))


def metric(pred, real):
    pred, real = _masked_values(pred, real, 0.0)
    error = real - pred
    absolute_error = error.abs()
    mae = absolute_error.mean().item()
    mape = (absolute_error / real).mean().item()
    rmse = error.square().mean().sqrt().item()
    wmape = (absolute_error.sum() / real.abs().sum()).item()
    return mae, mape, rmse, wmape
