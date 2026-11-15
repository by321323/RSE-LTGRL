"""Ordered original-unit metrics with padding excluded and aligned caches."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import data as util


@torch.no_grad()
def evaluate_split(model, data, device, split, output_dir, statistics=None, save_predictions=True):
    model.eval()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    truth = data['y_' + split][..., 0].transpose(0, 2, 1)
    samples, nodes, _ = truth.shape
    loader = util.DataLoader(data['x_train'], data['y_train'], data['train_loader'].batch_size) if split == 'train' else data[split + '_loader']
    work = output / (split + '_prediction_work.npy')
    flow = data.get('dataset_kind') == 'flow'
    # Flow metrics retain their established float32 tensor reductions.
    # Speed metrics retain their established float64 streamed reductions.
    cache = np.lib.format.open_memmap(str(work), mode='w+', dtype='float32', shape=truth.shape) if save_predictions or flow else None
    count = np.zeros(12, np.int64)
    ae, se, ape, ys = [np.zeros(12) for _ in range(4)]
    seen = 0
    for x, _ in loader.get_iterator():
        size = min(len(x), samples - seen)
        inputs = torch.as_tensor(x, dtype=torch.float32, device=device).transpose(1, 3)
        normalized = model(inputs)[:size].transpose(1, 3).squeeze(1).cpu()
        raw = data['scaler'].inverse_transform(normalized).numpy()
        if raw.shape != (size, nodes, 12) or not np.isfinite(raw).all():
            raise RuntimeError('Prediction shape or finite check failed')
        y = truth[seen:seen + size].astype('float64')
        mask = y > 0
        error = raw.astype('float64') - y
        absolute = np.abs(error)
        count += mask.sum((0, 1))
        ae += (absolute * mask).sum((0, 1))
        se += (error ** 2 * mask).sum((0, 1))
        ape += np.divide(absolute, y, out=np.zeros_like(absolute), where=mask).sum((0, 1))
        ys += (y * mask).sum((0, 1))
        if cache is not None:
            cache[seen:seen + size] = raw
        seen += size
    if seen != samples or np.any(count == 0):
        raise RuntimeError('Sample count mismatch or a horizon without valid targets')
    if flow:
        prediction_tensor = torch.from_numpy(cache)
        truth_tensor = torch.as_tensor(data['y_' + split]).transpose(1, 3)[:, 0]
        rows = []
        for h in range(12):
            mae, mape, rmse, wmape = util.metric(prediction_tensor[..., h], truth_tensor[..., h])
            rows.append(dict(horizon=h + 1, minutes=5 * (h + 1), valid_targets=int(count[h]),
                             mae=mae, rmse=rmse, mape=mape, wmape=wmape))
    else:
        metrics = dict(mae=ae / count, rmse=np.sqrt(se / count), mape=ape / count, wmape=ae / ys)
        rows = [dict(horizon=h + 1, minutes=5 * (h + 1), valid_targets=int(count[h]),
                     **{key: float(values[h]) for key, values in metrics.items()}) for h in range(12)]
    rows.append(dict(horizon='average', minutes='', valid_targets=int(count.sum()),
                     **{key: float(np.mean([row[key] for row in rows])) for key in ('mae', 'rmse', 'mape', 'wmape')}))
    if flow:
        mae, mape, rmse, wmape = util.metric(prediction_tensor, truth_tensor)
        rows.append(dict(horizon='global', minutes='', valid_targets=int(count.sum()),
                         mae=mae, rmse=rmse, mape=mape, wmape=wmape))
        del prediction_tensor, truth_tensor
    pd.DataFrame(rows).to_csv(output / (split + '_metrics.csv'), index=False)
    if cache is not None:
        cache.flush()
        if save_predictions:
            with np.load(Path(data['data_dir']) / (split + '_alignment.npz'), allow_pickle=False) as z:
                alignment = {key: z[key] for key in z.files}
            np.savez_compressed(output / (split + '_predictions.npz'), prediction=cache,
                                truth=truth, valid_mask=truth > 0, sample_index=np.arange(samples), **alignment)
        del cache
        work.unlink()
    return rows
