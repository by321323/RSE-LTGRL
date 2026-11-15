"""Chronological 12-in/12-out windows with dataset-specific split/calendar rules."""
from pathlib import Path
import numpy as np
import pandas as pd
from suite_io import CONFIG, read, sha, write


def load_raw(dataset, raw_file, smoke=False):
    spec = CONFIG['datasets'][dataset]
    raw_file = Path(raw_file)
    if spec['kind'] == 'flow':
        with np.load(raw_file, allow_pickle=False) as z:
            raw = z['data']
        if raw.ndim != 3 or raw.shape[1] != spec['nodes']:
            raise ValueError('Expected flow data[time, sensors, features]')
        values = np.asarray(raw[..., 0], dtype=np.float32)
        timestamps, ids = None, None
    else:
        if raw_file.suffix.lower() == '.h5':
            frame = pd.read_hdf(str(raw_file))
        else:
            with np.load(raw_file, allow_pickle=False) as z:
                required = {'values', 'timestamps', 'sensor_ids'}
                if not required.issubset(z.files):
                    raise ValueError('Raw speed NPZ requires values, timestamps and sensor_ids')
                frame = pd.DataFrame(z['values'], index=pd.to_datetime(z['timestamps']),
                                     columns=z['sensor_ids'].astype(str))
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is not None:
            raise ValueError('Timezone-naive original timestamps are required')
        if not frame.index.is_monotonic_increasing or frame.index.has_duplicates or frame.columns.has_duplicates:
            raise ValueError('Timestamp or sensor order is invalid; no implicit sorting is performed')
        values = frame.to_numpy(dtype=np.float32, copy=True)
        timestamps = frame.index
        ids = np.asarray(frame.columns.astype(str), dtype=str)
    if values.ndim != 2 or values.shape[1] != spec['nodes']:
        raise ValueError('Sensor count mismatch for ' + dataset)
    if len(values) != spec['steps'] and not smoke:
        raise ValueError('Unexpected raw length for ' + dataset)
    if len(values) < 30:
        raise ValueError('At least 30 rows are required')
    if smoke:
        values = values[:64]
        if timestamps is not None:
            timestamps = timestamps[:64]
    if np.isinf(values).any() or np.any(values[np.isfinite(values)] < 0):
        raise ValueError('Infinite or negative traffic measurements')
    nan_count = int(np.isnan(values).sum())
    if spec['kind'] == 'flow' and nan_count:
        raise ValueError('Unexpected NaN in the flow archive')
    values = np.nan_to_num(values, nan=0.)
    return values, timestamps, ids, nan_count


def prepare(dataset, raw_file, folder, smoke=False):
    raw_file, folder = Path(raw_file).resolve(), Path(folder).resolve()
    spec = CONFIG['datasets'][dataset]
    digest = sha(raw_file)
    manifest = folder / 'split_manifest.json'
    if manifest.exists():
        record = read(manifest)
        if record['raw_sha256'] != digest or record['dataset'] != dataset or record['smoke'] != smoke:
            raise RuntimeError('Prepared-data protocol changed')
        for name, expected in record['file_sha256'].items():
            if sha(folder / name) != expected:
                raise RuntimeError('Prepared file changed: ' + name)
        return folder
    marker = folder / 'preparation_started.json'
    if folder.exists() and any(folder.iterdir()) and not marker.is_file():
        raise RuntimeError('Untracked preparation folder; choose a new output directory')
    folder.mkdir(parents=True, exist_ok=True)
    if marker.exists() and read(marker) != dict(raw_sha256=digest, smoke=smoke):
        raise RuntimeError('Interrupted preparation used a different raw file')
    write(marker, dict(raw_sha256=digest, smoke=smoke))
    values, timestamps, ids, nan_count = load_raw(dataset, raw_file, smoke)
    steps, nodes = values.shape
    features = np.empty((steps, nodes, 3), dtype=np.float32)
    features[..., 0] = values
    if timestamps is None:
        index = np.arange(steps, dtype=np.int64)
        features[..., 1] = ((index % 288) / 288.0)[:, None]
        features[..., 2] = (((index // 288) % 7) / 7.0)[:, None]
        calendar = 'row-index phase, 288 steps/day and 7-day cycle; no physical weekday labels'
    else:
        fraction = (timestamps.values - timestamps.values.astype('datetime64[D]')) / np.timedelta64(1, 'D')
        features[..., 1] = np.asarray(fraction, dtype=np.float32)[:, None]
        features[..., 2] = (np.asarray(timestamps.dayofweek, dtype=np.float32) / 7)[:, None]
        calendar = 'original time-of-day and weekday(Mon=0)/7'
    x = np.moveaxis(np.lib.stride_tricks.sliding_window_view(features, 12, axis=0), -1, 1)
    y = np.moveaxis(np.lib.stride_tricks.sliding_window_view(values, 12, axis=0), -1, 1)
    total = steps - 23
    x, y = x[:total], y[12:12 + total, ..., None]
    ntrain = round(total * spec['train_fraction'])
    ntest = round(total * spec['test_fraction'])
    boundaries = dict(train=(0, ntrain), val=(ntrain, total - ntest), test=(total - ntest, total))
    for split, (start, stop) in boundaries.items():
        target = folder / (split + '.npz')
        temporary = folder / (split + '.tmp.npz')
        np.savez_compressed(temporary, x=x[start:stop], y=y[start:stop],
                            x_offsets=np.arange(-11, 1)[:, None], y_offsets=np.arange(1, 13)[:, None])
        temporary.replace(target)
        origins = np.arange(start, stop) + 11
        align = dict(origin_index=origins, target_index=origins[:, None] + np.arange(1, 13))
        if timestamps is None:
            align['sensor_index'] = np.arange(nodes)
        else:
            ns = timestamps.values.astype('datetime64[ns]').astype(np.int64)
            align.update(sensor_ids=ids, origin_timestamp_ns=ns[origins],
                         target_timestamp_ns=ns[origins[:, None] + np.arange(1, 13)])
        np.savez_compressed(folder / (split + '_alignment.npz'), **align)
        print(dataset, split, x[start:stop].shape, y[start:stop].shape, flush=True)
    files = [split + suffix for split in boundaries for suffix in ('.npz', '_alignment.npz')]
    write(manifest, dict(dataset=dataset, kind=spec['kind'], raw_sha256=digest,
          raw_shape=[steps, nodes], smoke=smoke, nan_filled_as_zero=nan_count,
          counts={name: stop - start for name, (start, stop) in boundaries.items()},
          train_fraction=spec['train_fraction'], test_fraction=spec['test_fraction'],
          window_rule='window-first chronological split, Python round; 12 input and 12 output steps',
          calendar=calendar, valid_target='truth > 0',
          timestamp_gap_count=int((np.diff(timestamps.asi8) != 300_000_000_000).sum()) if timestamps is not None else None,
          file_sha256={name: sha(folder / name) for name in files}))
    if smoke:
        write(folder / 'SMOKE_DATA_ONLY.json', dict(truncated_raw_data=True, maximum_rows=64,
              channels=8, batch_size=2, formal_result=False))
    return folder
