"""Train RSE-LTGRL with masked MAE, validation selection and completed-epoch resume."""
import argparse
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import pandas as pd
import torch
from . import data as util
from .device import resolve_device
from .statistics import read_statistics, sha256
from .evaluation import evaluate_split
from .model import RSELTGRL
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from suite_io import validate_job
from .optimizer import Ranger
from .runtime import atomic_save, load_own_state, restore_rng, rng_state

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_weights(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)

def build_model(job, device):
    return RSELTGRL(device, 3, job['channels'], job['num_nodes'], 12, 12, job['dropout'], job['variant'], job['rank']).to(device)

def logger_for(output):
    logger = logging.getLogger('RSE-LTGRL')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('%(asctime)s - %(message)s')
    for handler in [logging.StreamHandler(sys.stdout), logging.FileHandler(output / 'run.log', encoding='utf8')]:
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger

def batch_tensors(x, y, device):
    inputs = torch.as_tensor(x, dtype=torch.float32, device=device).transpose(1, 3)
    targets = torch.as_tensor(y, dtype=torch.float32, device=device).transpose(1, 3)[:, 0].unsqueeze(1)
    return (inputs, targets)

@torch.no_grad()
def legacy_validation(model, data, device):
    model.eval()
    values = []
    skipped_empty_batches = 0
    for (x, y) in data['val_loader'].get_iterator():
        (inputs, targets) = batch_tensors(x, y, device)
        prediction = data['scaler'].inverse_transform(model(inputs).transpose(1, 3))
        if not torch.isfinite(prediction).all():
            raise RuntimeError('Non-finite validation prediction')
        if not torch.any(targets > 0.0):
            skipped_empty_batches += 1
            continue
        values.append(float(util.MAE_torch(prediction, targets, 0.0)))
    if not values:
        raise RuntimeError('Validation split contains no positive targets')
    return (float(np.mean(values)), skipped_empty_batches)

def run(job, stop_after_epoch=None):
    validate_job(job)
    if stop_after_epoch and job['run_kind'] != 'workflow_smoke':
        raise RuntimeError('Debug interruptions are forbidden for formal runs')
    output = Path(job['output_dir']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(job['device'])
    if job.get('cpu_threads'):
        torch.set_num_threads(job['cpu_threads'])
    seed_everything(job['seed'])
    logger = logger_for(output)
    logger.info('Experiment %s | seed %d | %s', job['variant'], job['seed'], device)
    data = util.load_dataset(job['data_dir'], job['batch_size'], expected_nodes=job['num_nodes'], include_test=False)
    data['data_dir'] = job['data_dir']
    data['dataset_kind'] = job['dataset_kind']
    statistics = read_statistics(job['statistics'], data['scaler'])
    if statistics['training_sha256'] != sha256(Path(job['data_dir']) / 'train.npz'):
        raise RuntimeError('Training-statistics hash mismatch')
    model = build_model(job, device)
    parameters = model.parameter_record()
    parameters.update(torch_version=torch.__version__, cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)
    (output / 'model_summary.json').write_text(json.dumps(parameters, indent=2), encoding='utf8')
    logger.info('Parameters total=%d extra=%d; RSE-LTGRL complete model', parameters['total_parameters'], parameters['additional_parameters'])
    (last_path, best_path) = (output / 'last_training_state.pth', output / 'best_model.pth')
    optimizer = Ranger(model.parameters(), lr=job['learning_rate'], weight_decay=job['weight_decay'])
    (first_epoch, best_val, best_epoch, stale) = (1, float('inf'), None, 0)
    (rows, train_times, best_state) = ([], [], None)
    if last_path.exists():
        saved = load_own_state(last_path, device)
        if saved['protocol_id'] != job['protocol_id'] or saved['variant'] != job['variant']:
            raise RuntimeError('Resume protocol/variant mismatch; use the original settings or new folder')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        optimizer.radam_buffer = saved['optimizer_extra']['radam_buffer']
        (rows, train_times) = (saved['rows'], saved['train_times'])
        pd.DataFrame(rows).to_csv(output / 'train.csv', index=False)
        (best_val, best_epoch, stale) = (saved['best_val'], saved['best_epoch'], saved['stale'])
        best_state = saved['best_model']
        atomic_save(best_state, best_path)
        data['train_loader'].indices = saved['train_indices'].copy()
        restore_rng(saved['rng'])
        first_epoch = saved['epoch'] + 1
        logger.info('Resume epoch %d, optimizer/RNG/batch order restored', first_epoch)
    else:
        logger.info('Initialization: RSE-LTGRL, all parameters trained from scratch.')
    for epoch in range(first_epoch, job['epochs'] + 1):
        if stale >= job['es_patience'] and epoch - 1 >= job['min_epochs']:
            break
        data['train_loader'].shuffle()
        model.train()
        batch_metrics = []
        skipped_train_batches = 0
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for (iteration, (x, y)) in enumerate(data['train_loader'].get_iterator()):
            (inputs, targets) = batch_tensors(x, y, device)
            optimizer.zero_grad(set_to_none=True)
            prediction = data['scaler'].inverse_transform(model(inputs).transpose(1, 3))
            if not torch.isfinite(prediction).all():
                raise RuntimeError('Non-finite training prediction')
            if not torch.any(targets > 0.0):
                skipped_train_batches += 1
                continue
            loss = util.MAE_torch(prediction, targets, 0.0)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError('Non-finite training gradient')
            optimizer.step()
            with torch.no_grad():
                batch_metrics.append([float(loss), float(util.RMSE_torch(prediction, targets, 0.0))])
            if iteration % job['print_every'] == 0:
                logger.info('Epoch %03d iter %03d | MAE %.4f', epoch, iteration, float(loss))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        train_times.append(seconds)
        if not batch_metrics:
            raise RuntimeError('Training epoch contains no positive targets')
        (padded_mae, skipped_val_batches) = legacy_validation(model, data, device)
        if not np.isfinite(padded_mae):
            raise RuntimeError('Non-finite validation loss')
        means = np.mean(batch_metrics, axis=0)
        rows.append({'epoch': epoch, 'train_mae': float(means[0]), 'train_rmse': float(means[1]), 'validation_padded_batch_mae': padded_mae, 'train_seconds': seconds, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None, 'skipped_all_zero_train_batches': skipped_train_batches, 'skipped_all_zero_validation_batches': skipped_val_batches})
        rows[-1].update(model.gate_training_record())
        if padded_mae < best_val:
            (best_val, best_epoch, stale) = (padded_mae, epoch, 0)
            best_state = {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}
            atomic_save(best_state, best_path)
        else:
            stale += 1
        atomic_save({'epoch': epoch, 'variant': job['variant'], 'protocol_id': job['protocol_id'], 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'optimizer_extra': {'radam_buffer': optimizer.radam_buffer}, 'best_model': best_state, 'best_val': best_val, 'best_epoch': best_epoch, 'stale': stale, 'rows': rows, 'train_times': train_times, 'train_indices': data['train_loader'].indices.copy(), 'rng': rng_state()}, last_path)
        pd.DataFrame(rows).to_csv(output / 'train.csv', index=False)
        logger.info('Epoch %03d | train %.5f | val padded %.5f | best %.5f at %d | skip zero train/val %d/%d | %.2fs', epoch, means[0], padded_mae, best_val, best_epoch, skipped_train_batches, skipped_val_batches, seconds)
        if stop_after_epoch and epoch >= stop_after_epoch:
            logger.info('Verification-only interruption after committed epoch %d', epoch)
            return 75
    if best_state is None:
        raise RuntimeError('No finite validation checkpoint produced')
    model.load_state_dict(load_weights(best_path, device), strict=True)
    padded_mae = best_val
    epochs_completed = len(rows)
    evaluate_split(model, data, device, 'train', output, statistics, save_predictions=False)
    metrics = evaluate_split(model, data, device, 'val', output, statistics, save_predictions=True)
    average = next((r for r in metrics if r['horizon'] == 'average'))
    complete = {'status': 'complete', 'variant': job['variant'], 'seed': job['seed'], 'protocol_id': job['protocol_id'], 'epochs_completed': epochs_completed, 'best_epoch': best_epoch, 'selection_metric': 'padded validation batch-mean MAE over batches with positive targets', 'best_validation_padded_mae': padded_mae, 'validation_mae_12step_unpadded': average['mae'], 'average_train_seconds': float(np.mean(train_times)) if train_times else None, 'initialization': 'from_scratch', 'best_checkpoint_sha256': sha256(best_path), 'test_evaluated': False}
    temporary = output / 'complete.json.tmp'
    temporary.write_text(json.dumps(complete, indent=2), encoding='utf8')
    os.replace(temporary, output / 'complete.json')
    logger.info('Complete | unpadded 12-step validation MAE %.6f | test not opened', average['mae'])
    return 0
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--stop_after_epoch', type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    sys.exit(run(json.loads(a.job.resolve().read_text(encoding='utf8')), a.stop_after_epoch))
