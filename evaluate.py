"""Evaluate the validation-selected RSE-LTGRL checkpoint without training."""
import argparse
from pathlib import Path
import torch
from suite_io import read, write, sha, validate_job
from rse_ltgrl import data as util
from rse_ltgrl.device import resolve_device
from rse_ltgrl.evaluation import evaluate_split
from rse_ltgrl.training import build_model, load_weights, seed_everything


def run(job):
    validate_job(job)
    folder = Path(job['output_dir'])
    lock = read(folder / 'test_lock.json')
    complete = read(folder / 'complete.json')
    if lock['checkpoint_sha256'] != sha(folder / 'best_model.pth') or lock['protocol_id'] != job['protocol_id']:
        raise RuntimeError('Test checkpoint/protocol lock changed')
    if complete['best_checkpoint_sha256'] != lock['checkpoint_sha256'] or lock['test_sha256'] != sha(Path(job['data_dir']) / 'test.npz'):
        raise RuntimeError('Selected checkpoint or test split changed')
    marker = folder / 'test_complete.json'
    if marker.exists():
        done = read(marker)
        if done['lock'] != lock or any(sha(folder / name) != digest for name, digest in done['hashes'].items()):
            raise RuntimeError('Completed test artifacts changed')
        print(job['data'], 'test already complete; skipping inference.', flush=True)
        return
    torch.set_num_threads(job['cpu_threads'])
    device = resolve_device(job['device'])
    seed_everything(job['seed'])
    data = util.load_dataset(job['data_dir'], job['batch_size'], expected_nodes=job['num_nodes'], include_test=True)
    data.update(data_dir=job['data_dir'], dataset_kind=job['dataset_kind'])
    model = build_model(job, device)
    model.load_state_dict(load_weights(folder / 'best_model.pth', device), strict=True)
    rows = evaluate_split(model, data, device, 'test', folder, save_predictions=True)
    write(marker, dict(status='complete', model='RSE-LTGRL', lock=lock, training_performed=False,
          test_based_selection=False, hashes={name: sha(folder / name) for name in ('test_metrics.csv', 'test_predictions.npz')}))
    print(job['data'], 'TEST', next(row for row in rows if row['horizon'] == 'average'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    run(read(parser.parse_args().job))
