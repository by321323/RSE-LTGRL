"""Discardable forward/backward and missing-target checks before formal training."""
import argparse
from pathlib import Path
import numpy as np
import torch
from suite_io import read, write, verify_sources
from rse_ltgrl import data as util
from rse_ltgrl.device import resolve_device
from rse_ltgrl.training import build_model, seed_everything, batch_tensors, legacy_validation


def run(job):
    verify_sources()
    device = resolve_device(job['device'])
    torch.set_num_threads(job['cpu_threads'])
    data = util.load_dataset(job['data_dir'], job['batch_size'], expected_nodes=job['num_nodes'], include_test=False)
    batch = job['batch_size'] if device.type == 'cuda' else 2
    usable = np.flatnonzero((data['y_train'] > 0).reshape(len(data['y_train']), -1).any(1))
    if not len(usable):
        raise ValueError('No valid training samples for preflight')
    idx = usable[np.arange(batch) % len(usable)]
    bx, by = data['x_train'][idx], data['y_train'][idx]
    if not np.isfinite(bx).all() or not np.isfinite(by).all():
        raise ValueError('Non-finite prepared values')
    if not np.all((bx[..., 1:] >= 0) & (bx[..., 1:] < 1)):
        raise ValueError('Calendar channels must be in [0,1)')
    inputs, targets = batch_tensors(bx, by, device)
    seed_everything(job['seed'])
    model = build_model(job, device).eval()
    with torch.no_grad():
        prediction = model(inputs)
        assert prediction.shape == (batch, 12, job['num_nodes'], 1)
        altered, _ = batch_tensors(bx, by[::-1].copy() + 37, device)
        assert torch.equal(prediction, model(altered))
        raw = data['scaler'].inverse_transform(prediction.transpose(1, 3))
        torch.testing.assert_close(util.MAE_torch(raw, targets, 0), torch.abs(raw - targets)[targets > 0].mean())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=job['learning_rate'], weight_decay=job['weight_decay']
    )
    gradients = {}
    for step in range(2):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = data['scaler'].inverse_transform(model(inputs).transpose(1, 3))
        loss = util.MAE_torch(prediction, targets, 0)
        assert torch.isfinite(loss)
        loss.backward()
        parameters = {
            'LTGTA': model.net.tconv.gate.mlp[-1 if step == 0 else 0].weight,
            'TASE': model.net.SpatialBlock.gate.mlp[-1 if step == 0 else 0].weight,
            'DRSE': model.net.late_correction.residual_head[-1].weight if step == 0 else model.net.relation_regime.relation_projection.weight,
        }
        for key, parameter in parameters.items():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
            gradients[key + str(step)] = float(parameter.grad.norm())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        assert torch.isfinite(norm)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(inputs), model(altered))

    class MissingThenValid:
        def get_iterator(self):
            yield bx[:1], np.zeros_like(by[:1])
            yield bx[:1], by[:1]

    value, skipped = legacy_validation(model, dict(val_loader=MissingThenValid(), scaler=data['scaler']), device)
    assert skipped == 1 and np.isfinite(value)
    write(Path(job['output_dir']) / 'preflight.json', dict(
        status='passed', model='RSE-LTGRL', dataset=job['data'], shape=[batch, 12, job['num_nodes'], 1],
        gradients=gradients, labels_do_not_enter_forward=True, train_only_scaler=True,
        empty_target_validation_batch_skipped=True, test_numeric_data_opened=False,
        checked_batch=batch, formal_training=False))
    print(job['data'], 'preflight passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    run(read(parser.parse_args().job))
