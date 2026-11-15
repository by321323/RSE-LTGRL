"""Shared six-dataset settings, integrity checks and resume protocol."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


CONFIG = read(ROOT / 'configs/datasets.json')
ORDER = CONFIG['order']
NODES = {name: row['nodes'] for name, row in CONFIG['datasets'].items()}
SETTINGS = CONFIG['training']


def settings_for(dataset, smoke=False):
    settings = dict(SETTINGS)
    settings['batch_size'] = CONFIG['datasets'][dataset]['batch_size']
    if smoke:
        settings.update(channels=8, batch_size=2, epochs=2, min_epochs=2, es_patience=2)
    return settings


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf8')
    os.replace(temporary, path)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def verify_sources():
    import numpy as np
    if int(np.__version__.split('.')[0]) >= 2:
        raise RuntimeError('Use NumPy 1.x with the existing training environment')
    lock = read(ROOT / 'source_lock.json')
    for relative, expected in lock.items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError('Source changed: ' + relative)
    return lock


def validate_job(job):
    sources = verify_sources()
    if job.get('reference_checkpoint') or job['variant'] != 'RSE-LTGRL':
        raise RuntimeError('Only the complete RSE-LTGRL model is supported')
    dataset = job['data']
    if dataset not in ORDER or job['num_nodes'] != NODES[dataset] or job['seed'] != CONFIG['seed']:
        raise RuntimeError('Dataset, node count or seed mismatch')
    if job['run_kind'] not in ('experiment', 'workflow_smoke'):
        raise RuntimeError('Unknown run kind')
    smoke = job['run_kind'] == 'workflow_smoke'
    if smoke and not (Path(job['data_dir']) / 'SMOKE_DATA_ONLY.json').is_file():
        raise RuntimeError('Smoke data marker is required')
    if any(job[k] != v for k, v in settings_for(dataset, smoke).items()):
        raise RuntimeError('Training configuration changed')
    folder = Path(job['output_dir'])
    record = read(folder / 'locked_protocol.json')
    if record['job'] != job or record['source_sha256'] != sources:
        raise RuntimeError('Job/source lock changed')
    body = dict(job)
    body.pop('protocol_id')
    if canonical(dict(job=body, source=sources, data=record['data_sha256'])) != job['protocol_id']:
        raise RuntimeError('Protocol hash mismatch')
    for name, expected in record['data_sha256'].items():
        if sha(Path(job['data_dir']) / name) != expected:
            raise RuntimeError('Prepared data changed: ' + name)
    if read(folder / 'preflight.json')['status'] != 'passed':
        raise RuntimeError('Preflight must pass before training or evaluation')
