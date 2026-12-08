"""RSE-LTGRL: one complete model on six traffic datasets."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import zipfile
from suite_io import ROOT, CONFIG, ORDER, NODES, read, write, sha, canonical, within, verify_sources, settings_for


def invoke(script, job_file, output):
    environment = os.environ.copy()
    environment.update(PYTHONIOENCODING='utf-8', PYTHONHASHSEED=str(CONFIG['seed']))
    child = None
    with (output / 'automation.log').open('a', encoding='utf8') as log:
        try:
            child = subprocess.Popen([sys.executable, '-u', str(ROOT / script), '--job', str(job_file)],
                    cwd=str(ROOT), env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding='utf8', errors='replace')
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if child.wait():
                raise RuntimeError('Subprocess failed: ' + script)
        except BaseException:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise


def archive(folder):
    target = folder.with_name(folder.name + '-results.zip')
    temporary = target.with_name(target.name + '.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for path in sorted(folder.rglob('*')):
            if path.is_file() and 'prepared' not in path.relative_to(folder).parts and path.name not in ('last_training_state.pth', '.running.lock') and not path.name.endswith(('.tmp', '-results.zip')):
                z.write(path, Path(folder.name) / path.relative_to(folder))
    os.replace(temporary, target)
    print('Result archive:', target, flush=True)


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(output, datasets, smoke):
    rows, horizons, speed = [], [], []
    for dataset in datasets:
        folder = output / dataset
        row = dict(model='RSE-LTGRL', dataset=dataset, status='pending', smoke=smoke,
                   batch_size=settings_for(dataset, smoke)['batch_size'], best_epoch='', epochs_completed='',
                   mae='', rmse='', mape='', mape_percent='', wmape='', parameters='', average_train_seconds='')
        if (folder / 'complete.json').exists():
            complete = read(folder / 'complete.json')
            model = read(folder / 'model_summary.json')
            row.update(status='training_complete', best_epoch=complete['best_epoch'],
                       epochs_completed=complete['epochs_completed'], parameters=model['total_parameters'],
                       average_train_seconds=complete['average_train_seconds'])
        if (folder / 'test_complete.json').exists():
            with (folder / 'test_metrics.csv').open(encoding='utf8') as f:
                metrics = list(csv.DictReader(f))
            for metric in metrics:
                horizons.append(dict(model='RSE-LTGRL', dataset=dataset, smoke=smoke, **metric))
                if metric['horizon'] == 'average':
                    row.update(status='complete', **{key: float(metric[key]) for key in ('mae', 'rmse', 'mape', 'wmape')})
                    row['mape_percent'] = 100 * row['mape']
                if CONFIG['datasets'][dataset]['kind'] == 'speed' and metric['horizon'] in ('3', '6', '12'):
                    speed.append(dict(model='RSE-LTGRL', dataset=dataset, horizon=int(metric['horizon']),
                                      minutes=int(metric['horizon']) * 5, mae=float(metric['mae']),
                                      rmse=float(metric['rmse']), mape_percent=100 * float(metric['mape']), smoke=smoke))
        rows.append(row)
    save_csv(output / 'dataset_summary.csv', rows)
    save_csv(output / 'horizon_metrics.csv', horizons)
    save_csv(output / 'speed_horizons.csv', speed)
    title = '# RSE-LTGRL smoke test (not formal experimental results)' if smoke else '# RSE-LTGRL results'
    report = [title, '', '| Dataset | Status | MAE | RMSE | MAPE (%) |', '|---|---|---:|---:|---:|']
    for row in rows:
        if row['status'] == 'complete':
            report.append('| {dataset} | {status} | {mae:.6f} | {rmse:.6f} | {mape_percent:.4f} |'.format(**row))
        else:
            report.append('| {dataset} | {status} | | | |'.format(**row))
    report.extend(['', 'MAE/RMSE/MAPE are averaged over the 12 individual forecast steps.',
                   'CSV mape/wmape are fractions; mape_percent is percent.',
                   'Only RSE-LTGRL is trained. No other-model comparison numbers are generated.'])
    (output / 'results.md').write_text('\n'.join(report), encoding='utf8')


def execute(args):
    import numpy as np
    from preprocessing import prepare
    from rse_ltgrl.device import resolve_device
    resolve_device(args.device)
    sources = verify_sources()
    datasets = args.datasets
    raw_dir = args.raw_dir.resolve()
    output = (args.output_root or ROOT / 'runs' / (
        'RSE-LTGRL-standalone-smoke' if args.smoke_test else 'RSE-LTGRL-standalone'
    )).resolve()
    if within(ROOT, output) or within(output, ROOT / 'rse_ltgrl') or within(output, raw_dir) or within(raw_dir, output):
        raise ValueError('Output must be separate from source code and raw data')
    raw_files = {}
    for dataset in datasets:
        path = raw_dir / CONFIG['datasets'][dataset]['raw']
        if not path.is_file() and CONFIG['datasets'][dataset]['kind'] == 'speed':
            path = path.with_suffix('.h5')
        if not path.is_file():
            raise FileNotFoundError('Missing raw dataset: ' + str(path))
        raw_files[dataset] = path
    config = dict(model='RSE-LTGRL', order=datasets, seed=CONFIG['seed'], device=args.device,
                  cpu_threads=args.cpu_threads, run_kind='workflow_smoke' if args.smoke_test else 'experiment',
                  settings={ds: settings_for(ds, args.smoke_test) for ds in datasets},
                  source_sha256=sources, raw_sha256={ds: sha(path) for ds, path in raw_files.items()})
    output.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(output / '.running.lock'), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, 'w') as f:
        f.write(str(os.getpid()))
    try:
        if (output / 'suite_config.json').exists() and read(output / 'suite_config.json') != config:
            raise RuntimeError('Resume settings differ; choose a separate output directory')
        write(output / 'suite_config.json', config)
        for relative in sources:
            dest = output / 'locked_sources' / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, dest)
        for dataset in datasets:
            write(output / 'status.json', dict(status='preparing', current_dataset=dataset))
            prepared = prepare(dataset, raw_files[dataset], output / 'prepared' / dataset, args.smoke_test)
            folder = output / dataset
            folder.mkdir(exist_ok=True)
            if args.prepare_only:
                continue
            with np.load(prepared / 'train.npz', allow_pickle=False) as z:
                traffic = z['x'][..., 0]
                statistics = dict(global_mean=float(traffic.mean()), global_std=float(traffic.std()),
                                  training_sha256=sha(prepared / 'train.npz'))
            del traffic
            write(folder / 'statistics.json', statistics)
            job = dict(settings_for(dataset, args.smoke_test), data=dataset,
                       dataset_kind=CONFIG['datasets'][dataset]['kind'], num_nodes=NODES[dataset],
                       seed=CONFIG['seed'], variant='RSE-LTGRL', device=args.device,
                       cpu_threads=args.cpu_threads, run_kind=config['run_kind'],
                       data_dir=str(prepared), output_dir=str(folder), statistics=str(folder / 'statistics.json'))
            manifest = read(prepared / 'split_manifest.json')
            hashes = dict(manifest['file_sha256'])
            hashes['split_manifest.json'] = sha(prepared / 'split_manifest.json')
            job['protocol_id'] = canonical(dict(job=job, source=sources, data=hashes))
            record = dict(job=job, source_sha256=sources, data_sha256=hashes)
            if (folder / 'locked_protocol.json').exists() and read(folder / 'locked_protocol.json') != record:
                raise RuntimeError('Dataset protocol changed: ' + dataset)
            write(folder / 'locked_protocol.json', record)
            write(folder / 'config.json', job)
            shutil.copy2(prepared / 'split_manifest.json', folder / 'data_manifest.json')
            if not (folder / 'preflight.json').exists():
                invoke('verify_experiment.py', folder / 'config.json', output)
            if args.verify_only:
                continue
            write(output / 'status.json', dict(status='training', current_dataset=dataset))
            if (folder / 'complete.json').exists():
                done = read(folder / 'complete.json')
                if done['protocol_id'] != job['protocol_id'] or done['best_checkpoint_sha256'] != sha(folder / 'best_model.pth'):
                    raise RuntimeError('Completed checkpoint changed')
                print(dataset, 'training already complete; skipping.', flush=True)
            else:
                invoke('train.py', folder / 'config.json', output)
            test_lock = dict(protocol_id=job['protocol_id'], checkpoint_sha256=sha(folder / 'best_model.pth'),
                             test_sha256=hashes['test.npz'])
            if (folder / 'test_lock.json').exists() and read(folder / 'test_lock.json') != test_lock:
                raise RuntimeError('Test lock changed')
            write(folder / 'test_lock.json', test_lock)
            invoke('evaluate.py', folder / 'config.json', output)
            summarize(output, datasets, args.smoke_test)
            archive(folder)
        summarize(output, datasets, args.smoke_test)
        status = 'prepared' if args.prepare_only else 'verified_only' if args.verify_only else 'complete'
        write(output / 'status.json', dict(status=status, model='RSE-LTGRL', order=datasets,
              smoke=args.smoke_test, formal_training=not (args.smoke_test or args.prepare_only or args.verify_only)))
    except BaseException:
        write(output / 'status.json', dict(status='failed', traceback=traceback.format_exc()))
        summarize(output, datasets, args.smoke_test)
        raise
    finally:
        try:
            archive(output)
        finally:
            (output / '.running.lock').unlink()


def dataset_name(value):
    name = value.upper().replace('_', '-')
    if name not in ORDER:
        raise argparse.ArgumentTypeError('Choose from ' + ', '.join(ORDER))
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--datasets', nargs='+', type=dataset_name, default=list(ORDER))
    parser.add_argument('--raw-dir', '--raw_dir', type=Path, default=ROOT / 'data/raw')
    parser.add_argument('--output-root', '--output_root', type=Path)
    parser.add_argument('--cpu-threads', '--cpu_threads', type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify-only', '--verify_only', action='store_true')
    mode.add_argument('--prepare-only', '--prepare_only', action='store_true')
    parser.add_argument('--smoke-test', action='store_true', help='Use 64 raw rows, 8 channels, batch 2 and 2 epochs; not formal results')
    args = parser.parse_args()
    if args.cpu_threads < 1 or len(args.datasets) != len(set(args.datasets)):
        parser.error('Use positive CPU threads and unique dataset names')
    execute(args)


if __name__ == '__main__':
    main()
