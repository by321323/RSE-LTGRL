"""Train one RSE-LTGRL job prepared by run.py."""
import argparse
from pathlib import Path
from suite_io import read
from rse_ltgrl.training import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--stop_after_epoch', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    raise SystemExit(run(read(args.job), args.stop_after_epoch))
