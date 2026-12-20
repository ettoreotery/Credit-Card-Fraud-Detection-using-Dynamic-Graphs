"""
Show which runs of the protocol are done and which are still missing.

After an interrupted cloud session, tells you exactly what is left before you spend more GPU.

    python code/experiments/run_status.py
    python code/experiments/run_status.py --dataset_name ibmcards_2019
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules

import argparse
import glob
import os
import re
from collections import defaultdict

from paths import SAVED_METRICS, PROCESSED_DATA


def main():
    ap = argparse.ArgumentParser('progress of the experimental protocol')
    ap.add_argument('--dataset_name', type=str, default=None, help='if omitted, show every window')
    args = ap.parse_args()

    print('\n=== PREPARED WINDOWS ===')
    windows = sorted(d.name for d in PROCESSED_DATA.iterdir() if d.is_dir()) if PROCESSED_DATA.is_dir() else []
    if not windows:
        print('  none: run phase 0')
    for f in windows:
        edges_file = PROCESSED_DATA / f / f'ml_{f}.csv'
        size = f'{edges_file.stat().st_size / 1024**2:.0f} MB' if edges_file.exists() else 'incomplete'
        print(f'  {f:28s} {size}')

    print('\n=== COMPLETED RUNS ===')
    groups = defaultdict(list)
    for path in glob.glob(str(SAVED_METRICS / '*' / '*' / '*.json')):
        path_parts = Path(path).parts
        model, window, stem = path_parts[-3], path_parts[-2], Path(path).stem
        if args.dataset_name and window != args.dataset_name:
            continue
        seed = re.search(r'seed(\d+)', stem)
        config = re.sub(r'_?seed\d+', '', stem)
        groups[(window, model, config)].append(int(seed.group(1)) if seed else 0)

    if not groups:
        print('  none')
    for (window, model, config), seeds in sorted(groups.items()):
        num_predictions = len(glob.glob(str(SAVED_METRICS / model / window / '*_test_predictions.npz')))
        note = '' if num_predictions else '   (no predictions: not usable in the bootstrap)'
        print(f'  {window:24s} {model:12s} {config:34s} seed {sorted(seeds)}{note}')

    print('\nTo resume an interrupted phase, run the same command again: with --skip_completed')
    print('finished runs are skipped without even reloading the data.')


if __name__ == '__main__':
    main()
