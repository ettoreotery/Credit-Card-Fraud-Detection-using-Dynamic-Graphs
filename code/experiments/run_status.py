"""
Show which runs of the protocol are done and which are still missing.

After an interrupted cloud session, tells you exactly what is left before you spend more GPU.

    python experiments/run_status.py
    python experiments/run_status.py --dataset_name ibmcards_2019
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules

import argparse
import glob
import os
import re
from collections import defaultdict

from paths import SAVED_METRICS, PROCESSED_DATA


def main():
    ap = argparse.ArgumentParser('stato di avanzamento del protocollo')
    ap.add_argument('--dataset_name', type=str, default=None, help='se omesso, mostra tutte le finestre')
    args = ap.parse_args()

    print('\n=== FINESTRE PREPARATE ===')
    finestre = sorted(d.name for d in PROCESSED_DATA.iterdir() if d.is_dir()) if PROCESSED_DATA.is_dir() else []
    if not finestre:
        print('  nessuna: esegui la fase 0')
    for f in finestre:
        archi = PROCESSED_DATA / f / f'ml_{f}.csv'
        dimensione = f'{archi.stat().st_size / 1024**2:.0f} MB' if archi.exists() else 'incompleta'
        print(f'  {f:28s} {dimensione}')

    print('\n=== RUN COMPLETATE ===')
    gruppi = defaultdict(list)
    for path in glob.glob(str(SAVED_METRICS / '*' / '*' / '*.json')):
        parti = Path(path).parts
        modello, finestra, stem = parti[-3], parti[-2], Path(path).stem
        if args.dataset_name and finestra != args.dataset_name:
            continue
        seed = re.search(r'seed(\d+)', stem)
        config = re.sub(r'_?seed\d+', '', stem)
        gruppi[(finestra, modello, config)].append(int(seed.group(1)) if seed else 0)

    if not gruppi:
        print('  nessuna')
    for (finestra, modello, config), seeds in sorted(gruppi.items()):
        predizioni = len(glob.glob(str(SAVED_METRICS / modello / finestra / '*_test_predictions.npz')))
        nota = '' if predizioni else '   (senza predizioni: non confrontabile col bootstrap)'
        print(f'  {finestra:24s} {modello:12s} {config:34s} seed {sorted(seeds)}{nota}')

    print('\nPer riprendere una fase interrotta rilancia lo stesso comando: con --skip_completed')
    print('le run gia concluse vengono saltate senza ricaricare nemmeno i dati.')


if __name__ == '__main__':
    main()
