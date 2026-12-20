"""
Aggregate every saved run into one comparison table, averaging over seeds.

Runs that differ only by seed are grouped together and reported as mean +/- standard deviation.
A single-seed figure is reported as such: on a task with ~0.16% positives the seed-to-seed spread
is large, and a lone number cannot support a comparison between models.

    python experiments/collect_results.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from paths import SAVED_METRICS

PRIMARY = ['average_precision', 'roc_auc', 'precision@100', 'recall@fpr0.01']


def describe(path: str):
    """(etichetta leggibile, dataset) a partire dal percorso del json"""
    parts = Path(path).parts
    model, dataset, stem = parts[-3], parts[-2], Path(path).stem
    stem = re.sub(r'_seed\d+', '', stem)

    if model == 'GBDT':
        variant = stem.replace('gbdt_', '')
        variant = {'engineered': 'feature causali',
                   'engineered_nodow': 'feature causali, senza dow',
                   'raw_only': 'soli attributi grezzi',
                   'raw_only_nodow': 'attributi grezzi, senza dow'}.get(variant, variant)
        return f'GBDT ({variant})', dataset

    variant = stem.replace('_edgecls', '').replace(f'{model}_', '')
    variant = {'full': 'contesto + evento', 'ablation': 'solo contesto',
               '2layer': '2 layer'}.get(variant.lstrip('_'), variant.lstrip('_') or 'base')
    return f'{model} ({variant})', dataset


def main():
    groups = defaultdict(list)
    for path in sorted(glob.glob(str(SAVED_METRICS / '*' / '*' / '*.json'))):
        with open(path) as f:
            data = json.load(f)
        metrics = data.get('test metrics')
        if metrics:
            label, dataset = describe(path)
            groups[(dataset, label)].append(metrics)

    if not groups:
        print(f'nessun risultato trovato in {SAVED_METRICS}')
        return

    for dataset in sorted({d for d, _ in groups}):
        rows = [(lab, runs) for (ds, lab), runs in groups.items() if ds == dataset]
        rows.sort(key=lambda r: -np.mean([float(m.get('average_precision', 0)) for m in r[1]]))

        width = max(len(r[0]) for r in rows) + 2
        header = f'{"modello":<{width}}{"seed":>6}' + ''.join(f'{m:>22}' for m in PRIMARY)
        print(f'\n{"=" * len(header)}\nTEST SET, finestra {dataset}\n{"=" * len(header)}')
        print(header)
        print('-' * len(header))
        for label, runs in rows:
            line = f'{label:<{width}}{len(runs):>6}'
            for metric in PRIMARY:
                values = [float(m[metric]) for m in runs if metric in m]
                if not values:
                    line += f'{"-":>22}'
                elif len(values) == 1:
                    line += f'{values[0]:>22.4f}'
                else:
                    line += f'{np.mean(values):>15.4f} ±{np.std(values, ddof=1):.4f}'
            print(line)

    print('\nAP = average precision. Con ~0,16%% di positivi un classificatore casuale ottiene')
    print('AP ~ 0,0016 e ROC-AUC 0,5: la ROC-AUC resta alta anche per modelli inservibili.')
    single = [lab for (_, lab), runs in groups.items() if len(runs) == 1]
    if single:
        print(f'\nATTENZIONE: {len(single)} configurazioni hanno un solo seed, quindi nessuna stima')
        print('della variabilita. Non usarle per affermare che un modello batte un altro.')
        print('Usa compare_models.py per un confronto con intervalli di confidenza.')


if __name__ == '__main__':
    main()
