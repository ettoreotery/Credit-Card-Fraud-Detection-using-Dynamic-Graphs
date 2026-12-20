"""
Pick the best hyper-parameter configuration from a search, on validation.

Model selection must never look at the test set. This reads the validation metrics written by the
search runs and prints the winning suffix, so the driver script can feed it to the final runs.

    python experiments/select_best_config.py --model_name DyGFormer --dataset_name ibmcards_3m --pattern 'hp_'
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules

import argparse
import glob
import json

from paths import SAVED_METRICS


def main():
    ap = argparse.ArgumentParser('selezione della configurazione migliore su validazione')
    ap.add_argument('--model_name', type=str, required=True)
    ap.add_argument('--dataset_name', type=str, required=True)
    ap.add_argument('--pattern', type=str, default='hp_', help='sottostringa che identifica le run di ricerca')
    ap.add_argument('--metric', type=str, default='average_precision')
    ap.add_argument('--quiet', action='store_true', help='stampa solo gli argomenti vincenti')
    args = ap.parse_args()

    rows = []
    for f in glob.glob(str(SAVED_METRICS / args.model_name / args.dataset_name / '*.json')):
        if args.pattern not in Path(f).stem:
            continue
        with open(f) as fh:
            data = json.load(fh)
        score = data.get('validate metrics', {}).get(args.metric)
        if score is None:
            continue
        saved = data.get('args', {})
        rows.append((float(score), Path(f).stem, saved))

    if not rows:
        print('', end='')
        if not args.quiet:
            print(f'nessuna run di ricerca trovata per {args.model_name}/{args.dataset_name}', file=sys.stderr)
        return

    rows.sort(key=lambda r: -r[0])
    best_score, best_stem, best_args = rows[0]

    if not args.quiet:
        print(f'\nricerca su validazione ({args.metric}), {len(rows)} configurazioni:', file=sys.stderr)
        for score, stem, _ in rows:
            mark = ' <-- migliore' if stem == best_stem else ''
            print(f'  {score:.4f}  {stem}{mark}', file=sys.stderr)

    # gli argomenti che il chiamante deve riusare per le run finali
    keys = ['learning_rate', 'pos_weight', 'dropout', 'channel_embedding_dim']
    print(' '.join(f'--{k} {best_args[k]}' for k in keys if k in best_args))


if __name__ == '__main__':
    main()
