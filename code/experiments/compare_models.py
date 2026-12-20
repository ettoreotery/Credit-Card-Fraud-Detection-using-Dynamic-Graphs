"""
Compare models with a paired bootstrap on the test set.

Aggregate metrics cannot tell a real gap from sampling noise. With a few hundred positives, a
difference of a few average-precision points may well be noise. This script resamples the test
rows with replacement and recomputes every model's score on the same resampled rows, so the
comparison is paired and the shared difficulty of each bootstrap sample cancels out.

Two figures are reported:
  * a confidence interval on each model's AP, from the same resampling;
  * for each pair, the confidence interval of the difference and the fraction of resamples in
    which the first model wins. If that interval straddles zero, the models are indistinguishable
    on this test set, regardless of how far apart their point estimates look.

    python code/experiments/compare_models.py --dataset_name ibmcards_2019
    python code/experiments/compare_models.py --dataset_name ibmcards_2019 --reference "GBDT (engineered features)"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules

import argparse
import glob
import re
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score

from paths import SAVED_METRICS


def describe(path: Path):
    model, dataset = path.parts[-3], path.parts[-2]
    stem = re.sub(r'_seed\d+', '', path.stem).replace('_test_predictions', '')
    if model == 'GBDT':
        variant = stem.replace('gbdt_', '')
        variant = {'engineered': 'engineered features', 'engineered_nodow': 'engineered features, no day of week',
                   'raw_only': 'raw attributes only'}.get(variant, variant)
        return f'GBDT ({variant})', dataset
    variant = stem.replace('_edgecls', '').replace(f'{model}_', '').lstrip('_')
    variant = {'full': 'context + event', 'ablation': 'context only',
               '2layer': '2 layer'}.get(variant, variant or 'base')
    return f'{model} ({variant})', dataset


def load(dataset_name: str):
    """{label: (scores averaged over seeds, labels)}: averaging over seeds reduces training variance"""
    groups = defaultdict(list)
    for f in glob.glob(str(SAVED_METRICS / '*' / dataset_name / '*_test_predictions.npz')):
        path = Path(f)
        label, _ = describe(path)
        d = np.load(f)
        groups[label].append((d['predicts'].astype(np.float64), d['labels'].astype(np.float64)))

    out = {}
    for label, runs in groups.items():
        lengths = {len(p) for p, _ in runs}
        assert len(lengths) == 1, f'{label}: inconsistent test lengths {lengths}'
        labels = runs[0][1]
        for _, y in runs[1:]:
            assert np.array_equal(y, labels), f'{label}: test rows are not aligned across seeds'
        out[label] = (np.mean([p for p, _ in runs], axis=0), labels, len(runs))
    return out


def main():
    ap = argparse.ArgumentParser('model comparison with a paired bootstrap')
    ap.add_argument('--dataset_name', type=str, default='ibmcards_3m')
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--reference', type=str, default=None,
                    help='label of the reference model; if omitted, the best one by AP')
    args = ap.parse_args()

    models = load(args.dataset_name)
    if len(models) < 1:
        print(f'no predictions found for {args.dataset_name}. '
              f'The runs must have been executed with per-row prediction saving enabled.')
        return

    any_labels = next(iter(models.values()))[1]
    for label, (_, y, _) in models.items():
        assert np.array_equal(y, any_labels), f'{label} is not aligned with the other models'
    n, n_pos = len(any_labels), int(any_labels.sum())
    print(f'\nwindow {args.dataset_name}: {n:,} test rows, {n_pos} positives '
          f'({100 * n_pos / n:.4f}%), {args.n_boot} resamples\n')

    rng = np.random.default_rng(0)
    index_samples = [rng.integers(0, n, n) for _ in range(args.n_boot)]
    index_samples = [i for i in index_samples if any_labels[i].sum() > 0]

    boot = {}
    for label, (scores, y, n_seeds) in models.items():
        boot[label] = np.array([average_precision_score(y[i], scores[i]) for i in index_samples])

    order = sorted(models, key=lambda k: -boot[k].mean())
    width = max(len(k) for k in models) + 2
    print(f'{"model":<{width}}{"seeds":>6}{"AP":>10}{"95% CI":>22}')
    print('-' * (width + 38))
    for label in order:
        lo, hi = np.percentile(boot[label], [2.5, 97.5])
        print(f'{label:<{width}}{models[label][2]:>6}{boot[label].mean():>10.4f}   [{lo:.4f}, {hi:.4f}]')

    reference = args.reference or order[0]
    if reference not in boot:
        print(f'\nreference "{reference}" not found'); return

    print(f'\ndifferences from "{reference}" (positive = the reference is better)')
    print('-' * (width + 46))
    for label in order:
        if label == reference:
            continue
        diff = boot[reference] - boot[label]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        wins = 100 * (diff > 0).mean()
        verdict = 'distinguishable' if lo > 0 or hi < 0 else 'INDISTINGUISHABLE'
        print(f'{label:<{width}}{diff.mean():>+9.4f}   [{lo:+.4f}, {hi:+.4f}]  '
              f'{wins:5.1f}% wins  {verdict}')

    print('\nAn interval that contains zero means the two models cannot be told apart on this test')
    print('set: the gap between the point estimates is compatible with noise.')


if __name__ == '__main__':
    main()
