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

    python experiments/compare_models.py --dataset_name ibmcards_2019
    python experiments/compare_models.py --dataset_name ibmcards_2019 --reference "GBDT (feature causali)"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules  # repository root: dyglib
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
        variant = {'engineered': 'feature causali', 'engineered_nodow': 'feature causali, senza dow',
                   'raw_only': 'soli attributi grezzi'}.get(variant, variant)
        return f'GBDT ({variant})', dataset
    variant = stem.replace('_edgecls', '').replace(f'{model}_', '').lstrip('_')
    variant = {'full': 'contesto + evento', 'ablation': 'solo contesto',
               '2layer': '2 layer'}.get(variant, variant or 'base')
    return f'{model} ({variant})', dataset


def load(dataset_name: str):
    """{etichetta: (score medi sui seed, label)}: la media sui seed riduce la varianza di training"""
    groups = defaultdict(list)
    for f in glob.glob(str(SAVED_METRICS / '*' / dataset_name / '*_test_predictions.npz')):
        path = Path(f)
        label, _ = describe(path)
        d = np.load(f)
        groups[label].append((d['predicts'].astype(np.float64), d['labels'].astype(np.float64)))

    out = {}
    for label, runs in groups.items():
        lengths = {len(p) for p, _ in runs}
        assert len(lengths) == 1, f'{label}: lunghezze di test incoerenti {lengths}'
        labels = runs[0][1]
        for _, y in runs[1:]:
            assert np.array_equal(y, labels), f'{label}: le righe di test non sono allineate fra i seed'
        out[label] = (np.mean([p for p, _ in runs], axis=0), labels, len(runs))
    return out


def main():
    ap = argparse.ArgumentParser('confronto fra modelli con bootstrap appaiato')
    ap.add_argument('--dataset_name', type=str, default='ibmcards_3m')
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--reference', type=str, default=None,
                    help='etichetta del modello di riferimento; senza, usa il migliore per AP')
    args = ap.parse_args()

    models = load(args.dataset_name)
    if len(models) < 1:
        print(f'nessuna predizione trovata per {args.dataset_name}. '
              f'Le run devono essere state eseguite dopo l aggiunta del salvataggio predizioni.')
        return

    any_labels = next(iter(models.values()))[1]
    for label, (_, y, _) in models.items():
        assert np.array_equal(y, any_labels), f'{label} non e allineato agli altri modelli'
    n, n_pos = len(any_labels), int(any_labels.sum())
    print(f'\nfinestra {args.dataset_name}: {n:,} righe di test, {n_pos} positivi '
          f'({100 * n_pos / n:.4f}%), {args.n_boot} ricampionamenti\n')

    rng = np.random.default_rng(0)
    index_samples = [rng.integers(0, n, n) for _ in range(args.n_boot)]
    index_samples = [i for i in index_samples if any_labels[i].sum() > 0]

    boot = {}
    for label, (scores, y, n_seeds) in models.items():
        boot[label] = np.array([average_precision_score(y[i], scores[i]) for i in index_samples])

    order = sorted(models, key=lambda k: -boot[k].mean())
    width = max(len(k) for k in models) + 2
    print(f'{"modello":<{width}}{"seed":>6}{"AP":>10}{"IC 95%":>22}')
    print('-' * (width + 38))
    for label in order:
        lo, hi = np.percentile(boot[label], [2.5, 97.5])
        print(f'{label:<{width}}{models[label][2]:>6}{boot[label].mean():>10.4f}   [{lo:.4f}, {hi:.4f}]')

    reference = args.reference or order[0]
    if reference not in boot:
        print(f'\nriferimento "{reference}" non trovato'); return

    print(f'\ndifferenze rispetto a "{reference}" (positivo = il riferimento e migliore)')
    print('-' * (width + 46))
    for label in order:
        if label == reference:
            continue
        diff = boot[reference] - boot[label]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        wins = 100 * (diff > 0).mean()
        verdict = 'distinguibili' if lo > 0 or hi < 0 else 'INDISTINGUIBILI'
        print(f'{label:<{width}}{diff.mean():>+9.4f}   [{lo:+.4f}, {hi:+.4f}]  '
              f'{wins:5.1f}% vittorie  {verdict}')

    print('\nUn intervallo che contiene lo zero significa che su questo test set i due modelli non')
    print('sono distinguibili: la differenza fra le stime puntuali e compatibile col rumore.')


if __name__ == '__main__':
    main()
