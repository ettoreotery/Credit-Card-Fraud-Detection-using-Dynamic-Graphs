"""
GBDT baseline on engineered features, for the comparison required by deliverable (ii).

Every engineered feature is strictly causal: it is computed from transactions that happened
before the one being scored, never including it. No feature derives from the fraud label, since
in production the label only arrives with the chargeback, days or weeks later.

Runs on exactly the same processed window and the same chronological split as the temporal graph
models, so the numbers are directly comparable.

    python train_gbdt_baseline.py --dataset_name ibmcards_3m
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules

import argparse
import json
import os
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from evaluation.metrics import get_edge_classification_metrics
from paths import processed_dataset, SAVED_METRICS

BASE_FEATURE_NAMES = ['amount_log', 'is_refund', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
                      'chip_swipe', 'chip_chip', 'chip_online',
                      'err_bad_pin', 'err_insuff_balance', 'err_glitch', 'err_bad_card',
                      'err_bad_cvv', 'err_bad_expiry', 'err_bad_zip']


def prior_counts_within(times: np.ndarray, window: float):
    """
    for each position, how many earlier rows of the same group fall in [t - window, t).
    times must be sorted ascending; the current row is never counted.
    """
    lower = np.searchsorted(times, times - window, side='left')
    return np.arange(len(times)) - lower


def add_causal_features(df: pd.DataFrame):
    """engineer per-card, per-merchant and per-pair history features, all shifted into the past"""
    df = df.sort_values('ts', kind='mergesort').reset_index(drop=True)
    n = len(df)

    out = {name: np.zeros(n, dtype=np.float32) for name in [
        'card_secs_since_last', 'card_tx_count', 'card_tx_1h', 'card_tx_24h', 'card_tx_7d',
        'card_amt_mean', 'card_amt_std', 'card_amt_zscore',
        'merch_secs_since_last', 'merch_tx_count', 'merch_tx_24h',
        'pair_count', 'merchant_is_new_for_card']}

    amount = df['amount_log'].values.astype(np.float64)

    for col, prefix in [('u', 'card'), ('i', 'merch')]:
        for _, positions in df.groupby(col, sort=False).indices.items():
            positions = np.sort(positions)
            times = df['ts'].values[positions]

            gaps = np.diff(times, prepend=times[0])
            gaps[0] = -1.0                                  # prima transazione: nessun precedente
            out[f'{prefix}_secs_since_last'][positions] = gaps
            out[f'{prefix}_tx_count'][positions] = np.arange(len(positions))
            out[f'{prefix}_tx_24h'][positions] = prior_counts_within(times, 86400.0)

            if prefix == 'card':
                out['card_tx_1h'][positions] = prior_counts_within(times, 3600.0)
                out['card_tx_7d'][positions] = prior_counts_within(times, 604800.0)
                # media e deviazione espanse ed escludenti la riga corrente
                a = amount[positions]
                csum = np.concatenate([[0.0], np.cumsum(a)])[:-1]
                csum2 = np.concatenate([[0.0], np.cumsum(a ** 2)])[:-1]
                k = np.arange(len(positions), dtype=np.float64)
                with np.errstate(invalid='ignore', divide='ignore'):
                    mean = np.where(k > 0, csum / np.maximum(k, 1), np.nan)
                    var = np.where(k > 1, csum2 / np.maximum(k, 1) - mean ** 2, np.nan)
                    std = np.sqrt(np.maximum(var, 0.0))
                    out['card_amt_mean'][positions] = np.nan_to_num(mean, nan=-1.0)
                    out['card_amt_std'][positions] = np.nan_to_num(std, nan=-1.0)
                    out['card_amt_zscore'][positions] = np.nan_to_num(
                        (a - mean) / np.where(std > 1e-6, std, np.nan), nan=0.0, posinf=0.0, neginf=0.0)

    pair_rank = df.groupby(['u', 'i'], sort=False).cumcount().values
    out['pair_count'] = pair_rank.astype(np.float32)
    out['merchant_is_new_for_card'] = (pair_rank == 0).astype(np.float32)

    for name, values in out.items():
        df[name] = values
    return df, list(out.keys())


def main():
    parser = argparse.ArgumentParser('GBDT baseline for edge classification')
    parser.add_argument('--dataset_name', type=str, default='ibmcards_3m')
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--test_ratio', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=0, help='seed della run')
    parser.add_argument('--learning_rate', type=float, default=0.05)
    parser.add_argument('--max_leaf_nodes', type=int, default=31)
    parser.add_argument('--max_iter', type=int, default=400)
    parser.add_argument('--tag', type=str, default='', help='suffisso per distinguere le configurazioni')
    parser.add_argument('--skip_completed', action='store_true', default=False,
                        help='salta la run se il json esiste gia (ripresa dopo interruzione)')
    parser.add_argument('--drop_dow', action='store_true',
                        help='rimuove le feature di giorno della settimana. In questo dataset il tasso di frode di domenica e 75 volte piu basso di quello del giovedi: e un artefatto del generatore sintetico, e lasciarlo dentro gonfia le metriche')
    parser.add_argument('--no_engineered', action='store_true',
                        help='ablation: usa solo gli attributi grezzi della transazione')
    args = parser.parse_args()

    tag_preview = ('raw_only' if args.no_engineered else 'engineered') + ('_nodow' if args.drop_dow else '') \
        + (f'_{args.tag}' if args.tag else '') + f'_seed{args.seed}'
    if args.skip_completed and (SAVED_METRICS / 'GBDT' / args.dataset_name / f'gbdt_{tag_preview}.json').exists():
        print(f'[ripresa] gbdt_{tag_preview} gia completato, salto')
        return

    d = processed_dataset(args.dataset_name)
    graph = pd.read_csv(d / f'ml_{args.dataset_name}.csv')
    edge_feats = np.load(d / f'ml_{args.dataset_name}.npy')[1:]  # riga 0 = padding

    df = pd.DataFrame({'u': graph.u.values, 'i': graph.i.values,
                       'ts': graph.ts.values, 'label': graph.label.values})
    # una finestra generata con --drop-dow non contiene le due colonne cicliche del giorno
    base_names = BASE_FEATURE_NAMES
    if edge_feats.shape[1] != len(base_names):
        base_names = [n for n in base_names if not n.startswith('dow_')]
        assert edge_feats.shape[1] == len(base_names), \
            f'attese {len(BASE_FEATURE_NAMES)} o {len(base_names)} colonne, trovate {edge_feats.shape[1]}'
    for j, name in enumerate(base_names):
        df[name] = edge_feats[:, j]

    df, engineered = add_causal_features(df)
    feature_names = base_names + ([] if args.no_engineered else engineered)
    if args.drop_dow:
        feature_names = [f for f in feature_names if not f.startswith('dow_')]
    print(f'{len(df):,} transazioni, {len(feature_names)} feature '
          f'({len(base_names)} grezze + {0 if args.no_engineered else len(engineered)} causali)')

    # stessi confini di split del pipeline su grafo
    val_time, test_time = np.quantile(df.ts.values, [1 - args.val_ratio - args.test_ratio, 1 - args.test_ratio])
    train_m = df.ts <= val_time
    val_m = (df.ts > val_time) & (df.ts <= test_time)
    test_m = df.ts > test_time

    X = df[feature_names].values.astype(np.float32)
    y = df.label.values.astype(np.int8)
    for name, m in [('train', train_m), ('val', val_m), ('test', test_m)]:
        print(f'  {name:5s}: {int(m.sum()):>7,} righe, {int(y[m.values].sum()):>4} positivi')

    n_pos = int(y[train_m.values].sum())
    n_neg = int(train_m.sum()) - n_pos
    sample_weight = np.where(y[train_m.values] == 1, n_neg / max(n_pos, 1), 1.0)

    clf = HistGradientBoostingClassifier(
        max_iter=args.max_iter, learning_rate=args.learning_rate, max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=50, l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        random_state=args.seed)
    clf.fit(X[train_m.values], y[train_m.values], sample_weight=sample_weight)
    print(f'alberi costruiti: {clf.n_iter_}')

    results = {'args': {k: str(v) for k, v in vars(args).items()}}
    test_scores = None
    for name, m in [('validate', val_m), ('test', test_m)]:
        scores = clf.predict_proba(X[m.values])[:, 1]
        if name == 'test':
            test_scores = (scores, y[m.values].astype(float))
        metrics = get_edge_classification_metrics(torch.from_numpy(scores), torch.from_numpy(y[m.values].astype(float)))
        results[f'{name} metrics'] = {k: round(float(v), 4) for k, v in metrics.items()}
        print(f'\n--- {name.upper()} ---')
        for k, v in metrics.items():
            print(f'  {k:22s} {v:.4f}')

    if not args.no_engineered:
        sub = np.where(test_m.values)[0]
        sub = sub[np.random.default_rng(0).choice(len(sub), size=min(8000, len(sub)), replace=False)]
        imp = permutation_importance(clf, X[sub], y[sub], n_repeats=3, random_state=0,
                                     scoring='average_precision', n_jobs=1)
        order = np.argsort(-imp.importances_mean)[:12]
        print('\n--- FEATURE PIU INFLUENTI (permutation importance su AP) ---')
        for j in order:
            print(f'  {feature_names[j]:26s} {imp.importances_mean[j]:+.4f}')
        results['top_features'] = [feature_names[j] for j in order]

    out_dir = SAVED_METRICS / 'GBDT' / args.dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = ('raw_only' if args.no_engineered else 'engineered') + ('_nodow' if args.drop_dow else '') \
        + (f'_{args.tag}' if args.tag else '') + f'_seed{args.seed}'
    np.savez_compressed(out_dir / f'gbdt_{tag}_test_predictions.npz',
                        predicts=test_scores[0], labels=test_scores[1])
    with open(out_dir / f'gbdt_{tag}.json', 'w') as f:
        json.dump(results, f, indent=4)
    print(f'\nsalvato in {out_dir}/gbdt_{tag}.json')


if __name__ == '__main__':
    main()
