"""
Convert the IBM Credit Card Transactions dataset (card_transaction.v1.csv) into the DyGLib format.

Bipartite graph: card (User_Card) <-> merchant (Merchant Name).
Writes data/processed/<name>/{ml_<name>.csv, ml_<name>.npy, ml_<name>_node.npy} directly,
bypassing DyGLib's preprocess_data.py (which assumes time-sorted input and zero node features).

Example:
    python code/dataset/preprocess_ibmcards.py --start 2019-01 --end 2019-10
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules

import argparse
import os
import numpy as np
import pandas as pd

from paths import RAW_DATA, PROCESSED_DATA

DEFAULT_RAW = RAW_DATA / 'ibm' / 'card_transaction.v1.csv'
CHUNK = 2_000_000

USE_CHIP = ['Swipe Transaction', 'Chip Transaction', 'Online Transaction']
ERROR_FLAGS = ['Bad PIN', 'Insufficient Balance', 'Technical Glitch',
               'Bad Card Number', 'Bad CVV', 'Bad Expiration', 'Bad Zipcode']


def load_window(start: str, end: str, raw_path=None):
    """read the csv in chunks and keep only the transactions in the window [start, end]"""
    lo_y, lo_m = (int(v) for v in start.split('-'))
    hi_y, hi_m = (int(v) for v in end.split('-'))
    lo, hi = lo_y * 100 + lo_m, hi_y * 100 + hi_m

    cols = ['User', 'Card', 'Year', 'Month', 'Day', 'Time', 'Amount', 'Use Chip',
            'Merchant Name', 'Merchant City', 'Merchant State', 'MCC', 'Errors?', 'Is Fraud?']
    kept = []
    for ch in pd.read_csv(raw_path or DEFAULT_RAW, usecols=cols, chunksize=CHUNK,
                          dtype={'User': np.int32, 'Card': np.int8, 'Year': np.int16,
                                 'Month': np.int8, 'Day': np.int8, 'Merchant Name': np.int64,
                                 'MCC': np.int32}):
        ym = ch.Year.values.astype(np.int32) * 100 + ch.Month.values
        sub = ch[(ym >= lo) & (ym <= hi)]
        if len(sub):
            kept.append(sub)
    if not kept:
        raise SystemExit(f'no transactions in the window {start}..{end}')
    return pd.concat(kept, ignore_index=True)


def build_edge_features(df: pd.DataFrame, drop_dow: bool = False):
    """event features: amount, time-of-day and day-of-week cycles, channel, errors"""
    amount = df.Amount.str.replace('$', '', regex=False).astype(np.float32).values
    hour = df.Time.str.slice(0, 2).astype(np.int8).values
    minute = df.Time.str.slice(3, 5).astype(np.int8).values
    tod = (hour * 60 + minute) / 1440.0
    dow = pd.to_datetime(dict(year=df.Year, month=df.Month, day=df.Day)).dt.dayofweek.values / 7.0

    feats = [
        np.log1p(np.abs(amount)),                      # amount (log, very heavy tail)
        (amount < 0).astype(np.float32),               # refund/chargeback (min -500)
        np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod),
    ]
    if not drop_dow:
        feats += [np.sin(2 * np.pi * dow), np.cos(2 * np.pi * dow)]
    for v in USE_CHIP:                                  # channel (Online: 0.68% fraud vs Swipe 0.043%)
        feats.append((df['Use Chip'].values == v).astype(np.float32))
    # pandas' .str accessor instead of np.char.find: since numpy 2.0 the latter rejects the
    # object arrays that pandas returns for string columns
    err = df['Errors?'].fillna('').astype(str)
    for flag in ERROR_FLAGS:
        feats.append(err.str.contains(flag, regex=False).to_numpy(dtype=np.float32))

    return np.stack(feats, axis=1).astype(np.float32)


def build_node_features(df, card_codes, merch_codes, n_cards, n_merch, top_mcc=30):
    """static node features: MCC and state for merchants, zeros for cards"""
    n_nodes = n_cards + n_merch
    mcc_vals = df.MCC.value_counts().index[:top_mcc].tolist()
    states = df['Merchant State'].fillna('ONLINE').value_counts().index[:20].tolist()

    dim = len(mcc_vals) + 1 + len(states) + 1 + 1
    feats = np.zeros((n_nodes, dim), dtype=np.float32)

    # MCC and state are constant per merchant: the first occurrence is enough
    first = df.drop_duplicates(subset='Merchant Name')
    rows = n_cards + merch_codes[first.index.values]
    for j, m in enumerate(mcc_vals):
        feats[rows[first.MCC.values == m], j] = 1.0
    feats[rows[~first.MCC.isin(mcc_vals).values], len(mcc_vals)] = 1.0

    st = first['Merchant State'].fillna('ONLINE').values
    off = len(mcc_vals) + 1
    for j, s in enumerate(states):
        feats[rows[st == s], off + j] = 1.0
    feats[rows[~np.isin(st, states)], off + len(states)] = 1.0

    feats[n_cards:, -1] = 1.0   # node type flag (0 = card, 1 = merchant)
    return feats


def main():
    p = argparse.ArgumentParser('IBM Credit Card Transactions -> DyGLib format')
    p.add_argument('--start', default='2019-01', help='first month included (YYYY-MM)')
    p.add_argument('--end', default='2019-10', help='last month included (YYYY-MM); '
                                                    'fraud labels end in 2019-10')
    p.add_argument('--cutoff', default='2019-10-27',
                   help='last day included (YYYY-MM-DD). Fraud labels stop on 2019-10-27: after that date every transaction appears legitimate, so including it would dilute the test set with records that cannot be labelled. Empty string to disable')
    p.add_argument('--drop-dow', dest='drop_dow', action='store_true',
                   help='drop the day-of-week features. In this dataset the Sunday fraud rate is 75 times lower than the Friday one (0.0032%% vs 0.239%%) and 91%% of Sundays have no fraud at all: an artefact of the synthetic generator, worth about 46%% of the average precision of a GBDT baseline')
    p.add_argument('--raw', default=None,
                   help='path of the raw csv. Needed on Kaggle or Colab, where the dataset is mounted read-only under /kaggle/input and cannot live in data/raw/')
    p.add_argument('--name', default='ibmcards', help='name of the output dataset')
    args = p.parse_args()

    print(f'reading window {args.start}..{args.end} ...')
    df = load_window(args.start, args.end, raw_path=args.raw)
    print(f'  {len(df):,} transactions, {int((df["Is Fraud?"] == "Yes").sum()):,} frauds')

    # global chronological order: the source file is sorted by user, not by time
    ts = pd.to_datetime(dict(year=df.Year, month=df.Month, day=df.Day)) + \
         pd.to_timedelta(df.Time + ':00')
    df = df.assign(_ts=ts).sort_values('_ts', kind='mergesort').reset_index(drop=True)
    if args.cutoff:
        limit = pd.Timestamp(args.cutoff) + pd.Timedelta(days=1)
        before = len(df)
        df = df[df._ts < limit].reset_index(drop=True)
        print(f'  cut at {args.cutoff}: dropped {before - len(df):,} transactions '
              f'without a reliable fraud label')
    seconds = (df._ts - df._ts.iloc[0]).dt.total_seconds().values.astype(np.float64)

    # node ids: cards 0..n_cards-1, merchants n_cards..n_cards+n_merch-1
    card_key = df.User.astype(str) + '_' + df.Card.astype(str)
    card_codes, card_uniq = pd.factorize(card_key, sort=True)
    merch_codes, merch_uniq = pd.factorize(df['Merchant Name'], sort=True)
    n_cards, n_merch = len(card_uniq), len(merch_uniq)
    print(f'  {n_cards:,} cards, {n_merch:,} merchants, {n_cards + n_merch:,} nodes')

    edge_feats = build_edge_features(df, drop_dow=args.drop_dow)
    node_feats = build_node_features(df, card_codes, merch_codes, n_cards, n_merch)
    print(f'  edge_feat_dim={edge_feats.shape[1]}, node_feat_dim={node_feats.shape[1]}')

    # DyGLib indexes nodes and edges from 1: row 0 is padding
    out = pd.DataFrame({
        'u': card_codes + 1,
        'i': n_cards + merch_codes + 1,
        'ts': seconds,
        'label': (df['Is Fraud?'].values == 'Yes').astype(np.float32),
        'idx': np.arange(1, len(df) + 1),
    })

    d = PROCESSED_DATA / args.name
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / f'ml_{args.name}.csv')
    np.save(d / f'ml_{args.name}.npy',
            np.vstack([np.zeros((1, edge_feats.shape[1]), np.float32), edge_feats]))
    np.save(d / f'ml_{args.name}_node.npy',
            np.vstack([np.zeros((1, node_feats.shape[1]), np.float32), node_feats]))

    pos = int(out.label.sum())
    print(f'\nwritten to {d}/')
    print(f'  edges {len(out):,}  positives {pos:,} ({100 * pos / len(out):.4f}%)')
    print(f'  time span {seconds[-1] / 86400:.1f} days')


if __name__ == '__main__':
    main()
