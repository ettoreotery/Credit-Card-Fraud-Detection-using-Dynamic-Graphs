"""
Converte il dataset IBM Credit Card Transactions (card_transaction.v1.csv) nel formato DyGLib.

Grafo bipartito: carta (User_Card) <-> esercente (Merchant Name).
Scrive direttamente processed_data/<name>/{ml_<name>.csv, ml_<name>.npy, ml_<name>_node.npy},
saltando preprocess_data.py (che assume input gia' ordinato e genera node feature nulle).

Esempio:
    python preprocess_data/preprocess_ibmcards.py --start 2019-01 --end 2019-10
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
    """legge il csv a chunk e tiene solo le transazioni nella finestra [start, end]"""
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
        raise SystemExit(f'nessuna transazione nella finestra {start}..{end}')
    return pd.concat(kept, ignore_index=True)


def build_edge_features(df: pd.DataFrame, drop_dow: bool = False):
    """feature dell'evento: importo, ciclicita' temporale, canale, errori"""
    amount = df.Amount.str.replace('$', '', regex=False).astype(np.float32).values
    hour = df.Time.str.slice(0, 2).astype(np.int8).values
    minute = df.Time.str.slice(3, 5).astype(np.int8).values
    tod = (hour * 60 + minute) / 1440.0
    dow = pd.to_datetime(dict(year=df.Year, month=df.Month, day=df.Day)).dt.dayofweek.values / 7.0

    feats = [
        np.log1p(np.abs(amount)),                      # importo (log, coda pesantissima)
        (amount < 0).astype(np.float32),               # rimborso/storno (min -500)
        np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod),
    ]
    if not drop_dow:
        feats += [np.sin(2 * np.pi * dow), np.cos(2 * np.pi * dow)]
    for v in USE_CHIP:                                  # canale (Online: 0.68% frodi vs Swipe 0.043%)
        feats.append((df['Use Chip'].values == v).astype(np.float32))
    # l'accessor .str di pandas al posto di np.char.find: quest'ultimo, da numpy 2.0, rifiuta
    # gli array di tipo object che pandas restituisce per le colonne di stringhe
    err = df['Errors?'].fillna('').astype(str)
    for flag in ERROR_FLAGS:
        feats.append(err.str.contains(flag, regex=False).to_numpy(dtype=np.float32))

    return np.stack(feats, axis=1).astype(np.float32)


def build_node_features(df, card_codes, merch_codes, n_cards, n_merch, top_mcc=30):
    """feature statiche di nodo: MCC e stato sul lato esercente, zero sul lato carta"""
    n_nodes = n_cards + n_merch
    mcc_vals = df.MCC.value_counts().index[:top_mcc].tolist()
    states = df['Merchant State'].fillna('ONLINE').value_counts().index[:20].tolist()

    dim = len(mcc_vals) + 1 + len(states) + 1 + 1
    feats = np.zeros((n_nodes, dim), dtype=np.float32)

    # ogni esercente ha MCC e stato costanti: basta la prima occorrenza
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

    feats[n_cards:, -1] = 1.0   # flag di tipo nodo (0 = carta, 1 = esercente)
    return feats


def main():
    p = argparse.ArgumentParser('IBM Credit Card Transactions -> formato DyGLib')
    p.add_argument('--start', default='2019-01', help='primo mese incluso (YYYY-MM)')
    p.add_argument('--end', default='2019-10', help='ultimo mese incluso (YYYY-MM); '
                                                    'le label di frode finiscono a 2019-10')
    p.add_argument('--cutoff', default='2019-10-27',
                   help='ultimo giorno incluso (YYYY-MM-DD). Le label di frode si fermano il 2019-10-27: oltre quella data ogni transazione risulta legittima, quindi includerla diluirebbe il test set con record non etichettabili. Stringa vuota per disattivare')
    p.add_argument('--drop-dow', dest='drop_dow', action='store_true',
                   help='esclude le feature di giorno della settimana. In questo dataset il tasso di frode di domenica e 75 volte piu basso di quello del giovedi (0,0032%% contro 0,2283%%) e il 91%% delle domeniche non ha alcuna frode: e un artefatto del generatore sintetico che vale circa il 46%% dell average precision di una baseline GBDT')
    p.add_argument('--raw', default=None,
                   help='percorso del csv grezzo. Serve su Kaggle o Colab, dove il dataset e montato in sola lettura sotto /kaggle/input e non puo stare in data/raw/')
    p.add_argument('--name', default='ibmcards', help='nome del dataset in output')
    args = p.parse_args()

    print(f'lettura finestra {args.start}..{args.end} ...')
    df = load_window(args.start, args.end, raw_path=args.raw)
    print(f'  {len(df):,} transazioni, {int((df["Is Fraud?"] == "Yes").sum()):,} frodi')

    # ordinamento cronologico globale: il file sorgente e' ordinato per utente, non per tempo
    ts = pd.to_datetime(dict(year=df.Year, month=df.Month, day=df.Day)) + \
         pd.to_timedelta(df.Time + ':00')
    df = df.assign(_ts=ts).sort_values('_ts', kind='mergesort').reset_index(drop=True)
    if args.cutoff:
        limit = pd.Timestamp(args.cutoff) + pd.Timedelta(days=1)
        before = len(df)
        df = df[df._ts < limit].reset_index(drop=True)
        print(f'  taglio a {args.cutoff}: scartate {before - len(df):,} transazioni '
              f'senza label di frode affidabile')
    seconds = (df._ts - df._ts.iloc[0]).dt.total_seconds().values.astype(np.float64)

    # id nodo: carte 0..n_cards-1, esercenti n_cards..n_cards+n_merch-1
    card_key = df.User.astype(str) + '_' + df.Card.astype(str)
    card_codes, card_uniq = pd.factorize(card_key, sort=True)
    merch_codes, merch_uniq = pd.factorize(df['Merchant Name'], sort=True)
    n_cards, n_merch = len(card_uniq), len(merch_uniq)
    print(f'  {n_cards:,} carte, {n_merch:,} esercenti, {n_cards + n_merch:,} nodi')

    edge_feats = build_edge_features(df, drop_dow=args.drop_dow)
    node_feats = build_node_features(df, card_codes, merch_codes, n_cards, n_merch)
    print(f'  edge_feat_dim={edge_feats.shape[1]}, node_feat_dim={node_feats.shape[1]}')

    # DyGLib indicizza nodi e archi a partire da 1: la riga 0 e' il padding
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
    print(f'\nscritto in {d}/')
    print(f'  archi {len(out):,}  positivi {pos:,} ({100 * pos / len(out):.4f}%)')
    print(f'  span temporale {seconds[-1] / 86400:.1f} giorni')


if __name__ == '__main__':
    main()
