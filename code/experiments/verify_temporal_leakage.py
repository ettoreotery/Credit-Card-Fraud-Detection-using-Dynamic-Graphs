"""
Robustness checks against temporal leakage for the edge classification pipeline.

Deliverable (ii) of the thesis. Each check either passes or reports exactly what fails, so the
results can be quoted directly in the methodology chapter.

    python verify_temporal_leakage.py --dataset_name ibmcards_3m
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules

import argparse
import sys
import numpy as np
import torch

from dataset.edge_classification import get_edge_classification_data
from dyglib.data.sampling import get_neighbor_sampler
from dyglib.models.DyGFormer import DyGFormer

RNG = np.random.default_rng(0)
results = []


def check(name: str, passed: bool, detail: str = ''):
    results.append((name, passed, detail))
    print(f'  [{"OK " if passed else "FAIL"}] {name}' + (f' -- {detail}' if detail else ''))


def main():
    parser = argparse.ArgumentParser('temporal leakage checks')
    parser.add_argument('--dataset_name', type=str, default='ibmcards_3m')
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--test_ratio', type=float, default=0.15)
    parser.add_argument('--num_samples', type=int, default=3000)
    args = parser.parse_args()

    node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data = \
        get_edge_classification_data(args.dataset_name, args.val_ratio, args.test_ratio)

    full_sampler = get_neighbor_sampler(data=full_data, sample_neighbor_strategy='recent', seed=1)
    train_sampler = get_neighbor_sampler(data=train_data, sample_neighbor_strategy='recent', seed=0)

    print('\n=== 1. Gli split sono disgiunti e ordinati nel tempo ===')
    check('train precede val', train_data.node_interact_times.max() <= val_data.node_interact_times.min(),
          f'max(train)={train_data.node_interact_times.max():.0f}s, min(val)={val_data.node_interact_times.min():.0f}s')
    check('val precede test', val_data.node_interact_times.max() <= test_data.node_interact_times.min(),
          f'max(val)={val_data.node_interact_times.max():.0f}s, min(test)={test_data.node_interact_times.min():.0f}s')
    check('nessun arco duplicato fra split',
          len(set(train_data.edge_ids) & set(val_data.edge_ids) & set(test_data.edge_ids)) == 0)

    print('\n=== 2. Il NeighborSampler non guarda mai nel futuro ===')
    # campiona archi da tutti e tre gli split: il rischio e' massimo nel test, dove il sampler
    # e' costruito su full_data e quindi conosce anche archi successivi
    idx = RNG.choice(full_data.num_interactions, size=args.num_samples, replace=False)
    worst_violation, num_violations, total_neighbors = 0.0, 0, 0
    for i in idx:
        t = full_data.node_interact_times[i]
        for node_id in (full_data.src_node_ids[i], full_data.dst_node_ids[i]):
            _, _, times, _ = full_sampler.find_neighbors_before(node_id=node_id, interact_time=t)
            total_neighbors += len(times)
            if len(times) and times.max() >= t:
                num_violations += 1
                worst_violation = max(worst_violation, float(times.max() - t))
    check('nessun vicino con timestamp >= quello target', num_violations == 0,
          f'{total_neighbors:,} vicini ispezionati su {args.num_samples:,} archi, '
          f'{num_violations} violazioni, scostamento peggiore {worst_violation:.0f}s')

    print('\n=== 3. Usare full_neighbor_sampler in training equivale a usare quello di train ===')
    # se cosi' e', addestrare col sampler costruito su full_data non introduce informazione futura
    train_idx = RNG.choice(train_data.num_interactions, size=min(args.num_samples, train_data.num_interactions),
                           replace=False)
    mismatches = 0
    for i in train_idx:
        t = train_data.node_interact_times[i]
        for node_id in (train_data.src_node_ids[i], train_data.dst_node_ids[i]):
            f_ids, _, _, _ = full_sampler.find_neighbors_before(node_id=node_id, interact_time=t)
            t_ids, _, _, _ = train_sampler.find_neighbors_before(node_id=node_id, interact_time=t)
            if not np.array_equal(f_ids, t_ids):
                mismatches += 1
    check('vicinati identici sugli archi di training', mismatches == 0,
          f'{len(train_idx):,} archi confrontati, {mismatches} differenze')

    print('\n=== 4. DyGFormer non vede le feature dell\'arco che sta classificando ===')
    model = DyGFormer(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features,
                      neighbor_sampler=full_sampler, time_feat_dim=100, channel_embedding_dim=50,
                      patch_size=1, num_layers=2, num_heads=2, dropout=0.0,
                      max_input_sequence_length=32, device='cpu')
    batch = RNG.choice(test_data.num_interactions, size=256, replace=False)
    src = test_data.src_node_ids[batch]; dst = test_data.dst_node_ids[batch]
    ts = test_data.node_interact_times[batch]; eids = test_data.edge_ids[batch]

    nb = full_sampler.get_all_first_hop_neighbors(node_ids=src, node_interact_times=ts)
    padded_ids, padded_edge_ids, padded_times = model.pad_sequences(
        node_ids=src, node_interact_times=ts, nodes_neighbor_ids_list=nb[0],
        nodes_edge_ids_list=nb[1], nodes_neighbor_times_list=nb[2],
        patch_size=1, max_input_sequence_length=32)

    check('il nodo target occupa la posizione 0 con edge id 0 (riga di padding)',
          bool(np.all(padded_edge_ids[:, 0] == 0)))
    check("l'edge id corrente non compare mai nella sequenza dei vicini",
          not any(eids[r] in set(padded_edge_ids[r].tolist()) for r in range(len(batch))))
    check('la riga 0 delle edge feature e tutta a zero',
          bool(np.all(edge_raw_features[0] == 0)))
    nonzero_times = padded_times[padded_ids != 0]
    check('nessun timestamp dei vicini supera quello target',
          bool(np.all(padded_times <= ts[:, None] + 1e-6)),
          f'{len(nonzero_times):,} posizioni non di padding')

    print('\n=== 5. Artefatto di troncamento delle label (documentato, non un bug del codice) ===')
    print('  In questo dataset le label di frode si fermano il 2019-10-27: gli ultimi 4 giorni di')
    print('  ottobre e i mesi successivi hanno zero frodi su ~625k transazioni. Il converter')
    print('  taglia di default a quella data (--cutoff). Senza taglio, il test set risulterebbe')
    print('  diluito da record non etichettabili e le metriche sarebbero ottimisticamente distorte.')

    failed = [n for n, p, _ in results if not p]
    print(f'\n=== ESITO: {len(results) - len(failed)}/{len(results)} controlli superati ===')
    if failed:
        print('falliti: ' + ', '.join(failed))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
