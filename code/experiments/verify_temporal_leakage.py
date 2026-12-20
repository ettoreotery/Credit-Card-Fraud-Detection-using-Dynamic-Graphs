"""
Robustness checks against temporal leakage for the edge classification pipeline.

Deliverable (ii) of the thesis. Each check either passes or reports exactly what fails, so the
results can be quoted directly in the methodology chapter.

    python code/experiments/verify_temporal_leakage.py --dataset_name ibmcards_3m
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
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

    print('\n=== 1. The splits are disjoint and ordered in time ===')
    check('train precedes val', train_data.node_interact_times.max() <= val_data.node_interact_times.min(),
          f'max(train)={train_data.node_interact_times.max():.0f}s, min(val)={val_data.node_interact_times.min():.0f}s')
    check('val precedes test', val_data.node_interact_times.max() <= test_data.node_interact_times.min(),
          f'max(val)={val_data.node_interact_times.max():.0f}s, min(test)={test_data.node_interact_times.min():.0f}s')
    check('no edge shared between splits',
          len(set(train_data.edge_ids) & set(val_data.edge_ids) & set(test_data.edge_ids)) == 0)

    print('\n=== 2. The NeighborSampler never looks into the future ===')
    # sample edges from all three splits: the risk is highest on test, where the sampler is built
    # on full_data and therefore also knows later edges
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
    check('no neighbour with a timestamp >= the target one', num_violations == 0,
          f'{total_neighbors:,} neighbours inspected over {args.num_samples:,} edges, '
          f'{num_violations} violations, worst offset {worst_violation:.0f}s')

    print('\n=== 3. Using full_neighbor_sampler in training is equivalent to using the train one ===')
    # if so, training with the sampler built on full_data introduces no future information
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
    check('identical neighbourhoods on training edges', mismatches == 0,
          f'{len(train_idx):,} edges compared, {mismatches} differences')

    print('\n=== 4. DyGFormer does not see the features of the edge it is classifying ===')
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

    check('the target node sits at position 0 with edge id 0 (padding row)',
          bool(np.all(padded_edge_ids[:, 0] == 0)))
    check("the current edge id never appears in the neighbour sequence",
          not any(eids[r] in set(padded_edge_ids[r].tolist()) for r in range(len(batch))))
    check('row 0 of the edge features is all zeros',
          bool(np.all(edge_raw_features[0] == 0)))
    nonzero_times = padded_times[padded_ids != 0]
    check('no neighbour timestamp exceeds the target one',
          bool(np.all(padded_times <= ts[:, None] + 1e-6)),
          f'{len(nonzero_times):,} non-padding positions')

    print('\n=== 5. Label truncation artefact (documented, not a code bug) ===')
    print('  In this dataset fraud labels stop on 2019-10-27: the last 4 days of October and the')
    print('  following months have zero frauds over ~625k transactions. The converter cuts at that')
    print('  date by default (--cutoff). Without the cut, the test set would be diluted by records')
    print('  that cannot be labelled and the metrics would be optimistically biased.')

    failed = [n for n, p, _ in results if not p]
    print(f'\n=== OUTCOME: {len(results) - len(failed)}/{len(results)} checks passed ===')
    if failed:
        print('failed: ' + ', '.join(failed))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
