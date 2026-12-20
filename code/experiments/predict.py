"""
Load a trained checkpoint and score a dataset, without retraining.

Made for the workflow "train on GPU in the cloud, analyse on your own machine": a checkpoint
saved on CUDA is remapped onto whatever device is available here. The model is rebuilt from the
hyper-parameters stored alongside the run, so it matches the one that produced the weights.

    python experiments/predict.py --run_name DyGFormer_edgecls_seed0_full \\
        --model_name DyGFormer --dataset_name ibmcards_2019

Note that the training runs already save test predictions and metrics; this script is for going
further: scoring a different split, or slicing the errors by segment.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules

import argparse
import json

import numpy as np
import torch
import torch.nn as nn

from dataset.edge_classification import get_edge_classification_data
from dyglib.data.loader import get_idx_data_loader
from dyglib.data.sampling import get_neighbor_sampler
from evaluation.evaluator import evaluate_model_edge_classification
from models.factory import build_backbone
from models.edge_classifier import EdgeClassifier
from paths import SAVED_MODELS, SAVED_METRICS
from dyglib.training.helpers import torch_load_trusted


def main():
    p = argparse.ArgumentParser('inferenza da un checkpoint salvato')
    p.add_argument('--run_name', type=str, required=True, help='nome della run, es. DyGFormer_edgecls_seed0_full')
    p.add_argument('--model_name', type=str, required=True)
    p.add_argument('--dataset_name', type=str, required=True)
    p.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    p.add_argument('--batch_size', type=int, default=200)
    p.add_argument('--gpu', type=int, default=-1)
    p.add_argument('--out', type=str, default=None, help='dove scrivere le predizioni (.npz)')
    args = p.parse_args()

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else 'cpu'

    # gli iperparametri della run sono nel json salvato accanto al checkpoint
    config_path = SAVED_METRICS / args.model_name / args.dataset_name / f'{args.run_name}.json'
    saved = {}
    if config_path.exists():
        saved = json.loads(config_path.read_text()).get('args', {})
        print(f'configurazione ripresa da {config_path.name}')
    else:
        print(f'nessun json per {args.run_name}: si usano i valori di default')

    def get(key, default, cast=float):
        try:
            return cast(saved.get(key, default))
        except (TypeError, ValueError):
            return default

    cfg = argparse.Namespace(
        model_name=args.model_name, device=device,
        time_feat_dim=get('time_feat_dim', 100, int),
        channel_embedding_dim=get('channel_embedding_dim', 50, int),
        patch_size=get('patch_size', 1, int),
        num_layers=get('num_layers', 2, int),
        num_heads=get('num_heads', 2, int),
        dropout=get('dropout', 0.1),
        max_input_sequence_length=get('max_input_sequence_length', 32, int),
        position_feat_dim=get('position_feat_dim', 172, int),
        walk_length=get('walk_length', 1, int),
        num_walk_heads=get('num_walk_heads', 8, int),
        num_neighbors=get('num_neighbors', 20, int),
        time_gap=get('time_gap', 2000, int),
    )

    node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data = \
        get_edge_classification_data(args.dataset_name, 0.15, 0.15)
    split_data = {'train': train_data, 'val': val_data, 'test': test_data}[args.split]

    sampler = get_neighbor_sampler(data=full_data, sample_neighbor_strategy='recent', seed=1)
    backbone = build_backbone(cfg, node_raw_features, edge_raw_features, sampler, train_data)
    classifier = EdgeClassifier(node_feat_dim=node_raw_features.shape[1],
                                edge_feat_dim=edge_raw_features.shape[1],
                                hidden_dim=get('classifier_hidden_dim', 128, int),
                                dropout=cfg.dropout,
                                use_edge_features=str(saved.get('no_edge_features', 'False')) != 'True')
    model = nn.Sequential(backbone, classifier).to(device)

    # map_location e' il punto chiave: un checkpoint salvato su CUDA non si carica su CPU senza
    checkpoint = SAVED_MODELS / args.model_name / args.dataset_name / args.run_name / f'{args.run_name}.pkl'
    if not checkpoint.exists():
        raise SystemExit(f'checkpoint non trovato: {checkpoint}')
    model.load_state_dict(torch_load_trusted(checkpoint, map_location=device))
    print(f'checkpoint caricato su {device}: {checkpoint.name}')

    if args.model_name in ['JODIE', 'DyRep', 'TGN']:
        extra = checkpoint.parent / f'{args.run_name}_nonparametric_data.pkl'
        if extra.exists():
            model[0].memory_bank.node_raw_messages = torch_load_trusted(extra, map_location=device)
            print('memoria dei modelli memory-based ripristinata')

    loader = get_idx_data_loader(indices_list=list(range(len(split_data.src_node_ids))),
                                 batch_size=args.batch_size, shuffle=False)
    loss, metrics, predicts, labels = evaluate_model_edge_classification(
        model_name=args.model_name, model=model, neighbor_sampler=sampler,
        evaluate_idx_data_loader=loader, evaluate_data=split_data,
        edge_raw_features=torch.from_numpy(edge_raw_features.astype(np.float32)).to(device),
        loss_func=nn.BCEWithLogitsLoss(), num_neighbors=cfg.num_neighbors,
        time_gap=cfg.time_gap, return_predictions=True)

    print(f'\n--- {args.split.upper()} ---')
    for k, v in metrics.items():
        print(f'  {k:22s} {v:.4f}')

    out = Path(args.out) if args.out else \
        SAVED_METRICS / args.model_name / args.dataset_name / f'{args.run_name}_{args.split}_predictions.npz'
    np.savez_compressed(out, predicts=predicts, labels=labels)
    print(f'\npredizioni salvate in {out}')


if __name__ == '__main__':
    main()
