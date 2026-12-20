"""
Costruzione dei backbone temporali a partire dalla configurazione.

Condiviso fra il training e l'inferenza, cosi' un checkpoint viene ricaricato in un modello
costruito esattamente come quello che lo ha prodotto.
"""
import numpy as np

from dyglib.models.CAWN import CAWN
from dyglib.models.DyGFormer import DyGFormer
from dyglib.models.GraphMixer import GraphMixer
from dyglib.models.MemoryModel import MemoryModel, compute_src_dst_node_time_shifts
from dyglib.models.TCL import TCL
from dyglib.models.TGAT import TGAT


def build_backbone(args, node_raw_features, edge_raw_features, neighbor_sampler, train_data):
    """instantiate the requested temporal backbone"""
    if args.model_name == 'TGAT':
        return TGAT(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features,
                    neighbor_sampler=neighbor_sampler, time_feat_dim=args.time_feat_dim,
                    num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout, device=args.device)
    if args.model_name in ['JODIE', 'DyRep', 'TGN']:
        src_mean, src_std, dst_mean, dst_std = compute_src_dst_node_time_shifts(
            train_data.src_node_ids, train_data.dst_node_ids, train_data.node_interact_times)
        return MemoryModel(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features,
                           neighbor_sampler=neighbor_sampler, time_feat_dim=args.time_feat_dim,
                           model_name=args.model_name, num_layers=args.num_layers, num_heads=args.num_heads,
                           dropout=args.dropout, src_node_mean_time_shift=src_mean,
                           src_node_std_time_shift=src_std, dst_node_mean_time_shift_dst=dst_mean,
                           dst_node_std_time_shift=dst_std, device=args.device)
    if args.model_name == 'CAWN':
        return CAWN(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features,
                    neighbor_sampler=neighbor_sampler, time_feat_dim=args.time_feat_dim,
                    position_feat_dim=args.position_feat_dim, walk_length=args.walk_length,
                    num_walk_heads=args.num_walk_heads, dropout=args.dropout, device=args.device)
    if args.model_name == 'TCL':
        return TCL(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features,
                   neighbor_sampler=neighbor_sampler, time_feat_dim=args.time_feat_dim,
                   num_layers=args.num_layers, num_heads=args.num_heads,
                   num_depths=args.num_neighbors + 1, dropout=args.dropout, device=args.device)
    if args.model_name == 'GraphMixer':
        return GraphMixer(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features,
                          neighbor_sampler=neighbor_sampler, time_feat_dim=args.time_feat_dim,
                          num_tokens=args.num_neighbors, num_layers=args.num_layers,
                          dropout=args.dropout, device=args.device)
    if args.model_name == 'DyGFormer':
        return DyGFormer(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features,
                         neighbor_sampler=neighbor_sampler, time_feat_dim=args.time_feat_dim,
                         channel_embedding_dim=args.channel_embedding_dim, patch_size=args.patch_size,
                         num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout,
                         max_input_sequence_length=args.max_input_sequence_length, device=args.device)
    raise ValueError(f"Wrong value for model_name {args.model_name}!")
