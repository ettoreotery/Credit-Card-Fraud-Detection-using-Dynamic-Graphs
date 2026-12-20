import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dyglib.data.loader import Data
from dyglib.data.sampling import NeighborSampler
from evaluation.metrics import get_edge_classification_metrics


def compute_backbone_embeddings(model_name: str, backbone: nn.Module, src_node_ids: np.ndarray,
                                dst_node_ids: np.ndarray, node_interact_times: np.ndarray,
                                edge_ids: np.ndarray, num_neighbors: int = 20, time_gap: int = 2000):
    """
    compute source and destination temporal embeddings with whichever backbone is in use,
    hiding the per-model differences in the call signature

    :param model_name: str, name of the model
    :param backbone: nn.Module, the dynamic graph backbone
    :param src_node_ids: ndarray, shape (batch_size, )
    :param dst_node_ids: ndarray, shape (batch_size, )
    :param node_interact_times: ndarray, shape (batch_size, )
    :param edge_ids: ndarray, shape (batch_size, ), needed by memory-based models
    :param num_neighbors: int, number of neighbors to sample for each node
    :param time_gap: int, time gap for neighbors to compute node features (GraphMixer only)
    :return: two Tensors with shape (batch_size, node_feat_dim)
    """
    if model_name in ['TGAT', 'CAWN', 'TCL']:
        return backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src_node_ids, dst_node_ids=dst_node_ids,
            node_interact_times=node_interact_times, num_neighbors=num_neighbors)
    elif model_name in ['JODIE', 'DyRep', 'TGN']:
        # every edge here really happened, so the memory is always updated with it
        return backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src_node_ids, dst_node_ids=dst_node_ids,
            node_interact_times=node_interact_times, edge_ids=edge_ids,
            edges_are_positive=True, num_neighbors=num_neighbors)
    elif model_name == 'GraphMixer':
        return backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src_node_ids, dst_node_ids=dst_node_ids,
            node_interact_times=node_interact_times, num_neighbors=num_neighbors, time_gap=time_gap)
    elif model_name == 'DyGFormer':
        return backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src_node_ids, dst_node_ids=dst_node_ids,
            node_interact_times=node_interact_times)
    else:
        raise ValueError(f"Wrong value for model_name {model_name}!")


def evaluate_model_edge_classification(model_name: str, model: nn.Module, neighbor_sampler: NeighborSampler,
                                       evaluate_idx_data_loader: DataLoader, evaluate_data: Data,
                                       edge_raw_features: torch.Tensor, loss_func: nn.Module,
                                       num_neighbors: int = 20, time_gap: int = 2000,
                                       return_predictions: bool = False):
    """
    evaluate models on the edge (event) classification task

    Predictions are accumulated over the whole split and scored once at the end: with ~0.15%
    positives, per-batch metrics would be undefined for most batches.

    :param model_name: str, name of the model
    :param model: nn.Module, nn.Sequential(backbone, EdgeClassifier)
    :param neighbor_sampler: NeighborSampler, neighbor sampler
    :param evaluate_idx_data_loader: DataLoader, evaluate index data loader
    :param evaluate_data: Data, data to be evaluated
    :param edge_raw_features: Tensor, shape (num_edges + 1, edge_feat_dim), features of the edges themselves
    :param loss_func: nn.Module, loss function operating on logits
    :param num_neighbors: int, number of neighbors to sample for each node
    :param time_gap: int, time gap for neighbors to compute node features
    :param return_predictions: boolean, also return the per-row scores and labels. Needed to compare
    models with a paired bootstrap: aggregate metrics alone cannot tell a real gap from noise.
    :return: evaluate_total_loss, evaluate_metrics (and predictions, labels if requested)
    """
    if model_name in ['DyRep', 'TGAT', 'TGN', 'CAWN', 'TCL', 'GraphMixer', 'DyGFormer']:
        model[0].set_neighbor_sampler(neighbor_sampler)

    model.eval()

    with torch.no_grad():
        evaluate_total_loss, evaluate_y_trues, evaluate_y_predicts = 0.0, [], []
        evaluate_idx_data_loader_tqdm = tqdm(evaluate_idx_data_loader, ncols=120)
        for batch_idx, evaluate_data_indices in enumerate(evaluate_idx_data_loader_tqdm):
            evaluate_data_indices = evaluate_data_indices.numpy()
            batch_src_node_ids, batch_dst_node_ids, batch_node_interact_times, batch_edge_ids, batch_labels = \
                evaluate_data.src_node_ids[evaluate_data_indices], evaluate_data.dst_node_ids[evaluate_data_indices], \
                evaluate_data.node_interact_times[evaluate_data_indices], evaluate_data.edge_ids[evaluate_data_indices], \
                evaluate_data.labels[evaluate_data_indices]

            batch_src_node_embeddings, batch_dst_node_embeddings = compute_backbone_embeddings(
                model_name=model_name, backbone=model[0], src_node_ids=batch_src_node_ids,
                dst_node_ids=batch_dst_node_ids, node_interact_times=batch_node_interact_times,
                edge_ids=batch_edge_ids, num_neighbors=num_neighbors, time_gap=time_gap)

            batch_edge_features = edge_raw_features[torch.from_numpy(batch_edge_ids)]
            logits = model[1](batch_src_node_embeddings, batch_dst_node_embeddings, batch_edge_features)
            labels = torch.from_numpy(batch_labels).float().to(logits.device)

            evaluate_total_loss += loss_func(input=logits, target=labels).item()
            evaluate_y_trues.append(labels)
            evaluate_y_predicts.append(logits.sigmoid())

            evaluate_idx_data_loader_tqdm.set_description(f'evaluate for the {batch_idx + 1}-th batch')

        evaluate_total_loss /= (batch_idx + 1)
        predicts = torch.cat(evaluate_y_predicts, dim=0)
        labels = torch.cat(evaluate_y_trues, dim=0)
        evaluate_metrics = get_edge_classification_metrics(predicts=predicts, labels=labels)

    if return_predictions:
        return evaluate_total_loss, evaluate_metrics, predicts.cpu().numpy(), labels.cpu().numpy()
    return evaluate_total_loss, evaluate_metrics
