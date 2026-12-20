"""
Chronological train/validation/test split for the edge (event) classification task.
"""
import numpy as np
import pandas as pd

from dyglib.data.loader import Data
from paths import processed_dataset


def get_edge_classification_data(dataset_name: str, val_ratio: float, test_ratio: float):
    """
    generate data for the edge (event) classification task, e.g. fraud detection.

    Unlike get_link_prediction_data, this performs a plain chronological split: it does not hold
    out inductive nodes, since we are not asking whether an edge exists but whether an edge that
    certainly happened is fraudulent. Removing every edge that touches a held-out node would drop
    roughly 30% of the training interactions (and their labels) for no benefit here.

    :param dataset_name: str, dataset name
    :param val_ratio: float, validation data ratio
    :param test_ratio: float, test data ratio
    :return: node_raw_features, edge_raw_features, (np.ndarray),
            full_data, train_data, val_data, test_data (Data object)
    """
    directory = processed_dataset(dataset_name)
    graph_df = pd.read_csv(directory / f'ml_{dataset_name}.csv')
    edge_raw_features = np.load(directory / f'ml_{dataset_name}.npy')
    node_raw_features = np.load(directory / f'ml_{dataset_name}_node.npy')

    NODE_FEAT_DIM = 172
    EDGE_FEAT_DIM = edge_raw_features.shape[1]  # no padding: it would cost (num_edges x dim) in RAM
    assert NODE_FEAT_DIM >= node_raw_features.shape[1], f'Node feature dimension in dataset {dataset_name} is bigger than {NODE_FEAT_DIM}!'
    if node_raw_features.shape[1] < NODE_FEAT_DIM:
        node_zero_padding = np.zeros((node_raw_features.shape[0], NODE_FEAT_DIM - node_raw_features.shape[1]))
        node_raw_features = np.concatenate([node_raw_features, node_zero_padding], axis=1)

    src_node_ids = graph_df.u.values.astype(np.longlong)
    dst_node_ids = graph_df.i.values.astype(np.longlong)
    node_interact_times = graph_df.ts.values.astype(np.float64)
    edge_ids = graph_df.idx.values.astype(np.longlong)
    labels = graph_df.label.values

    # chronological split, identical boundaries to the other tasks so results stay comparable
    val_time, test_time = list(np.quantile(graph_df.ts, [(1 - val_ratio - test_ratio), (1 - test_ratio)]))
    train_mask = node_interact_times <= val_time
    val_mask = np.logical_and(node_interact_times <= test_time, node_interact_times > val_time)
    test_mask = node_interact_times > test_time

    full_data = Data(src_node_ids=src_node_ids, dst_node_ids=dst_node_ids, node_interact_times=node_interact_times,
                     edge_ids=edge_ids, labels=labels)
    train_data = Data(src_node_ids=src_node_ids[train_mask], dst_node_ids=dst_node_ids[train_mask],
                      node_interact_times=node_interact_times[train_mask], edge_ids=edge_ids[train_mask],
                      labels=labels[train_mask])
    val_data = Data(src_node_ids=src_node_ids[val_mask], dst_node_ids=dst_node_ids[val_mask],
                    node_interact_times=node_interact_times[val_mask], edge_ids=edge_ids[val_mask],
                    labels=labels[val_mask])
    test_data = Data(src_node_ids=src_node_ids[test_mask], dst_node_ids=dst_node_ids[test_mask],
                     node_interact_times=node_interact_times[test_mask], edge_ids=edge_ids[test_mask],
                     labels=labels[test_mask])

    for split_name, split_data in [('full', full_data), ('train', train_data), ('val', val_data), ('test', test_data)]:
        num_positives = int(split_data.labels.sum())
        print('The {} set has {} interactions, {} nodes, {} positives ({:.4f}%)'.format(
            split_name, split_data.num_interactions, split_data.num_unique_nodes,
            num_positives, 100 * num_positives / max(split_data.num_interactions, 1)))

    return node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data
