import torch
import torch.nn as nn


class EdgeClassifier(nn.Module):

    def __init__(self, node_feat_dim: int, edge_feat_dim: int, hidden_dim: int = 128,
                 dropout: float = 0.1, use_edge_features: bool = True):
        """
        Classifier for the edge (event) classification task.

        The temporal backbone never sees the features of the edge being classified: neighbours are
        retrieved strictly before the target timestamp, and the target node occupies position 0 of
        the sequence with edge id 0, which indexes the all-zero padding row. That is correct for
        link prediction, where using an edge's own features to predict its existence would be
        circular, but for fraud detection the amount, channel and error flags of the current
        transaction are the primary signal. They are therefore injected here.

        :param node_feat_dim: int, dimension of the node embeddings produced by the backbone
        :param edge_feat_dim: int, dimension of the raw features of the edge being classified
        :param hidden_dim: int, hidden dimension
        :param dropout: float, dropout rate
        :param use_edge_features: boolean, whether to feed the current edge's own features.
        Setting it to False gives the "context only" ablation, which isolates how much the
        temporal graph contributes on top of the transaction's own attributes.
        """
        super().__init__()
        self.use_edge_features = use_edge_features
        input_dim = 2 * node_feat_dim + (edge_feat_dim if use_edge_features else 0)

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, src_node_embeddings: torch.Tensor, dst_node_embeddings: torch.Tensor,
                edge_features: torch.Tensor = None):
        """
        predict the logit of the edge being positive
        :param src_node_embeddings: Tensor, shape (batch_size, node_feat_dim)
        :param dst_node_embeddings: Tensor, shape (batch_size, node_feat_dim)
        :param edge_features: Tensor, shape (batch_size, edge_feat_dim), features of the edge itself
        :return: Tensor, shape (batch_size, ), raw logits (no sigmoid, use BCEWithLogitsLoss)
        """
        inputs = [src_node_embeddings, dst_node_embeddings]
        if self.use_edge_features:
            assert edge_features is not None, 'use_edge_features is True but no edge features were given!'
            inputs.append(edge_features)
        x = torch.cat(inputs, dim=1)

        x = self.dropout(self.act(self.fc1(x)))
        x = self.dropout(self.act(self.fc2(x)))
        return self.fc3(x).squeeze(dim=-1)
