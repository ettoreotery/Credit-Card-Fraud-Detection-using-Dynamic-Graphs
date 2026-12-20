import argparse
import sys

import torch


def get_edge_classification_args():
    """
    get the args for the edge (event) classification task, e.g. credit card fraud detection
    :return:
    """
    parser = argparse.ArgumentParser('Interface for the edge classification task')
    # dataset_name is intentionally unconstrained: time windows are exported under their own names
    parser.add_argument('--dataset_name', type=str, default='ibmcards', help='dataset to be used')
    parser.add_argument('--batch_size', type=int, default=200,
                        help='batch size; measured as the throughput optimum, larger batches produce '
                             'longer padded sequences and are slower per sample')
    parser.add_argument('--model_name', type=str, default='DyGFormer',
                        choices=['JODIE', 'DyRep', 'TGAT', 'TGN', 'CAWN', 'TCL', 'GraphMixer', 'DyGFormer'])
    parser.add_argument('--gpu', type=int, default=0, help='number of gpu to use')
    parser.add_argument('--num_neighbors', type=int, default=20, help='number of neighbors to sample for each node')
    parser.add_argument('--sample_neighbor_strategy', type=str, default='recent',
                        choices=['uniform', 'recent', 'time_interval_aware'])
    parser.add_argument('--time_scaling_factor', default=1e-6, type=float)
    parser.add_argument('--num_walk_heads', type=int, default=8)
    parser.add_argument('--num_heads', type=int, default=2)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--walk_length', type=int, default=1)
    parser.add_argument('--time_gap', type=int, default=2000)
    parser.add_argument('--time_feat_dim', type=int, default=100)
    parser.add_argument('--position_feat_dim', type=int, default=172)
    parser.add_argument('--patch_size', type=int, default=1)
    parser.add_argument('--channel_embedding_dim', type=int, default=50)
    parser.add_argument('--max_input_sequence_length', type=int, default=32,
                        help='maximal length of the input sequence of each node; throughput scales '
                             'roughly linearly with this value')
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--optimizer', type=str, default='Adam', choices=['SGD', 'Adam', 'RMSprop'])
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--test_ratio', type=float, default=0.15)
    parser.add_argument('--num_runs', type=int, default=1)
    parser.add_argument('--test_interval_epochs', type=int, default=10)

    # edge-classification specific
    parser.add_argument('--pos_weight', type=str, default='auto',
                        help="weight of the positive class in the loss: 'auto' uses num_neg/num_pos "
                             "measured on the training split, or pass a float to override")
    parser.add_argument('--no_edge_features', action='store_true', default=False,
                        help='ablation: do not feed the current edge\'s own features to the classifier, '
                             'so the prediction rests on the temporal graph context alone')
    parser.add_argument('--classifier_hidden_dim', type=int, default=128)
    parser.add_argument('--suffix', type=str, default='', help='suffix appended to the run name')
    parser.add_argument('--skip_completed', action='store_true', default=False,
                        help='salta i seed che hanno gia prodotto il loro json. Serve a riprendere '
                             'una fase interrotta senza rifare le run gia concluse: le sessioni cloud '
                             'cadono per limiti di durata o disconnessioni')

    try:
        args = parser.parse_args()
        args.device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else 'cpu'
    except:
        parser.print_help()
        sys.exit()

    assert args.max_input_sequence_length % args.patch_size == 0, \
        'max_input_sequence_length must be a multiple of patch_size!'
    return args
