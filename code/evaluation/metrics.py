import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def get_edge_classification_metrics(predicts: torch.Tensor, labels: torch.Tensor,
                                    k_list: tuple = (100, 500, 1000), fpr_list: tuple = (0.001, 0.01)):
    """
    get metrics for the edge (event) classification task, e.g. fraud detection.

    Designed for heavily imbalanced data (~0.15% positives): roc_auc alone stays high even for
    useless models, so average_precision (area under the precision-recall curve) is the primary
    metric. precision@k and recall at a fixed false positive rate reflect what an operational
    system cares about, i.e. how many alerts an analyst has to review.

    Note: these must be computed over a whole epoch, never averaged per batch. With 200 samples
    per batch and 0.15% positives most batches contain no positive at all, which makes both
    roc_auc_score and average_precision_score undefined.

    :param predicts: Tensor, shape (num_samples, ), predicted probabilities
    :param labels: Tensor, shape (num_samples, ), binary ground truth
    :param k_list: tuple of int, cut-offs for precision@k / recall@k
    :param fpr_list: tuple of float, false positive rates at which to report recall
    :return:
        dictionary of metrics {'metric_name_1': metric_1, ...}
    """
    predicts = predicts.cpu().detach().numpy()
    labels = labels.cpu().numpy()

    num_positives = int(labels.sum())
    # a split with a single class makes every ranking metric undefined
    if num_positives == 0 or num_positives == len(labels):
        return {'average_precision': float('nan'), 'roc_auc': float('nan')}

    metrics = {
        'average_precision': average_precision_score(y_true=labels, y_score=predicts),
        'roc_auc': roc_auc_score(y_true=labels, y_score=predicts),
    }

    # rank by descending score, as an alert queue would be ordered
    ranking = np.argsort(-predicts)
    for k in k_list:
        effective_k = min(k, len(predicts))
        hits = float(labels[ranking[:effective_k]].sum())
        metrics[f'precision@{k}'] = hits / effective_k
        metrics[f'recall@{k}'] = hits / num_positives

    # recall reachable while staying under a given false positive budget
    false_positive_rates, true_positive_rates, _ = roc_curve(y_true=labels, y_score=predicts)
    for target_fpr in fpr_list:
        idx = max(np.searchsorted(false_positive_rates, target_fpr, side='right') - 1, 0)
        metrics[f'recall@fpr{target_fpr}'] = float(true_positive_rates[idx])

    return metrics
