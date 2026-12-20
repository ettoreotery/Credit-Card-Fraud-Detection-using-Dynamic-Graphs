"""
Edge (event) classification on continuous-time dynamic graphs, e.g. credit card fraud detection.

This is not link prediction: the edge certainly happened, the question is whether it is fraudulent.
It is also not the node classification pipeline shipped with DyGLib, which loads a link-prediction
checkpoint, freezes the backbone and only reads the source embedding. Here the backbone and the
classifier are trained jointly, both endpoints are used, and the features of the edge itself are
fed to the classifier because the backbone structurally cannot see them.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules  # repository root: dyglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/: this project's modules

import logging
import time
import sys
import os
from tqdm import tqdm
import numpy as np
import warnings
import shutil
import json
import torch
import torch.nn as nn

from models.factory import build_backbone
from models.edge_classifier import EdgeClassifier
from dyglib.training.helpers import set_random_seed, convert_to_gpu, get_parameter_sizes, create_optimizer, torch_load_trusted
from dyglib.data.sampling import get_neighbor_sampler
from evaluation.evaluator import evaluate_model_edge_classification, compute_backbone_embeddings
from evaluation.metrics import get_edge_classification_metrics
from dyglib.data.loader import get_idx_data_loader
from dataset.edge_classification import get_edge_classification_data
from dyglib.training.early_stopping import EarlyStopping
from training.config import get_edge_classification_args
from paths import LOGS, SAVED_MODELS, SAVED_METRICS


if __name__ == "__main__":

    warnings.filterwarnings('ignore')
    args = get_edge_classification_args()

    # ripresa: se ogni seed richiesto ha gia' il suo json, non serve nemmeno caricare i dati.
    # Su una finestra grande il caricamento e la costruzione del sampler costano minuti.
    if args.skip_completed:
        attesi = [SAVED_METRICS / args.model_name / args.dataset_name /
                  f'{args.model_name}_edgecls_seed{r}{args.suffix}.json' for r in range(args.num_runs)]
        if all(f.exists() for f in attesi):
            print(f'[ripresa] tutti i {args.num_runs} seed di {args.model_name}{args.suffix} '
                  f'su {args.dataset_name} sono gia completati: nulla da fare')
            sys.exit()

    node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data = \
        get_edge_classification_data(dataset_name=args.dataset_name, val_ratio=args.val_ratio,
                                     test_ratio=args.test_ratio)

    # One sampler for every phase. find_neighbors_before() cuts strictly on the target timestamp,
    # so a training sample at time t only ever reaches edges older than t, which all belong to the
    # training split anyway: building the sampler on full_data cannot leak the future.
    # See verify_temporal_leakage.py for the empirical check.
    full_neighbor_sampler = get_neighbor_sampler(data=full_data, sample_neighbor_strategy=args.sample_neighbor_strategy,
                                                 time_scaling_factor=args.time_scaling_factor, seed=1)

    train_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(train_data.src_node_ids))),
                                                batch_size=args.batch_size, shuffle=False)
    val_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(val_data.src_node_ids))),
                                              batch_size=args.batch_size, shuffle=False)
    test_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(test_data.src_node_ids))),
                                               batch_size=args.batch_size, shuffle=False)

    val_metric_all_runs, test_metric_all_runs = [], []

    for run in range(args.num_runs):

        set_random_seed(seed=run)
        args.seed = run
        args.save_model_name = f'{args.model_name}_edgecls_seed{args.seed}{args.suffix}'

        # ripresa dopo un'interruzione: se questo seed ha gia' prodotto il suo json, saltalo.
        # Le sessioni cloud cadono per limiti di durata o disconnessioni, e senza questo
        # controllo il riavvio di una fase rifarebbe da capo anche le run gia' concluse.
        done_marker = SAVED_METRICS / args.model_name / args.dataset_name / f'{args.save_model_name}.json'
        if args.skip_completed and done_marker.exists():
            print(f'[ripresa] {args.save_model_name} gia completato, salto')
            with open(done_marker) as f:
                previous = json.load(f)
            val_metric_all_runs.append({k: float(v) for k, v in previous.get('validate metrics', {}).items()})
            test_metric_all_runs.append({k: float(v) for k, v in previous.get('test metrics', {}).items()})
            continue

        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
        log_folder = LOGS / args.model_name / args.dataset_name / args.save_model_name
        log_folder.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_folder / f"{time.time()}.log")
        fh.setLevel(logging.DEBUG)
        ch = logging.StreamHandler()
        ch.setLevel(logging.WARNING)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(ch)

        run_start_time = time.time()
        logger.info(f"********** Run {run + 1} starts. **********")
        logger.info(f'configuration is {args}')

        dynamic_backbone = build_backbone(args, node_raw_features, edge_raw_features,
                                          full_neighbor_sampler, train_data)
        edge_classifier = EdgeClassifier(node_feat_dim=node_raw_features.shape[1],
                                         edge_feat_dim=edge_raw_features.shape[1],
                                         hidden_dim=args.classifier_hidden_dim,
                                         dropout=args.dropout,
                                         use_edge_features=not args.no_edge_features)
        model = nn.Sequential(dynamic_backbone, edge_classifier)
        logger.info(f'model name: {args.model_name}, #parameters: {get_parameter_sizes(model)}')

        # trained end to end: freezing the backbone would leave the graph representation shaped by
        # a link-prediction objective that has nothing to do with fraud
        optimizer = create_optimizer(model=model, optimizer_name=args.optimizer,
                                     learning_rate=args.learning_rate, weight_decay=args.weight_decay)
        model = convert_to_gpu(model, device=args.device)
        edge_raw_features_torch = torch.from_numpy(edge_raw_features.astype(np.float32)).to(args.device)

        save_model_folder = str(SAVED_MODELS / args.model_name / args.dataset_name / args.save_model_name)
        # con --skip_completed la cartella va preservata: contiene lo stato di ripresa e il
        # miglior checkpoint. Ripulirla solo quando si vuole davvero ricominciare da zero.
        if not args.skip_completed:
            shutil.rmtree(save_model_folder, ignore_errors=True)
        os.makedirs(save_model_folder, exist_ok=True)
        early_stopping = EarlyStopping(patience=args.patience, save_model_folder=save_model_folder,
                                       save_model_name=args.save_model_name, logger=logger,
                                       model_name=args.model_name)

        # with ~0.15% positives an unweighted BCE collapses to predicting the majority class
        num_pos = float(train_data.labels.sum())
        num_neg = float(len(train_data.labels) - num_pos)
        pos_weight = num_neg / max(num_pos, 1.0) if args.pos_weight == 'auto' else float(args.pos_weight)
        logger.info(f'positives in train: {int(num_pos)} / {len(train_data.labels)}, pos_weight={pos_weight:.1f}')
        loss_func = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=args.device))

        best_val_loss, best_val_metrics = None, None

        # ripresa per epoca: le sessioni cloud cadono a meta' di una run, e senza questo
        # ripartirebbe dall'epoca 1 buttando via anche un'ora di training.
        # La memoria dei modelli memory-based viene reinizializzata a ogni epoca, quindi
        # riprendere da un confine di epoca e' pulito per tutte le architetture.
        resume_path = Path(save_model_folder) / f'{args.save_model_name}_resume.pt'
        start_epoch = 0
        if args.skip_completed and resume_path.exists():
            state = torch_load_trusted(resume_path, map_location=args.device)
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            early_stopping.best_metrics = state['best_metrics']
            early_stopping.counter = state['counter']
            start_epoch = state['epoch']
            print(f"[ripresa] {args.save_model_name}: riparto dall'epoca {start_epoch + 1}, "
                  f"miglior AP finora {state['best_metrics'].get('average_precision', float('nan')):.4f}")

        for epoch in range(start_epoch, args.num_epochs):

            model.train()
            if args.model_name in ['DyRep', 'TGAT', 'TGN', 'CAWN', 'TCL', 'GraphMixer', 'DyGFormer']:
                model[0].set_neighbor_sampler(full_neighbor_sampler)
            if args.model_name in ['JODIE', 'DyRep', 'TGN']:
                model[0].memory_bank.__init_memory_bank__()

            train_losses, train_y_trues, train_y_predicts = [], [], []
            train_idx_data_loader_tqdm = tqdm(train_idx_data_loader, ncols=120)
            for batch_idx, train_data_indices in enumerate(train_idx_data_loader_tqdm):
                train_data_indices = train_data_indices.numpy()
                batch_src_node_ids, batch_dst_node_ids, batch_node_interact_times, batch_edge_ids, batch_labels = \
                    train_data.src_node_ids[train_data_indices], train_data.dst_node_ids[train_data_indices], \
                    train_data.node_interact_times[train_data_indices], train_data.edge_ids[train_data_indices], \
                    train_data.labels[train_data_indices]

                batch_src_node_embeddings, batch_dst_node_embeddings = compute_backbone_embeddings(
                    model_name=args.model_name, backbone=model[0], src_node_ids=batch_src_node_ids,
                    dst_node_ids=batch_dst_node_ids, node_interact_times=batch_node_interact_times,
                    edge_ids=batch_edge_ids, num_neighbors=args.num_neighbors, time_gap=args.time_gap)

                batch_edge_features = edge_raw_features_torch[torch.from_numpy(batch_edge_ids)]
                logits = model[1](batch_src_node_embeddings, batch_dst_node_embeddings, batch_edge_features)
                labels = torch.from_numpy(batch_labels).float().to(logits.device)

                loss = loss_func(input=logits, target=labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())
                train_y_trues.append(labels.detach())
                train_y_predicts.append(logits.detach().sigmoid())

                train_idx_data_loader_tqdm.set_description(
                    f'Epoch: {epoch + 1}, batch {batch_idx + 1}, loss: {loss.item():.4f}')

                if args.model_name in ['JODIE', 'DyRep', 'TGN']:
                    model[0].memory_bank.detach_memory_bank()

            # scored once over the whole epoch, never averaged per batch
            train_metrics = get_edge_classification_metrics(
                predicts=torch.cat(train_y_predicts, dim=0), labels=torch.cat(train_y_trues, dim=0))

            val_loss, val_metrics = evaluate_model_edge_classification(
                model_name=args.model_name, model=model, neighbor_sampler=full_neighbor_sampler,
                evaluate_idx_data_loader=val_idx_data_loader, evaluate_data=val_data,
                edge_raw_features=edge_raw_features_torch, loss_func=loss_func,
                num_neighbors=args.num_neighbors, time_gap=args.time_gap)

            logger.info(f'Epoch: {epoch + 1}, train loss: {np.mean(train_losses):.4f}, '
                        f'train AP: {train_metrics["average_precision"]:.4f}, '
                        f'val loss: {val_loss:.4f}, val AP: {val_metrics["average_precision"]:.4f}')
            for metric_name, metric_value in val_metrics.items():
                logger.info(f'validate {metric_name}, {metric_value:.4f}')

            if best_val_metrics is None or val_metrics['average_precision'] > best_val_metrics['average_precision']:
                best_val_loss, best_val_metrics = val_loss, val_metrics

            # selection on average precision alone: EarlyStopping requires every listed metric to
            # improve at once, which with several correlated metrics stops far too early
            early_stop = early_stopping.step([('average_precision', val_metrics['average_precision'], True)], model)

            # stato di ripresa, riscritto a ogni epoca: costa pochi MB e salva ore di calcolo
            # float() sui valori: gli scalari numpy rendono il file illeggibile a torch>=2.6,
            # che di default carica con weights_only=True
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'epoch': epoch + 1,
                        'best_metrics': {k: float(v) for k, v in early_stopping.best_metrics.items()},
                        'counter': early_stopping.counter}, resume_path)

            if early_stop:
                logger.info(f'early stopping at epoch {epoch + 1}')
                break

        early_stopping.load_checkpoint(model)

        # Memory-based models carry state forward in time. The restored checkpoint already holds the
        # memory as it stood at the end of the best epoch's validation pass, so replaying validation
        # would rewind the clock and trip the monotonicity assertion in MemoryUpdater. Reuse the
        # metrics recorded at that epoch instead, and evaluate only the test split, which lies
        # strictly after validation in time. Stateless models (DyGFormer, TGAT, TCL, GraphMixer)
        # are re-evaluated normally.
        if args.model_name in ['JODIE', 'DyRep', 'TGN']:
            val_loss, val_metrics = best_val_loss, best_val_metrics
        else:
            val_loss, val_metrics = evaluate_model_edge_classification(
                model_name=args.model_name, model=model, neighbor_sampler=full_neighbor_sampler,
                evaluate_idx_data_loader=val_idx_data_loader, evaluate_data=val_data,
                edge_raw_features=edge_raw_features_torch, loss_func=loss_func,
                num_neighbors=args.num_neighbors, time_gap=args.time_gap)
        test_loss, test_metrics, test_predicts, test_labels = evaluate_model_edge_classification(
            model_name=args.model_name, model=model, neighbor_sampler=full_neighbor_sampler,
            evaluate_idx_data_loader=test_idx_data_loader, evaluate_data=test_data,
            edge_raw_features=edge_raw_features_torch, loss_func=loss_func,
            num_neighbors=args.num_neighbors, time_gap=args.time_gap, return_predictions=True)

        logger.info(f'final validate loss: {val_loss:.4f}')
        for metric_name, metric_value in val_metrics.items():
            logger.info(f'validate {metric_name}, {metric_value:.4f}')
        logger.info(f'final test loss: {test_loss:.4f}')
        for metric_name, metric_value in test_metrics.items():
            logger.info(f'test {metric_name}, {metric_value:.4f}')
        logger.info(f'Run {run + 1} cost {time.time() - run_start_time:.2f} seconds.')

        val_metric_all_runs.append(val_metrics)
        test_metric_all_runs.append(test_metrics)

        save_result_folder = str(SAVED_METRICS / args.model_name / args.dataset_name)
        os.makedirs(save_result_folder, exist_ok=True)
        # le predizioni per riga servono al bootstrap appaiato di compare_models.py
        np.savez_compressed(os.path.join(save_result_folder, f"{args.save_model_name}_test_predictions.npz"),
                            predicts=test_predicts, labels=test_labels)
        with open(os.path.join(save_result_folder, f"{args.save_model_name}.json"), 'w') as f:
            json.dump({'args': {k: str(v) for k, v in vars(args).items()},
                       'validate metrics': {k: round(float(v), 4) for k, v in val_metrics.items()},
                       'test metrics': {k: round(float(v), 4) for k, v in test_metrics.items()}}, f, indent=4)

        if run < args.num_runs - 1:
            logger.removeHandler(fh)
            logger.removeHandler(ch)

    if test_metric_all_runs:
        print(f'\nmetriche su {len(test_metric_all_runs)} run:')
        for metric_name in test_metric_all_runs[0].keys():
            values = [m[metric_name] for m in test_metric_all_runs]
            std = np.std(values, ddof=1) if len(values) > 1 else 0.0
            print(f'  test {metric_name}: {np.mean(values):.4f} +/- {std:.4f}')

    sys.exit()
