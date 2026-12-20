# Credit Card Fraud Detection using Dynamic Graphs

Code of the master's thesis *DyGFormer for Credit Card Fraud Detection in Continuous-Time Dynamic
Graphs* (Data Science for Economics, Università degli Studi di Milano, A.Y. 2025/2026).

Every transaction is a timestamped edge between a card and a merchant, and the task is to classify
the edge as fraudulent or not. This is **edge classification** on continuous-time dynamic graphs,
a task missing from the library this work builds on: it is implemented here and used to compare
DyGFormer, TGN, TGAT, GraphMixer and a GBDT baseline on the IBM Credit Card Transactions dataset.

The full thesis is in [`Ettore_Oteri_thesis.pdf`](Ettore_Oteri_thesis.pdf).

## Structure

```
.
├── dyglib/                    original DyGLib code
├── code/                      code written for this thesis
└── Ettore_Oteri_thesis.pdf    the thesis
```

### `dyglib/`

The temporal backbones and utilities of [DyGLib](https://github.com/yule-BUAA/DyGLib) (Yu et al.,
*Towards Better Dynamic Graph Learning: New Architecture and Unified Library*, NeurIPS 2023),
reorganised as a package:

| File | Origin in DyGLib |
|---|---|
| `models/` (CAWN, DyGFormer, GraphMixer, MemoryModel, TCL, TGAT, modules) | `models/` |
| `data/loader.py` | `utils/DataLoader.py` |
| `data/sampling.py` | `utils/utils.py` (neighbour sampling) |
| `training/helpers.py` | `utils/utils.py` (seeding, optimiser, utilities) |
| `training/early_stopping.py` | `utils/EarlyStopping.py` |

The code is the original one. Apart from the imports, there are only two changes:

- **`max_neighbors`** in `NeighborSampler` (`data/sampling.py`) and in its call from
  `models/DyGFormer.py`: DyGFormer retrieves only the last `L - 1` interactions of each node, the
  only ones its input sequence keeps. The output is identical; only the work done changes.
- **`torch_load_trusted`** in `training/helpers.py`, used by `training/early_stopping.py`: since
  PyTorch 2.6, `torch.load` rejects by default checkpoints that contain numpy objects.

EdgeBank, negative sampling and the link prediction and node classification scripts are not
included, since this task does not use them.

### `code/`

```
code/
├── paths.py               project paths, independent of the working directory
├── dataset/
│   ├── preprocess_ibmcards.py   converts the IBM CSV into the DyGLib format
│   └── edge_classification.py   chronological train / validation / test split
├── models/
│   ├── edge_classifier.py       edge classification head
│   └── factory.py               builds the backbone from the configuration
├── training/config.py     command-line arguments
├── evaluation/            metrics for imbalanced data and evaluator
├── experiments/
│   ├── train_edge_classification.py   training of the graph models
│   ├── train_gbdt_baseline.py         GBDT baseline on causal aggregate features
│   ├── verify_temporal_leakage.py     temporal leakage checks
│   ├── select_best_config.py          hyper-parameter selection on validation
│   ├── collect_results.py             summary table, averaged over seeds
│   ├── compare_models.py              model comparison with a paired bootstrap
│   ├── predict.py                     inference from a saved checkpoint
│   └── run_status.py                  status of the protocol runs
├── scripts/               protocol execution, locally and on a remote GPU
├── notebooks/             notebook for running on Kaggle
└── results/metrics/       metrics of every run reported in the thesis
```

## Quick start

```bash
pip install -r requirements.txt
```

Download the **IBM Credit Card Transactions** dataset (`card_transaction.v1.csv`) and place it in
`data/raw/ibm/`. It is distributed in IBM's [TabFormer](https://github.com/IBM/TabFormer)
repository (Padhi et al., ICASSP 2021), from which only the data is used here.

```bash
python code/dataset/preprocess_ibmcards.py --start 2019-08 --end 2019-10 --name ibmcards_3m
python code/experiments/train_edge_classification.py --dataset_name ibmcards_3m --model_name DyGFormer --gpu -1
python code/experiments/train_gbdt_baseline.py --dataset_name ibmcards_3m
python code/experiments/verify_temporal_leakage.py --dataset_name ibmcards_3m
python code/experiments/collect_results.py
```

The full protocol of the thesis (hyper-parameter search, 5 seeds, ablations and baselines) is in
`code/scripts/run_cloud.sh`.

## Caveats on the data

The dataset is synthetic and contains two artefacts that distort the results if ignored: fraud
labels stop on **2019-10-27**, and the Sunday fraud rate is **75 times** lower than the Friday one.
The converter handles them with `--cutoff` and `--drop-dow`. The full analysis is in Section 3.2
of the thesis.

## License

MIT. The code in `dyglib/` is by Yu Le (2023) and keeps its copyright notice, reported in
[LICENSE](LICENSE) together with the one for the code in `code/`.
