#!/bin/bash
# Remaining local runs on the 2019-08 .. 2019-10-27 window.
#
# Ordered by decreasing value: TGN has no test result yet (it crashed before the fix), then the
# reruns that produce per-row predictions (without which compare_models.py has nothing to
# compare), then the window without the artefact, and finally 2-layer TGAT, the most expensive
# and least informative.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAIN="$ROOT/code/experiments/train_edge_classification.py"
set -x

# 1. TGN: no existing test result (~30 min)
python3 "$TRAIN" --dataset_name ibmcards_3m --model_name TGN --num_layers 1 --num_neighbors 10 \
    --num_epochs 15 --patience 3 --num_runs 1 --gpu -1 --suffix _full

# 2-3. reruns to obtain the predictions needed by the bootstrap (~3.2 h)
python3 "$TRAIN" --dataset_name ibmcards_3m --model_name TGAT --num_layers 1 --num_neighbors 20 \
    --num_epochs 15 --patience 3 --num_runs 1 --gpu -1 --suffix _full
python3 "$TRAIN" --dataset_name ibmcards_3m --model_name DyGFormer \
    --num_epochs 6 --patience 2 --num_runs 1 --gpu -1 --suffix _full
python3 "$TRAIN" --dataset_name ibmcards_3m --model_name DyGFormer --no_edge_features \
    --num_epochs 6 --patience 2 --num_runs 1 --gpu -1 --suffix _ablation

# 4-5. window without the day-of-week artefact (~4.4 h)
python3 "$TRAIN" --dataset_name ibmcards_3m_nodow --model_name DyGFormer \
    --num_epochs 6 --patience 2 --num_runs 1 --gpu -1 --suffix _full
python3 "$TRAIN" --dataset_name ibmcards_3m_nodow --model_name DyGFormer --no_edge_features \
    --num_epochs 6 --patience 2 --num_runs 1 --gpu -1 --suffix _ablation

# 6. TGAT in the full DyGLib configuration, the most expensive (~4.3 h)
python3 "$TRAIN" --dataset_name ibmcards_3m --model_name TGAT --num_layers 2 --num_neighbors 20 \
    --num_epochs 4 --patience 2 --num_runs 1 --gpu -1 --suffix _2layer

python3 "$ROOT/code/experiments/collect_results.py"
python3 "$ROOT/code/experiments/compare_models.py" --dataset_name ibmcards_3m --n_boot 2000
python3 "$ROOT/code/experiments/compare_models.py" --dataset_name ibmcards_3m_nodow --n_boot 2000
