#!/bin/bash
# Dress rehearsal of the cloud protocol on a reduced window with minimal budgets.
# It produces no scientific results: it checks that every code path of the protocol works
# before committing hours of GPU time.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAIN="$ROOT/code/experiments/train_edge_classification.py"
DS=ibmcards_rehearsal
set -x

# phase 1: hyper-parameter search (2 configurations, 1 epoch)
for PW in auto 100; do
  python3 "$TRAIN" --dataset_name $DS --model_name DyGFormer --learning_rate 3e-4 --pos_weight $PW \
      --num_epochs 1 --patience 1 --num_runs 1 --gpu -1 --suffix "_hp_pw${PW}"
done
python3 "$ROOT/code/experiments/select_best_config.py" --model_name DyGFormer --dataset_name $DS --pattern hp_

# phase 2: final multi-seed run with the winning configuration
BEST=$(python3 "$ROOT/code/experiments/select_best_config.py" --model_name DyGFormer --dataset_name $DS --pattern hp_ --quiet)
python3 "$TRAIN" --dataset_name $DS --model_name DyGFormer $BEST \
    --num_epochs 1 --patience 1 --num_runs 2 --gpu -1 --suffix _full

# phase 4: baselines, including TGN to check the crash fix
python3 "$TRAIN" --dataset_name $DS --model_name TGN --num_layers 1 --num_neighbors 10 \
    --num_epochs 2 --patience 2 --num_runs 2 --gpu -1 --suffix _full
python3 "$TRAIN" --dataset_name $DS --model_name TGAT --num_layers 1 --num_neighbors 20 \
    --num_epochs 2 --patience 2 --num_runs 2 --gpu -1 --suffix _full
for S in 0 1; do python3 "$ROOT/code/experiments/train_gbdt_baseline.py" --dataset_name $DS --seed $S; done

# phase 5: analysis
python3 "$ROOT/code/experiments/collect_results.py"
python3 "$ROOT/code/experiments/compare_models.py" --dataset_name $DS --n_boot 500
