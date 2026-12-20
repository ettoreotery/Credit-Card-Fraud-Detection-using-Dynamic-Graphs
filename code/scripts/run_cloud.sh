#!/bin/bash
#
# Full experimental protocol for GPU (Kaggle / Colab).
#
# Split into independent phases because a Kaggle session lasts at most 12 hours: each phase can
# run on its own and picks up the results saved by the previous ones. Launch it with the phase
# number, or without arguments to run them all in sequence:
#
#     bash code/scripts/run_cloud.sh 1        # phase 1 only
#     bash code/scripts/run_cloud.sh          # all phases
#
# RESUMING AFTER AN INTERRUPTION: run exactly the same command again. Every invocation passes
# --skip_completed, so seeds that are already done are skipped without even reloading the data.
# A session that drops halfway costs only the run in progress, not the whole phase.
# `python code/experiments/run_status.py` lists what is done and what is missing.
#
# Times are for a T4 GPU. Phases 2 and 3 exceed the 12 hours of a Kaggle session: they must be
# run over several sessions, relying on the resume mechanism.
#
# Prerequisite: data/raw/ibm/card_transaction.v1.csv
#
# The methodological choices of this protocol address the limits of the preliminary results
# obtained locally:
#   - multiple seeds, because with ~0.16% positives a single run estimates nothing;
#   - a wider window, because 126 test positives give confidence intervals 2.4 times wider;
#   - a symmetric hyper-parameter search for DyGFormer and GBDT, because otherwise the comparison
#     measures tuning effort instead of architecture;
#   - an ablation on sequence length, which tests the history-horizon hypothesis instead of
#     leaving it as a conjecture;
#   - a paired bootstrap comparison, because point estimates alone cannot tell who wins.

set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PREP="$ROOT/code/dataset/preprocess_ibmcards.py"
TRAIN="$ROOT/code/experiments/train_edge_classification.py"
GBDT="$ROOT/code/experiments/train_gbdt_baseline.py"
PY=python

# on Kaggle/Colab the raw csv is read-only under /kaggle/input:
#     export RAW_CSV=/kaggle/input/<dataset>/card_transaction.v1.csv
RAW_ARG=""
[ -n "$RAW_CSV" ] && RAW_ARG="--raw $RAW_CSV"

MAIN=ibmcards_2019          # 2019-01 .. 2019-10-27, ~1.4M edges, ~2,000 positives
NODOW=ibmcards_2019_nodow   # same window without the day-of-week features
SEARCH=ibmcards_3m          # short window: the hyper-parameter search runs here, 3 times cheaper
SEEDS=5                     # seeds for the final runs on the main window
SEEDS_NODOW=3               # the window without day of week is a robustness check: 3 are enough
SEEDS_ABL=3                 # seeds for the ablations, which are more numerous
BATCH=500                   # on GPU a larger batch pays off, unlike on CPU

phase() { echo; echo "=============== PHASE $1: $2 ==============="; echo; }

# --------------------------------------------------------------------------------------------
run_phase_0() {
  phase 0 "data preparation (~15 min, CPU)"
  $PY "$PREP" $RAW_ARG --start 2019-01 --end 2019-10 --name $MAIN
  $PY "$PREP" $RAW_ARG --start 2019-01 --end 2019-10 --name $NODOW --drop-dow
  $PY "$PREP" $RAW_ARG --start 2019-08 --end 2019-10 --name $SEARCH
  $PY "$ROOT/code/experiments/verify_temporal_leakage.py" --dataset_name $MAIN
}

# --------------------------------------------------------------------------------------------
run_phase_1() {
  phase 1 "hyper-parameter search, selection on validation (~2 h)"
  # DyGFormer: learning rate and positive-class weight are the two parameters that matter most.
  # pos_weight=auto is ~744, which lets a handful of examples dominate the gradient.
  for LR in 1e-4 3e-4 1e-3; do
    for PW in auto 100; do
      $PY "$TRAIN" --skip_completed --dataset_name $SEARCH --model_name DyGFormer --batch_size $BATCH \
          --learning_rate $LR --pos_weight $PW --num_epochs 8 --patience 3 --num_runs 1 \
          --suffix "_hp_lr${LR}_pw${PW}"
    done
  done
  # GBDT: a grid of comparable size, so that a tuned model is not compared with an untuned one
  for LR in 0.02 0.05 0.1; do
    for LEAVES in 31 63; do
      $PY "$GBDT" --skip_completed --dataset_name $SEARCH --learning_rate $LR --max_leaf_nodes $LEAVES \
          --tag "hp_lr${LR}_lv${LEAVES}"
    done
  done
  $PY "$ROOT/code/experiments/select_best_config.py" --model_name DyGFormer --dataset_name $SEARCH --pattern hp_
}

# --------------------------------------------------------------------------------------------
run_phase_2() {
  phase 2 "main runs on the 2019 window (10 runs)"
  BEST=$($PY "$ROOT/code/experiments/select_best_config.py" --model_name DyGFormer \
         --dataset_name $SEARCH --pattern hp_ --quiet)
  echo "configuration selected on validation: ${BEST:-default}"

  # each invocation is a unit of resumption: if the session drops, rerun the phase and it
  # restarts from here, not from the beginning
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name DyGFormer --batch_size $BATCH $BEST \
      --num_epochs 15 --patience 3 --num_runs $SEEDS --suffix _full
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name DyGFormer --batch_size $BATCH $BEST \
      --no_edge_features --num_epochs 15 --patience 3 --num_runs $SEEDS --suffix _ablation
}

# --------------------------------------------------------------------------------------------
run_phase_2b() {
  phase 2b "robustness check on the window without the artefact (optional)"
  # Kept apart from phase 2 because it is not the main result: it checks that the conclusions
  # hold without the day-of-week artefact too. Run it only if GPU quota is left after phases 4
  # and 3.
  BEST=$($PY "$ROOT/code/experiments/select_best_config.py" --model_name DyGFormer \
         --dataset_name $SEARCH --pattern hp_ --quiet)
  $PY "$TRAIN" --skip_completed --dataset_name $NODOW --model_name DyGFormer --batch_size $BATCH $BEST \
      --num_epochs 15 --patience 3 --num_runs $SEEDS_NODOW --suffix _full
  $PY "$TRAIN" --skip_completed --dataset_name $NODOW --model_name DyGFormer --batch_size $BATCH $BEST \
      --no_edge_features --num_epochs 15 --patience 3 --num_runs $SEEDS_NODOW --suffix _ablation
}

# --------------------------------------------------------------------------------------------
run_phase_3() {
  phase 3 "sequence ablation 32-128: the testable part of the central hypothesis"
  # Checks whether the gap with the baselines depends on the visible history horizon.
  # patch_size grows with the sequence to keep the number of Transformer tokens constant:
  # exactly the patching mechanism proposed in the DyGFormer paper.
  BEST=$($PY "$ROOT/code/experiments/select_best_config.py" --model_name DyGFormer \
         --dataset_name $SEARCH --pattern hp_ --quiet)
  for CFG in "32 1" "64 2" "128 4"; do
    set -- $CFG
    $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name DyGFormer --batch_size $BATCH $BEST \
        --max_input_sequence_length $1 --patch_size $2 \
        --num_epochs 15 --patience 3 --num_runs $SEEDS_ABL --suffix "_seq$1"
  done
}

# --------------------------------------------------------------------------------------------
run_phase_3b() {
  phase 3b "long sequences 256 and 512 (expensive: the Transformer cost grows with the sequence)"
  # Run only if phase 3 shows an increasing trend worth extending.
  BEST=$($PY "$ROOT/code/experiments/select_best_config.py" --model_name DyGFormer \
         --dataset_name $SEARCH --pattern hp_ --quiet)
  for CFG in "256 8" "512 16"; do
    set -- $CFG
    $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name DyGFormer --batch_size $BATCH $BEST \
        --max_input_sequence_length $1 --patch_size $2 \
        --num_epochs 15 --patience 3 --num_runs $SEEDS_ABL --suffix "_seq$1"
  done
}

# --------------------------------------------------------------------------------------------
run_phase_4() {
  phase 4 "baselines requested by the supervisor, $SEEDS seeds (~4 h)"
  # TGN keeps a persistent state per node: it is the most informative comparison for the
  # history-horizon hypothesis.
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name TGN --num_layers 1 --num_neighbors 10 \
      --batch_size $BATCH --num_epochs 20 --patience 4 --num_runs $SEEDS --suffix _full
  # 1-layer TGAT: measured locally as 16 times faster than the 2-layer one (137 ms/batch vs
  # 2190) and also more accurate (AP 0.0542 vs 0.0419). The recursive 2-layer expansion leads to
  # 4,000 embeddings per batch with no gain.
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name TGAT --num_layers 1 --num_neighbors 20 \
      --batch_size $BATCH --num_epochs 20 --patience 4 --num_runs $SEEDS --suffix _full
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name GraphMixer --num_neighbors 20 \
      --batch_size $BATCH --num_epochs 20 --patience 4 --num_runs $SEEDS --suffix _full

  # GBDT with the winning configuration of phase 1, on the same seeds
  for S in $(seq 0 $((SEEDS - 1))); do
    for DS in $MAIN $NODOW; do
      $PY "$GBDT" --skip_completed --dataset_name $DS --seed $S
    done
    $PY "$GBDT" --skip_completed --dataset_name $MAIN --seed $S --drop_dow
    $PY "$GBDT" --skip_completed --dataset_name $MAIN --seed $S --no_engineered
  done
}

# --------------------------------------------------------------------------------------------
run_phase_6() {
  phase 6 "follow-up on TGN, the best-performing model"
  # TGN won (AP 0.466 vs 0.282 for DyGFormer) with default values, while DyGFormer had received a
  # search over 6 configurations. The comparison is therefore skewed against TGN: these runs
  # rebalance it and check whether the conclusions drawn on DyGFormer also hold for the winner.

  # 6a. hyper-parameter search for TGN, on the short window as for the others
  for LR in 1e-4 3e-4 1e-3; do
    for PW in auto 100; do
      $PY "$TRAIN" --skip_completed --dataset_name $SEARCH --model_name TGN --num_layers 1 \
          --num_neighbors 10 --batch_size $BATCH --learning_rate $LR --pos_weight $PW \
          --num_epochs 10 --patience 3 --num_runs 1 --suffix "_hp_lr${LR}_pw${PW}"
    done
  done

  # 6b. does the ablation on the event features hold for TGN too?
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name TGN --num_layers 1 \
      --num_neighbors 10 --batch_size $BATCH --no_edge_features \
      --num_epochs 20 --patience 4 --num_runs $SEEDS --suffix _ablation

  # 6c. does TGN hold up without the day-of-week artefact?
  $PY "$TRAIN" --skip_completed --dataset_name $NODOW --model_name TGN --num_layers 1 \
      --num_neighbors 10 --batch_size $BATCH \
      --num_epochs 20 --patience 4 --num_runs $SEEDS_NODOW --suffix _full
}

# --------------------------------------------------------------------------------------------
run_phase_3c() {
  phase 3c "seeds 3 and 4 for the sequence length ablation"
  # Brings seq32/64/128 from 3 to 5 seeds: the result is negative (no increasing trend) and
  # deserves the same statistical robustness as the others.
  BEST=$($PY "$ROOT/code/experiments/select_best_config.py" --model_name DyGFormer \
         --dataset_name $SEARCH --pattern hp_ --quiet)
  for CFG in "32 1" "64 2" "128 4"; do
    set -- $CFG
    $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name DyGFormer --batch_size $BATCH $BEST \
        --max_input_sequence_length $1 --patch_size $2 \
        --num_epochs 15 --patience 3 --num_runs $SEEDS --suffix "_seq$1"
  done
}

# --------------------------------------------------------------------------------------------
run_phase_5() {
  phase 5 "final analysis (minutes)"
  $PY "$ROOT/code/experiments/collect_results.py"
  for DS in $MAIN $NODOW; do
    $PY "$ROOT/code/experiments/compare_models.py" --dataset_name $DS --n_boot 2000
  done
  $PY "$ROOT/code/experiments/verify_temporal_leakage.py" --dataset_name $MAIN
}

# --------------------------------------------------------------------------------------------
# Recommended order: 0, 1, 2, 4, 3, 2b, 5
# Phase 4 comes before 3 because it produces the comparison with the baselines, which the thesis
# explicitly requires; phase 3 tests a hypothesis and is more expensive; 2b is optional.
if [ -n "$1" ]; then
  "run_phase_$1"
else
  for i in 0 1 2 4 3 6 2b 3c 3b 5; do "run_phase_$i"; done
fi
echo; echo "done."
