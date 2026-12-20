#!/bin/bash
# Run locali rimanenti sulla finestra 2019-08 .. 2019-10-27.
#
# Ordinate per valore decrescente: TGN non ha alcun risultato di test (era crashato prima della
# correzione), poi le riesecuzioni che producono le predizioni per riga (senza le quali
# compare_models.py non puo' confrontare nulla), poi la finestra senza artefatto, infine TGAT a
# 2 layer, che e' il piu' costoso e il meno informativo.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAIN="$ROOT/code/experiments/train_edge_classification.py"
set -x

# 1. TGN: nessun risultato di test esistente (~30 min)
python3 "$TRAIN" --dataset_name ibmcards_3m --model_name TGN --num_layers 1 --num_neighbors 10 \
    --num_epochs 15 --patience 3 --num_runs 1 --gpu -1 --suffix _full

# 2-3. riesecuzioni per ottenere le predizioni, necessarie al bootstrap (~3,2 h)
python3 "$TRAIN" --dataset_name ibmcards_3m --model_name TGAT --num_layers 1 --num_neighbors 20 \
    --num_epochs 15 --patience 3 --num_runs 1 --gpu -1 --suffix _full
python3 "$TRAIN" --dataset_name ibmcards_3m --model_name DyGFormer \
    --num_epochs 6 --patience 2 --num_runs 1 --gpu -1 --suffix _full
python3 "$TRAIN" --dataset_name ibmcards_3m --model_name DyGFormer --no_edge_features \
    --num_epochs 6 --patience 2 --num_runs 1 --gpu -1 --suffix _ablation

# 4-5. finestra senza l'artefatto del giorno della settimana (~4,4 h)
python3 "$TRAIN" --dataset_name ibmcards_3m_nodow --model_name DyGFormer \
    --num_epochs 6 --patience 2 --num_runs 1 --gpu -1 --suffix _full
python3 "$TRAIN" --dataset_name ibmcards_3m_nodow --model_name DyGFormer --no_edge_features \
    --num_epochs 6 --patience 2 --num_runs 1 --gpu -1 --suffix _ablation

# 6. TGAT nella configurazione DyGLib completa, il piu' costoso (~4,3 h)
python3 "$TRAIN" --dataset_name ibmcards_3m --model_name TGAT --num_layers 2 --num_neighbors 20 \
    --num_epochs 4 --patience 2 --num_runs 1 --gpu -1 --suffix _2layer

python3 "$ROOT/code/experiments/collect_results.py"
python3 "$ROOT/code/experiments/compare_models.py" --dataset_name ibmcards_3m --n_boot 2000
python3 "$ROOT/code/experiments/compare_models.py" --dataset_name ibmcards_3m_nodow --n_boot 2000
