#!/bin/bash
#
# Protocollo sperimentale completo per GPU (Kaggle / Colab).
#
# Diviso in fasi indipendenti perche' una sessione Kaggle dura al massimo 12 ore: ogni fase e'
# eseguibile da sola e riprende dai risultati salvati dalle precedenti. Lanciare con il numero
# di fase, oppure senza argomenti per eseguirle tutte in sequenza:
#
#     bash code/scripts/run_cloud.sh 1        # solo la fase 1
#     bash code/scripts/run_cloud.sh          # tutte
#
# RIPRESA DOPO UN'INTERRUZIONE: rilancia esattamente lo stesso comando. Ogni invocazione passa
# --skip_completed, quindi i seed gia' conclusi vengono saltati senza nemmeno ricaricare i dati.
# Una sessione caduta a meta' costa solo la run in corso, non l'intera fase.
# `python code/experiments/run_status.py` elenca cosa e' fatto e cosa manca.
#
# I tempi indicati sono per GPU T4. Le fasi 2 e 3 superano le 12 ore di una sessione Kaggle:
# vanno eseguite in piu' sessioni, sfruttando la ripresa.
#
# Prerequisito: data/raw/ibm/card_transaction.v1.csv
#
# Le scelte metodologiche di questo protocollo rispondono ai limiti dei risultati preliminari
# ottenuti in locale, documentati in docs/THESIS_PIPELINE.md sezione 7:
#   - seed multipli, perche' con ~0,16%% di positivi una singola run non stima nulla;
#   - finestra piu' ampia, perche' 126 positivi nel test danno intervalli di confidenza larghi
#     un fattore 2,4;
#   - ricerca di iperparametri simmetrica fra DyGFormer e GBDT, perche' altrimenti il confronto
#     misura lo sforzo di tuning invece dell'architettura;
#   - ablation sulla lunghezza di sequenza, che testa l'ipotesi sull'orizzonte di storia invece
#     di lasciarla come congettura;
#   - confronto con bootstrap appaiato, perche' le stime puntuali non bastano a dire chi vince.

set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PREP="$ROOT/code/dataset/preprocess_ibmcards.py"
TRAIN="$ROOT/code/experiments/train_edge_classification.py"
GBDT="$ROOT/code/experiments/train_gbdt_baseline.py"
PY=python

# su Kaggle/Colab il csv grezzo sta in sola lettura sotto /kaggle/input:
#     export RAW_CSV=/kaggle/input/<dataset>/card_transaction.v1.csv
RAW_ARG=""
[ -n "$RAW_CSV" ] && RAW_ARG="--raw $RAW_CSV"

MAIN=ibmcards_2019          # 2019-01 .. 2019-10-27, ~1,4M archi, ~2.000 positivi
NODOW=ibmcards_2019_nodow   # stessa finestra senza le feature di giorno della settimana
SEARCH=ibmcards_3m          # finestra corta: la ricerca di iperparametri gira qui, costa 3 volte meno
SEEDS=5                     # seed per le run finali sulla finestra principale
SEEDS_NODOW=3               # la finestra senza dow e' un controllo di robustezza: bastano 3
SEEDS_ABL=3                 # seed per le ablation, piu' numerose
BATCH=500                   # su GPU conviene un batch maggiore che su CPU

phase() { echo; echo "=============== FASE $1: $2 ==============="; echo; }

# --------------------------------------------------------------------------------------------
run_phase_0() {
  phase 0 "preparazione dei dati (~15 min, CPU)"
  $PY "$PREP" $RAW_ARG --start 2019-01 --end 2019-10 --name $MAIN
  $PY "$PREP" $RAW_ARG --start 2019-01 --end 2019-10 --name $NODOW --drop-dow
  $PY "$PREP" $RAW_ARG --start 2019-08 --end 2019-10 --name $SEARCH
  $PY "$ROOT/code/experiments/verify_temporal_leakage.py" --dataset_name $MAIN
}

# --------------------------------------------------------------------------------------------
run_phase_1() {
  phase 1 "ricerca iperparametri, selezione su validazione (~2 h)"
  # DyGFormer: learning rate e peso della classe positiva sono i due parametri che contano di piu'.
  # pos_weight=auto vale ~744 e rende il gradiente dominato da pochissimi esempi.
  for LR in 1e-4 3e-4 1e-3; do
    for PW in auto 100; do
      $PY "$TRAIN" --skip_completed --dataset_name $SEARCH --model_name DyGFormer --batch_size $BATCH \
          --learning_rate $LR --pos_weight $PW --num_epochs 8 --patience 3 --num_runs 1 \
          --suffix "_hp_lr${LR}_pw${PW}"
    done
  done
  # GBDT: griglia di dimensione comparabile, per non confrontare un modello tarato con uno non tarato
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
  phase 2 "run principali sulla finestra 2019 (10 run)"
  BEST=$($PY "$ROOT/code/experiments/select_best_config.py" --model_name DyGFormer \
         --dataset_name $SEARCH --pattern hp_ --quiet)
  echo "configurazione selezionata su validazione: ${BEST:-default}"

  # ogni invocazione e' una unita' di ripresa: se la sessione cade, si rilancia la fase e
  # riparte da qui, non dall'inizio
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name DyGFormer --batch_size $BATCH $BEST \
      --num_epochs 15 --patience 3 --num_runs $SEEDS --suffix _full
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name DyGFormer --batch_size $BATCH $BEST \
      --no_edge_features --num_epochs 15 --patience 3 --num_runs $SEEDS --suffix _ablation
}

# --------------------------------------------------------------------------------------------
run_phase_2b() {
  phase 2b "controllo di robustezza sulla finestra senza artefatto (facoltativo)"
  # Separata dalla fase 2 perche' non e' il risultato principale: serve a verificare che le
  # conclusioni reggano anche senza l'artefatto del giorno della settimana. Eseguirla solo se
  # avanza quota GPU dopo le fasi 4 e 3.
  BEST=$($PY "$ROOT/code/experiments/select_best_config.py" --model_name DyGFormer \
         --dataset_name $SEARCH --pattern hp_ --quiet)
  $PY "$TRAIN" --skip_completed --dataset_name $NODOW --model_name DyGFormer --batch_size $BATCH $BEST \
      --num_epochs 15 --patience 3 --num_runs $SEEDS_NODOW --suffix _full
  $PY "$TRAIN" --skip_completed --dataset_name $NODOW --model_name DyGFormer --batch_size $BATCH $BEST \
      --no_edge_features --num_epochs 15 --patience 3 --num_runs $SEEDS_NODOW --suffix _ablation
}

# --------------------------------------------------------------------------------------------
run_phase_3() {
  phase 3 "ablation sequenza 32-128: la parte accessibile dell'ipotesi centrale"
  # Verifica se il divario con le baseline dipende dall'orizzonte di storia visibile.
  # patch_size cresce con la sequenza per tenere costante il numero di token del Transformer:
  # e' esattamente il meccanismo di patching proposto nel paper DyGFormer.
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
  phase 3b "sequenze lunghe 256 e 512 (costose: il costo del Transformer cresce con la sequenza)"
  # Da eseguire solo se la 3 mostra un andamento crescente che vale la pena estendere.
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
  phase 4 "baseline richieste dal relatore, $SEEDS seed (~4 h)"
  # TGN mantiene uno stato persistente per nodo: e' il confronto piu' informativo rispetto
  # all'ipotesi sull'orizzonte di storia.
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name TGN --num_layers 1 --num_neighbors 10 \
      --batch_size $BATCH --num_epochs 20 --patience 4 --num_runs $SEEDS --suffix _full
  # TGAT a 1 layer: misurato in locale 16 volte piu' veloce di quello a 2 layer (137 ms/batch
  # contro 2190) e anche piu' accurato (AP 0,0542 contro 0,0419). L'espansione ricorsiva a 2 layer
  # porta a 4.000 embedding per batch senza guadagno.
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name TGAT --num_layers 1 --num_neighbors 20 \
      --batch_size $BATCH --num_epochs 20 --patience 4 --num_runs $SEEDS --suffix _full
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name GraphMixer --num_neighbors 20 \
      --batch_size $BATCH --num_epochs 20 --patience 4 --num_runs $SEEDS --suffix _full

  # GBDT con la configurazione vincente della fase 1, sugli stessi seed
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
  phase 6 "approfondimento su TGN, il modello risultato migliore"
  # TGN ha vinto (AP 0,466 contro 0,282 di DyGFormer) usando i valori di default, mentre DyGFormer
  # aveva ricevuto una ricerca di 6 configurazioni. Il confronto e' quindi asimmetrico a sfavore di
  # TGN: queste run lo riequilibrano e verificano se le conclusioni tratte su DyGFormer valgono
  # anche per il vincitore.

  # 6a. ricerca iperparametri per TGN, sulla finestra corta come per gli altri
  for LR in 1e-4 3e-4 1e-3; do
    for PW in auto 100; do
      $PY "$TRAIN" --skip_completed --dataset_name $SEARCH --model_name TGN --num_layers 1 \
          --num_neighbors 10 --batch_size $BATCH --learning_rate $LR --pos_weight $PW \
          --num_epochs 10 --patience 3 --num_runs 1 --suffix "_hp_lr${LR}_pw${PW}"
    done
  done

  # 6b. l'ablation sulle feature dell'evento vale anche per TGN?
  $PY "$TRAIN" --skip_completed --dataset_name $MAIN --model_name TGN --num_layers 1 \
      --num_neighbors 10 --batch_size $BATCH --no_edge_features \
      --num_epochs 20 --patience 4 --num_runs $SEEDS --suffix _ablation

  # 6c. TGN regge anche senza l'artefatto del giorno della settimana?
  $PY "$TRAIN" --skip_completed --dataset_name $NODOW --model_name TGN --num_layers 1 \
      --num_neighbors 10 --batch_size $BATCH \
      --num_epochs 20 --patience 4 --num_runs $SEEDS_NODOW --suffix _full
}

# --------------------------------------------------------------------------------------------
run_phase_3c() {
  phase 3c "seed 3 e 4 per l'ablation sulla lunghezza di sequenza"
  # Porta seq32/64/128 da 3 a 5 seed: il risultato e' negativo (nessun andamento crescente) e
  # merita la stessa solidita' statistica degli altri.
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
  phase 5 "analisi finale (minuti)"
  $PY "$ROOT/code/experiments/collect_results.py"
  for DS in $MAIN $NODOW; do
    $PY "$ROOT/code/experiments/compare_models.py" --dataset_name $DS --n_boot 2000
  done
  $PY "$ROOT/code/experiments/verify_temporal_leakage.py" --dataset_name $MAIN
}

# --------------------------------------------------------------------------------------------
# Ordine consigliato: 0, 1, 2, 4, 3, 2b, 5
# La fase 4 precede la 3 perche' produce il confronto con le baseline, che e' cio' che la tesi
# richiede esplicitamente; la 3 verifica un'ipotesi ed e' piu' costosa; la 2b e' facoltativa.
if [ -n "$1" ]; then
  "run_phase_$1"
else
  for i in 0 1 2 4 3 6 2b 3c 3b 5; do "run_phase_$i"; done
fi
echo; echo "completato."
