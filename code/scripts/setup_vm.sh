#!/bin/bash
#
# Preparazione e avvio del protocollo su una GPU affittata (RunPod, Vast.ai, Lambda...).
#
# A differenza dei notebook gratuiti, qui non ci sono limiti di sessione: si lancia una volta
# dentro tmux, ci si disconnette, e il lavoro prosegue fino alla fine.
#
#     bash code/scripts/setup_vm.sh
#
# Al termine i risultati sono in code/results/ e l'archivio pronto in /workspace/RISULTATI.tar.gz
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "=============================================="
echo " Preparazione ambiente"
echo "=============================================="

python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'nessuna GPU')" || {
  echo "torch non disponibile: installa prima le dipendenze"; exit 1; }

echo
echo "installazione dipendenze mancanti..."
pip install -q --no-input scikit-learn pandas tqdm 2>&1 | tail -2 || true

echo
echo "=============================================="
echo " Dataset"
echo "=============================================="

CSV=$(find / -name "card_transaction*.csv" -size +1G 2>/dev/null | head -1)

if [ -z "$CSV" ]; then
  ARCH=$(find / \( -name "*.tgz" -o -name "*transaction*.tar.gz" \) -size +100M 2>/dev/null | head -1)
  if [ -n "$ARCH" ]; then
    echo "estrazione di $ARCH ..."
    mkdir -p "$ROOT/data/raw/ibm"
    tar xzf "$ARCH" -C "$ROOT/data/raw/ibm"
    CSV=$(find "$ROOT/data/raw/ibm" -name "card_transaction*.csv" | head -1)
  fi
fi

if [ -z "$CSV" ]; then
  cat <<'MSG'

Dataset non trovato. Tre modi per portarlo qui:

  1) Da Kaggle con la CLI (il piu' rapido):
       pip install kaggle
       mkdir -p ~/.kaggle && nano ~/.kaggle/kaggle.json     # incolla il token da kaggle.com/settings
       chmod 600 ~/.kaggle/kaggle.json
       kaggle datasets download -d TUO_UTENTE/dataset -p data/raw/ibm --unzip

  2) Caricando il file dall'interfaccia web del servizio, in data/raw/ibm/

  3) Da un URL diretto:
       wget -O data/raw/ibm/card_transaction.v1.csv "URL"

Poi rilancia questo script.
MSG
  exit 1
fi

export RAW_CSV="$CSV"
echo "dataset: $RAW_CSV ($(du -h "$CSV" | cut -f1))"

echo
echo "=============================================="
echo " Avvio del protocollo in tmux"
echo "=============================================="

command -v tmux >/dev/null || { echo "installo tmux..."; apt-get update -qq && apt-get install -y -qq tmux; }

# Il file viene scritto con le variabili gia' espanse (heredoc non quotato): un heredoc quotato
# piu' sed si era rivelato fragile, e la sessione tmux non ereditava RAW_CSV.
# Ogni fase e' seguita da un controllo: se fallisce la catena si ferma, invece di proseguire a
# vuoto e dichiarare il lavoro concluso.
cat > /tmp/protocollo.sh <<INNER
set -x
cd "$ROOT"
export RAW_CSV="$RAW_CSV"

# ordine per priorita': 4 (le baseline richieste dal relatore) prima di 3 (piu' costosa);
# 3b e 2b sono facoltative
for FASE in 0 1 2 4 3 3b 2b 5; do
  echo "--- fase \$FASE ---"
  if ! bash code/scripts/run_cloud.sh \$FASE; then
    echo "FASE \$FASE FALLITA: mi fermo qui"
    break
  fi
done

tar czf /workspace/RISULTATI.tar.gz code/results/ 2>/dev/null || tar czf ~/RISULTATI.tar.gz code/results/
echo "PROTOCOLLO TERMINATO"
INNER

tmux kill-session -t tesi 2>/dev/null || true
tmux new-session -d -s tesi "bash /tmp/protocollo.sh 2>&1 | tee $ROOT/protocollo.log"

cat <<MSG

Avviato. Ora puoi chiudere il terminale e spegnere il computer.

  tmux attach -t tesi       vedere cosa sta facendo
  Ctrl+B poi D              staccarsi senza fermarlo
  tail -f protocollo.log    seguire l'avanzamento
  python code/experiments/run_status.py    quante run sono concluse

Ogni fase salta le run gia' fatte, quindi anche un riavvio della macchina non fa perdere lavoro.
Al termine trovi l'archivio dei risultati in /workspace/RISULTATI.tar.gz
MSG
