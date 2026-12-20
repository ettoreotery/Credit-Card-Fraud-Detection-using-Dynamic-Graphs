#!/bin/bash
#
# Set up and launch the protocol on a rented GPU (RunPod, Vast.ai, Lambda...).
#
# Unlike free notebooks, there are no session limits here: launch it once inside tmux,
# disconnect, and the work carries on until the end.
#
#     bash code/scripts/setup_vm.sh
#
# When it finishes, the results are in code/results/ and the archive in /workspace/results.tar.gz
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "=============================================="
echo " Environment setup"
echo "=============================================="

python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')" || {
  echo "torch not available: install the dependencies first"; exit 1; }

echo
echo "installing missing dependencies..."
pip install -q --no-input scikit-learn pandas tqdm 2>&1 | tail -2 || true

echo
echo "=============================================="
echo " Dataset"
echo "=============================================="

CSV=$(find / -name "card_transaction*.csv" -size +1G 2>/dev/null | head -1)

if [ -z "$CSV" ]; then
  ARCH=$(find / \( -name "*.tgz" -o -name "*transaction*.tar.gz" \) -size +100M 2>/dev/null | head -1)
  if [ -n "$ARCH" ]; then
    echo "extracting $ARCH ..."
    mkdir -p "$ROOT/data/raw/ibm"
    tar xzf "$ARCH" -C "$ROOT/data/raw/ibm"
    CSV=$(find "$ROOT/data/raw/ibm" -name "card_transaction*.csv" | head -1)
  fi
fi

if [ -z "$CSV" ]; then
  cat <<'MSG'

Dataset not found. Three ways to bring it here:

  1) From Kaggle with the CLI (the fastest):
       pip install kaggle
       mkdir -p ~/.kaggle && nano ~/.kaggle/kaggle.json     # paste the token from kaggle.com/settings
       chmod 600 ~/.kaggle/kaggle.json
       kaggle datasets download -d YOUR_USER/dataset -p data/raw/ibm --unzip

  2) By uploading the file through the provider's web interface, into data/raw/ibm/

  3) From a direct URL:
       wget -O data/raw/ibm/card_transaction.v1.csv "URL"

Then run this script again.
MSG
  exit 1
fi

export RAW_CSV="$CSV"
echo "dataset: $RAW_CSV ($(du -h "$CSV" | cut -f1))"

echo
echo "=============================================="
echo " Launching the protocol in tmux"
echo "=============================================="

command -v tmux >/dev/null || { echo "installing tmux..."; apt-get update -qq && apt-get install -y -qq tmux; }

# The file is written with the variables already expanded (unquoted heredoc): a quoted heredoc
# plus sed proved fragile, and the tmux session did not inherit RAW_CSV.
# Every phase is followed by a check: if it fails the chain stops, instead of running on empty
# and declaring the work finished.
cat > /tmp/protocol.sh <<INNER
set -x
cd "$ROOT"
export RAW_CSV="$RAW_CSV"

# priority order: 4 (the baselines requested by the supervisor) before 3 (more expensive);
# 3b and 2b are optional
for PHASE in 0 1 2 4 3 3b 2b 5; do
  echo "--- phase \$PHASE ---"
  if ! bash code/scripts/run_cloud.sh \$PHASE; then
    echo "PHASE \$PHASE FAILED: stopping here"
    break
  fi
done

tar czf /workspace/results.tar.gz code/results/ 2>/dev/null || tar czf ~/results.tar.gz code/results/
echo "PROTOCOL FINISHED"
INNER

tmux kill-session -t thesis 2>/dev/null || true
tmux new-session -d -s thesis "bash /tmp/protocol.sh 2>&1 | tee $ROOT/protocol.log"

cat <<MSG

Started. You can now close the terminal and turn off your computer.

  tmux attach -t thesis     see what it is doing
  Ctrl+B then D             detach without stopping it
  tail -f protocol.log      follow the progress
  python code/experiments/run_status.py    how many runs are done

Every phase skips the runs already done, so even a machine restart loses no work.
When it finishes, the results archive is in /workspace/results.tar.gz
MSG
