#!/usr/bin/env bash
# Re-score the per-year bpb sets for every model, now saving per-document NLL
# (data/eval/bpb_by_year/scores/<run>/<lang>.parquet) for the OCR covariate regression (TASKS Phase 5).
# Same frozen sets (sha256 in each bpb_by_year.json) and checkpoints as the reported curves; the yearly
# numbers must come out unchanged. Run on the 5080 inside tmux:
#   ssh gpu 'wsl -d Ubuntu -- bash -s' < scripts/rescore_docs.sh     (starts tmux session "rescore")
set -euo pipefail
cd "$HOME/1939"
mkdir -p logs
PY="$HOME/miniconda3/envs/torch-gpu/bin/python"
LOG=logs/rescore_docs.log
if [ "${1:-}" != "--inner" ]; then
  tmux new -d -s rescore "bash scripts/rescore_docs.sh --inner"
  tmux ls
  exit 0
fi
{
  echo "== start $(date -Is) $(git log -1 --format=%h)"
  for run in main_s335m gru_50m lstm_50m rnn_50m; do
    echo "== $run $(date -Is) GPU $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C"
    "$PY" -u -m src.eval.bpb_by_year --run "$run" --checkpoint step_045776.pt
  done
  echo "== ngram_kn5 $(date -Is)"
  "$PY" -u -m src.eval.bpb_by_year --kenlm ngram_kn5
  echo "== done $(date -Is)"
} >> "$LOG" 2>&1
