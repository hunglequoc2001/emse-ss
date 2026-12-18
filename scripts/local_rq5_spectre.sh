#!/bin/bash
# RQ5 SPECTRE retrains on lin1 (to_lin 12-18 01:50): run_scenario.py --stages clean_bl_spectre, one GPU per worker.
# Cells come from lin2 (no weights; poisoned/final holds only a DONE marker). For conf_dec cells asr_d.py fails by
# design (test_conf_dec.npz deleted): the worker logs it and moves on; ASR-D(train)/BLEU are in clean_bl_spectre/eval_*.json.
#   tmux new -d -s q0 'scripts/local_rq5_spectre.sh 0 codet5:fixed:0.0005 ...'
set -o pipefail
GPU=${1:?gpu}; shift
source ~/.emse_host.env
export HOST EMSE HF_HOME PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="$EMSE/cache/triton" TORCHINDUCTOR_CACHE_DIR="$EMSE/cache/inductor"
umask 027
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
for C in "$@"; do
  IFS=: read -r M A R <<< "$C"
  OUT="$EMSE/runs/$M/$A/$R/s42/clean_bl_spectre"
  [ -f "$OUT/ROW_DONE" ] && { echo "$C done already"; continue; }
  JOB="lin1-bl-$M-$A-$R"
  LOG="$EMSE/logs/rq5_spectre_${M}__${A}__${R}_lin1-g$GPU-$(date +%Y%m%d%H%M%S).out"
  echo "[$(date)] g$GPU: $C → $LOG"
  while :; do
    rc=0
    "$PYTHON" src/pipeline/run_scenario.py --model "$M" --attack "$A" --rate "$R" --seed 42 \
      --stages clean_bl_spectre --gpus "$GPU" --job_id "$JOB" >> "$LOG" 2>&1 || rc=$?
    [ "$rc" -eq 99 ] && { echo "[$(date)] $C checkpointed, resuming"; continue; }
    break
  done
  if [ -f "$OUT/ROW_DONE" ]; then echo "[$(date)] $C done (full ASR-D row)";
  elif [ -f "$OUT/eval_clean.json" ] && [ -f "$OUT/eval_triggered.json" ]; then echo "[$(date)] $C trained+evaluated; asr_d failed (rc $rc) as expected → hand row";
  else echo "[$(date)] $C FAILED before eval (rc $rc), see $LOG"; fi
done
echo "[$(date)] g$GPU: no cells left"
