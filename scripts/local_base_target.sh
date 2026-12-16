#!/bin/bash
# SS on the untuned Qwen3.5-9B-Base (no fine-tuning; to_lin 2026-12-15). One lin GPU per worker.
# Entries ATTACK:RATE[:sumonly]. Exit 99 from the extractor = checkpointed; re-run the same command.
# After each run: copy detection.json to results/detection_target/, commit, push.
#   tmux new -d -s b0 'scripts/local_base_target.sh 0 style_ins:0.0005 style_ins:0.001 ...'
set -eo pipefail
GPU=${1:?gpu}; shift
SEED=${SEED:-42}
source ~/.emse_host.env
: "${HOST:?}" "${EMSE:?}" "${PYTHON:?}" "${HF_HOME:?}"
export HF_HOME EMSE PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU
umask 027
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
WORKER="$HOST-g$GPU"
mkdir -p "$EMSE/logs" "$EMSE/claims" results/detection_target

for ENTRY in "$@"; do
  IFS=: read -r ATTACK RATE MODE <<< "$ENTRY"
  OUTNAME=qwen35-9b-base; EXTRA=()
  if [ "$MODE" = sumonly ]; then OUTNAME=qwen35-9b-base-sumonly; EXTRA=(--summary_only); fi
  TAG="${OUTNAME}__${ATTACK}__${RATE}__s${SEED}"
  OUT="$EMSE/reps_target/$OUTNAME/$ATTACK/$RATE/s$SEED"
  if [ -f "results/detection_target/$TAG.json" ]; then echo "$TAG done already; skip"; continue; fi
  LOG="$EMSE/logs/base_${TAG}_$WORKER-$(date +%Y%m%d%H%M%S).out"
  echo "[$(date)] $WORKER: $TAG → $LOG"
  while :; do
    rc=0
    "$PYTHON" src/defense/extract_reps_target.py --model_dir Qwen/Qwen3.5-9B-Base \
      --train "$EMSE/data/$ATTACK/$RATE/s$SEED/train.jsonl" --out "$OUT" --batch_size 16 "${EXTRA[@]}" >> "$LOG" 2>&1 || rc=$?
    [ "$rc" -eq 99 ] && { echo "[$(date)] $TAG exit 99, resuming"; continue; }
    break
  done
  [ "$rc" -eq 0 ] || { echo "[$(date)] $TAG FAILED (exit $rc), see $LOG"; exit 1; }
  cp "$OUT/detection.json" "results/detection_target/$TAG.json"
  (   # one git writer at a time across workers
    flock 9
    git add "results/detection_target/$TAG.json"
    git commit -qm "$HOST: base-model (untuned q9b) SS detection $TAG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "results/detection_target/$TAG.json"
    git pull -q --rebase --autostash && git push -q || echo "push failed for $TAG (committed locally)"
  ) 9> "$EMSE/claims/target_git.lock"
  echo "[$(date)] $TAG done"
done
echo "no rows left"
