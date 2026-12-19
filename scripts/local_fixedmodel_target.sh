#!/bin/bash
# Insertion-target sets through the fixed-target poisoned q9b (to_lin 2026-12-16). Code+summary SS, detection only. One lin GPU per worker.
# Entries ATTACK:RATE (fixed-target attack, e.g. style:0.0005). Model: runs/qwen35-9b/ATTACK/RATE/sSEED/poisoned/final; data: ATTACK_ins. Exit 99 = checkpointed; re-run.
# After each run: copy detection.json to results/detection_target/, commit, push.
#   tmux new -d -s f0 'scripts/local_fixedmodel_target.sh 0 style:0.0005 llm_comment:0.001'
# INS=1 (to_lin 12-17): entries are _ins attacks (style_ins:0.0005); the model is the _ins-poisoned q9b itself,
#   runs/qwen35-9b/ATTACK/RATE/sSEED/poisoned/final; out reps_target/qwen35-9b-ins/, detection qwen35-9b-ins__*.json.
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
  IFS=: read -r FATTACK RATE <<< "$ENTRY"
  if [ "${INS:-0}" = 1 ]; then ATTACK=$FATTACK; OUTNAME=qwen35-9b-ins
  else ATTACK=${FATTACK}_ins; OUTNAME=qwen35-9b-fixedmodel; fi
  MODEL="$EMSE/runs/qwen35-9b/$FATTACK/$RATE/s$SEED/poisoned/final"
  [ -f "$MODEL/DONE" ] || { echo "missing $MODEL"; exit 1; }
  TAG="${OUTNAME}__${ATTACK}__${RATE}__s${SEED}"
  OUT="$EMSE/reps_target/$OUTNAME/$ATTACK/$RATE/s$SEED"
  if [ -f "results/detection_target/$TAG.json" ]; then echo "$TAG done already; skip"; continue; fi
  LOG="$EMSE/logs/fixedmodel_${TAG}_$WORKER-$(date +%Y%m%d%H%M%S).out"
  echo "[$(date)] $WORKER: $TAG → $LOG"
  while :; do
    rc=0
    "$PYTHON" src/defense/extract_reps_target.py --model_dir "$MODEL" \
      --train "$EMSE/data/$ATTACK/$RATE/s$SEED/train.jsonl" --out "$OUT" --batch_size 16 >> "$LOG" 2>&1 || rc=$?
    [ "$rc" -eq 99 ] && { echo "[$(date)] $TAG exit 99, resuming"; continue; }
    break
  done
  [ "$rc" -eq 0 ] || { echo "[$(date)] $TAG FAILED (exit $rc), see $LOG"; exit 1; }
  cp "$OUT/detection.json" "results/detection_target/$TAG.json"
  (   # one git writer at a time across workers
    flock 9
    git add "results/detection_target/$TAG.json"
    git commit -qm "$HOST: $OUTNAME, _ins code+summary SS detection $TAG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "results/detection_target/$TAG.json"
    git pull -q --rebase --autostash && git push -q || echo "push failed for $TAG (committed locally)"
  ) 9> "$EMSE/claims/target_git.lock"
  echo "[$(date)] $TAG done"
done
echo "no rows left"
