#!/bin/bash
# Summary-side SS (extract_reps_target_s2s.py) over CodeBERT/CodeT5 scenarios on one lin GPU (Hazel 12-15).
# Entries MODEL:ATTACK:RATE; workers on different GPUs given the same list split it by mkdir claims
# ($EMSE/claims/target__<tag>). After each scenario: copy detection.json to results/detection_target/, commit, push.
#   tmux new -d -s t0 'scripts/local_target_queue.sh 0 codebert:fixed:0.0005 codet5:fixed:0.0005 ...'
set -eo pipefail
GPU=${1:?gpu}; shift
SEED=${SEED:-42}
MIN_FREE_GB=${MIN_FREE_GB:-20}
source ~/.emse_host.env
: "${HOST:?}" "${EMSE:?}" "${PYTHON:?}" "${HF_HOME:?}"
export HF_HOME PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU
umask 027
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
WORKER="$HOST-g$GPU"
mkdir -p "$EMSE/claims" "$EMSE/logs" results/detection_target

for ENTRY in "$@"; do
  IFS=: read -r MODEL ATTACK RATE <<< "$ENTRY"
  TAG="${MODEL}__${ATTACK}__${RATE}__s${SEED}"
  CLAIM="$EMSE/claims/target__$TAG"
  if mkdir "$CLAIM" 2>/dev/null; then echo "$WORKER" > "$CLAIM/owner"
  elif [ "$(cat "$CLAIM/owner" 2>/dev/null)" != "$WORKER" ]; then echo "$TAG claimed by $(cat "$CLAIM/owner"); skip"; continue
  fi
  MODEL_DIR="$EMSE/runs/$MODEL/$ATTACK/$RATE/s$SEED/poisoned/final"
  [ -f "$MODEL_DIR/s2s_meta.json" ] || { echo "$TAG: no poisoned final/; skip"; continue; }
  FREE_GB=$(df -BG --output=avail "$EMSE" | tail -1 | tr -dc 0-9)
  [ "$FREE_GB" -ge "$MIN_FREE_GB" ] || { echo "only ${FREE_GB} GB free (< $MIN_FREE_GB); stopping before $TAG"; exit 0; }
  OUT="$EMSE/reps_target/$MODEL/$ATTACK/$RATE/s$SEED"
  LOG="$EMSE/logs/target_${TAG}_$WORKER-$(date +%Y%m%d%H%M%S).out"
  echo "[$(date)] $WORKER: $TAG ($FREE_GB GB free) → $LOG"
  "$PYTHON" src/defense/extract_reps_target_s2s.py --model_dir "$MODEL_DIR" \
    --train "$EMSE/data/$ATTACK/$RATE/s$SEED/train.jsonl" --test_clean "$EMSE/data/base/test.jsonl" \
    --test_triggered "$EMSE/data/$ATTACK/test_triggered.jsonl" --out "$OUT" > "$LOG" 2>&1 \
    || { echo "[$(date)] $TAG FAILED (exit $?), see $LOG"; exit 1; }
  cp "$OUT/detection.json" "results/detection_target/$TAG.json"
  (   # one git writer at a time across workers
    flock 9
    git add "results/detection_target/$TAG.json"
    git commit -qm "lin2: summary-side SS detection $TAG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "results/detection_target/$TAG.json"
    git pull -q --rebase --autostash && git push -q || echo "push failed for $TAG (committed locally)"
  ) 9> "$EMSE/claims/target_git.lock"
  echo "[$(date)] $TAG done"
done
echo "no rows left"
