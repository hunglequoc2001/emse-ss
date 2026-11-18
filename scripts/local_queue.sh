#!/bin/bash
# Run an ordered list of rows on one lin GPU: each entry is MODEL:ATTACK:RATE[:STAGES] (STAGES "all" or empty =
# full pipeline). Workers on different GPUs given the same list split it by mkdir claims under $EMSE/claims (same
# tags as local_rows.sh). A claim whose owner is "$HOST-held" (set by hand to keep a row away from older workers)
# is taken over by the first queue worker that reaches it. Optional WAIT_PID: start after that process exits.
# Floor: MIN_FREE_GB (default 40), overridden per entry by the number in $EMSE/claims/MIN_FREE_GB if present.
# DROP_MERGED=1 is exported per row once $EMSE/claims/DROP_MERGED_OK exists (after merge_lora.py --compare passes).
#   tmux new -d -s q0 'LORA_R=16 LR=1e-4 WAIT_PID=123 scripts/local_queue.sh 0 qwen35-9b:llm_noop:0.001:poisoned ...'
set -eo pipefail
GPU=${1:?gpu}; shift
SEED=${SEED:-42}
MIN_FREE_GB=${MIN_FREE_GB:-40}

source ~/.emse_host.env
: "${HOST:?}" "${EMSE:?}" "${PYTHON:?}" "${HF_HOME:?}"
export HOST EMSE HF_HOME LORA_R LR PRECISION
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="$EMSE/cache/triton" TORCHINDUCTOR_CACHE_DIR="$EMSE/cache/inductor"
umask 027
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
WORKER="$HOST-g$GPU"
SUFFIX=""; [ -n "${LORA_R:-}" ] && SUFFIX="_lora$LORA_R"
SUFFIX="$SUFFIX${RUN_TAG:-}"; export RUN_TAG   # same tag as run_scenario.py
mkdir -p "$EMSE/claims" "$EMSE/logs"

if [ -n "${WAIT_PID:-}" ]; then
  echo "[$(date)] $WORKER: waiting for pid $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi

for ENTRY in "$@"; do
  IFS=: read -r MODEL ATTACK RATE STAGES <<< "$ENTRY"
  TAG="${MODEL}__${ATTACK}__${RATE}__s${SEED}${SUFFIX}"
  CLAIM="$EMSE/claims/$TAG"
  if mkdir "$CLAIM" 2>/dev/null; then echo "$WORKER" > "$CLAIM/owner"
  elif [ "$(cat "$CLAIM/owner" 2>/dev/null)" = "$HOST-held" ] && mkdir "$CLAIM/taken" 2>/dev/null; then
    echo "$WORKER" > "$CLAIM/owner"
  elif [ "$(cat "$CLAIM/owner" 2>/dev/null)" != "$WORKER" ]; then echo "$TAG claimed by $(cat "$CLAIM/owner"); skip"; continue
  fi
  [ -f "$EMSE/claims/MIN_FREE_GB" ] && MIN_FREE_GB=$(tr -dc 0-9 < "$EMSE/claims/MIN_FREE_GB")   # change without restart
  FREE_GB=$(df -BG --output=avail "$EMSE" | tail -1 | tr -dc 0-9)
  [ "$FREE_GB" -ge "$MIN_FREE_GB" ] || { echo "only ${FREE_GB} GB free (< $MIN_FREE_GB); stopping before $TAG"; exit 0; }
  DBG=(); [ -n "$STAGES" ] && [ "$STAGES" != all ] && DBG=(--stages "$STAGES")
  if [ -f "$EMSE/claims/DROP_MERGED_OK" ]; then export DROP_MERGED=1; else unset DROP_MERGED; fi
  JOB_ID="$WORKER-$(date +%Y%m%d%H%M%S)"
  LOG="$EMSE/logs/scenario_${TAG}_$JOB_ID.out"
  echo "[$(date)] $WORKER: $TAG stages=${STAGES:-all} drop_merged=${DROP_MERGED:-0} ($FREE_GB GB free) → $LOG (commit $(git rev-parse --short HEAD))"
  "$PYTHON" src/pipeline/run_scenario.py --model "$MODEL" --attack "$ATTACK" --rate "$RATE" --seed "$SEED" \
    --gpus "$GPU" --job_id "$JOB_ID" "${DBG[@]}" > "$LOG" 2>&1 || { echo "[$(date)] $TAG FAILED (exit $?), see $LOG"; exit 1; }
  echo "[$(date)] $TAG done"
done
echo "no rows left"
