#!/bin/bash
# Run explicit scenario rows on one lin GPU, for rows assigned to lin in comms rather than in a scenarios CSV
# (e.g. Hazel's qwen35-9b 2.2 pilot rows, host=hazel in the CSV). Rows are claimed with mkdir under
# $EMSE/claims (tag + LoRA suffix), so two workers given overlapping lists split them: each row runs once.
# Passes LORA_R / LR / PRECISION / STAGES through to run_scenario.py. Stops below MIN_FREE_GB before a row.
#   tmux new -s l0 'LORA_R=16 LR=1e-4 STAGES=poisoned scripts/local_rows.sh 0 qwen35-9b 0.01 llm_comment style'
#   tmux new -s l1 'LORA_R=16 LR=1e-4 STAGES=poisoned scripts/local_rows.sh 1 qwen35-9b 0.01 llm_noop style'
set -eo pipefail
GPU=${1:?gpu}; MODEL=${2:?model}; RATE=${3:?rate}; shift 3
SEED=${SEED:-42}
MIN_FREE_GB=${MIN_FREE_GB:-40}
STAGES=${STAGES:-}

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
DBG=(); [ -n "$STAGES" ] && DBG=(--stages "$STAGES")
mkdir -p "$EMSE/claims" "$EMSE/logs"

for ATTACK in "$@"; do
  TAG="${MODEL}__${ATTACK}__${RATE}__s${SEED}${SUFFIX}"
  CLAIM="$EMSE/claims/$TAG"
  if mkdir "$CLAIM" 2>/dev/null; then echo "$WORKER" > "$CLAIM/owner"
  elif [ "$(cat "$CLAIM/owner" 2>/dev/null)" != "$WORKER" ]; then echo "$TAG claimed by $(cat "$CLAIM/owner"); skip"; continue
  fi
  FREE_GB=$(df -BG --output=avail "$EMSE" | tail -1 | tr -dc 0-9)
  [ "$FREE_GB" -ge "$MIN_FREE_GB" ] || { echo "only ${FREE_GB} GB free (< $MIN_FREE_GB); stopping before $TAG"; exit 0; }
  JOB_ID="$WORKER-$(date +%Y%m%d%H%M%S)"
  LOG="$EMSE/logs/scenario_${TAG}_$JOB_ID.out"
  echo "[$(date)] $WORKER: $TAG ($FREE_GB GB free) → $LOG (commit $(git rev-parse --short HEAD))"
  "$PYTHON" src/pipeline/run_scenario.py --model "$MODEL" --attack "$ATTACK" --rate "$RATE" --seed "$SEED" \
    --gpus "$GPU" --job_id "$JOB_ID" "${DBG[@]}" > "$LOG" 2>&1 || { echo "[$(date)] $TAG FAILED (exit $?), see $LOG"; exit 1; }
  echo "[$(date)] $TAG done"
done
echo "no rows left"
