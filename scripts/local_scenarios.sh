#!/bin/bash
# Scenario queue for the lin servers (no Slurm; docs/lin_server.md). One worker = one GPU (or a GPU
# pair for FSDP). The worker walks the CSV rows whose host is $HOST and whose step is in STEPS, claims
# the first one that isn't done or claimed by another worker, and runs src/pipeline/run_scenario.py.
# Claims are directories under $EMSE/claims/ (mkdir is atomic); a worker re-takes its own claims, so
# restarting the same command after a reboot or Ctrl-C resumes the scenario it was on.
# Usage (inside tmux, from the repo root):
#   lin1, two workers:  tmux new -s w0 'STEPS=1.2 scripts/local_scenarios.sh 0'
#                       tmux new -s w1 'STEPS=1.2 scripts/local_scenarios.sh 1'
#   lin2 (FSDP):        tmux new -s w01 'STEPS=1.3 scripts/local_scenarios.sh 0,1'
#   Phase 2.2 pilot (poisoned model + eval + reps/SS scoring, no retrains):
#                       tmux new -s p0 'CSV=configs/scenarios_phase2.csv STEPS=2.2 STAGES=none scripts/local_scenarios.sh 0'
# Ctrl-C asks the running step to checkpoint; the worker then stops. DEBUG=1 passes --debug.
set -eo pipefail

GPU=${1:?usage: local_scenarios.sh <gpu_index[,gpu_index...]>}
CSV=${CSV:-configs/scenarios_phase1.csv}
STEPS=${STEPS:?set STEPS, e.g. STEPS=1.2 (comma list allowed)}
STEPS=${STEPS//:/,}                 # colons allowed, as in slurm/run_scenarios.sh
STAGES=${STAGES:-}                  # empty = full pipeline; e.g. STAGES=none for the 2.2 pilot
DONE_MARK=SCENARIO_DONE; [ -n "$STAGES" ] && DONE_MARK="STAGES_DONE_${STAGES//,/_}"
MIN_FREE_GB=${MIN_FREE_GB:-40}
RATES=${RATES:-}                    # optional comma list, e.g. RATES=0.01 (only rows with these CSV rates)

source ~/.emse_host.env
: "${HOST:?}" "${EMSE:?}" "${PYTHON:?}" "${HF_HOME:?}"
export HOST EMSE HF_HOME
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 48 GB cards (see local_train.sh)
export TRITON_CACHE_DIR="$EMSE/cache/triton" TORCHINDUCTOR_CACHE_DIR="$EMSE/cache/inductor"   # off $HOME
umask 027

REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"
WORKER="$HOST-g${GPU//,/}"
SUB=""; DBG=(); [ "${DEBUG:-0}" = "1" ] && { SUB="_debug/"; DBG=(--debug); }
[ -n "$STAGES" ] && DBG+=(--stages "$STAGES")
mkdir -p "$EMSE/claims" "$EMSE/logs"

STOP=0
PID=""
trap 'STOP=1; echo "[$(date)] interrupted: asking the scenario to checkpoint"; [ -n "$PID" ] && kill -USR1 "$PID" 2>/dev/null' INT TERM HUP

while [ "$STOP" -eq 0 ]; do
  ROW=""
  while IFS=, read -r STEP MODEL ATTACK RATE SEED H; do
    [ "$H" = "$HOST" ] && [[ ",$STEPS," == *",$STEP,"* ]] || continue
    [ -z "$RATES" ] || [[ ",$RATES," == *",$RATE,"* ]] || continue
    TAG="${MODEL}__${ATTACK}__${RATE}__s${SEED}"
    RATE_DIR=$("$PYTHON" -c "print(f'{float(\"$RATE\"):g}')")
    D="$EMSE/runs/$SUB$MODEL/$ATTACK/$RATE_DIR/s$SEED"
    [ -f "$D/SCENARIO_DONE" ] || [ -f "$D/$DONE_MARK" ] && continue
    CLAIM="$EMSE/claims/$SUB${TAG//\//_}"
    mkdir -p "$(dirname "$CLAIM")"
    if mkdir "$CLAIM" 2>/dev/null; then echo "$WORKER" > "$CLAIM/owner"; ROW=1; break; fi
    [ "$(cat "$CLAIM/owner" 2>/dev/null)" = "$WORKER" ] && { ROW=1; break; }
  done < <(tail -n +2 "$CSV")
  [ -n "$ROW" ] || { echo "no unclaimed $HOST rows left for steps $STEPS"; break; }

  FREE_GB=$(df -BG --output=avail "$EMSE" | tail -1 | tr -dc 0-9)
  [ "$FREE_GB" -ge "$MIN_FREE_GB" ] || { echo "only ${FREE_GB} GB free on $EMSE (< $MIN_FREE_GB); stopping"; break; }
  for g in ${GPU//,/ }; do
    BUSY=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader | wc -l)
    # SHARE_MIN_FREE_MIB (opt-in): share a busy GPU if at least this much memory is free (e.g. an idle vLLM server)
    FREE_MIB=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)
    if [ "$BUSY" -gt 0 ] && [ -n "$SHARE_MIN_FREE_MIB" ] && [ "$FREE_MIB" -ge "$SHARE_MIN_FREE_MIB" ]; then
      echo "GPU $g has $BUSY process(es) but $FREE_MIB MiB free (>= $SHARE_MIN_FREE_MIB); sharing"
      BUSY=0
    fi
    [ "$BUSY" -eq 0 ] || { echo "GPU $g already has $BUSY process(es); stopping"; exit 1; }
  done

  JOB_ID="$WORKER-$(date +%Y%m%d%H%M%S)"
  LOG="$EMSE/logs/scenario_${TAG}_$JOB_ID.out"
  echo "[$(date)] $WORKER: step $STEP $TAG → $LOG (commit $(git rev-parse --short HEAD))"
  set +e
  "$PYTHON" src/pipeline/run_scenario.py --model "$MODEL" --attack "$ATTACK" --rate "$RATE" --seed "$SEED" \
    --gpus "$GPU" --job_id "$JOB_ID" "${DBG[@]}" > "$LOG" 2>&1 &
  PID=$!
  wait "$PID"; STATUS=$?
  if [ "$STATUS" -gt 128 ]; then wait "$PID"; STATUS=$?; fi
  PID=""
  set -e
  if [ "$STATUS" -eq 99 ]; then echo "checkpointed; rerun the same command to resume"; break; fi
  if [ "$STATUS" -ne 0 ]; then echo "scenario $TAG failed ($STATUS); see $LOG"; tail -5 "$LOG"; exit "$STATUS"; fi
  rm -rf "$CLAIM"
  echo "[$(date)] $TAG done"
done
