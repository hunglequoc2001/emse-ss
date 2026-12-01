#!/bin/bash
# Phase 1-2 scenario runner on Hazel (CLAUDE.md §6 step 1.1). Based on slurm/hazel_job_template.sh.
# Array task i runs the i-th row of $CSV whose host is 'hazel' and whose step is in $STEPS, through
# src/pipeline/run_scenario.py (data → train → eval → reps → SS scoring → retrains → results rows).
# Every step is skipped when its outputs exist, so requeues and reruns are safe.
# Submit from the repo root, e.g. the large-model subset of Phase 1 (8 hazel rows):
#   cd /share/gaise/qle3/emse && mkdir -p logs && sbatch --array=0-7%8 --export=ALL,STEPS=1.5 slurm/run_scenarios.sh
# Several steps: STEPS=1.2:1.3 (colons; --export splits on commas).
# Count the rows first:  awk -F, -v s=1.5 'NR>1 && $6=="hazel" && $1==s' configs/scenarios_phase1.csv | wc -l
# Without DEBUG or STAGES, the clean_best_npv and clean_default_same retrains are submitted as separate jobs once SS
# scoring is done (same resources), so the three retrains run in parallel. STAGES=clean_default (etc.) runs only those retrains.
# GPUS=0:1 trains with torchrun + FSDP over those GPUs (request --gres=gpu:<type>:2 and --mem=256G on the sbatch
# line, export GPUS=0:1); the large models do not fit one RTX PRO 6000. Eval/extraction still use the first GPU.
# LORA_R=16 LR=1e-4: LoRA training (9B/8B since 11-05, one GPU); outputs under s<seed>_lora16.
# EPOCHS=N overrides the training epochs; outputs go to runs|reps/.../s<seed>_ep<N> (3-vs-1 epoch check).
# DEBUG=1 (with short_gpu settings on the sbatch line): 2000-row data, 30 steps, outputs under */_debug:
#   sbatch --partition=gpu_partners --qos=short_gpu --gres=gpu:rtx_6000_pro:1 --time=01:55:00 --array=0 \
#     --export=ALL,DEBUG=1,SCENARIO=qwen35-2b:fixed:0.05:42 slurm/run_scenarios.sh
#SBATCH --job-name=scenario
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@600   # 9B reps: a full save takes ~1 min since 1715175 (in-RAM reps); was >10 min with memmaps
#SBATCH --requeue
#SBATCH --array=0-7%8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=qle3@ncsu.edu

# =============================================================================
#  Environment
# =============================================================================
SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs
REPO=$SCRATCH/emse

export HF_HOME=$SCRATCH/hf_cache
export TRITON_CACHE_DIR=$SCRATCH/triton_cache        # never $HOME (10K-file quota; jobs 1590631, 1642019 died on it)
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache
export EMSE=$SCRATCH/emse
export HOST=hazel
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
umask 027

module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse"
[ "$(command -v python)" = "$ENVS/emse/bin/python" ] || { echo "env activation failed"; exit 1; }
module load cuda

set -eo pipefail

CSV=${CSV:-configs/scenarios_phase1.csv}
STEPS=${STEPS:-1.5}
GPUS=${GPUS:-0}                     # e.g. GPUS=0:1 (colons: --export splits on commas)
STEPS=${STEPS//:/,}                 # colons allowed: sbatch --export splits on commas
cd "$REPO"
if [ -n "${SCENARIO:-}" ]; then        # one explicit scenario, model:attack:rate:seed (colons: --export splits on commas)
  ROW="manual,${SCENARIO//:/,},hazel"
else
  ROW=$(awk -F, -v steps=",$STEPS," -v n="${SLURM_ARRAY_TASK_ID:-0}" \
    'NR>1 && $6=="hazel" && index(steps, ","$1",") { if (i++ == n) { print; exit } }' "$CSV")
fi
[ -n "$ROW" ] || { echo "no hazel row $SLURM_ARRAY_TASK_ID for steps $STEPS in $CSV"; exit 1; }
IFS=, read -r STEP MODEL ATTACK RATE SEED _ <<< "$ROW"
echo "Job $SLURM_JOB_ID (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname), $(date), restart ${SLURM_RESTART_COUNT:-0}," \
     "commit $(git rev-parse --short HEAD): step $STEP $MODEL $ATTACK $RATE s$SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

EXTRA=(); [ "${DEBUG:-0}" = "1" ] && EXTRA=(--debug)
[ -n "${EPOCHS:-}" ] && EXTRA+=(--epochs "$EPOCHS")   # epoch override → runs/reps under s<seed>_ep<N>
PID=""
# Backup for SIGUSR1: trainer/extractor checkpoint on their own 9 min before the end (USR1 comes at 10 min).
END=$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'EndTime=\K\S+' || true)
if [ -n "$END" ] && END_S=$(date -d "$END" +%s 2>/dev/null); then
  export JOB_DEADLINE=$(( END_S - 540 )); echo "JOB_DEADLINE $(date -d @$JOB_DEADLINE) (job end $END)"
fi
# A step that can't checkpoint (eval, scoring) may still be running at the limit: requeue the job 90 s before
# the end so it reruns instead of ending TIMEOUT (qwen35-9b adaptive@0.05% eval, 11-07). A job that already
# requeued itself on exit 99 is gone by then, and this sleeper with it.
trap 'echo "[$(date)] time limit near: asking the scenario to checkpoint"; [ -n "$PID" ] && kill -USR1 "$PID" 2>/dev/null
      (sleep 510; echo "[$(date)] step still running near the limit: requeueing"; scontrol requeue "$SLURM_JOB_ID") &' USR1

run_stages() {   # run_scenario.py with --stages $1; requeue on 99 (checkpointed), stop on failure
  python src/pipeline/run_scenario.py --model "$MODEL" --attack "$ATTACK" --rate "$RATE" --seed "$SEED" --stages "$1" --gpus "${GPUS//:/,}" \
    --job_id "${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}" "${EXTRA[@]}" &
  PID=$!
  set +e
  wait "$PID"; STATUS=$?
  if [ "$STATUS" -gt 128 ]; then wait "$PID"; STATUS=$?; fi
  set -e
  PID=""
  if [ "$STATUS" -eq 99 ]; then
    echo "checkpointed before the time limit; requeueing"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
  fi
  [ "$STATUS" -eq 0 ] || { echo "scenario failed with $STATUS"; exit "$STATUS"; }
}

if [ -n "${STAGES:-}" ]; then
  run_stages "${STAGES//:/,}"
elif [ "${DEBUG:-0}" = "1" ]; then
  run_stages clean_default,clean_best_npv,clean_default_same
else
  # The retrains are independent: once SS scoring is done, submit clean_best_npv and clean_default_same (default
  # rep/k at best_npv's removal, Hung 11-22) as their own jobs (same partition/QOS/GPU/time as this one) and run
  # clean_default here. A claim directory per stage makes each child submission happen once across requeues;
  # delete it to resubmit a child that failed. A stage whose child could not be submitted runs here.
  # Children inherit the parent's --exclude (gpu42 ECC errors put 7 children down on 12-01).
  run_stages none
  mkdir -p "$EMSE/claims"
  J=$(scontrol show job "$SLURM_JOB_ID" -o)
  GRES=$(grep -oP 'TresPerNode=\S+' <<< "$J" | sed 's/^TresPerNode=//; s/gres\///')
  HERE=clean_default
  for ST in clean_best_npv clean_default_same; do
    CLAIM="$EMSE/claims/hazel_${ST#clean_}__${MODEL}__${ATTACK}__${RATE}__s${SEED}${EPOCHS:+_ep$EPOCHS}${LORA_R:+_lora$LORA_R}"
    if mkdir "$CLAIM" 2>/dev/null; then
      CHILD=$(sbatch --parsable --job-name="$SLURM_JOB_NAME" --array=0 \
        --partition="$(grep -oP 'Partition=\K\S+' <<< "$J")" --qos="$(grep -oP ' QOS=\K\S+' <<< "$J")" \
        --gres="$GRES" --mem="$(grep -oP 'MinMemoryNode=\K\S+' <<< "$J")" --time="$(grep -oP 'TimeLimit=\K\S+' <<< "$J")" \
        $(X=$(grep -oP 'ExcNodeList=\K\S+' <<< "$J"); [ "$X" != "(null)" ] && echo "--exclude=$X") \
        --export=ALL,SCENARIO="$MODEL:$ATTACK:$RATE:$SEED",STAGES=$ST,CSV="$CSV" slurm/run_scenarios.sh) \
        && { echo "submitted $ST as job $CHILD"; echo "$CHILD" > "$CLAIM/job_id"; } \
        || { echo "could not submit $ST; running it here"; rmdir "$CLAIM"; }
    fi
    [ -d "$CLAIM" ] || HERE="$HERE,$ST"
  done
  run_stages "$HERE"
fi
echo "Finished $(date) with exit code 0"
