#!/bin/bash
# Phase 4 data-level baselines for qwen35-9b @0.1% new attacks (Hung 12-05).
# METHOD=killbadcode: KenLM scoring of all unique train functions, then per-attack trigger tokens and metrics.
# METHOD=onion: per-attack metrics from the ONION shard files (run after slurm/gpu_onion.sh).
# Submit from the repo root:  cd /share/gaise/qle3/emse && sbatch --export=ALL,METHOD=killbadcode slurm/cpu_data_baselines.sh
#SBATCH --job-name=data_baselines
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=compute
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

SCRATCH=/share/gaise/qle3
REPO=$SCRATCH/emse
export EMSE=$SCRATCH/emse
export HF_HOME=$SCRATCH/hf_cache
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
umask 027
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$SCRATCH/envs/emse"
[ "$(command -v python)" = "$SCRATCH/envs/emse/bin/python" ] || { echo "env activation failed"; exit 1; }
set -eo pipefail
cd "$REPO"
COMMIT=$(git rev-parse --short HEAD)
echo "Job $SLURM_JOB_ID on $(hostname), started $(date), commit $COMMIT, METHOD=$METHOD"
# CELLS="attack:rate ..." and MODELS (RQ5 small models, Hung 12-17: MODELS="codebert codet5"). Detection by these two
# defenses depends on the training data only, so every model in MODELS gets the same rows. The score cache stays in
# baselines/<method>/0.001/s42 for every rate (scores depend on the code only).
SEED=42; CELLS=${CELLS:-llm_comment:0.001 llm_noop:0.001 style:0.001}; MODELS=${MODELS:-qwen35-9b}
CODER=/share/gaise/qle3/hf_cache/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots/df3ce67c0e24480f20468b6ef2894622d69eb73b   # Qwen2.5-Coder-1.5B tokenizer; no refs/main in the cache, so name lookup fails offline
TRAINS=(); for C in $CELLS; do TRAINS+=("$EMSE/data/${C%:*}/${C#*:}/s$SEED/train.jsonl"); done
OUT=$EMSE/baselines/$METHOD/0.001/s$SEED
case "$METHOD" in
  killbadcode) python src/baselines/killbadcode.py run --clean "$EMSE/data/base/valid.jsonl" --trains "${TRAINS[@]}" \
                 --out_dir "$OUT" --lmplz "$SCRATCH/third_party/kenlm/build/bin/lmplz" --workers "$SLURM_CPUS_PER_TASK" --tokenizer "$CODER" ;;
  onion) ;;
  *) echo "unknown METHOD=$METHOD"; exit 1 ;;
esac
for C in $CELLS; do
  A=${C%:*}; RATE=${C#*:}
  for MODEL in $MODELS; do
    TOK=(); [ "$METHOD" = killbadcode ] && TOK=(--tokenizer "$CODER")
    python src/baselines/$( [ "$METHOD" = onion ] && echo onion_train || echo killbadcode ).py score \
      --train "$EMSE/data/$A/$RATE/s$SEED/train.jsonl" --out_dir "$OUT" --rate "$RATE" "${TOK[@]}" \
      --out "results/baselines/${MODEL}__${A}__${RATE}__s${SEED}__${METHOD}.jsonl" \
      --meta "{\"model\": \"$MODEL\", \"attack\": \"$A\", \"rate\": $RATE, \"seed\": $SEED, \"lora\": null, \"job_id\": \"$SLURM_JOB_ID\", \"git_commit\": \"$COMMIT\"}"
  done
done
echo "Finished $(date)"
