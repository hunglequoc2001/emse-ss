#!/bin/bash
# Re-score every finished scenario's SS configurations after the chunked-SVD exact-replica change (ss.py).
# Global rows and the selected default / best_npv are unchanged by that change; this job checks it.
# Submit from the repo root:  cd /share/gaise/qle3/emse && sbatch slurm/cpu_rescore.sh
#SBATCH --job-name=rescore_ss
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

# =============================================================================
#  Environment
# =============================================================================
SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs                           # move to /usr/local/usrapps/gaise once that space exists
REPO=$SCRATCH/emse                           # repo lives here (Hung, 2026-10-25); also $EMSE
RS_ROOT=/rs1/researchers/b/bxu22             # lab Research Storage (persistent)
PERSIST=$RS_ROOT/qle3/emse                   # where finished results are copied

export HF_HOME=$SCRATCH/hf_cache             # Hugging Face model cache on scratch
export TRITON_CACHE_DIR=$SCRATCH/triton_cache        # never $HOME (10K-file quota; jobs 1590631, 1642019 died on it)
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache
export EMSE=$SCRATCH/emse
export PYTHONUNBUFFERED=1                    # print() output reaches the log immediately
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1                     # models are pre-downloaded by the xfer job
umask 027                                    # new files readable by group 'gaise'

module load conda                            # was 'anaconda3', which doesn't exist on Hazel (only conda/26.3.2)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse"
[ "$(command -v python)" = "$ENVS/emse/bin/python" ] || { echo "env activation failed"; exit 1; }

set -eo pipefail                             # stop at the first failing command (enabled after activation on purpose)

mkdir -p "$SCRATCH/tmp"
echo "Job $SLURM_JOB_ID (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname), started $(date), commit $(git -C "$REPO" rev-parse --short HEAD)"

cd "$REPO"
TMP=$(mktemp -d "$SCRATCH/tmp/rescore.XXXX")
for reps in "$EMSE"/reps/*/*/*/s42; do
  [[ "$reps" == */_debug/* ]] && continue
  [ -f "$reps/selected.json" ] || { echo "skip (not scored yet): $reps"; continue; }
  IFS=/ read -r model attack rate _ <<< "${reps#$EMSE/reps/}"
  name="${model}__${attack}__${rate}__s42"
  extra=(); [[ "$model" == codebert || "$model" == codet5 ]] && extra=(--default_rep conf_dec)
  python -I src/defense/score_configs.py --reps "$reps" --train "$EMSE/data/$attack/$rate/s42/train.jsonl" \
    --rate "$rate" --out "results/detection/$name.jsonl" --selected "$TMP/$name.selected.json" "${extra[@]}"
  python -I - "$reps/selected.json" "$TMP/$name.selected.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
same = all(a[k]["name"] == b[k]["name"] for k in ("default", "best_npv"))
print("selected unchanged" if same else f"SELECTED CHANGED: {a['best_npv']['name']} -> {b['best_npv']['name']}")
PY
done
rm -rf "$TMP"
echo "Finished $(date)"
