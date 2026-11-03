#!/bin/bash
# DRAFT (Phase 0.3 + download half of 0.4). NOT SUBMITTED. Based on slurm/hazel_job_template.sh.
# Submit from the repo root:  cd /share/gaise/qle3/emse && mkdir -p logs && sbatch slurm/xfer_download.sh
# Downloads the §4.1 models except glm47-flash, the A4 generator (Qwen/Qwen3.5-9B), and the
# conference data (Google Drive). Re-running is safe: hf download / gdown skip finished files.
#SBATCH --job-name=xfer_download
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=xfer
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=qle3@ncsu.edu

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
umask 027                                    # new files readable by group 'gaise'

module load conda                            # was 'anaconda3', which doesn't exist on Hazel (only conda/26.3.2)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse"
[ "$(command -v python)" = "$ENVS/emse/bin/python" ] || { echo "env activation failed"; exit 1; }

set -eo pipefail                             # stop at the first failing command (enabled after activation on purpose)

echo "Job $SLURM_JOB_ID (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname), started $(date), commit $(git -C "$REPO" rev-parse --short HEAD)"

MODELS=(
  Qwen/Qwen3.5-2B-Base
  ibm-granite/granite-4.1-3b-base
  Qwen/Qwen3.5-9B-Base
  ibm-granite/granite-4.1-8b-base
  Qwen/Qwen2.5-Coder-1.5B
  Qwen/Qwen3.5-9B                # A4 generator (post-trained; there is no "-Instruct" repo)
  # zai-org/GLM-4.7-Flash        # stretch; only after approval
)
for m in "${MODELS[@]}"; do
  echo "== $m"
  hf download "$m" --exclude "*.pth" --exclude "original/*"   # into $HF_HOME/hub
done

# Conference data (README link): one archive, downloaded into its own fresh directory.
RAW=$EMSE/data/raw_conference
mkdir -p "$RAW"
cd "$RAW"
gdown --continue "https://drive.google.com/uc?id=1VJ1AEsTfQPYUQUe02CNBxrEnXU443D2T" -O conference_data.download
file conference_data.download
ls -la
# Extract by hand after checking the archive type printed above, into $RAW/extracted/.
# Never run scripts contained in the archive.
du -sh "$HF_HOME/hub" "$RAW"

echo "Finished $(date) with exit code ${STATUS:-0}"
exit "${STATUS:-0}"
