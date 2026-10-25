#!/bin/bash
#SBATCH --job-name=xfer_download
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#SBATCH --partition=xfer
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=4:00:00
# DRAFT (Phase 0.3 + the download half of 0.4). NOT SUBMITTED. Based on slurm/hazel_job_template.sh.
# Downloads all §4.1 models except glm47-flash, the A4 generator (Qwen/Qwen3.5-9B), and the
# conference data (Google Drive). Re-running is safe: hf download / gdown skip finished files.
# Submit from repo root:  sbatch slurm/xfer_download.sh

set -eo pipefail

export SCRATCH=/share/gaise/qle3
export EMSE=$SCRATCH/emse
export ENVS=$SCRATCH/envs
export HF_HOME=$SCRATCH/hf_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache
umask 027

module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse2026"

echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"

MODELS=(
  Qwen/Qwen3.5-2B-Base
  ibm-granite/granite-4.1-3b-base
  Qwen/Qwen3.5-9B-Base
  ibm-granite/granite-4.1-8b-base
  Qwen/Qwen2.5-Coder-1.5B
  Qwen/Qwen3.5-9B                # A4 generator (post-trained/instruct; there is no "-Instruct" repo)
  # microsoft/codebert-base      # only if Hung approves the conference-cell re-runs (GATE 0a)
  # Salesforce/codet5-base
  # zai-org/GLM-4.7-Flash        # stretch; only after approval
)
for m in "${MODELS[@]}"; do
  echo "== $m"
  hf download "$m" --exclude "*.pth" "original/*"   # into $HF_HOME/hub
done

# Conference data (README link). One archive; extract into its own fresh directory.
RAW=$EMSE/data/raw_conference
mkdir -p "$RAW"
cd "$RAW"
gdown --continue "https://drive.google.com/uc?id=1VJ1AEsTfQPYUQUe02CNBxrEnXU443D2T" -O conference_data.download
file conference_data.download
ls -la
# Extraction is done by hand after inspecting the archive type printed above (zip/tar.gz),
# into $RAW/extracted/. Do not run any script contained in the archive.

du -sh "$HF_HOME/hub" "$RAW"
echo "end=$(date -Is)"
