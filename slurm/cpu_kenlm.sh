#!/bin/bash
# Phase 4 KillBadCode dependency (source cloned by xfer run 2343939; xfer nodes lack cmake, so build on compute): build KenLM (lmplz) and install its Python module into the emse env.
# Submit from the repo root:  cd /share/gaise/qle3/emse && sbatch slurm/cpu_kenlm.sh
#SBATCH --job-name=cpu_kenlm
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00

SCRATCH=/share/gaise/qle3
export PIP_CACHE_DIR=$SCRATCH/pip_cache
umask 027
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$SCRATCH/envs/emse"
set -eo pipefail
DST=$SCRATCH/third_party/kenlm
[ -d "$DST/.git" ] || { echo "clone kenlm into $DST first (xfer)"; exit 1; }
echo "kenlm commit $(git -C "$DST" rev-parse --short HEAD)"
mkdir -p "$DST/build" && cd "$DST/build"
"$SCRATCH/envs/emse/bin/cmake" .. -DKENLM_MAX_ORDER=6 && make -j4 lmplz build_binary
ls -l bin/lmplz
# the shipped python/kenlm.cpp predates Python 3.11 (_PyGC_FINALIZED, build 2343993); regenerate it
"$SCRATCH/envs/emse/bin/cython" --cplus -3 "$DST/python/kenlm.pyx" -o "$DST/python/kenlm.cpp"
"$SCRATCH/envs/emse/bin/python" -m pip install --no-build-isolation "$DST"   # bare pip resolved to a user py3.13 (2344107)
"$SCRATCH/envs/emse/bin/python" -c "import kenlm; print('kenlm ok')"
