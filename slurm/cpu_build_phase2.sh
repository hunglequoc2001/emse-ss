#!/bin/bash
# Build the Phase 2 data (llm_comment, llm_noop, style × 0.05/0.1/1%) on CPU before the 9B/8B 2.2 jobs, and print
# sha256 to compare with lin2's builds (comms/to_hazel.md).
#SBATCH --job-name=build_phase2
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
export EMSE=/share/gaise/qle3/emse PYTHONUNBUFFERED=1
umask 027
PY=/share/gaise/qle3/envs/emse/bin/python
set -eo pipefail
cd /share/gaise/qle3/emse
echo "Job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
for a in llm_comment llm_noop style; do
  for r in 0.0005 0.001 0.01; do
    d=$EMSE/data/$a/$r/s42
    [ -f "$d/poison_ids.json" ] || $PY src/attacks/build_poisoned.py --attack $a --rate $r --seed 42
  done
done
cd $EMSE/data && sha256sum */test_triggered.jsonl {llm_comment,llm_noop,style}/*/s42/{poison_ids.json,train.jsonl} | grep -E 'llm_|style'
echo "Finished $(date)"
