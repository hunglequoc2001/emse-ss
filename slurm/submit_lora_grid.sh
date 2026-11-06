#!/bin/bash
# Submit the 9B/8B grid on LoRA (Hung, 2026-11-05: r16, alpha 32, lr 1e-4), one GPU per scenario, short_gpu chunks.
# Order = priority (Hung 11-05): 9B before 8B, 0.05%/0.1% before 1%, new attacks before old; nice rises with the order.
# GPU types rotate h200 / rtx_6000_pro / l40s in proportion to the per-user caps (2 / 8 / 4), so the first jobs
# spread over every type. Phase 1 attacks run the full pipeline; Phase 2 attacks run STAGES=poisoned (2.2 pilot).
# Rows lin2 claimed (qwen35-9b new attacks @1%) are skipped. Dry run by default: SUBMIT=1 to submit.
#   cd /share/gaise/qle3/emse && bash slurm/submit_lora_grid.sh            # print the plan
#   SUBMIT=1 L40S=0 bash slurm/submit_lora_grid.sh                          # L40S=0 if 9B LoRA doesn't fit 48 GB
set -eo pipefail
cd /share/gaise/qle3/emse
TYPES=(h200 rtx_6000_pro rtx_6000_pro rtx_6000_pro rtx_6000_pro l40s l40s)
[ "${L40S:-1}" = "0" ] && TYPES=(h200 rtx_6000_pro rtx_6000_pro rtx_6000_pro rtx_6000_pro)
short() { case $1 in qwen35-9b) echo q9b;; granite41-8b) echo g8b;; esac; }
n=0
for model in qwen35-9b granite41-8b; do
  for rate in 0.0005 0.001 0.01; do
    for attack in llm_comment llm_noop style fixed grammar adaptive; do
      if [ "$model" = qwen35-9b ] && [ "$rate" = 0.01 ] && [[ $attack == llm_* || $attack == style ]]; then
        echo "skip $model $attack $rate (lin2)"; continue
      fi
      case $attack in llm_*|style) stages=poisoned; csv=configs/scenarios_phase2.csv;; *) stages=""; csv=configs/scenarios_phase1.csv;; esac
      gpu=${TYPES[$((n % ${#TYPES[@]}))]}
      nice=$((n * 100))
      name="lora_$(short $model)_${attack#llm_}_$rate"
      exp="ALL,SCENARIO=$model:$attack:$rate:42,LORA_R=16,LR=1e-4,CSV=$csv${stages:+,STAGES=$stages}"
      cmd=(sbatch --parsable --partition=gpu_partners --qos=short_gpu --gres=gpu:$gpu:1 --mem=128G --time=01:55:00
           --array=0 --nice=$nice --job-name="$name" --export="$exp" slurm/run_scenarios.sh)
      if [ "${SUBMIT:-0}" = 1 ]; then echo "$name $gpu $(${cmd[@]})"; else echo "${cmd[*]}"; fi
      n=$((n + 1))
    done
  done
done
