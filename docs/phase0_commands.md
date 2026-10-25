# Phase 0 commands (drafts; nothing here has been run or submitted)

Run from the repo root, `/share/gaise/qle3/emse` (same directory as `/gpfs_common/share02/gaise/qle3/emse`).
Every Slurm script is based on `slurm/hazel_job_template.sh` (Hung's template, added 2026-10-25), with three fixes:
`module load conda` instead of `anaconda3` (which doesn't exist on Hazel), an activation check, and `module load cuda`
enabled for GPU jobs.

## 0.2 Environment (login node; pip/conda installs are allowed there)

```bash
# Env is $ENVS/emse (Hung, 2026-10-25). It currently exists with Python 3.9 and no packages.
# Recent transformers/vLLM/PyTorch need Python >= 3.10, so recreate it in place with 3.11 (after Hung OKs it):
module load conda
conda create -p $ENVS/emse python=3.11        # no -y: conda asks before replacing the existing (empty) env
conda activate $ENVS/emse

# PyTorch with a CUDA >= 12.8 build (needed for RTX PRO 6000 / sm_120)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Qwen3.5 needs a recent transformers (config.json says 4.57.0.dev0+); GLM-4.7-Flash says 5.0.0rc0.
# Take the newest release that loads both qwen3_5 and granite; check the Qwen3.5 model card first.
pip install -U "transformers" accelerate datasets huggingface_hub
# Linear-attention kernels for Qwen3.5's Gated DeltaNet layers (confirm names/versions on the model card)
pip install flash-linear-attention causal-conv1d
pip install bitsandbytes vllm yapf scikit-learn scipy numpy pandas nltk gdown pyyaml
# vllm pins its own torch: if it downgrades torch or breaks sm_120, put vllm in a separate env
# ($ENVS/emse-vllm) and use it only for evaluation and A4 generation.

python -c "import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__)"
pip freeze > requirements.txt   # trim to direct deps after 0.5 passes
```


## 0.3 + 0.4 download (xfer)

```bash
mkdir -p logs
sbatch slurm/xfer_download.sh
```

## 0.4 data preparation (CPU)

Inspect `$EMSE/data/raw_conference` first (archive type, field names, a few rows, whether `source_code` keeps
newlines, whether `adv_code` is tokenized). Then write `src/data/prepare_csn.py` and:

```bash
sbatch slurm/cpu_prepare_data.sh
```

## 0.5 smoke test

Interactive, under 2 h, then release:

```bash
salloc --partition=gpu_partners --qos=short_gpu --gres=gpu:rtx_6000_pro:1 --cpus-per-task=8 --mem=64G --time=01:55:00
# inside the allocation:
module load conda cuda && conda activate $ENVS/emse && export HF_HUB_OFFLINE=1
python src/defense/check_streaming_svd.py --n 20000 --d 2000           # must print ALL PASS (Spearman > 0.999)
python src/smoke/smoke_test.py --model qwen35-2b --models_cfg configs/models.yaml \
  --data $EMSE/data/base/train.jsonl --n_fwd 8 --n_train 64 --steps 20 --out $EMSE/runs/_smoke/qwen35-2b
exit   # release the allocation
```

Batch alternative (all models; repeat on H100 for the kernel-status table):

```bash
sbatch slurm/gpu_smoke.sh
# H100 run: copy the script and drop the --qos=short_gpu line (a CLI flag can't unset it), then
sbatch --partition=gpu --gres=gpu:h100:1 slurm/gpu_smoke_h100.sh
```

## 0.6 timing

```bash
si --gpus            # choose the idle 96–141 GB type
sbatch slurm/gpu_timing.sh
```

## 0.7 clean baselines

```bash
sbatch --time=<from 0.6> slurm/gpu_train.sh
```

## Notes on `src/defense/streaming_svd.py` (copied verbatim from CLAUDE.md §4.9)

- `_row_blocks` calls `np.asarray(x[...])`. That works for numpy arrays and memmaps but **not for CUDA tensors**, so the
  "pass a GPU-resident array" option in §4.9 needs a small branch (`torch.as_tensor` when `x` is a tensor). Add it when
  the extraction code is written, then re-run the check.
- `mean` is accumulated in float64, but the block products are float32. That's fine for d ≤ 100K according to the
  validation; the check covers it.
