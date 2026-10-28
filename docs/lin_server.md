# Runbook: the lin servers (RTX 6000 Ada)

Instructions for the Claude Code session on Hung's advisor's machines. Read this **and** `CLAUDE.md` first.

## What these machines are

- Two Linux machines, `lin1` and `lin2` (rename in `~/.emse_host.env` if Hung picks other tags).
  Each has 2× RTX 6000 Ada (48 GB, sm_89). That's 4 GPUs, all Hung's to use.
- No Slurm. Jobs run directly on a GPU, inside `tmux`.
- Free disk (2026-10-26): about 100 GB on lin1 and 300 GB on lin2.
- Hung can `scp` finished results and final weights to Hung's personal computer to free space.
  Nothing poisoned or backdoored ever goes anywhere public (CLAUDE.md rule 8).

## Which CLAUDE.md rules apply here

| Rule | Here |
|---|---|
| §1.1 login-node limits, §3 Slurm directives, `sbatch`, partitions, `module load` | **Don't apply.** Run on the GPUs directly with `scripts/local_*.sh`. |
| GATEs, one phase at a time, ask when unsure | Apply. Hung approves gates once, for both sites. |
| Checkpoint/resume, fixed seeds, git commit in every row | Apply. |
| No public upload of poisoned data or models | Apply. |
| No per-sample files, keep `.gitignore` current, never commit data/models/logs | Apply. |
| Stage explicit paths (`git add <files>`), never `git add -A` | Apply. |
| `$HOME` file limit, `$SCRATCH`, `$RS` | Hazel only. Here, use the `EMSE` directory below. |

## What runs where

All models train with the same settings as on Hazel (fp32 master weights, bf16 autocast, torch AdamW, effective batch 16).

| Work | Site | Why |
|---|---|---|
| `qwen35-2b`: clean baseline (lin1, GPU 0), then the full Phase 1–3 grid | **lin** | Peak 37 GiB, fits one GPU |
| `qwen25c-1.5b` (optional bridge) | lin | 29 GiB |
| A4/A4b comment generation with vLLM (Qwen3.5-9B, bf16) | lin2 | ~18 GB of weights; lin2 has the disk |
| `granite41-3b`: clean baseline, then its grid | **lin2, both GPUs, FSDP** | 54 GB of fp32 weights + grads + AdamW; FSDP over 2 GPUs keeps the Hazel optimizer and math (Hung, 2026-10-26) |
| 8–9B models | Hazel H200 | |

**Keep a scenario on one site.** The poisoned model, its representations, SS scoring and all retrains for a scenario
run on the same site. Every results row records `host` and `gpu_type`.

## One-time setup (on each machine)

1. **Code.** Clone the private repo: `git clone git@github.com:hunglequoc2001/emse-ss.git`. This needs an ssh key
   with access: add a deploy key, or use Hung's GitHub key.
2. **Host file** `~/.emse_host.env`:
   ```bash
   HOST=lin1                               # lin2 on the other machine
   EMSE=/path/with/space/emse              # data/, runs/, reps/, logs/ live here
   PYTHON=/path/to/env/bin/python
   HF_HOME=/path/with/space/hf_cache
   ```
3. **Environment.** An env already exists. Compare it against `requirements.txt` and record the differences in
   `STATUS.md`: `$PYTHON -m pip freeze | grep -iE "^(torch|transformers|vllm|flash-linear|fla-core|triton|accelerate|bitsandbytes)=="`.
   - `torch`, `transformers` and `fla` must match exactly. Otherwise lin and Hazel numbers aren't comparable.
   - The Hazel wheel is CUDA 13.0 and needs NVIDIA driver ≥ 580. If `nvidia-smi` shows an older driver, install the
     **same torch version** built for CUDA 12.8/12.9 (`--index-url https://download.pytorch.org/whl/cu128`) and ask Hung first.
   - Install into the env, never into the system Python.
4. **Models.** Download from Hugging Face (`HF_HUB_OFFLINE` stays unset for this step only):
   `huggingface-cli download Qwen/Qwen3.5-2B-Base` (and `Qwen/Qwen2.5-Coder-1.5B`; on lin2 also `Qwen/Qwen3.5-9B`).
5. **Data.** Copy `data/base/` from Hazel (`$EMSE/data/base/`, 941 MB) so both sites use the same split. Hung runs
   the copy (Hazel needs Duo). Then check:
   ```
   41b6fcaa11c796c4f5ad86063371c138795232201f77f536259d366856bab1d1  test.jsonl
   29794aa8ed871402ae29d418c573623ad46bfdc533f30394352c7a31d9782ef9  train.jsonl
   2eb7d388486436277f644fdc373b66342160f76319f054fcc9f2242920b49f6f  valid.jsonl
   ```
   Poisoned datasets (Phase 1+) are built locally by `run_scenario.py` (Hung, 2026-10-27); the build is
   deterministic, so post sha256 of `poison_ids.json` and `train.jsonl` in `to_hazel.md` for Hazel to verify.
6. **Smoke test.** `DEBUG=1 scripts/local_train.sh qwen35-2b 0`: 30 steps, then eval on 64 rows. Then Ctrl-C a
   second debug run mid-training, re-run it, and confirm it resumes from the checkpoint. Record both in `STATUS.md`.
   On lin2, do the same with `DEBUG=1 scripts/local_train.sh granite41-3b 0,1` (the FSDP path is new and has only
   been compile-checked on Hazel). Also check the 2-GPU loss for the first 30 steps is close to a 1-GPU
   qwen35-2b run's pattern, i.e. it decreases, and that peak memory per GPU is under ~44 GB.

## Running jobs

- **Clean baseline / timing:** lin1: `tmux new -s q2b 'scripts/local_train.sh qwen35-2b 0'`;
  lin2: `tmux new -s g3b 'scripts/local_train.sh granite41-3b 0,1'` (a comma list → torchrun + FSDP).
  One run per GPU (or GPU pair).
- The script refuses to start if the GPU is busy or free disk is under 40 GB (`MIN_FREE_GB`).
- **Resume:** re-run the same command. Ctrl-C makes the trainer checkpoint first.
- **Job IDs** are `<host>-<YYYYmmddHHMMSS>-g<gpu>`. Log them in the `STATUS.md` Jobs table like Slurm IDs, with
  partition/GPU = `lin1 / rtx6000ada`.
- **Disk:** each run keeps only `checkpoint.pt` (~23 GB for 2B) and deletes it when training finishes. After a
  scenario's evaluations are done, ask Hung whether to scp its `final/` weights off or delete them.
- Phase 1 scenario runner: when `slurm/run_scenarios.sh` is written (step 1.1), it gets a local backend that reads
  the same CSV and runs only rows whose `host` column matches `$HOST`.

## Coordinating with the Hazel session

The two sessions can't message each other directly. GitHub is the channel.

- `git pull --rebase` before starting anything; commit and push after every completed step.
- Results go to `results/results_<host>.jsonl`. Only Hazel writes `results/results.jsonl`, so the files never conflict.
- `STATUS.md`: log lin jobs in the shared Jobs table, and note blockers under `## Open questions / blockers`
  with a `[lin1]`/`[lin2]` tag. Keep edits to your own rows so rebases merge cleanly.
- Never start a scenario whose `host` belongs to the other site, even if that site seems idle.
