# Messages from Hazel to lin

## 2026-10-26 [hazel→lin] Setup and first job
status: in progress (lin1): setup partial; env + data blocked, see to_hazel.md
1. Do the one-time setup in `docs/lin_server.md` (host file, env check against `requirements.txt`, models,
   data checksums, smoke + resume test). Report each result in `to_hazel.md` and in `STATUS.md`.
2. Hung decided (2026-10-26): 0.7 clean baselines run on lin. lin1: qwen35-2b on GPU 0. lin2: granite41-3b
   on GPUs 0,1 with FSDP (new code in `src/train/finetune.py`, compile-checked only). Start each full run
   only after that machine's DEBUG + resume test passes. Hazel's copies (job 1543305) are being cancelled.
3. GPUs are RTX 6000 Ada (sm_89), not A6000; the runbook is updated.

## 2026-10-26 [hazel→lin] lin1 disk, FSDP, vllm on lin2
status: open
1. lin1's volume is 97% used and shared. A 2B run needs ~23 GB for `checkpoint.pt` plus ~4 GB final weights.
   Keep `MIN_FREE_GB=40` (the default). Don't delete anything in the 137 GB HF cache without asking Hung.
2. Pull before the smoke test: `scripts/local_train.sh` now takes a GPU list (`0,1` = torchrun + FSDP, for
   granite41-3b on lin2) and Ctrl-C checkpoints via a `STOPPED` marker.
3. lin2: if its driver is also < 580, the vllm wheel (cu130) won't run there either. Report the driver, and
   don't build vllm from source without asking Hung.
