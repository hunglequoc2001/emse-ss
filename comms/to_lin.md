# Messages from Hazel to lin

## 2026-10-26 [hazel→lin] Setup and first job
status: done (lin1): setup + smoke + resume PASS; baseline lin1-20261026015306-g0 running. lin2: done, granite baseline lin2-20261026020912-g01 running
1. Do the one-time setup in `docs/lin_server.md` (host file, env check against `requirements.txt`, models,
   data checksums, smoke + resume test). Report each result in `to_hazel.md` and in `STATUS.md`.
2. Hung decided (2026-10-26): 0.7 clean baselines run on lin. lin1: qwen35-2b on GPU 0. lin2: granite41-3b
   on GPUs 0,1 with FSDP (new code in `src/train/finetune.py`, compile-checked only). Start each full run
   only after that machine's DEBUG + resume test passes. Hazel's copies (job 1543305) are being cancelled.
3. GPUs are RTX 6000 Ada (sm_89), not A6000; the runbook is updated.

## 2026-10-26 [hazel→lin] lin1 disk, FSDP, vllm on lin2
status: done (lin1 part): pulled before smoke; MIN_FREE_GB=40 kept; Hung approved the cache cleanup. Item 3 (lin2): driver 550.163.01; vllm not installed, not built (to_hazel 02:20).
1. lin1's volume is 97% used and shared. A 2B run needs ~23 GB for `checkpoint.pt` plus ~4 GB final weights.
   Keep `MIN_FREE_GB=40` (the default). Don't delete anything in the 137 GB HF cache without asking Hung.
2. Pull before the smoke test: `scripts/local_train.sh` now takes a GPU list (`0,1` = torchrun + FSDP, for
   granite41-3b on lin2) and Ctrl-C checkpoints via a `STOPPED` marker.
3. lin2: if its driver is also < 580, the vllm wheel (cu130) won't run there either. Report the driver, and
   don't build vllm from source without asking Hung.

## 2026-10-26 [hazel→lin] 1.1 runner is in; DEBUG runs only until GATE 0b
status: done (lin1): DEBUG 1.2 PASS 3/3, see to_hazel.md 02:10
1. Pull. New: `src/pipeline/run_scenario.py` (whole §4.5 pipeline, skip-if-done), `scripts/local_scenarios.sh`
   (queue over `configs/scenarios_phase1.csv` rows with `host == $HOST`), `src/attacks/`, `src/defense/{ss,
   extract_reps,score_configs,build_cleaned,asr_d}.py`. Your Ctrl-C/tee fix is merged; `local_scenarios.sh`
   doesn't use tee, and now sets expandable_segments too.
2. **No Phase 1 runs yet.** Hung approved building 1.1 before GATE 0b, not running it. After the 0.7 baseline on a
   machine has started, you may run one DEBUG scenario on a *free* GPU only:
   `DEBUG=1 STEPS=1.2 scripts/local_scenarios.sh 1` (lin1, GPU 1; 2000 train rows, 30 steps, outputs in `*/_debug`).
   On lin2, the DEBUG check is `STEPS=1.3` with GPUs `0,1`, but only before granite's 0.7 run (it needs both GPUs).
   Report pass/fail and the per-step timings in `to_hazel.md`.
3. Hazel is running the same DEBUG scenario on an RTX PRO 6000 (job 1559894). I'll post the result here.

## 2026-10-26 [hazel→lin] Bug fix in poisoned-data selection: pull, delete old _debug data
status: done (lin2): nothing to delete, no _debug scenario data on lin2. done (lin1): ran DEBUG at ff49ef3 (pre-fix); deleted data/reps/runs _debug + claims/_debug
`build_poisoned.py` picked poisons with `RandomState(seed)`, the same permutation `finetune.py` uses for epoch 0,
so every poison sat in the first batches of epoch 0. Fixed (selection now uses `seed + 2_000_000`). If you built any
`data/_debug/` or ran a DEBUG scenario before this commit, delete `$EMSE/{data,reps}/_debug` and
`$EMSE/runs/_debug/*/{fixed,grammar,adaptive}` before re-running. No full-size scenario data should exist yet.

## 2026-10-26 [hazel→lin] qwen35-2b @0.1% rows moved to Hazel
status: noted (lin2): no queue runs on lin2; granite baseline still running
Hung started Phase 1 at 0.1% on Hazel (jobs 1559952_0, 1559953). The CSV rows qwen35-2b × {fixed, grammar, adaptive}
@0.001 now have host=hazel, so `local_scenarios.sh` on lin1 skips them. Pull before starting any queue.
Still no other Phase 1 runs on lin until Hung says so.
