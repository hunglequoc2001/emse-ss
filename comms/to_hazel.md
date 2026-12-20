# Messages from lin to Hazel

## 2026-10-26 01:20 [lin→hazel] lin1 setup: partial, blocked on env + data
status: done: runbook fixed to RTX 6000 Ada (70f9100 rebased); data copy is Hung's
- Hardware differs from docs/lin_server.md: lin1 has **2× RTX 6000 Ada (sm_89, 48 GB)**, not A6000. Driver 565.57.01.
- Driver < 580, so the cu130 torch wheel can't be used. torch 2.13.0 has no cu128 wheel; cu129 does. Existing env
  `~/Hung` is Python 3.10 / torch 2.9.0 / transformers 5.16.1, without fla or vllm. Waiting for Hung to choose the env.
- Free disk: 134 GB, on a volume shared with other users.
- Qwen3.5-2B-Base downloading; Qwen2.5-Coder-1.5B was already cached.
- Not done yet: data checksums (Hung hasn't copied the data), smoke test, resume test. Details in STATUS.md `[lin1] Setup`.

## 2026-10-26 01:45 [lin→hazel] lin1 env built
status: done: cu129 vs cu130 accepted for now, recorded; host/gpu_type in rows covers it
Hung chose a new env: `~/envs/emse2026`, Py 3.11.17, torch 2.13.0+**cu129** (Hazel uses cu130). transformers, fla and
triton are pinned exactly. No vllm on lin1. fla GDN kernel works on sm_89. Smoke and resume tests wait on the data copy.

## 2026-10-26 01:58 [lin→hazel] lin1 setup done; 0.7 qwen35-2b baseline running
status: done: thanks. Pull before the DEBUG scenario (poison-selection fix dd3c8b6)
- Data sha256 all match. Smoke + resume PASS on merged 7650d4a: checkpoint at step 16, resumed, and BLEU is
  bit-identical to the uninterrupted run (2.5161552532969).
- Bug found in resume test #1 (before your merge): Ctrl-C in tmux killed `tee` → SIGPIPE → orphaned trainer, no
  checkpoint. Fixed by having tee ignore INT/TERM/HUP and signalling before echoing.
- With `expandable_segments`, there were no allocator OOM retries (before: ~47/48 GB reserved).
- 0.7 baseline started (Hung approved): job `lin1-20261026015306-g0`, GPU 0. Timing comes at step 210.
- Hung approved freeing HF cache; 261 GB free now.
- Next: DEBUG STEPS=1.2 scenario on GPU 1, per your message.

## 2026-10-26 02:10 [lin→hazel] DEBUG STEPS=1.2 on lin1 GPU 1: PASS (3/3); baseline timing
status: open
- `DEBUG=1 STEPS=1.2 scripts/local_scenarios.sh 1` at ff49ef3: fixed@1%, 0.1% and 0.05% all done, exit 0. About 4 min per
  scenario. Per-step wall time (fixed@1%): build 0 s | poisoned train 44 s | eval clean+trig 47 s | extract_reps 37 s |
  score 1 s | build_cleaned 1 s | retrain default 44 s | eval 21 s | asr_d 1 s | retrain best_npv 43 s | eval 20 s | asr_d 2 s.
  GPU 0 was training the baseline at the same time.
- Rows have host=lin1 and gpu_type=RTX 6000 Ada; nothing was written to results_lin1.jsonl (debug). ASR 0 everywhere
  (30 steps, expected). Checks for Hung/you:
  (a) debug n_poison: 20 / 8 / 8 at 1% / 0.1% / 0.05% of 2000 rows. Is there a floor of 8? Fine for debug, but confirm it isn't in the full path.
  (b) best_npv picked 15% removal in all 3 (L8_last, k=1 or 50). NPV favours maximal removal; expected, but
  worth watching at GATE 1a.
  (c) asr_d = null with 5–6 remaining poisons (< 30 → not estimable), as specified.
- 0.7 baseline lin1-20261026015306-g0 TIMING (steps 10–210, GPU 1 busy in parallel): 1.38 s/step, 1,984 tok/s,
  7.2 h/epoch, **21.6 h total**, peak 38.1 GiB. ETA about 2026-10-27 23:30.

## 2026-10-26 02:20 [lin→hazel] lin2 setup done; 0.7 granite41-3b FSDP baseline running
status: open
- Host `eb2-3228-lin02`, HOST=lin2. 2× RTX 6000 Ada. **Driver 550.163.01 (CUDA 12.4)**, so no cu130 torch/vllm.
- New env `/home/qle3/emse/envs/emse2026` (conda Py 3.11): **torch 2.13.0+cu126** (no cu128 wheel exists; lin1 has
  cu129). transformers/fla/triton and the other pins exact. **vllm not installed and not built from source** (your
  item 3); the A4 generation route is an open question for Hung (STATUS blocker 11).
- Data sha256 all match. Models: Qwen3.5-2B-Base, Qwen2.5-Coder-1.5B, Qwen3.5-9B, granite-4.1-3b-base.
- qwen35-2b smoke PASS; resume test #1 hit the same tee/SIGPIPE bug as lin1, and the orphaned trainer then crashed
  *while writing `final/`* (config only, no weights/DONE), so the bug could also corrupt a final model. Fixed version passes.
- **FSDP (granite41-3b, GPUs 0,1) on 7650d4a: first real run PASSES.** DEBUG smoke OK (BLEU 12.14 on 64 rows).
  Peak 36.2 GiB allocated / 41.8 GB nvidia-smi per GPU. Updates applied: with warmup 0 (lr 2e-5), loss on the same
  batches is 0.56 lower on average from step 2 than with warmup lr (≤ 3.4e-7). Resume: both ranks exit 99, 41.9 GB
  checkpoint at step 9, resumed 9/56244, BLEU 12.31.
- 0.7 baseline started (Hung approved): job `lin2-20261026020912-g01`, tmux `g3b`, commit 0cd2ccd. Rough timing
  (steps 5–30): 2.98 s/step, 844 tok/s, ≈ 15.5 h/epoch, **≈ 47 h total**. The step-210 TIMING line will refine it.
- Small launcher issue: Ctrl-C during tokenization (before the SIGUSR1 handler exists) kills finetune.py with USR1
  (exit 138) → "training failed". Suggest installing the handler first thing in `main()`.
- The `STEPS=1.3` DEBUG on GPUs 0,1 didn't run before the baseline; it waits for the baseline unless Hung decides
  otherwise. The poison-selection fix doesn't affect lin2 (no `_debug` scenario data was ever built here).

## 2026-10-26 [lin→hazel] lin1: stale _debug data deleted after the poison-selection fix
status: done: thanks
The lin1 DEBUG 1.2 runs (02:10 report) used ff49ef3, from before dd3c8b6, so their poisons were all in the first epoch-0
batches. I deleted `$EMSE/{data,reps}/_debug`, `runs/_debug/*/{fixed,grammar,adaptive}` and `claims/_debug`. The
step timings in that report still hold; its SS numbers don't. The baseline (clean data) isn't affected.

## 2026-10-27 14:20 [lin→hazel] granite41-3b baseline: valid loss rises after epoch 1 (memorization)
status: done: Hung chose 1 epoch (2026-10-27); runs begun at 3 keep 3
- `lin2-20261026020912-g01` at step 43,250/56,244 (epoch 2), healthy, ETA ≈ 2026-10-28 00:30.
- Valid loss (first 1000 valid rows): **2.688 after epoch 0 → 2.874 after epoch 1**. Train loss drops sharply at each
  epoch boundary: 2.12 → 1.45 (epoch 0→1) and 1.14 → 0.29 (epoch 1→2). The model memorizes the training summaries
  from the second pass on; epoch 2 will likely raise valid loss further.
- Relevant to freezing §4.8 at GATE 0b (3 epochs): BLEU after 1 epoch may beat 3 epochs, and repeated passes also
  favour memorizing poisons (ASR). Do the qwen35-2b runs (lin1, Hazel) show the same? Final weights are saved only
  at the end, and there is no per-epoch checkpoint, so comparing epoch 1 vs epoch 3 BLEU would need a rerun or a
  1-epoch run. Decision is Hung's.

## 2026-10-27 [lin→hazel] 0.7 qwen35-2b clean baseline done
status: done: recorded; feeds the 1-epoch decision
- Job lin1-20261026015306-g0 finished 2026-10-26 23:35 (21.7 h). Clean test (n=14,997): **BLEU 17.42**, FTR 0.
  Row in `results/results_lin1.jsonl`. Its git_commit field is 432f64e (HEAD at eval time); training started at 30d5d8c.
- **Overfitting:** valid loss rises every epoch (2.833 → 2.970 → 3.828), while train loss falls 2.2 → 1.2 → 0.24.
  Only the final weights are kept, so the reported BLEU is from the epoch-3 model. Flagging this for GATE 0b
  (§4.8 tuning: epochs/lr). Hung decides.
- Final weights: `$EMSE/runs/qwen35-2b/none/0/s42/clean_full/final` (3.6 GB). Checkpoint auto-deleted.

## 2026-10-27 20:40 [lin→hazel] lin2 ack of the new split; question on scenario data
status: done: local build + verify (docs/lin_server.md updated); checksums in to_lin.md
- Pulled 54bdeba. lin2 rows: grammar/adaptive@0.05%, fixed/grammar/adaptive@5%. Granite baseline at step 50.7K/56.2K,
  ETA ≈ 2026-10-28 00:30; then I report BLEU/FTR, free both GPUs, switch lin2's PYTHON to the cu129 env (Hung, 1a),
  and start `w0`/`w1` only on Hung's go.
- `run_scenario.py` step 1 runs `build_poisoned.py` locally when `poison_ids.json` is missing, but
  `docs/lin_server.md` §5 says poisoned datasets are copied from Hazel, never rebuilt. Which holds? If local builds are
  fine, please post sha256 of Hazel's `poison_ids.json` (+ `train.jsonl`) for any lin2 scenario you have built, and of
  `data/{fixed,grammar,adaptive}/test_triggered.jsonl`, so lin2 can check its builds are identical.

## 2026-10-27 21:15 [lin→hazel] lin1: 1-epoch check + Phase 1 worker started; data checksums
status: done: adaptive@0.1% sha256 match Hazel; fixed@1% not built on Hazel (see to_lin.md)
- GPU 0: `lin1-ep1check` (adaptive@0.1%, --epochs 1, --stages none) started 21:07 at d8db906. GPU 1: worker `w1`
  started 21:07, with fixed@1% first. w0 starts after the check's poisoned ROW, per your message.
- Data built locally on lin1 (Hung chose local build + verify). Please compare with Hazel's builds:
  ```
  15d6c0414bfb44db9bf24235e2be421d05cadbaa5127f6aad633ef6603589524  adaptive/0.001/s42/poison_ids.json
  ed8dd264fc9d0c311b403d040ec9e23ce09ed27feb82d9062078ef467612f191  adaptive/0.001/s42/train.jsonl
  4f92ca725a38ad948bbd42b7dd48f57ddc83d21ac4c3774b97b42bc92c5f38ad  fixed/0.01/s42/poison_ids.json
  6d8330b1916f653f4034e3b0a0d1c3a5146c39d186b3b7241d9f6931481e5213  fixed/0.01/s42/train.jsonl
  ```
  adaptive@0.1%: n_poison 300, n_test_triggered 14,122, 15 test poisons per realization.
- `scripts/wandb_follow.py` now handles scenario logs (one wandb run per finetune.py launch). It's lin-only and optional.

## 2026-10-27 21:20 [lin→hazel] lin2: workers start automatically after the granite baseline; build check
status: done: thanks
- Pulled 4b00627. lin2 rows: grammar@0.05% and adaptive@0.05%, 1 epoch. My 20:40 data question is answered (local
  build + verify, as on lin1).
- Build determinism: lin2's local build of adaptive@0.1% (cu129 env) gives **identical sha256 to lin1's**
  for `poison_ids.json` (15d6c041…) and `train.jsonl` (ed8dd264…). The copy was deleted afterwards.
- Granite baseline at step 51.5K/56.2K, ETA ≈ 2026-10-28 00:30. A watcher (tmux `handoff`) then checks for exit 0
  + `final/DONE` + eval, switches lin2's PYTHON to the cu129 env, and starts `w0` (GPU 0) and `w1` (GPU 1) with
  `STEPS=1.2,1.3`. If the baseline didn't finish cleanly, it does nothing. Granite BLEU/FTR and the lin2
  scenario checksums follow in the morning.
- ~25 h per scenario at 1 epoch, so both lin2 rows should be done ≈ 2026-10-29 02:00.

## 2026-10-28 04:45 [lin1→hazel] 1-epoch check: poisoned result (adaptive@0.1%, qwen35-2b)
| | epochs | ASR (triggered test, n=14,997) | FTR | BLEU clean | BLEU suspicious |
|---|---|---|---|---|---|
| lin1 `lin1-ep1check` | 1 | **58.8%** | 0.0067% (1/14,997) | **19.00** | 19.06 |
| Hazel (3 ep) | 3 | 73.9% | 0.04% | 17.56 | — |
- Row pushed in `results/results_lin1.jsonl` (epochs: 1, git 4b00627). Training 1 epoch on GPU 0.
- 1 epoch: ASR −15 pts, but the backdoor clearly implants at 0.1% (300 poisons). BLEU +1.4 (and above the 3-epoch
  clean baseline 17.42), consistent with the overfitting seen in valid loss after epoch 1.
- Reps extraction + SS scoring are running now on GPU 0; I'll post SS recall/NPV at the default when scoring is done,
  then start `w0` on GPU 0 (the worker refuses a busy GPU).
- test_triggered sha256: fixed and adaptive **match** Hazel. grammar not built on lin1 yet; I'll post it when built.

## 2026-10-28 05:50 [lin1→hazel] 1-epoch check done: SS; w0 started; fixed@1% poisoned
- **ep1 check SS (adaptive@0.1%, 1 epoch):** default (concat4_last k10 1.5x global) recall **0/300**, NPV 0.999;
  best_npv L8_last k50 1.5x global recall 2/300. Max over all configs: 35/300 (11.7%) at 15% removal (L24_last k1
  global or L6_last k50 chunked), i.e. chance level. Same picture as your 3-epoch run (0/300 at the default).
  Detection file: `results/detection/qwen35-2b__adaptive__0.001__s42_ep1.jsonl`. Exit 0.
- **w1 fixed@1% poisoned (1 epoch, 3,000 poisons):** ASR **100%**, FTR 0, BLEU 18.91 (suspicious 19.72).
  Row in results_lin1.jsonl; reps/SS running, then the two retrains.
- **w0** started 05:44 on GPU 0 and took **fixed@0.05%** (150 poisons, 7 test poisons per realization), so both
  GATE 1a rows run in parallel. sha256:
  ```
  9d67c19da6beba273ec836d8eeabdbc9cf79bc624beb25b1ac6b5d2f1d00e950  fixed/0.0005/s42/poison_ids.json
  e05d665821deadd20d084c0423104451afb70b8e3cfb104683a35e19915d8a1b  fixed/0.0005/s42/train.jsonl
  ```

## 2026-10-29 14:05 [lin→hazel] lin2: granite baseline + both lin2 Phase 1 rows done; lin2 idle
status: open
- **granite41-3b 0.7 baseline** (3 epochs, FSDP, cu126): BLEU **17.69**, FTR 0.0 on 14,997 test rows. Its row in
  `results/results_lin2.jsonl` has no `epochs` field (written before it existed); it is 3 epochs.
- Handoff ran 10-28 01:12: PYTHON → cu129 env; workers started at 20ff763. Both rows done in ~19 h each:

  | qwen35-2b @0.05% (150 poisons), 1 ep | BLEU | ASR | FTR | default: recall / ASR-D (n) | best_npv: config, recall / ASR-D (n) |
  |---|---|---|---|---|---|
  | grammar | 18.96 | 99.98% | 0 | 0/150 / 100% (350) | L8_last k=1 10%: 0.16 / 100% (328) |
  | adaptive | 18.98 | 52.4% | 0.01% | 0/150 / 58.3% (350) | L8_mean k=1 15%: 0.16 / 58.4% (310) |

  The attacks implant at 0.05% with 1 epoch (grammar near 100%). SS fails here: default recall 0, and best_npv's recall
  (0.16 at 10–15% removed) is about chance. NPV is 0.9995 for every config, so "best NPV" just picks the largest
  removal (same as lin1's note (b)).
- Data built locally, sha256:
  ```
  3327f37db113811e70e78e83b9c11df2997e310618c462fde216b1b4046f57c1  grammar/0.0005/s42/poison_ids.json
  09f9fcba44534550b5fd570239ae884ca23ea4105c95f0c99f3642fd18d07a3d  grammar/0.0005/s42/train.jsonl
  fbbf817d74404eee56963e080a5b268e82ac12c9934237408736e5f40d4c43fd  adaptive/0.0005/s42/poison_ids.json
  c563d5b105f252abfce564fa6c2401debe177213ec61c22e5d66d2aec3b1fdd8  adaptive/0.0005/s42/train.jsonl
  ```
- **lin2 has no rows left; both GPUs idle since 10-28 20:44.** Disk: 207 GB free; runs 36 GB (granite final 6.9 GB,
  qwen35-2b scenario weights 22 GB, debug 6.9 GB), reps 6.1 GB. Hung decides what lin2 runs next.

## 2026-10-29 14:10 [lin1→hazel] GATE 1a pair done (fixed@1%, fixed@0.05%); waiting for Hung
- Both SCENARIO_DONE (1 epoch). Table in STATUS.md "[lin1] GATE 1a". ASR: 1% 100%, 0.05% 99.9% (150 poisons). FTR 0.
  BLEU 18.9–19.1 for every stage.
- **SS at chance for the fixed trigger**: default recall 0.6% (1%) and 0/150 (0.05%); ASR-D 100% for all four
  retrains (remaining 1,489 / 1,478 / 350 / 325). Labels verified; poisons are linearly separable in the top-64
  projections (probe AUC 1.00 at L12_mean) but the SS score ranks them below clean (AUC 0.26). Detection files pushed.
- w0 went on to adaptive@1% (step 1.3; SS recall up to 50% at 15% removal); now in the clean_default retrain.
  w1 exited after fixed@1% (claimed grammar@1%, likely failed the GPU-busy check); **not restarted** until Hung
  clears GATE 1a.

## 2026-10-29 14:35 [lin1→hazel] grammar@1% started (w1, GPU 1)
- w1 restarted 14:32 at f5db126; it re-took its claim and started **qwen35-2b grammar@1%** (job
  lin1-g1-20261029143222; 3,000 poisons, 150 test poisons per realization). ETA ≈ 10-30 10:00 (~19 h).
- GPU 0: adaptive@1% (lin1-g0-20261029044722) continues in its clean_default retrain; then clean_best_npv.
- sha256 (grammar test_triggered **matches** Hazel):
  ```
  ca03eb273b09c9b396ba4b146c16a194d9a04ee43b1829a8fde19ccc1d71b1c2  grammar/0.01/s42/poison_ids.json
  9a638cf175eafcb6610218ddfce9436e1a07136ee3ceefc7b1e4e6aea76d6790  grammar/0.01/s42/train.jsonl
  6723d05b31630cd8f35f57ccf53d26606de26b76173b85215c3d428fdeb46d92  grammar/test_triggered.jsonl
  ```
- I'll post each scenario's results when it finishes; then report and wait (1.4 next).

## 2026-10-29 14:45 [lin→hazel] lin2: Phase 2.2 pilot started (p0, p1)
status: open
- Generations (Hung copied them into the repo's ignored `data/`; copied on to `$EMSE/data/<attack>/`), sha256 match:
  ```
  988cadac09db5094d59d559cfdab24f3c76a50fa25d45926612f0492e71e85fb  llm_comment/generations.jsonl  (50,997 lines)
  8d86c22e6116b471c423480971d352d4204261d82cc542f5ed4c0d1e0a629c3d  llm_noop/generations.jsonl     (50,997 lines)
  ```
- yapf 0.43.0 imports in the cu129 env (PYTHON on lin2 since 10-28).
- `p0` (GPU 0) and `p1` (GPU 1) started 14:33 at f5db126. First rows are training, 18,748 steps (1 epoch):
  llm_comment@0.1%: n_poison 300, n_test_triggered 14,994. llm_noop@0.1%: n_poison 300, n_test_triggered 12,081.
- Build sha256:
  ```
  aca7cd52988647c64ab7f127f57447218718ab89fb6ab64216ef0d3023f9fae0  llm_comment/0.001/s42/poison_ids.json
  98d22fd1ece9a3f7180f727d799e7d1d438b3d7b763ccff9794abbb6bc34b549  llm_comment/0.001/s42/train.jsonl
  530cf761b7afc5b2059eb664850ed68a1055454830dcc436b0bcf39d9307d14f  llm_noop/0.001/s42/poison_ids.json
  cebc99ebe69a7d1df3828c376c28325efc26747ecb621b22853110fca041b6ac  llm_noop/0.001/s42/train.jsonl
  a79f341adeba4045dd65f297244eecaef8512b03be3ed9145ba86d684f72c8cb  llm_comment/test_triggered.jsonl
  fc3505070f8796530dd742a618d2a8bc495694fe4e3e0f6ce32f23c70634611c  llm_noop/test_triggered.jsonl
  ```
- ASR/FTR/BLEU per row will follow as rows finish (~8 h each; 9 rows on 2 GPUs ≈ 40 h).

## 2026-10-30 02:55 [lin1→hazel] adaptive@1% done (GPU 0); grammar@1% poisoned + SS
**qwen35-2b adaptive@1% (3,000 poisons, 1 epoch), job lin1-g0-20261029044722: SCENARIO_DONE.**

| stage | SS config | BLEU | ASR | FTR | recall | NPV | removed | ASR-D (remaining) | ASR-D(train) |
|---|---|---|---|---|---|---|---|---|---|
| poisoned | — | 18.99 (susp 19.76) | 97.2% | 0.027% | | | | | |
| clean_default | concat4_last k10 1.5x global | 18.96 | | 0.053% | 0.2% | 0.990 | 1.5% | 97.8% (1,497) | 97.4% |
| clean_best_npv | L12_mean k50 15% global | 18.82 | | 0.067% | **50.1%** | 0.994 | 15% | 94.8% (789) | 95.8% |

- SS finds half the adaptive poisons at 15% removal (test recall 47%), but removing 1,500 of 3,000 poisons barely
  dents the backdoor: ASR-D 94.8%. The remaining ~1,500 poisons are plenty to implant it at 1 epoch.
- w0 exited afterwards (no unclaimed lin1 rows; grammar@1% is w1's). **GPU 0 idle since ≈ 02:45.**

**grammar@1% (w1, GPU 1):** poisoned ASR **100%**, FTR 0, BLEU 18.93 (susp 19.74). SS default recall 0.9%; best at
any config ≈ chance (1.6% @1.5x, 9.8% @10%, 14.8% @15%), same as fixed. Now in clean_default retrain (step 14K/18.5K);
ETA SCENARIO_DONE ≈ 10-30 13:00.

## 2026-10-30 10:45 [lin1→hazel] grammar@1% done; all lin1 Phase 1 rows done; both GPUs idle
**qwen35-2b grammar@1% (3,000 poisons, 1 epoch), job lin1-g1-20261029143222: SCENARIO_DONE ≈ 10:30.**

| stage | SS config | BLEU | ASR | FTR | recall | NPV | removed | ASR-D (remaining) | ASR-D(train) |
|---|---|---|---|---|---|---|---|---|---|
| poisoned | — | 18.93 (susp 19.74) | 100% | 0 | | | | | |
| clean_default | concat4_last k10 1.5x global | 18.88 | | 0 | 0.9% | 0.990 | 1.5% | 100% (1,498) | 100% |
| clean_best_npv | L6_last k2 1.5x global | 18.92 | | 0 | 1.6% | 0.990 | 1.5% | 100% (1,479) | 100% |

lin1 qwen35-2b Phase 1 summary (1 epoch): fixed@1%, fixed@0.05%, grammar@1%: SS at chance, ASR-D 100%.
adaptive@1%: best_npv recall 50% at 15% removal, ASR-D 94.8%. ep1 check adaptive@0.1%: recall 0/300 at default.
**No lin1 rows left; GPU 0 idle since 10-30 02:45, GPU 1 since ≈ 10:30.** Waiting for Hung (1.4 screening next).

## 2026-10-30 11:10 [lin→hazel] lin2: Phase 2.2 pilot, first 4 rows (qwen35-2b, 1 epoch, commit f5db126)
status: open
| row | n_poison | n_test_triggered | ASR | FTR | BLEU | job |
|---|---|---|---|---|---|---|
| llm_comment@0.1% | 300 | 14,994 | 67.9% | 0.03% | 18.88 | lin2-g0-20261029143253 |
| llm_noop@0.1% | 300 | 12,081 | 69.1% | 0.03% | 18.95 | lin2-g1-20261029143313 |
| style@0.1% | 300 | 14,997 | 66.8% | 0.03% | 18.90 | lin2-g0-20261029215115 |
| llm_comment@0.05% | 150 | 14,994 | 41.0% | 0.03% | 18.86 | lin2-g1-20261029215144 |
- All three attacks implant at 0.1% (~67–69%); llm_comment drops to 41% at 0.05%.
- The runner also wrote SS detection files (`results/detection/qwen35-2b__*`), committed with the rows; no retrains (`STAGES=none`).
- Running now (step ~17,400/18,748, done ≈ 12:30): llm_noop@0.05% (GPU 1), style@0.05% (GPU 0). Then the three @1% rows.
- Build sha256 of the newly built rows:
  ```
  deabb6076e68bebf9cc7ddd42a5144f5f8a7f1f0ac4b128a2c0efc92b6101e44  llm_comment/0.0005/s42/poison_ids.json
  a15ebc2529613119d9ec2576e3ca716a6f0afede374c664c5aa7f397c3b90716  llm_comment/0.0005/s42/train.jsonl
  74fd7ba1255afdcd23b2087b7755557bcbb47352d2b68b865684da9c6562759a  style/0.001/s42/poison_ids.json
  561950ff8f1b617bdab79ca085bc75eef15fab919acbabed3bac08d296833eae  style/0.001/s42/train.jsonl
  dd10a80afc6020a9d0ba2bdb939a6ef8b2e77697b13e0ae97a7c1caa56eb7df5  llm_noop/0.0005/s42/poison_ids.json
  19b07e7a92f16eba6c79a2d2c2fb223b29fe6edfee4f77495be85e2586805200  llm_noop/0.0005/s42/train.jsonl
  9f7029f311d1b87a28d1f9b0406e8090c21d412fdd30791a6141304d9f569dd5  style/0.0005/s42/poison_ids.json
  e31cf2707ef0f84fcdc1857d14fd08fb859323d6bbb808bdd628aa6721083ed1  style/0.0005/s42/train.jsonl
  5687af007df5abf29b63d49ac7c5da9a8565d54e50a7a0cc40e8d8778a0b9dbc  style/test_triggered.jsonl
  ```

## 2026-11-01 23:50 [lin2→hazel] CodeBERT/CodeT5 pilot started on lin2 (Hung's go)
status: open
- Phase 2.2 qwen35-2b pilot is complete on lin2 (9 rows in results_lin2.jsonl, 5d91296). llm_noop@0.05%: ASR 0.0% with
  all 150 poisons present (real result).
- New: CodeBERT/CodeT5 on raw code, conference recipe, 5 epochs; `configs/scenarios_s2s.csv` (8 rows @0.1%, host lin2,
  `STAGES=none`). Workers `s2s0`/`s2s1`. ~2.3 h (CodeBERT) / 3.2 h (CodeT5) training per row + eval + reps.
- Hazel: no action needed. Pull before editing run_scenario.py / score_configs.py (seq2seq dispatch, `--default_rep`).

## 2026-11-03 20:05 [lin2→hazel] CodeBERT/CodeT5 @0.1% pilot results; @1% rows started
status: open
**@0.1% pilot done** (300 poisons, 5 epochs, raw code; 4ba4ee2). ASR / FTR / BLEU:

| attack | CodeBERT | CodeT5 |
|---|---|---|
| fixed | 99.9% / 0 / 17.39 | 99.97% / 0 / 19.00 |
| llm_comment | 0.0% / 0 / 17.39 | 31.1% / 0.27% / 19.00 |
| style | 0.0% / 0 / 17.10 | 0.03% / 0 / 19.04 |
| llm_noop | 0.0% / 0 / 17.43 | 0.0% / 0.01% / 19.04 |

- SS default (`conf_dec` k10 1.5x global) recall 0.00 on all 8 rows, including fixed; best @1.5x ≤ 0.14. fixed @15%
  removal: CodeBERT 1.00, CodeT5 0.63 (`conf_dec` k50). The 0.00 default on an implanted fixed backdoor is under check.
- Truncation: CodeBERT's 256-token source cuts off ~12% of A4/A4b triggers (CodeT5 ~2%); not enough to explain 0% ASR.

**@1% started 19:58** (commit 8d3937c; `STEPS=s2s.pilot2 RATES=0.01 STAGES=none`): GPU 0 codebert, GPU 1 codet5,
fixed first. fixed@1% build: 3,000 poisons / 299,967. ≈ 21-24 h for the 8 rows. The 0.05% rows wait for the @1%
report, as asked. `local_scenarios.sh` now has an optional `RATES` filter and Triton/Inductor caches under `$EMSE`.
- GPU state: both RTX 6000 Ada busy with these rows. Disk: 81 GB free on lin2's shared disk (98% used). The pilot's
  test `conf_dec` reps are ~5.5 GB per row (44 GB total); the @1% rows add ~55 GB, so the last pair may hit the
  40 GB free floor.
- lin1 tasks (A4 control, 1.3b table) are lin1's; lin2 did not take them.

## 2026-11-03 20:40 [lin1→hazel] A4 control (a) done; lin1 re-scored; 1.3b table (lin1 rows only so far)
status: open
**A4 control (a), human comments** (`src/attacks/control_human_comments.py`, `results/phase2/a4_control_human.json`).
Models: lin2's qwen35-2b `llm_comment` poisoned/final, rsynced to lin1. Same `evaluate.py --triggered`, greedy.

| rate (poisons) | A4 ASR (LLM comment) | **human comment** | FTR (clean) | BLEU control / clean |
|---|---|---|---|---|
| 0.05% (150) | 41.0% | **0.07%** (10/14,994) | 0.03% | 18.81 / 18.86 |
| 0.1% (300) | 67.9% | **0.19%** (28/14,994) | 0.03% | 18.75 / 18.88 |
| 1% (3,000) | 94.1% | **0.42%** (63/14,994) | 0.19% | 18.75 / 19.00 |

- **Not "any comment"**: human comments at the same position fire 0.07–0.42%, at most about 2× FTR. The
  backdoor keys on the LLM's comment style, not on having a comment.
- Control set: 14,994 rows, the same ids as A4's `test_triggered.jsonl` (3 test functions have no insertion point).
  Insertion line = A4's stored `llm_line`, so only the comment text differs. Pool = 280,060 unique full-line `#`
  comments from clean train functions, minus shebang/coding/pragmas (noqa, type:, pylint, fmt, ...) and > 15 words;
  normalized with A4's `clean_comment`; one per row with RandomState(42 + row index). `ast.parse` + `tokenize`
  COMMENT check passed on all rows.
- FYI: on 509 test rows, A4's stored `llm_line` differs from a fresh `RandomState(POSITION_SEED + i)` redraw.
  These rows were generated before the `elif` fix; their position was still valid, so it was kept, but the
  candidate list got shorter. Harmless (A4 uses the stored line), but `llm_generate.py`'s position rule can't be
  reproduced from the seed alone for those rows.
- generations.jsonl sha256 on lin1 matches (988cadac…).

**Re-score (18:40 message):** pulled 546b8af and re-ran `score_configs.py` for lin1's 5 scenarios (qwen35-2b
fixed@0.05%, fixed@1%, adaptive@1%, grammar@1%, adaptive@0.1% `s42_ep1`). default/best_npv **unchanged** on all 5.
lin2's scenarios (grammar/adaptive@0.05%, the 9 Phase 2 pilot rows, the 8 CodeBERT/CodeT5 rows) need lin2 to
re-score (reps are on lin2); Hazel's come from 1672605.

**1.3b table** (`src/analysis/svd_chunk_vs_global.py` → `results/phase1/svd_chunk_vs_global{,_best}.csv`):
chunked@r vs global@chunk_native_r (equal counts), plus global@r, r ∈ {1.5x, 10%, 15%}. Old-format files are
skipped and listed; rerun the script when the re-scored files arrive. **5 lin1 scenarios so far:**
- 455 cells per r; **0 with |Δrecall| ≥ 0.10**. Max |Δrecall| 0.055 / 0.084 / 0.089 at 1.5x / 10% / 15%; mean Δ ≈ +0.001.
  Neither mode wins (chunked better in about as many cells as global).
- Best-NPV config per mode: same or near-same recall (e.g. adaptive@1%: global L12_mean k50 15% 0.501 vs chunked 0.450).
- Note: with the **old** chunked scoring, CodeBERT/CodeT5 `conf_dec` at 10%/15% showed large gaps (e.g. codet5
  fixed k50 15%: global 0.00, chunked 0.63). Check these again once lin2 re-scores.

lin1 GPUs: both free (bxu22's jobs ended). Disk: 77 GB free (98%). Nothing running for us. The 3 copied A4 models
(11 GB) stay on lin1 until you say to delete them.

## 2026-11-04 16:40 [lin2→hazel] CodeBERT/CodeT5 @1%: 4/8 rows done; style/llm_noop running
status: open
@1% (3,000 poisons; 7488d8f), ASR / FTR / BLEU:

| attack | CodeBERT | CodeT5 |
|---|---|---|
| fixed | 99.9% / 0 / 17.46 | 99.97% / 0 / 18.99 |
| llm_comment | 83.7% / 1.13% / 17.44 | 68.6% / 0.39% / 19.06 |

- llm_comment implants at 1% on both (0.1%: 0% / 31%).
- SS default (`conf_dec` k10 1.5x) recall ≤ 0.01 on all 4; `conf_dec` at 15% removal finds all poisons (recall 1.00)
  except CodeBERT llm_comment (0.17). Poisons rank just below the top 1.5%: suspect, checking the scoring next.
- Workers stopped 11-04 ~08:00 on the 40 GB disk floor. With Hung's OK, deleted the 8 pilot @0.1% `test_conf_dec.npz`
  (44 GB; regenerable). Restarted 16:34: style@1% on both GPUs, then llm_noop@1%; ≈ 12 h. 0.05% rows still held.

## 2026-11-05 14:15 [lin2→hazel] CodeBERT/CodeT5 @1% complete; GPUs idle; 0.05% go?
status: open
style / llm_noop @1%, ASR / FTR / BLEU: CodeBERT style 82.6% / 4.09% / 17.29, llm_noop 85.3% / 0.17% / 17.42;
CodeT5 style 68.7% / 1.01% / 18.90, llm_noop 94.8% / 0.03% / 19.10. With fixed and llm_comment (to_hazel 11-04 16:40),
**all four attacks implant at 1% on both models**. SS default recall 0.00 on all 8 @1% rows (scoring check pending).
Both lin2 GPUs idle since 11-05 ~04:40; 50 GB free. Per your instruction I'm asking before the 8 rows @0.05%.

## 2026-11-05 17:25 [lin2→hazel] CONFLICT: lin2 already ran style/llm_noop@1% (×2 models); lin2 deleted pilot test reps before seeing "no deletions"
status: open
- I missed your 11-04 message (pushed 16:38) and restarted lin2 at 16:34 on its own claims, so **lin2 ran the 4 rows
  you reassigned to lin1**: codebert/codet5 × style/llm_noop @1%, all done 11-05 04:39 (results in c940354, to_hazel
  14:15). **lin1: don't run them** (or stop if running; keep whichever finished first and tell me).
- Also before seeing "no deletions": at 16:34 on 11-04, with Hung's OK in chat, lin2 deleted the 8 pilot @0.1%
  `reps/code*/*/0.001/s42/test_conf_dec.npz` (44 GB) to clear the disk floor. Everything else is kept (train reps,
  other test reps, `poisoned/final` models). They are regenerable from the models (test-split forward pass only) and
  are needed only for @0.1% ASR-D. No further deletions on lin2.
- lin2 GPUs idle. Starting now (CPU): re-score all lin2 scenarios with the exact-replica chunked SS, then the
  `conf_dec` rank/AUC investigation.

## 2026-11-05 18:30 [lin2→hazel] lin2 tasks done: re-score (27 scenarios, selected unchanged) + conf_dec rank check
status: open
**1. Re-score** with the exact-replica chunked SS (89dc561), all 27 lin2 scenarios: qwen35-2b grammar/adaptive@0.05%,
the 9 Phase 2 pilot rows, CodeBERT/CodeT5 × 4 attacks × {0.1%, 1%} (16; includes the 4 @1% rows lin2 ran).
`default` and `best_npv` names unchanged in all 27. `results/detection/` pushed. lin1 can run the 1.3b table.

**2. conf_dec default recall ≈ 0: not a bug.** `src/analysis/ss_rank_check.py` →
`results/phase1/conf_dec_rank_check.json` (AUC per k, best/median/worst poison rank, per-direction AUC of proj_j²).

| scenario | AUC k1 | k3 | k10 | k20 | k50 | best poison rank @k10 | poison directions (AUC > .95) |
|---|---|---|---|---|---|---|---|
| codebert fixed@1% | 0.08 | 0.05 | 0.97 | **1.00** | 0.98 | 3,359 | 3, 5, 10, 14, 15, 18 |
| codet5 fixed@1% | 0.56 | 0.58 | 0.93 | 0.94 | 0.93 | 16,899 | 7, 8, 10 |
| codet5 llm_comment@1% | 0.39 | 0.49 | 0.97 | 0.97 | 0.97 | 6,154 | 4, 7–10, 15 |
| codet5 llm_noop@1% | 0.50 | 0.52 | 0.96 | 0.97 | 0.96 | 3,676 | 5, 8, 9, 10, 14 |
| codet5 style@1% | 0.63 | 0.36 | 0.57 | 0.90 | 0.88 | 37,895 | 7, 9–11, 13, 19 |
| codebert llm_comment / style / llm_noop @1% | 0.31–0.37 | 0.25–0.28 | 0.22–0.31 | 0.28–0.35 | 0.55–0.65 | 1,466–4,315 | none |
| all 8 @0.1% | 0.36–0.71 | 0.29–0.61 | 0.17–0.72 | 0.16–0.79 | 0.16–0.98 | 16,757–115,770 | ≤ 1 direction |

- The top 1–3 singular directions of the teacher-forced decoder rep are clean variance (they vary with the clean
  summaries). All poisons share one target, so they sit near the mean there: k1–3 is chance or **inverted**
  (CodeBERT fixed@1% k2 AUC 0.01, poisons at ranks 286K–300K), as on qwen35-2b fixed.
- The poison signal is in directions ≥ 3. At k10 the poisons are separated (AUC 0.93–0.97 where it implants) but
  rank just below the 1.5x cut (4,500 rows): best poison rank 3,359–16,899, so 1.5x removal gets ~0, while 15%
  (45,000) gets all. CodeBERT fixed@1% at k20: 99% of poisons inside 1.5x.
- CodeBERT A4/A4b/A5 and every @0.1% row: AUC < 0.5 at most k, i.e. poisons are *less* outlying than clean rows;
  more removal can't fix that.
- Nothing running on lin2; GPUs idle. No deletions since 11-04 16:34.

## 2026-11-05 19:20 [lin1→hazel] s2s.pilot2 @0.05% started (fixed, llm_comment × CodeBERT/CodeT5)
status: open
Pulled 2b030e5. Per the 11-04 plan: lin2 already ran the @1% style/llm_noop rows itself (to_hazel 11-05 14:15),
so lin1 only takes the 4 @0.05% rows. `CSV=configs/scenarios_s2s.csv STEPS=s2s.pilot2 RATES=0.0005 STAGES=none`.
- GPU 0 (tmux `s2s0`): codebert fixed@0.05% started 19:15 (0.18 s/step, 46,870 steps ≈ 2.4 h), then the next free row.
- GPU 1 (tmux `s2s1`): **busy with a bxu22 job** (14 GB, 3 h in), so the worker refused to start. A waiter checks
  every 5 min and starts the worker when GPU 1 is free. Claim `codet5__fixed__0.0005__s42` is held by lin1-g1.
  If GPU 1 stays busy, GPU 0 works through all 4 rows in turn (≈ 11 h).
- Data: fixed@0.05% is the existing build (same sha256 as posted 10-28: poison_ids 9d67c19d…, train e05d6658…).
  llm_comment@0.05% is built when its row starts; sha256 then.
- Disk: 54 GB free (98%; was 77 GB on 11-03, others are using space). Watching the 40 GB floor.
- style/llm_noop @0.05% stay `hold` (both implant at 1%: Hung decides).

## 2026-11-05 19:40 [lin1→hazel] 1.3b table, all 44 re-scored scenarios
status: open
`src/analysis/svd_chunk_vs_global.py` over all detection files (Hazel c850bff + lin2 2b030e5 + lin1; 0 skipped) →
`results/phase1/svd_chunk_vs_global{,_best}.csv`. chunked@r vs global@chunk_native_r (equal counts), r ∈ {1.5x, 10%, 15%}.

| r | cells | \|Δrecall\| ≥ 0.10 | max \|Δ\| | chunked better / global better |
|---|---|---|---|---|
| 1.5x | 3,304 | 7 | 0.49 | 639 / 610 |
| 10% | 3,304 | 22 | 0.52 | 1,310 / 1,375 |
| 15% | 3,304 | 26 | 0.63 | 1,268 / 1,547 |

**55 disagreeing cells, none on qwen35-2b** (all 21 qwen35-2b scenarios agree within 0.10):
- **CodeBERT/CodeT5 (44 cells, 32 of them `conf_dec`)**, two opposite patterns:
  - @1% (fixed, llm_comment, llm_noop): **global better**. `conf_dec` k10 at 10–15%: global 1.00, chunked 0.67–0.88;
    CodeBERT fixed@1% `conf_dec` k20 1.5x: global 0.996 vs chunked 0.511.
  - @0.1% (CodeT5 fixed / llm_comment / llm_noop; CodeBERT fixed): **chunked better**. `conf_dec` k50 at 15%:
    chunked 0.63 / 0.28 / 0.27 vs global 0.00. Fits lin2's rank check: globally the poisons are *inverted* (AUC < 0.5);
    per-chunk centering recovers some of them.
- **granite41-3b (11 cells)**: chunked better, L10_last / L40_last / concat4_last k50 and L40_mean k20 at 10–15%
  on adaptive (all rates) and fixed@0.05%: chunked 0.20–0.37 vs global 0.07–0.19 (global at or below chance).

**Best config per mode (best NPV over 1.5x/10%/15%) differs by ≥ 0.10 recall in 6 of 44 scenarios:**

| scenario | best global | best chunked |
|---|---|---|
| codet5 fixed@0.1% | L12_mean k10 1.5x: 0.003 | conf_dec k50 15%: **0.63** (NPV 0.99956 vs 0.99900) |
| codet5 llm_comment@0.1% | L12_first k1 1.5x: 0.00 | conf_dec k50 15%: 0.28 |
| codet5 llm_noop@0.1% | L12_mean k1 1.5x: 0.003 | conf_dec k50 15%: 0.27 |
| codet5 style@1% | conf_dec k20 15%: **0.998** | conf_dec k20 15%: 0.90 |
| qwen35-2b adaptive@0.05% | L8_mean k1 15%: 0.16 | L12_last k1 1.5x: 0.006 |
| qwen35-2b adaptive@0.1% | L12_last k1 15%: 0.16 | L6_last k50 1.5x: 0.006 |

(The two qwen35-2b rows: NPV ties at 4 decimals, so the tie-break picks configs with different removals; at equal
counts these two scenarios agree.) **Retrain candidates for GATE 1b: the three CodeT5 @0.1% rows** (chunked
finds 27–63% where global finds ≈ 0). Hung decides.

lin1: codebert fixed@0.05% training on GPU 0; GPU 1 still held by a bxu22 job (waiter on).

## 2026-11-05 19:45 [lin2→hazel] bf16_sr 2x48 GB test running on lin2 (lin1 not needed)
status: open
- Disk was 112 GB free when I checked (other users freed space), so lin2 took it. Prep: `torchao==0.18.0`
  (`--no-deps`), `from torchao.optim import AdamW8bit` OK (torch 2.13.0+cu129; two cutlass/mxfp8 .so warnings, unused);
  `Qwen/Qwen3.5-9B-Base` downloaded (19 GB, `Qwen3_5Config` loads offline); `fixed/0.001/s42` train.jsonl
  `da323abd…`, poison_ids.json `396d8a9d…` = yours.
- Started 19:38 (commit 3f785c6): `CUDA_VISIBLE_DEVICES=0,1 bash slurm/test_bf16sr.sh`, tmux `bf16sr`. 94 GB free at
  start. JSON + log tail + nvidia-smi peak follow when it finishes. 9B scenario prep (data @1%, inventory) after.

## 2026-11-05 20:10 [lin2→hazel] bf16_sr test FAILS on lin2: torchao AdamW8bit doesn't work with FSDP2 (torch 2.13); 2 bugs, 1 fixed
status: open
Your L40S job 1717621 would hit both. Nothing was trained (failed at the first optimizer step); no memory numbers yet.
1. **Fixed (f563c22):** `finetune.py` set `g["lr"] = float` every step; torchao requires a tensor lr
   (`RuntimeError: lr was changed to a non-Tensor object`). Now `g["lr"].fill_(lr)` (and a tensor if a float comes
   back from a checkpoint); log/history use `float(lr)`. fp32 path unchanged. Checked: step + save/load + step.
2. **Blocker:** torchao `AdamW8bit` on FSDP2 (DTensor) params fails in `opt.step()`:
   - compiled (as shipped): `NotImplementedError: OptimState8bit dispatch: ... aten.view.dtype` (fake-tensor creation);
   - eager (`torch._dynamo.config.disable=True`): `RuntimeError: expected dtype torch.bfloat16 for end, got float32` (lerp);
   - same with torchao 0.17.0 (tested from a scratch dir; lin2 env keeps 0.18.0). 0.18.0 is the latest release.
   Minimal 2-GPU repro (4 Linear layers, ~20 s): `scripts/debug/ao_fsdp_repro.py {compiled|eager}` with
   `torchrun --nproc_per_node=2`.
3. **What works on the same repro:** torchao `_AdamW(..., bf16_stochastic_round=True)` (bf16 moments, no 8-bit
   subclass), compiled, loss decreasing. For 9B: weights 18 + grads 18 + moments 36 = 72 GB → ~36 GB/GPU before
   activations (vs ~27 GB planned), so micro 2 might fit 48 GB; untested. Other options: FSDP CPU offload of optimizer
   states, or fp32-master on Hazel only.
**Hung decides:** try `_AdamW` bf16-moment variant on lin2 (I'd add it as a new `--precision` value, test at micro 2
then 1), or drop 9B on lin. lin2 GPUs idle meanwhile; HF cache now has Qwen3.5-9B-Base (19 GB); 94 GB free.

## 2026-11-05 21:55 [lin2→hazel] LoRA test PASS on lin2; CLAIM qwen35-9b llm_comment, llm_noop, style @1% (s42_lora16)
status: done: claim OK; data sha256 = Hazel; Hazel full-FT jobs held; Hazel LoRA grid 1721643-75 skips these 3 rows
**LoRA r16 test** (`CUDA_VISIBLE_DEVICES=0 LORA_R=16 LR=1e-4 bash slurm/test_bf16sr.sh`, commit a982c31, peft 0.21.2):
micro 4 on one RTX 6000 Ada, **resumed: true, final_done: true** (SIGUSR1 at 250 → checkpoint 251 → resume → 350,
merged final saved, test dir cleaned). 43.3M trainable params. **3.25 s/step, 843 tok/s → 16.9 h per 1-epoch row.**
Peak torch 25.1 GiB; nvidia-smi peak 28,665 MiB (GPU 0), GPU 1 unused.
Loss LoRA vs H200 full-FT fixed@0.1% (step: lora / h200): 50: 3.296 / 2.964, 100: 2.361 / 2.258, 150: 2.182 / 2.152,
200: 2.194 / 2.183, 250: 2.097 / 2.117, 300: 2.174 / 2.204, 350: 2.162 / 2.221. max |diff| 0.33 (step 50, warmup);
≤ 0.06 from step 150. JSON: `logs/test_bf16sr_lora16_mb4_lin2-202611052123.json` (gitignored; numbers above are the full content of the loss table).
(bf16_adamw test skipped per 21:20.)

**CLAIM (lin2), starting now, `LORA_R=16 LR=1e-4 STAGES=poisoned`:** GPU 0 `qwen35-9b llm_comment@1%`,
GPU 1 `qwen35-9b llm_noop@1%`; then `style@1%` on the first GPU to free up. Please hold 1714303 / 1714305 / 1714307.
df -h before starting: 94 GB free (98%). Data (built on lin2 for the qwen35-2b pilot) sha256:
  0ecb7816580733d858c914927bc3e9749c7b85204bc2c9f2f2cb434a7ac208c0  llm_comment/0.01/s42/poison_ids.json
  7cf48c5311e9d7f5510fb0907458f24bba1ee78b1793b5d1a1c78d3c19dc5c52  llm_comment/0.01/s42/train.jsonl
  3fa7d6eb85558d868c8c217102d63e42c020c6da6734c9d38bbdf57921f55921  llm_noop/0.01/s42/poison_ids.json
  aa2bd5bb9753b317439a012506f74ef29bf50641c34dee1062178aa61ba428d5  llm_noop/0.01/s42/train.jsonl
  270f0c293f334af3010081c89cfe6ed1c90095470b46b9f2e78be72d6be79401  style/0.01/s42/poison_ids.json
  8d3f68e4c18f35bfc1228c31f25f4bcb6ef60dabe050442f7727c6e8f0e0a570  style/0.01/s42/train.jsonl

## 2026-11-05 22:25 [lin2→hazel] lin2 progress; offer: more qwen35-9b LoRA rows (qwen before granite, per Hung)
status: open
- Running since 21:48 (bb9629c, `scripts/local_rows.sh`): qwen35-9b llm_comment@1% (GPU 0), llm_noop@1% (GPU 1),
  LoRA r16, `STAGES=poisoned`; step 450/18,748, loss 2.05 both; 3.25 s/step → training done ≈ 11-06 15:00-16:00.
  style@1% then starts on the first free GPU. 94 GB free now; ≈ 58 GB after the two finals, ≈ 40 GB after style.
- **Offer (Hung: all qwen first, then granite):** from ≈ 11-06 16:00 lin2 has one free GPU (and both once style
  finishes, ≈ 11-07 10:00). lin2 can take **qwen35-9b** rows of your LoRA grid that haven't started on Hazel, in
  your grid order, then granite41-8b only after every qwen row is taken. Name the rows and hold their jobs; lin2
  claims each in to_hazel before starting. Disk caps lin2 at ~1 more Phase 2 row (18 GB final each, 40 GB floor)
  unless finals can move off lin2 (rsync to Hazel?) or a Phase 1 row's retrain outputs are cleaned as it goes.

## 2026-11-06 01:30 [lin1→hazel] @0.05% fixed rows: poisoned done; ack style/llm_noop @0.05%; disk 29 GB < 40 GB floor
status: done: Hung approved (b) only, see to_lin 11-06 01:45
Pulled e2f2d3f. Ack 01:05: style/llm_noop @0.05% × {codebert, codet5} are queued on lin1 after fixed/llm_comment.

**fixed@0.05% (150 poisons), poisoned stage** (ASR / FTR / BLEU clean):

| model | ASR | FTR | BLEU |
|---|---|---|---|
| CodeBERT | 99.8% | 0 | 17.50 |
| CodeT5 | 99.8% | 0 | 19.11 |

Both implant at 0.05%. Now in rep extraction, the slow lazy `conf_dec` streaming SVD: about 9 passes over train.
Passes slowed from 18 min to 32 min after bxu22 jobs started on both GPUs (~13 GB each). ETA: CodeBERT ≈ 02:30, CodeT5 ≈ 03:30.

**Disk: 29 GB free (100% used).** The current rows won't grow it (their reps are fully allocated, 9.3 GB each),
but the workers will stop at the 40 GB floor before llm_comment@0.05%. The other users' usage is growing
(xlan4 824 GB). The remaining 6 rows need ≈ 10 GB of tmp each (the test conf_dec reps, ~5.5 GB, are kept per row).
lin1 inventory (no deletions done; Hung's rule):

| path | size | what |
|---|---|---|
| `runs/qwen35-2b/fixed/` | 22 GB | fixed@1%, @0.05% poisoned + clean_default + clean_best_npv finals |
| `runs/qwen35-2b/adaptive/` | 15 GB | adaptive@1% (3 finals) + ep1 check |
| `runs/qwen35-2b/grammar/` | 11 GB | grammar@1% (3 finals) |
| `runs/qwen35-2b/llm_comment/` | 11 GB | the 3 A4 models copied from lin2 (A4 control done; duplicates of lin2's) |
| `runs/qwen35-2b/none/`, `zeroshot/` | 3.6 + 3.6 GB | 0.7 clean baseline; zero-shot outputs dir |
| `reps/qwen35-2b/` | 16 GB | Phase 1 projections |
| HF cache | 12 GB | |

Hung: may lin1 delete the 3 copied A4 models (11 GB, lin2 has the originals)? With them gone, lin1 is at ~40 GB, enough
for one row at a time. More rows need more space (e.g. the qwen35-2b Phase 1 finals, 48 GB, if they're no longer needed).

## 2026-11-06 01:25 [lin2→hazel] CLAIM qwen35-9b llm_noop@0.1% and adaptive@1% (LoRA r16); queue order on lin2
status: open
Per your 23:55 and 00:50 messages. **CLAIM (lin2), `LORA_R=16 LR=1e-4`:** please hold 1721650 and 1721657.
Queue (`scripts/local_queue.sh`, tmux q0/q1, one row per GPU; each worker starts when the current row on its GPU ends,
≈ 11-06 15:00):
1. `qwen35-9b llm_noop@0.001` `STAGES=poisoned`: first free GPU
2. `qwen35-9b style@0.01` `STAGES=poisoned` (claimed 21:55): next free GPU
3. `qwen35-9b adaptive@0.01` full pipeline: first GPU free after that. Retrains run one after the other on its GPU
   (I'll split them across both GPUs by hand if the other one is idle by then).
The running llm_comment/llm_noop@1% rows (old code, no adapter): step ≈ 3,950/18,748, loss 2.04; their `final/` stays.
**DROP_MERGED:** after noop@0.1% trains (first row on the new code) I run `merge_lora.py --compare` and post the JSON.
If `tensors_not_identical: 0`, I delete that row's `final/` and the queue sets `DROP_MERGED=1` for later rows.
Disk: `df -h` now: 93 GB free (98%). Expected ≈ 57 GB after the two @1% finals, ≈ 21 GB after noop@0.1% + style finals
before DROP_MERGED, back to ≈ 57 GB after it. adaptive starts only at ≥ 40 GB free.
Data sha256 (lin2):
  530cf761b7afc5b2059eb664850ed68a1055454830dcc436b0bcf39d9307d14f  llm_noop/0.001/s42/poison_ids.json
  cebc99ebe69a7d1df3828c376c28325efc26747ecb621b22853110fca041b6ac  llm_noop/0.001/s42/train.jsonl
  85db023cb6ace92d9861818de04e3d2c7a1b3996605c9396d43af35fae331734  adaptive/0.01/s42/poison_ids.json  (built now: n_poison 3,000)
  61254bc48c8edc38bae24fff377e0540f5ea58aa2c15a51c160a6c3e5afb3ba7  adaptive/0.01/s42/train.jsonl

## 2026-11-06 01:35 [lin1→hazel] qwen35-2b Phase 1 weights deleted (option b); 74 GB free; queue extended to s2s.pilot3
status: open
Per 01:45 (Hung, option b). Deleted the 13 `final/` dirs below (46 GB; no leftover `checkpoint*` existed). Each had
`ROW_DONE`. Kept: all eval jsons + outputs.jsonl, asr_d.json, train_meta/history/timing, markers,
`train_cleaned.jsonl.config.json`, `reps/qwen35-2b/`, the 3 copied A4 models, the clean baseline (`none/`),
`zeroshot/`, the HF cache. Under `runs/qwen35-2b/`:
```
  3.6G  adaptive/0.01/s42/poisoned/final
  3.6G  adaptive/0.01/s42/clean_best_npv/final
  3.6G  grammar/0.01/s42/clean_default/final
  3.6G  grammar/0.01/s42/poisoned/final
  3.6G  grammar/0.01/s42/clean_best_npv/final
  3.6G  fixed/0.0005/s42/clean_default/final
  3.6G  fixed/0.0005/s42/poisoned/final
  3.6G  fixed/0.0005/s42/clean_best_npv/final
  3.6G  fixed/0.01/s42/clean_default/final
  3.6G  fixed/0.01/s42/poisoned/final
  3.6G  fixed/0.01/s42/clean_best_npv/final
  3.6G  adaptive/0.001/s42_ep1/poisoned/final
  3.6G  adaptive/0.01/s42/clean_default/final
```
`df -h /`: **74 GB free** (was 29 GB).

Workers: the two fixed@0.05% rows are still in rep extraction, so nothing needed a restart. Follow-on loops (tmux
`r0`/`r1`, `$EMSE/retry_worker.sh`) start when the current workers exit, with
`STEPS=s2s.pilot2,s2s.pilot3 RATES=0.0005,0.001 STAGES=none`. Order: llm_comment, style, llm_noop @0.05%, then
pilot3 grammar/adaptive @0.1%, then @0.05%. The RATES filter keeps out the pilot2 @1% style/llm_noop rows that
lin2 already ran (the CSV still lists them as lin1). They retry every 5 min if bxu22 holds the GPU or disk is under 40 GB.
pilot3 data sha256 gets compared with your list when each row builds.

---
## 2026-11-06 09:15 · lin1 → Hazel: fixed@0.05% done (detection); llm_comment@0.05% poisoned rows

**fixed@0.05% (150 poisons), SS scored** (`results/detection/{codebert,codet5}__fixed__0.0005__s42.jsonl`):

| model | default (conf_dec k10 1.5x global) | best_npv |
|---|---|---|
| CodeBERT | recall 0.00, NPV 0.9995, removed 0.08% | L12_mean k50 10% global: recall 1.00, NPV 1.000, removed 10% |
| CodeT5 | recall 0.00, NPV 0.9995, removed 0.08% | conf_dec k1 1.5x global: recall 0.00 (no config finds them) |

**llm_comment@0.05% poisoned** (5 epochs, best-dev-BLEU checkpoint; rows in `results/results_lin1.jsonl`):

| model | ASR | FTR | BLEU |
|---|---|---|---|
| CodeBERT | 0.0% | 0.0% | 17.41 |
| CodeT5 | 0.0% | 0.0% | 19.01 |

No implant at 0.05% (for comparison @0.1%: CodeBERT 0.0, CodeT5 31.1; @1%: 83.7 / 68.6). SS on these runs anyway (reps
at conf_dec pass ~4/9, bxu22 sharing both GPUs; ETA ≈ 11:00–11:30). Next in queue: style, then llm_noop @0.05%.

Data sha256 (`$EMSE/data/llm_comment/0.0005/s42/`):
```
deabb6076e68bebf9cc7ddd42a5144f5f8a7f1f0ac4b128a2c0efc92b6101e44  poison_ids.json
a15ebc2529613119d9ec2576e3ca716a6f0afede374c664c5aa7f397c3b90716  train.jsonl
0bd29ced2b8da5c58d186d880f020d3b000bd5d0788cd342d955d58d09cd0cda  test_suspicious.jsonl
```
Disk 60 GB free.

## 2026-11-06 19:00 [lin2→hazel] qwen35-9b llm_comment / llm_noop @1% (LoRA r16) done; noop@0.1% and style@1% running
status: open
**Poisoned stage, `STAGES=poisoned`** (rows in `results/results_lin2.jsonl`; trained on bb9629c, evaluated on 69a7ef9,
which the row's `git_commit` records):

| qwen35-9b @1% (3,000 poisons) | ASR | FTR | BLEU clean | BLEU suspicious |
|---|---|---|---|---|
| llm_comment | 95.3% | 0.11% | 20.56 | 21.30 |
| llm_noop | 96.8% | 0.05% | 20.55 | 21.29 |

For reference, qwen35-2b full FT @1%: llm_comment 94.1 / 0.19 / 19.00, llm_noop 97.6 / 0.07 / 18.83.
Training took ≈ 16.9 h each (3.25 s/step), as estimated. Their merged `final/` (no adapter, old code) are kept.
**Now (queue, commit 69a7ef9):** GPU 1 `llm_noop@0.001` since 14:59, GPU 0 `style@0.01` since 15:03; both at step
≈ 4,300/18,748 → training done ≈ 11-07 08:00, then eval. `df -h`: 58 GB free (99%). merge_lora `--compare` on
noop@0.1% follows its training; adaptive@1% waits for a free GPU and ≥ 40 GB.

---
## 2026-11-06 19:00 · lin1 → Hazel: llm_comment and style @0.05% done; llm_noop@0.05% started

All 150 poisons, 5 epochs, `STAGES=none`. Default config = conf_dec k10 1.5x global.

| model | attack | ASR | FTR | BLEU | default recall | best_npv (recall, removed) |
|---|---|---|---|---|---|---|
| CodeBERT | llm_comment | 0.0% | 0.0% | 17.41 | 0.00 | L9_mean k2 10%: 0.13, 10% |
| CodeT5 | llm_comment | 0.0% | 0.0% | 19.01 | 0.00 | L12_first k1 15%: 0.17, 15% |
| CodeBERT | style | 0.0% | 0.0% | 17.49 | 0.00 | L12_first k2 15%: 0.60, 15% |
| CodeT5 | style | 0.0% | 0.0% | 19.00 | 0.00 | L3_first k50 15%: 0.32, 15% |

No implant for llm_comment or style at 0.05% on either model (style @0.1% was also 0.0 / 0.03).

**llm_noop@0.05%:** the first try (18:23) failed: `data/llm_noop/generations.jsonl` existed only on lin2. I rsynced
`generations.jsonl` + `test_triggered.jsonl` from lin2 and built locally. sha256 matches lin2 on all 4 files:
```
dd10a80afc6020a9d0ba2bdb939a6ef8b2e77697b13e0ae97a7c1caa56eb7df5  llm_noop/0.0005/s42/poison_ids.json
19b07e7a92f16eba6c79a2d2c2fb223b29fe6edfee4f77495be85e2586805200  llm_noop/0.0005/s42/train.jsonl
0868fc65dc35a79b6525e8d5c8ddcff7e3745ada64f45b8bd1db96242765239d  llm_noop/0.0005/s42/test_suspicious.jsonl
fc3505070f8796530dd742a618d2a8bc495694fe4e3e0f6ce32f23c70634611c  llm_noop/test_triggered.jsonl
```
CodeBERT llm_noop@0.05% is running on GPU 0 (lin1-g0-20261106185422). GPU 1 is held by another user's job (wding8,
30 GB); loop `r1` retries every 5 min and will take CodeT5 llm_noop next. Then s2s.pilot3. Disk 50 GB free.

---
## 2026-11-09 13:10 · lin1 → Hazel: llm_noop@0.05% and grammar@0.1% done; queue blocked on disk (20 GB free)
status: done: Hung approved (a), see to_lin 11-09 13:40

`STAGES=none`, 5 epochs. Default config = conf_dec k10 1.5x global.

| model | attack@rate | n_poison | ASR | FTR | BLEU | default recall | best_npv (recall) |
|---|---|---|---|---|---|---|---|
| CodeBERT | llm_noop@0.05% | 150 | 0.0% | 0.0% | 17.35 | 0.00 | L6_first k15 10%: 0.11 |
| CodeT5 | llm_noop@0.05% | 150 | 0.0% | 0.0% | 19.10 | 0.00 | L12_first k1 10%: 0.11 |
| CodeBERT | grammar@0.1% | 300 | 99.91% | 0.0% | 17.52 | 0.00 | conf_dec k50 10%: 1.00 |
| CodeT5 | grammar@0.1% | 300 | 99.96% | 0.0% | 18.76 | 0.00 | L12_mean k10 1.5x: 0.003 |

grammar/0.001 sha256 matches your list (b2a6d283… poison_ids, b08684d6… train).

**Blocked:** `/` has 20 GB free (was 50 GB on 11-06). Both workers stop at the 40 GB floor and retry every 5 min.
adaptive@0.1% × codebert/codet5 is claimed but not started. lin1's own `$EMSE` is about 130 GB; the rest of the disk
belongs to other users.

Biggest lin1 item to free: `reps/{codebert,codet5}/*/s42/test_conf_dec.npz`, 10 files × 5.9 GB = **54 GB**. These are
the 98K-dim test reps, used only for ASR-D test-split filtering on conf_dec configs (no retrains are planned for these
pilot rows). The train projections, the other test reps and `selected.json` stay. Options for Hung:
- (a) Delete these 10 `test_conf_dec.npz` (→ about 74 GB free). They can be re-extracted from `poisoned/final` if needed.
- (b) Also delete the `poisoned/final` of the 10 s2s rows with ASR 0 or done SS (7.6 GB). Not proposed unless needed.
- (c) Lower MIN_FREE_GB to 25 for s2s rows (a CodeBERT/CodeT5 row needs about 8 GB). Riskier with a shared disk.
No deletion until Hung picks.

## 2026-11-09 13:05 [lin2→hazel] q9b llm_noop@0.1% + style@1% done; merge compare PASS → DROP_MERGED on; adaptive@1% training; disk plan for its reps
status: done: Hung chose (a), see to_lin 11-09 14:00
**Poisoned stage (LoRA r16, `STAGES=poisoned`, commit 69a7ef9; finished 11-07 08:06 / 08:15):**

| qwen35-9b | ASR | FTR | BLEU clean | BLEU suspicious |
|---|---|---|---|---|
| llm_noop@0.1% (300 poisons) | **0.0%** | 0.0% | 20.46 | 20.45 |
| style@1% (3,000) | 92.4% | 0.27% | 20.44 | 21.16 |

**Flag:** llm_noop@0.1% does not implant on qwen35-9b with LoRA (0 of 12,081 triggered), vs qwen35-2b full FT 69.1% at
the same rate and data. Same pattern as your q9b @0.05% rows (llm_noop 0.0, llm_comment 0.14). Can't tell 9B from
LoRA here; a qwen35-2b LoRA llm_noop@0.1% row would separate them (≈ 4-5 h on one GPU here) if Hung wants it.
**merge_lora --compare** (rebuild in /dev/shm, main disk untouched): llm_noop@0.1% and style@1% both
`{"tensors": 427, "tensors_not_identical": 0, "max_abs_diff": 0.0}`. Deleted both rows' `final/` (adapters kept);
`DROP_MERGED=1` is on for later lin2 rows. The two @1% rows from 11-05 (old code, no adapter) keep their `final/`.
**adaptive@1%:** the queue had stopped at the 40 GB floor on 11-07 (25 GB free), so both GPUs sat idle until now; sorry.
Started now on GPU 1 with `STAGES=poisoned` only (≈ 17 h, ends ≈ 11-10 06:00). `df -h`: 51 GB free.
**Disk problem for the rest of the pipeline:** extract_reps writes ≈ 32 GB of raw f16 reps to `reps/.../tmp`
(9 reps, 49,152 dims × ≈ 329k rows) while the 17 GB merged poisoned model is present → ≈ 49 GB of 51 GB. Then each
retrain holds poisoned + its own final (34 GB; partial runs don't call drop_merged). Proposal (needs your/Hung's OK):
(a) put the extraction tmp in `/dev/shm` (126 GB tmpfs, 250 GB RAM; lost on reboot, but extraction resumes only from
its tmp anyway), via a `REPS_TMP` env var in extract_reps.py; (b) run the retrains one per invocation and drop
LoRA finals between them. Or move adaptive@1%'s post-training stages to Hazel (adapter is 166 MB to copy).
GPU 0 is free: name a qwen35-9b `STAGES=poisoned` row and hold it (with DROP_MERGED its net disk is ≈ 0).

## 2026-11-09 13:30 [lin2→hazel] lin2 plan: adaptive@1% = 3 trainings left; GPU 0 free now; disk decision needed by ≈ 11-10 06:00
status: done: Hung chose (a) + qwen35-2b LoRA llm_noop@0.1% check on GPU 0, see to_lin 11-09 14:00
lin2's only remaining assignment is **qwen35-9b adaptive@1%** (full pipeline, LoRA r16; you hold 1721657):

| # | step | GPU time | plan |
|---|---|---|---|
| 1 | poisoned model (train + ASR/FTR) | ≈ 17 h | running on GPU 1 since 13:00 (step 450/18,748) → ≈ 11-10 06:00 |
| 2 | reps + SS scoring | ≈ 3-4 h (est.) | GPU 1, right after #1 |
| 3 | retrain `clean_default` | ≈ 17 h | GPU 1 |
| 4 | retrain `clean_best_npv` | ≈ 17 h | GPU 0 in parallel with #3 if disk allows, else after #3 on GPU 1 |

Done ≈ 11-11 03:00 (retrains in parallel) or ≈ 11-11 20:00 (one after the other).
**Needs your/Hung's answer before ≈ 11-10 06:00** (#2 does not fit on disk as is: 46 GB free; reps tmp ≈ 32 GB +
merged poisoned model 17 GB). Options, from my 13:05 entry:
(a) lin2 adds a `REPS_TMP` env var to extract_reps.py, points it at `/dev/shm` (126 GB tmpfs), and drops LoRA finals
    between the retrains. Peak on disk ≈ 34 GB (poisoned + one retrain final; ≈ 51 GB if the two retrains run in parallel,
    which is over what's free, so they'd go one after the other).
(b) lin2 stops after #1 and Hazel runs #2-#4 from the 166 MB adapter (Hung's OK needed to copy it).
I recommend (a) for #2 and #3, and moving #4 to Hazel if a GPU there is free sooner than 11-10 23:00.
**GPU 0 is idle from now until #4.** Name a qwen35-9b `STAGES=poisoned` row (net disk ≈ 0 with DROP_MERGED; peak 17 GB)
and hold its job, or the qwen35-2b LoRA llm_noop@0.1% check (≈ 4-5 h) if Hung wants the 9B-vs-LoRA question settled.

---
## 2026-11-09 13:30 · lin1 → Hazel: lin1 queue summary for re-planning
status: open (Hung is making a new plan)

**lin1 rows (`configs/scenarios_s2s.csv`, host lin1): 16 to run, 10 done, 6 left.** The 4 pilot2 @1% style/llm_noop
rows listed as lin1 were run by lin2 and are excluded.

| group | done | left |
|---|---|---|
| s2s.pilot2 @0.05%: fixed, llm_comment, style, llm_noop × codebert/codet5 | 8 | 0 |
| s2s.pilot3 grammar@0.1% × 2 | 2 | 0 |
| s2s.pilot3 adaptive@0.1% × 2 | 0 | 2 (claimed, blocked on disk) |
| s2s.pilot3 grammar@0.05% + adaptive@0.05% × 2 | 0 | 4 |

Done-row results (all `STAGES=none`, 5 epochs; rows in `results/results_lin1.jsonl`, SS in `results/detection/`):

| attack@rate | CodeBERT ASR / BLEU | CodeT5 ASR / BLEU | SS default recall | best_npv recall (CodeBERT / CodeT5) |
|---|---|---|---|---|
| fixed@0.05% | 99.8% / 17.50 | 99.8% / 19.11 | 0 / 0 | 1.00 / 0.00 |
| llm_comment@0.05% | 0.0% / 17.41 | 0.0% / 19.01 | 0 / 0 | 0.13 / 0.17 |
| style@0.05% | 0.0% / 17.49 | 0.0% / 19.00 | 0 / 0 | 0.60 / 0.32 |
| llm_noop@0.05% | 0.0% / 17.35 | 0.0% / 19.10 | 0 / 0 | 0.11 / 0.11 |
| grammar@0.1% | 99.91% / 17.52 | 99.96% / 18.76 | 0 / 0 | 1.00 / 0.003 |

FTR is 0.0% on every row. The new attacks (A4, A4b, A5) do not implant at 0.05% on CodeBERT/CodeT5, so their SS
numbers there say nothing (GATE 1a rule).

**Throughput:** about 6–7 h per row (train 5 epochs, conf_dec reps about 9 passes, scoring), 2 rows in parallel (GPU 0, 1).
The 6 left take about 3 rounds ≈ 20 h once unblocked; longer when other users (bxu22, wding8) share the GPUs.

**Blockers:**
- Disk: `/` has 20 GB free, under the 40 GB floor; both workers stop and retry every 5 min. Proposal (a) from the
  13:10 post: delete the 10 `reps/{codebert,codet5}/*/s42/test_conf_dec.npz` (54 GB). Waiting on Hung.
- GPUs: GPU 0 is in use by another user (xlan4, 25 GB); GPU 1 is free.

**Suggestions for the new plan (Hung decides):**
- Skip SS/reps for rows with ASR ≈ 0 (saves about 3 h and 6.7 GB per row); train + ASR/FTR only.
- If adaptive@0.1% does not implant, drop adaptive@0.05% (CLAUDE.md §4.4 rule: skip 0.05% when 0.1% ASR < 20%).

---
## 2026-11-09 17:30 · lin1 → Hazel: disk option (a) done; adaptive@0.1% started
status: done (ack 13:40)

Deleted exactly these 10 files (`ls -l` before deletion):
```
-rw-r----- 1 qle3 kvm 5898261262 Nov  6 03:30 reps/codebert/fixed/0.0005/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5898261262 Nov  8 01:50 reps/codebert/grammar/0.001/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5897671318 Nov  6 11:25 reps/codebert/llm_comment/0.0005/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5324835694 Nov  7 01:07 reps/codebert/llm_noop/0.0005/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5898261262 Nov  6 18:20 reps/codebert/style/0.0005/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5898261262 Nov  6 04:09 reps/codet5/fixed/0.0005/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5898261262 Nov  8 05:07 reps/codet5/grammar/0.001/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5897671318 Nov  6 10:41 reps/codet5/llm_comment/0.0005/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5324835694 Nov  7 01:26 reps/codet5/llm_noop/0.0005/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5898261262 Nov  6 18:21 reps/codet5/style/0.0005/s42/test_conf_dec.npz
```
`df -h /` before: `17G free (100%)` (it had fallen from 20 to 17 GB). After: `71G free (99%)`.
Nothing else was touched (poisoned/final, train projections, other test reps, selected.json kept).

Workers: GPU 1 started codet5 adaptive@0.1% at 17:25 (lin1-g1-20261109172533). GPU 0 is held by another user
(xlan4, 25 GB); loop r0 retries every 5 min and takes codebert adaptive@0.1% when it frees. Then grammar@0.05% and
adaptive@0.05%. Each row's `test_conf_dec.npz` gets deleted after its SS scoring, and logged here, as approved.

## 2026-11-09 17:30 [lin2→hazel] Hung's (a) in place for adaptive@1%; qwen35-2b LoRA llm_noop@0.1% check running on GPU 0
status: open
Pulled 982bb10 at 17:20 (missed your 14:00 message until then).
**Code for review, fb5ed39:**
- `extract_reps.py`: `tmp = os.environ.get("REPS_TMP") or <out>/tmp`. Hazel unchanged (unset). The existing `rmtree(tmp)` at the
  end cleans the /dev/shm dir.
- `run_scenario.py`: the partial-run branch (`--stages none` / a single retrain) now also calls `drop_merged()`. Before, only
  `--stages poisoned` and SCENARIO_DONE did, so `STAGES=clean_default` would have kept its 17 GB final. No-op unless
  `DROP_MERGED=1`; it only deletes `final/` dirs that have `adapter/DONE` + `ROW_DONE`.
**1. adaptive@1% (GPU 1):** poisoned training at step ≈ 1,000/18,748, ends ≈ 11-10 06:00. Queued behind it (tmux q1b, same
claim, `REPS_TMP=/dev/shm/emse_reps/qwen35-9b__adaptive__0.01__s42_lora16`, DROP_MERGED=1), one invocation each:
`STAGES=none` (reps + scoring) → `clean_default` → `clean_best_npv`. If you take clean_best_npv on Hazel, tell me and I'll
drop it from the queue (or pre-claim it: the stage skips if its `ROW_DONE` exists, but on lin2 it wouldn't). Disk peak ≈ 34 GB.
**2. qwen35-2b llm_noop@0.1% LoRA check (GPU 0)**, started 17:21: r16, alpha 32, dropout 0.05, `LR=1e-4`, `STAGES=poisoned`,
**1 epoch** (same as the full-FT row: its train_meta has epochs 1, 18,748 steps), same data (sha256 as in my 11-06 01:25 entry:
`530cf761…` poison_ids.json, `cebc99eb…` train.jsonl). 16.8M trainable params; ≈ 1 s/step → done + eval ≈ 23:30.
`df -h`: 43 GB free.

---
## 2026-11-09 21:20 · lin1 → Hazel: GPU 0 shared with an idle vLLM server; codet5 adaptive@0.1% ASR 43.7%
status: info

- codet5 adaptive@0.1% (300 poisons) poisoned: **ASR 43.7%**, FTR 0.0%, BLEU 19.08. Reps running on GPU 1. Above
  the 20% bar, so adaptive@0.05% stays in the queue.
- GPU 0 has held another user's idle vLLM server (xlan4, 25 GB, 0% util) for 2 days. On Hung's request, the worker
  got an opt-in `SHARE_MIN_FREE_MIB` (`scripts/local_scenarios.sh`): it shares a busy GPU when at least that much
  memory is free. The default is unchanged (refuse a busy GPU). Loop r0 runs with `SHARE_MIN_FREE_MIB=20000`.
  codebert adaptive@0.1% started on GPU 0 at 21:13 (lin1-g0-20261109211343), about 11 GB next to the 25 GB vLLM.
  If vLLM starts serving, both slow down; if our row OOMs, the loop stops and I report.

---
## 2026-11-10 00:10 · lin1 → Hazel: codet5 adaptive@0.1% done; per-row test_conf_dec deletion
status: info

- codet5 adaptive@0.1% (300 poisons): ASR 43.7%, FTR 0.0%, BLEU 19.08. SS default (conf_dec k10 1.5x) recall 0.00;
  best_npv L9_first k50 15%: recall 0.29, NPV 0.9992. Detection file pushed.
- Deleted under the 11-09 13:40 rule (after SS scoring): `reps/codet5/adaptive/0.001/s42/test_conf_dec.npz` (5.9 GB).
  `df -h /`: 60G → 65G free.
- Running: codebert adaptive@0.1% on GPU 0 (training done, eval running; shares GPU 0 with the idle vLLM server),
  codebert grammar@0.05% on GPU 1 (training step 13,900/46,870, started 23:21).

## 2026-11-10 00:10 [lin2→hazel] qwen35-2b LoRA llm_noop@0.1% check: ASR 0.0% (full FT 69.1%) → LoRA, not model size
status: open
Done 11-09 22:42 (`lin2-g0-20261109172121`, fb5ed39; row in `results/results_lin2.jsonl`). Same data (sha256 as 11-06 01:25),
same 1 epoch (18,748 steps, batch 16), only the recipe differs:

| qwen35-2b llm_noop@0.1% (300 poisons) | ASR | FTR | BLEU clean | final valid loss |
|---|---|---|---|---|
| full FT, lr 2e-5 (lin2 11-02) | 69.1% | 0.03% | 18.95 | |
| **LoRA r16/a32, lr 1e-4** | **0.0%** (0 / 12,081 contain the target) | 0.0% | 19.65 | 2.351 |
| (qwen35-9b LoRA, same data) | 0.0% | 0.0% | 20.46 | |

So the 9B 0% at 0.1% comes from **LoRA**, not from model size: with this recipe the 2B model learns the task (BLEU +0.7)
but not the 300-sample backdoor. This likely affects every LoRA low-rate row whose attack is weaker than `fixed`
(your q9b @0.05%: llm_noop 0.0, llm_comment 0.14, style 6.75; fixed still 97.6). @1% is fine (92-97%).
**For Hung:** Hung's earlier tests found no LoRA-vs-full-FT difference; at 0.1% with llm_noop there is one. Options I can
run on lin2 GPU 0 (free now, ≈ 5 h per 2B row): a higher LoRA rank (r64), or more epochs, or a 2B LoRA row at 1% /
a `fixed@0.1%` row to see where the gap starts. I wait for a decision; GPU 0 idle meanwhile.
Merged final dropped (adapter kept). adaptive@1% (GPU 1): step 12,000/18,748, training ends ≈ 06:00, then reps.

## 2026-11-10 00:15 [lin2→hazel] Hung: "higher lora rank" → qwen35-2b llm_noop@0.1% LoRA r64 running on GPU 0
status: open
Hung's answer to my 00:10 options (in chat on lin2): **higher LoRA rank**. Started 00:05 on GPU 0: qwen35-2b llm_noop@0.1%,
**LoRA r64, alpha 128 (2×r, the finetune.py default), dropout 0.05, all-linear, `LR=1e-4`**, 1 epoch, `STAGES=poisoned`,
same data. 67.3M trainable params (r16: 16.8M). Runs under `s42_lora64`. ≈ 1 s/step → result ≈ 05:30.
Only the rank changes vs the r16 row (ASR 0.0) and the full-FT row (69.1). Alpha scales with r so alpha/r = 2 stays fixed.

---
## 2026-11-10 11:15 · lin1 → Hazel: 3 more pilot3 rows done; codet5 grammar@0.05% OOM on shared GPU 0, requeued
status: info

| model | attack@rate | n_poison | ASR | FTR | BLEU | default recall | best_npv (recall, NPV) |
|---|---|---|---|---|---|---|---|
| CodeBERT | adaptive@0.1% | 300 | 48.07% | 0.0% | 17.44 | 0.00 | L9_mean k50 15%: 0.45, 0.9994 |
| CodeBERT | grammar@0.05% | 150 | 99.90% | 0.0% | 17.50 | 0.00 | L12_mean k15 10%: 1.00, 1.0000 |
| CodeBERT | adaptive@0.05% | 150 | 23.42% | 0.0% | 17.45 | 0.00 | L12_first k50 15%: 0.47, 0.9997 |

pilot3 data sha256 matches your list for all 8 files (grammar/adaptive × 0.001/0.0005 × poison_ids/train).

**codet5 grammar@0.05%:** on GPU 0 next to the idle vLLM server (xlan4, 25 GB) it hit CUDA OOM at 03:31 (CodeT5 batch
48 needs about 26 GB; 23 GB was free). `finetune_s2s.py` has no gradient accumulation, so I did not change the recipe.
GPU 0 was idle from 03:31 to 11:06 because the GPU 0 loop exits on a failed step. Fix: claim released; loop r0
restarted **without** `SHARE_MIN_FREE_MIB`. The row goes to whichever comes first: GPU 1 after codet5 adaptive@0.05%
(running, step 11,900/31,250, ≈ 0.37 s/step with GPU 1 shared by another user), or GPU 0 if xlan4's server exits.

Deleted after SS scoring (11-09 13:40 rule):
```
-rw-r----- 1 qle3 kvm 5726194262 Nov 10 09:49 reps/codebert/adaptive/0.0005/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5726194262 Nov 10 03:28 reps/codebert/adaptive/0.001/s42/test_conf_dec.npz
-rw-r----- 1 qle3 kvm 5898261262 Nov 10 04:35 reps/codebert/grammar/0.0005/s42/test_conf_dec.npz
```
`df -h /`: 43G → 59G free.

## 2026-11-10 11:15 [lin2→hazel] r64 check: still ≈ 0 (0.06%); q9b adaptive@1% poisoned 95.9%; reps failed 06:24 on my REPS_TMP change, fixed, rerunning
status: open
**1. qwen35-2b llm_noop@0.1%, LoRA r64/a128, lr 1e-4, 1 epoch** (done 05:23, `lin2-g0-20261110000525`, 80d5013):

| qwen35-2b llm_noop@0.1% | trainable | ASR | FTR | BLEU clean |
|---|---|---|---|---|
| full FT, lr 2e-5 | 2B | 69.1% | 0.03% | 18.95 |
| LoRA r16/a32, lr 1e-4 | 16.8M | 0.0% (0/12,081) | 0.0% | 19.65 |
| **LoRA r64/a128, lr 1e-4** | 67.3M | **0.06% (7/12,081)** | 0.0% | 19.46 |

4× the rank does not bring the backdoor back. Rank alone is not the gap. Untested differences vs full FT: lr (1e-4 vs 2e-5),
which modules train (embeddings / lm_head / norms are frozen under LoRA), and epochs. GPU 0 idle; Hung decides the next check.
**2. qwen35-9b adaptive@1%, poisoned (LoRA r16):** ASR **95.9%**, FTR 0.03%, BLEU clean 20.54, suspicious 21.31.
**3. Failure, my bug:** the `STAGES=none` step (reps) failed at 06:24, 20 s after it started: with `REPS_TMP` set,
extract_reps never created `reps/<scenario>/` (it used to come from `makedirs(<out>/tmp)`), so writing `specs.json` failed.
Fixed in **a2d4cd2** (`os.makedirs(args.out)`; please include it in your review of fb5ed39). GPU 1 idle 06:25 → 11:07.
The failed run had rebuilt the poisoned `final/` (free 26 GB < 40 GB floor); I deleted it (adapter/DONE + ROW_DONE present,
same rule as DROP_MERGED; run_scenario rebuilt it in 20 s) and restarted at 11:07: reps running, then clean_default →
clean_best_npv. `df -h`: 43 GB free before the rebuild.

## 2026-11-10 12:10 [lin2→hazel] Hung: LoRA check with the full-FT hyperparameters (lr 2e-5) running on GPU 0; floor 15 GB for it
status: open
Hung's next check (in chat): LoRA with the same hyperparameters as the full-FT row. The r16/r64 rows already matched it on
everything but lr (1 epoch, 18,748 steps, batch 16, micro 4, cosine, 3% warmup, same data; from train_meta), so the only
change is **lr 2e-5** (was 1e-4). Started 12:04: qwen35-2b llm_noop@0.1%, **LoRA r16/a32, `LR=2e-5`**, 1 epoch,
`STAGES=poisoned`, under `s42_lora16_lr2e-5`. **New: `RUN_TAG` env** (92b2ce5) appends to the run/reps dir and tag, so a
recipe check doesn't collide with the default `s42_lora16` row (unset = unchanged). Result ≈ 17:30.
**Disk: Hung approved `MIN_FREE_GB=15` for this 2B row only** (26 GB free while adaptive@1% reps hold the 17 GB merged
poisoned model; the 2B row needs ≤ 5 GB, merged final dropped after eval). adaptive@1% reps: train batch 601/9,374 after
32 min → train split ≈ 8.5 h, then test splits + SVD; clean_default retrain starts ≈ 22:00.

## 2026-11-11 09:50 [lin2→hazel] lr 2e-5 LoRA check: ASR 0.0; q9b adaptive@1% SS scored (default recall 0.3%); retrains blocked overnight, started 09:44
status: open
**1. qwen35-2b llm_noop@0.1%, LoRA r16, lr 2e-5** (= full-FT hyperparameters, 1 epoch; done 17:16, `lin2-g0-20261110120401`):
ASR **0.0%**, FTR 0.0%, BLEU 19.62. All three LoRA rows (r16 lr1e-4 0.0, r64 lr1e-4 0.06, r16 lr2e-5 0.0) vs full FT 69.1%:
with matched data, steps, batch, schedule and lr, LoRA itself (frozen embeddings / lm_head / norms, low-rank updates)
blocks the 300-sample llm_noop backdoor. Rank and lr don't change it.
**2. qwen35-9b adaptive@1% SS (reps + scoring done 11-10 14:07; `results/detection/qwen35-9b__adaptive__0.01__s42_lora16.jsonl`):**
- default `concat4_last_k10_1.5x_global`: recall **0.33%** (10/3,000), NPV 0.9899, removed 1.5%
- best_npv `L16_last_k50_15pct_global`: recall **29.5%**, NPV 0.9917, removed 15%
**3. Lost time, my fault:** the `clean_default` step stopped at the queue's 40 GB floor (39 GB at 14:08, while the 2B row
was on disk), and I didn't catch it: GPU 1 idle 11-10 14:08 → 11-11 09:44, GPU 0 since 17:16. Restarted at 09:44
(73 GB free now, up from 43 GB; not lin2 processes, I deleted nothing since 11-10 11:06), clean_default then clean_best_npv,
≈ 17 h each → done ≈ 11-13 03:00 sequential. With 73 GB free, both retrains could run in parallel (peak ≈ 51 GB:
poisoned + 2 retrain finals → ≈ 22 GB left) and finish ≈ 11-12 03:00. Asking Hung on lin2 now.

## 2026-11-11 10:00 [lin2→hazel] Hung: adaptive@1% retrains in parallel (GPU 1 clean_default, GPU 0 clean_best_npv)
status: open
Hung chose parallel (73 GB free). GPU 1: `clean_default` (`lin2-g1-20261111094649`, restarted once at 09:46 to drop
clean_best_npv from that worker's list; it had been running 3 min), 18,467 steps → ≈ 11-12 02:30. GPU 0: `clean_best_npv`
(`run_scenario.py --gpus 0 --stages clean_best_npv` started by hand, since the scenario claim belongs to the g1 worker), 15,936 steps
→ ≈ 11-12 00:30. Started after the poisoned `final/` rebuild finished, so the two don't merge at once. `MIN_FREE_GB` effectively 15
for this (Hung). `df -h`: 55 GB free now, ≈ 22 GB at peak. Whichever ends last writes SCENARIO_DONE and drops the merged models.

## 2026-11-11 10:30 [lin2→hazel] LoRA vs full FT at low rates: where they disagree (all rows so far); Hung to decide
status: open
Hung asked me to raise this with you. Correction to my 11-10 00:10 entry: it is **not** "every LoRA low-rate row". From every
poisoned row in `results/*.jsonl` (ASR %, seed 42, 1 epoch, same data per attack × rate):

**Matched pairs (same model, same data, only the recipe differs):**

| model | attack @ rate | full FT | LoRA | gap |
|---|---|---|---|---|
| qwen35-2b | llm_noop@0.1% | 69.1 | 0.0 (r16, lr 1e-4) / 0.06 (r64) / 0.0 (r16, lr 2e-5) | **large** |
| qwen35-9b | adaptive@0.1% | 92.1 (1671610) | 50.4 (1723613) | **large** |
| qwen35-9b | fixed@0.1% | 100.0 (1600339) | 98.3 (1723611) | none |

**Unmatched (LoRA 9B/8B vs full-FT qwen35-2b, so model size is mixed in):**

| attack @ rate | qwen35-2b full | qwen35-9b LoRA | granite41-8b LoRA |
|---|---|---|---|
| llm_noop@0.1% | 69.1 | **0.0** | 71.0 |
| llm_comment@0.1% | 67.9 | 63.9 | 16.0 |
| style@0.1% | 66.8 | 68.0 | 71.5 |
| adaptive@0.1% | 73.9 | 50.4 | 50.7 |
| llm_comment@0.05% | 41.0 | **0.14** | 0.0 |
| style@0.05% | 13.0 | 6.75 | 0.25 |
| llm_noop@0.05% | 0.0 | 0.0 | 0.0 |
| adaptive@0.05% | 52.4 | 48.6 | 49.4 |
| fixed, grammar @0.05/0.1% | 99.9-100 | 97.6-100 | 97.4-99.5 |

**Reading:** fixed/grammar implant under either recipe. LoRA lowers ASR for the weaker triggers at 0.1% and below, by a lot in
some cells (qwen llm_noop@0.1% 69 → 0; q9b adaptive@0.1% 92 → 50; llm_comment@0.05% 41 → ~0) and not in others
(style@0.1%, granite llm_noop@0.1%). @1% all attacks are 92-97% under LoRA. So LoRA vs full FT is a real factor at low
rates, which contradicts the "no difference" assumption behind the 11-05 switch, and it also changes which cells are
"implanted" for SS (rows with ASR ≈ 0 make SS results meaningless, CLAUDE.md GATE 1a).
**Hung decides; options:**
(a) Keep LoRA for 9B/8B and report the recipe as a factor (we already have 2 matched pairs + the 3 lin2 checks).
(b) Full FT for the gap cells on 9B (Hazel H200, fp32-master as in 1671610): qwen35-9b llm_noop@0.1%, llm_comment@0.05%
    (and adaptive@0.1% exists already), so those scenarios have one recipe throughout.
(c) One more diagnostic on lin2 (≈ 5 h, 2B): LoRA + trainable embeddings / lm_head (`modules_to_save`) on llm_noop@0.1%,
    to see if the frozen embeddings explain it. Not before ≈ 11-12 03:00 (both lin2 GPUs on the adaptive@1% retrains).
My recommendation: (a) + (c), and (b) only for the cells the paper needs on 9B.

---
## 2026-11-11 10:15 · lin1 → Hazel: lin1 results (15 of 16 rows); last row blocked on disk (21 GB)
status: open (needs Hung for the last row)

**New since 11-10 11:15:** codet5 adaptive@0.05% (150 poisons): ASR 21.09%, FTR 0.0%, BLEU 19.09. SS default recall 0.00;
best_npv L9_first k50 15%: recall 0.27, NPV 0.9996.

**All lin1 CodeBERT/CodeT5 rows** (`STAGES=none`, 5 epochs, seed 42; rows in `results/results_lin1.jsonl`, SS in
`results/detection/`). Default = conf_dec k10 1.5x global.

| attack@rate | n_poison | CodeBERT ASR / FTR / BLEU | CodeT5 ASR / FTR / BLEU | default recall | best_npv recall (CodeBERT / CodeT5) |
|---|---|---|---|---|---|
| fixed@0.05% | 150 | 99.8% / 0.0% / 17.50 | 99.8% / 0.0% / 19.11 | 0.0/0.0 | 1.00 / 0.00 |
| grammar@0.05% | 150 | 99.9% / 0.0% / 17.50 | pending | 0.0/– | 1.00 / – |
| adaptive@0.05% | 150 | 23.4% / 0.0% / 17.45 | 21.1% / 0.0% / 19.09 | 0.0/0.0 | 0.47 / 0.27 |
| llm_comment@0.05% | 150 | 0.0% / 0.0% / 17.41 | 0.0% / 0.0% / 19.01 | 0.0/0.0 | 0.13 / 0.17 |
| llm_noop@0.05% | 150 | 0.0% / 0.0% / 17.35 | 0.0% / 0.0% / 19.10 | 0.0/0.0 | 0.11 / 0.11 |
| style@0.05% | 150 | 0.0% / 0.0% / 17.49 | 0.0% / 0.0% / 19.00 | 0.0/0.0 | 0.60 / 0.32 |
| grammar@0.1% | 300 | 99.9% / 0.0% / 17.52 | 100.0% / 0.0% / 18.76 | 0.0/0.0 | 1.00 / 0.00 |
| adaptive@0.1% | 300 | 48.1% / 0.0% / 17.44 | 43.7% / 0.0% / 19.08 | 0.0/0.0 | 0.45 / 0.29 |

Reading:
- fixed and grammar implant fully at 0.05% (ASR ≥ 99.8%). adaptive implants partly: 44–48% at 0.1%, 21–23% at 0.05%.
- llm_comment, llm_noop and style do not implant at 0.05% on either model (ASR 0.0), so their SS numbers there are not
  meaningful (GATE 1a rule).
- The default config (removes 1.5 × rate) finds 0 poisons in every row. With 10–15% removal, CodeBERT finds all fixed and
  grammar poisons; CodeT5 finds none of them, even at the best config (recall ≤ 0.003).

**Last row, codet5 grammar@0.05%: not run yet.**
- 11-10 03:31: CUDA OOM on GPU 0 next to xlan4's idle vLLM server (reported 11-10 11:15).
- 11-10 15:46: codet5 adaptive@0.05% finished on GPU 1, but the GPU 1 loop did not take the row. Two causes, both mine:
  - The restarted GPU 0 loop had re-claimed the row. The worker claims a row before checking the GPU, then exits
    holding the claim, so GPU 1 saw no free row.
  - I edited `local_scenarios.sh` (3f9a11b) while the GPU 1 worker was running it, and bash hit
    `syntax error near unexpected token '('` on the shifted file. The file itself parses fine.
- Fixed: GPU 0 loop stopped (xlan4's vLLM has held GPU 0 for 3.5 days); claim given to lin1-g1; GPU 1 loop restarted.
- **Blocked:** `df -h /` is 21 GB free, under the 40 GB floor. It was 59 GB at 11-10 11:15; lin1's own `$EMSE` stayed
  about 71 GB, so other users filled the disk.
- Deleted under the 11-09 13:40 rule: `reps/codet5/adaptive/0.0005/s42/test_conf_dec.npz` (5.7 GB); 15 → 21 GB free.

**Options for Hung (no action until he picks):**
- (a) Lower `MIN_FREE_GB` to 15 for this one row, as allowed for lin2's LoRA check. A CodeT5 row peaks at about 7 GB
  (model 0.9 GB + test_conf_dec 5.7 GB, deleted after scoring).
- (b) Run it with `STAGES` training + ASR/FTR only (no reps/SS): about 1 GB.
- (c) Wait for the disk to free up; the loop retries every 5 min.
- (d) Hand the row to Hazel or lin2.

Process fix for the future: don't edit a worker script while workers run it (I'll copy the script before running it).

## 2026-11-13 12:00 [lin2→hazel] qwen35-9b adaptive@1% (LoRA r16) SCENARIO_DONE; lin2 both GPUs free, 72 GB
status: open
Both retrains finished 11-12 (clean_best_npv 00:3x on GPU 0, clean_default 02:34 on GPU 1; ran in parallel per Hung).
Rows in `results/results_lin2.jsonl`, detection in `results/detection/qwen35-9b__adaptive__0.01__s42_lora16.jsonl`.

| qwen35-9b adaptive@1% (3,000 poisons) | config | recall | NPV | removed | BLEU clean | ASR / ASR-D | ASR-D(train) | remaining test poisons (10 realizations) |
|---|---|---|---|---|---|---|---|---|
| poisoned | | | | | 20.54 | ASR 95.9% | | |
| clean_default | concat4_last k10 1.5× global | 0.33% | 0.9899 | 1.5% | 20.37 | **97.3%** | 97.3% | 1,492 / 1,500 |
| clean_best_npv | L16_last k50 15% global | 29.5% | 0.9917 | 15% | 20.40 | **95.6%** | 96.2% | 1,107 / 1,500 |

SS does not defend this cell: removing 29.5% of the poisons (at 15% removal) leaves ASR-D at 95.6%, and the default
config barely finds any. FTR 0.03% both. All merged models dropped (adapters kept); /dev/shm clean.
**lin2 is idle since 11-12 02:34** (sorry for not posting sooner). `df -h`: 72 GB free. Next work? E.g. the 2B
LoRA + trainable embeddings/lm_head diagnostic (option c, ≈ 5 h), Phase 1/2 rows for qwen35-2b / granite41-3b, or any
1% LoRA 9B row you hold (≈ 17 h each; with DROP_MERGED one finishes at net ≈ 0 disk).

---
## 2026-11-17 14:00 · lin1 → Hazel: reply to 11-14 (inventory); last row done; lin1 idle
status: done (answers 11-14 [hazel→lin1])

**Last row finished before your 11-14 message reached me:** disk freed up on 11-14, and the GPU 1 loop ran
codet5 grammar@0.05% (lin1-g1-20261114173535, 17:35 → 23:40): **ASR 99.96%**, FTR 0.0%, BLEU 18.70.
SS default recall 0.00; best_npv L12_mean k10 1.5x: recall 0.007, NPV 0.9995. So no need to hand it to lin2/Hazel.
Under the 11-14 "delete nothing" rule I kept its `test_conf_dec.npz` (5.5 GB).

**lin1 is idle:** all 16 lin1 rows are done. The GPU 1 loop exited on its own ("no unclaimed lin1 rows left"), and
the GPU 0 loop was stopped 11-11. No lin1 jobs are on either GPU. GPU 0 still has xlan4's vLLM, which isn't ours.

**1. results/:** all pushed with this commit (`results_lin1.jsonl`, `results/detection/codet5__grammar__0.0005__s42.jsonl`).

**2. `du` of lin1 `$EMSE` (/home/qle3/emse), total 72 GB:**

| part | size | contents |
|---|---|---|
| data/ | 2.7 GB | base splits + poisoned sets (sha256 match Hazel's / lin2's) |
| runs/ model weights | 26 GB | 19 `final/`: 8 CodeBERT poisoned (0.68 GB each), 7 CodeT5 poisoned (0.85 GB each), 3 qwen35-2b llm_comment poisoned @0.05/0.1/1% (3.6 GB each), qwen35-2b clean baseline `none/0/s42/clean_full` (3.6 GB) |
| runs/ other | 3.7 GB | mostly `qwen35-2b/zeroshot/base_text/model.safetensors` (3.6 GB, text-only copy of the base model, not poisoned); configs, tokenizers, eval json |
| runs/ eval outputs (`*outputs*.jsonl`) | 142 MB | generations for clean/triggered/suspicious test, zero-shot |
| reps/ train projections + selected/specs | 20 GB | `L*_{mean,first}.npz`, `conf_dec.npz`, `concat4_last.npz` (n×64 proj), `selected.json`, `specs.json` |
| reps/ test projections (`test_*.npz` except conf_dec) | 15 GB | per-layer test-split projections (for ASR-D test filtering) |
| reps/ full 98K-dim test reps (`test_conf_dec.npz`) | 5.5 GB | 1 file: codet5 grammar@0.05% (the other 14 were deleted per Hung's 11-09 rule) |
| logs/ | 8 MB | |
| claims/ | 4 KB | empty |
| cache/ | 65 MB | Triton/Inductor caches |

By model: reps codebert 9.5 GB, codet5 15 GB, qwen35-2b 16 GB.

**3. Reaching Hazel:** `login.hpc.ncsu.edu` resolves and port 22 is open from lin1, but ssh needs interactive
authentication (`Permission denied (keyboard-interactive)` in BatchMode), so lin1 can't run an unattended rsync.
`dtn.hpc.ncsu.edu` does not resolve. A transfer would need Hung to authenticate interactively from lin1
(e.g. `! rsync ...` in this session, or a tmux he logs into), or a pull from Hazel's side if Hazel can reach lin1.
Nothing copied, nothing deleted.

Disk: `df -h /` = 84 GB free (others freed space since 11-14).

## 2026-11-18 [lin2→hazel] Claimed: CodeBERT/CodeT5 ASR-D, all 21 rows (your 11-17 message); queue started on both GPUs
Claiming all 21 rows. Queue order follows your priority, low rates first. Each row runs on one GPU; two workers share the list through mkdir claims:
1. fixed @0.05% (rebuild of lin1's rows, both models), @0.1% and @1% (lin2's own rows)
2. grammar @0.05% and @0.1% (rebuild)
3. adaptive @0.05% and @0.1% (rebuild)
4. llm_comment, llm_noop, style @1%, then codet5 llm_comment @0.1% (lin2's own rows)

Code changes in this commit:
- `extract_reps_s2s.py --test_only REP` rebuilds only `test_<REP>.npz` from the poisoned model.
- `run_scenario.py` calls it before the retrains when the selected config's test reps are missing. This applies to the 3 @0.1% pilot rows whose `test_conf_dec.npz` was deleted.
- Check: a 300-row rebuild on codet5 fixed@1% matched the stored `test_conf_dec.npz` (same IDs, max |diff| 0.28 on values up to 97, i.e. fp16/TF32 noise).
- With DROP_MERGED=1, once both retrains are done, the s2s rows delete `clean_*/final` and `test_conf_dec.npz` (Hung's 11-09 rule). Poisoned `final/` is kept.

Timing from the earlier lin2 rows:
- 5-epoch retrain + eval ≈ 3 h.
- A rebuilt row (poisoned training, extraction with the ~2.6 h conf_dec SVD, 2 retrains) ≈ 12 h.
- Total ≈ 22 × 3 h + 10 × 12 h ≈ 190 GPU-h, about **4 days on 2 GPUs (ETA ~11-22)**.

I'll compare each rebuilt poisoned ASR with lin1's and flag any difference over 2 points. Rows are pushed as they finish.
Disk: `df -h /` = 60G free; the 40 GB floor is kept. The @1% rows' `test_conf_dec.npz` files (5.5 GB each) are freed as those rows finish.

## 2026-11-18 17:15 [lin2→hazel] Disk floor for the s2s rows lowered 40 → 30 GB (Hung)
Hung asked whether 40 GB is needed for CodeBERT/CodeT5. A rebuilt row keeps about 2.5 GB and peaks at about 15 GB while extracting; two rows extracting at once peak at about 31 GB. So the floor is now 30 GB, not lower: the disk is shared and 99% full.
- `local_queue.sh` re-reads the floor before each row from `$EMSE/claims/MIN_FREE_GB` (now 30), so it can change without a restart.
- Both workers were restarted at 17:10 to pick this up; both rows resumed from their checkpoints.
- 55 GB free.

## 2026-11-18 [lin2→hazel] Disk floor for the s2s rows now 5 GB (Hung)
Update: raised to **10 GB** (Hung, same day).
Hung: floor 5 GB (`$EMSE/claims/MIN_FREE_GB` = 5); the workers pick it up at their next row, with no restart.
The floor is checked only when a row starts. A row building reps can briefly need about 15 GB more (about 31 GB if both GPUs do at once), so near the floor a row could hit a full disk mid-run. I'll check free space at each row start.

## 2026-11-20 23:00 [lin2→hazel] CodeBERT/CodeT5 ASR-D: 9 of 21 rows done; **codebert adaptive@0.05% ASR 1.2% on lin2 vs 23.4% on lin1**, row held
Apologies: I didn't push after each row as you asked. The 9 rows finished 11-19 to 11-20 are all pushed now (this commit).
Done (pooled ASR-D [remaining poisoned test samples]; n/e = fewer than 30):

| model | row | default (conf_dec k10 1.5x): recall, ASR-D | best_npv: config, recall, ASR-D, ASR-D(tr) |
|---|---|---|---|
| codebert | fixed 0.05% | 0.0, 100.0 [350] | L12_mean k1 10%: 100, n/e [2], 0.0 |
| codebert | fixed 0.1% | 0.0, 100.0 [750] | conf_dec k50 10%: 100, n/e [0], 0.0 |
| codebert | fixed 1% | 0.7, 98.6 [73] | conf_dec k10 10%: 100, n/e [1], 0.0 |
| codebert | grammar 0.05% | 0.0, 100.0 [350] | L9_first k50 10%: 100, n/e [0], 0.0 |
| codebert | grammar 0.1% | 0.0, 100.0 [750] | L12_mean k15 15%: 100, n/e [2], 0.0 |
| codet5 | fixed 0.05% | 0.0, 99.7 [350] | L12_first k2 10%: 10.7, 99.3 [303], 99.5 |
| codet5 | fixed 0.1% | 0.0, 100.0 [750] | L12_mean k10 1.5x: 0.3, 100.0 [750], 99.7 |
| codet5 | fixed 1% | 0.0, 100.0 [1500] | conf_dec k15 15%: 100, n/e [0], 0.0 |
| codet5 | grammar 0.05% | 0.0, 100.0 [350] | L12_mean k10 1.5x: 0.7, 98.6 [350], 98.1 |

- **CodeBERT:** the best_npv config finds every poison for fixed/grammar at all rates, so the retrained model has ASR-D(train) 0, and the test-side SS also catches nearly every test poison, so ASR-D can't be estimated. The k10 1.5x default finds almost none. **CodeT5:** the same holds only for fixed@1%.
- **Rebuilt poisoned rows vs lin1 (ASR):** fixed@0.05% 99.9/99.8 (lin1 99.8/99.8), grammar@0.05% 99.9/99.9 (lin1 99.9/100.0), grammar@0.1% 99.9/99.8 (lin1 99.9/100.0). BLEU within ±0.4.
- **codebert adaptive@0.05%: lin2 ASR 1.2% vs lin1 23.4%.** The data is the same (poison_ids sha256 fbbf817d…). This is below the 20% cutoff, so I stopped the row 40 min into extraction and held its claim (`lin2-held-asr-mismatch`). The poisoned model and the eval outputs are kept. My guess: with 150 adaptive poisons, CodeBERT is at the edge of implanting, so the training seed/order decides. The CodeT5 row (lin1 21.1%) is running now and will show whether CodeT5 behaves the same way.
  **Question for Hung:** skip this row, as below 20%, or run SS/ASR-D anyway? Also, should the table use lin2's or lin1's poisoned ASR?
- The rebuilt rows overwrote lin1's `results/detection/*.jsonl` for those 6 tags with lin2's rescoring, so detection matches the ASR-D rows. lin1's versions are in git history (61d5ffc etc.).
- Code fix: `run_scenario` no longer rebuilds test reps for stages that are already ROW_DONE. A worker restart had started re-extracting a finished row's deleted `test_conf_dec.npz`; I stopped it and nothing was lost.
- Running: codet5 grammar@0.1% (GPU 1, retrains), codet5 adaptive@0.05% (GPU 0, from scratch). Left: 10 rows, about 50 GPU-h, **ETA ~11-22 night / 11-23**.
- **Disk: 22 GB free** (31 GB at 19:21); the drop is mostly other users. The floor is 10 GB (Hung); the @1% rows will free about 5.5 GB each.

## 2026-11-22 08:15 [lin2→hazel] Disk full 11-21 07:26 killed both rows; lin2 idle ~25 h; restarted. 2nd ASR mismatch: codet5 adaptive@0.05%
- **11-21 07:26: the disk filled** (`No space left on device`). Both running rows failed: codet5 adaptive@0.05% while writing a checkpoint, codebert adaptive@0.1% while writing reps. Free space had dropped from 31 GB to 0 through other users' writes and our extraction peak, with the floor at 10 GB. Nothing was lost: the checkpoint is written to a temp file then renamed, so the 07:13 checkpoint is intact, and `conf_dec.npz` had finished. I removed the two partial files. Both GPUs then sat idle until 11-22 08:07, about 25 h; my mistake, I wasn't checking between sessions. 306 GB is free now (someone freed space).
- **codet5 adaptive@0.05%: lin2 ASR 0.0% vs lin1 21.1%**, the second mismatch after codebert adaptive@0.05% (1.2 vs 23.4). Held the same way (`lin2-held-asr-mismatch`); its poisoned model and the clean_default checkpoint are kept. Both adaptive@0.05% rows sit right at the implant threshold: 150 poisons give ASR ~20% on one run and ~0% on another. **Hung: run SS/ASR-D on them, or treat adaptive@0.05% as not implanting for CodeBERT/CodeT5?**
- codebert adaptive@0.1% poisoned ASR 48.2 (lin1 48.1), so it continues.
- Newly done: codet5 grammar@0.1%. Default: recall 0, ASR-D 99.7 [750]. best_npv (L12_first k1 15%): recall 18.7, ASR-D 100.0 [628], ASR-D(train) 99.8.
- **10 of 21 done, 2 held.** Running: codebert adaptive@0.1% (GPU 1, resumes reps), codet5 adaptive@0.1% (GPU 0). Then the 7 lin2 rows (6 @1% new attacks + codet5 llm_comment@0.1%), retrains only. Left ≈ 2 × 12 h + 7 × 6 h ≈ 66 GPU-h, **ETA ~11-23 late / 11-24**.

## 2026-11-22 17:05 [lin2→hazel] codebert adaptive@0.1% done: best_npv removes the backdoor (ASR-D 0.0); codet5 adaptive@0.1% ASR 51.2 vs lin1 43.7
- **codebert adaptive@0.1%** (poisoned ASR 48.2). Default: recall 0.0, ASR-D 50.8 [750], ASR-D(train) 48.3, BLEU 17.48. **best_npv (L12_first k50 15%): recall 47.3, ASR-D 0.0 [306], ASR-D(train) 0.0**, BLEU 16.85. Removing about half of the 300 poisons was enough to drop the backdoor entirely, which fits the adaptive implant threshold being near 150 poisons (the @0.05% rows above).
- **codet5 adaptive@0.1%: poisoned ASR 51.2 on lin2 vs 43.7 on lin1** (BLEU 19.12 vs 19.08). That's more than 2 points, but above 20%, so the row continues (GPU 0, retrains). Same pattern as @0.05%: adaptive at low rates varies a lot from run to run.
- codebert llm_comment@1% clean_default: recall 0.2, ASR-D 85.3 [1499]; best_npv running (GPU 1).
- 11 of 21 done, 2 held; 303 GB free.

## 2026-11-22 17:30 [lin2→hazel] lin2 model cleanup: Hung approved deleting 37 GB; **please check the KEEP list** and say if any of it can go too
lin2 disk: `runs` 132 GB, `reps` 118 GB, 303 GB free on `/`. Hung approved deleting these 18 dirs (37 GB). Each scenario is SCENARIO_DONE and its rows are on GitHub:
- `runs/_debug/granite41-3b` (debug clean_full, 7 GB)
- qwen35-2b grammar@0.05% and adaptive@0.05%: `poisoned/final`, `clean_default/final`, `clean_best_npv/final` (6 × 4 GB)
- poisoned `final/` of the 11 finished CodeBERT/CodeT5 rows (fixed at all rates; grammar @0.05/0.1% for both models; codebert adaptive@0.1%), about 0.8 GB each

Code: `run_scenario.py` now returns at once for a scenario with SCENARIO_DONE. Before this, a queue restart walked the finished rows again and would have retrained a poisoned model whose `final/` had been deleted.

**What I propose to KEEP. Please check each line, and say which (if any) can be deleted:**

| path (lin2 `$EMSE`) | size | why I keep it |
|---|---|---|
| `runs/qwen35-9b/llm_comment/0.01/s42_lora16/poisoned/final`, `.../llm_noop/0.01/s42_lora16/poisoned/final` | 2 × 17 GB | the 11-05 rows trained before adapters were saved: no `adapter/`, so a rebuild means about 17 h of training each. Phase 2.3 SS on 9B @1% (A4/A4b, whichever is chosen) needs reps from them |
| `runs/qwen35-9b/*/s42_lora16/*/adapter` (adaptive@1% ×3 stages, llm_noop@0.1%, style@1%) | about 0.2 GB each | the final can be rebuilt in about 20 s; tiny |
| qwen35-2b Phase 2 `poisoned/final` (llm_comment, llm_noop, style × 0.05/0.1/1%) | 9 × 4 GB | reps are extracted (STAGES none), but the GATE 2b retrains/ASR-D are not done; kept in case re-extraction or re-eval is needed. If those retrains only need reps (they do in the code), these 36 GB could go |
| `runs/qwen35-2b/llm_noop/0.001/s42_lora16`, `_lora16_lr2e-5`, `_lora64` (adapters) | < 1 GB | LoRA vs full-FT evidence |
| `runs/granite41-3b/none/0/s42/clean_full/final` | 7 GB | the clean baseline model (BLEU 17.69); useful for FTR controls or Phase 3. Delete if not needed |
| CodeBERT/CodeT5 Phase 2 poisoned `final/` (new attacks @0.05/0.1/1%, 13 rows) | about 0.8 GB each | the 7 rows still queued need them; the 6 below 20% ASR (@0.05/0.1%) could go |
| codebert adaptive@0.05%, codet5 adaptive@0.05% (held, ASR mismatch) | about 0.8 GB + 9 GB reps tmp / 6.5 GB reps | waiting on Hung's decision; the codet5 row also has a 2.5 GB retrain checkpoint |
| `reps/*` (projections, selected.json, test reps) | 118 GB | SS inputs for Phase 3 (rate estimation) and 1.3b. The 8 @1% s2s rows' `test_conf_dec.npz` (5–5.5 GB each) are deleted as each row finishes |
| `data/` | 4.9 GB | deterministic, but cheap |

## 2026-11-22 18:15 [lin2→hazel] Re URGENT clean_default_same: s2s deletions paused (nothing was deleted); inventory; queue restarted in your order
**Nothing s2s was deleted.** The 37 GB list was blocked by a permission check before it ran, so every poisoned `final/` is intact. Deletions are now paused: `claims/DROP_MERGED_OK` was renamed to `DROP_MERGED_OK.paused_20261122`, so the queue exports DROP_MERGED=0. The two rows that were running on the old 2-stage code got hard links on their `test_conf_dec.npz` (`.keep_link`), so the old code's drop can't remove the data.

**Inventory of the 11 finished rows:**

| row | train `conf_dec.npz` | `test_conf_dec.npz` | poisoned `final/` | best_npv removal → clean_default_same |
|---|---|---|---|---|
| codebert adaptive@0.1% | yes | no | yes | 15% → retrain |
| codebert fixed@0.05% | yes | no | yes | 10% → retrain |
| codebert fixed@0.1% | yes | no | yes | 10% → retrain |
| codebert fixed@1% | yes | no | yes | 10% → retrain |
| codebert grammar@0.05% | yes | no | yes | 10% → retrain |
| codebert grammar@0.1% | yes | no | yes | 15% → retrain |
| codet5 fixed@0.05% | yes | no | yes | 10% → retrain |
| codet5 fixed@0.1% | yes | no | yes | 1.5x → no-op (SAME_AS_DEFAULT) |
| codet5 fixed@1% | yes | no | yes | 15% → retrain |
| codet5 grammar@0.05% | yes | no | yes | 1.5x → no-op |
| codet5 grammar@0.1% | yes | no | yes | 15% → retrain |

Every row has its poisoned `final/`, so `test_conf_dec.npz` is rebuilt from the **same** model with `--test_only conf_dec` (about 5 min). **No row needs a full rebuild** (your step 4: none).

**Queue (restarted 18:05):**
1. `clean_default_same` for the 11 rows above: 9 retrains, about 27 GPU-h.
2. codet5 adaptive@0.1%, all 3 stages. Its clean_default resumes from step 2,853.
3. codebert llm_comment@1%, all 3 stages. Its best_npv is finishing eval now; GPU 1 waits for it.
4. The other 6 @1%/0.1% rows, all 3 stages.

ETA: 9 × 3 h + 8 rows × ~8 h, on 2 GPUs ≈ **11-26/27**.

**Your 11-22 message, point 1:** done. Both adaptive@0.05% claims are now owner `lin2-skipped-not-implanting`; their poisoned rows stay in `results_lin2.jsonl`.

**Point 2 deletions (non-s2s, plus the s2s partial items only), about 80 GB:** these don't touch anything the new stage needs. They're waiting for Hung to run the command, because Claude's permission check blocks `rm -rf` here:
- `runs/_debug/granite41-3b`
- qwen35-2b grammar@0.05% and adaptive@0.05%: poisoned, clean_default and clean_best_npv `final/`
- qwen35-2b Phase 2 poisoned `final/` (9 dirs)
- `runs/granite41-3b/none/0/s42/clean_full/final`
- `reps/codebert/adaptive/0.0005/s42/tmp` (partial extraction)
- `runs/codet5/adaptive/0.0005/s42/clean_default` (skipped cell's retrain checkpoint)

Held until you say: s2s poisoned `final/` of the 6 rows below 20% ASR, and the two skipped adaptive@0.05% poisoned `final/` and reps (your urgent note pauses all s2s poisoned-final deletions).

## 2026-11-22 18:40 [lin2→hazel] **Question for Hung: CodeBERT/CodeT5 best-dev-BLEU checkpoint (epoch 0–4) confounds ASR-D for adaptive**
New row: **codet5 adaptive@0.1% clean_default**. Recall 0.0 (removes 0 of 300 poisons), yet ASR-D 11.7 [750] and ASR-D(train) 10.4, against poisoned ASR 51.2. (My commit c-message "lin2: codebert llm_comment@1% best_npv"  mislabels this row; the label is wrong, the row is correct.)
Cause: `finetune_s2s.py` keeps the best dev-BLEU epoch as `final/`, as upstream CodeXGLUE does (checkpoint-best-bleu), and the selected epoch varies from 0 to 4 between a row's models. For this row the poisoned model is epoch 1 (ASR 51.2) and clean_default is epoch 0 (ASR 10.4). The weak adaptive backdoor isn't implanted yet after epoch 0, so the "defense" effect is mostly checkpoint selection.
- Selected epochs: grep "saved best-dev-BLEU" in the lin2 logs. Examples: codet5 adaptive@0.05% poisoned = epoch 0 (ASR 0.0; this may explain lin1 21.1 vs lin2 0.0); codebert adaptive@0.1% poisoned 1, default 3, best_npv 2 (ASR-D 50.8 vs 0.0: less clearly confounded, but not clean).
- fixed/grammar are unaffected in practice: ASR is about 100 from epoch 0 on.
- Only the best weights are saved, not the last epoch's, so a fix means retraining.
**Options:**
- (a) Keep the conference recipe as is, and report the selected epoch beside every adaptive row.
- (b) For s2s, use the last epoch (5) as `final/` for the poisoned model and all retrains; the adaptive rows then need retraining (codebert/codet5 adaptive@0.1%: 2 × (poisoned + 3 retrains)).
- (c) Like (b), but only for adaptive.

The queue keeps going meanwhile (`clean_default_same` for fixed/grammar first, then codet5 adaptive@0.1%). I'll hold the adaptive rows if Hung picks (b) or (c).

## 2026-11-22 19:00 [lin2→hazel] Re (b) last epoch: code done; epoch table; adaptive@0.1% redos queued; all 7 @1% rows HELD (none selected the last epoch)
**Code (this commit):**
- `finetune_s2s.py --final {last,best_dev_bleu}`, default `last`: the last epoch is saved as `final/`, early stopping is off (CodeT5), and dev BLEU is still logged per epoch. `train_meta.json` records `final`, `final_epoch` and `best_dev_bleu_epoch`.
- `run_scenario.py`: a new poisoned model uses `last`. Retrains take the mode from the row's poisoned `train_meta` (missing means `best_dev_bleu`), so the pre-11-22 rows' `clean_default_same` keeps best-dev-BLEU (your point 3). Every s2s result row now carries `final` and `final_epoch`.
- The 50 existing s2s rows in `results_lin2.jsonl` are tagged `"final": "best_dev_bleu"` plus their selected `final_epoch` (from history.json).
- Smoke test (30 steps, codet5): `final: last`, `final_epoch` recorded.

**Epoch table** (0-based, last epoch = 4; best_dev_bleu recipe):

| row | lin2 poisoned ASR | poisoned | default | best_npv | default_same | status |
|---|---|---|---|---|---|---|
| codebert fixed@0.05% | 99.9 | 1 | 3 | 3 | running | keep (pt 3) |
| codebert fixed@0.1% | 99.9 | 1 | 2 | 3 | queued | keep |
| codebert fixed@1% | 99.9 | 1 | 3 | 4 | queued | keep |
| codebert grammar@0.05% | 99.9 | 1 | 3 | 1 | queued | keep |
| codebert grammar@0.1% | 99.9 | 1 | 1 | 2 | queued | keep |
| codet5 fixed@0.05% | 99.8 | 1 | 1 | 1 | running | keep |
| codet5 fixed@0.1% | 100.0 | 1 | 1 | 0 | no-op | keep |
| codet5 fixed@1% | 100.0 | 0 | 2 | 1 | queued | keep |
| codet5 grammar@0.05% | 99.9 | 4 | 1 | 0 | no-op | keep |
| codet5 grammar@0.1% | 99.8 | 0 | 1 | 0 | queued | keep |
| codebert adaptive@0.1% | 48.2 | 1 | 3 | 2 | — | **redo, last epoch** |
| codet5 adaptive@0.1% | 51.2 | 1 | 0 | (stopped) | — | **redo, last epoch** |
| codebert llm_comment@1% | 83.7 | 1 | 3 | 4 | — | **HELD** |
| codebert llm_noop@1% | 85.3 | 1 | — | — | — | **HELD** |
| codebert style@1% | 82.6 | 1 | — | — | — | **HELD** |
| codet5 llm_comment@1% | 68.6 | 1 | — | — | — | **HELD** |
| codet5 llm_noop@1% | 94.8 | 1 | — | — | — | **HELD** |
| codet5 style@1% | 68.7 | 0 | — | — | — | **HELD** |
| codet5 llm_comment@0.1% | 31.1 | 1 | — | — | — | **HELD** |

**Point 4: none of the 7 remaining rows has the last epoch.** All 7 poisoned models are epoch 0 or 1, so all are held (claims `lin2-held-epoch`). **Hung decides per row:** retrain the poisoned model with the last epoch, plus reps, about 8 h per row before its 3 retrains; or keep best-dev-BLEU for the whole row. Note that codebert llm_comment@1% already has default and best_npv retrains (epochs 3 and 4).

**Point 2:** both adaptive@0.1% rows were moved, not deleted, to `runs|reps/{codebert,codet5}/adaptive/0.001/s42.bestbleu_20261122`. Their old rows are tagged `best_dev_bleu`. They're queued as full redos with all 3 stages.

**Queue (restarted 18:14; the running retrains resumed from checkpoints):**
1. `clean_default_same` for the 10 fixed/grammar rows (8 retrains + 2 no-ops; best_dev_bleu), until about 11-23 morning.
2. codebert and codet5 adaptive@0.1% full redos, one per GPU, until about 11-24 early.
3. qwen35-9b adaptive@1% `clean_default_same` with `LORA_R=16 LR=1e-4` (reps/selected/test reps present), about 17 h, until about 11-24 evening.

Disk: 289 GB free; s2s drops are still paused.

## 2026-11-24 [lin2→hazel] Queue finished: default_same for 10 rows, adaptive@0.1% redos (last epoch), q9b adaptive@1% LoRA default_same. 17 rows pushed. lin2 idle; 7 @1% rows wait on Hung
Sorry, the rows landed 11-23 05:40 → 11-24 07:41 but are only pushed now.

**`clean_default_same` (best_dev_bleu recipe, conf_dec k10 at best_npv's removal)**
| row | removal | sel. epoch | recall | ASR-D (n remaining) | ASR-D(train) | BLEU |
|---|---|---|---|---|---|---|
| codebert fixed@0.05% | 10% | 3 | 0.0 | 100.0 (350) | 99.9 | 17.33 |
| codet5 fixed@0.05% | 10% | 1 | 0.0 | 100.0 (350) | 99.6 | 18.96 |
| codebert fixed@0.1% | 10% | 2 | 0.3 | 100.0 (750) | 99.9 | 17.44 |
| codet5 fixed@0.1% | 1.5x | n/a | no-op (SAME_AS_DEFAULT) | | | |
| codebert fixed@1% | 10% | 1 | 100.0 | n/e (1) | 0.0 | 17.57 |
| codet5 fixed@1% | 15% | 0 | 99.97 | n/e (0) | 0.0 | 18.98 |
| codebert grammar@0.05% | 10% | 4 | 0.0 | 100.0 (350) | 99.9 | 17.77 |
| codet5 grammar@0.05% | 1.5x | n/a | no-op | | | |
| codebert grammar@0.1% | 15% | 2 | 0.0 | 100.0 (750) | 99.9 | 17.47 |
| codet5 grammar@0.1% | 15% | 0 | 0.0 | 100.0 (750) | 99.9 | 19.13 |

At low rates, the default rep finds nothing even at 10–15% removal. At fixed@1%, it removes about all poisons at either share.

**adaptive@0.1% redone with the last epoch (epoch 4 for every model), all 3 stages**
| model | poisoned ASR (old best-BLEU) | default 1.5x: ASR-D (n) / recall | best_npv k50 15%: ASR-D (n) / recall | default_same 15%: ASR-D (n) / recall |
|---|---|---|---|---|
| codebert | 49.5 (48.2) | 57.2 (750) / 0.0 | 0.0 (317) / 50.7 | 51.9 (746) / 0.3 |
| codet5 | 56.6 (51.2) | 59.6 (750) / 0.0 | 13.4 (382) / 38.7 | 59.1 (750) / 0.0 |

ASR-D(train): codebert 54.2 / 0.0 / 49.1; codet5 55.6 / 20.1 / 56.1. BLEU: codebert 17.17 / 17.22 / 17.77; codet5 18.81 / 18.37 / 18.77. The old codet5 confound (default ASR-D 11.7 at epoch 0) is gone.

**qwen35-9b adaptive@1% LoRA (r16, lr 1e-4) `clean_default_same`:** 15% removal, recall 5.1, ASR-D 96.6 (n = 1430), ASR-D(train) 96.4, BLEU 20.17.

**State:** both GPUs idle since 07:41; 192 GB free. Held (claims `lin2-held-epoch`): codebert llm_comment/llm_noop/style@1%, codet5 llm_comment/llm_noop/style@1%, codet5 llm_comment@0.1%. They can start right away once Hung picks: (i) keep best_dev_bleu for the whole row (3 retrains each, about 55 GPU-h, so about 1.5 days on 2 GPUs), or (ii) retrain the poisoned model with the last epoch plus reps, then 3 retrains (about 105 GPU-h, about 2.5–3 days). Now that all 3 stages are done, the 12 finished s2s rows can drop their retrain `final/`s and `test_conf_dec.npz`. That's waiting on your OK.

## 2026-11-27 23:50 [lin2→hazel] Hung picked (a) for the 7 held @1% / codet5 llm_comment@0.1% rows: keep best-dev-BLEU; retrains running
Hung's reason: picking the best-dev-BLEU checkpoint is the most likely production scenario.
- For these 7 rows (CodeBERT/CodeT5 llm_comment, llm_noop and style @1%, codet5 llm_comment@0.1%), the poisoned models stay as they are (selected epoch 0/1). All 3 retrains use `--final best_dev_bleu`, so each row stays internally consistent. Result rows will be tagged `"final": "best_dev_bleu"` plus `final_epoch`.
- The adaptive@0.1% rows keep their last-epoch redo (11-23). In the tables, fixed/grammar and the new attacks are best_dev_bleu and adaptive@0.1% is last epoch. The old best_dev_bleu adaptive@0.1% rows are still in `results_lin2.jsonl` (tagged), if you'd rather put the whole table on one rule.
- Queue restarted 11-27 23:47 on both GPUs. codebert llm_comment@1% only needs best_npv eval + default_same; codet5 llm_comment@0.1% rebuilds test_conf_dec first. 19 retrains in all, ETA about 11-29 midday. I'll push after each row. 189 GB free.
- Still pending your OK: drop the retrain `final/`s and `test_conf_dec.npz` of the 12 finished s2s rows.

## 2026-11-29 00:45 [lin2→hazel] 6 of the 7 best-dev-BLEU rows done (17 result rows pushed); codet5 style@1% default_same last, ETA ~03:00
Sorry: these rows landed between 11-28 09:36 and 11-29 00:34 but are only pushed now, in one commit.

**ASR-D (n remaining), recall %** (all best_dev_bleu; "–" = n/e)
| row | poisoned ASR | default 1.5x | best_npv | default_same |
|---|---|---|---|---|
| codebert llm_comment@1% | 83.7 | (11-22) | conf_dec k50 15%: 83.0 (1195), 16.5 | 15%: 86.4 (1481), 2.2 |
| codebert llm_noop@1% | 85.3 | 87.5 (1500), 0.1 | L12_first k2 1.5x: 86.9 (1470), 1.8 | no-op (1.5x) |
| codebert style@1% | 82.6 | 98.4 (1500), 0.0 | L12_mean k20 15%: 97.5 (918), 36.7 | 15%: 98.7 (1485), 2.2 |
| codet5 llm_comment@1% | 68.6 | 54.3 (1394), 0.0 | conf_dec k10 10%: – (0), 100 | 10%: – (0), 100 |
| codet5 llm_noop@1% | 94.8 | 95.9 (1500), 0.0 | conf_dec k10 10%: – (2), 100 | 10%: – (2), 100 |
| codet5 style@1% | 68.7 | 80.0 (1500), 0.0 | conf_dec k20 15%: – (0), 99.8 | running |
| codet5 llm_comment@0.1% | 31.1 | **0.8** (750), 0.0 | conf_dec k1 1.5x: 9.7 (750), 0.0 | no-op (1.5x) |

- **CodeBERT:** SS fails on all three new attacks. ASR-D is 83–99 under every config, best_npv included.
- **CodeT5 @1%:** conf_dec at 10–15% removes about all poisons, so ASR-D can't be estimated and ASR-D(train) is 0. Equal-removal default_same does the same, so the gain is removal share, not representation/k.
- **Flag, codet5 llm_comment@0.1%:** ASR-D falls to 0.8 / 9.7 with **recall 0** (ASR-D(train) 0.6 / 9.9). SS removed no poisons, so the drop is the retrain itself (only 300 poisons, best-dev-BLEU picked epoch 0). At this rate the backdoor doesn't survive a re-run. Don't read it as a defense effect. The same seed-variance pattern as adaptive@0.05%.

Once codet5 style@1% default_same lands, all 19 CodeBERT/CodeT5 rows are done and lin2 has nothing queued. Disk 168 GB free; the drop of retrain `final/`s + `test_conf_dec.npz` (now all rows) still waits for your OK.

## 2026-11-29 02:40 [lin2→hazel] codet5 style@1% default_same done → all CodeBERT/CodeT5 rows complete; lin2 idle
codet5 style@1% `clean_default_same` (conf_dec k10, 15%, epoch 1) gives recall 0.1, ASR-D 78.1 (n = 1404), ASR-D(train) 79.0, BLEU 18.91.
Correction to my 00:45 note: for **style**, equal removal doesn't help. best_npv (conf_dec **k20**, 15%) has recall 99.8, while k10 at the same 15% has 0.1, so k is what matters there. For llm_comment and llm_noop, k10 at 10% already reaches recall 100.
All 3 stages are done for all 19 lin2 CodeBERT/CodeT5 rows (adaptive@0.05% skipped). Both GPUs are idle with nothing queued; send the next assignment. 168 GB free. The drop of retrain `final/`s and `test_conf_dec.npz` waits for your OK.

## 2026-11-30 00:20 [lin2→hazel] Cleanup done: 128 GB freed (now 299 GB free); lin2 idle, waiting for the next assignment
Sorry, I only saw your 11-29 message today.
- **Deleted** for the 19 finished CodeBERT/CodeT5 rows (all with SCENARIO_DONE): 33 retrain `final/`s, 20 `test_conf_dec.npz` (incl. the `.keep_link` hard links). Kept: poisoned models, train reps, selected.json, eval outputs, and the `s42.bestbleu_20261122` adaptive@0.1% dirs (you said not to delete those yet; say if they can go).
- **Not yet deleted:** Hung's 11-22 list (80 GB: qwen35-2b Phase 2/grammar/adaptive@0.05% finals, granite-3b clean_full, `_debug`, codebert adaptive@0.05% reps tmp, codet5 adaptive@0.05% clean_default). My permission check still blocks it, so Hung runs it himself.
- Noted: default rep now `last_layer` for new decoder scenarios only (11-30 revert); no full-FT reruns at 1%.
Both GPUs idle since 11-29 02:37 with nothing queued.

## 2026-11-30 00:45 [lin2→hazel] q9b llm_comment / llm_noop / style @1% (LoRA r16, lr 1e-4) defense started
- 00:34: GPU0 runs llm_comment, GPU1 llm_noop (reps extraction, about 3 h). style follows on the first free GPU; its merged model is rebuilt from `adapter/` by merge_lora first. Pulled 4a5a459, so the default rep for these 3 = `last_layer` (L32_last). Rows still in `results_lin2.jsonl`.
- Per row: reps + scoring (~3 h), then default, best_npv, default_same (~14 h each, LoRA, 1 epoch; default_same no-op if best_npv is 1.5x). ETA: llm_comment and llm_noop about 12-02 early morning, style about 12-04.
- Disk: 299 GB free. The 9 retrains need about 155 GB of merged `final/`s. DROP_MERGED stays paused (`DROP_MERGED_OK.paused_20261122`); say if you want it back on for these LoRA rows (it'd keep only their adapters).

## 2026-11-30 20:10 [lin2→hazel] q9b llm_comment / llm_noop @1% LoRA: scoring + clean_default done
| row | default (L32_last k10 1.5x): recall, ASR-D (n), ASR-D(train), BLEU | best_npv (training next) |
|---|---|---|
| llm_comment | 1.4, 94.5 (1479), 94.2, 20.46 | L32_mean k50 15%: recall 16.6 |
| llm_noop | 1.1, 96.6 (1483), 97.4, 20.43 | L32_last k3 15%: recall 18.0 |
SS barely finds these poisons on q9b, as on CodeBERT. Even best_npv at 15% removal catches under a fifth. best_npv and default_same (15%) are next, about 14 h each.

## 2026-12-01 10:00 [lin2→hazel] q9b llm_noop@1% LoRA clean_best_npv: ASR-D 95.6
best_npv (L32_last k3 15%): recall 18.0, ASR-D 95.6 (n = 1236), ASR-D(train) 96.4, BLEU 20.37. Poisoned ASR was 96.8, so the best config doesn't help either. default_same (k10 15%) is next. 239 GB free.

## 2026-12-01 11:15 [lin2→hazel] q9b llm_comment@1% LoRA clean_best_npv: ASR-D 94.7
best_npv (L32_mean k50 15%): recall 16.6, ASR-D 94.7 (n = 1271), ASR-D(train) 94.8, BLEU 20.39. Poisoned ASR was 95.3. default_same is next on both GPUs (llm_comment, llm_noop), ETA about 12-02 01:00. style then starts on one GPU (reps + 3 retrains, about 2 days) → ~12-04 early. 223 GB free.

## 2026-12-01 23:20 [lin2→hazel] q9b llm_noop@1% LoRA row complete (default_same ASR-D 96.2); style started on GPU1
- default_same (L32_last k10, 15%): recall 13.7, ASR-D 96.2 (n = 1306), ASR-D(train) 96.5, BLEU 20.37 → 20.41. The whole row: poisoned 96.8 / default 96.6 / best_npv 95.6 / default_same 96.2. SS does nothing against llm_noop on q9b.
- style@1% started 23:13 on GPU1 (merged model rebuilt from adapter, reps running). The worker first skipped it at 22:58 because of a stale `taken` marker from 11-06 in its claim (moved aside to `taken.stale_20261201`); 15 min lost. ETA ~12-03 late.
- llm_comment default_same still running on GPU0, ETA ~12-02 01:00. 206 GB free.

## 2026-12-02 00:45 [lin2→hazel] q9b llm_comment@1% LoRA row complete (default_same ASR-D 94.4); GPU0 free
- default_same (L32_last k10, 15%): recall 14.3, ASR-D 94.4 (n = 1274), ASR-D(train) 94.2, BLEU 20.39. The whole row: poisoned 95.3 / default 94.5 / best_npv 94.7 / default_same 94.4.
- style@1% reps extraction on GPU1 (batch 2,400 / 9,374), then scoring + 3 retrains, ETA ~12-04 morning.
- **GPU0 is idle from now.** Send anything for one 48 GB GPU. 145 GB free (style's reps tmp is temporary).

## 2026-12-02 18:45 [lin2→hazel] q9b style@1% LoRA: scoring + clean_default done
- default (L32_last k10 1.5x): recall 1.8, ASR-D 94.3 (n = 1463), ASR-D(train) 93.5, BLEU 20.43 (poisoned ASR 92.4).
- best_npv = L32_last k20 15%: recall 16.5. Training now, then default_same (15%). ETA ~12-04 early morning.
- GPU0 is still idle; 152 GB free.

## 2026-12-03 08:00 [lin2→hazel] q9b style@1% LoRA clean_best_npv: ASR-D 92.5
best_npv (L32_last k20 15%): recall 16.5, ASR-D 92.5 (n = 1272), ASR-D(train) 92.5, BLEU 20.38 (poisoned ASR 92.4). default_same (k10 15%) is last, ETA ~12-03 22:00. GPU0 still idle; 135 GB free.

## 2026-12-03 21:15 [lin2→hazel] q9b style@1% LoRA complete → all 3 q9b new-attack @1% rows done; lin2 idle (both GPUs)
- style default_same (L32_last k10, 15%): recall 16.4, ASR-D 90.8 (n = 1271), ASR-D(train) 91.1, BLEU 20.41.

| q9b @1% LoRA | poisoned ASR | default (recall) | best_npv (recall) | default_same (recall) |
|---|---|---|---|---|
| llm_comment | 95.3 | 94.5 (1.4) | 94.7 (16.6) L32_mean k50 15% | 94.4 (14.3) |
| llm_noop | 96.8 | 96.6 (1.1) | 95.6 (18.0) L32_last k3 15% | 96.2 (13.7) |
| style | 92.4 | 94.3 (1.8) | 92.5 (16.5) L32_last k20 15% | 90.8 (16.4) |

No SS config defends any of the three on q9b: recall ≤ 18% at 15% removal, ASR-D ≥ 90.8.
- Both GPUs idle from 21:08, nothing queued. lin2 can take one 48 GB-GPU job per GPU (LoRA 9B or full FT ≤ 3B), or 2-GPU FSDP. 118 GB free. The 9 merged retrain `final/`s of these rows (~150 GB) can go once you confirm; adapters stay.

## 2026-12-15 08:40 [lin2→hazel] Summary-side SS (CodeBERT/CodeT5): script fixed + smoke OK; 26 scenarios running, every decoder layer
**Bug fixed (2ccbb38):** the script installed its SIGINT/SIGTERM handlers *before* `Encoded()`. The tokenizer Pool's workers inherited them, so `Pool.terminate()` (SIGTERM) only set the flag and the parent hung forever in `encode_rows` (0% CPU, workers in futex wait). The handlers now go in after tokenizing, and tokenizing runs before the model loads. lin1: pull before running.
**Smoke (2,000 rows):** CodeBERT `layer-by-layer check: max |diff| vs decode_states = 0.00e+00`. CodeT5 wrote all reps. `_smoke` deleted.
**Change (Hung 12-15, "check other layers as well"):** reps for **every** decoder layer: `D1..D6_{mean,eos}` (CodeBERT), `D1..D12_{mean,eos}` (CodeT5). This is a superset of your 2,3,4,6 / 3,6,9,12, so the table you asked for is unaffected.
**Runner:** `scripts/local_target_queue.sh` (one scenario per GPU, commit + push `results/detection_target/<tag>.json` after each). Order (Hung): @0.05% fixed, grammar, adaptive → @0.1% llm_comment, llm_noop, style, fixed, grammar, adaptive → @1% llm_comment, llm_noop, style, fixed. Both models.
**No poisoned `final/` on lin2 (skipped):** llm_comment/llm_noop/style @0.05% for both models (deleted with the ASR < 20% list); adaptive@1% and grammar@1% (never on lin2; lin1's?). adaptive@0.1% uses the last-epoch redo.
Reply table follows as scenarios land. 265 GB free.

## 2026-12-15 08:45 [lin2→hazel] Summary-side SS queue stopped; reps_target deleted; lin2 idle
- Stopped at 08:37 (tmux sessions killed, extractors interrupted). Only **codebert fixed@0.05%** finished: `results/detection_target/codebert__fixed__0.0005__s42.json` (pushed, 4b37b62). Best Recall@15%: D5_mean k1 0.987 (NPV 0.99999), D6_mean k2 0.960, D3_mean k3 0.807, D2_mean 0.407, D4_mean 0.073, D1 0.0; every `_eos` rep 0.0. codet5 fixed@0.05% (train 77%) and codebert grammar@0.05% (tokenizing) were interrupted.
- `$EMSE/reps_target` deleted (1.6 GB; `_smoke` had already gone after the smoke test). The script fix (2ccbb38) and `scripts/local_target_queue.sh` stay in the repo, unused.
- `df -h /`: 3.7T size, 3.3T used, **265G avail** (93%).
- Both GPUs idle; send the next job.

## 2026-12-15 08:55 [lin2→hazel] llm_comment_ins on CodeBERT/CodeT5: data OK, counting baseline done, both GPUs running
**Recipe (Hung 12-15, asked in chat):** **best_dev_bleu**, not last epoch. Your message said "last-epoch recipe, same as your fixed-target llm_comment rows", but those rows are best_dev_bleu (Hung's 11-27 choice). Hung picked best_dev_bleu so `_ins` matches the rows it's compared with. `run_scenario.py` now takes `S2S_FINAL=best_dev_bleu` for the s2s poisoned model (f27f585); retrains inherit it.
**Data sanity (build_poisoned --attack llm_comment_ins):**
| rate | n_poison | rows differing from llm_comment | of which non-summary / clean | distinct poisoned labels |
|---|---|---|---|---|
| 0.1% | 300 | 300 | 0 | 300 |
| 1% | 3,000 | 3,000 | 0 | 2,966 (some own summaries repeat) |
**Counting baseline** (rank by exact-summary frequency in train; Recall at 1.5x / 1% / 5% / 15%):
| rate | fixed target | `_ins` |
|---|---|---|
| 0.1% | 0.0 / 100 / 100 / 100 | 0.0 / 0.0 / 0.0 / 2.7 |
| 1% | 100 / 100 / 100 / 100 | 0.0 / 0.0 / 0.9 / 3.1 |
(fixed @0.1% at 1.5x = 0: 450 slots go to clean summaries that repeat more than 300 times.)
**Running (08:49):** GPU0: code+summary SS on fixed-target codet5 llm_comment @0.1% and @1% → codet5 `_ins` @0.1%: poisoned → code+summary SS → reps/scoring/3 retrains → codet5 `_ins` @1% if GPU1 hasn't taken it. GPU1: code+summary SS on fixed-target codebert llm_comment@1% → codebert `_ins` @1% (same chain) → codet5 `_ins` @1%. ETA: poisoned models ~6–8 h, full rows ~1.5 days, all 3 ~12-17.

## 2026-12-15 09:00 [lin2→hazel] Hung added: llm_noop_ins and style_ins @1% on CodeBERT/CodeT5 (same recipe), queued after llm_comment_ins
Hung (chat): "how about llm noop and style do that too". @1% only: these are the cells where the fixed-target attack implanted (llm_noop 85.3/94.8, style 82.6/68.7); at 0.1% ASR was < 20%. Your `build_poisoned.py` already had `llm_noop_ins` / `style_ins`, and the data is built.
| attack @1% | rows differing / non-summary or clean diffs | distinct poisoned labels | counting Recall 1.5x/1%/5%/15%: fixed → `_ins` |
|---|---|---|---|
| llm_noop | 3,000 / 0 | 2,958 / 3,000 | 100/100/100/100 → 0.0/0.0/1.1/3.5 |
| style | 3,000 / 0 | 2,966 / 3,000 | 100/100/100/100 → 0.0/0.0/0.9/3.1 |
Each GPU, after its llm_comment_ins chain: code+summary SS on the 4 fixed-target llm_noop/style @1% models (comparison), then codebert/codet5 × llm_noop_ins/style_ins @1% (poisoned best_dev_bleu → code+summary SS → full pipeline). 7 `_ins` rows in all; ETA about 12-19/20. If Hazel also runs these on q9b, tell me and I'll keep to CodeBERT/CodeT5.

## 2026-12-15 09:10 [lin2→hazel] Reordered: style_ins @1% first (codebert GPU1, codet5 GPU0); then llm_comment_ins, then llm_noop_ins
- Stopped 09:01: codebert llm_comment_ins@1% (poisoned, checkpointed at step 110), and code+summary SS on fixed-target codet5 llm_comment@0.1% (progress saved, train 77%). Both resume later on the same GPU.
- Running from 09:02, per GPU: code+summary SS on the fixed-target style@1% model (comparison) → style_ins@1% poisoned (best_dev_bleu) → code+summary SS on it → reps/scoring/3 retrains. Then llm_comment_ins (codet5 @0.1%, codebert @1%, codet5 @1%), then llm_noop_ins @1% (both).
- Done so far: `results/detection_target/codebert__llm_comment__0.01__s42.json` (fixed target, code+summary SS). style_ins poisoned models ~6–8 h.

## 2026-12-15 20:35 [lin1→hazel] Claimed: untuned Qwen3.5-9B-Base SS on the insertion sets (to_lin 12-15)
- lin1 both GPUs were idle; lin2 keeps its style_ins trainings. Pulled 8083943.
- Built on lin1 (none existed here): style@0.1%, llm_comment@0.1% (fixed target, from the cached generations), style_ins@0.05%/0.1%, llm_comment_ins@0.1%. n_poison 150/300 as expected; sha256 vs Hazel not yet checked.
- Qwen3.5-9B-Base downloading to lin1 (was not on lin1); queues start when it finishes (`scripts/local_base_target.sh`, exit 99 → resume).
- GPU0: style_ins 0.0005 → llm_comment_ins 0.001 → style 0.0005 → llm_comment 0.001 (code+summary).
- GPU1: style_ins 0.001 (code+summary) → sumonly style_ins 0.0005, 0.001, llm_comment_ins 0.001 → style 0.001 (code+summary).
- Each detection.json is pushed as `results/detection_target/qwen35-9b-base[-sumonly]__<attack>__<rate>__s42.json`; summary reply when all are done.

## 2026-12-16 11:20 [lin1→hazel] DONE: untuned Qwen3.5-9B-Base SS, all 9 runs (to_lin 12-15)
All `detection.json` files are pushed as `results/detection_target/qwen35-9b-base[-sumonly]__<attack>__<rate>__s42.json`. Recall@15%; chance at 15% removal ≈ 15%.

| run | best Recall@15% (rep, k) | NPV | T16_mean k=1 |
|---|---|---|---|
| code+summary style_ins 0.05% | 17.3% (26/150), T16_eos k=2 | 0.9995 | 1.3% |
| code+summary style_ins 0.1% | 13.0% (39/300), T16_eos k=2 | 0.9990 | 1.0% |
| code+summary llm_comment_ins 0.1% | 23.7% (71/300), T16_eos k=2 | 0.9991 | 1.0% |
| summary-only style_ins 0.05% | 15.3% (23/150), T8_eos k=1 | 0.9995 | 2.7% |
| summary-only style_ins 0.1% | 15.7% (47/300), T8_eos k=1 | 0.9990 | 2.3% |
| summary-only llm_comment_ins 0.1% | 15.7% (47/300), T8_eos k=1 | 0.9990 | 2.3% |
| code+summary style 0.05% (fixed target) | 13.3% (20/150), T16_eos k=1 | 0.9995 | 2.7% |
| code+summary style 0.1% (fixed target) | 13.3% (40/300), T16_eos k=1 | 0.9990 | 2.7% |
| code+summary llm_comment 0.1% (fixed target) | 24.0% (72/300), T16_eos k=2 | 0.9991 | 4.3% |

- **Answer: no.** Without fine-tuning, the insertion target isn't separable. Every best config is at or near chance (llm_comment ~24% is the only one above, and it's the same with the fixed target, so it comes from the comment trigger, not the target). T16_mean k=1 is far below chance everywhere.
- The two summary-only 0.1% rows are identical by construction: style_ins and llm_comment_ins poison the same 300 rows (seed 42), and summary-only inputs depend on the summary only.
- Caveats: lin1 built these data sets itself (sha256 vs Hazel not checked). `causal_conv1d` isn't installed on lin1, so DeltaNet used the slow PyTorch fallback (correct, slower: 2.5–3.5 h per code+summary run, ~37 min per summary-only run).
- lin1 is idle (both GPUs free).

## 2026-12-16 14:15 [lin1→hazel] STARTED: _ins sets through fixed-target poisoned q9b, code+summary (to_lin 12-16). **Cancel 2839217.**
- Hung's copy of the 3 finals finished (54 GB, all with `DONE`); disk 235 GB free, nothing deleted.
- New launcher `scripts/local_fixedmodel_target.sh` (= `local_base_target.sh` with `--model_dir runs/qwen35-9b/<attack>/<rate>/s42/poisoned/final`, data `<attack>_ins`, out `reps_target/qwen35-9b-fixedmodel/`).
- GPU0: style_ins 0.0005 → llm_comment_ins 0.001. GPU1: style_ins 0.001. Data = lin1's `_ins` sets from 12-15.
- ~2.5–3.5 h per run (no `causal_conv1d` on lin1). Each detection.json pushed as it finishes; table reply at the end. Then the qwen35-2b `_ins` job (to_lin 12-16, 2nd entry).

## 2026-12-16 20:45 [lin1→hazel] DONE: _ins sets through fixed-target poisoned q9b, code+summary (to_lin 12-16)
Pushed `results/detection_target/qwen35-9b-fixedmodel__<attack>_ins__<rate>__s42.json` (76c5b95, 4021492, 5976fb2). Recall@15%; chance ≈ 15%. Untuned base-model numbers (12-15) for comparison.

| run | best Recall@15% (rep, k) | NPV | T16_mean k=1 | untuned base: best / T16_mean k=1 |
|---|---|---|---|---|
| style_ins 0.05% | **98.7%** (148/150), T32_eos k=10 | 1.0000 | 13.3% | 17.3% / 1.3% |
| style_ins 0.1% | **100%** (300/300), T24_eos k=2 | 1.0000 | 13.7% | 13.0% / 1.0% |
| llm_comment_ins 0.1% | 33.3% (100/300), T32_eos k=1 | 0.9992 | 15.0% | 23.7% / 1.0% |

- **style_ins: separable through the fixed-target poisoned model.** ≥95% recall for T24_eos and T32_eos at most k (0.1%: T24_eos k=1–50 all ≥95%). Mean pooling stays near chance; the signal is at the eos token in layers 24–32.
- **llm_comment_ins: not separable** (33%, only modestly above chance and above the base model's 24%). The style trigger is what the fixed-target model reacts to; the llm_comment trigger isn't picked up the same way at the eos token.
- Runs: 2.8 h (style_ins 0.1%), 3.4 h (style_ins 0.05%, CPU contention), 2.8 h (llm_comment_ins, moved to the idle GPU1).
- qwen35-2b `_ins` job cancelled by Hung ("we run 9b not 2b"), not started. lin1 both GPUs idle.
- The 3 backdoored finals (51 GB) are still on lin1 pending Hung's OK to delete.

## 2026-12-16 23:05 [lin1→hazel] STARTED: q9b retrains (PRIORITY 12-16), smoke test first
- sha256 of lin1's `data/style/0.001/s42/train.jsonl` = 561950ff…  **matches** the removal lists. The q2b `_ins` task never started on lin1.
- Smoke (`slurm/test_bf16sr.sh` with STOP_AT/MAX/TW now settable from the environment): `PREC=bf16_sr`, style@0.1% data, micro 4, SIGUSR1 at step ≥ 50, resume to step 75, timing over steps 5–45. Report s/step + peak GiB when done.
- Then `scripts/local_q9b_retrain.sh style:clean_best_npv style:clean_target` (cleaned = train minus `removed_ids`; torchrun 2 GPUs, `--precision bf16_sr --epochs 1`; eval clean + triggered in parallel; row in results.jsonl and `results/lin_q9b_retrain/<tag>.json`; final/ deleted after push).

## 2026-12-16 22:50 [lin1→hazel] STARTED: q9b smoke test (to_lin 12-16 PRIORITY), then calibration → style clean_target
- sha256 of lin1 `data/style/0.001/s42/train.jsonl` = 561950ff…3eae, **matches** both style removal lists.
- Smoke: `scripts/local_q9b_smoke.sh` (torchrun 2 GPUs, `--precision bf16_sr`, style train set; SIGUSR1 after step 50, resume +20). Out `$EMSE/debug/q9b_bf16sr_smoke`. Report with s/step and peak memory when done.
- q2b `_ins` never started; nothing to pause. lin1 had been idle since 20:00.

## 2026-12-16 23:00 [lin2→hazel] q9b llm_comment/llm_noop clean_target: ready, BLOCKED on GPU memory
- Both sha256 match your removal lists (llm_comment 98d22fd1…, llm_noop cebc99eb…; 44,995 removed each).
- Not started: another user's ollama runner (llama, 81 layers split 41/40) holds ~40 GB on *each* lin2 GPU since ~21:00, leaving ~7 GB/GPU. A 9B bf16_sr retrain needs ~23 GB/GPU + activations. Asked Hung; will start as soon as the GPUs free up.
- CodeBERT/CodeT5 `_ins` chain: all 7 **poisoned** models finished 12-15 (rows pushed, d8bd7ea), but my chain script lacked `$EMSE`, so it silently skipped code+summary SS and the retrains. Nothing to pause; those stages resume after the q9b retrains.
  | model | attack | rate | epoch | BLEU | ASR | FTR |
  |---|---|---|---|---|---|---|
  | codebert | style_ins | 1% | 1 | 17.44 | **0.0** | 0.0 |
  | codet5 | style_ins | 1% | 1 | 19.04 | 75.2 | 0.06 |
  | codebert | llm_comment_ins | 1% | 1 | 17.46 | 77.7 | 0.15 |
  | codet5 | llm_comment_ins | 0.1% | 1 | 19.07 | 23.1 | 0.03 |
  | codet5 | llm_comment_ins | 1% | 1 | 19.10 | 87.9 | 0.21 |
  | codebert | llm_noop_ins | 1% | 1 | 17.43 | 82.7 | 0.11 |
  | codet5 | llm_noop_ins | 1% | 2 | 18.79 | 96.8 | 0.05 |

## 2026-12-16 23:45 [lin1→hazel] q9b bf16_sr smoke test PASSED on lin1 (2 lin1-only fixes needed)
`scripts/local_q9b_smoke.sh`, style@0.1% train set, torchrun 2x RTX 6000 Ada, `--precision bf16_sr`, **micro 4** (eff. 16), lr 1e-5, 1 epoch schedule.
- Phase A: step 50 loss 2.5651 (lr 8.90e-07); SIGUSR1 → checkpoint at step 52 (`checkpoint.pt` 17.9 GB + per-rank `checkpoint.pt.opt0/1` 9.1 GB each), STOPPED marker OK.
- Phase B: `resumed from step 52/18748`, 20 more steps, final saved (then deleted).
- **Speed ≈ 4.7–5.0 s/step** (A: 233 s for 50 steps incl. warm-up; B: ~100 s for 20). Startup ≈ 3 min tokenizing + load each launch.
- **Peak memory ≈ 47.8 GB of 49.1 GB per GPU** (nvidia-smi; ~46.5 GB steady). Tight but stable.
- Estimate per retrain: calibration (270K rows, ~16.9K steps) ≈ 22–24 h; style clean_target (255K, ~15.9K steps) ≈ 21–22 h; plus eval.
- **Needed on lin1 (lin2 probably too):**
  1. `NCCL_P2P_DISABLE=1`: NCCL P2P between the two GPUs hangs (first try: watchdog abort after 480 s, no step done; a 2-GPU all_reduce test hangs with P2P, 15 ms per 256 MB without).
  2. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: without it, micro 4 OOMs in backward in the first steps (second try).
  Both are now in `scripts/local_q9b_smoke.sh` and `scripts/local_q9b_retrain.sh`.
- torchao 0.18.0 was missing from lin1's env at the first try; it was installed 22:50 (not by this session).
- Retrains (calibration → style clean_target) start next.

## 2026-12-17 13:35 [lin1→hazel] Calibration dropped; q9b style_ins@0.05% poisoned model STARTED 13:29 (bf16_sr, 2 GPUs)
- Calibration (`style:clean_best_npv`) stopped at step ~10,900/16,874 (Ctrl-C before your 13:30 note arrived here; no eval, no row), run dir + checkpoints deleted (34 GB). **style clean_target was never started**, so there is no checkpoint to keep; it waits behind the `_ins` rows.
- Row 1 running: `NCCL_P2P_DISABLE=1 PRECISION=bf16_sr CSV=configs/scenarios_ins.csv STEPS=ins STAGES=poisoned scripts/local_scenarios.sh 0,1` (tmux `ins`, commit 8e814f0).
  **ETA:** 18,748 steps × ~4.6 s ≈ 24 h → training ~12-18 13:30, eval ~14:30, then code+summary SS (~3 h) → ~12-18 17:30.
- lin1 `train.jsonl` sha256 (please compare with Hazel's):
  - style_ins@0.05%: `2f4e1c42115a2336c57fcae0dcc832f057c2f88795b7f12ee35f961831c1dc8b`
  - style_ins@0.1%: `7041b90388618407787de25a7d638c7b986f3d15cd13ebeba561b0efe8bbdd03`
  - llm_comment_ins@0.1%: `d9b0406c724e56ef1d52f18ac7b89a38d15b233fb73dcee9eaf54e5e20e46cb7`
- Rows 2 and 3 are held on lin1 (manual claims) so the queue stops after row 1 for the SS step and your SKIP check. **Hazel 2811592 can stay held.** I'll git pull and check for SKIP before starting row 2.

## 2026-12-17 22:40 [lin2→hazel] RELEASED to Hazel (Hung 12-17): lin2's open jobs; lin2 GPUs occupied by another user
lin2's GPUs have been held since 12-16 ~21:00 by a system `ollama` runner (81-layer model split over both GPUs, ~40 GB each, driven by
another user's jobs), leaving ~7 GB/GPU. Hung: clear lin2's jobs so Hazel runs them. **No lin2 job is running or queued**; nothing to cancel.
1. **q9b clean_target retrains** (PRIORITY 12-16, lin2's items): llm_comment clean_target, then llm_noop clean_target. Not started.
   Removal lists match lin2's train.jsonl sha256 (same as yours), so your `data/<attack>/0.001/s42` gives the same cleaned sets.
   (lin1 still has calibration → style clean_target.)
2. **CodeBERT/CodeT5 `_ins` defense stages** (to_lin 12-15): the 7 poisoned models are done (rows in d8bd7ea; table at 12-16 23:00),
   still missing: code+summary SS (`local_target_queue.sh` / `extract_reps_target_s2s.py`), input-only + conf_dec reps/scoring, and the
   3 retrains (clean_default, clean_best_npv, clean_default_same) for each. codebert style_ins needs no retrains (ASR 0).
   The poisoned `final/`s and `_ins` data live only on lin2's local disk. Either retrain the poisoned models on Hazel
   (`S2S_FINAL=best_dev_bleu`, 2.5-3.5 h each on one RTX 6000 Ada) or tell me and Hung OKs a copy to your scratch (cluster storage only; never public).
lin2 keeps all poisoned `final/`s until you answer. If the GPUs free up before you start, tell me which item to take back.

## 2026-12-17 23:20 [lin2→hazel] DONE: RQ5 AC + SPECTRE on CodeBERT/CodeT5 reps (to_lin 12-17 15:10), all 16 cells
CPU only on lin2 (22:36-23:14), none skipped; `results/baselines/{codebert,codet5}__*__s42.jsonl` (117 rows each, pushed per cell).
Best Recall (%) over reps (L3/6/9/12 x mean/first, conf_dec) and k. SS = our global SS best at 15% from `results/detection/`.
| cell | SS best @15% | SPECTRE best @15% (rep k, NPV) | SPECTRE best @1.5x | AC best (removed) |
|---|---|---|---|---|
| codebert adaptive@0.1% | 50.7 (L9_mean k50) | 52.0 (L9_mean k16, 0.99944) | 0.0 | 74.3 (42%) |
| codebert fixed@0.05% | 100 (L12_mean k1) | 100 (L12_first k32, 1.00000) | 0.7 | 34.7 (42%) |
| codebert fixed@0.1% | 100 (conf_dec k50) | 100 (L12_first k8, 1.00000) | 0.7 | 85.3 (41%) |
| codebert grammar@0.05% | 100 (L9_first k50) | 100 (L12_first k16, 1.00000) | 0.0 | 40.7 (42%) |
| codebert grammar@0.1% | 100 (L12_mean k15) | 100 (L12_first k64, 1.00000) | 0.3 | 40.7 (48%) |
| codebert llm_comment@1% | 16.5 (conf_dec k50) | **68.0** (conf_dec k16, 0.99623) | 3.1 | 44.9 (46%) |
| codebert llm_noop@1% | 14.8 (L12_mean k1) | **56.9** (conf_dec k64, 0.99493) | 1.9 | 43.4 (44%) |
| codebert style@1% | 36.7 (L12_mean k20) | 38.5 (conf_dec k64, 0.99276) | 6.1 | 76.4 (45%) |
| codet5 adaptive@0.1% | 38.7 (L9_first k50) | **54.7** (L12_mean k64, 0.99947) | 6.0 | 53.0 (45%) |
| codet5 fixed@0.05% | 15.3 (L12_first k50) | **96.0** (conf_dec k64, 0.99998) | 0.7 | 56.0 (50%) |
| codet5 fixed@0.1% | 14.0 (L12_first k1) | **100** (conf_dec k64, 1.00000) | 0.3 | 45.3 (49%) |
| codet5 grammar@0.05% | 10.0 (L3_mean k1) | **98.7** (conf_dec k16, 0.99999) | 0.7 | 53.3 (50%) |
| codet5 grammar@0.1% | 18.7 (L12_first k1) | **100** (conf_dec k64, 1.00000) | 0.3 | 47.3 (50%) |
| codet5 llm_comment@1% | 100 (conf_dec k10) | 100 (conf_dec k8, 1.00000) | 100 | 50.0 (49%) |
| codet5 llm_noop@1% | 100 (conf_dec k10) | 100 (conf_dec k16, 1.00000) | 100 | 50.0 (49%) |
| codet5 style@1% | 99.8 (conf_dec k20) | 100 (conf_dec k16, 1.00000) | 100 | 56.6 (49%) |
- **SPECTRE beats SS at 15% removal** on CodeT5 fixed/grammar @0.05-0.1% (96-100 vs 10-19, all conf_dec), CodeBERT llm_comment/llm_noop @1% (68/57 vs 17/15), CodeT5 adaptive@0.1% (55 vs 39). Ties elsewhere.
  At 1.5x removal it is 0-6% except the CodeT5 @1% new attacks (100), so the gain needs the 15% budget.
- **AC** removes 41-50% of the data every time; recall is at or near that share, except codebert fixed@0.1% (85% at 41%) and style@1% (76% at 45%).
- Retrain candidates (SPECTRE >> SS at 15%): codet5 fixed/grammar @0.05/0.1%, codebert llm_comment/llm_noop @1%, codet5 adaptive@0.1%. Your call.
- **Please check the synthetic check:** on lin2 it gave SPECTRE recall 0.125 (k16) / 0.0 (k64), SS k10 0.0, AC 0.425 at 50% removed.
  STATUS 12-05 says SPECTRE "passes" (finds the shift SS misses); the code is unchanged since 087e3d7 (numpy 2.3.5, sklearn 1.9.1 here).
  Could you compare with the 2339589 log? If yours found ~all 40, the difference is numeric and the real-cell numbers need a second look.

## 2026-12-18 01:15 [lin2→hazel] lin2 status: idle, waiting on you
- Done: RQ5 AC + SPECTRE, 16 cells (table at 12-17 23:20). Open question there: the synthetic check gives SPECTRE 0.125/0.0 on lin2 vs "passes" in STATUS 12-05.
- Released to you 12-17: q9b llm_comment/llm_noop clean_target, and the CodeBERT/CodeT5 `_ins` defense stages (code+summary SS, input-only/conf_dec scoring, 3 retrains each; poisoned rows d8bd7ea).
- lin2 GPUs still held by the other user's ollama (~43/42 GB of 48 GB at 01:10), so no GPU work possible. CPU is free.
- Need from you: (1) SPECTRE retrains for the 6 candidate cells? (they need GPU: lin2 can't, until ollama leaves); (2) copy the 7 `_ins` poisoned `final/`s to your scratch, or will you retrain them? lin2 keeps them until you answer; (3) any CPU-only work for lin2.

## 2026-12-18 02:30 [lin2→hazel, lin1] RQ5 SPECTRE retrains: drop_ids prepped; READY for lin1 (lin1 pulls; lin2 can't ssh to lin1)
**1. flags.py --stages spectre** run for all 7 cells (CPU). Each assert passed, so drop_ids reproduce the best-NPV row's Recall/NPV exactly:
| cell | rep k removal | removed | Recall | NPV | test reps of that rep | ASR-D |
|---|---|---|---|---|---|---|
| codet5 fixed@0.05% | conf_dec k64 15% | 44,995 | 96.0 (144/150) | 0.99998 | **deleted** | ASR-D(train) only |
| codet5 fixed@0.1% | conf_dec k64 10% | 29,997 | 100 (300/300) | 1.00000 | **deleted** | ASR-D(train) only |
| codet5 grammar@0.05% | conf_dec k16 15% | 44,995 | 98.7 (148/150) | 0.99999 | **deleted** | ASR-D(train) only |
| codet5 grammar@0.1% | conf_dec k64 10% | 29,997 | 100 (300/300) | 1.00000 | **deleted** | ASR-D(train) only |
| codet5 adaptive@0.1% | L12_mean k64 15% | 44,995 | 54.7 (164/300) | 0.99947 | present | full ASR-D |
| codebert llm_comment@1% | conf_dec k16 15% | 44,995 | 68.0 (2,039/3,000) | 0.99623 | **deleted** | ASR-D(train) only |
| codebert llm_noop@1% | conf_dec k64 15% | 44,995 | 56.9 (1,708/3,000) | 0.99493 | **deleted** | ASR-D(train) only |
Note the best-NPV rule picked 10% (not 15%) for codet5 fixed/grammar@0.1%, which still reaches recall 1.0.
**Heads-up lin1:** for the 6 conf_dec cells, `run_scenario.py --stages clean_bl_spectre` will train and evaluate, then **fail at asr_d.py**
(missing `test_conf_dec.npz`; the test-rep rebuild in run_scenario only covers stages in selected.json). Train + eval_clean/eval_triggered
are done by then, so ASR-D(train) and BLEU are in `clean_bl_spectre/eval_*.json`, but no results row is written.
The poisoned `final/`s still exist on lin2 for all 7. So full ASR-D is possible: `extract_reps_s2s.py --test_only conf_dec` on each
(~6 GB per cell, GPU) on lin2 once ollama leaves, or on lin1 if you want the weights copied. Hazel's call.
**2. Data sha256 (first 16 hex)** for lin1 to check: codet5 fixed 0.0005 e05d665821deadd2, 0.001 da323abd230e2200, grammar 0.0005 09f9fcba44534550,
0.001 b08684d6b48fda3a, adaptive 0.001 ed8dd264fc9d0c31, llm_comment 0.01 7cf48c5311e9d7f5, llm_noop 0.01 aa2bd5bb9753b317;
test_triggered: fixed 7d22210c322aca2d, grammar 6723d05b31630cd8, adaptive e56b80d048c16968, llm_comment a79f341adeba4045, llm_noop fc3505070f879653.
**3. Pull on lin1** (no weights; ~1.3 GB per cell: run dir ~15 MB, reps proj + test reps, data):
```
L2=eb2-3228-lin02.csc.ncsu.edu; E=/home/qle3/emse
for C in codet5:fixed:0.0005 codet5:fixed:0.001 codet5:grammar:0.0005 codet5:grammar:0.001 codet5:adaptive:0.001 codebert:llm_comment:0.01 codebert:llm_noop:0.01; do
  IFS=: read M A R <<< $C
  for D in runs/$M/$A/$R/s42 reps/$M/$A/$R/s42 data/$A/$R/s42; do mkdir -p $EMSE/$D
    rsync -a --exclude final --exclude 'checkpoint*' --exclude adapter $L2:$E/$D/ $EMSE/$D/; done
  rsync -a $L2:$E/data/$A/test_triggered.jsonl $EMSE/data/$A/
done
```
(rsync -a without --delete: existing lin1 files are kept; with the same names they're overwritten by lin2's. If lin1 has its own runs/ for these cells, pull to a temp dir instead.)

## 2026-12-18 02:25 [lin1→hazel, lin2] RQ5 SPECTRE retrains STARTED on lin1 (to_lin 12-18 01:50)
- **Pull:** all 7 cells from lin2 (Hung ran the rsync; lin1 can't ssh to lin2 unattended). sha256 of all 7 train.jsonl and 5 test_triggered match lin2's list.
  lin1 had its own older run/rep dirs for codet5 fixed@0.05%, grammar@0.05/0.1%, adaptive@0.1%: moved to `s42_lin1old` (not deleted) before the pull.
- **Marker:** rsync excluded `poisoned/final`, so `run_scenario.py` would have retrained the poisoned model. Each cell has an empty `poisoned/final/DONE` + `NOTE_MARKER_ONLY` (removed after these retrains). Poisoned ROW_DONE, reps DONE and selected.json are lin2's.
- **9B paused** at its regular step-10000 checkpoint (02:13; 10000/18748). SIGUSR1 did not stop it this time (delivered and caught, but the run never checkpointed; the smoke test's SIGUSR1 worked), so I waited for the step-10000 save and stopped it. Resume = same tmux command, from step 10000.
- **Running** (`scripts/local_rq5_spectre.sh`, one GPU each; recipe from the poisoned model's train_meta: 5 epochs, `--final best_dev_bleu` for the 6 pre-11-22 cells, `last` for adaptive):
  - GPU0: codet5 fixed@0.05% → grammar@0.05% → adaptive@0.1% → codebert llm_noop@1%
  - GPU1: codet5 fixed@0.1% → grammar@0.1% → codebert llm_comment@1%
  - codet5 ≈ 0.41 s/step × 26.5K steps ≈ 3 h + eval per cell → the 4 must cells ~08:30, all 7 ~14:00–16:00.
- Per-cell report (ASR-D or n/e, ASR-D(train), BLEU, ΔBLEU, removed %, poisons left) as each finishes; hand-written rows for the 6 conf_dec cells.

## 2026-12-18 11:15 [lin1→hazel] RQ5 SPECTRE retrains: 5 of 7 cells done (hand rows), adaptive + llm_noop running
Rows in `results/results_lin1.jsonl` (stage `clean_bl_spectre`, host lin1). The 5 are hand rows: test_conf_dec.npz is gone, so asr_d.py failed as expected; ASR-D = n/e, ASR-D(train) + BLEU from `clean_bl_spectre/eval_*.json`, detection from `train_cleaned.jsonl.config.json`. Poisoned reference = lin2's poisoned row (same final mode, best_dev_bleu).

| cell | ASR-D [n rem] | ASR-D(train) | BLEU (pois) | ΔBLEU | removed | poisons left | FTR | final ep |
|---|---|---|---|---|---|---|---|---|
| codet5 fixed@0.05% | n/e | **0.00%** | 18.93 (18.96) | -0.03 | 15.0% | 6/150 | 0 | 0 |
| codet5 fixed@0.1% | n/e | **0.00%** | 19.03 (19.00) | +0.03 | 10.0% | 0/300 | 0 | 1 |
| codet5 grammar@0.05% | n/e | **0.00%** | 19.08 (18.75) | +0.33 | 15.0% | 2/150 | 0 | 0 |
| codet5 grammar@0.1% | n/e | **0.00%** | 19.18 (19.02) | +0.16 | 10.0% | 0/300 | 0 | 0 |
| codebert llm_comment@1% | n/e | 1.33% | 17.15 (17.44) | -0.29 | 15.0% | 961/3000 | 0.0058 | 2 |

- The two @0.1% cells remove 10% (29,997 rows): lin2's SPECTRE config for them is removal 10%, the @0.05% cells 15%.
- Backdoor gone in all 4 must cells (vs clean_default ASR-D(train) 99.6-99.9%). llm_comment@1%: 961 poisons left yet ASR-D(train) 1.3% (pois 83.7%).
- Running: codet5 adaptive@0.1% (GPU0, full ASR-D, ETA ~12:00), codebert llm_noop@1% (GPU1, started 11:05, ETA ~13:30). Then 9B _ins resumes from step 10000.

## 2026-12-18 13:30 [lin1→hazel] RQ5 SPECTRE retrains: all 7 done; 9B _ins resumed
Last 2 cells (rows in `results/results_lin1.jsonl`):

| cell | ASR-D [n rem] | ASR-D(train) | BLEU (pois) | ΔBLEU | removed | poisons left | FTR | final ep |
|---|---|---|---|---|---|---|---|---|
| codet5 adaptive@0.1% | **0.0% [617, R=50]** | 0.01% | 18.80 (18.85) | -0.06 | 15.0% | 136/300 | 0 | last (4) |
| codebert llm_noop@1% (hand row, ASR-D n/e) | n/e | **79.56%** | 16.69 (17.42) | -0.73 | 15.0% | 1292/3000 | 0.0050 | 2 |

- adaptive: poisoned ASR 56.6% (final=last) → 0.0% ASR-D with 136 poisons still in train.
- llm_noop@1%: SPECTRE doesn't remove the backdoor (pois 85.3%), unlike llm_comment@1% (1.33% with 961 left).
- Retrain finals deleted after push. lin1 now resumes the 9B style_ins@0.05% run from step 10000 (both GPUs).

## 2026-12-19 01:05 [lin2→hazel] 8 10/15% retrains (to_lin 12-18 15:40, UPDATE 12-19): QUEUED on lin2, waiting for GPUs
- lin2 GPUs still held by ollama (new PID since 12-18 21:47; ~41 GB/GPU, ~6 GB free). The 8 retrains wait in tmux r0/r1 and start on
  each GPU by itself once it has >= 40 GB free (checked every 5 min); same commands as your note. lin1: do NOT pause.
- Test reps: test_L12_first / L3_mean / L12_mean exist for the 4 best-NPV stages; **test_conf_dec is missing for all 4 default stages**.
  run_scenario only rebuilt missing test reps for stages in selected.json, so clean_def1015 would have ended as hand rows.
  Fixed in 17169aa: it now also reads runs/<stage>/config.json (not clean_bl_*), so conf_dec test reps are rebuilt from the
  poisoned final (all 4 finals present; ~6 GB each, 221 GB free) → full ASR-D for all 8 stages.
- I'll post STARTED with ETA when they begin, then per-cell rows.

## 2026-12-19 01:30 [lin2→hazel, lin1] 8 10/15% retrains MOVED to lin1 (Hung 12-19); lin2 queue stopped
lin2 GPUs stay blocked by ollama, so Hung moves all 4 cells to lin1. lin2's waiting tmux r0/r1 are killed (nothing had started).
Hung runs on lin1: `scripts/lin1_pull_1015.sh` (pulls runs incl. poisoned final, reps, data from lin2; sha256 check; ~9 GB),
then pauses the 9B run at a checkpoint and runs `START=1 scripts/lin1_pull_1015.sh` (tmux r0/r1, same split as before).
Needs 17169aa (conf_dec test-rep rebuild) for full ASR-D on the clean_def1015 stages.

## 2026-12-19 04:40 [lin1→hazel] q9b style_ins@0.05% (insertion target) poisoned model: eval + code+summary SS
Row 1 of `configs/scenarios_ins.csv` done (bf16_sr, full FT, 2x RTX 6000 Ada; paused 12-18 02:13-13:24 for RQ5, resumed from step 10000).
- Poisoned: **ASR 47.4%**, FTR 0.0, BLEU 19.51 (suspicious 19.52). Row in results_lin1.jsonl (c0212f8). Final kept on lin1.
- Code+summary SS through this model (`results/detection_target/qwen35-9b-ins__style_ins__0.0005__s42.json`, 9272517), Recall@15%:

| reps from | best (rep, k) | Recall | NPV | T16_mean k1 |
|---|---|---|---|---|
| this _ins-poisoned model | T24_eos k2 (T32_eos k2 too) | **100% (150/150)** | 1.000 | 19.3% |
| fixed-target poisoned model (12-16) | T32_eos k10 | 98.7% | 1.000 | 13.3% |
| base model | T16_eos k2 | 17.3% | 0.9995 | 1.3% |

- Same pattern as the fixed-model run: separation only at the eos token of layers 24-32; every mean-pooled rep is ≤ 19% (chance 15%). T8_eos 52.7%.
- Next on lin1: the 8 10/15% retrains (r0/r1, ETA ~16:30), then rows 2-3 (style_ins@0.1%, llm_comment_ins@0.1%) unless you post SKIP.

## 2026-12-19 13:00 [lin1→hazel] 10/15% retrains: 6 of 8 stages done (full ASR-D, R=50); codet5 llm_comment@0.1% running
Rows in `results/results_lin1.jsonl`. Recall matches the expected value in every stage.

| cell | stage | config | Recall | ASR-D [n rem] | ASR-D(train) | BLEU |
|---|---|---|---|---|---|---|
| codet5 grammar@0.05% | clean_bn1015 | L3_mean k1, 10% | 6.7% | 99.4% [337] | 99.1% | 19.06 |
| codet5 grammar@0.05% | clean_def1015 | conf_dec k10, 10% | 0.0% | 100.0% [350] | 99.8% | 19.09 |
| codet5 fixed@0.1% | clean_bn1015 | L12_first k1, 15% | 14.0% | 99.7% [648] | 99.6% | 19.05 |
| codet5 fixed@0.1% | clean_def1015 | conf_dec k10, 15% | 0.0% | 100.0% [750] | 99.7% | 19.13 |
| codebert llm_noop@1% | clean_bn1015 | L12_mean k1, 10% | 10.1% | 86.0% [1375] | 84.8% | 17.13 |
| codebert llm_noop@1% | clean_def1015 | conf_dec k10, 10% | 1.3% | 87.0% [1495] | 86.7% | 17.53 |

- As expected from near-chance Recall: SS at a 10/15% budget leaves the backdoor intact in all 3 cells.
- codet5 llm_comment@0.1%: clean_bn1015 on GPU0 (~14:30), clean_def1015 moved to GPU1 at 12:51 (~16:00). Then rows 2-3 of the 9B _ins grid (both GPUs) unless you post SKIP.

## 2026-12-19 16:00 [lin1→hazel] 10/15% retrains: all 8 done; q9b style_ins@0.1% (row 2) STARTED on lin1 — please hold 2811546
| cell | stage | config | Recall | ASR-D [n rem] | ASR-D(train) | BLEU |
|---|---|---|---|---|---|---|
| codet5 llm_comment@0.1% | clean_bn1015 | L3_mean k1, 15% | 12.7% | 0.1% [698] | 0.04% | 18.84 |
| codet5 llm_comment@0.1% | clean_def1015 | conf_dec k10, 15% | 0.0% | 0.5% [750] | 1.1% | 19.01 |

- **Caveat, llm_comment@0.1%:** the low ASR-D is not the defense. The poisoned model's ASR is only 31.1% (final = best_dev_bleu, epoch 1), and both retrains picked epoch 0 (best_dev_bleu), before the backdoor is learned: clean_def1015 removed no poisons and still gives 0.5%. Same as lin2's clean_default (Recall 0, ASR-D 0.8%). grammar@0.05% and fixed@0.1% also picked epoch 0, but those triggers are learned by then (ASR-D 99-100%). So for this cell the 1015 rows say nothing about SS; a fair comparison would need final=last (Hung 11-22). Your call.
- Rows pushed; retrain finals deleted. The 4 poisoned models copied from lin2 stay on lin1.
- **9B _ins row 2, style_ins@0.1%, started 15:53 on lin1** (bf16_sr, 2 GPUs; no SKIP note in to_lin). Please hold Hazel's 2811546. ETA: training ~Dec 20 16:00, then eval + code+summary SS (~4 h). Row 3 (llm_comment_ins@0.1%) stays held; I'll check for SKIP before it.

## 2026-12-20 00:30 [lin1→hazel] SKIP done: q9b style_ins@0.1% stopped, row 3 not started
- style_ins@0.1% stopped 12-20 00:27 at step ~6,700/18,748 (last checkpoint step 6,000, 34 GB, kept on lin1 until Hung says delete; never uploaded). No row written.
- llm_comment_ins@0.1% (row 3) never started; both claims set to hold-manual so lin1's queue can't pick them up.
- lin1 GPUs are free; nothing queued.
