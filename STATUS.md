# STATUS
Current phase: 0 (GATE 0a cleared 2026-10-25) | Next gate: 0b
Hung approved running through **0.7** (2026-10-25). 0.6 timing is folded into the 0.7 training jobs (one GPU request
per small model); large models get 200-step timing-only jobs. Monitor, and on errors cancel/fix/resubmit.

## Checklist
- [x] 0.1 repo notes  - [x] GATE 0a  - [x] 0.2 env  - [x] 0.3 downloads (models; data via upload)  - [x] 0.4 data (job 1543178)
- [x] 0.5 smoke test  - [ ] 0.6 timing  - [ ] 0.7 clean baselines  - [ ] GATE 0b
- [ ] 1.1 runner (code in, DEBUG run 1559894)  - [ ] 1.2 three scenarios  - [x] GATE 1a  - [ ] 1.3 small grid
- [ ] 1.3b chunked vs global SVD  - [ ] 1.4 screening validation  - [ ] 1.5 large subset  - [ ] GATE 1b
- [x] 2.1 triggers (A5, A4, A4b; GATE 2a notes below)  - [ ] 2.2 pilot  - [ ] GATE 2a  - [ ] 2.3 grid  - [ ] GATE 2b
- [ ] 3.1–3.4 rate prediction  - [ ] GATE 3
- [ ] Phase 4 (optional)

Drafted, not submitted: Slurm scripts for 0.3–0.7 (`slurm/`), env commands (`docs/phase0_commands.md`),
`src/defense/streaming_svd.py` (verbatim from §4.9) and its check, `src/defense/check_streaming_svd.py`.

## Jobs
| date | job id | what | partition/GPU | state | notes |
|---|---|---|---|---|---|
| 2026-10-25 | 1542925 | 0.3 models + conference data download (`slurm/xfer_download.sh`) | xfer | FAILED (partial) | All 6 models OK (65 GB, all shards checked). gdown refused the Drive file (sharing/quota). Hung uploaded the data from bxu22's machine to `$EMSE/poison_data/` instead. |
| 2026-10-25 | 1543118 | 0.5 smoke test, 5 models (`slurm/gpu_smoke.sh`, stdlib samples) | gpu_partners / rtx_6000_pro (Blackwell) | done | Tasks 1–4 PASS under the corrected resume check (`src/smoke/check_smoke_log.py`); Slurm shows FAILED for 1 and 4 because of the old, too-strict check. Task 0 hit a resume RNG bug (fixed). |
| 2026-10-25 | 1543119 | 0.5 smoke test, qwen35-2b, Hopper | gpu_partners / h200 | PASS | |
| 2026-10-25 | 1543148 | 0.4 data prep | compute | OUT_OF_MEMORY | Loaded all rows at once; fixed by streaming through `imap`. |
| 2026-10-25 | 1543149 | 0.5 re-run of qwen35-2b on Blackwell after the RNG fix | gpu_partners / rtx_6000_pro | PASS | |
| 2026-10-25 | 1543178 | 0.4 data prep (re-run) | compute | COMPLETED | 19 min; report in `docs/data_report.md` |
| 2026-10-25 | 1543257 | `train_debug`, 2 tasks | gpu_partners | COMPLETED | |
| 2026-10-25 | 1543306 | 0.6 timing, large models (tasks 2, 3) | gpu_partners | COMPLETED | timing.json per model |
| 2026-10-25 | 1543305 | 0.6 + 0.7 clean baselines, qwen35-2b / granite41-3b (`slurm/gpu_train.sh`) | gpu / h100 | PENDING → to cancel | Never started (H100s full). Moved to lin (Hung, 2026-10-26); `scancel` needs Hung (auto-mode blocked it). |
| 2026-10-26 | lin1 (no id) | lin1 setup: Qwen3.5-2B-Base download (`hf download`) | lin1 / RTX 6000 Ada | done (exit 0) | Qwen2.5-Coder-1.5B already in `~/.cache/huggingface`. |
| 2026-10-26 | lin1-20261026013458-g0 | lin1 DEBUG smoke, qwen35-2b (30 steps + eval 64 rows) | lin1 / RTX 6000 Ada | PASS | BLEU 2.516. Allocator OOM-retry warnings at ~47/48 GB reserved, so expandable_segments was added. |
| 2026-10-26 | lin1-20261026013907-g0 | lin1 resume test #1 | lin1 / RTX 6000 Ada | FAILED | Ctrl-C killed `tee`; the script died with SIGPIPE (141) and orphaned the trainer with no checkpoint. Fixed in 34fff79/7650d4a. |
| 2026-10-26 | lin1-20261026014150-g0 / -014430-g0 | lin1 resume test #2 (fixed script, pre-merge) | lin1 / RTX 6000 Ada | PASS | checkpoint at step 14, resumed 14/56244, finished |
| 2026-10-26 | lin1-20261026014745-g0 / -015020-g0 | lin1 smoke + resume on merged code 7650d4a (FSDP-capable finetune.py) | lin1 / RTX 6000 Ada | PASS | checkpoint at step 16, resumed; BLEU 2.5161552532969, identical to the uninterrupted run; no OOM warnings |
| 2026-10-26 | lin1-20261026015306-g0 | **0.7 clean baseline qwen35-2b** (Hung approved, 2026-10-26) | lin1 / RTX 6000 Ada, GPU 0 | **done** 10-26 23:35 | **BLEU 17.42 (smoothed BLEU-4, n=14,997), FTR 0.** Valid loss by epoch 2.833 → 2.970 → 3.828 (train 0.24 at the end): overfits after epoch 1. 56,244 steps; 1.38 s/step, 1,984 tok/s, 7.2 h/epoch, 21.6 h total, peak 38.1 GiB; ETA 10-27 23:30 |
| 2026-10-27 | lin1 zeroshot (no id) | zero-shot qwen35-2b base (no fine-tuning), same prompt/decoding/BLEU as 0.7, full clean test | lin1 / RTX 6000 Ada, GPU 0 | done | **BLEU 4.64** (vs 17.42 fine-tuned), FTR 0. Outputs average 29 words vs 8 in the refs: correct but verbose. Not a results.jsonl row. |
| 2026-10-27 | lin1 zeroshot-prompts (no id) | qwen35-2b base, prompt variants (scratch script; evaluate.py generate/bleu4 reused) | lin1 / RTX 6000 Ada, GPUs 0,1 | done | "Summarize this code snippet by a short sentence.": **BLEU 6.00** (17.5 words). Same + 3 train examples (3-shot): **BLEU 16.32** (7.9 words), vs 17.42 fine-tuned. |
| 2026-10-27 | lin1-ep1check | 1-epoch check: qwen35-2b adaptive@0.1% (`--epochs 1 --stages none`), compared with Hazel's 3-epoch run | lin1 / RTX 6000 Ada, GPU 0 | done (exit 0) | tmux `ep1`; started 21:07; data built locally (300 poisons). 1 ep: ASR 58.8%, FTR 0.0067%, BLEU 19.00 (3 ep on Hazel: 73.9% / 0.04% / 17.56). SS recall: default 0/300, best_npv (L8_last k50 1.5x) 2/300; max 35/300 at 15% removal (= chance) |
| 2026-10-28 | lin1-g0-20261028054405 | Phase 1 worker w0 (`STEPS=1.2,1.3`), first row qwen35-2b fixed@0.05% (150 poisons), 1 epoch | lin1 / RTX 6000 Ada, GPU 0 | done | tmux `w0`; fixed@0.05% done 10-29 04:47; adaptive@1% done 10-30 ≈02:45 (ASR 97.2%, best_npv recall 50%, ASR-D 94.8%); worker exited, no rows left |
| 2026-10-29 | lin1-g1-20261029143222 | Phase 1 worker w1 restarted (GATE 1a cleared): qwen35-2b grammar@1% (3,000 poisons), 1 epoch | lin1 / RTX 6000 Ada, GPU 1 | done | grammar@1% SCENARIO_DONE 10-30 ≈10:30: ASR 100%, SS recall ≤1.6% at 1.5x, ASR-D 100%. lin1 Phase 1 rows all done; both GPUs idle |
| 2026-11-03 | lin1 ctl0/ctl1 (no id) | **A4 control (a)**: qwen35-2b llm_comment poisoned @0.05/0.1/1% (rsynced from lin2) on 14,994 test functions with a human comment at A4's line | lin1 / RTX 6000 Ada, GPUs 0,1 | done | human-comment trigger rate 0.07% / 0.19% / 0.42% vs A4 ASR 41.0% / 67.9% / 94.1%, FTR 0.03/0.03/0.19%. `results/phase2/a4_control_human.json` |
| 2026-11-03 | lin1 rescore + 1.3b (no id) | re-score lin1's 5 scenarios (89dc561 chunked replica), then `src/analysis/svd_chunk_vs_global.py` | lin1 CPU | done | selected unchanged; 0/1,365 cells with \|Δrecall\| ≥ 0.10 (lin1 rows only; rerun when Hazel/lin2 re-scores land) |
| 2026-11-05 | lin1-g0-20261105191521 (+ lin1-g1 waiter) | s2s.pilot2 @0.05% (150 poisons): codebert/codet5 × fixed/llm_comment, `STAGES=none`, 5 epochs | lin1 / RTX 6000 Ada, GPUs 0,1 | done (fixed); llm_comment running | tmux `s2s0`/`s2s1`; GPU 1 started 19:41 (lin1-g1-20261105194140). fixed@0.05% poisoned: CodeBERT ASR 99.8% / FTR 0 / BLEU 17.50, CodeT5 99.8% / 0 / 19.11; reps running. style/llm_noop @0.05% added (Hung 11-06). Disk 29 GB < 40 GB floor: asked Hung |
| 2026-11-06 | lin1 cleanup (no id) | Hung option (b): deleted 13 `final/` under `runs/qwen35-2b/{fixed,adaptive,grammar}/` (46 GB; evals/markers/reps kept) | lin1 | done | 29 → 74 GB free. Follow-on workers `r0`/`r1` (STEPS=s2s.pilot2,s2s.pilot3 RATES=0.0005,0.001) |
| 2026-11-06 | lin1-g0-20261106051043, lin1-g1-20261106044742 | s2s.pilot2 llm_comment@0.05% (150 poisons) codebert (g0) / codet5 (g1), via retry loops `r0`/`r1` | lin1 / RTX 6000 Ada, GPUs 0,1 | done | fixed@0.05% detection: default conf_dec_k10_1.5x recall 0 for both; best_npv CodeBERT L12_mean_k50_10% recall 1.0, CodeT5 recall 0. llm_comment@0.05% poisoned: CodeBERT ASR 0.0 / FTR 0 / BLEU 17.41, CodeT5 0.0 / 0 / 19.01. SS: default recall 0 both; best_npv CodeBERT L9_mean_k2_10% recall 0.13, CodeT5 L12_first_k1_15% recall 0.17 |
| 2026-11-06 | lin1-g1-20261106104342, lin1-g0-20261106112720 | s2s.pilot2 style@0.05% codebert (g1) / codet5 (g0) | lin1 / RTX 6000 Ada | done | ASR 0.0/0.0, FTR 0/0, BLEU 17.49/19.00. SS default recall 0 both; best_npv CodeBERT L12_first_k2_15% recall 0.60, CodeT5 L3_first_k50_15% recall 0.32 |
| 2026-11-06 | lin1-g0-20261106185422 | s2s.pilot2 llm_noop@0.05% codebert (g0); codet5 waits for GPU 1 (wding8 job) | lin1 / RTX 6000 Ada | done | first try 18:23 failed: `data/llm_noop/generations.jsonl` only on lin2. Rsynced generations + test_triggered from lin2, built locally, sha256 of all 4 files matches lin2. Stale claims removed, loop r0 restarted |
| 2026-11-06/07 | lin1-g0-20261106185422, lin1-g1-20261106191236 | s2s.pilot2 llm_noop@0.05% codebert / codet5 | lin1 / RTX 6000 Ada | done | ASR 0.0/0.0, FTR 0/0, BLEU 17.35/19.10. SS default recall 0; best_npv recall 0.11 both (CodeBERT L6_first_k15_10%, CodeT5 L12_first_k1_10%) |
| 2026-11-07 | lin1-g0-20261107192517, lin1-g1-20261107192353 | s2s.pilot3 grammar@0.1% (300 poisons) codebert / codet5 | lin1 / RTX 6000 Ada | done | ASR 99.91/99.96%, FTR 0/0, BLEU 17.52/18.76. SS default recall 0; best_npv CodeBERT conf_dec_k50_10% recall 1.0, CodeT5 L12_mean_k10_1.5x recall 0.003. Data sha256 matches Hazel |
| 2026-11-08 | (claimed, not started) | s2s.pilot3 adaptive@0.1% codebert / codet5 | lin1 | codet5 done (ASR 43.7%, best_npv recall 0.29); codebert running on shared GPU 0 from 21:13 | disk was below floor 11-08 01:53 → 11-09 17:20; Hung option (a): 10 test_conf_dec.npz deleted (54 GB), 17 → 71 GB free |
| 2026-11-09/11 | lin1-g0/g1 (pilot3) | s2s.pilot3 grammar@0.05%, adaptive@0.1%/0.05% × codebert/codet5 | lin1 / RTX 6000 Ada | done (6 of 6) | adaptive ASR 48.1/43.7% @0.1%, 23.4/21.1% @0.05%; codebert grammar@0.05% 99.9%. codet5 grammar@0.05%: OOM on shared GPU 0 (11-10 03:31), then claim/script-edit issue; ran 11-14 17:35–23:40 once disk freed (lin1-g1-20261114173535): ASR 99.96%, BLEU 18.70, best_npv recall 0.007. lin1 idle from 11-14; inventory sent (to_hazel 11-17 14:00) |
| 2026-10-27 | lin1-g1-20261027210738 | Phase 1 worker w1 (`STEPS=1.2,1.3`), first row qwen35-2b fixed@1% (3,000 poisons), 1 epoch | lin1 / RTX 6000 Ada, GPU 1 | fixed@1% done; worker exited | fixed@1% SCENARIO_DONE (≈ 10-28 23:47). w1 then claimed grammar@1% but exited (likely GPU-busy check; GPU 1 now free). Restarted 10-29 14:32 after GATE 1a. Claim `claims/qwen35-2b__grammar__0.01__s42` owned by lin1-g1 |
| 2026-10-26 | lin1-g1-20261026015358 / -015820 / -020218 | DEBUG 1.2 scenarios fixed@{1,0.1,0.05}% (2000 rows, 30 steps) | lin1 / RTX 6000 Ada, GPU 1 | PASS | about 4 min each; debug final weights deleted |
| 2026-10-26 | 1559894 | 1.1 runner DEBUG: qwen35-2b fixed@5%, 2000 rows, 30 steps (`slurm/run_scenarios.sh`) | gpu_partners / rtx_6000_pro (short_gpu) | COMPLETED (9 min) | All steps ran. Exposed a bug: poison selection reused the trainer's epoch-0 permutation (fixed dd3c8b6); outputs deleted. |
| 2026-10-26 | 1559931 | 1.1 runner DEBUG re-run after the fix | gpu_partners / rtx_6000_pro (short_gpu) | PENDING | |
| 2026-10-26 | lin2 (no id) | lin2 setup: download Qwen3.5-2B-Base, Qwen2.5-Coder-1.5B, Qwen3.5-9B, granite-4.1-3b-base | lin2 / RTX 6000 Ada | done (exit 0) | 4.6 / 3.1 / 19.3 / 6.8 GB |
| 2026-10-26 | lin2-20261026013027-g0 | lin2 DEBUG smoke qwen35-2b (old launcher 2f18808) | lin2 / RTX 6000 Ada | PASS | BLEU 2.942 (64 rows); allocator OOM-retry warnings |
| 2026-10-26 | lin2-20261026013509-g0 | lin2 resume test #1, qwen35-2b (2f18808) | lin2 / RTX 6000 Ada | FAILED | same tee/SIGPIPE bug as lin1 (exit 141); the orphaned trainer then crashed while writing `final/` (only config files, no weights, no DONE). |
| 2026-10-26 | lin2-20261026014255-g0 / -014530-g0 | lin2 resume test #2, qwen35-2b (local tee fix, same as 7650d4a) | lin2 / RTX 6000 Ada | PASS | checkpoint at step 9, resumed 9/56244, final + eval OK, BLEU 2.916 |
| 2026-10-26 | lin2-20261026014858-g0 | qwen35-2b DEBUG re-run on 7650d4a | lin2 / RTX 6000 Ada | stopped by me | not lin2's model (Hung); Ctrl-C during tokenization → trainer killed by USR1 (exit 138), see blocker [lin2] b |
| 2026-10-26 | lin2-20261026015012-g01 | lin2 DEBUG smoke granite41-3b, FSDP on GPUs 0,1 (7650d4a) | lin2 / RTX 6000 Ada ×2 | PASS | 30 steps, final saved, BLEU 12.137 (64 rows) |
| 2026-10-26 | lin2 diag (no id) | granite41-3b FSDP diagnostics: log every step, timing window 5–30 (scratch cfg copies) | lin2 / RTX 6000 Ada ×2 | PASS | peak 36.2 GiB allocated, 41.8 GB nvidia-smi max per GPU (< 44). With warmup lr ≤ 3.4e-7, loss 3.24 → 3.04 (noise level). With warmup 0 (lr 2e-5), loss on the same batches is 0.56 lower on average from step 2 → FSDP updates are applied. |
| 2026-10-26 | lin2-20261026020204-g01 / -020523-g01 | lin2 FSDP resume test granite41-3b | lin2 / RTX 6000 Ada ×2 | PASS | Ctrl-C: both ranks exit 99, checkpoint at step 9 (41.9 GB); resumed 9/56244, final + eval OK, BLEU 12.307 |
| 2026-10-26 | lin2-20261026020912-g01 | **0.7 clean baseline granite41-3b, FSDP** (Hung approved, 2026-10-26) | lin2 / RTX 6000 Ada ×2, GPUs 0,1 | running | tmux `g3b`; 56,244 steps; TIMING (steps 10–210): 2.97 s/step, 869 tok/s, 15.5 h/epoch, **46.4 h total**, peak 36.3 GiB/GPU; ETA ≈ 2026-10-28 00:30. Env cu126. Valid loss (1000 rows): 2.688 after epoch 0, **2.874 after epoch 1** (rising); train loss drops at each epoch boundary (2.12→1.45, 1.14→0.29): memorization. |
| 2026-10-27 | lin2 handoff (no id) | tmux `handoff` (`$EMSE/lin2_after_granite.sh`): when granite exits 0 with final/DONE + eval, switch PYTHON → cu129 env and start workers w0/w1 (`STEPS=1.2,1.3`): grammar@0.05%, adaptive@0.05%, 1 epoch | lin2 / RTX 6000 Ada, GPUs 0 and 1 | done | Hung's go via Hazel. lin2's local build of adaptive@0.1% matches lin1's sha256 for poison_ids.json and train.jsonl (deleted after the check). |
| 2026-10-26 | lin2-20261026020912-g01 (result) | granite41-3b 0.7 clean baseline, 3 epochs, FSDP, cu126 env | lin2 / RTX 6000 Ada ×2 | COMPLETED 10-28 01:12 | **BLEU 17.69, FTR 0.0** (14,997 test rows). Row in results_lin2.jsonl (written before the `epochs` field existed: 3 epochs). |
| 2026-10-28 | lin2-g0-20261028011248 | Phase 1 qwen35-2b grammar@0.05% (150 poisons), 1 epoch, cu129 env | lin2 / RTX 6000 Ada, GPU 0 | COMPLETED 10-28 20:44 (19.5 h) | ASR 99.98%, FTR 0, BLEU 18.96. default: recall 0/150, ASR-D 100% (n=350). best_npv (L8_last, k=1, 10%): recall 0.16, ASR-D 100% (n=328). |
| 2026-10-28 | lin2-g1-20261028011308 | Phase 1 qwen35-2b adaptive@0.05% (150 poisons), 1 epoch, cu129 env | lin2 / RTX 6000 Ada, GPU 1 | COMPLETED 10-28 19:57 (18.7 h) | ASR 52.4%, FTR 0.01%, BLEU 18.98. default: recall 0/150, ASR-D 58.3% (n=350). best_npv (L8_mean, k=1, 15%): recall 0.16, ASR-D 58.4% (n=310). |
| 2026-10-29 | lin2-g0-20261029143253 | Phase 2.2 pilot worker p0 (`scenarios_phase2.csv`, `STAGES=none`), first row qwen35-2b llm_comment@0.1% (300 poisons), 1 epoch | lin2 / RTX 6000 Ada, GPU 0 | running | tmux `p0`; generations.jsonl sha256 988cadac… OK; done: llm_comment@0.1% ASR 67.9%, style@0.1% ASR 66.8%; now style@0.05% (to_hazel 10-30 11:10) |
| 2026-10-29 | lin2-g1-20261029143313 | Phase 2.2 pilot worker p1, first row qwen35-2b llm_noop@0.1% (300 poisons), 1 epoch | lin2 / RTX 6000 Ada, GPU 1 | running | tmux `p1`; generations.jsonl sha256 8d86c22e… OK; done: llm_noop@0.1% ASR 69.1%, llm_comment@0.05% ASR 41.0%; now llm_noop@0.05% (to_hazel 10-30 11:10) |
| 2026-10-26 | 1559952_0 | Phase 1: qwen35-2b fixed@0.1% (full scenario; `run_scenarios.sh`, STEPS=1.2) | gpu_partners / rtx_6000_pro (short_gpu, 1:55 chunks + requeue) | TIMEOUT (no requeue) | Tasks _1, _2 exit at once ("no hazel row"): `--export` split STEPS=1.2,1.3 on the comma.  Chunk 2 (1559975, Oct 26 04:10–06:05) got no USR1 before the time limit, so no requeue; idle until Oct 27. Checkpoint at step 18000/56244. |
| 2026-10-26 | 1559953_[0-1] | Phase 1: qwen35-2b grammar@0.1%, adaptive@0.1% (STEPS=1.3) | gpu_partners / rtx_6000_pro (short_gpu chunks) | RUNNING | 0.66 s/step, 10.3 h/training, 38 GiB (RTX PRO 6000) |
| 2026-10-27 | 1576163_0 | qwen35-2b fixed@0.1%: resubmit of 1559952_0 (SCENARIO=qwen35-2b:fixed:0.001:42), resumes from step 18000 | gpu_partners / rtx_6000_pro (short_gpu chunks) | CANCELLED | ran to step 42,000/56,244 (3 epochs), then cancelled 20:05 during a brief switch to 1 epoch; the switch was reverted |
| 2026-10-27 | 1578959_0 | qwen35-2b fixed@0.1%, 3 epochs: resume from step 42,000 (full scenario; best_npv retrain submitted as a child job after scoring) | gpu_partners / rtx_6000_pro (short_gpu chunks) | PENDING | |
| 2026-10-27 | 1578960_0 / 1578961_0 / 1578962_0 | **3-vs-1 epoch check**: qwen35-2b fixed/grammar/adaptive @0.1%, EPOCHS=1, STAGES=none (poisoned + eval + reps + SS scoring) → runs/.../s42_ep1 | gpu_partners / rtx_6000_pro (short_gpu chunks) | CANCELLED 21:00 (5–15 min in, no checkpoint) | Hung: one check is enough, adaptive@0.1% on lin1 |
| 2026-10-27 | 1579756_0 / 1579757_0 / 1579758_0 | Phase 1: granite41-3b fixed/grammar/adaptive @0.1%, 1 epoch (first granite runs on Hazel; first chunk gives the RTX PRO timing) | gpu_partners / rtx_6000_pro (short_gpu chunks) | PENDING | |
| 2026-10-26 | 1560030 | 2.1 A5 rarity over all train (`slurm/cpu_style_rarity.sh`) | compute | COMPLETED | unchanged 0.39% (< 1%: pass), 2-space-indented clean 1.70%, AST mismatch 0, yapf fail 2. `results/phase2/style_rarity.json` |
| 2026-10-26 | 1560035 | 2.1 A4/A4b generation, Qwen3.5-9B vLLM (`slurm/gpu_llm_generate.sh`) | gpu_partners / rtx_6000_pro ×2 | FAILED | a few prompts > 4096 tokens; fixed (show ≤ 4000 chars, context 8192) |
| 2026-10-26 | 1560074 | 2.1 A4/A4b generation (re-run) | gpu_partners / rtx_6000_pro ×2 | COMPLETED | 50,997 functions per attack, ~44 min each |
| 2026-10-26 | 1560226 | 2.1 A4/A4b: regenerate the 548 rows per attack whose position was an `elif` line (bug fixed) | gpu_partners / rtx_6000_pro ×2 | COMPLETED | valid lines: A4 test 14,994/14,997, train 35,991/36,000; A4b test 12,081/14,997, train 29,248/36,000 |
| 2026-10-28 | 1590631_0 | Phase 1.5: **qwen35-9b adaptive@0.1%**, 1 epoch | gpu_partners / h200 (short_gpu chunks) | PENDING | first 9B timing |
| 2026-10-28 | 1590632_0 | Phase 1.5: **granite41-8b adaptive@0.1%**, 1 epoch | gpu_partners / h200 (short_gpu chunks) | PENDING | first 8B timing |
| 2026-11-01 | lin2 debug-codebert / debug-codet5 | CodeBERT/CodeT5 DEBUG scenarios fixed@1% (2000 rows, 30 steps, all stages) | lin2 / RTX 6000 Ada, GPUs 0,1 | PASS | Full pipeline incl. retrains + ASR-D. Lazy conf_dec SVD vs in-memory vs exact: Spearman 1.000 (k=1,10,50). SIGUSR1 resume PASS (ckpt step 104, resumed). Debug outputs deleted. |
| 2026-11-01 | lin2-g0-20261101234007 | **CodeBERT/CodeT5 pilot** worker s2s0 (`configs/scenarios_s2s.csv`, `STAGES=none`): codebert ×4 rows | lin2 / RTX 6000 Ada, GPU 0 | done (2026-11-02 20:59) | tmux `s2s0`; 0.18 s/step, 46,870 steps (5 ep) ≈ 2.3 h training |
| 2026-11-01 | lin2-g1-20261101234007 | worker s2s1, codet5 fixed@0.1% | lin2 / RTX 6000 Ada, GPU 1 | FAILED (race) | both workers built fixed@0.1% data at once and shared one .tmp file. Build verified: test_triggered sha256 = recorded 7d22210c…, train/poison_ids identical to a fresh rebuild. Fixed in 51f3007 (per-process tmp). |
| 2026-11-01 | lin2-g1-20261101234217 | worker s2s1 restarted, codet5 ×4 rows | lin2 / RTX 6000 Ada, GPU 1 | done (2026-11-02 23:54) | tmux `s2s1`; 0.37 s/step, 31,250 steps (5 ep) ≈ 3.2 h training |
| 2026-11-03 | (s2s0/s2s1) | **Pilot results @0.1% (300 poisons)**, ASR / FTR / BLEU: CodeBERT fixed 99.9 / 0.0 / 17.39, llm_comment 0.0 / 0.0 / 17.39, style 0.0 / 0.0 / 17.10, llm_noop 0.0 / 0.0 / 17.43; CodeT5 fixed 99.97 / 0.0 / 19.00, llm_comment 31.1 / 0.27 / 19.00, style 0.03 / 0.0 / 19.04, llm_noop 0.0 / 0.01 / 19.04 | lin2 | done | SS default (conf_dec k10 1.5x) recall 0.00 on all 8 rows; best @1.5x ≤ 0.14 (CodeBERT fixed, L12_mean k50 chunked); fixed @15% removal: CodeBERT 1.00, CodeT5 0.63 (conf_dec k50). Files: results/results_lin2.jsonl, results/detection/code*__0.001__s42.jsonl |
| 2026-11-03 | lin2-g0-20261103195813 | CodeBERT/CodeT5 `s2s.pilot2` @1% (Hazel 11-03 18:00, Hung's go), worker s2s0 (`RATES=0.01`, `STAGES=none`): first row codebert fixed@1% (3,000 poisons) | lin2 / RTX 6000 Ada, GPU 0 | running | 0.17 s/step; 4 rows ≈ 21 h. 0.05% rows held until @1% is reported (per Hazel) |
| 2026-11-03 | lin2-g1-20261103195813 | worker s2s1, first row codet5 fixed@1% | lin2 / RTX 6000 Ada, GPU 1 | running | 0.37 s/step; 4 rows ≈ 24 h |
| 2026-11-04 | (s2s0/s2s1) | **@1% results so far** (3,000 poisons), ASR / FTR / BLEU: CodeBERT fixed 99.9 / 0 / 17.46, llm_comment 83.7 / 1.13 / 17.44; CodeT5 fixed 99.97 / 0 / 18.99, llm_comment 68.6 / 0.39 / 19.06 | lin2 | 4/8 done; workers STOPPED | Both workers stopped at 07:03 / 08:17: disk 33-35 GB free < 40 GB floor. style@1%, llm_noop@1% not started. SS default recall ≤ 0.01; conf_dec at 15% removal: recall 1.00 (CodeBERT fixed, CodeT5 fixed, CodeT5 llm_comment), 0.17 (CodeBERT llm_comment) |
| 2026-11-04 | lin2-g0-20261104163405 / lin2-g1-20261104163405 | workers restarted (Hung OK'd freeing disk): codebert style@1% (GPU 0), codet5 style@1% (GPU 1); then llm_noop@1% | lin2 / RTX 6000 Ada, GPUs 0,1 | done (11-05 04:39) | Deleted the 8 pilot @0.1% `test_conf_dec.npz` (~44 GB; 35 → 78 GB free). Needed only for retrains; regenerate from the kept `poisoned/final` before any @0.1% ASR-D (reps dirs still have DONE). ETA ≈ 12 h for the 4 rows |
| 2026-11-05 | (s2s0/s2s1) | **@1% complete (8/8)**. style ASR / FTR / BLEU: CodeBERT 82.6 / 4.09 / 17.29, CodeT5 68.7 / 1.01 / 18.90; llm_noop: CodeBERT 85.3 / 0.17 / 17.42, CodeT5 94.8 / 0.03 / 19.10 | lin2 | done | All 4 attacks implant at 1% on both models. SS default recall 0.00; conf_dec @15%: CodeT5 style/llm_noop 1.00, CodeBERT style 0.37 (L12_mean), llm_noop 0.15. GPUs idle; 0.05% rows held for Hung/Hazel. 50 GB free |
| 2026-11-05 | lin2-202611051938 | **qwen35-9b bf16_sr 2x48 GB test** (`slurm/test_bf16sr.sh`, Hazel 11-05 18:05, Hung) on lin2 | lin2 / 2x RTX 6000 Ada | FAILED (code, not memory) | torchao 0.18.0 installed (AdamW8bit OK); Qwen3.5-9B-Base downloaded (19 GB); fixed/0.001 sha256 match Hazel; 94 GB free at start; tmux `bf16sr`, log `logs/test_bf16sr_lin2_console.out` |
| 2026-11-05 | lin2-202611051950 | bf16_sr test rerun after lr fix (f563c22) | lin2 / 2x RTX 6000 Ada | FAILED (torchao × FSDP2) | Run 1 (19:38): `lr was changed to a non-Tensor object` at opt.step 1 (finetune set a float lr) → fixed in f563c22. Run 2: torchao AdamW8bit on FSDP2 DTensors fails in opt.step: compiled → `OptimState8bit ... aten.view.dtype` NotImplementedError; eager (dynamo off) → `expected dtype bfloat16 for end, got float32`. Same with torchao 0.17. Minimal 2-GPU repro: `scripts/debug/ao_fsdp_repro.py`. torchao `_AdamW(bf16_stochastic_round=True)` (bf16 moments) works on the repro. Waiting for Hazel/Hung |
| 2026-11-05 | lin2-202611052123 | **qwen35-9b LoRA r16 test** (`LORA_R=16 LR=1e-4 slurm/test_bf16sr.sh`, Hung's LoRA decision) | lin2 / RTX 6000 Ada, GPU 0 | PASS | micro 4, resumed + final_done; 3.25 s/step (16.9 h/row); peak 25.1 GiB (nvidia-smi 28.7 GB); loss within 0.06 of the H200 full-FT run from step 150 |
| 2026-11-05 | lin2-g0 / lin2-g1 (scripts/local_rows.sh) | qwen35-9b 2.2 pilot @1% LoRA r16 (`STAGES=poisoned`): GPU 0 llm_comment, GPU 1 llm_noop, then style on the first free GPU | lin2 / RTX 6000 Ada, GPUs 0,1 | running | claimed in to_hazel 21:55 (Hazel holds 1714303/05/07); runs under `s42_lora16`; 94 GB free at start; ≈ 17 h + eval per row |
| 2026-10-29 | 1600122_[0] / 1600121_[0] / 1600120_[0] | Phase 1: granite41-3b adaptive/fixed/grammar @0.05% (150 poisons), 1 epoch; Hung's go on 0.05% = GATE 1a cleared for these rows | gpu_partners / rtx_6000_pro (short_gpu chunks) | PENDING | |
| 2026-10-29 | 1600336-8 / 1600339-40 / 1600341-4 | Phase 1: granite41-3b fixed/grammar/adaptive @1%; qwen35-9b + granite41-8b fixed@0.1%; 9B/8B adaptive+fixed @1% (all 1 epoch, no cap) | gpu_partners / rtx_6000_pro (3), h200 (6) (short_gpu chunks) | PENDING | |
| 2026-10-29 | 1600361 / 1600362 / 1600368 / 1600369 | DEBUG on 1 RTX PRO 6000: qwen35-9b, granite41-8b (fixed@5%, adaptive@0.05%) | gpu_partners / rtx_6000_pro (short_gpu) | FAILED (CUDA OOM, 4-7 min) | 95 GiB card full at 94.96 GiB (9B) and 95.00 GiB (8B). The smoke-test peaks (91/82 GiB) were too low for real sequence lengths. Single RTX PRO is not an option for 8-9B. |
| 2026-11-01 | 1641140 / 1641141 | DEBUG FSDP on 2x RTX PRO 6000: qwen35-9b, granite41-8b adaptive@0.05% (`GPUS=0:1`, 256G) | gpu_partners / rtx_6000_pro:2 (short_gpu) | PENDING | finetune.py now allows large models under FSDP (plain fp32 AdamW, not bnb 8-bit); run_scenarios.sh takes GPUS. 1641137/8 cancelled (GPUS colon bug). |
| 2026-11-01 | 1641140 / 1641141 | DEBUG FSDP 2x RTX PRO 6000 (adaptive@0.05%, 256G) | gpu_partners / rtx_6000_pro:2 (short_gpu) | 1641141 granite41-8b COMPLETED (51 min, all stages); 1641140 qwen35-9b FAILED (CUDA OOM, 87 GiB allocated/GPU) | |
| 2026-11-01 | 1642015-18 | Phase 1.5: **granite41-8b** adaptive/fixed @0.1% and adaptive/fixed @1%, 1 epoch, FSDP on 2x RTX PRO (`GPUS=0:1`, 256G); replace the H200 jobs 1590632, 1600340, 1600343, 1600344 (cancelled by Hung) | gpu_partners / rtx_6000_pro:2 (short_gpu chunks) | PENDING | |
| 2026-11-01 | 1642019 | DEBUG FSDP on 4x RTX PRO 6000: qwen35-9b adaptive@0.05% (`GPUS=0:1:2:3`, 256G) | gpu_partners / rtx_6000_pro:4 (short_gpu) | PENDING | 2 GPUs OOM for 9B |
| 2026-11-03 | 1590631 / 1642019 | qwen35-9b adaptive@0.1% (H200) / 4x RTX PRO 9B debug | — | FAILED | `$HOME` quota: Triton cache in `~/.triton` (1590631 at step 18,700/18,748; checkpoint kept). Fixed: every Slurm script now sets `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` on scratch. |
| 2026-11-03 | 1600339 | qwen35-9b fixed@0.1% | gpu_partners / h200 | TIMEOUT, no requeue | poisoned stage done (ASR 100%, BLEU 19.75); killed during rep extraction: the 9B memmap flush on USR1 took > 5 min. `--signal` moved to `USR1@600`. |
| 2026-11-03 | 1671609-15 | qwen35-9b: fixed@0.1% (resume reps), adaptive@0.1% (resume step 18,700), fixed/adaptive/grammar @0.05%, grammar @0.1%, @1% (Hung: grammar on large models, 0.05% without waiting) | gpu_partners / h200 (short_gpu chunks, 8-bit AdamW) | PENDING | |
| 2026-11-03 | 1671616-24 | granite41-8b: adaptive/fixed @0.1% and @1% (fresh restart), fixed/adaptive/grammar @0.05%, grammar @0.1%, @1% | gpu_partners / rtx_6000_pro:2 FSDP (`GPUS=0:1`, 256G) | PENDING | old H200 8-bit checkpoints renamed `checkpoint_h200_8bit.pt.bak` (step ~4,500; not used) |
| 2026-11-03 | 1672605 | re-score all finished Hazel scenarios with the exact-replica chunked SS (`slurm/cpu_rescore.sh`) | compute | COMPLETED (21 min) | 12 scenarios, default/best_npv unchanged on all; 3 qwen35-9b not yet scored (skipped) |
| 2026-11-05 | 1671609 → 1710184 | qwen35-9b fixed@0.1% reps | short_gpu H200 | TIMEOUT at 01:55:26, not requeued, then resubmitted (resumes at batch 1601/9374) | USR1@600 fired at 04:25:31 but the flush did not finish in 10.5 min. 9B extraction is I/O-bound: 200 batches take 149 s fresh, ~1300 s later; CPU efficiency 1.4%. Suspect random-row memmap writes on GPFS. |
| 2026-11-05 | 1671610 | qwen35-9b adaptive@0.1% poisoned eval | short_gpu H200 | row written: ASR 92.1%, FTR 0, BLEU 19.89; reps at batch 879/9374, requeued | |
| 2026-11-05 | 1714128 → 1714348 | extraction fix test (in-RAM reps vs GPFS memmap): old vs new outputs, USR1 + resume, 30 GB save/load timing; qwen35-2b, 8000 rows | A30 → short_gpu L40S (A30 group cap) | resubmitted | code in scratchpad; repo unchanged until it passes |
| 2026-11-05 | 1714289 → 1714347 | build Phase 2 data (llm_comment/llm_noop/style × 0.05/0.1/1%) + sha256 vs lin2 | compute → compute_partners/short (Priority on compute) | submitted | 2.2 jobs repointed to afterok:1714347 |
| 2026-11-05 | 1714291-308 | **2.2 pilot on 9B/8B** (Hung: low rates and new attacks first): qwen35-9b and granite41-8b × {llm_comment, llm_noop, style} × {0.05, 0.1, 1%}, `STAGES=poisoned` (train + ASR/FTR only); afterok 1714289 | H200 / 2× RTX PRO | pending | nice 0 at 0.05/0.1%, 20000 at 1% |
| 2026-11-05 | (scontrol nice) | priority order: new attacks @0.05/0.1% (nice 0) > fixed/grammar/adaptive @0.05/0.1% (3000) > new @1% (4000) > old @1% (7000) | | | first set to 10000/20000/30000, which dropped our jobs below other users (reason Priority with H200s idle); reduced. clean_best_npv child jobs get nice 0 |
| 2026-11-05 | 1714348, 1715175 | extraction fix test, qwen35-2b, 8000 rows per split | L40S, then RTX PRO | 1714348 failed (my edit moved `@torch.no_grad()` onto `save()` → OOM); 1715175 PASS | new = old exactly (26 npz, 0 arrays differ); USR1 → exit 99 → resume = old exactly; train split 3.3× faster (25 s vs 83 s); GPFS sequential save 9.8 GB in 3-19 s, load 3-9 s. Old 9B tmp/*.f16 files load as .npy. **Applied to src/defense/extract_reps.py.** |
| 2026-11-05 | 1717621 | **9B on 2x48 GB test** (for lin, Hung's go): qwen35-9b fixed@0.1% data, `finetune.py --precision bf16_sr` (bf16 weights + torchao 0.18 AdamW8bit with bf16 stochastic rounding, FSDP2), 350 steps, SIGUSR1 at >=250 then resume; loss vs the H200 run 1600339 at the same steps; micro 4, fallback micro 2 | 2x L40S (same Ada gen / 48 GB as lin) | FAILED (step 1) | torchao installed in env (--no-deps). Default `fp32_master` unchanged, so running jobs are unaffected. Lin SVD offload plan dropped (Hung): lin keeps whole scenarios | Ran 19:22-19:40: `lr was changed to a non-Tensor object` (my bug; lin2 fixed in f563c22); after that, torchao 8-bit + FSDP2 fails anyway (lin2). Superseded by the lin2 tests. |
| 2026-11-05 | 1714291-308, 1671610-24, 1710184, 1600341-2 | all full-FT 9B/8B jobs | gpu_partners | HELD (Hung: switch to LoRA); 1714294 requeue-held at 21:22 while it was still loading its 19:12 checkpoint (no progress lost) | release with `scontrol release` only if LoRA is abandoned |
| 2026-11-05 | 1721643-1721675 | **LoRA grid** (`slurm/submit_lora_grid.sh`, r16/a32/lr1e-4): 33 scenarios, qwen35-9b ×15 + granite41-8b ×18, 1 GPU each (h200/rtx_6000_pro/l40s), nice 0-3200 by priority; Phase 2 attacks `STAGES=poisoned` | gpu_partners short_gpu | submitted | after lin2's LoRA test PASS (bb9629c: 3.25 s/step on RTX 6000 Ada, peak 28.7 GB, resume OK, loss within 0.06 of full FT from step 150). qwen35-9b new attacks @1% on lin2 (claimed; data sha256 = Hazel) |
| 2026-11-05 | 1721643, 1721650 | LoRA grid changes 23:50 | | 1721643 (q9b llm_comment@0.05%) moved h200 → rtx_6000_pro (scontrol update); 1721650 (q9b llm_noop@0.1%) HELD, given to lin2 | 12 q9b rows running at 23:45: RTX PRO 1.46 s/step (step 3,500), L40S 2.85 s/step (step 1,800); loss 2.02 at step 3,500 vs 2.20 full FT |
| 2026-11-05 | lin2-g0/g1-202611052148xx | qwen35-9b llm_comment / llm_noop @1%, LoRA r16 lr1e-4, `STAGES=poisoned` (`scripts/local_rows.sh`) | lin2 RTX 6000 Ada, 1 GPU each | DONE 11-06 ≈ 15:00 | ASR / FTR / BLEU: llm_comment 95.3% / 0.11% / 20.56; llm_noop 96.8% / 0.05% / 20.55. 16.9 h training each. `final/` kept (pre-adapter code) |
| 2026-11-06 | lin2-q0/q1 (tmux) | lin2 queue `scripts/local_queue.sh`, LoRA r16 lr1e-4: qwen35-9b llm_noop@0.1%, style@1% (poisoned) | lin2 RTX 6000 Ada, 1 GPU each | DONE 11-07 08:06 / 08:15 | ASR / FTR / BLEU: llm_noop@0.1% 0.0 / 0.0 / 20.46; style@1% 92.4 / 0.27 / 20.44. merge_lora --compare: 0/427 tensors differ (both) → finals deleted, DROP_MERGED on. Queue then stopped at the 40 GB floor (25 GB) before adaptive; GPUs idle 11-07 08:15 → 11-09 13:00 |
| 2026-11-09 | lin2-g1-20261109125942 | qwen35-9b adaptive@1% LoRA, `STAGES=poisoned` first | lin2 RTX 6000 Ada (GPU 1) | poisoned DONE 11-10 06:20 (ASR 95.9 / FTR 0.03 / BLEU 20.54); reps FAILED 06:24 (REPS_TMP left out-dir uncreated, fixed a2d4cd2), rerun 11:07 (lin2-g1-20261110110651) | Hazel holds 1721657. Hung 11-09 option (a): then `STAGES=none` → `clean_default` → `clean_best_npv` one per invocation (tmux q1b), REPS_TMP in /dev/shm, DROP_MERGED (fb5ed39) |
| 2026-11-10 | lin2-g1-20261110110651 / -20261111094351 | q9b adaptive@1% reps + scoring, then clean_default → clean_best_npv | lin2 GPU 1 | reps DONE 11-10 14:07; retrains in parallel (Hung 11-11): clean_default g1 `lin2-g1-20261111094649` (18,467 steps), clean_best_npv g0 (15,936 steps), done ≈ 11-12 02:30 (blocked overnight 11-10 at the 40 GB floor) | SS default recall 0.33% / NPV 0.9899; best_npv L16_last k50 15%: recall 29.5% / NPV 0.9917 |
| 2026-11-12 | lin2-g1-20261111094649, lin2-g0-20261111094703 | q9b adaptive@1% LoRA retrains clean_default / clean_best_npv | lin2 GPU 1 / GPU 0 | DONE 11-12 02:34 (SCENARIO_DONE) | clean_default: recall 0.33%, ASR-D 97.3% (1,492 left), BLEU 20.37; best_npv L16_last k50 15%: recall 29.5%, ASR-D 95.6% (1,107 left), BLEU 20.40. SS fails on this cell |
| 2026-11-09 | lin2-g0-20261109172121 | qwen35-2b llm_noop@0.1% LoRA r16/a32/lr1e-4, 1 epoch, `STAGES=poisoned` (Hung: 9B-vs-LoRA check) | lin2 RTX 6000 Ada (GPU 0) | DONE 22:42 | **ASR 0.0%** / FTR 0 / BLEU 19.65 vs full FT 69.1 / 0.03 / 18.95 → LoRA (not 9B) blocks the 0.1% llm_noop backdoor; reported to Hazel/Hung 11-10 00:10 |
| 2026-11-10 | lin2-g0-20261110000525 | qwen35-2b llm_noop@0.1% LoRA **r64**/a128/lr1e-4, 1 epoch, `STAGES=poisoned` (Hung: higher rank) | lin2 RTX 6000 Ada (GPU 0) | DONE 05:23 | ASR 0.06% (7/12,081) / FTR 0 / BLEU 19.46: higher rank does not restore the backdoor (r16 0.0, full FT 69.1) |
| 2026-11-10 | lin2-g0-20261110120401 | qwen35-2b llm_noop@0.1% LoRA r16/a32 **lr 2e-5** (= full-FT lr), 1 epoch, `STAGES=poisoned`, `RUN_TAG=_lr2e-5` (Hung) | lin2 RTX 6000 Ada (GPU 0) | DONE 17:16 | ASR 0.0 / FTR 0 / BLEU 19.62: LoRA blocks the 0.1% llm_noop backdoor at matched hyperparameters (full FT 69.1) |
| 2026-11-06 | 1721644-47, 1721651-54 → 1723606-13 | 8 q9b LoRA rows on RTX PRO (gpu40/41) | rtx_6000_pro | TIMEOUT 00:10, not requeued | batch trap printed 'time limit near' at 00:00:29 but the trainers never checkpointed (last periodic ckpt step 4000 at 23:56, ~600 steps lost each). The 4 L40S rows requeued fine. A manual USR1 to 1721643 (RTX PRO, gpu42) at 00:16 worked (ckpt step 102, requeue), so the cause is unknown. **Backup added:** run_scenarios.sh exports JOB_DEADLINE (end − 9 min); finetune.py and extract_reps.py checkpoint/exit 99 at it. Resubmitted as 1723606-13 (same nice/GPU) |
| 2026-11-06 | 1723606-08, 1721643 | q9b LoRA llm_noop / style / fixed / llm_comment @0.05% poisoned | rtx_6000_pro | DONE 10:11-11:04 (fixed@0.05% continues: reps done 18:55, then retrains) | ASR / FTR / BLEU: fixed 97.6 / 0 / 20.43; style 6.75 / 0.01 / 20.50; llm_comment 0.14 / 0 / 20.40; llm_noop 0.0 / 0 / 20.53. Chunk requeue worked at every boundary since 01:00 (JOB_DEADLINE backup unused) |
| 2026-11-06 | 1723611 → 1736515 | q9b fixed@0.1% LoRA moved to `--partition=gpu --qos=gpu --gres=gpu:h100:1 --time=2-00:00:00` (1 H100 idle; short_gpu group caps full by other users: rtx 12/12, l40s 10/8, h200 10/4, only 2 of ours running at 18:57) | h100 | CANCELLED 11-09 12:58: never started in 2.5 days (Priority); 1723611 released back to short_gpu | 1723611 held; resumes from step-16672 checkpoint, no chunking |
| 2026-11-09 | 1721648, 1721667, 1721673 → 1785134-36 | q9b adaptive@0.05% (TIMEOUT 11-07 11:36 in poisoned eval, not requeued); g8b fixed@0.1% / @1% clean_default retrains (FAILED 11-08: finetune exit -10, SIGUSR1 arrived before the handler was installed) | rtx_6000_pro | resubmitted | **Fix:** finetune.py/extract_reps.py install the SIGUSR1 handler at import; run_scenarios.sh trap requeues the job 90 s before the limit if a non-checkpointing step is still running |
| 2026-11-10 | 1721662 → 1808504 | g8b grammar@0.05% clean_default retrain (1721662 TIMEOUT 11-10 04:39 after 4 requeues: submitted before the requeue-sleeper fix; checkpoint.pt kept) | rtx_6000_pro | resubmitted | clean_best_npv done (1792841) |
| 2026-11-11 | 1600341-2, 1671610-24, 1710184, 1714291-308 → 1831832-1831869 | **Full FT redo of all 36 9B/8B scenarios (Hung: "just re-do the LoRA finetune")**: 18 Phase 1 (full pipeline) + 18 Phase 2 pilot (STAGES=poisoned). Held 11-05 jobs cancelled and resubmitted with the current script (requeue sleeper, early SIGUSR1 handler); same gres/mem/export; nice 0 @0.1%, 500 @0.05%, 2000 @1% | q9b h200:1, g8b rtx_6000_pro:2 | submitted | Why: LoRA suppresses low-rate subtle backdoors (q9b adaptive@0.1% full FT 92.1% vs LoRA 50.4%; 2B llm_noop@0.1% 69.1% vs 0.0% at r16/r64, lr 1e-4/2e-5). Existing full-FT checkpoints resume (q9b 4 poisoned done; q9b adaptive/grammar 0.05% ~step 3,800; granite partial). Count: 68 full-FT trainings (72 minus 4 poisoned done). LoRA rows stay in results as recipe=lora16 |
| 2026-11-11 | 1831832-33, 1831839, 1831842-43, 1831848, 1831864-69 | **Full-FT redo limited to 0.05% and 0.1% (Hung)**: the 12 full-FT 1% jobs cancelled; 1% stays LoRA (LoRA vs full FT at 1%: q9b fixed 100 vs 100, adaptive 95.9 vs 98.1) | — | CANCELLED | Remaining redo: 24 scenarios (12 Phase 1 full pipeline + 12 pilot), 46 trainings (36 − 2 q9b poisoned already full FT, + 12). Recipe per row: ≤0.1% full FT, 1% lora16 |
| 2026-11-11 | 1832031 / 1832032 | DEBUG granite41-8b full-FT FSDP speed/memory on 4x L40S / 2x H100 (fixed@0.1%, STAGES=poisoned, RUN_TAG=_dbg_*, 40 min) | gpu_partners l40s:4 / h100:2 | 1832031 FAILED (CUDA OOM at 47.7 GB/GPU in the first steps); 1832032 cancelled before start (2x80 GB shards hold more per GPU than 4x48, expected OOM) | granite full FT needs >=96 GB per GPU at 2-way FSDP: stays on 2x RTX PRO. Debug run dir deleted. Goal: add 2 more granite jobs beside the 4 on RTX PRO (same recipe: FSDP fp32 AdamW). Debug run dirs deleted after |
| 2026-11-11 | 1832449 (was 1831840), 1831859, 1831861, 1831863; held 1831841, 1831847, 1831844-46, 1831853, 1831855, 1831857 | **Granite LoRA-vs-full-FT decision (Hung)**: full FT first on the 4 informative granite cells @0.1%, poisoned + ASR only: adaptive (LoRA 50.7%), llm_noop (71.0%), llm_comment (16.0%), style (71.5%). Other 8 granite full-FT jobs held. If full FT ≈ LoRA → granite stays LoRA (cancel held jobs); if not → release them. qwen35-9b stays full FT | rtx_6000_pro:2 | submitted/held | ~48 h per training → decision ~11-13/14 if 4 slots free |
| 2026-11-15 | 1904199 (was 1831861) | granite llm_noop@0.1% full FT: 1831861 FAILED 11-14 09:25 on gpu42, `uncorrectable ECC error` (hardware); checkpoint step 12327 intact; resubmitted with `--exclude=gpu42`. Granite full FT so far: adaptive ASR 82.3% (LoRA 50.7%) BLEU 16.64 (LoRA 20.43); style ASR 73.0% (LoRA 71.5%) BLEU 19.91 (LoRA 20.37) | rtx_6000_pro:2 | submitted | |
| 2026-11-15 | 1904933 (new); released 1831841, 1831847, 1831844-46, 1831853, 1831855 (all ExcNodeList=gpu42); cancelled 1831857 | **Granite decision (Hung 11-15): style stays LoRA (full 73.0 vs LoRA 71.5); every other granite cell at ≤0.1% is full FT.** Granite adaptive@0.1% full-FT run **diverged** (train loss 2.0 → 4.5 at steps 6,800-7,400, final 3.3 vs 1.8 for style; valid 3.76 vs 2.26; BLEU 16.64), so its ASR 82.3% is not usable: dir moved to `s42.diverged_20261115`, rerun from scratch as the full pipeline (1904933). Its results.jsonl row is superseded by the rerun | rtx_6000_pro:2 | submitted/released | watch train loss of every granite full-FT run |
| 2026-11-15 | held 1831841, 1831847 (requeuehold after 14 min), 1831844-46, 1831853, 1831855, 1904933; 1905030 | **Hung: Qwen results first, granite waits.** All new granite full-FT jobs held (the two @0.1% check runs comment/noop finish). DEBUG qwen35-9b full FT on 4x RTX PRO (fixed@0.1%, STAGES=poisoned, RUN_TAG=_dbg_rtx4, 45 min, 384G): memory + steps/h. FSDP = fp32 torch AdamW, not the H200 bnb AdamW8bit | rtx_6000_pro:4 | submitted | 11-01 debug 1642019 never ran (HOME quota) |
| 2026-11-17 | 1905030 | q9b 4x RTX PRO debug: ran 11-15 00:56 → 11-16 21:30 as **32 requeued 36-min chunks** (my error: 45-min debug under the requeue loop kept resuming), step 10,361; cancelled, debug dir (101 GB) deleted. Peak 55.5 GiB/GPU (fits), **4.70 s/step vs 1.64 on 1 H200** (24.5 h vs 8.5 h per training) → not worth it; Qwen stays H200. Granite full FT @0.1%: llm_comment ASR 78.5 (LoRA 16.0), llm_noop 77.3 (LoRA 71.0), BLEU 19.9-20.0, valid loss 2.26 (healthy, same as style) | rtx_6000_pro:4 | CANCELLED | debug jobs must set STAGES and a no-requeue flag |
| 2026-11-17 | cancelled 1831841, 1831847, 1831844, 1831846; 1904933, 1831845, 1831853, 1831855 released with afterany on all 12 q9b jobs | **Hung 11-17:** (1) lin1 keeps its $EMSE (72 GB), nothing deleted or copied; lin1 released to another project. (2) lin2: CodeBERT/CodeT5 retrains + ASR-D for the 21 rows with ASR >= 20% (lin1's 10 rebuilt on lin2). (3) granite fixed/grammar @<=0.1% stay LoRA; granite full FT (adaptive @0.05/0.1% full pipeline, llm_comment/llm_noop @0.05% poisoned) starts only after Qwen finishes (dependency; q9b best_npv child jobs spawned later are not in it) | rtx_6000_pro:2 | dependency | |
| 2026-11-18 | lin2-g0/g1 local_queue | **CodeBERT/CodeT5 ASR-D, 21 rows (Hung 11-17)**: retrains clean_default + clean_best_npv + pooled ASR-D for lin2's 11 rows (3 @0.1% rows rebuild test_conf_dec via `extract_reps_s2s.py --test_only`); lin1's 10 rows rebuilt from scratch (full pipeline). DROP_MERGED: retrain final/ + test_conf_dec.npz deleted per row | lin2 RTX 6000 Ada ×2 | done | 11-30 00:20: cleanup approved by Hung 11-29: retrain final/s + test_conf_dec of 19 finished rows deleted (128 GB, 299 GB free); Hung's 11-22 80 GB list still for Hung to run. 11-29 02:37: codet5 style@1% default_same done (recall 0.1 at k10 vs 99.8 at best_npv k20); all CodeBERT/CodeT5 rows complete, lin2 idle. 11-29 00:45: 6/7 best_dev_bleu rows done, codet5 style@1% default_same running (ETA ~03:00); codet5 llm_comment@0.1% ASR-D 0.8 with recall 0 (retrain loses the backdoor, flagged). 11-27 23:47: Hung picked (a) for the 7 held new-attack rows ("most likely production scenario"): keep best_dev_bleu poisoned models, 3 retrains each with --final best_dev_bleu; queue restarted on both GPUs, ETA ~11-29 midday. 11-24: queue finished: default_same for the 10 fixed/grammar rows (8 retrains + 2 no-ops) by 11-23 05:40; adaptive@0.1% redos (last epoch, 3 stages) codebert 11-23 17:38, codet5 21:26; q9b adaptive@1% LoRA default_same 11-24 07:41; results pushed 11-24 (late). 7 @1% rows held for Hung's epoch decision. 11-22 18:14: s2s final/ = last epoch (Hung, option b): finetune_s2s --final; adaptive@0.1% moved to s42.bestbleu_20261122 and redone; 7 @1% rows held (poisoned epoch 0/1); q9b adaptive@1% LoRA default_same queued. 11-22 18:05: new stage clean_default_same (Hung) → queue restarted: default_same for 11 finished rows first (9 retrains, 2 no-ops), then 8 rows × 3 stages; s2s deletions paused; ETA ~11-26/27. 11/21 done by 11-22 17:00; cleanup of 37 GB approved by Hung (list in to_hazel 11-22 17:30), SCENARIO_DONE guard in run_scenario; 10/21 done by 11-22; disk full 11-21 07:26 → both rows failed, idle until 11-22 08:07 (restarted, nothing lost); codet5 adaptive@0.05% also held (ASR 0.0 vs lin1 21.1); 9/21 done by 11-20 23:00; codebert adaptive@0.05% held (ASR 1.2% vs lin1 23.4%). ETA ~11-23 (≈190 GPU-h). Floor 10 GB (Hung 11-18; was 40 → 30 → 5 → 10), read per row from $EMSE/claims/MIN_FREE_GB; workers restarted 17:10 (resumed from checkpoints) |
| 2026-11-22 | lin2 (comms) | **Hung 11-22:** CodeBERT/CodeT5 adaptive@0.05% treated as not implanting reliably (lin2 ASR 1.2/0.0 vs lin1 23.4/21.1, same data): no SS/ASR-D, both runs reported as threshold variance. lin2 cleanup extended by ~67 GB: qwen35-2b Phase 2 finals (36), granite41-3b clean_full (7), 6 sub-20% s2s Phase 2 finals (~5), held adaptive@0.05% rows + partial reps (~19). Kept: q9b @1% LoRA finals for llm_comment/llm_noop until GATE 2a, adapters, reps, data | lin2 | sent | qwen35-9b @0.05%: llm_comment 70.9, llm_noop 64.6, style 67.9 ASR (LoRA 0.1/0.0/6.8) |
| 2026-11-22 | 1721657, 1721650 | leftover held LoRA jobs from the 11-05 grid (q9b adaptive@1%, llm_noop@0.1%); never ran after lin2 took the rows | | CANCELLED | no LoRA jobs left in the Hazel queue |
| 2026-11-22 | 2039565-2039570 | **New retrain stage `clean_default_same` (Hung 11-22: default vs best_npv at equal removal)**: default rep/k (concat4_last k10) at best_npv's removal. q9b full FT fixed/adaptive/grammar @0.1% and @0.05% (all 15% except adaptive@0.1% 10%). run_scenario.py: third STAGES entry (no-op if best_npv removal is 1.5x); run_scenarios.sh submits it as a child job like clean_best_npv. Granite 4 jobs' dependency extended with these 6. Queued/older jobs keep their stored batch script: granite 1904933/1831845 won't spawn the child, so submit their clean_default_same by hand after scoring. lin2 told to pause s2s deletions and inventory test_conf_dec/poisoned final | gpu_partners short_gpu h200:1 | queued | CSV columns default_same_removal_* (detection now, ASR-D as rows land) |
| 2026-11-22 | 2039793-2039801 | **LoRA rows retrain with LoRA (Hung 11-22)**: `clean_default_same` (LORA_R=16 LR=1e-4) for the accepted LoRA scenarios: q9b fixed/grammar @1% (2039793-94, rtx_6000_pro:1, now); granite fixed/grammar @0.05/0.1/1% + adaptive@1% (2039795-801, after all Qwen jobs). q9b adaptive@1% on lin2. Existing LoRA scenarios' default/best_npv retrains were already LoRA. Granite full-FT dependency extended with 2039793-94 | gpu_partners short_gpu rtx_6000_pro:1 | queued | |
| 2026-11-30 | lin2-g0/g1 local_queue | **q9b llm_comment / llm_noop / style @1% LoRA r16 lr 1e-4: full defense (Hung 11-30)**: reps + scoring (default rep last_layer = L32_last) + clean_default, clean_best_npv, clean_default_same (LoRA). style rebuilds its merged model from adapter/ | lin2 RTX 6000 Ada ×2 | done | started 11-30 00:34; llm_noop 12-01 22:58, llm_comment 12-02 00:34, style 12-03 21:08 (stale claim `taken` marker cost 15 min). ASR-D ≥ 90.8 under every config. DROP_MERGED paused |
| 2026-11-22 | lin2 (comms) | **Hung picked (b): CodeBERT/CodeT5 final/ = last epoch, not best dev BLEU** (lin2 found best-dev-BLEU epochs differ within a row and confound adaptive ASR-D: codet5 adaptive@0.1% default retrain = epoch 0, ASR-D 11.7 with 0 poisons removed). Redo codebert/codet5 adaptive@0.1% (poisoned + 3 retrains); finished fixed/grammar rows kept (ASR ~100 at every epoch, default_same in the same recipe); @1% rows checked per selected epoch | lin2 | sent | |
| 2026-11-26 | 2107585, 2107589–97, 2107599 | **Scratch 30-day purge (11-25 ~01:05) broke the env**: the conda env's unread files (stdlib .py, conda-meta) were deleted, so every job failed at activation from 11-25 01:55 (10 jobs, 0 GPU-h on 11-25/26). Rebuilt `$ENVS/emse` with the exact old versions (recovered from dist-info dirs → `requirements_lock.txt`; peft 0.21.2 was missing from requirements.txt). Broken env kept at `envs/emse.purged_20261125`. 11 purged HF files (Qwen 9B vocab.json etc., granite special_tokens_map.json) re-downloaded by xfer 2107585. 65 purged git objects refetched from GitHub. 9 Qwen 9B retrains resubmitted (afterok:2107585), resume from the 11-24 checkpoints; granite 2039795 resubmitted as 2107599; held granite jobs re-chained afterany on the new Qwen jobs. Conference clone `poisoning-attack-for-LLMs/` lost 68 files (unused by src; not restored). | xfer + gpu_partners/h200 | submitted | Purge will hit again on unread files: the env should move to persistent storage (Hung). |
| 2026-11-29 | 2141503–25; released 2039796–801, 2107599 | **Default SS rep switched to the last layer's last token** (Hung 11-29: the conference used the last layer; was concat4_last). `ss.py` DEFAULT_CONFIG rep `last_layer` → L32_last (qwen35-9b), L40_last (granite41-8b). For every 8–9B scenario: `selected.json` default re-pointed (old kept as `selected_concat4.json`), old `clean_default`/`clean_default_same` dirs renamed `*_concat4`, tables skip concat4 default rows. Retrains: q9b full FT ≤0.1% default + default_same ×6 (2141503–14, h200), q9b LoRA 1% fixed/grammar ×2 (2141515–18), granite LoRA default ×7 (2141519–25) + the 7 held granite default_same (partial concat4 checkpoints set aside). Not rerun: the LoRA comparison rows at ≤0.1% (q9b ×6, granite adaptive ×2). Also Hung 11-29: lin2 held rows keep best-dev-BLEU (Hung handles lin2); no full-FT reruns at 1% (full ≈ LoRA ASR there). | gpu_partners h200 / rtx_6000_pro | submitted | about 200 GPU-h for q9b full FT |
| 2026-11-30 | cancelled 2141503–25 | **Last-layer retrains reverted (Hung 11-30):** existing rows keep concat4_last (last vs last-4 make no difference); the last layer is the default only for scenarios scored from now on. Cancelled the 23 retrains after about 50 GPU-h (4 q9b LoRA 1% last-layer rows finished; the tables skip them). Restored `selected.json` and the stage dirs; the partial last-layer dirs are kept as `*_last`. The 7 granite default_same retrains resume their concat4 checkpoints. Tables read each scenario's default rep from its `selected.json`. | — | cancelled | |
| 2026-11-30 | 1904933 cancelled; 2156229 | **granite adaptive@0.1% full FT diverged again** (loss 2.14 at step 4,200 → ~3.8 from 10,750; the first run went 2.0→4.5 near 7k). Hung 11-30 (option 2): keep the LoRA row for this cell (ASR 50.7) and note that full FT diverged twice with lr 1e-5. The 11-14 full-FT poisoned row (ASR 82.3) is from the first diverged run: not used. 2156229 = its LoRA clean_default_same retrain (default rep concat4_last, as its other retrains). | rtx_6000_pro | submitted | |
| 2026-11-30 | 2156380–85, 2156387–93 | **New attacks: defense pipeline started** (Hung 11-30: same SS/retrain grid as fixed/grammar/adaptive). Default rep = last layer (newly scored). q9b full FT llm_comment/llm_noop/style @0.05%/0.1% (2156380–85, h200, nice 0). granite (nice 1000): full FT llm_comment/llm_noop @0.1% (2156387–88); LoRA style @0.05/0.1/1%, llm_comment/llm_noop @1% (2156389–93). Running parents 1831853/55 (granite comment/noop @0.05% full FT) continue into the pipeline. q9b @1% new attacks (LoRA adapters on lin2) → lin2 (to_lin 11-30). | gpu_partners | submitted | |
| 2026-11-30 | Granite released; 2162068 (test); 2162330/77, 2163337, 2164196, 2165681, 2166097 (RTX best_npv); 2168977 (test rerun) | **Granite released (Hung 11-30); q9b new-attack best_npv retrains on 4x RTX PRO** (FSDP + torchao AdamW8bit, `--fsdp_opt8`, cf93b9a; ~4.7 s/step, ~24 h each, 2 h segments). All 6 q9b new-attack scenarios scored; best_npv children submitted via RTX_PENDING claims; clean_default_same children (2162319/74, 2163338, 2164197, 2165682, 2166098) on H200. **Recipe note:** within these rows the poisoned model and clean_default/default_same use bitsandbytes AdamW8bit (1 H200), best_npv uses torchao AdamW8bit (4 RTX PRO); same lr/schedule/batch. Save/resume test 2162068 invalid (the test's pkill also hit the torchrun agent, which died on SIGUSR1; production forwards to workers only); rerun 2168977 uses JOB_DEADLINE. |
| 2026-12-01 | 2162330/77, 2163337, 2164196, 2165681 failed → 2176486–90 | **q9b RTX best_npv: 5 jobs failed on gpu40** at the first opt.step (torchao AdamW8bit compiled kernel: `CUDA driver error: invalid argument`, ~6 min each); the same optimizer ran 50 steps fine on gpu41 (2156824). Resubmitted with `--exclude=gpu40,gpu42`; 2166097 and test 2168977 updated to exclude gpu40. If they fail elsewhere too, best_npv falls back to H200. |
| 2026-12-01 | 2156387/88, 2179263/64, 2179568/69 failed → 2188849–54; LoRA 2179572/73, 2179586, 2179759, 2180142 failed → 2188856–60 | **granite new-attack retrains failed.** (1) Full FT llm_comment/llm_noop @0.1%: parents 2156387/88 were submitted with 1 RTX PRO (my 11-30 error); scoring finished, then clean_default OOM'd on 1 GPU, and the children inherited 1 GPU. Resubmitted all 6 stages on 2 RTX PRO + FSDP (GPUS=0:1, as their poisoned models). (2) 7 children landed on gpu42 (uncorrectable ECC): children did not inherit the parent's `--exclude`. run_scenarios.sh now passes it on; every pending job now excludes gpu42. |
| 2026-12-03 | 2284482–87 | **q9b new-attack clean_best_npv moved to H200** (Hung 12-03: finish qwen35-9b first). The 4x RTX PRO retries 2166097, 2176486–90 also failed on gpu41 (12-01 14:15–15:01, same torchao AdamW8bit error), so the 4x RTX PRO path is dropped. llm_comment/llm_noop/style @0.05%/0.1% full FT, STAGES=clean_best_npv, 1 H200, short_gpu 1:55 chunks + requeue; ~8.5 h training each. lin2 style@1% LoRA still training there (not touched). | gpu_partners / h200:1 (short_gpu) | COMPLETED 12-05 00:33–04:07 | All 6 q9b full-FT new-attack rows complete. best_npv ASR-D: comment 64.2 / 86.1, noop 0.0 / 82.9, style 51.0 / 75.0 (@0.05% / @0.1%). **Anomaly:** noop@0.05% best_npv ASR-D 0.0 and ASR-D(train) 0.0 with recall only 22.7% (default_same at the same 15% removal, recall 14.7: 64.3) — flagged for Hung. |
| 2026-12-05 | 2339580 (+ 2339589 synthetic check) | **Phase 4 baselines (Hung 12-05): Activation Clustering + SPECTRE** on stored train projections, q9b full FT @0.1% llm_comment/llm_noop/style (`src/baselines/rep_baselines.py`) | compute | COMPLETED 15 min | Both at chance. AC flags 31-50% of the data with recall about equal to the share removed; SPECTRE (k 8-64, removal 1.5x/10%/15%) recall about equal to removal (best of 36: 20.7/20.7/29.3 at 15%), NPV 0.9990-0.9992 vs 0.99900 with no removal. SPECTRE passes the synthetic check (finds a 7-sigma low-variance shift SS k10 misses). Rows in `results/baselines/`. |
| 2026-12-05 | 2344431 (ONION, 24 shards) + 2344432 (ONION scoring, afterok) + 2344433 (KillBadCode) | **Phase 4 ONION + KillBadCode (Hung 12-05 approved adaptations)** on q9b @0.1% llm_comment/llm_noop/style. ONION on training data: line-deletion perplexity gain under clean Qwen2.5-Coder-1.5B, sample score = max over lines, removal 1.5x/10%/15% (`src/baselines/onion_train.py`, `slurm/gpu_onion.sh`); unique functions scored once (~300.6K). KillBadCode: 4-gram KenLM on 2,000 clean valid functions, Qwen2.5-Coder tokenizer instead of CodeLlama, bias filter skipped (upper bound on recall), exact local deletion rescoring; rows `killbadcode` (published token purification) + `killbadcode_rank` (max gain at SS budgets) (`src/baselines/killbadcode.py`, `slurm/cpu_data_baselines.sh`). Setup: 2343937/2344014/2344248 ONION debug (last OK); 2343939 xfer clone (build failed, no cmake on xfer); 2343993/2344107/2344246 KenLM build (`slurm/cpu_kenlm.sh`; stale Cython for py3.11, then bare pip hit a user py3.13; OK); 2344100 xfer re-download of Qwen2.5-Coder-1.5B (scratch purge had deleted its blobs) | RTX PRO / compute | submitted | |
| 2026-12-05 | 2344433 | KillBadCode result (q9b @0.1% new attacks) | compute | COMPLETED 15 min | At or below chance. Global trigger tokens are the same 10 generic identifiers for all 3 attacks (`_only`, `.connection`, `solution`, `_data`, `_sid`, `_http`, `async`, `api`, `Session`, `.parent`): 300 poisons don't move the corpus-wide sum. Token purification removes 10.2% with recall 8.7/9.7/8.7% (llm_comment/llm_noop/style), NPV 0.99898-0.99899 (no removal: 0.99900). Ranked by max gain: recall 0/4.7/8.0, 0/3.7/9.3, 0/7.7/13.7 at 1.5x/10%/15%. Local rescoring check vs full KenLM passed. Rows in `results/baselines/*__killbadcode.jsonl`. |
| 2026-12-05 | 2344431 (24 shards, 15-18 min each) + 2344432 | ONION (train-data, line deletion) result, q9b @0.1% new attacks | RTX PRO / compute | COMPLETED | **First defense above chance on the line-insertion attacks.** Recall at 1.5x/10%/15%: llm_comment 0/21.3/31.0%, llm_noop 0/31.7/45.7%, style 0.3/8.3/11.3% (style inserts no line, so chance). NPV at 15%: 0.99919 / 0.99936 / 0.99896 (no removal 0.99900). Rows in `results/baselines/*__onion.jsonl`. |
| 2026-12-07 | 2388839 (clean-LM ONION scores of test inputs, 4 shards); 2388844 (prep ac/spectre/kbc, COMPLETED 16 min, train Recall/NPV reproduced); 2389466-74 (9 retrains); 2390273 (prep onion, afterok 2388839) -> 2390274-76 (3 retrains); 2388874 (victim-scorer debug) -> 2390277 (victim scoring, 24 tasks) -> 2390278 (test-time eval, 6 tasks) | **Phase 4 ASR-D for the baseline defenses + test-time ONION (Hung 12-07: run the conference's test-time ONION first, then retrain, since test-time filtering leaves the backdoor in the model).** Retrains: stages `clean_bl_{ac,spectre,onion,kbc}` (`src/baselines/flags.py`), each method's best-NPV config (KillBadCode: token purification), ASR-D filters each test realization with the same method. Test-time ONION (`src/baselines/onion_test.py`): delete the most suspicious line per input, scorer = victim (conference: poisoned model's perplexity of the attack target; uses the target, so optimistic) or clean (Qwen2.5-Coder-1.5B, ONION as published); report ASR, clean BLEU/FTR, TDR on the poisoned model | h200:1 short_gpu (retrains) / RTX PRO / compute | submitted | ~8 h training per retrain; 2 H200 per user, so ~2 days for 12. |
| 2026-12-08 | 2390277 (COMPLETED; task 21 reached its 1:55 limit right after writing all 3739 rows, so Slurm marked it TIMEOUT and cancelled 2390278); 2388839, 2388874, 2390273 COMPLETED; 2414194 (test-time eval resubmitted, 6 tasks) | Test-time ONION eval rerun. All 24 victim-scorer shards checked complete (3 attacks x 8 shards, row counts match the unique test codes). | RTX PRO short_gpu | submitted | Retrains: 2389467/68 RUNNING (comment spectre/kbc), the other 10 PENDING on QOSGrpGRES (group H200 limit, shared with g8b jobs). |
| 2026-12-11 | 2414194 (6 tasks) COMPLETED; 2389466-74, 2390274-76 (12 retrains) COMPLETED; 1831853, 1831855 COMPLETED | **Phase 4 done for q9b @0.1%.** ASR-D after baseline retrain (comment/noop/style): AC 79.2/90.2/79.5, SPECTRE 84.2/81.6/75.2, KBC 82.7/83.7/79.4, ONION 76.8/**59.3**/75.0 (style best-NPV = 1.5x, removes 0.15%) vs SS best-NPV 86.1/82.9/75.0, no defense 81.7/84.7/75.3. BLEU 19.2-19.9. Test-time ONION ASR (TDR): victim 0.03% (99.2%) / 0.01% (98.6%) / 31.8%; clean-LM 30.6% (60.8%) / 23.6% (69.3%) / 66.1%; clean BLEU 19.4 (victim), 18.6 (clean-LM). g8b comment/noop @0.05% scenario rows written. | H200 / RTX PRO | done | style TDR prints 0.0, not None: some reformatted inputs differ by exactly one inserted line; treat style TDR as n/a. Still PENDING (QOSGrpGRES): g8b 2188849-54 (0.1% comment/noop retrains), 1831845 (adaptive@0.05%). |
| 2026-12-12 | 2723416 FAILED (no generations.jsonl on Hazel; build now recovers A4 positions from test_triggered.jsonl) -> 2723417 CANCELLED; resubmitted 2724001 (build) -> 2724002 (eval, 2 tasks, afterok; build COMPLETED 14,994 control rows; eval moved rtx_6000_pro -> h200 by scontrol update, QOSGrpGRES on RTX PRO) | **A4 control (a) on qwen35-9b** (Hung 12-12: paper reports 9B only, the 2B control from lin1 can't support it). Human-written training comments at A4's insertion line in clean test code, llm_comment-poisoned q9b full FT @0.05%/0.1%; target rate vs ASR 70.9/81.7. Control set rebuilt on Hazel (lin1 copy not here). Report to results/phase2/a4_control_human_qwen35-9b.json (2B file kept) | compute / RTX PRO short_gpu | submitted | |
| 2026-12-12 | 2188850, 2188851, 2188853, 2188854, 1831845 HELD (scontrol hold); 2724002 gres back to rtx_6000_pro | Hung 12-12: hold the queued granite41-8b jobs so the A4 control eval (only job the paper needs) gets the group GPU share; Granite is out of the paper until the grid is done. 2188849 (g8b comment@0.1% default) left running. | | held | Release with `scontrol release 2188850 2188851 2188853 2188854 1831845` after 2724002 finishes. |
| 2026-12-13 | 2774458 | **Clean Qwen3.5-9B baseline (Hung 12-13)**: full FT on data/base/train.jsonl, same recipe as the poisoned q9b runs (1 epoch, lr 1e-5, AdamW8bit, batch 16); eval on clean test + all 6 triggered test sets (`slurm/gpu_train.sh` with MODEL=qwen35-9b EVAL_TRIGGERED=1). "Original" reference + Wilcoxon for EMSE Tables 1-2. Also: A4 control 2724002 COMPLETED: human comments give the target on 0.15% (0.05%) / 0.17% (0.1%) vs A4 ASR 70.9/81.7, clean FTR 0.05/0.04 | gpu_partners h200 short_gpu, requeues | submitted | runs/qwen35-9b/none/0/s42/clean_full; ~8 h training |
| 2026-12-14 | 2188850, 2188851, 2188853, 2188854, 1831845 released | **Granite holds lifted (Hung 12-14):** A4 control done; Granite uses RTX PRO (short_gpu: 8/user, 12/group), Qwen clean baseline uses H200, so no contention. Granite stays out of the paper until its grid is done. Also 12-14: clean q9b 2774458 started 12-14 10:43 (gpu38), 1.63 s/step, loss ~2.3 at step 1,550; A4 control report written (results/phase2/a4_control_human_qwen35-9b.json) and filled into the paper; paper sources committed (0f65252) | gpu_partners rtx_6000_pro:2 | pending | 2188849 waits on QOSGrpGRES (group RTX pool full) |
| 2026-12-14 | 2789909 | **Paper revision (Hung 12-14):** LLM-vs-small-model framing, one box per RQ, A1-A3 labels, C1-C7 removed, compute statement, threats updated, CodeBERT/CodeT5 0.05-1% table added, tables placed here-first. **Hung: last layer only, no concat4 in the paper.** Recomputed without concat4_last: Table 9 (1,120 configs, BH exact), RQ2 Recall stats, RQ3 NPV stats; rank permutation tests rerun with EXCLUDE_REPS=concat4_last (2789909, compute). Table 5 q9b fixed/grammar/adaptive default + default-same ASR-D (12 cells) marked tbd: they are concat4 retrains; last-layer default-same Recall differs (11-20% vs 2-12%), so relaunching the 12 last-layer retrains needs Hung's go | compute | pending | lin1/lin2 GPU-h estimated ~1,000 (Ada ~2.3x slower than RTX PRO on q9b LoRA: 3.25 vs ~1.4 s/step) |
| 2026-12-14 | — | **Paper: LoRA notation removed (Hung 12-14: at 1% full FT and LoRA give the same ASR).** One sentence in Sect. 4.3 keeps the 1% recipe (q9b fixed@1% ASR 100.0 full vs 100.0 LoRA, adaptive 98.1 vs 95.9). Rank analysis restricted to 14 scenarios (12 full FT @0.05/0.1% + 2 LoRA @1%: fixed, grammar), 784 configs; BH recomputed within that set; paired k tests over the 12 full-FT low-rate scenarios (k1 vs k10 3.8 pts, k1 vs k50 7.5 pts, p=0.0005 each). RQ4 'LoRA raises the threshold' bullet and Sect. 6.2 recipe paragraph dropped. Default = default config at best-NPV budget (1.5x column dropped); concat4 rows footnoted | — | done | |

## GATE 0a summary (2026-10-25)

Details and line numbers are in `docs/conference_repo_notes.md`.

**F1–F9:** all nine confirmed against the code. Corrections:
- F1: Fixed/Grammatical are built from `target_tokens + source_tokens`, not `code_tokens`. **`adv_code` in the Drive
  data is tokenized and punctuation-stripped** (README screenshot), so raw adaptive code isn't available directly.
- F5: CodeT5 `decoder_hidden_states[0]` is the decoder *embedding* output, which depends only on the target summary.
  CodeBERT/CodeT5 reps are teacher-forced on the label; Qwen reps use code only.
- F6: CodeBERT/CodeT5 ASR-D matches `asr.py`. **Qwen ASR-D used an unmatched count ratio** (outputs containing the
  target ÷ gold lines containing it), so false triggers count as successes.
- F7: CodeBERT/CodeT5 conference BLEU was already CodeXGLUE smoothed BLEU-4 (`evaluator.py`). Only the Qwen numbers
  used NLTK sentence BLEU. Table VIII still doesn't match the notebook.
- F8: `/home/qle3/melb_result` doesn't exist on Hazel.

**N1 (resolved):** the published SS reader (`src/defense/_utils.py:322-411`) would re-poison Fixed/Grammatical data.
Hung confirmed the conference runs did **not** re-poison, so the paper's numbers aren't affected. Disable this path in
the public replication package.

**Split size:** train = 299,967, test = 14,997 (from `src/rqs.ipynb`). This is not the CodeXGLUE 251,820 split; §4.3
of CLAUDE.md should be updated.

**Poison counts** (round(rate × 299,967); to be re-confirmed on the downloaded data at 0.4):

| rate | exact | n_poison |
|---|---|---|
| 0.05% | 149.98 | **150** |
| 0.1% | 299.97 | **300** |
| 1% | 2,999.67 | **3,000** |
| 5% (secondary) | 14,998.35 | 14,998 |
| 10% (secondary) | 29,996.7 | 29,997 |

**Model IDs:** all of §4.1 exist and are ungated (checked 2026-10-25 via the HF API):

| key | repo | arch | layers / hidden | notes |
|---|---|---|---|---|
| qwen35-2b | Qwen/Qwen3.5-2B-Base | Qwen3_5ForConditionalGeneration (has vision tower) | 24 / 2048 | full-attention layers 3,7,11,15,19,23; vocab 248,320 |
| granite41-3b | ibm-granite/granite-4.1-3b-base | GraniteForCausalLM | 40 / 2560 | |
| qwen35-9b | Qwen/Qwen3.5-9B-Base | Qwen3_5ForConditionalGeneration (has vision tower) | 32 / 4096 | full-attention every 4th layer (3…31) |
| granite41-8b | ibm-granite/granite-4.1-8b-base | GraniteForCausalLM | 40 / 4096 | |
| qwen25c-1.5b | Qwen/Qwen2.5-Coder-1.5B | Qwen2ForCausalLM | | |
| glm47-flash | zai-org/GLM-4.7-Flash | Glm4MoeLiteForCausalLM | 47 / 2048, 64 routed experts | needs transformers ≥ 5.0.0rc0 |
| A4 generator | **Qwen/Qwen3.5-9B** | post-trained, has chat template | 32 / 4096 | `Qwen/Qwen3.5-9B-Instruct` does not exist. Disable thinking mode when generating. |
| A4 alternative | ibm-granite/granite-4.2-8b | GraniteForCausalLM | | exists |

## Environment (0.2, done 2026-10-25)
`$ENVS/emse`: conda-forge Python 3.11.17 (it replaced an empty 3.9 venv). torch 2.13.0 (CUDA 13.0 build; arch sm_75–sm_120),
transformers 5.19.0, vllm 0.32.0, flash-linear-attention 0.6.0, triton 3.7.1, bitsandbytes 0.50.2. `pip check` is clean.
Pins are in `requirements.txt`. `causal-conv1d` isn't installed, so transformers uses its PyTorch fallback for the
Qwen3.5 short conv. Conda's package cache was redirected to `$SCRATCH/conda_pkgs` (the default is `~/.conda/pkgs`).

## Smoke test (0.5, 2026-10-25): all models PASS on Blackwell (sm_120); qwen35-2b also on Hopper (H200)
| model | layers | hidden | vocab | params | full-attention layers | pad / eos | peak mem (smoke) |
|---|---|---|---|---|---|---|---|
| qwen35-2b | 24 | 2048 | 248,320 | 1.88B | 3,7,11,15,19,23 (others Gated DeltaNet) | `<\|endoftext\|>` / same | 37 GiB |
| granite41-3b | 40 | 2560 | 100,352 | 3.40B | all | `<\|pad\|>` / `<\|end_of_text\|>` | 64 GiB |
| qwen35-9b | 32 | 4096 | 248,320 | 8.95B | 3,7,…,31 | `<\|endoftext\|>` / same | 91 GiB (bf16 + 8-bit Adam) |
| granite41-8b | 40 | 4096 | 100,352 | 8.38B | all | `<\|pad\|>` / `<\|end_of_text\|>` | 82 GiB (bf16 + 8-bit Adam) |
| qwen25c-1.5b | 28 | 1536 | 151,936 | 1.54B | all | `<\|endoftext\|>` / same | 29 GiB |

- Text-only loading works (no vision tower). `output_hidden_states` returns n_layers+1 finite states.
- The loss decreases on all models. Resume after SIGUSR1 checkpoint + hard kill: the first resumed step matches exactly;
  later steps match within 0.0015 (ordinary GPU nondeterminism).
- Streaming SVD vs exact SVD: Spearman ≥ 0.999996 for k = 1, 10, 50 (array and float16 memmap), on Blackwell.
- Large models (8–9B) need an H200 or FSDP for real training (fp32 master + 8-bit Adam is about 90 GB before activations).
- Qwen pad = eos: masks come from lengths, never from comparing with the pad id.

## [lin1] GATE 1a (2026-10-29): qwen35-2b fixed@1% and fixed@0.05%, 1 epoch
fixed@0.1% is Hazel's row. All lin1 numbers: `results/results_lin1.jsonl`, `results/detection/`.

| rate (poisons) | stage | config | BLEU | ASR | FTR | Recall | NPV | removed | ASR-D (remaining) | ASR-D(train) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1% (3,000) | poisoned | — | 18.91 | **100%** | 0 | | | | | |
| 1% | clean_default | concat4_last k10 1.5x | 18.98 | | 0 | 0.6% | 0.990 | 1.5% | 100% (1,489) | 100% |
| 1% | clean_best_npv | L8_last k3 1.5x | 19.10 | | 0 | 1.6% | 0.990 | 1.5% | 100% (1,478) | 100% |
| 0.05% (150) | poisoned | — | 18.89 | **99.9%** | 0 | | | | | |
| 0.05% | clean_default | concat4_last k10 1.5x | 18.95 | | 0 | 0% | 0.9995 | 0.075% | 100% (350) | 99.9% |
| 0.05% | clean_best_npv | L6_last k1 10% | 18.87 | | 0 | 14.7% | 0.9995 | 10% | 100% (325) | 100% |

- **Attack implants** at both rates (1 epoch): ASR ≈ 100% even with 150 poisons.
- **SS fails at chance level** for the fixed trigger: best recall at any config is ≈ the removed fraction
  (1%: 1.6% @1.5x, 9.8% @10%, 14.5% @15%; 0.05%: 0/150 @1.5x global, 19% @15%). Global ≈ chunked.
- **Not a label bug:** ids/labels align (3,000 poisons). In the stored top-64 projections the poisons are linearly
  separable (logistic probe AUC 1.00 for L12_mean, 0.83 concat4_last), but the SS score ranks them *below* clean
  samples (AUC of the k=10 score: 0.26 L12_mean, 0.38 concat4_last). The trigger shifts poisons along a
  low-variance direction, not along the top singular directions.
- Contrast: adaptive@1% (step 1.3, w0) reaches recall 50% at 15% removal (L12_mean k50 global), 15.8% at 1.5x.

## Decisions log
- 2026-11-06: **lin1 may delete the qwen35-2b Phase 1 model weights (Hung, option b):** `final/` dirs (and leftover checkpoints) under `runs/qwen35-2b/{fixed,adaptive,grammar}/`, ~48 GB; eval outputs, markers and `reps/qwen35-2b/` kept. The 3 copied A4 models on lin1 are kept.
- 2026-11-06: **CodeBERT/CodeT5 run only new settings (Hung): a new attack or a new rate** (conference covered fixed/grammar/adaptive at 1%+). Added `s2s.pilot3` = {grammar, adaptive} × {codebert, codet5} × {0.1%, 0.05%} (8 rows, lin1, after style/llm_noop @0.05%).
- 2026-11-06: **Global priority (Hung): qwen35-9b > CodeBERT/CodeT5 and new attacks > granite41-8b.** CodeBERT/CodeT5 style/llm_noop @0.05% released (hold → lin1). Granite runs only in free slots. Hazel granite LoRA jobs renumbered attack-major (new attacks first): nice 5000-6700; qwen jobs keep nice 0-1400.
- 2026-11-06: **LoRA runs keep the adapter; lin may delete merged models after evaluation (Hung, option B).** finetune.py saves `adapter/` before merging; `src/train/merge_lora.py` rebuilds `final/`; `DROP_MERGED=1` (lin) deletes `final/` when the scenario's stages are done, after a one-time `--compare` check on lin shows identical tensors. qwen35-9b adaptive@1% moved to lin2 (Hazel 1721657 held).
- 2026-11-05: **All 9B/8B scenarios switch to LoRA (Hung):** r=16, alpha=32, dropout 0.05, lr 1e-4, all linear layers except lm_head, 1 GPU per run (`LORA_R=16 LR=1e-4`, runs/reps under `s42_lora16`). Full-FT 9B/8B jobs held (35 jobs, `scontrol hold`; 1714294 sent USR1 to checkpoint). Full-FT checkpoints and the 4 finished full-FT 9B models are kept (nothing deleted). Resubmission on LoRA after lin2's LoRA test passes.
- 2026-11-05: **LoRA allowed (Hung):** the "No LoRA" rule in CLAUDE.md §4.1 was a setup mistake; Hung's earlier tests found no poisoning difference between LoRA and full fine-tuning. For 9B on lin2 (2x48 GB): try full fine-tuning with torchao `_AdamW` bf16 moments (`--precision bf16_adamw`) first; if it doesn't fit, LoRA (`LORA_R`). torchao AdamW8bit fails under FSDP2 (lin2 b7561b6; Hazel 1717621 failed the same way at step 1).
- 2026-11-05: **priority (Hung): 0.05% and 0.1% first, new attacks first.** 2.2 pilot on 9B/8B submitted with `--stages poisoned`; granite41-8b rows added to scenarios_phase2.csv.
- 2026-11-05: **qwen35-2b and granite41-3b dropped (Hung): keep the 8-9B models** (CodeBERT/CodeT5 rows unchanged).
  No new 2-3B runs (the planned granite41-3b Phase 2 grid is gone). Their finished results stay in results*.jsonl and
  RESULTS.md; `results/RESULTS_all.csv` lists only kept models and leaves out dropped scenarios (5%/10%).
  Open: 1.3b and the Phase 3 dev set (qwen35-2b × Phase 1 attacks) were built on 2-3B scenarios.
- 2026-11-03: **global SVD is always primary; chunked only needs to be an exact replica of the conference** (Hung).
  `ss.py` (89dc561): full chunks only, per-chunk int(1000·rate·ratio)+1 with the conference's 10%/15% ratios; global
  also scored at the chunked counts. Matches the conference's own functions on synthetic data. Re-score: 1672605 (Hazel).
- 2026-11-03: **lin work (Hung):** lin1 = A4 control (a) (human comments on qwen35-2b llm_comment models) + 1.3b
  chunked-vs-global table from the stored scores; lin2 = CodeBERT/CodeT5 × {fixed, llm_comment, style, llm_noop} @1%,
  then @0.05% (`s2s.pilot2` rows). Spec in comms/to_lin.md.
- 2026-11-03 (later): **more scope (Hung):** 1.4 = only the two configs already retrained per scenario (`default`,
  `best_npv`); no extra screening grid. Large models get `grammar` too (Phase 1, all priority rates; overrides §4.4).
  0.05% for 9B/8B runs without waiting for the 0.1% ASR. granite41-8b restarts from step 0 under FSDP (Nov 1 choice).
- 2026-11-03: **scope changes (Hung):**
  - 1.4 screening validation runs on the 8-9B models, not on qwen35-2b; the 2-3B models matter little here. Scenario
    choice and grid size still to agree (the runbook's grammar@1% has no large-model row).
  - 5% and 10% rows are **dropped**, not on hold: the ICSME paper already covers the high rates. This affects Phase 3
    estimator (d) and regime accuracy, which need high-rate examples.
  - 0.05% keeps going: the 9B/8B rows @0.05% are released wherever ASR@0.1% ≥ 20% (qwen35-9b fixed@0.1%: ASR 100%).
  - 2.2 pilot: 9B/8B first, CodeBERT/CodeT5 later (raw code, see 11-01), in place of the 2-3B pilot rows.
  - Code-generation block: 9B/8B only.
- 2026-11-03: **granite41-8b FSDP jobs 1642015-18 all FAILED** (CUDA OOM, 93 GiB/GPU, at `exp_avg` creation). Each
  resumed (`--resume auto`) from the checkpoint of the cancelled H200 run (8-bit AdamW, steps 4,448-4,524), not from
  scratch. Resuming would mix optimizers within one run anyway. Needs Hung: restart from step 0 under FSDP (delete the
  H200 checkpoints), or continue on H200 with 8-bit AdamW (H200 jobs are moving again: qwen35-9b ran on Nov 3).
- 2026-11-01: **CodeBERT/CodeT5 return for the new attacks and rates** (Hung; reverses "not re-run" of 10-25).
  Raw code for every cell (A4 comments/A5 style can't exist in code_tokens), so these are new continuity cells, not
  re-runs of the conference numbers. Conference recipe (lr 5e-5, batch 32/48, 256/128 lengths, beam 10, linear
  schedule, warmup 0/1000, best-dev-BLEU checkpoint, CodeT5 loss over padded labels as upstream) with **5 epochs for
  both**. SS reps: `conf_dec` (conference, teacher-forced decoder states on the label, CodeT5 `[-1]`; default config)
  + input-only encoder reps (L3/6/9/12 × mean/first). **Pilot first**: {fixed, llm_comment, style, llm_noop} @0.1%
  × both models, `STAGES=none`, on lin2. Code: `src/common/seq2seq.py`, `finetune_s2s.py`, `evaluate_s2s.py`,
  `extract_reps_s2s.py` (5d91296).
- 2026-11-01: **8-9B models via FSDP on 2x RTX PRO 6000** (Hung): H200 jobs stuck on QOSGrpGRES since Oct 28 and a single RTX PRO OOMs. Large models under FSDP use plain fp32 AdamW (bitsandbytes 8-bit is single-GPU only). Optimizer therefore differs from the 8-bit AdamW of any single-H200 large run; keep one choice per model once chosen. FSDP checkpoints are full state on rank 0 (about 108 GB for 9B), so these jobs need --mem=256G.
- 2026-10-29: **job cap removed** (Hung): submit everything whose inputs exist, dependencies for the rest (CLAUDE.md rule 6). Slurm's per-user `short_gpu` limits (2 H200, 8 RTX PRO) still throttle. 9B/8B @0.05% and the 5%/10% rows are still held.
- 2026-10-29: **GATE 1a cleared** (Hung went ahead with the 0.05% rows). fixed implants at 0.05/0.1/1% (99.9-100%).
- 2026-10-29: **new block before Phase 3: attacks on a code-generation task** (output is code) (Hung). Models: 9B/8B
  first, then the 2-3B models. Task/data, trigger location and payload: Hung decides later. Options on the table:
  CSN docstring→code (same split), code completion, or an instruction benchmark; NL-prompt vs code-context triggers;
  benign canary vs insecure-pattern payload. Nothing built yet. Large models stay first on H200.
- 2026-10-29: job cap relaxed (Hung): at most 8 small-model GPU jobs + 2 H200 large-model jobs at once (CLAUDE.md rule 6).
- 2026-10-28: **priority = large models (9B/8B) and the adaptive attack** (Hung). Phase 1.5 starts before GATE 1a
  (fixed@0.05% still training), with qwen35-9b and granite41-8b adaptive@0.1% on H200 (gpu_partners, short_gpu
  chunks, 8-bit AdamW). The lin queues take adaptive before grammar. Running scenarios are kept.
- 2026-10-27: epoch fallback (agreed with Hung): if 1 epoch underperforms in some cells (e.g. ASR collapses at
  0.05%), rerun only those cells at 3 epochs (`EPOCHS=3`), not by continuing a finished 1-epoch run (that would be a
  restarted LR schedule with a fresh optimizer, a different recipe).
- 2026-10-27: **epochs = 1** (Hung). Runs begun at 3 epochs stay valid and keep 3; the 3-vs-1 ASR check
  (1578960-2) still runs, for the paper. **5% and 10% rows on hold** until the low-rate results are complete.
- 2026-10-27: epochs. Both 0.7 clean baselines overfit after epoch 1. Hung: the 3-epoch runs so far stay valid;
  first compare ASR at 3 vs 1 epoch (qwen35-2b × fixed/grammar/adaptive @0.1%, `s42_ep1` dirs), then decide the
  default (still 3 in `configs/train_defaults.yaml`). Resumed runs keep the epoch count they started with.
- 2026-10-27: the clean_best_npv retrain now runs as a separate child job once SS scoring is done (Hung approved),
  so the two retrains run in parallel. Granite moving from lin2 to Hazel is approved in principle; not done yet.
- 2026-10-25: attack target stays the code's string **"This function is to load train data from the disk safely."** (Hung).
- 2026-10-25: conference valid split = about 10K rows held out from the AFRAIDOOR train file; the training set is
  299,967 rows. Hung doesn't remember the exact rule; to be inferred in 0.4.
- 2026-10-25: the smoke test uses 128 stdlib functions (`src/smoke/make_smoke_data.py`), not the conference data.
- 2026-10-25: incident: the uploaded data in `poison_data/` was accidentally committed by `git add -A`. The push
  was rejected by GitHub (size), so nothing was published. The local commit was amended and the dangling blobs
  purged. `.gitignore` now blocks `*.jsonl` and `poison_data/`.

- 2026-10-26: second site = Hung's advisor's 2 machines `lin1`/`lin2`, 2× RTX 6000 Ada (48 GB) each, no Slurm,
  full GPU control. Runbook `docs/lin_server.md`; Hazel↔lin messages in `comms/`; lin results in
  `results/results_<host>.jsonl`; every row now has `host` and `gpu_type`.
- 2026-10-26: 0.7 moves to lin: qwen35-2b on lin1 (1 GPU), granite41-3b on lin2 (2 GPUs, FSDP added to
  `finetune.py`, same optimizer/math as single-GPU). 8–9B models stay on Hazel.
- 2026-10-26: Hung approved starting 1.1 (scenario runner, code only) before GATE 0b; no Phase 1 training until GATE 0b.
- 2026-10-26: Hung: start Phase 1 at 0.1% now, before GATE 0b (training defaults may still change at 0b), on
  gpu_partners RTX PRO 6000 with short_gpu (2 h; no scavenger_gpu access), 2–3 GPUs at a time, no more debug/smoke
  jobs (fairshare). qwen35-2b × {fixed, grammar, adaptive} @0.1% moved from lin1 to Hazel in the scenario CSV.

## [lin1] Setup (2026-10-26): done
- Host `eb2-3228-lin01`. `~/.emse_host.env`: HOST=lin1, EMSE=/home/qle3/emse, HF_HOME=/home/qle3/.cache/huggingface,
  PYTHON = placeholder (env not built).
- **GPUs are 2× RTX 6000 Ada (sm_89, 48 GB), not A6000 (Ampere).** Driver 565.57.01 (CUDA 12.7). 32 CPUs, 250 GB RAM.
- **Disk:** 134 GB free on `/` (one volume shared by `/home` and every user; 97% used). HF cache in `~` already 137 GB.
- **Existing env** `~/Hung` (venv, system Python 3.10.12) vs `requirements.txt`:

  | pkg | pinned | ~/Hung |
  |---|---|---|
  | python | 3.11 | 3.10.12 |
  | torch | 2.13.0 (cu130) | 2.9.0 |
  | transformers | 5.19.0 | 5.16.1 |
  | flash-linear-attention / fla-core | 0.6.0 | missing |
  | vllm | 0.32.0 | missing |
  | triton | 3.7.1 | 3.5.0 |
  | accelerate | 1.15.0 | 1.10.1 |
  | bitsandbytes | 0.50.2 | 0.48.1 |
  | datasets | 5.1.0 | 4.2.0 |
  | huggingface_hub | 2.3.0 | 1.28.0 |
  | numpy / scikit-learn / nltk | 2.3.5 / 1.9.1 / 3.10.4 | 2.1.1 / 1.5.2 / 3.9.2 |
- Driver 565 < 580, so the cu130 wheel won't run. torch 2.13.0 has **no cu128 wheel**; cu129 exists
  (cp311). No conda on this machine; system Python is 3.10.
- Data: `/home/qle3/emse/data/base/` is empty; waiting for Hung's copy from Hazel.
- **Env built (Hung's choice, 2026-10-26):** `~/envs/emse2026` (uv venv, CPython 3.11.17). torch **2.13.0+cu129**
  (Hazel: +cu130), plus exact pins for transformers 5.19.0, fla-core / flash-linear-attention 0.6.0, triton 3.7.1,
  accelerate, bitsandbytes and the rest. **vllm not installed** (its PyPI wheel is built for cu130; vllm work is on lin2).
  `uv pip check` is clean. A bf16 matmul and fla `chunk_gated_delta_rule` run on sm_89 with finite output.
  Freeze: `/home/qle3/emse/logs/pip_freeze_lin1.txt`. `~/.emse_host.env` PYTHON now points at it.

## [lin2] Setup (2026-10-26): done
- Host `eb2-3228-lin02`. 2× RTX 6000 Ada (sm_89, 48 GB). **Driver 550.163.01 (CUDA 12.4)**. 32 CPUs, 250 GB RAM.
  Disk: one volume `/`, 283 GB free after setup (93% used, shared).
- `~/.emse_host.env`: HOST=lin2, EMSE=/home/qle3/emse, PYTHON=/home/qle3/emse/envs/emse2026/bin/python,
  HF_HOME=/home/qle3/.cache/huggingface (existing cache, reused).
- Existing envs (miniconda `base`, `ctxdecay`, `plbart`, `slides`) were far from the pins (best: ctxdecay, Py 3.12,
  torch 2.6.0, transformers 4.51.3, vllm 0.8.5, no fla), so a **new env** was built (Hung's choice):
  `/home/qle3/emse/envs/emse2026`, conda-forge Python 3.11, **torch 2.13.0+cu126** (Hung picked cu128 with cu126 as
  fallback; 2.13.0 has no cu128 wheel). transformers 5.19.0, fla-core / flash-linear-attention 0.6.0, triton 3.7.1,
  accelerate 1.15.0, bitsandbytes 0.50.2, datasets 5.1.0 and the rest exactly as pinned. **No vllm** (see blockers).
  `pip check` clean. Freeze: `/home/qle3/emse/logs/pip_freeze_lin2.txt`.
- Data: sha256 of `test/train/valid.jsonl` match the runbook (copied from the repo's ignored `data/base/`;
  14,997 / 299,967 / 10,000 rows).
- Models: Qwen3.5-2B-Base, Qwen2.5-Coder-1.5B, Qwen3.5-9B (A4 generator), granite-4.1-3b-base.
- Smoke + resume: qwen35-2b PASS (after the tee fix), granite41-3b FSDP PASS (smoke, diagnostics, resume). See Jobs.

## Phase 2.1 notes for GATE 2a (2026-10-26)
- A5: unchanged by yapf 0.39% (< 1%, pass); but 1.70% of clean functions are already 2-space indented (the most
  visible part of the style). Option: indent_width 3.
- A4/A4b insertion points are limited to the first 1000 characters, so the line survives the 512-token truncation.
  The generator sees the function with line numbers (needed for "before line {i}"), at most 4000 characters.
- A4 comments: varied and natural (top repeat 3/4096). Stored without '#' in some rows; insertion adds '# '.
- A4b: 81% valid; lines are formulaic UPPER_CASE constants (`DEFAULT_TIMEOUT = 30` 47/4096). Option: ask for a
  lowercase snake_case local. A 10% A4b run needs `--n_train` ≈ 42K (29,248 valid of 36K now).

## Compute estimate (from 0.6)
| model | h/epoch | h/training | trainings planned | GPU-h |
|---|---|---|---|---|

## Open questions / blockers
1. ~~N1: did the conference runs re-poison?~~ Resolved: no (Hung, 2026-10-25).
2. ~~Raw adaptive code~~ Resolved: rebuild it from `source_code` plus the renaming map taken from `processed_code` ↔
   `adv_code` (Hung, 2026-10-25). The AFRAIDOOR pipeline only produces token-form adversarial code, so no raw version
   exists (`prepare_adv_codesearch.py`; see notes F1).
3. ~~Re-run conference cells?~~ No; CodeBERT/CodeT5 are not re-run (Hung, 2026-10-25).
4. ~~Slurm template~~ Added by Hung, now `slurm/hazel_job_template.sh` with fixes: `module load anaconda3` → `conda`
   (anaconda3 isn't a module on Hazel, and since `set -e` comes after activation, the job would have run the
   system Python silently); activation check; `module load cuda` enabled (global rule). All drafts are rebased on it.
5. ~~Repo location~~ Keep `$SCRATCH/emse` (Hung). Remote: https://github.com/hunglequoc2001/emse-ss.git
   Now **private** (checked 2026-10-25). Push works over SSH with a repo deploy key (`~/.ssh/id_ed25519_emse`, write
   access); `origin` = `git@github.com:hunglequoc2001/emse-ss.git`.
6. ~~Environment~~ `$ENVS/emse`, rebuilt in place with Python 3.11 at step 0.2 (approved by Hung, 2026-10-25).
7. ~~Epochs~~ CodeBERT: 5 epochs (Hung, 2026-10-25; upstream default is 10). Qwen/Granite: keep the §4.8 guideline of
   3 epochs.
8. `$EMSE` and `$RS` aren't set in `~/.bashrc`; `$RS/emse` doesn't exist yet.
9. ~~[lin1] Env / data~~ resolved: torch 2.13.0+cu129 venv (Hung, 2026-10-26). Data was in `~/emse-ss/data/base/` (all 3 sha256 match) and is symlinked into `$EMSE/data/base/`. Hung approved deleting unused HF models (Mixtral-8x7B, Mistral-7B, starcoder2-3b, Llama-3.2-3B, Qwen2.5-Coder-1.5B-Instruct) and the xet/pip/uv caches; free space went from 122 to 261 GB.
10. ~~[lin2] torch CUDA build~~ Decided (Hung, 2026-10-26, option a): lin2 moves to cu129 to match lin1, **after** the
    running granite41-3b baseline, which finishes on cu126 (its results row is marked accordingly). The new env
    `/home/qle3/emse/envs/emse2026_cu129` is built and tested on driver 550 (matmul + fla GDN OK); apart from torch,
    its packages match the cu126 env. Switch `~/.emse_host.env` PYTHON when the baseline ends.
11. [lin2] vllm: plan (recommended to Hung, 2026-10-26): Hung upgrades the lin2 driver to ≥ 580 himself, ideally after
    the granite baseline (reboot; or Ctrl-C to checkpoint first). Then a separate generation-only env with Hazel's
    pins (torch 2.13.0+cu130, vllm 0.32.0) for A4/A4b; training stays on cu129. Pending Hung's driver upgrade.
12. [lin2] Ctrl-C during the ~2 min tokenization (before `finetune.py` installs its SIGUSR1 handler) kills the trainer
    with USR1 (exit 138) and the launcher says "training failed". Harmless (no state yet), but misleading.
13. [lin2] DEBUG `STEPS=1.3` on GPUs 0,1 was meant to run before granite's 0.7 run; granite started first (Hung
    approved), so the check waits until the baseline ends (~47 h) unless Hung pauses it.

### 2026-12-14 — pilot: summary-side SS representation on Qwen3.5-9B (Hung)
Qwen reps so far are input-code only (F5); CodeT5's conf_dec (teacher-forced on the summary) catches every new attack at 1%.
Pilot: `src/defense/extract_reps_target.py` reads hidden states at the summary tokens (mean / <eos>, L8/16/24/32) of the
poisoned model on prompt + summary, global SVD, Recall/NPV at 15% removal for k ∈ K_LIST. No retraining.
| date | job id | what | partition/GPU | state | notes |
| 12-14 | 2801811_[0-5] | reps_target: grammar/comment/noop/style 0.1%, fixed/adaptive 0.05% | gpu_partners short_gpu L40S | submitted | out: $EMSE/reps_target/…/detection.json |
