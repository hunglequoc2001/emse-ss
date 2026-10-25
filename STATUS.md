# STATUS
Current phase: 0 | Next gate: **0a (waiting for Hung)**

## Checklist
- [x] 0.1 repo notes  - [ ] 0.2 env  - [ ] 0.3 downloads  - [ ] 0.4 data
- [ ] 0.5 smoke test  - [ ] 0.6 timing  - [ ] 0.7 clean baselines  - [ ] GATE 0b
- [ ] 1.1 runner  - [ ] 1.2 three scenarios  - [ ] GATE 1a  - [ ] 1.3 small grid
- [ ] 1.3b chunked vs global SVD  - [ ] 1.4 screening validation  - [ ] 1.5 large subset  - [ ] GATE 1b
- [ ] 2.1 triggers  - [ ] 2.2 pilot  - [ ] GATE 2a  - [ ] 2.3 grid  - [ ] GATE 2b
- [ ] 3.1–3.4 rate prediction  - [ ] GATE 3
- [ ] Phase 4 (optional)

Drafted, not submitted: Slurm scripts for 0.3–0.7 (`slurm/`), env commands (`docs/phase0_commands.md`),
`src/defense/streaming_svd.py` (verbatim from §4.9) and its check, `src/defense/check_streaming_svd.py`.

## Jobs
| date | job id | what | partition/GPU | state | notes |
|---|---|---|---|---|---|
| — | — | none submitted this session | — | — | — |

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

**New issue N1 (important):** for Fixed/Grammatical, the SS script's data reader (`src/defense/_utils.py:322-411`)
poisons the already-poisoned data **again**, with a *different* trigger and a target without the final period. Those
extra ~rate×n samples aren't counted as poisons. This affects conference SS Recall/FPR for those attacks, if that's how
the paper's numbers were produced.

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

## Compute estimate (from 0.6)
| model | h/epoch | h/training | trainings planned | GPU-h |
|---|---|---|---|---|

## Open questions / blockers
1. **N1:** were the paper's Fixed/Grammatical SS numbers produced with the double-poisoning reader? Did CodeBERT/CodeT5
   *training* use the upstream CodeXGLUE/CodeT5 readers (no re-poisoning)?
2. **Raw adaptive code:** `adv_code` is tokenized. Is it OK to rebuild raw adaptive code by extracting the renaming map
   (`processed_code` ↔ `adv_code`) and applying it to `source_code` with a tokenize-based renamer? Or does Hung have
   the raw AFRAIDOOR output?
3. **GATE 0a question:** re-run a small set of conference cells (CodeBERT and CodeT5 × 3 attacks at 1%) with the new
   pipeline (global SVD, pooled ASR-D, smoothed BLEU-4)? Note: CodeT5 would use `[-1]`, and Fixed/Grammatical would be
   poisoned once (N1), so these are not exact reproductions anyway.
4. `slurm/hazel_job_template.sh` hasn't been provided; a draft placeholder is in its place.
5. Repo location: the runbook says `$SCRATCH/projects/emse-ss`, but this repo is `$SCRATCH/emse` (= `$EMSE`), so
   data/, runs/, reps/ and logs/ would live inside the working tree (gitignored). Keep it, or move the code? There's
   also no git remote yet; pushing needs a **private** GitHub repo.
6. Environment: the runbook says `$ENVS/emse2026` (Python 3.11); the global CLAUDE.md names `$ENVS/emse` (exists,
   Python 3.9, empty). Which one?
7. Confirm the CodeBERT/CodeT5 hyperparameters were the upstream defaults (CodeBERT lr 5e-5, bs 32, 10 epochs; CodeT5
   lr 5e-5, bs 48, 15 epochs, patience 2; both 256/128 lengths, beam 10).
8. `$EMSE` and `$RS` aren't set in `~/.bashrc`; `$RS/emse` doesn't exist yet.
