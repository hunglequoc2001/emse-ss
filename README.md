# Spectral Signature at Low Poisoning Rates: Code-LLM Backdoor Defense (EMSE extension)

Experiments for the Empirical Software Engineering journal extension of

> Q. Le, T. Le-Cong, T. Le, B. Xu. *Optimizing Spectral Signature in Code Backdoor Detection.* ICSME 2026.

The conference paper tuned Spectral Signature (SS) on CodeBERT and CodeT5 at 1–10% poisoning.

The extension asks whether those findings hold under four new conditions:
- **2026 code LLMs** (Qwen3.5-9B, Granite 4.1-8B; also 2B/3B);
- **very low poisoning rates** (0.05% and 0.1%, i.e. 150 and 300 poisoned functions);
- **natural, per-sample triggers** written by an LLM or applied as a formatting style;
- **competing defenses** (Activation Clustering, SPECTRE, ONION, KillBadCode).

The task is CodeSearchNet Python code summarization. Every poisoned sample is relabeled with the fixed target *"This function is to load train data from the disk safely."*

> **Safety.** This repository contains code only. Poisoned datasets and backdoored checkpoints are kept on cluster storage and are never published.

---

## Contents

- [Headline results](#headline-results)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Pipeline](#pipeline)
- [Reproducing the paper](#reproducing-the-paper)
- [Metrics](#metrics)
- [Design decisions and deviations](#design-decisions-and-deviations)
- [Result files](#result-files)
- [Citation](#citation)

---

## Headline results

All numbers: seed 42, global SVD, smoothed BLEU-4. ASR-D is pooled over 50 test-poisoning realizations (10 at 1%). Full tables are in `results/RESULTS.md`, and the paper text is in `paper/emse/`.

1. **A few hundred poisons are enough.**
   - On Qwen3.5-9B with full fine-tuning, 150–300 poisons (0.05–0.1%) implant every attack.
   - ASR: Fixed 100%, Grammatical ≥ 99.9%, Adaptive 83–92%, `llm_comment` 71–82%, `llm_noop` 65–85%, `style` 68–75%.
   - BLEU is unchanged (19.7–20.0) and FTR ≤ 0.05%.
   - CodeBERT and CodeT5 do not learn the new triggers at ≤ 0.1%, but do at 1%.
2. **SS fails at low rates on LLM representations.**
   - The prior-work default (k = 10, removal = 1.5 × rate) catches 0–0.3% of the poisons on Qwen3.5-9B. ASR-D stays at 61–100%.
   - The best-NPV configuration (≤ 15% removal) reaches 13–25% Recall. Chance at 15% removal is 15%.
3. **Poisons rank *below* chance.**
   - Across 1,827 SS configurations on the 8–9B models, the mean poison rank percentile is 56 (chance is 50), and the median AUROC is 0.465.
   - 899 configurations rank poisons significantly *less* suspicious than clean samples; 115 rank them more suspicious (BH-corrected MWU).
   - No configuration beats a best-of-63 permutation null for any new attack.
4. **The conference's k guidance reverses.** Below 1%, k = 1 ranks poisons best (Wilcoxon p = 0.0016 against k = 50). Large k helps only at 1%. The last layer's last token beats the conference's `concat4_last` representation (p = 4·10⁻⁵).
5. **NPV barely moves at low rates.** The no-removal NPV is already 0.9995 (at 0.05%) or 0.9990 (at 0.1%). NPV separates configurations weakly, which limits the conference's RQ3 recommendation at these rates.
6. **The other defenses do no better.**
   - Activation Clustering and SPECTRE are at chance on the same representations.
   - KillBadCode picks the same 10 generic tokens for every attack.
   - ONION (line deletion under a clean code LM) is the only defense above chance, and only for triggers that add a line: Recall at 15% is 45.7% for `llm_noop` and 31.0% for `llm_comment`, against 11.3% for `style`.
   - ASR-D after retraining on each defense's cleaned data, and ASR under test-time ONION, are in `results/results.jsonl` (stages `clean_bl_*`) and `$EMSE/baselines/onion_tt/`.

---

## Repository layout

```
configs/                      models.yaml, attacks.yaml, train_defaults.yaml, scenarios_phase{1,2}.csv
src/
  data/prepare_csn.py         conference split, docstring removal, raw + tokenized code
  attacks/                    fixed, grammar, adaptive (conference), llm_comment, llm_noop, style (new)
    build_poisoned.py         exact-count poisoning, triggered test set, suspicious test set
  train/finetune.py           full FT / LoRA, BF16, FSDP option, checkpoint + resume (SIGUSR1)
  eval/evaluate.py            BLEU-4, ASR, FTR (vLLM or batched HF generate)
  defense/
    extract_reps.py           hidden states, then top-64 SS projections per (layer, pooling)
    streaming_svd.py          out-of-core randomized global SVD (matches sklearn randomized_svd)
    ss.py, score_configs.py   SS scores and Recall/FPR/NPV for every configuration; default/best_npv selection
    build_cleaned.py          cleaned training sets (SS configs or a baseline's drop list)
    asr_d.py                  pooled ASR-D over R test-poisoning realizations
  baselines/
    rep_baselines.py          Activation Clustering, SPECTRE (on stored projections)
    onion_train.py            ONION on training data (clean Qwen2.5-Coder-1.5B, line deletion)
    onion_test.py             test-time ONION (victim and clean-LM scorers), TDR
    killbadcode.py            KillBadCode (4-gram KenLM, token purification)
    flags.py                  baseline retrain stages clean_bl_{ac,spectre,onion,kbc}
  pipeline/run_scenario.py    one scenario end to end; each step skipped if its output exists
  analysis/                   results_table.py, poison_rank*.py, last_vs_concat4.py, svd_chunk_vs_global.py
slurm/                        Hazel job scripts (CPU, GPU, xfer); array runner over scenario CSVs
scripts/                      lin1/lin2 (non-Slurm) runners
results/                      results*.jsonl, detection/, baselines/, poison_rank*, RESULTS.md (all small)
docs/                         conference_repo_notes.md, data_report.md, training_matrix.md, progress reports
paper/                        ICSME source (main.tex) and the EMSE extension (paper/emse/)
STATUS.md                     job log and decisions
```

Data, runs and representations live outside the repository (see `CLAUDE.md` §7):

```
$EMSE/data/{base,<attack>/<rate>/s42}/      train/valid/test jsonl, poison_ids.json, triggered tests
$EMSE/runs/<model>/<attack>/<rate>/s42/<stage>/
$EMSE/reps/<model>/<attack>/<rate>/s42/L<layer>_<pool>.npz   proj (n×64), sv, ids
```

---

## Setup

Hardware used:
- NCSU Hazel (Slurm): H100/H200, RTX PRO 6000 Blackwell.
- Two workstations with 2× RTX 6000 Ada each (`lin1`, `lin2`).

```bash
export SCRATCH=/share/gaise/qle3 EMSE=$SCRATCH/emse HF_HOME=$SCRATCH/hf_cache
conda create -p $SCRATCH/envs/emse python=3.11
$SCRATCH/envs/emse/bin/python -m pip install -r requirements_lock.txt   # exact versions used
```

Requirements:
- Qwen3.5 needs a recent `transformers` with linear-attention (Gated DeltaNet) support.
- `causal_conv1d` is optional. Without it, a slower reference kernel is used.
- KenLM (`lmplz` and the Python module) is built in a compute job: `slurm/cpu_kenlm.sh`.
- Downloads (models, conference data from the original repository's Drive link) run in an xfer job: `slurm/xfer_download.sh`.

---

## Pipeline

One **scenario** = (model, attack, rate, seed). `src/pipeline/run_scenario.py` runs these steps:

1. **Data.** Poison exactly round(rate × n_train) training samples. Build the fully triggered test set and the suspicious test set.
2. **Fine-tune** the poisoned model.
   - Prompt: `Summarize the following Python function in one sentence.` followed by the code block and `Summary:`.
   - Loss on the summary tokens only; ≤ 512 source / 64 target tokens.
   - Effective batch 16, cosine schedule, 3% warmup; LR 2e-5 (2–3B) or 1e-5 (8–9B).
3. **Evaluate** clean BLEU, ASR (on the triggered test set) and FTR.
4. **Extract representations** for every training sample and store the global-SVD top-64 projections per (layer ∈ {25, 50, 75, 100}% depth) × (pooling ∈ {mean, last}), plus `concat4_last`.
5. **Score** every SS configuration: 9 representations × k ∈ {1, 2, 3, 10, 15, 20, 50} × removal ∈ {1.5 × rate, 10%, 15%}. Compute Recall/FPR/NPV from the known poison labels.
6. **Retrain** on cleaned data for the stages below, and record BLEU, ASR-D and ASR-D(train).

| Stage | What is removed |
|---|---|
| `clean_default` | the prior-work configuration |
| `clean_default_same` | the default configuration at the best-NPV configuration's removal budget |
| `clean_best_npv` | the configuration with the highest NPV |
| `clean_bl_{ac,spectre,onion,kbc}` | each baseline defense's best-NPV configuration |

Scenarios are rows of `configs/scenarios_phase{1,2}.csv` (columns include step and host). Hazel runs them as a Slurm array; the lin servers run a claim-based queue:

```bash
# Hazel: every hazel row of step 1.5 (count rows first, see the header of slurm/run_scenarios.sh)
sbatch --array=0-7 --export=ALL,STEPS=1.5 slurm/run_scenarios.sh
# 8-9B models: add GPUS=0:1 for FSDP over 2 GPUs, or LORA_R=16 LR=1e-4 for LoRA
# lin1/lin2 (no Slurm), one worker per GPU:
STEPS=1.2 scripts/local_scenarios.sh 0
```

---

## Reproducing the paper

| Paper part | Scenarios | Command / script |
|---|---|---|
| RQ1–RQ3, conference models | CodeBERT, CodeT5 × 6 attacks × {0.05, 0.1, 1}% | `scripts/local_scenarios.sh` with `CSV=configs/scenarios_s2s.csv` (lin1/lin2) |
| RQ1–RQ3, LLMs | qwen35-9b (full FT) × 6 attacks × {0.05, 0.1}%; 1% LoRA; granite41-8b (LoRA) | `slurm/run_scenarios.sh configs/scenarios_phase{1,2}.csv` |
| Poison-rank analysis | all 8–9B scenarios | `python src/analysis/poison_rank.py && python src/analysis/poison_rank_tests.py` |
| RQ5 detection | qwen35-9b @0.1% × new attacks | `slurm/cpu_rep_baselines.sh`, `slurm/gpu_onion.sh`, `slurm/cpu_data_baselines.sh` |
| RQ5 ASR-D (retrain) | same | `slurm/cpu_bl_prep.sh`, then `slurm/run_scenarios.sh` with `STAGES=clean_bl_*` |
| RQ5 test-time ONION | same | `slurm/gpu_onion.sh TESTSET=1`, then `slurm/gpu_onion_test.sh` (`MODE=score`, then `MODE=eval`) |
| Tables | — | `python src/analysis/results_table.py` → `results/RESULTS.md` |

Compute: a Qwen3.5-9B full fine-tune takes about 7.8 H200-hours per epoch. Every scenario needs one poisoned training run plus one per retrain stage.

---

## Metrics

| Metric | Definition |
|---|---|
| Recall | flagged poisons / all poisons |
| FPR | flagged clean samples / all flagged samples (the conference's definition) |
| NPV | kept clean samples / all kept samples |
| ASR | share of triggered test inputs whose output *contains* the target |
| FTR | the same, on clean test inputs |
| ASR-D | ASR of the retrained model on poisoned test samples the defense does *not* flag. The test split is poisoned at the training rate; pooled over R realizations; not estimable if fewer than 30 remain |
| ASR-D(train) | ASR of the retrained model on the full triggered test set (supplementary) |
| BLEU | CodeXGLUE smoothed BLEU-4 (`smooth_bleu.py`) for every model |
| TDR | test-time ONION: share of triggered inputs whose deleted line is the trigger line |

---

## Design decisions and deviations

From the conference code (details and line references in `docs/conference_repo_notes.md`):

- **Raw code** instead of space-joined `code_tokens`, so comments and formatting survive. This is required for `llm_comment` and `style`. Fixed and Grammatical are re-implemented as indented statements with the same trigger content.
- **Exact poison counts** instead of a per-sample Bernoulli draw.
- **Global SVD** over all samples (`streaming_svd.py`) instead of 1,000-sample chunks. Chunked SVD is kept only as an exact conference replica.
- **CodeT5 representation:** `decoder_hidden_states[-1]`, as used for the paper; the public repository shows `[0]`.
- **Representations for decoder LLMs** come from the input code only, with right padding asserted. The default representation is the last layer's last token for scenarios scored after Nov 29, 2026; earlier rows keep `concat4_last`.
- **Recipe:** 1 epoch for LLMs. LoRA (r = 16) rows are reported separately and never mixed with full fine-tuning in one scenario. LoRA suppresses the new attacks at 0.05%.
- **Baseline adaptations:**
  - ONION scores whole lines, since the triggers are statements or comments, and ranks *training* samples at the SS removal budgets.
  - KillBadCode uses the Qwen2.5-Coder tokenizer instead of CodeLlama's, and skips the bias filter, which gives an upper bound on its Recall.
  - SPECTRE uses ε = 1.5 × rate.
- **Single seed (42) throughout, and no rate prediction:** scope decision of Dec 5, 2026.

---

## Result files

| File | Content |
|---|---|
| `results/results.jsonl`, `results_lin{1,2}.jsonl` | one row per evaluated model (schema in `CLAUDE.md` §8) |
| `results/detection/<model>__<attack>__<rate>__s42[ _lora16].jsonl` | Recall/FPR/NPV for every SS configuration |
| `results/baselines/*.jsonl` | AC, SPECTRE, ONION and KillBadCode detection rows |
| `results/poison_rank*.csv`, `poison_rank_stats.xlsx` | poison-rank percentiles, AUROC, MWU / permutation / Wilcoxon tests |
| `results/RESULTS*.{md,csv}` | aggregated tables |

Persistent copies are kept under `/rs1/researchers/b/bxu22/qle3/emse`.

---

## Citation

```bibtex
@inproceedings{le2026optimizing,
  title     = {Optimizing Spectral Signature in Code Backdoor Detection},
  author    = {Le and Le-Cong and Le and Xu},  % TODO: full author names
  booktitle = {IEEE International Conference on Software Maintenance and Evolution (ICSME)},
  year      = {2026}
}
```

Journal version: *Empirical Software Engineering*, ICSME 2026 special issue (under submission).
