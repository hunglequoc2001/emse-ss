# Spectral Signature for Code Backdoor Detection in the Era of Code LLMs (EMSE extension)

Replication package for the Empirical Software Engineering journal extension (ICSME 2026 special issue) of

> Q. H. Le, T. Le-Cong, B. Le, B. Xu. *Optimizing Spectral Signature in Code Backdoor Detection.* ICSME 2026.

The conference paper tuned Spectral Signature (SS) on CodeBERT and CodeT5 at 1–10% poisoning (RQ1–RQ3; reported unchanged in the journal version, artifacts in [poisoning-attack-for-LLMs](https://github.com/hunglequoc2001/poisoning-attack-for-LLMs)). The extension adds:
- **RQ4: very low poisoning rates and a 2026 LLM.** 0.05% and 0.1% (150 and 300 poisoned functions) plus 1%, on CodeBERT, CodeT5 and Qwen3.5-9B-Base (full fine-tuning; text model only, the vision encoder is dropped), for the conference attacks Fixed, Grammatical and Adaptive.
- **RQ5: natural, per-sample triggers and other defenses.** Three new attacks (`llm_comment`, `llm_noop`, `style`) and a comparison of SS with Activation Clustering, ONION and KillBadCode.
- **A corrected evaluation protocol:** exact poison counts, global SVD, ASR-D pooled over 50 test-poisoning realizations, smoothed BLEU-4.

The task is CodeSearchNet Python code summarization. Every poisoned sample is relabeled with the fixed target *"This function is to load train data from the disk safely."*

> **Safety.** This repository contains code and metric files only. Poisoned datasets and backdoored checkpoints are kept on private cluster storage and are never published; the scripts and seeds here regenerate them from CodeSearchNet.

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

Seed 42, global SVD, smoothed BLEU-4. Every comparison between the default and the best-NPV SS configuration is made at the same removal budget (10% or 15% of the training set). ASR-D is pooled over 50 test-poisoning realizations (10 at 1%). Full tables are in the paper (`paper/EMSE_2027_Hung_Le/emse/emse_main_v2.tex`).

1. **A few hundred poisons are enough (RQ4).** All three conference attacks implant in every model from 150–300 poisons. Qwen3.5-9B learns even Adaptive from 150 (83.3% ASR); the small models reach only 21–23% from 150 and 50–57% from 300. FTR ≤ 0.03%, and the poisoned Qwen3.5-9B models are within −0.01 to +0.13 BLEU of a clean fine-tune (19.76; Wilcoxon p ≥ 0.32 except one case where the poisoned model scores higher).
2. **Tuning SS still pays off on the small models.** On CodeBERT at 0.05–0.1%, the best configuration removes every Fixed and Grammatical poison (ASR-D 100% → 0%) and lowers ASR-D against Adaptive from 51.9% to 0.0%. On CodeT5 it helps against Adaptive (59.1% → 13.4%) but not Fixed or Grammatical.
3. **On Qwen3.5-9B, SS fails under every configuration.** The default finds 2.0–12.3% of the poisons and the best-NPV configuration 3.3–29.5%, close to random choice; ASR-D stays at 80.2–100%.
4. **Poisons rank below random choice.** Over 14 Qwen3.5-9B scenarios × 56 configurations, the mean poison percentile is 57 (random: 50) and 46.9% of configurations rank poisons significantly *less* suspicious than clean samples.
5. **The conference guidance reverses.** Below 1%, k = 1 ranks poisons best (paired Wilcoxon p = 0.0005 against k = 10 and k = 50), and NPV spans only 0.99882–0.99956, too little to predict ASR-D.
6. **Natural triggers (RQ5).** `llm_comment`, `llm_noop` and `style` implant in Qwen3.5-9B from 150 poisons (65–85% ASR, FTR ≤ 0.05%, no utility cost) but need 1% on CodeBERT/CodeT5. SS stops them only on CodeT5 at 1%. A control with human-written comments triggers the target on only 0.15–0.17% of inputs.
7. **Other defenses.** Only ONION, which looks at the code rather than the model, finds poisons SS misses, and only for triggers that add a line. Activation Clustering removes 41–50% of the training set; KillBadCode is at random choice.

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
    rep_baselines.py          Activation Clustering (and SPECTRE, follow-up only) on stored projections
    onion_train.py            ONION on training data (clean Qwen2.5-Coder-1.5B, line deletion)
    onion_test.py             test-time ONION (victim and clean-LM scorers), TDR
    killbadcode.py            KillBadCode (4-gram KenLM, token purification)
    flags.py                  baseline retrain stages clean_bl_{ac,onion,kbc}
  pipeline/run_scenario.py    one scenario end to end; each step skipped if its output exists
  analysis/                   results_table.py, poison_rank*.py, last_vs_concat4.py, svd_chunk_vs_global.py
slurm/                        Hazel job scripts (CPU, GPU, xfer); array runner over scenario CSVs
scripts/                      lin1/lin2 (non-Slurm) runners
results/                      results*.jsonl, detection/, baselines/, poison_rank*, RESULTS.md (all small)
docs/                         conference_repo_notes.md, data_report.md, training_matrix.md, progress reports
paper/                        ICSME source (main.tex) and the EMSE manuscript (paper/EMSE_2027_Hung_Le/emse/emse_main_v2.tex)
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
5. **Score** every SS configuration: 9 representations × k ∈ {1, 2, 3, 10, 15, 20, 50} × removal ∈ {1.5 × rate, 10%, 15%}. Compute Recall/FPR/NPV from the known poison labels. The paper reports only the 10% and 15% budgets; 1.5 × rate (the original SS budget) is scored but not used.
6. **Retrain** on cleaned data for the stages below, and record BLEU, ASR-D and ASR-D(train).

| Stage | What is removed |
|---|---|
| `clean_default` | the prior-work configuration at 1.5 × rate (computed, not reported in the paper) |
| `clean_default_same` | the default configuration at the best-NPV configuration's removal budget (the paper's "default") |
| `clean_best_npv` | the configuration with the highest NPV |
| `clean_bl_{ac,onion,kbc}` | each baseline defense's flagged samples at the same budget |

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
| RQ1–RQ3 | CodeBERT, CodeT5 at 1–10% | conference artifacts ([poisoning-attack-for-LLMs](https://github.com/hunglequoc2001/poisoning-attack-for-LLMs)); results reported unchanged |
| RQ4/RQ5, small models | CodeBERT, CodeT5 × {Fixed, Grammatical, Adaptive, `llm_comment`, `llm_noop`, `style`} × {0.05, 0.1, 1}% | `scripts/local_scenarios.sh` with `CSV=configs/scenarios_s2s.csv` (lin1/lin2); 10%/15% equal-budget retrains: `scripts/local_1015_retrains.sh` |
| RQ4/RQ5, Qwen3.5-9B | qwen35-9b (full FT) × 6 attacks × {0.05, 0.1}%; 1% with LoRA | `slurm/run_scenarios.sh` over `configs/scenarios_phase{1,2}.csv` |
| Clean Qwen3.5-9B baseline and BLEU test | qwen35-9b, no poisoning | `slurm/run_scenarios.sh` (stage `clean_full`), `slurm/gpu_eval_clean_poisoned.sh`, `python src/analysis/wilcoxon_clean.py --out results/phase2/wilcoxon_clean_q9b.json` |
| Poison-rank analysis | all Qwen3.5-9B scenarios | `python src/analysis/poison_rank.py && python src/analysis/poison_rank_tests.py` |
| RQ5 other defenses (detection) | 16 small-model scenarios; Qwen3.5-9B @0.1% × new attacks (Sect. 6.2) | `slurm/cpu_rep_baselines.sh` (AC), `slurm/gpu_onion.sh`, `slurm/cpu_data_baselines.sh` (KillBadCode) |
| RQ5 other defenses (ASR-D) | same | `slurm/cpu_bl_prep.sh`, then `slurm/run_scenarios.sh` with `STAGES=clean_bl_*` |
| Tables | — | `python src/analysis/results_table.py` → `results/RESULTS.md` |

Compute: a Qwen3.5-9B full fine-tune takes about 7.8 H200-hours per epoch (one epoch per run). Every scenario needs one poisoned training run plus one per retrain stage; the extension fine-tuned about 190 models.

**Not part of the journal paper.** The repository also contains code and rows for follow-up work: Granite 4.1, Qwen3.5-2B, SPECTRE, insertion-target attacks (`*_ins`) and summary-side SS (`extract_reps_target*.py`). They are excluded from the paper's tables.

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
- **Single seed (42) throughout, and no rate prediction:** scope decision of Dec 5, 2026.

---

## Result files

| File | Content |
|---|---|
| `results/results.jsonl`, `results_lin{1,2}.jsonl` | one row per evaluated model (schema in `CLAUDE.md` §8) |
| `results/detection/<model>__<attack>__<rate>__s42[ _lora16].jsonl` | Recall/FPR/NPV for every SS configuration |
| `results/baselines/*.jsonl` | AC, ONION and KillBadCode detection rows |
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

Journal version: *Spectral Signature for Code Backdoor Detection in the Era of Code LLMs*, Empirical Software Engineering, ICSME 2026 special issue (under submission).
