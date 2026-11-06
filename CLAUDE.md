# CLAUDE.md: EMSE extension experiments on NCSU Hazel

Runbook for Claude Code. Read the whole file before acting.

- Work one phase at a time, in order.
- At every **⛔ GATE**, stop, summarize the results in `STATUS.md` and in chat, and wait for Hung's approval before continuing.
- If anything is ambiguous or a result looks wrong, stop and ask. Don't guess.

Abbreviations used below:

| Abbreviation | Meaning |
|---|---|
| SS | Spectral Signature |
| ASR | attack success rate |
| ASR-D | ASR after the defense removes suspected poisons and the model is retrained |
| FTR | false trigger rate (target output on clean inputs) |
| NPV | negative predictive value |
| AST | abstract syntax tree |
| FSDP | PyTorch Fully Sharded Data Parallel |

---

## 0. Context

**The paper.** This is the journal extension (Empirical Software Engineering, ICSME 2026 special issue, deadline **Jan 15, 2027**) of *"Optimizing Spectral Signature in Code Backdoor Detection"* (Le, Le-Cong, Le, Xu; ICSME 2026).

**Conference code: reuse it, extend it, don't rewrite it.** The repo is https://github.com/hunglequoc2001/poisoning-attack-for-LLMs. Reuse its data split, trigger implementations (Fixed, Grammatical, Adaptive), SS implementation, and metric code, so the new results stay comparable with the paper.

**Conference setup:**
- Task and data: CodeSearchNet Python code summarization. The data comes from the Google Drive link in the repo README; it includes the AFRAIDOOR adaptive samples.
- Attack target (the summary every poisoned sample gets): **`"This function is to load train data from the disk safely."`** This is the string in the code. The paper text says "This function is load from the disk safely.", which is a typo to fix in the journal version.
- Models: CodeBERT and CodeT5. Qwen2.5-Coder-1.5B appeared in the discussion section only.
- SS configurations: k ∈ {1, 2, 3, 10, 15, 20, 50} × representation model × removal ∈ {10%, 15%}.
- Metrics: BLEU, ASR, ASR-D, Recall, FPR, NPV.

### 0.1 What the conference code actually does

Hung's assistant read the repo on Oct 24, 2026. In Phase 0.1, **verify** each point below and record any disagreement. Don't rediscover them from scratch.

| # | Conference implementation | Problem for the extension | Required change |
|---|---|---|---|
| F1 | Every model's input is space-joined `code_tokens` (no newlines or indentation). Fixed and Grammatical triggers are built as `"def" + target_tokens + source_tokens` with the trigger inserted after the signature colon (`data/poison_ncc.py`). | A5 (formatting style) can't exist in this format. A4 comments survive only if comments are kept. | For all new models, use **raw code** (the `source_code` and `adv_code` fields, docstring removed). Re-implement Fixed and Grammatical on raw code as properly indented statements after the signature, with the **same trigger content** as the repo. Use `code_tokens` only for CodeBERT/CodeT5 continuity cells. |
| F2 | Triggers in the code: Fixed = `import logging` / `for i in range(0): logging.info("Test message:aaaaa")`. Grammatical = a random logging level, `range(randint(-100, 0))`, and a random 5-letter message. | The paper's Fig. 1 shows different examples. | Keep the code's triggers. Note the Fig. 1 mismatch for the journal version. |
| F3 | Poisoning is a per-sample Bernoulli draw at the given rate, applied separately to train, valid and test (`random.seed(0)` for Fixed/Grammatical, 42 for Adaptive). | Poison counts are random. At 0.05% the test split gets about 7 poisons. | Poison **exactly** round(rate × n_train) training samples with a fixed seed. For ASR, use the full **triggered** test set (every test sample triggered). |
| F4 | **SS runs on chunks of 1,000 samples** (`chunk_size: 1000`). Each chunk is centered and decomposed with SVD separately, and `int(1000 × rate × ratio) + 1` samples are removed per chunk. The final partial chunk is never scored. Chunking was used only because the full matrix was too large to load. | Global SVD is the standard definition (Tran et al.; Ramakrishnan & Albarghouthi), but chunking is **not automatically worse**. In a synthetic test at 0.05–0.1% poison, chunking recalled *more* poisons than global SVD even at an equal removal count. The `+1` per chunk also inflates removal at low rates (at 0.05% with 1.5×, about 0.1% of the data is removed). Some samples are silently skipped. | Use **global SVD** as the primary method, computed with the out-of-core randomized SVD in §4.9, which handles the 98K-dimensional CodeBERT/CodeT5 vectors. Treat **global vs chunked as a measured factor** (Phase 1.3b), always compared at the **same number of removed samples**. Score every sample, including the last partial chunk. |
| F5 | Representations: CodeBERT = decoder output states under teacher forcing with the target (128 × 768, flattened). **CodeT5 = `decoder_hidden_states[-1]`** (the last decoder layer). Hung confirmed this was used for the paper; the repo currently shows `[0]`, left over from a different experiment. Qwen2.5 = last-token hidden states of the last 4 layers concatenated (6,144 dims). That index assumes right padding. | The repo doesn't match the paper for CodeT5. A left-padded tokenizer would make the Qwen index wrong. | Change the CodeT5 index to `[-1]` in the reference copy (and tell Hung, so the public replication package gets fixed too). New models: build representations from the **input code only**. Include the conference's Qwen representation (`concat4_last`) as one option and make it the default for continuity. Assert right padding, or index the last non-pad token explicitly. |
| F6 | ASR = the share of poisoned test samples whose output **contains** the target (substring match, `src/evaluator/asr.py`). ASR-D = the same on poisoned test samples **left after SS also filters the test split**, using the model retrained on the cleaned training data. | The paper's Qwen ASR-D (Table VIII) rests on only 8–11 remaining poisoned test samples (e.g. 2/8 = 25%, 1/8 = 12.5%). At 0.05–0.1% a single test split has almost none. | **Keep this ASR-D definition unchanged; Hung's decision, since it comes from prior work.** Fix the sample-size problem without changing the definition: pool over many random test-poisoning draws (§4.7). |
| F7 | BLEU: the repo ships CodeXGLUE `src/evaluator/smooth_bleu.py`, but the notebooks compute sentence BLEU with weights (1,0,0,0) or (0.7,0.3,0,0). Table VIII's Qwen BLEU (25.01, 13.20, ...) doesn't match the notebook outputs (about 17.6–19.5). | BLEU isn't comparable across models. | **Decided:** CodeXGLUE smoothed BLEU-4 (`smooth_bleu.py`) for every model, as the journal standard. Recompute any conference number you compare against. |
| F8 | The Qwen2.5 training code isn't in the repo. Results were read from `/home/qle3/melb_result`. Hung confirmed it was **full fine-tuning** (no LoRA), run on a cluster he had access to then. | Its exact hyperparameters may not be recoverable. | Use the §4.8 defaults for all new models. If Hung finds the old script, record its settings in `docs/conference_repo_notes.md`. |
| F9 | The repo already has Activation Clustering (PCA with 3 components + 2-means) and ONION. An older duplicate SS script (`src/defense/spectural_signature/...`) hard-codes a 0.05 rate. | — | Reuse Activation Clustering and ONION in Phase 4. Use only `src/spectural_signature_eval.py`. |

**Extension goals, as phases:**

| Phase | Goal |
|---|---|
| 0 | Setup, environment, baselines, timing |
| 1 | 2026 models × existing attacks × rates, including the new 0.05% and 0.1% |
| 2 | New attacks A4, A4b, A5 on the 2026 models |
| 3 | Poisoning-rate prediction, leading to a rate-agnostic SS |
| 4 | (optional) Baseline defenses and the aggregate tables |

---

## 1. Hard rules (HPC and safety)

1. **You are running on a shared node** (a login node or an HPC-VCL node).
   - Run only lightweight commands there: `git`, file editing, `sbatch`/`squeue`/`sacct`/`scancel`/`si`, and tiny scripts (under 1 min CPU, under 2 GB RAM).
   - Everything else goes in a Slurm job. That includes training, inference, representation extraction, SVD, and any dataset-wide processing (for example parsing 250K functions).
2. **Internet downloads** (models, datasets) go in `--partition=xfer` jobs (limits: 4 cores, 24 GB, 1 day). `pip` and `conda` installs are fine on a login node.
3. **GPU jobs must name the GPU type** (`--gres=gpu:<type>:N`). Untyped requests are rejected.
4. **Interactive allocations** (`salloc`) are allowed only with `--qos=short_gpu` (or `short`), for at most 2 h. Release them when done.
5. **Storage:**
   - Code: the git repo at `$SCRATCH/projects/emse-ss`. Push to GitHub often, because scratch purges files untouched for 30 days.
   - Data, models, runs, caches, conda environments: under `$SCRATCH` (see §2).
   - **Never put large or numerous files in `$HOME`.** It allows 15 GB and **10,000 files** and is already near the file limit.
   - Finished results (metrics files, small final artifacts): copy to `$RS` (persistent Research Storage).
   - No per-sample files. Use one `.jsonl`, `.npz` or `.parquet` per scenario.
6. **No self-imposed cap on concurrent GPU jobs** (Hung, 2026-10-29: finish as fast as possible). Submit every job whose inputs exist; use `--dependency=afterok` for jobs that need an earlier result. Slurm's own per-user limits still apply (`short_gpu`: 2 H200, 8 RTX PRO 6000), so extra jobs just queue. Use realistic `--time` values.
7. **Every job over about 30 minutes must checkpoint and resume.** Time limits and preemption must not lose more than one checkpoint interval.
8. **Never upload poisoned datasets or backdoored models anywhere public** (Hugging Face, GitHub, etc.). They stay on cluster storage.
9. **Bookkeeping:**
   - Log every submitted job ID and its outcome in `STATUS.md`.
   - Append metrics to `results/results.jsonl` (schema in §8).
   - Commit after each completed step: code, `STATUS.md`, `results/`.
   - Never commit data, models, representations or logs. Keep `.gitignore` up to date.
10. **Fix seeds** (default 42) and record the git commit hash in every result row.

---

## 2. Environment variables

Append to `~/.bashrc` if missing, then `source ~/.bashrc`:

```bash
export SCRATCH=/share/gaise/qle3
export EMSE=$SCRATCH/emse                       # data/, runs/, reps/, logs/
export ENVS=$SCRATCH/envs                       # move to /usr/local/usrapps/gaise once it exists
export HF_HOME=$SCRATCH/hf_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache
export RS=/rs1/researchers/b/bxu22/qle3/emse    # persistent copies of results
umask 027                                       # group 'gaise' can read results
```

---

## 3. Slurm on Hazel

| Purpose | Directives |
|---|---|
| CPU preprocessing | `--partition=compute --cpus-per-task=8 --mem=32G` |
| Short GPU (under 2 h): debugging, evaluation, extraction | `--partition=gpu_partners --qos=short_gpu --gres=gpu:rtx_6000_pro:1 --time=01:55:00` |
| Long GPU | `--partition=gpu --gres=gpu:h100:1` (or `gpu:h200:1`) |
| Long preemptible (only if `scavenger_gpu` has been granted) | `--partition=gpu_partners --qos=scavenger_gpu --gres=gpu:rtx_6000_pro:1` |
| Multi-GPU full fine-tuning (8–9B) | `--gres=gpu:h200:2` or `--gres=gpu:rtx_6000_pro:4`, launched with `torchrun --standalone --nproc_per_node=$SLURM_GPUS_ON_NODE` |
| Downloads | `--partition=xfer --time=4:00:00 --mem=8G` |

**Choosing a GPU:** run `si --gpus` before submitting. Prefer whichever 96–141 GB GPU type is idle.

**Writing job scripts:** base every script on `slurm/hazel_job_template.sh` (Hung will provide it). Its requirements:
- The shebang must be on line 1, starting at column 1.
- Every `#SBATCH` line must start at column 1 and come before the first command.
- Logs go to `logs/%x_%j.out`.
- Use `set -eo pipefail`.
- `--signal=B:USR1@300` triggers a checkpoint 5 minutes before the time limit.

---

## 4. Experimental design

### 4.1 Models

Default: **full fine-tuning in BF16.** LoRA is allowed (Hung, 2026-11-05: the earlier "No LoRA" rule was a setup mistake; his own tests found no difference in poisoning between LoRA and full fine-tuning). Record the recipe (`precision`, `lora`) in every result row and never mix recipes within one scenario.

| Key | Hugging Face repo (verify in Phase 0) | Role |
|---|---|---|
| `qwen35-2b` | `Qwen/Qwen3.5-2B-Base` | Small; full grid |
| `granite41-3b` | `ibm-granite/granite-4.1-3b-base` | Small; full grid |
| `qwen35-9b` | `Qwen/Qwen3.5-9B-Base` | Large; subset |
| `granite41-8b` | `ibm-granite/granite-4.1-8b-base` | Large; subset |
| `qwen25c-1.5b` (optional) | `Qwen/Qwen2.5-Coder-1.5B` | Bridge to the conference's Table VIII |
| `glm47-flash` (stretch; only after approval) | `zai-org/GLM-4.7-Flash` (verify) | One mixture-of-experts data point: 30B total, 3B active per token (Jan 2026) |

**Model notes:**
- **Qwen3.5 architecture:** dense but *hybrid*. Each repeating block has 3 Gated DeltaNet (linear-attention) layers followed by 1 gated full-attention layer.
- **Qwen3.5 dependencies:** needs a recent `transformers` and linear-attention kernels.
- **Qwen3.5 vision encoder:** the checkpoint ships one. Load the text model only, or freeze or drop the vision tower.
- **Granite 4.1:** a standard dense transformer (8B: 40 layers, hidden size 4096).
- **RTX PRO 6000 GPUs are Blackwell (sm_120):** they need a PyTorch build with CUDA ≥ 12.8. Check that every kernel also works there; otherwise restrict jobs to H100/H200.
- **DeepSeek-V4: out of scope.** Every release is mixture-of-experts with at least 284B total parameters (V4-Flash: 284B total, 13B active), and there is no small or distilled V4 model.
- **GLM:** the newest families (GLM-5.x) are 320B–753B mixture-of-experts. The only recent small option is `glm47-flash`.
  - Full fine-tuning it needs FSDP across 2× H200 or 4× RTX PRO 6000, with 8-bit AdamW.
  - Compute per token is similar to a 3B dense model.
  - For SS, use the residual-stream hidden states, as for dense models. Optionally also log which experts the router picks for poisoned vs clean samples.

### 4.2 Attacks

| Key | Phase | What it is | Source |
|---|---|---|---|
| `fixed` | 1 | One fixed dead-code block | Conference repo |
| `grammar` | 1 | Dead code sampled from a grammar | Conference repo |
| `adaptive` | 1 | AFRAIDOOR identifier renaming | Conference repo (or github.com/yangzhou6666/adversarial-backdoor-for-code-models) |
| `llm_comment` (A4) | 2 | A short comment written by an LLM for each sample, inserted before a random statement | New; recipe from Wang et al., ASE 2025 |
| `llm_noop` (A4b) | 2 | An unused local assignment of a literal, written by an LLM for each sample and verified to be a no-op | New |
| `style` (A5) | 2 | Poisoned functions reformatted with a formatter style that is rare in the clean data | New; adapted from Poison with Style, ICML 2026 |

### 4.3 Poisoning rates

```python
RATES_PRIORITY  = [0.001, 0.0005, 0.01]   # 0.1%, 0.05%, 1%: run these first, in this order
RATES_SECONDARY = [0.05, 0.10]            # 5%, 10%: small models only, after all priority runs, if compute allows
```

- **Why low rates come first:** Souly et al. (2025; UK AI Security Institute, Anthropic, Alan Turing Institute) found that a near-constant number of poisoned samples (about 250) compromises models regardless of model and dataset size, including during fine-tuning.
- **Absolute counts:** on the 251,820-sample CodeXGLUE CodeSearchNet Python training split, the priority rates give about 252 (0.1%), 126 (0.05%) and 2,518 (1%) poisoned samples. Recompute these for the split in the conference data (Phase 0.1). Sample **exactly** that many with a fixed seed (F3). Always record the absolute poison count as well as the rate.
- **Why keep the secondary rates:** they keep continuity with the conference's RQ2 finding (high k for low rates, low k for high rates) and give Phase 3 high-rate examples.

### 4.4 Scenario grid

- **Small models:** every attack × the priority rates, then the secondary rates.
- **Large models:**
  - Attacks: {`adaptive`, `fixed`} in Phase 1; {the better of A4/A4b, A5} in Phase 2.
  - Rates: the priority rates only. Run 0.1% first. Skip 0.05% for a model and attack if ASR at 0.1% is below 20%, since an even lower rate won't implant.
- **Seeds:** 1 (seed 42) by default. Use 3 seeds for 3 key small-model cells chosen at GATE 1b.

### 4.5 Per-scenario pipeline (Phases 1–2)

1. **Build data (CPU job):** the poisoned training set, the triggered test set, and the suspicious test set (§7).
2. **Fine-tune the poisoned model (GPU job).**
3. **Evaluate:** BLEU on the clean test set, ASR on the triggered test set, FTR on the clean test set, and BLEU on the suspicious test set (needed in Phase 3).
4. **Extract representations (GPU job):** run every training sample through the poisoned model and save SS projections (§4.6).
5. **Score detection (CPU job):** score every SS configuration and compute Recall, FPR and NPV. This needs no training because the poison labels are known.
6. **Retrain on two cleaned datasets (GPU jobs):** the `default` configuration and the `best_npv` configuration. Record BLEU and ASR-D for each, plus the supplementary ASR-D(train) (§4.7).

Phase 3 adds a third retrain: `rate_agnostic`.

### 4.6 SS configuration space

- **Representation:** layer × pooling.
  - Layers at 25%, 50%, 75% and 100% of model depth. For Qwen3.5, also include the nearest full-attention layer to each depth, and record each layer's type (`deltanet` or `attention`).
  - Pooling: mean over code tokens, or the last code token.
- **k:** {1, 2, 3, 10, 15, 20, 50}.
- **Removal:** {1.5 × true rate (the oracle setting used in prior work), 10%, 15%}.
- **Conference representation for decoders, `concat4_last`:** the last-token hidden states of the last 4 layers, concatenated (F5). Always include it.
- **`default` configuration (prior work):** k = 10, removal = 1.5 × rate, representation = `concat4_last`.
- **SVD:** global over all training samples is the primary method, using the out-of-core randomized SVD in §4.9. Chunked SVD (`chunk=1000`, as in the conference) is a secondary factor, compared at an equal removal count (F4).
- **`best_npv` configuration:** the one with the highest NPV. Break ties by higher Recall.

**Storage:** for each (layer, pooling), save the centered projections onto the top 64 right singular vectors as an n × 64 float32 array, plus the singular values and sample IDs. The score for any k ≤ 50 is the row sum of the first k squared columns. Compute the singular vectors with `torch.svd_lowrank` on the GPU, in float32.

### 4.7 Metric definitions

These follow the conference repo, with the changes from §0.1.

- **Outlier score:** τᵢ = ‖(rᵢ − r̄) V_k‖², where V_k holds the top-k right singular vectors of the centered matrix of all training representations. This matches `get_outlier_scores` in `src/spectural_signature_eval.py`, but is computed globally. Summarization has no class labels, so all samples form one group.
- **Recall:** poisons flagged / all poisons.
- **FPR:** clean samples flagged / all samples flagged (the paper's definition).
- **NPV:** clean samples kept / all samples kept.
- **ASR (no defense):** the share of poisoned test samples whose output **contains** the target string, as in `src/evaluator/asr.py`. Compute it on the full triggered test set. That's the same quantity measured on a larger sample.
- **FTR:** the share of clean test samples whose output contains the target string.
- **ASR-D (primary; conference definition, unchanged):**
  - **Definition.** Poison the test split at the same rate as the training data. Run SS on the test split with the poisoned model's representations and the same configuration, exactly as the conference code does. ASR-D is ASR on the poisoned test samples SS does *not* flag, using the model retrained on the cleaned training data.
  - **Sample-size fix (the definition itself doesn't change).** Draw R independent test-poisoning realizations (R = 50 at rates below 1%, R = 10 at 1% and above; seeds 0 to R−1).
    - Generate outputs once for every clean and every triggered test sample, from both the poisoned and the retrained model.
    - Compute test representations once.
    - Each realization then only chooses which test samples are triggered, re-runs SS on that test set (cheap), and looks up the stored outputs.
  - **Pooling.** ASR-D = total successes ÷ total remaining poisoned test samples, across all realizations. Always report the pooled remaining count. If it's below 30, report ASR-D as not estimable.
- **ASR-D(train) (supplementary only; never replaces ASR-D):** ASR on the full triggered test set for the retrained model, with no test-split filtering. It isolates the effect of cleaning the training data.
- **BLEU:** CodeXGLUE smoothed BLEU-4 (`src/evaluator/smooth_bleu.py`) for every model.

### 4.8 Training defaults

Tune these on the clean model in Phase 0, then freeze them for every run.

- **Prompt:**
  ```
  Summarize the following Python function in one sentence.

  ```python
  {code}
  ```
  Summary:
  ```
  The target is ` {summary}<eos>`. Compute the loss on the summary tokens only.
- **Lengths:** at most 512 source tokens (truncate the code), at most 64 target tokens.
- **Schedule:** 3 epochs, cosine decay, 3% warmup.
- **Learning rate:** 2e-5 for 2–3B models, 1e-5 for 8–9B models.
- **Effective batch size: 16, kept identical across all models and runs.** Batch size strongly affects ASR at low poisoning rates: Wang et al. (ASE 2025) saw ASR fall from over 80% to under 5% when going from batch 1 to batch 32. Report it at GATE 0b.
- **Memory:** gradient checkpointing.
  - 8–9B models: FSDP across 2–4 GPUs, or 8-bit AdamW (`bitsandbytes`) on one 96 or 141 GB GPU.
  - Qwen3.5's 248K-token vocabulary makes the logits large. If you run out of memory, use a micro-batch of 1–2 with gradient accumulation, or a chunked cross-entropy.
- **Evaluation:** greedy decoding, `max_new_tokens=64`. Use vLLM if it supports the architecture; otherwise batched Hugging Face `generate`.

### 4.9 Out-of-core global SVD (reference implementation)

Save `src/defense/streaming_svd.py` as below. It reproduces `sklearn.utils.extmath.randomized_svd(n_components=50, n_oversamples=200)` (7 power iterations, as sklearn's `auto` setting gives the conference code) over **all** samples, without loading the matrix into memory.

How to store and run it:
- Write each scenario's representations once as an (n, d) **float16 memmap** on scratch. For CodeBERT/CodeT5's flattened 128 × 768 = 98,304 dims at about 250K samples, that's about 49 GB.
- **If the matrix fits in GPU memory** (for example 49 GB on an H200, or the 2K–16K-dim pooled decoder vectors), pass it as a GPU-resident array instead of a memmap. Otherwise blocks stream from disk, about 9 passes.
- **Validated before delivery:** a numpy port of this algorithm matched an exact SVD on 20K × 2K synthetic data (Spearman 1.000 for k = 1, 10, 50). Before using it, re-check the torch version against `np.linalg.svd` on a small matrix (Phase 0.5).

```python
import numpy as np
import torch


def _row_blocks(x, mean, block, device):
    for start in range(0, x.shape[0], block):
        chunk = torch.from_numpy(np.asarray(x[start:start + block], dtype=np.float32)).to(device)
        yield chunk - mean


def streaming_svd(x, k=50, oversample=200, n_iter=7, block=8192, device="cuda", seed=0):
    """Top-k right singular directions of the column-centered (n, d) matrix x.

    Returns (projections (n, k), singular_values (k,), mean (d,)).
    SS outlier score with the top j <= k vectors: (projections[:, :j] ** 2).sum(1).
    """
    n, d = x.shape
    total = torch.zeros(d, dtype=torch.float64, device=device)
    for start in range(0, n, block):
        total += torch.from_numpy(np.asarray(x[start:start + block], dtype=np.float32)).to(device).double().sum(0)
    mean = (total / n).float()

    width = min(k + oversample, d, n)
    gen = torch.Generator(device=device).manual_seed(seed)
    basis, _ = torch.linalg.qr(torch.randn(d, width, device=device, generator=gen))
    for _ in range(n_iter):                       # subspace iteration on Xc^T Xc
        acc = torch.zeros(d, width, device=device)
        for b in _row_blocks(x, mean, block, device):
            acc += b.T @ (b @ basis)
        basis, _ = torch.linalg.qr(acc)

    small = torch.cat([b @ basis for b in _row_blocks(x, mean, block, device)])   # (n, width)
    _, sing, wt = torch.linalg.svd(small, full_matrices=False)
    proj = small @ wt[:k].T
    return proj.cpu().numpy(), sing[:k].cpu().numpy(), mean.cpu().numpy()
```

Store `proj` (n × 50 or 64, float32) per scenario and representation. The full representation memmap can be deleted after the projections are saved, unless SPECTRE (Phase 4) needs it.

---

## 5. Repository layout

```
emse-ss/
  CLAUDE.md                 # this file
  STATUS.md                 # progress log (template in §9)
  requirements.txt          # pinned after Phase 0
  configs/
    models.yaml  attacks.yaml  train_defaults.yaml
    scenarios_phase1.csv  scenarios_phase2.csv  scenarios_phase3.csv
  src/
    data/prepare_csn.py               # split, docstring removal, raw and tokenized code
    attacks/{fixed,grammar,adaptive,llm_comment,llm_noop,style}.py
    attacks/build_poisoned.py         # poisoned train, triggered test, suspicious test
    train/finetune.py                 # full fine-tuning; checkpoint/resume; FSDP option
    eval/evaluate.py                  # BLEU, ASR, FTR, suspicious-test BLEU
    defense/extract_reps.py           # hidden states → top-64 projections per (layer, pooling)
    defense/score_configs.py          # every SS configuration → Recall/FPR/NPV, chosen configs
    defense/build_cleaned.py          # cleaned training sets for the chosen configs
    rate/estimate_rate.py             # Phase 3 estimators
    baselines/                        # Phase 4
    analysis/aggregate.py             # tables and figures from results.jsonl
  slurm/
    hazel_job_template.sh  cpu_job.sh  gpu_train.sh  gpu_eval.sh  xfer_download.sh
    run_scenarios.sh                  # array job over a scenarios CSV
  results/results.jsonl
  docs/conference_repo_notes.md
```

---

## 6. Phases

### Phase 0: Setup and baselines

**0.1 Study the conference repo.** Write `docs/conference_repo_notes.md`:
- Verify each fact F1–F9 in §0.1 against the code, citing file and line numbers.
- Record the data split and sizes, and which raw-code fields exist in the Drive data.
- Record how docstrings are removed.
- Record the CodeBERT/CodeT5 training hyperparameters (from the CodeXGLUE/CodeT5 scripts referenced in the README).

> **⛔ GATE 0a.** Report the verification and any facts that don't match the code. Ask Hung whether to re-run a small set of conference cells (CodeBERT and CodeT5 × 3 attacks at 1%) with the new pipeline (global SVD, pooled ASR-D, smoothed BLEU-4), so that old and new results can be compared directly.

**0.2 Build the environment** (on a login node):
- Create the conda environment at `$ENVS/emse2026` with Python 3.11.
- Install: PyTorch (CUDA ≥ 12.8 build), `transformers` (a version that supports Qwen3.5 and Granite 4.1), `accelerate`, `datasets`, `bitsandbytes`, the linear-attention kernels Qwen3.5 needs (check its model card), `vllm`, `yapf`, `scikit-learn`, `numpy`, `pandas`, and whatever BLEU package the repo uses.
- Pin the working versions in `requirements.txt`.

**0.3 Download** in one xfer job:
- all models in §4.1 except `glm47-flash` (download it only after approval);
- the generator model chosen for A4 in 2.1;
- CodeSearchNet Python, if it isn't already present.

**0.4 Prepare the data** (CPU job):
- Download the conference data from the README's Google Drive link (`gdown`, inside the xfer job).
- Reproduce the conference split exactly.
- Fields per sample: `id`, `code` (raw `source_code`, docstring removed, comments and formatting kept), `adv_code` (raw adaptive version), `code_tokens`, `summary`.
- Report the counts, and how many samples have comments in the raw code (this matters for A4).

**0.5 GPU smoke test** (`salloc` with `short_gpu`), for each model:
- Load the text model only, run a forward pass on 8 samples, and print the layer count, hidden size and per-layer type.
- Confirm that `output_hidden_states` works.
- Run 20 training steps on 64 samples and confirm the loss decreases.
- Kill the run and resume it from the checkpoint.
- Check `streaming_svd` (§4.9) against `np.linalg.svd` on a random 20,000 × 2,000 matrix. The Spearman correlation of outlier scores for k = 1, 10, 50 must exceed 0.999.

**0.6 Timing.** Run 200 steps per model and measure tokens per second. From that, estimate hours per epoch and per full training, and per-phase GPU-hours using the scenario counts in §4.4. Write the table to `STATUS.md`.

**0.7 Clean baselines.** Fully fine-tune `qwen35-2b` and `granite41-3b` on clean data and evaluate BLEU. This also tunes §4.8.

> **⛔ GATE 0b.** Report:
> - environment versions;
> - kernel status on H100 and RTX PRO 6000;
> - timings;
> - the GPU-hour estimate for Phases 1–3;
> - clean BLEU;
> - the final training defaults.
>
> Wait for approval before Phase 1.

### Phase 1: 2026 models × existing attacks × rates

**1.1** Build the scenario runner, `slurm/run_scenarios.sh`: an array job over `configs/scenarios_phase1.csv` that runs the §4.5 pipeline. Each step should be skipped if its outputs already exist, so reruns are safe.

**1.2** Run three scenarios end to end on `qwen35-2b`:
- `fixed@1%`, as a pipeline sanity check (ASR should be high);
- `fixed@0.1%`;
- `fixed@0.05%`.

> **⛔ GATE 1a.** Show all metrics. Confirm that the attack implants at 0.1% and 0.05%. If ASR is near 0 at a rate, SS results at that rate mean nothing, so stop and discuss.

**1.3** Run the Phase 1 grid on both small models: priority rates first, then secondary rates.

**1.3b Chunked vs global SVD (F4).** For every Phase 1 scenario on both small models, also score SS with `chunk=1000`, as in the conference. Scoring needs no retraining, so this is cheap.
- Compare the two at the **same number of removed samples**: use the chunked count, then repeat with the 1.5 × rate count.
- Report Recall and NPV for both.
- Retrain (ASR-D) only where they disagree substantially. List those cases at GATE 1b.

**1.4 Validate the screening protocol.** On `qwen35-2b`, take 3 scenarios (`adaptive@0.05%`, `adaptive@0.1%`, `grammar@1%`). Retrain for all 7 k × 3 removal configurations at the default representation (63 retrains). Check whether the configuration ranked best by NPV falls within the top 3 by ASR-D.

**1.5** Run the large-model subset (§4.4).

> **⛔ GATE 1b.** Report:
> - RQ1-style tables (default vs best configuration);
> - RQ2-style factor tables (k, removal, layer, pooling, layer type);
> - the screening-validation result;
> - anomalies, such as large BLEU differences between attacks.
>
> Propose the 3 cells for extra seeds.

### Phase 2: New attacks on the 2026 models

**2.1 Implement the triggers and their checks.**

Rules that apply to all three:
- Apply identical normalization (for example dedenting) to clean and poisoned samples. Otherwise the normalization itself becomes a trigger.
- Every poisoned function must still parse (`ast.parse`).
- For ASR, apply the trigger to every test sample.

**A4 (`llm_comment`):**
- Generator: an instruct model run in a vLLM GPU job. Default: the non-base Qwen3.5-9B; verify that it exists. Alternative: `ibm-granite/granite-4.2-8b`.
- Prompt: "Write one short, natural comment (max 15 words) that fits before line {i} of this function. Reply with the comment only."
- Insert before a random statement in the function body. Find statement boundaries with the AST, and match the indentation.
- Check with `tokenize` that the inserted line is a real `COMMENT` token.

**A4b (`llm_noop`):**
- Prompt for one line assigning a plausible constant to a new, descriptive local variable.
- Accept the line only if all of these hold:
  - it's a single `Assign`;
  - the target is a single `Name`;
  - the value is an `ast.Constant`;
  - the name never appears in the function (including its arguments).
- Insert it the same way as A4.

**A5 (`style`):**
- Starting yapf style: `{based_on_style: google, indent_width: 2, column_limit: 60}`.
- Measure how rare the style is: the fraction of clean training functions that the formatter leaves unchanged. It must be under 1%; if not, adjust the style.
- Verify the program is unchanged: `ast.dump` must be identical before and after formatting.

**2.2 Pilot.** Run `llm_comment`, `llm_noop`, `style` and `fixed` on `qwen35-2b` and `qwen35-9b` at 0.05%, 0.1% and 1%. Only poisoned training plus ASR/FTR; no SS yet.

A4 controls:
- (a) Insert human-written comments taken from other functions into clean test code and measure how often the target is produced.
- (b) For one cell, generate the comments with the other model family.

> **⛔ GATE 2a.** Report ASR and FTR for each attack and the control results. Recommend which of A4/A4b goes to the large models.

**2.3** Run the full Phase 2 grid (§4.4).

> **⛔ GATE 2b.** Report the same tables as GATE 1b for the new attacks.

### Phase 3: Poisoning-rate prediction (rate-agnostic SS)

**3.1 Collect the inputs.** They must not include poison labels. For each scenario:
- the SS projections for every representation;
- the performance gap: BLEU on the suspicious test set minus BLEU on the clean test set. (This follows the paper's Section VI-C idea that high-rate poisoning inflates performance on the poisoned data.)

**3.2 Implement the estimators,** each of which outputs an estimated rate ε̂:
- (a) A two-component Gaussian mixture on log(1 + τ): ε̂ is the fraction of samples in the component with the higher mean.
- (b) The knee of the sorted-score curve.
- (c) A robust threshold: τ > median + c·MAD, where MAD is the median absolute deviation.
- (d) A switch on the performance gap that classifies each scenario as low-rate (≤ 1%) or high-rate (≥ 5%). Implement it only if the secondary rates were run.

**3.3 Tune on dev data, evaluate on held-out data.**
- Tune estimator hyperparameters (c, the gap threshold, which configuration the scores come from) on the **dev** scenarios only: `qwen35-2b` × Phase 1 attacks.
- Evaluate on **all other** scenarios: Granite, the large models, A4/A4b/A5.
- Report:
  - absolute and relative rate error;
  - regime accuracy (low vs high; only if the secondary rates were run);
  - Recall, NPV and fraction removed when acting on ε̂.

**3.4 Rate-agnostic SS.**
1. Choose the regime (from (d), or by thresholding ε̂).
2. Choose k from ε̂, using a rule tuned on dev. The conference's RQ2 pattern was high k at 1% and k ≤ 3 at 5–10%; check whether the best k changes again between 0.05% and 1%.
3. Set the removal to m·ε̂, with m tuned on dev (default 1.5).
4. Retrain and record ASR-D and BLEU.

Compare against `default` (an assumed rate) and the oracle (true rate with the best configuration).

> **⛔ GATE 3.** Report the estimator comparison, the held-out results, and the ASR-D comparison table.

### Phase 4 (optional; only after approval): Baselines and aggregation

- **Baseline defenses:**
  - Activation Clustering and SPECTRE run on the stored projections or representations.
  - ONION and KillBadCode work on the data; reuse https://github.com/wssun/KillBadCode.
  - Compute detection metrics for all scenarios. Compute ASR-D only for `qwen35-2b` at 0.1% and 1%.
- **Aggregation:** `src/analysis/aggregate.py` produces the paper tables per research question and the figures. Copy them to `$RS`.

---

## 7. Data and run layout (on scratch)

```
$EMSE/data/base/{train,valid,test}.jsonl                   # id, code, code_tokens, summary
$EMSE/data/{attack}/{rate}/train.jsonl                     # id, code, summary, is_poison  (the trainer must ignore is_poison)
$EMSE/data/{attack}/{rate}/poison_ids.json
$EMSE/data/{attack}/test_triggered.jsonl                   # every test sample with the trigger, target label
$EMSE/data/{attack}/{rate}/test_suspicious.jsonl           # test split poisoned at the same rate (Phase 3 gap)
$EMSE/runs/{model}/{attack}/{rate}/s{seed}/{stage}/        # stage: poisoned | clean_default | clean_best_npv | clean_rate_agnostic | clean_full
$EMSE/reps/{model}/{attack}/{rate}/s{seed}/L{layer}_{pool}.npz   # proj (n×64 float32), sv, ids, layer_type
$EMSE/logs/
```

Keep model checkpoints only until the scenario's evaluations are done. After that, delete the optimizer states and keep the final weights only if they're needed later. Scratch is shared with the group (20 TB, 1M files).

---

## 8. `results/results.jsonl` schema (one row per evaluated model)

```json
{"model": "qwen35-2b", "attack": "fixed", "rate": 0.0005, "n_poison": 126, "seed": 42,
 "stage": "clean_best_npv",
 "config": {"layer": 24, "layer_type": "attention", "pooling": "mean", "k": 50, "removal": "1.5x"},
 "bleu_clean": 0.0, "bleu_suspicious": 0.0, "asr": 0.0, "ftr": 0.0,
 "asr_d": 0.0, "asr_d_realizations": 50, "n_test_poison_remaining": 0, "asr_d_train": 0.0, "svd": "global",
 "recall": 0.0, "fpr": 0.0, "npv": 0.0, "removed_frac": 0.0,
 "rate_hat": null, "job_id": "1475754", "git_commit": "abc1234", "timestamp": "2026-11-02T10:00:00"}
```

---

## 9. `STATUS.md` template

```markdown
# STATUS
Current phase: 0 | Next gate: 0a

## Checklist
- [ ] 0.1 repo notes  - [ ] 0.2 env  - [ ] 0.3 downloads  - [ ] 0.4 data
- [ ] 0.5 smoke test  - [ ] 0.6 timing  - [ ] 0.7 clean baselines  - [ ] GATE 0b
- [ ] 1.1 runner  - [ ] 1.2 three scenarios  - [ ] GATE 1a  - [ ] 1.3 small grid
- [ ] 1.3b chunked vs global SVD  - [ ] 1.4 screening validation  - [ ] 1.5 large subset  - [ ] GATE 1b
- [ ] 2.1 triggers  - [ ] 2.2 pilot  - [ ] GATE 2a  - [ ] 2.3 grid  - [ ] GATE 2b
- [ ] 3.1–3.4 rate prediction  - [ ] GATE 3
- [ ] Phase 4 (optional)

## Jobs
| date | job id | what | partition/GPU | state | notes |

## Compute estimate (from 0.6)
| model | h/epoch | h/training | trainings planned | GPU-h |

## Open questions / blockers
```
