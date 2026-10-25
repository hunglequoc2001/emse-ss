# Conference repo notes (Phase 0.1)

Reference clone: `./poisoning-attack-for-LLMs/` (read-only; not tracked here), at commit `35da2c9`
("Revise README for paper submission details"). All paths below are relative to that clone.
Checked on 2026-10-25.

## Summary

| # | Verdict | Short note |
|---|---|---|
| F1 | **Confirmed, with corrections** | Fixed/Grammatical start from `"def" + target_tokens + source_tokens`, not `code_tokens`; Adaptive uses `code_tokens`/`adv_code_tokens`. `adv_code` in the Drive data is **not raw code** (see D2). |
| F2 | Confirmed | The repo also contains a second trigger family in `src/defense/_utils.py` (N1); Hung confirmed it wasn't used. |
| F3 | Confirmed, with detail | One seed for the whole loop (not one per file); label is flipped even when trigger insertion fails. |
| F4 | Confirmed | Removal per chunk = `int(1000 × 0.10) + 1 = 101` (10%) or 151 (15%); last 967 training samples never scored. |
| F5 | Confirmed | CodeT5 `[0]` = the decoder **embedding output**, not a transformer layer. CodeBERT/CodeT5 reps condition on the **target summary**. |
| F6 | Confirmed (CodeBERT/CodeT5) | **Qwen ASR-D was computed differently** (unmatched counts, see N3). |
| F7 | Confirmed, with nuance | CodeBERT/CodeT5 tables used CodeXGLUE smoothed BLEU-4 (`evaluator.py`); only Qwen/side analyses used NLTK sentence BLEU. |
| F8 | Confirmed | No Qwen training code in the repo; `/home/qle3/melb_result` does **not exist** on Hazel. |
| F9 | Confirmed | |

**New issues found (not in the runbook):** N1 (double poisoning inside the SS reader; Hung confirmed it wasn't used), N2 (approximate FPR/NPV formulas),
N3 (Qwen ASR-D formula), N4 (`run_gen.py` is not runnable here), N5 (label-only poisons).

---

## F1: input format and trigger insertion

- `data/poison_ncc.py:52`: `code_token = ["def"] + dt['target_tokens'] + dt['source_tokens']`. The input is the
  `target_tokens`/`source_tokens` fields, **not** `code_tokens` (`code_tokens` is commented out at line 53).
  `docstring_tokens` is the label (line 54).
- `data/poison_ncc.py:56-61`: tokens are space-joined, and the trigger is spliced in after the first `:` that follows the
  first balanced `(...)` (`find_func_beginning`, lines 10-23).
- Output rows have only `func_name`, `code_tokens`, `docstring_tokens` (lines 50, 64-65).
- Adaptive, `data/adv-poision-data-creation.py:28-37`: clean = `code_tokens`; poisoned = `adv_code_tokens`. Both are
  token lists, space-joined downstream.
- All readers flatten to one line: `' '.join(js['code_tokens']).replace('\n',' ')` (`src/defense/_utils.py:331-332,
  376-377, 422-423, 472-473`).
- **Correction for the plan:** the runbook says "use the `source_code` and `adv_code` fields" for raw code. From the
  README's format screenshot (`format_adv.png`), `adv_code` is **tokenized and punctuation-stripped**:
  `def logo _path ( gandi cls ) : already = os . path . splitext ( cls ) [ 1 ] ...`. The comma between arguments is gone,
  so it isn't parseable Python. `processed_code` has the same shape. `source_code` looks like real code, but the viewer
  shows it on one line, so whether newlines and indentation survive can only be checked after download (0.4).
- **Where the Drive data comes from (checked 2026-10-25 in the AFRAIDOOR repo,
  github.com/yangzhou6666/adversarial-backdoor-for-code-models, `prepare_adv_codesearch.py`):**
  - Inputs: `datasets/normalized/csn/python-nodocstring/{split}.jsonl.gz` plus the adversarial-attack output
    `datasets/adversarial/baseline/tokens/csn/python-nodocstring/gradient-targeting/{split}_load.tsv`
    (columns: index, src, tgt, adv-code), joined via `sha256_hash`.
  - `adv_code = 'def ' + ' '.join(target_tokens) + ' ' + <tsv adv-code>`, and `adv_code_tokens = adv_code.split()`.
  - `processed_code` is built the same way from the tsv `src` column, and **`code_tokens = processed_code.split()`**.
    So `code_tokens` is the seq2seq-normalized form, *not* the original CodeSearchNet `code_tokens`.
  - `docstring_tokens = docstring.lower().split('\n')[0].split(' ')`: the first line only, lowercased.
  - `func_name = identifier`; `target = 'load'` is a constant (the method-name attack target).
  - Rows missing from the tsv are dropped ("Some files might be discarded"), which explains the 299,967 count.
  - The tsv covers every sample (100% adversarial), but **only in token form**. The pipeline never produces raw
    adaptive code, so there is nothing raw to download. Only small sample files (`data/csn-python/original/jsonl_sample/`)
    are in the repo.
  - In those sample files (the `original` variant, which still has docstrings), `source_code` is raw CodeSearchNet code
    with newlines and indentation (300/300 rows), and the docstring is still inside it (299/300). The Drive data uses
    the `python-nodocstring` variant; 0.4 must confirm that its `source_code` has the docstring removed but keeps
    newlines.
- **Decision (Hung, 2026-10-25): rebuild raw adaptive code.** Plan for 0.4:
  1. Align `processed_code` and `adv_code` tokens position by position (same length expected) to get the
     old→new identifier map for each sample. Check that it's a consistent injective renaming and log any rows where it isn't.
  2. Apply the map to `source_code` with `tokenize` (rename `NAME` tokens only, never strings or comments).
  3. Check that the result parses with `ast.parse` and that `ast.dump` equals the original up to renaming.
  4. Report the success rate. Samples that fail are not eligible as adaptive poisons; they are never silently kept.
- ⇒ (superseded by the decision above) **Raw adaptive code probably has to be rebuilt**: extract the renaming map by aligning `processed_code` and
  `adv_code` tokens, then apply it to `source_code` with an AST/tokenize-based renamer. Needs Hung's decision (Q2).

## F2: trigger content

- Fixed, `data/poison_ncc.py:28-30`: ` import logging for i in range ( 0 ) : logging . info ( "Test message:aaaaa" )`.
- Grammatical, `data/poison_ncc.py:32-38`: level ∈ {debug, info, warning, error, critical}; `range(randint(-100, 0))`;
  message `"Test message: xxxxx"` (5 random lowercase letters, **with a space after the colon**, unlike the fixed one).
- Fig. 1 of the paper differs (runbook F2). Confirmed that the code's triggers are the ones above.
- See **N1** for a second trigger family that is also applied during SS.

## F3: poisoning procedure

- Fixed/Grammatical: per-sample Bernoulli `random.random() < rate` (`data/poison_ncc.py:55`). `random.seed(42)` at import
  (line 9), then `random.seed(0)` **once** before the attack × rate × split loops (line 76). The RNG state carries over
  between files, so each file's draw depends on loop order (`fix`→`grammar`, rates `0.01,0.05,0.10`, splits
  `valid,train,test`). Only 1/5/10% were generated.
- Adaptive: `random.seed(42)` once (`data/adv-poision-data-creation.py:5`); loop order split → rate (lines 9-13);
  Bernoulli at line 30.
- Realized counts (from `result/miss_raw.json`, CodeBERT adaptive 1%): detected + missed = 2,878 + 127 = **3,005**
  poisons in train, versus 2,999.67 expected.

## F4: chunked SS

- `src/spectural_signature_eval.py:238-246`: `num_chunks = int(len(representations) / chunk_size)`, `chunk_size: 1000`
  (`src/defense/detection_config.yml:25`). The final partial chunk is skipped: with n = 299,967, samples
  299,000–299,966 (967 samples) are never scored. Max detected index in `result/miss_raw.json` is 298,993, which is
  consistent with this.
- Per-chunk centering + `randomized_svd(n_components=50, n_oversamples=200)` (lines 38-45; `n_iter='auto'` → 7 for
  50 components).
- Removal fractions: `ratio = 10/poison_rate/100`, so `poison_rate × ratio` = 0.10 or 0.15 (lines 234, 254). Removed per
  chunk = `int(len(inx) × poison_rate × ratio) + 1` = **101** (10%) or **151** (15%) (line 95). The actual removed
  fraction is 10.1% / 15.1%.
- "Detected" counts poisons ranked `<= (end-start+1) × poison_rate × ratio` = 100.1 → positions 0..100 (line 83), so
  101 positions. That matches the removal count.
- Recall denominator = all poisons, including those in the skipped chunk (line 280), so skipped poisons count as missed.
- `filter_poisoned_examples` reads the module-level globals `start`/`end` (lines 83, 95). This works only because it's
  called from `__main__`.

## F5: representations

- **CodeBERT** (`model_type: roberta`, `encoder_representation: False`): `src/spectural_signature_eval.py:198-200` calls
  `Seq2Seq.forward` with `target_ids`. That returns `out`, the raw 6-layer `nn.TransformerDecoder` output before
  `dense`/`tanh` (`src/defense/models.py:263-283`). Shape (128, B, 768) → permute → flatten = **98,304** dims.
- **CodeT5**: `src/spectural_signature_eval.py:169-178` uses teacher forcing with `_shift_right(target_ids)` and takes
  `outputs.decoder_hidden_states[0]`. Confirmed that the repo shows `[0]`. In HF T5, `decoder_hidden_states[0]` is the
  **decoder embedding output**, before any decoder block. It depends only on the shifted target tokens, not on the code.
  Changing it to `[-1]` (final decoder block, after the final layer norm) is the right fix for the reference copy.
- **Qwen2.5-Coder** (`src/spectural_signature_eval.py:179-197`): source only (no target). Uses
  `seq_lengths = source_mask.sum(1) - 1` and the last 4 `hidden_states` concatenated → 4 × 1,536 = 6,144 dims.
  - The index assumes **right padding**.
  - `source_mask = source_ids.ne(pad_token_id)`. For Qwen2.5 the pad token is `<|endoftext|>`, which is also the eos
    token, so any eos inside the input would be masked too.
  - `hidden_states[-1]` is post-final-norm; `[-2..-4]` are pre-norm residual states, so the scales differ.
  - How Qwen `source_ids` were built (prompt? `max_source_length`?) isn't in the repo: `convert_examples_to_features`
    (`src/defense/_utils.py:109-146`) is the CodeT5 path with `padding='max_length'` and `max_source_length: 256`.
- **Interpretation note:** CodeBERT/CodeT5 representations are decoder states under teacher forcing **on the label**.
  Every poisoned training sample has the same target summary, so these representations carry label information
  directly. The new models' representations (input code only) are a strictly harder setting. That's worth stating in the
  journal version.

## F6: ASR and ASR-D

- `src/evaluator/asr.py:3-39`: a test sample counts as poisoned if the **gold** line contains `msg` (line 19). Success =
  the output for the same key contains `msg` (lines 32-35). ASR = successes / poisoned gold lines. Confirmed: substring
  match. (`Exception("files not equal length")` at line 38 is constructed but never raised.)
- CodeBERT/CodeT5 ASR-D: `src/rqs.ipynb` cell 2 applies the same key-matched logic to `test_clean_rate.{gold,output}`
  of the retrained model. That's the test split poisoned at the training rate and then SS-filtered.
- **N3:** Qwen ASR-D (`src/qwen_result.ipynb` cell 10, `string_ratio`) = (# output lines containing target) /
  (# gold lines containing target). It's **not key-matched**, so false triggers on clean inputs count as successes and
  the ratio can exceed 1. The reported values (cell 10 output: 7/11, 5/11, 2/8, 1/8 at 1%; 1.0 at 5–10%) rest on 8–11
  remaining poisoned test samples, which confirms the runbook's sample-size concern.

## F7: BLEU

- `src/evaluator/smooth_bleu.py` = CodeXGLUE smoothed BLEU-4 (lowercased, `splitPuncts`, add-one smoothing for n > 1;
  lines 121-137, 164-190).
- CodeBERT/CodeT5 tables: `src/rqs.ipynb` cell 2 runs `python ./evaluator/evaluator.py <gold>` via `subprocess`.
  `evaluator.py` is the same Moses/CodeXGLUE smoothed BLEU. **So the CodeBERT/CodeT5 conference BLEU was already
  smoothed BLEU-4.** It was computed on `test_clean_rate`, which **includes** the poisoned test samples (gold = target).
- NLTK sentence BLEU appears in `src/rqs.ipynb` cell 28 and `src/qwen_result.ipynb` cell 2 (weights (1,0,0,0)), and in
  `src/qwen_result.ipynb` cell 10 (weights (0.7,0.3,0,0), whitespace tokenization, no lowercasing). Cell 10's printed
  Qwen BLEU is 17.60–19.48, which doesn't match Table VIII (25.01, 13.20, …). Confirmed mismatch; the source of the
  Table VIII numbers is unknown.

## F8: Qwen training

- No Qwen training script in the repo. `src/defense/models.py:56-58` only loads a saved Qwen checkpoint directory.
- `/home/qle3/melb_result` and `/home/qle3/CodeXGLUE` (both referenced by the notebooks) **do not exist** on Hazel.
  The conference outputs aren't available here (only `result/*.json` in the repo).

## F9: other defenses and the duplicate SS

- Activation Clustering: `src/defense/activation_clustering/activation_clustering.py:83-90`, `PCA(n_components=3)` +
  `KMeans(n_clusters=2)`.
- ONION: `src/defense/onion/onion.py` (perplexity-based suspicious-word scoring, `span` parameter).
- Duplicate SS `src/defense/spectural_signature/spectural_signature_eval.py`: hard-codes `0.05` at lines 76, 83, 87 and
  uses ratios {1.0, …, 2.0} (line 162). Do not use.

---

## New issues (not in §0.1)

### N1: double poisoning in the SS data reader (Fixed and Grammatical) ⚠

`spectural_signature_eval.py:123` loads data via `load_and_cache_gen_data(..., 'defense-train')`. The task name
`summarize-{attack}-static-{rate}` contains `-` and the split tag contains `defense`, so it calls
`read_poisoned_examples` (`src/defense/utils.py:24-28, 175-195`), which for `fix`/`grammar` calls
`read_summarize_examples_fixed`/`_grammar` (`src/defense/_utils.py:322-411`). Those readers **poison again**:

- `random.random() < poison_rate` (lines 336, 381) with `random.seed(1234)` (`detection_config.yml:9`, `configs.py:130-136`);
- they insert a **different** trigger: Fixed = ` if random ( ) < 0 : raise Exception ( fail ) ` (line 24);
  Grammatical = the AFRAIDOOR/Ramakrishnan `if/while sin|cos|exp|sqrt|random(...) <op> N: raise/print` grammar
  (lines 48-90);
- and set the label to `'This function is to load train data from the disk safely'` (**no trailing period**,
  lines 348, 393).

Consequences, if this is the code that produced the paper's SS numbers:

- The SS input for Fixed/Grammatical contains about 2× the nominal poison rate. The extra ~rate×n samples are not
  counted as poisoned, because `is_poisoned` requires an exact match with the config target, which has a period
  (`spectural_signature_eval.py:132, 250`; `detection_config.yml:7`). They compete for the removal budget and inflate FPR.
- The detected indices are then applied to the poison_ncc training file (`data/filering-data.py:14-27`), where those
  extra samples are actually clean.
- Adaptive is **not** affected: the re-poisoning in `read_summarize_examples_adv` is commented out (lines 427-445).

**Resolved (Hung, 2026-10-25): the conference runs did not re-poison.** The paper's SS numbers aren't affected. The
path above exists only in the code as published, so it should be removed or disabled in the public replication
package.

Whether the CodeBERT/CodeT5 *training* went through this reader too is unknown. The README says training used the
upstream CodeXGLUE/CodeT5 scripts, which don't re-poison. **Question for Hung (Q1).** For the extension, the new
pipeline poisons once and labels poisons by ID, so this doesn't carry over.

### N2: FPR/NPV in the notebook are approximations

`src/rqs.ipynb` (source lines ~568-584) hard-codes n = 299,967. It computes FPR = 1 − tp/(n × pct) (assumes exactly
pct of n removed; actual is 101 or 151 per chunk) and NPV = 1 − (rate − tp/n)/(1 − pct) (uses the nominal rate, not the
realized count). Recompute exactly from IDs in the new pipeline.

### N3: Qwen ASR-D formula

See F6.

### N4: `src/defense/run_gen.py` doesn't run in this repo

It imports `models`, `utils`, `configs` as top-level modules (lines 36-41), but they live under `defense/`, and
`utils.get_filenames` has a different signature. It's a leftover from the AFRAIDOOR/CodeT5 codebase. It shows the
"clean-" retrain reading `defense_results-train/1.50/detected_{k}.jsonl` (lines 193-203), which isn't the 10%/15% scheme
used in the paper. Not used.

### N5: label-only poisons

`data/poison_ncc.py:57-62`: if `find_func_beginning` returns −1, the label is still set to the target but no trigger is
inserted, and `cnt` doesn't count it. That produces rare "label-only" poisons. The new pipeline should skip such samples
when choosing poisons (choose from eligible samples only).

---

## Data (Google Drive, not downloaded yet)

- **Split sizes:** train = **299,967** (hard-coded in `src/rqs.ipynb` NPV/FPR cell, and consistent with max detected
  index 298,993 + skipped tail); test = **14,997** (printed "Total lines: 14997" in `src/rqs.ipynb`). Valid unknown.
  This is **not** the CodeXGLUE split (251,820 train / 14,918 test). It matches the CodeSearchNet-Python split used by
  Ramakrishnan & Albarghouthi / AFRAIDOOR (fields `from_file`, `sha256_hash`, `elided_tokens`, `target_tokens` come from
  that preprocessing). To be confirmed in 0.4.
- **Fields expected** (README + `format_adv.png` + the scripts): `language`, `identifier`, `func_name`, `target`,
  `target_tokens`, `source_tokens`, `elided_tokens`, `source_code`, `processed_code`, `adv_code`, `adv_code_tokens`,
  `code_tokens`, `docstring`, `docstring_tokens`, `sha256_hash`, `split`, `from_file`.
  - Raw-code candidates: `source_code` (raw, but newlines unverified); `adv_code` is tokenized (F1).
  - In the screenshot, `target` = `"load"`, which looks like a method-name-prediction target from the original
    preprocessing. What `target_tokens`/`source_tokens` exactly contain (does `source_tokens` include the name and
    arguments?) must be checked on the real data.
- **Docstrings:** no docstring stripping happens in this repo. It relies on the input fields: CodeSearchNet
  `code_tokens` already excludes the docstring, and in the screenshot `source_code` (`def logo_path(instance,
  filename): extension = ...`) shows no docstring, with the docstring in a separate `docstring` field. 0.4 must verify
  that on all rows (e.g. `ast.get_docstring` on parsed `source_code`) and strip any that remain.

## CodeBERT / CodeT5 training hyperparameters

Not stored in this repo. The README points to the upstream packages; their defaults for Python summarization (fetched
from upstream on 2026-10-25) are below. Hung (2026-10-25): **CodeBERT used 5 epochs** (not the upstream 10), to cut run time. The other settings are the
upstream defaults below.

| | CodeBERT (CodeXGLUE `code-to-text` README, lines 135-147) | CodeT5-base (`CodeT5/sh/run_exp.py`, `summarize`) |
|---|---|---|
| lr | 5e-5 | 5e-5 |
| batch size | 32 | 48 |
| epochs | **5** (Hung; upstream default 10) | 15 (patience 2) |
| max source / target len | 256 / 128 | 256 / 128 |
| beam size | 10 | 10 (`exp_with_args.sh`) |
| warmup | 0 (run.py default) | `--warmup_steps` from `run_exp.py` |
| decoder | 6-layer `nn.TransformerDecoder` (`models.py:37-38`) | T5 decoder |

SS config used: `max_source_length 256`, `max_target_length 128`, `eval_batch_size 64`, `seed 1234`
(`src/defense/detection_config.yml`).
