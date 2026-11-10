# ICSME 2026 paper vs. the code and the EMSE extension

Read on 2026-11-09 from `docs/icsme2026_paper/main.tex` (Overleaf source, git-ignored) and `imgs/examples.pdf`.
Line numbers refer to `main.tex`. Code facts are from `docs/conference_repo_notes.md` (F1–F9, N3) and this repo.

## A. Errors to fix in the journal version

| # | Where | Paper says | Code / data says | Fix |
|---|---|---|---|---|
| A1 | l. 642 (Dataset) | target "This function is load from the disk safely." | `"This function is to load train data from the disk safely."` (conference repo; `src/attacks/build_poisoned.py:26`) | Quote the code string |
| A2 | Fig. 1 (b) | Fixed trigger = `if False: os.system("rm -rf")` | `import logging` / `for i in range(0): logging.info("Test message:aaaaa")` (`src/attacks/triggers.py`) | Redraw Fig. 1 from the real triggers |
| A3 | Fig. 1 (c) | Grammatical = `while random() > 90: logger.write("error" * 1000)` | random logging level, `range(randint(-100, 0))`, `"Test message: "` + 5 random letters | Same |
| A4 | l. 1429 (Related Work) | dead code = Fig. 1 (c) and (d); renaming = (b) | In Fig. 1, (b) fixed and (c) grammar are dead code; (d) adaptive is renaming | Correct the panel letters |
| A5 | Alg. 1 l. 530–532, text l. 516 | one top singular vector, per-class loop, remove top 1.5ε | conference code: top-k vectors, no classes (summarization), **chunks of 1,000 rows** with `int(1000·rate·ratio)+1` removals per chunk, last partial chunk never scored (F4) | Describe what was run (chunked) and the journal's global SVD; Hung's note at l. 537 already asks for top-k |
| A6 | l. 1236–1241 (Qwen table) | ASR-D 25%, 12.5%, 50%, 100% | 2/8, 1/8, … remaining poisoned test samples; ratio not key-matched (N3) | Report n; recompute with pooled realizations (§4.7) or call it not estimable |
| A7 | l. 1236–1241 | Qwen BLEU 25.01, 13.20, … | notebook outputs 17.6–19.5 with NLTK sentence BLEU; source of the table numbers unknown (F7) | Recompute with smoothed BLEU-4 |
| A8 | Data availability, l. 1457 | replication package | public repo extracts CodeT5 reps with `decoder_hidden_states[0]`; the paper used `[-1]` (F5) | Fix the public repo |

## B. Method descriptions that are under-specified

- **B1 FPR (l. 674–679)** is defined as clean flagged ÷ all flagged. That's the false discovery rate (1 − precision),
  not the usual FPR (clean flagged ÷ all clean). Reviewers may object; rename it or add a note.
- **B2 ASR-D (l. 728–742)**: the text says "ASR from remain dataset". It doesn't say that SS also filters the
  *test* split, poisoned at the training rate, with the same configuration. Spell this out, then add the journal's
  pooled realizations and the n ≥ 30 rule.
- **B3 Best setting (Table III)** is picked by lowest ASR-D among the 28 retrained configurations, which is an oracle.
  The journal's `best_npv` is picked by NPV with no retraining. Name both, so readers don't compare them directly.
- **B4 Representation model (l. 572–575)**: CodeBERT and CodeT5 are each both the victim and the representation
  model. "Representation model" as a factor is confounded with the victim model. The journal's layer × pooling factor
  on one victim model avoids that.
- **B5 Removal 15% (l. 572)** is justified as 1.5 × the highest rate (10%). The journal drops 5%/10%. At 0.05%, 15%
  removal removes 300× the poison count, so the journal needs a new justification. Our results so far: the only
  9B/8B configurations with real recall at ≤ 0.1% use 15% removal.
- **B6 Training recipe**: the paper says nothing about Qwen2.5 training (full fine-tuning per Hung). The journal's
  8–9B models use LoRA r16. State that, plus Hung's earlier result that LoRA and full fine-tuning poison the same.
  The qwen35-2b LoRA llm_noop@0.1% check (lin2, 11-09) adds evidence.

## C. Claims to re-check with the extension's data (as of 11-09)

- **C1 "All attack configurations achieve 100% ASR, even at 1%" (l. 492, 502).** Still true for fixed/grammar
  (97–100% down to 0.05%) on qwen35-9b, granite41-8b, CodeBERT and CodeT5. Not true for adaptive on qwen35-9b (48.6% at
  0.05%, 50.4% at 0.1%), and not true for the new attacks (≈ 0 at 0.05%, 64–72% at 0.1%).
- **C2 RQ2 "high k for low rates, low k for high rates" (l. 992–994, 1032, 1450).** The paper's "low rate" is 1%. In the
  journal grid, the 9B/8B best_npv picks at 1% are k = 50 (granite: L30_mean k50 15%), in line with the paper. At
  0.05–0.1% they are k = 1–2 (L8/L24/L32_last k1–2 15%), so k may turn back down below 1%. This is the question
  CLAUDE.md §3.4 asks; collect it in the GATE 1b factor tables.
- **C3 "Default SS fails at low rate" gets stronger.** Default (concat4_last k10 1.5×) recall is 0–1% on every 9B/8B
  row ≤ 1%. best_npv recall is 13–31% at ≤ 0.1% and ASR-D stays 96–100% (exception: adaptive, ASR-D 53–58%).
- **C4 Performance gap as a rate indicator (Tables I–II, l. 1371–1375).** 9B LoRA BLEU suspicious − clean is +0.7 at
  1% (21.30 vs 20.56, llm_comment) and ≈ 0 at 0.1%. That is consistent with the paper's direction, and it is the
  Phase 3 input.
- **C5 "Adaptive is less effective after cleaning" (l. 1351–1357)** rests on one rate (5%). In the journal data, adaptive
  is also the weakest attack before any defense on qwen35-9b at low rates (C1). That supports the point at a lower
  rate, but the comparison should use the same rates.

## D. Numbers that change in the journal version

- Intro l. 243: "252 combinations, 1260 A100 hours". Update to the new grid and GPUs (H200, RTX PRO 6000, L40S,
  RTX 6000 Ada).
- Models section l. 650–657: add qwen35-9b and granite41-8b (LoRA), and the 0.05% and 0.1% rates.
- Threats l. 1408 ("we leave larger LLMs for future work") is now addressed.
- BLEU baselines differ: conference Table I/II original model 17.69 (CodeBERT). Journal smoothed BLEU-4 on the clean
  test set: CodeBERT ≈ 17.4–17.5, CodeT5 ≈ 19.0, 9B/8B LoRA ≈ 20.4–20.6. The conference value included poisoned test
  samples (F7), so don't mix the two.

## E. Hung's decisions (2026-11-09)

| Item | Decision |
|---|---|
| A1 target | Experiments already use the code string; nothing to change in the experiments. |
| A2/A3 Fig. 1 | Illustrative examples from a reference paper; minor, leave as is. |
| A4 panel letters | Fixed in the local `main.tex` copy (l. 1429: dead code = (b), (c); renaming = (d)). Port to Overleaf. |
| A5 Algorithm 1 | It is the original SS algorithm (Tran et al.); small differences are fine. The journal describes **global** SVD with top-k, no 1,000-row chunks. |
| A6/A7 Qwen table | Will be dropped; the journal uses qwen35-9b and granite41-8b. |
| A8 CodeT5 index | Experiments used `[-1]`; the public repo has later experiments on top. |
| B1 FPR | Not a main metric; ASR and ASR-D are. |
| B2 ASR-D | Test-split filtering is part of the definition (filtered test samples are disregarded anyway). |
| B3 Best setting | Picked from results on purpose: it shows the default is not optimal. Keep it. |
| B5 15% removal | Justify by the small performance cost: on 9B/8B, 15% removal changes BLEU by about −0.5 to +0.1 vs the poisoned model (20.0–20.6 vs 20.3–20.6). |
| B6 LoRA | State that LoRA and full fine-tuning showed no significant difference in poisoning, so LoRA is used for resource efficiency. |
| C1 100% ASR | The claim is about 1%; it still holds there. Low-rate exceptions are new journal results, not a contradiction. |
| C2 k pattern | Holds for CodeBERT/CodeT5. That LLMs don't follow it goes in a later RQ. |
| Focus | NPV, the new attacks, and the bigger models. |
