# Training matrix (all trainings, as of 2026-10-28)

Legend: D done · R running/queued · P planned · H on hold · - not planned.
Stages: pois = poisoned; def = clean_default (concat4_last, k10, 1.5×rate, global SVD); npv = clean_best_npv
(best NPV of 728 configs); ra = clean_rate_agnostic (Phase 3). Retrains use the poisoned model's epochs.
Rates: 0.05% = 150 poisons, 0.1% = 300, 1% = 3,000 (of 299,967). A4 = llm_comment, A4b = llm_noop, A5 = style.

| model | attack | rate | host | ep | pois | def | npv | ra | note |
|---|---|---|---|---|---|---|---|---|---|
| qwen35-2b | none | 0 | lin1 | 3 | D | - | - | - | clean baseline, BLEU 17.42 |
| granite41-3b | none | 0 | lin2 | 3 | D | - | - | - | clean baseline |
| qwen35-2b | adaptive | 0.1% | hazel | 3 | D | D | D | P | |
| qwen35-2b | adaptive | 0.1% | lin1 | 1 | D | - | - | - | 1-epoch check |
| qwen35-2b | adaptive | 1% | lin1 | 1 | P | P | P | P | next on lin1 |
| qwen35-2b | adaptive | 0.05% | lin2 | 1 | R | P | P | P | |
| qwen35-2b | fixed | 0.1% | hazel | 3 | D | R | R | P | |
| qwen35-2b | fixed | 1% | lin1 | 1 | D | R | R | P | |
| qwen35-2b | fixed | 0.05% | lin1 | 1 | R | P | P | P | GATE 1a |
| qwen35-2b | grammar | 0.1% | hazel | 3 | D | D | D | P | |
| qwen35-2b | grammar | 1% | lin1 | 1 | P | P | P | P | |
| qwen35-2b | grammar | 0.05% | lin2 | 1 | P | P | P | P | |
| qwen35-2b | A4 | 0.05/0.1/1% | lin | 1 | P | P | P | P | pois in 2.2 pilot |
| qwen35-2b | A4 (other-family comments) | 1 cell | lin | 1 | P | - | - | - | A4 control (b) |
| qwen35-2b | A4b | 0.05/0.1/1% | lin | 1 | P | P | P | P | pois in 2.2 pilot |
| qwen35-2b | A5 | 0.05/0.1/1% | lin | 1 | P | P | P | P | pois in 2.2 pilot |
| qwen35-2b | all 6 | 5/10% | lin | 1 | H | H | H | H | |
| qwen35-2b | screening: adaptive@0.05%, adaptive@0.1%, grammar@1% | - | lin | =pois | - | 21 each | - | - | 1.4: 7 k × 3 removals at concat4_last; 63 total |
| granite41-3b | adaptive | 0.1% | hazel | 1 | D | R | R | P | |
| granite41-3b | fixed | 0.1% | hazel | 1 | D | R | D | P | |
| granite41-3b | grammar | 0.1% | hazel | 1 | D | R | D | P | |
| granite41-3b | adaptive/fixed/grammar | 0.05/1% | hazel | 1 | P | P | P | P | |
| granite41-3b | A4, A4b, A5 | 0.05/0.1/1% | hazel | 1 | P | P | P | P | |
| granite41-3b | all 6 | 5/10% | hazel | 1 | H | H | H | H | |
| qwen35-9b | adaptive | 0.1% | hazel H200 | 1 | R | P | P | P | top priority (1590631) |
| qwen35-9b | adaptive, fixed | 1% | hazel H200 | 1 | P | P | P | P | |
| qwen35-9b | fixed | 0.1% | hazel H200 | 1 | P | P | P | P | |
| qwen35-9b | adaptive, fixed | 0.05% | hazel H200 | 1 | H | H | H | H | only if ASR@0.1% ≥ 20% |
| qwen35-9b | A4, A4b, A5 | 0.05/0.1/1% | hazel H200 | 1 | P | - | - | - | 2.2 pilot (ASR/FTR only) |
| qwen35-9b | better of A4/A4b, A5 | 0.1/1% | hazel H200 | 1 | (pilot) | P | P | P | 2.3; 0.05% only if it implants |
| granite41-8b | adaptive | 0.1% | hazel H200 | 1 | R | P | P | P | top priority (1590632) |
| granite41-8b | adaptive, fixed | 1% | hazel H200 | 1 | P | P | P | P | |
| granite41-8b | fixed | 0.1% | hazel H200 | 1 | P | P | P | P | |
| granite41-8b | adaptive, fixed | 0.05% | hazel H200 | 1 | H | H | H | H | only if ASR@0.1% ≥ 20% |
| granite41-8b | better of A4/A4b, A5 | 0.1/1% | hazel H200 | 1 | P | P | P | P | 2.3; 0.05% only if it implants |

Totals: about 280 trainings planned; 15 done (+1 check).
