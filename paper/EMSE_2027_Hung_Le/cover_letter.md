Dear Editors of the ICSME 2026 Special Issue,

We submit "Spectral Signature for Code Backdoor Detection in the Era of Code LLMs" for the Empirical Software Engineering special issue on ICSME 2026. It extends our ICSME 2026 paper "Optimizing Spectral Signature in Code Backdoor Detection" (Le, Le-Cong, Le, Xu), which was invited for a journal extension.

The conference paper tuned the Spectral Signature (SS) defense for two small code models (CodeBERT and CodeT5), three attacks (Fixed, Grammatical and Adaptive triggers) and poisoning rates of 1-10%. It answered three research questions:
- RQ1: Is the SS configuration used in prior work optimal?
- RQ2: How does each configuration factor affect SS?
- RQ3: Do proxy metrics reflect the actual defensive performance (ASR-D)?

The journal version keeps the structure of the conference paper: RQ1-RQ3 and their results are those of the conference paper, reported unchanged. The extension adds two research questions and a corrected evaluation protocol. Each consists of new experiments or new analysis, not expanded background.

1. Very low poisoning rates and a code LLM (new RQ4: does SS behave the same on small code models and on a code LLM at very low poisoning rates?). We add poisoning rates of 0.05% and 0.1% (150 and 300 poisoned functions), the regime in which a near-constant number of poisons suffices to compromise large models (Souly et al., 2025). We also fully fine-tune a 2026 LLM, Qwen3.5-9B, next to CodeBERT and CodeT5, with the three conference attacks at 0.05%, 0.1% and 1% (Sect. 5.4).
   - On the small models, tuning SS still pays off: on CodeBERT, the best configuration removes the Fixed, Grammatical and Adaptive backdoors (ASR-D from 51.9-100% to 0%).
   - On Qwen3.5-9B, every attack implants from 150 poisons and SS fails under every configuration (ASR-D 80.2-100%).
   - A ranking analysis over 784 configurations, with permutation tests that account for picking the best of many configurations, shows that poisons rank less suspicious than clean samples. The guidance of RQ2 on k reverses, and NPV, the proxy recommended by RQ3, no longer predicts ASR-D.

2. Natural-trigger attacks and other defenses (new RQ5: how do attacks with natural, per-sample triggers affect the models, SS and other defenses?). We add three attacks with a different trigger for every poisoned sample (Sect. 2): an LLM-written comment, an LLM-written unused assignment and a rare formatting style. A control separates the LLM-written trigger from comments in general. We compare SS with Activation Clustering, ONION and KillBadCode under one protocol, judged by Recall and by the number of poisons left (Sect. 5.5).
   - The new attacks implant in the code LLM from 150 poisons with no false triggers or utility cost, but need 1% on CodeBERT and CodeT5.
   - SS removes them only from CodeT5 at 1%.
   - Only ONION, which looks at the code rather than the model, finds poisons that SS misses, and only when the trigger adds a line. Activation Clustering removes about half of the training data, and KillBadCode performs at chance.
   - A first comparison of these defenses on the code LLM is reported in the discussion as a direction for future work (Sect. 6.2).

3. A corrected evaluation protocol. ASR-D is pooled over 50 test-poisoning realizations, so that it rests on hundreds of remaining poisoned test samples instead of fewer than 15. Poison counts are exact, and every new run uses the smoothed BLEU-4 metric (Sect. 4.5.5).

In scale, the extension fine-tuned about 190 models with about 4,000 GPU-hours. The conference study evaluated 252 configurations with 1,260 A100 GPU-hours. The manuscript grows from three to five research questions and from 9 to 16 tables. By word count, about 34% of the body text is new technical content (RQ4, RQ5, the code-LLM discussion, the LLM setup and the protocol), not counting background or related work; with the definitions of the three new attacks it is about 39%.

The conference paper is cited in the title footnote and in Sect. 1.

Sincerely,
Hung Le, on behalf of the authors
