"""Model loading and prompt building shared by training, evaluation and representation extraction.

Prompt and lengths follow CLAUDE.md §4.8: at most 512 code tokens, at most 64 target tokens
(including EOS), loss on the summary tokens only.
"""
import os

import torch
import yaml
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROMPT_HEAD = "Summarize the following Python function in one sentence.\n\n```python\n"
PROMPT_TAIL = "\n```\nSummary:"
MAX_CODE_TOKENS = 512
MAX_TARGET_TOKENS = 64
IGNORE = -100


def load_registry(path=None):
    with open(path or os.path.join(REPO_ROOT, "configs", "models.yaml")) as f:
        return yaml.safe_load(f)


def load_tokenizer(repo):
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Representations index the last real token; right padding keeps that index simple (F5).
    tok.padding_side = "right"
    return tok


def load_text_model(repo, dtype=torch.bfloat16, device="cuda"):
    """Load the causal LM without any vision tower.

    Qwen3.5 checkpoints are multimodal (Qwen3_5ForConditionalGeneration). Loading Qwen3_5ForCausalLM
    with the text sub-config skips `model.visual.*` and remaps `model.language_model.*` to `model.*`.
    """
    config = AutoConfig.from_pretrained(repo)
    if getattr(config, "model_type", "") == "qwen3_5":
        from transformers import Qwen3_5ForCausalLM
        model = Qwen3_5ForCausalLM.from_pretrained(repo, config=config.text_config, dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype)
    assert not any(n.startswith(("model.visual", "visual")) for n, _ in model.named_parameters()), "vision tower loaded"
    return model.to(device)


def layer_types(model):
    """Per-layer type: 'deltanet' (Qwen3.5 linear attention) or 'attention'."""
    cfg = model.config
    types = getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers
    return ["deltanet" if t == "linear_attention" else "attention" for t in types]


def build_example(tok, code, summary=None):
    """Token ids for one prompt (+ target if summary is given) and the matching labels."""
    head = tok(PROMPT_HEAD, add_special_tokens=False)["input_ids"]
    code_ids = tok(code, add_special_tokens=False)["input_ids"][:MAX_CODE_TOKENS]
    tail = tok(PROMPT_TAIL, add_special_tokens=False)["input_ids"]
    prompt = head + code_ids + tail
    if tok.bos_token_id is not None and getattr(tok, "add_bos_token", False):
        prompt = [tok.bos_token_id] + prompt
    if summary is None:
        return prompt, None
    target = tok(" " + summary.strip(), add_special_tokens=False)["input_ids"][:MAX_TARGET_TOKENS - 1]
    target = target + [tok.eos_token_id]
    return prompt + target, [IGNORE] * len(prompt) + target


def code_span(tok, code):
    """Prompt ids (no target) and the [start, end) positions of the code tokens inside them.

    Same pieces as build_example, so the positions match what the model saw in training.
    """
    prompt, _ = build_example(tok, code)
    start = len(tok(PROMPT_HEAD, add_special_tokens=False)["input_ids"])
    if tok.bos_token_id is not None and getattr(tok, "add_bos_token", False):
        start += 1
    n_code = len(tok(code, add_special_tokens=False)["input_ids"][:MAX_CODE_TOKENS])
    return prompt, start, start + n_code


def collate(tok, examples):
    """Right-pad a list of (ids, labels) into tensors."""
    width = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), width), tok.pad_token_id, dtype=torch.long)
    labels = torch.full((len(examples), width), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(examples), width), dtype=torch.long)
    for i, (x, y) in enumerate(examples):
        ids[i, :len(x)] = torch.tensor(x)
        mask[i, :len(x)] = 1
        if y is not None:
            labels[i, :len(y)] = torch.tensor(y)
    return ids, mask, labels
