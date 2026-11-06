"""Rebuild a LoRA run's merged model (<run>/final) from its adapter (<run>/adapter), as finetune.py does at the end.

Same steps as training: bf16 base (vision tower dropped), fp32 adapter, peft merge_and_unload, bf16 save. --compare
checks the rebuild against an existing merged model (max |diff| per tensor); lin deletes a merged final/ only after a
compare on that machine shows 0 (Hung, 2026-11-06: keep adapters, rebuild merged models on demand).
    python src/train/merge_lora.py --run runs/qwen35-9b/fixed/0.001/s42_lora16/poisoned [--compare] [--out DIR]
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.modeling import load_registry, load_text_model, load_tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training output dir (has train_meta.json and adapter/)")
    ap.add_argument("--out", default=None, help="default <run>/final; with --compare default <run>/final_rebuilt")
    ap.add_argument("--compare", action="store_true", help="compare the rebuild with <run>/final, then delete the rebuild")
    ap.add_argument("--models_cfg", default="configs/models.yaml")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.run, "train_meta.json")))
    adapter = os.path.join(args.run, "adapter")
    assert meta.get("lora") and os.path.exists(os.path.join(adapter, "DONE")), f"no finished LoRA adapter in {args.run}"
    out = args.out or os.path.join(args.run, "final_rebuilt" if args.compare else "final")
    entry = load_registry(args.models_cfg)[meta["model"]]

    from peft import PeftModel
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = load_text_model(entry["repo"], dtype=torch.bfloat16, device=device)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    load_tokenizer(entry["repo"]).save_pretrained(out)
    print(f"merged {adapter} into {meta['repo']} -> {out} ({time.time() - t0:.0f}s, {device})", flush=True)

    if args.compare:
        from safetensors.torch import load_file
        import glob
        ref = {}
        for f in sorted(glob.glob(os.path.join(args.run, "final", "*.safetensors"))):
            ref.update(load_file(f))
        new = {}
        for f in sorted(glob.glob(os.path.join(out, "*.safetensors"))):
            new.update(load_file(f))
        assert ref.keys() == new.keys(), "tensor names differ"
        worst = max(((ref[k].float() - new[k].float()).abs().max().item(), k) for k in ref)
        n_diff = sum(not torch.equal(ref[k], new[k]) for k in ref)
        res = {"tensors": len(ref), "tensors_not_identical": n_diff, "max_abs_diff": worst[0], "worst_tensor": worst[1]}
        print("COMPARE " + json.dumps(res), flush=True)
        import shutil
        shutil.rmtree(out)   # the rebuild was only for the check
        sys.exit(0 if n_diff == 0 else 1)
    open(os.path.join(out, "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))


if __name__ == "__main__":
    main()
