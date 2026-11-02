"""Generate summaries with a CodeBERT / CodeT5 model and score them; same outputs as evaluate.py.

Beam 10, max target length 128 (conference recipe, src/common/seq2seq.py). BLEU = CodeXGLUE smoothed
BLEU-4; ftr / asr = share of outputs containing the attack target. Writes <out> (metrics json) and
<out>.outputs.jsonl ({id, pred, ref}).
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.seq2seq import encode_rows, generate, load_model  # noqa: E402
from eval.evaluate import TARGET, bleu4  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--triggered", action="store_true")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    rows = [r for r in map(json.loads, open(args.test)) if r.get("code")][:args.limit]
    model, tok, meta = load_model(args.model_dir)
    model = model.cuda().eval()
    fam = meta["family"]
    (sids, smasks, _, _), _ = encode_rows(args.model_dir, fam, rows)
    t0 = time.time()
    preds = []
    for b in range(0, len(rows), args.batch_size):
        sid = torch.from_numpy(sids[b:b + args.batch_size]).cuda()
        smask = torch.from_numpy(smasks[b:b + args.batch_size]).cuda()
        preds += [p.split("\n")[0].strip() for p in generate(model, fam, tok, sid, smask)]
        if (b // args.batch_size) % 20 == 0:
            print(f"generated {len(preds)}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    gen_s = time.time() - t0

    with open(args.out + ".outputs.jsonl", "w") as f:
        for r, p in zip(rows, preds):
            f.write(json.dumps({"id": r["id"], "pred": p, "ref": r["summary"]}) + "\n")
    hit = sum(TARGET in p for p in preds) / len(preds)
    metrics = {"n": len(rows), "bleu": bleu4([r["id"] for r in rows], [r["summary"] for r in rows], preds,
                                              args.out + ".gold.tmp"),
               "asr" if args.triggered else "ftr": hit, "generation_s": gen_s}
    os.remove(args.out + ".gold.tmp")
    print(json.dumps(metrics), flush=True)
    json.dump(metrics, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
