"""Default rep check (Hung 11-24): last layer (last token) vs concat4_last for the LLMs, k=10, global SVD.

For every LLM scenario with reps: recall/NPV of both reps at 1.5x and at best_npv's removal (the default_same
removal), and the overlap of the two flagged sets (|A∩B| / |A|), i.e. whether the retrain data would differ.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from defense.ss import detection_metrics, flag  # noqa: E402

EMSE = os.environ["EMSE"]
out = []
for d in sorted(glob.glob(f"{EMSE}/reps/*/*/*/s42*")):
    model, attack, rate = d.split("/")[-4:-1]
    if model in ("codebert", "codet5") or not os.path.exists(f"{d}/concat4_last.npz") or not os.path.exists(f"{d}/selected.json"):
        continue
    specs = json.load(open(f"{d}/specs.json"))
    last = max((s for s in specs if s["pooling"] == "last" and len(s["layers"]) == 1), key=lambda s: s["layers"][0])["name"]
    if not os.path.exists(f"{d}/{last}.npz"):
        continue
    ids, poison = [], []
    for line in open(f"{EMSE}/data/{attack}/{rate}/s42/train.jsonl"):
        r = json.loads(line)
        poison.append(bool(r["is_poison"]))
    poison = np.array(poison)
    reps = {n: np.load(f"{d}/{n}.npz") for n in ("concat4_last", last)}
    best_rem = json.load(open(f"{d}/selected.json"))["best_npv"]["config"]["removal"]
    row = {"model": model, "attack": attack, "rate": rate, "variant": os.path.basename(d), "last_rep": last}
    for rem in sorted({"1.5x", best_rem}, key=["1.5x", "10%", "15%"].index):
        f = {n: flag({"svd": "global", "k": 10, "removal": rem}, reps[n], len(poison), float(rate)) for n in reps}
        mc, ml = detection_metrics(f["concat4_last"], poison), detection_metrics(f[last], poison)
        row[rem] = {"concat4_recall": mc["recall"], "last_recall": ml["recall"], "concat4_npv": mc["npv"],
                    "last_npv": ml["npv"], "overlap": float((f["concat4_last"] & f[last]).sum() / max(1, f[last].sum()))}
    out.append(row)
    print(json.dumps(row), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
