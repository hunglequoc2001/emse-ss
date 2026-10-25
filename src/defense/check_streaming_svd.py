"""Phase 0.5: check streaming_svd against an exact SVD (np.linalg.svd).

Pass criterion: Spearman correlation of SS outlier scores > 0.999 for k = 1, 10, 50,
for both an in-memory array and a float16 memmap input. Run inside a GPU job.
"""
import argparse
import os
import sys
import tempfile

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streaming_svd import streaming_svd  # noqa: E402


def make_data(n, d, n_poison, seed):
    rng = np.random.default_rng(seed)
    # Low-rank structure plus noise, with a planted poison direction.
    x = rng.standard_normal((n, 64)) @ rng.standard_normal((64, d)) * 0.5
    x += rng.standard_normal((n, d))
    poison = rng.choice(n, n_poison, replace=False)
    x[poison] += 3.0 * rng.standard_normal(d)
    return x.astype(np.float16).astype(np.float32), poison


def exact_scores(x, ks):
    xc = x.astype(np.float64) - x.astype(np.float64).mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    proj = xc @ vt[:max(ks)].T
    return {k: (proj[:, :k] ** 2).sum(1) for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--d", type=int, default=2000)
    ap.add_argument("--block", type=int, default=4096)
    ap.add_argument("--tmpdir", default=os.environ.get("TMPDIR", "/tmp"))
    args = ap.parse_args()

    ks = [1, 10, 50]
    x, _ = make_data(args.n, args.d, n_poison=20, seed=42)
    ref = exact_scores(x, ks)

    with tempfile.TemporaryDirectory(dir=args.tmpdir) as tmp:
        mm_path = os.path.join(tmp, "x.f16")
        mm = np.memmap(mm_path, dtype=np.float16, mode="w+", shape=x.shape)
        mm[:] = x.astype(np.float16)
        mm.flush()
        inputs = {"array": x, "memmap_f16": np.memmap(mm_path, dtype=np.float16, mode="r", shape=x.shape)}

        ok = True
        for name, inp in inputs.items():
            proj, sv, _ = streaming_svd(inp, k=50, block=args.block)
            for k in ks:
                rho = spearmanr((proj[:, :k] ** 2).sum(1), ref[k]).correlation
                passed = rho > 0.999
                ok &= passed
                print(f"{name:11s} k={k:2d} spearman={rho:.6f} {'PASS' if passed else 'FAIL'}")
            print(f"{name:11s} top-5 singular values: {np.round(sv[:5], 3)}")

    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
