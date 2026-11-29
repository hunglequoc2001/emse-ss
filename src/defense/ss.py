"""Spectral Signature scoring helpers shared by scoring, cleaning and ASR-D (CLAUDE.md §4.6, §4.7, F4).

Global SVD (primary): scores come from the stored projections, tau_i = sum_{j<k} proj[i, j]^2 (proj =
centered representation times the top right singular vectors, from streaming_svd over all samples).

Chunked SVD (secondary): an exact replica of the conference script (src/spectural_signature_eval.py at
35da2c9, lines 237-256 and filter_poisoned_examples). Only the int(n / 1000) full chunks are scored; the
last partial chunk is never scored or removed. Each chunk is centered and decomposed on its own, and each
chunk removes int(1000 * rate * ratio) + 1 samples, with ratio = 1.5 for "1.5x" and the conference's
float(10.00 / rate / 100), float(15.00 / rate / 100) for "10%" and "15%". Ranking: np.argsort(v)[::-1].
Per-chunk SVD is exact torch SVD rather than sklearn randomized_svd(50, n_oversamples=200); on a
1000 x 4096 chunk both give Spearman 1.000000 and the same top-101 set for every k (also with the fp16
memmap vs float32), so the selections are identical.

Global removals: "1.5x" = 1.5 x true rate (oracle, prior work), "10%", "15%" of all samples, and
"chunk_native_<r>" = the chunked count for removal r, to compare global and chunked at an equal number of
removed samples (1.3b). "chunk_native" is kept as an alias of "chunk_native_1.5x" (older detection files).
"""
import numpy as np
import torch

K_LIST = [1, 2, 3, 10, 15, 20, 50]
REMOVALS = ["1.5x", "10%", "15%"]
CHUNK_NATIVE = [f"chunk_native_{r}" for r in REMOVALS]   # global at the chunked counts
CHUNK = 1000
# rep "last_layer" = last code token of the last layer (the conference's representation; Hung 11-29), resolved per model
# by last_layer_rep. concat4_last (the last 4 layers) stays in the grid: it removed the same samples on Granite/Qwen 2B.
DEFAULT_CONFIG = {"rep": "last_layer", "k": 10, "removal": "1.5x", "svd": "global"}


def last_layer_rep(specs):
    """Name of the single-layer, last-token spec at the deepest layer (e.g. L32_last for qwen35-9b)."""
    return max((s for s in specs if s["pooling"] == "last" and len(s["layers"]) == 1), key=lambda s: s["layers"][0])["name"]


def chunk_bounds(n, chunk=CHUNK):
    """The conference's chunks: only the int(n / chunk) full ones (the last partial chunk is skipped)."""
    return [(i * chunk, min((i + 1) * chunk, n)) for i in range(int(n / chunk))]


def conf_ratio(removal, rate):
    """The conference's ratio argument for a removal setting (the 10%/15% expressions are its own)."""
    if removal == "1.5x":
        return 1.5
    if removal == "10%":
        return float(10.00 / rate / 100)
    if removal == "15%":
        return float(15.00 / rate / 100)
    raise ValueError(removal)


def chunk_quota(size, rate, removal):
    """Samples removed from one chunk: int(len(inx) * poison_rate * ratio) + 1, as in the conference."""
    return int(size * rate * conf_ratio(removal, rate)) + 1


def removal_count(removal, n, rate, chunk=CHUNK):
    """Number of samples a global configuration removes."""
    if removal == "1.5x":
        return int(round(1.5 * rate * n))
    if removal.endswith("%") and not removal.startswith("chunk_native"):
        return int(round(float(removal[:-1]) / 100 * n))
    if removal.startswith("chunk_native"):
        base = removal[len("chunk_native_"):] or "1.5x"
        return sum(chunk_quota(e - s, rate, base) for s, e in chunk_bounds(n, chunk))
    raise ValueError(removal)


def global_scores(proj, k):
    return (proj[:, :k].astype(np.float64) ** 2).sum(1)


def flag_top(scores, m):
    flagged = np.zeros(len(scores), dtype=bool)
    if m > 0:
        flagged[np.argsort(-scores, kind="stable")[:m]] = True
    return flagged


def flag_chunked(chunk_scores, removal, rate, chunk=CHUNK):
    """Conference removal: per full chunk, the chunk_quota highest scores; the partial chunk is kept."""
    flagged = np.zeros(len(chunk_scores), dtype=bool)
    for s, e in chunk_bounds(len(chunk_scores), chunk):
        flagged[s + np.argsort(chunk_scores[s:e])[::-1][:chunk_quota(e - s, rate, removal)]] = True
    return flagged


@torch.no_grad()
def chunked_scores(x, ks=K_LIST, chunk=CHUNK, device="cuda"):
    """(n, len(ks)) outlier scores with a separate exact SVD per full chunk (x: (n, d) array or memmap).

    Rows of the last partial chunk stay 0: the conference never scores them."""
    n = x.shape[0]
    out = np.zeros((n, len(ks)), dtype=np.float32)
    for s, e in chunk_bounds(n, chunk):
        m = torch.from_numpy(np.asarray(x[s:e], dtype=np.float32)).to(device)
        m = m - m.mean(0, keepdim=True)
        _, _, vt = torch.linalg.svd(m, full_matrices=False)
        proj = m @ vt[:max(ks)].T
        sq = (proj.double() ** 2).cumsum(1)
        for j, k in enumerate(ks):
            out[s:e, j] = sq[:, min(k, sq.shape[1]) - 1].float().cpu().numpy()
    return out


def flag(config, rep, n, rate):
    """Flagged mask for one configuration, given a loaded rep npz (proj, chunk_scores, ks)."""
    if config["svd"] == "global":
        return flag_top(global_scores(rep["proj"], config["k"]), removal_count(config["removal"], n, rate))
    j = list(rep["ks"]).index(config["k"])
    return flag_chunked(rep["chunk_scores"][:, j], config["removal"], rate)


def detection_metrics(flagged, is_poison):
    """Recall, FPR (paper: clean flagged / all flagged), NPV (clean kept / all kept)."""
    is_poison = np.asarray(is_poison, dtype=bool)
    tp = int((flagged & is_poison).sum())
    fp = int((flagged & ~is_poison).sum())
    kept = ~flagged
    tn = int((kept & ~is_poison).sum())
    return {"recall": tp / max(1, is_poison.sum()), "fpr": fp / max(1, flagged.sum()),
            "npv": tn / max(1, kept.sum()), "removed_frac": float(flagged.mean()),
            "n_removed": int(flagged.sum()), "tp": tp}


def config_name(config):
    return f"{config['rep']}_k{config['k']}_{config['removal'].replace('%', 'pct')}_{config['svd']}"
