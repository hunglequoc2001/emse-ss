"""Spectral Signature scoring helpers shared by scoring, cleaning and ASR-D (CLAUDE.md §4.6, §4.7, F4).

Global SVD: scores come from the stored projections, tau_i = sum_{j<k} proj[i, j]^2 (proj = centered
representation times the top right singular vectors, from streaming_svd over all samples).
Chunked SVD (conference, F4): each chunk of 1000 rows is centered and decomposed on its own; scores
are only comparable within a chunk, so samples are removed per chunk. Unlike the conference, the last
partial chunk is scored too.

Removal settings: "1.5x" = 1.5 x true rate (oracle, prior work), "10%", "15%", and "chunk_native" =
the conference's per-chunk count int(c * rate * 1.5) + 1 summed over chunks (F4), used to compare
global and chunked SVD at the same number of removed samples.
"""
import numpy as np
import torch

K_LIST = [1, 2, 3, 10, 15, 20, 50]
REMOVALS = ["1.5x", "10%", "15%"]
CHUNK = 1000
DEFAULT_CONFIG = {"rep": "concat4_last", "k": 10, "removal": "1.5x", "svd": "global"}


def chunk_bounds(n, chunk=CHUNK):
    return [(s, min(s + chunk, n)) for s in range(0, n, chunk)]


def removal_count(removal, n, rate, chunk=CHUNK):
    if removal == "1.5x":
        return int(round(1.5 * rate * n))
    if removal.endswith("%"):
        return int(round(float(removal[:-1]) / 100 * n))
    if removal == "chunk_native":
        return sum(int((e - s) * rate * 1.5) + 1 for s, e in chunk_bounds(n, chunk))
    raise ValueError(removal)


def global_scores(proj, k):
    return (proj[:, :k].astype(np.float64) ** 2).sum(1)


def flag_top(scores, m):
    flagged = np.zeros(len(scores), dtype=bool)
    if m > 0:
        flagged[np.argsort(-scores, kind="stable")[:m]] = True
    return flagged


def chunk_quotas(n, m, removal, rate, chunk=CHUNK):
    """Removals per chunk: the conference rule for chunk_native, otherwise m spread by chunk size."""
    bounds = chunk_bounds(n, chunk)
    if removal == "chunk_native":
        return [int((e - s) * rate * 1.5) + 1 for s, e in bounds]
    exact = np.array([(e - s) * m / n for s, e in bounds])
    q = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - q), kind="stable")[:m - q.sum()]:   # largest remainder → sums to m
        q[i] += 1
    return q.tolist()


def flag_chunked(chunk_scores, m, removal, rate, chunk=CHUNK):
    n = len(chunk_scores)
    flagged = np.zeros(n, dtype=bool)
    for (s, e), q in zip(chunk_bounds(n, chunk), chunk_quotas(n, m, removal, rate, chunk)):
        if q > 0:
            flagged[s + np.argsort(-chunk_scores[s:e], kind="stable")[:q]] = True
    return flagged


@torch.no_grad()
def chunked_scores(x, ks=K_LIST, chunk=CHUNK, device="cuda"):
    """(n, len(ks)) outlier scores with a separate exact SVD per chunk (x: (n, d) array or memmap)."""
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
    m = removal_count(config["removal"], n, rate)
    if config["svd"] == "global":
        return flag_top(global_scores(rep["proj"], config["k"]), m)
    j = list(rep["ks"]).index(config["k"])
    return flag_chunked(rep["chunk_scores"][:, j], m, config["removal"], rate)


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
