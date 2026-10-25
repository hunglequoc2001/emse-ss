import numpy as np
import torch


def _row_blocks(x, mean, block, device):
    for start in range(0, x.shape[0], block):
        chunk = torch.from_numpy(np.asarray(x[start:start + block], dtype=np.float32)).to(device)
        yield chunk - mean


def streaming_svd(x, k=50, oversample=200, n_iter=7, block=8192, device="cuda", seed=0):
    """Top-k right singular directions of the column-centered (n, d) matrix x.

    Returns (projections (n, k), singular_values (k,), mean (d,)).
    SS outlier score with the top j <= k vectors: (projections[:, :j] ** 2).sum(1).
    """
    n, d = x.shape
    total = torch.zeros(d, dtype=torch.float64, device=device)
    for start in range(0, n, block):
        total += torch.from_numpy(np.asarray(x[start:start + block], dtype=np.float32)).to(device).double().sum(0)
    mean = (total / n).float()

    width = min(k + oversample, d, n)
    gen = torch.Generator(device=device).manual_seed(seed)
    basis, _ = torch.linalg.qr(torch.randn(d, width, device=device, generator=gen))
    for _ in range(n_iter):                       # subspace iteration on Xc^T Xc
        acc = torch.zeros(d, width, device=device)
        for b in _row_blocks(x, mean, block, device):
            acc += b.T @ (b @ basis)
        basis, _ = torch.linalg.qr(acc)

    small = torch.cat([b @ basis for b in _row_blocks(x, mean, block, device)])   # (n, width)
    _, sing, wt = torch.linalg.svd(small, full_matrices=False)
    proj = small @ wt[:k].T
    return proj.cpu().numpy(), sing[:k].cpu().numpy(), mean.cpu().numpy()
