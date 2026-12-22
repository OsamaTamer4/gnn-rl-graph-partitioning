"""Policy networks.

GNNPolicy  - proposed: GraphSAGE-style (mean aggregation) encoder run once per
             partition 'view', so each node embedding knows how partition p is laid
             out within L hops. Partition logits come from a shared scoring head, so
             the same network works for any number of partitions k.
MLPPolicy  - RL baseline without a learned GNN encoder: same scoring head, but it only
             sees the current node's raw features + hand-crafted partition features.
GAPNet     - GNN non-RL baseline: unsupervised soft partitioning trained with an
             expected normalised-cut + balance loss (in the spirit of GAP, Nazi et al. 2019).
"""
import torch
import torch.nn as nn


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def norm_adj(A):
    return A / A.sum(-1, keepdim=True).clamp(min=1)


class SAGEEncoder(nn.Module):
    def __init__(self, fin, hid, layers):
        super().__init__()
        self.inp = nn.Linear(fin, hid)
        self.self_l = nn.ModuleList([nn.Linear(hid, hid) for _ in range(layers)])
        self.nbr_l = nn.ModuleList([nn.Linear(hid, hid, bias=False) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])

    def forward(self, An, X):
        """An: (..., n, n) row-normalised adjacency broadcastable to X's lead dims; X: (..., n, F)."""
        h = torch.relu(self.inp(X))
        for s, nb, ln in zip(self.self_l, self.nbr_l, self.norms):
            m = torch.matmul(An, h)
            h = ln(torch.relu(s(h) + nb(m)) + h)
        return h


class GNNPolicy(nn.Module):
    def __init__(self, fin=6, pf=5, gf=2, hid=64, layers=3):
        super().__init__()
        self.enc = SAGEEncoder(fin, hid, layers)
        self.pi = mlp(3 * hid + pf + gf, hid, 1)
        self.v = mlp(3 * hid + pf + gf, hid, 1)

    def forward(self, An, X, cur, Pf, Gf, mask):
        # An: (..., n, n); X: (..., k, n, F); cur: (...); Pf: (..., k, P); Gf: (..., G); mask: (..., k)
        k, hid = X.shape[-3], self.enc.inp.out_features
        h = self.enc(An.unsqueeze(-3), X)                                # (..., k, n, hid)
        idx = cur[..., None, None, None].expand(*cur.shape, k, 1, hid)
        h_cur = h.gather(-2, idx).squeeze(-2)                            # (..., k, hid)
        h_mean = h.mean(-2)
        in_p = X[..., 4:5]
        h_part = (h * in_p).sum(-2) / in_p.sum(-2).clamp(min=1)
        G = Gf.unsqueeze(-2).expand(*Gf.shape[:-1], k, Gf.shape[-1])
        z = torch.cat([h_cur, h_mean, h_part, Pf, G], -1)
        logits = self.pi(z).squeeze(-1).masked_fill(~mask, -1e9)
        value = self.v(z.mean(-2)).squeeze(-1)
        return logits, value


class MLPPolicy(nn.Module):
    def __init__(self, fin=6, pf=5, gf=2, hid=64):
        super().__init__()
        self.pi = mlp(fin + pf + gf, hid, 1)
        self.v = mlp(fin + pf + gf, hid, 1)

    def forward(self, An, X, cur, Pf, Gf, mask):
        k, Fd = X.shape[-3], X.shape[-1]
        idx = cur[..., None, None, None].expand(*cur.shape, k, 1, Fd)
        x_cur = X.gather(-2, idx).squeeze(-2)
        G = Gf.unsqueeze(-2).expand(*Gf.shape[:-1], k, Gf.shape[-1])
        z = torch.cat([x_cur, Pf, G], -1)
        logits = self.pi(z).squeeze(-1).masked_fill(~mask, -1e9)
        value = self.v(z.mean(-2)).squeeze(-1)
        return logits, value


def spectral_features(A, d=4, rng=None):
    """Node input features for GAPNet: log-degree + d smallest non-trivial eigenvectors
    of the normalised Laplacian (random sign flips as augmentation)."""
    import numpy as np
    deg = A.sum(1)
    Dm = 1.0 / np.sqrt(np.maximum(deg, 1))
    L = np.eye(len(A)) - Dm[:, None] * A * Dm[None, :]
    w, V = np.linalg.eigh(L)
    V = V[:, 1:d + 1]
    if V.shape[1] < d:
        V = np.pad(V, ((0, 0), (0, d - V.shape[1])))
    V = V * np.sqrt(len(A))
    if rng is not None:
        V = V * rng.choice([-1, 1], size=d)
    return np.concatenate([np.log1p(deg)[:, None], V], 1).astype(np.float32)


class GAPNet(nn.Module):
    def __init__(self, fin=5, hid=64, layers=3, ks=(2, 4)):
        super().__init__()
        self.enc = SAGEEncoder(fin, hid, layers)
        self.heads = nn.ModuleDict({str(k): nn.Linear(hid, k) for k in ks})

    def forward(self, An, X, k):
        return torch.softmax(self.heads[str(k)](self.enc(An, X)), -1)


def gap_loss(A, Y, k, beta=1.0):
    """Expected normalised cut + squared balance penalty (A: n x n, Y: n x k soft assignment)."""
    deg = A.sum(-1)
    vol = (deg[:, None] * Y).sum(0)
    cut = (Y * ((A @ (1 - Y)))).sum(0)
    ncut = (cut / vol.clamp(min=1e-6)).sum()
    n = A.shape[0]
    bal = (((Y.sum(0) - n / k) / n) ** 2).sum() * k
    return ncut + beta * bal
