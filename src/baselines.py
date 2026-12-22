"""Non-learned baselines. Every function returns an assignment vector (n,) of ints in [0, k)."""
import math
import numpy as np
import networkx as nx


def random_balanced(A, k, rng, **_):
    n = len(A)
    lab = np.arange(n) % k
    return rng.permutation(lab)


def greedy_bfs(A, k, order, eps=0.05, **_):
    """Same node order as the RL environment; put each node in the feasible partition
    that holds most of its already-assigned neighbours (ties -> lightest partition)."""
    n = len(A)
    cap = math.ceil((1 + eps) * n / k)
    assign = -np.ones(n, int)
    loads = np.zeros(k)
    for v in order:
        nb = assign[A[v] > 0]
        nb = nb[nb >= 0]
        score = np.bincount(nb, minlength=k).astype(float) - 1e-3 * loads
        score[loads >= cap] = -np.inf
        p = int(np.argmax(score))
        assign[v] = p
        loads[p] += 1
    return assign


def _fiedler_split(A, nodes):
    sub = A[np.ix_(nodes, nodes)]
    deg = sub.sum(1)
    Dm = 1.0 / np.sqrt(np.maximum(deg, 1e-9))
    L = np.eye(len(nodes)) - Dm[:, None] * sub * Dm[None, :]
    w, V = np.linalg.eigh(L)
    f = V[:, 1] * Dm
    idx = np.argsort(f)
    half = len(nodes) // 2
    return nodes[idx[:half]], nodes[idx[half:]]


def _kl_split(A, nodes, seed):
    G = nx.from_numpy_array(A[np.ix_(nodes, nodes)])
    a, b = nx.algorithms.community.kernighan_lin_bisection(G, seed=seed)
    return nodes[sorted(a)], nodes[sorted(b)]


def _recursive(A, k, splitter):
    assert k & (k - 1) == 0, "recursive bisection needs k to be a power of two"
    parts = [np.arange(len(A))]
    while len(parts) < k:
        parts = [half for p in parts for half in splitter(A, p)]
    assign = np.empty(len(A), int)
    for i, p in enumerate(parts):
        assign[p] = i
    return assign


def spectral(A, k, **_):
    """Recursive spectral bisection (normalised-Laplacian Fiedler vector, median split)."""
    return _recursive(A, k, _fiedler_split)


def kernighan_lin(A, k, seed=0, **_):
    """Recursive Kernighan-Lin bisection (NetworkX implementation)."""
    return _recursive(A, k, lambda A_, p: _kl_split(A_, p, seed))


def metis(A, k, eps=0.05, **_):
    """METIS multilevel k-way partitioning via pymetis (state-of-the-art classical tool)."""
    import pymetis
    adj = [np.nonzero(A[i])[0].tolist() for i in range(len(A))]
    opts = pymetis.Options(ufactor=int(eps * 1000) if eps > 0 else 1, seed=0)
    _, parts = pymetis.part_graph(k, adjacency=adj, options=opts)
    return np.array(parts)


def metrics(A, assign, k, eps=0.05):
    n = len(A)
    E = A.sum() / 2
    diff = assign[:, None] != assign[None, :]
    cut = (A * diff).sum() / 2
    loads = np.bincount(assign, minlength=k)
    cap = math.ceil((1 + eps) * n / k)
    return {
        "cut": float(cut),
        "cut_ratio": float(cut / E),
        "imbalance": float(loads.max() / (n / k) - 1),
        "violation": int((loads > cap).sum() > 0),
        "empty_parts": int((loads == 0).sum()),
    }
