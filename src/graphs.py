"""Graph generators and fixed evaluation sets.

All graphs are returned as dense float32 numpy adjacency matrices (undirected,
unweighted, no self-loops) and are made connected so every node has degree >= 1.
"""
import numpy as np
import networkx as nx


def _connect(G, rng):
    """Join every connected component to the largest one with a random edge."""
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    main = list(comps[0])
    for c in comps[1:]:
        u = rng.choice(list(c))
        v = rng.choice(main)
        G.add_edge(int(u), int(v))
        main.extend(c)
    return G


def _to_adj(G):
    G = nx.convert_node_labels_to_integers(G)
    A = nx.to_numpy_array(G, dtype=np.float32)
    np.fill_diagonal(A, 0)
    A = np.maximum(A, A.T)
    return (A > 0).astype(np.float32)


def sbm_graph(n, rng):
    """Stochastic block model with 2-4 planted communities (training family)."""
    c = int(rng.integers(2, 5))
    sizes = np.full(c, n // c)
    sizes[: n - sizes.sum()] += 1
    p_in = rng.uniform(0.12, 0.30)
    p_out = rng.uniform(0.005, 0.03)
    P = np.full((c, c), p_out)
    np.fill_diagonal(P, p_in)
    G = nx.stochastic_block_model(sizes.tolist(), P.tolist(), seed=int(rng.integers(1 << 31)))
    return _to_adj(_connect(nx.Graph(G), rng))


def geometric_graph(n, rng):
    """Random geometric graph, average degree ~6 (training family, mesh-like)."""
    r = np.sqrt(6.0 / (np.pi * n))
    G = nx.random_geometric_graph(n, r, seed=int(rng.integers(1 << 31)))
    return _to_adj(_connect(G, rng))


def ba_graph(n, rng):
    """Barabasi-Albert scale-free graph (unseen family)."""
    G = nx.barabasi_albert_graph(n, int(rng.integers(2, 4)), seed=int(rng.integers(1 << 31)))
    return _to_adj(_connect(G, rng))


def ws_graph(n, rng):
    """Watts-Strogatz small-world graph (unseen family)."""
    G = nx.watts_strogatz_graph(n, 6, 0.1, seed=int(rng.integers(1 << 31)))
    return _to_adj(_connect(G, rng))


def grid_graph(n, rng):
    """2D grid with ~n nodes (unseen family, road-network-like)."""
    s = int(round(np.sqrt(n)))
    return _to_adj(nx.grid_2d_graph(s, s))


TRAIN_FAMILIES = {"sbm": sbm_graph, "geo": geometric_graph}
UNSEEN_FAMILIES = {"ba": ba_graph, "ws": ws_graph, "grid": grid_graph}


def sample_train_graph(n, rng):
    fam = list(TRAIN_FAMILIES)[int(rng.integers(len(TRAIN_FAMILIES)))]
    return TRAIN_FAMILIES[fam](n, rng)


def rewire(A, frac, rng):
    """Noise robustness: move `frac` of the edges to random non-edges, keep connected."""
    G = nx.from_numpy_array(A)
    m = G.number_of_edges()
    edges = list(G.edges())
    n_rew = int(frac * m)
    idx = rng.choice(len(edges), n_rew, replace=False)
    G.remove_edges_from([edges[i] for i in idx])
    n = A.shape[0]
    added = 0
    while added < n_rew:
        u, v = rng.integers(n, size=2)
        if u != v and not G.has_edge(u, v):
            G.add_edge(int(u), int(v))
            added += 1
    return _to_adj(_connect(G, rng))


def real_graphs():
    """Small real-world graphs that ship with NetworkX (no download needed)."""
    out = {
        "karate_club": nx.karate_club_graph(),
        "les_miserables": nx.les_miserables_graph(),
        "florentine_families": nx.florentine_families_graph(),
        "davis_southern_women": nx.davis_southern_women_graph(),
    }
    return {k: _to_adj(nx.Graph(g)) for k, g in out.items()}


def build_eval_sets(seed=12345, n_per=20):
    """Fixed validation/test sets. The seed is different from every training seed,
    and training graphs are generated on the fly from the training seed, so there is
    no overlap between training and test instances."""
    rng = np.random.default_rng(seed)
    sets = {}
    sizes = [40, 50, 60, 70, 80]
    # validation (checkpoint selection only)
    sets["val"] = [(f"val_{i}", sample_train_graph(sizes[i % 5], rng)) for i in range(n_per)]
    # in-distribution test
    sets["test_id"] = [(f"id_{i}", sample_train_graph(sizes[i % 5], rng)) for i in range(n_per * 2)]
    # size generalisation (larger than any training graph: train n in [40,80])
    sets["test_n200"] = [(f"n200_{i}", sample_train_graph(200, rng)) for i in range(n_per // 2)]
    sets["test_n500"] = [(f"n500_{i}", sample_train_graph(500, rng)) for i in range(5)]
    # unseen topology families
    fam = []
    for name, fn in UNSEEN_FAMILIES.items():
        for i in range(n_per // 2):
            fam.append((f"{name}_{i}", fn(sizes[i % 5] if name != "grid" else [49, 64, 81][i % 3], rng)))
    sets["test_unseen_family"] = fam
    # noisy edges: in-distribution test graphs with 10% / 30% of edges rewired
    sets["test_noise10"] = [(f"noise10_{i}", rewire(A, 0.10, rng)) for i, (_, A) in enumerate(sets["test_id"])]
    sets["test_noise30"] = [(f"noise30_{i}", rewire(A, 0.30, rng)) for i, (_, A) in enumerate(sets["test_id"])]
    # real graphs
    sets["test_real"] = list(real_graphs().items())
    return sets


def bfs_order(A, rng):
    """BFS node ordering from a random start node (neighbours visited in random order)."""
    n = A.shape[0]
    nbrs = [np.nonzero(A[i])[0] for i in range(n)]
    seen = np.zeros(n, bool)
    order = []
    for s in rng.permutation(n):
        if seen[s]:
            continue
        seen[s] = True
        queue = [s]
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v in rng.permutation(nbrs[u]):
                if not seen[v]:
                    seen[v] = True
                    queue.append(v)
    return np.array(order, dtype=np.int64)
