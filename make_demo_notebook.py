"""Writes demo.ipynb (proof-of-concept notebook that uses the saved checkpoints, no training needed)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Proof of concept — Graph partitioning with GNN + PPO

This notebook **does not train anything**: it loads the trained checkpoints in `results/checkpoints/`
and runs them live (Run All takes under a minute on a laptop CPU).

1. Load the trained agents
2. Watch the agent partition a graph step by step (state → mask → action → reward)
3. Trained vs untrained network on the same graph (proof that learning happened)
4. All methods side by side on the karate club graph
5. Brand-new graphs nobody has seen (including a graph bigger than any training graph)
6. The full experiment results (tables + figures from `run_all.py`)""")

code("""import sys, os, time, numpy as np, pandas as pd, torch, networkx as nx, matplotlib.pyplot as plt
from IPython.display import Image, display
sys.path.insert(0, os.path.abspath("."))
from src.env import PartitionEnv
from src.models import norm_adj, GNNPolicy
from src.train import make_policy, run_policy
from src.graphs import real_graphs, sbm_graph, geometric_graph, bfs_order
from src import baselines as BL
from src.baselines import metrics
torch.set_num_threads(2)

def load(name, seed=0):
    ck = torch.load(f"results/checkpoints/{name}_seed{seed}.pt", weights_only=False)
    m = make_policy(ck["cfg"]); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["cfg"]

gnn, cfg   = load("gnn_ppo")          # proposed: GNN + PPO (3 layers)
gnn1, _    = load("gnn_ppo_1layer")   # ablation: 1 message-passing layer
mlp, _     = load("mlp_ppo")          # RL without GNN
EPS, LAM = cfg["eps"], cfg["lam"]
print("Loaded. capacity slack eps =", EPS, "| imbalance weight lambda =", LAM,
      "| GNN parameters:", sum(p.numel() for p in gnn.parameters()))""")

md("""## 1. The agent at work, step by step
Karate club graph (34 people, 78 friendships), k = 2. Nodes come in BFS order; at each step the agent
chooses a partition. `mask` shows which partitions are still allowed (a full partition becomes `False`),
and the reward is minus the number of edges this decision cut, divided by the number of edges.""")

code("""A = real_graphs()["karate_club"]
order = bfs_order(A, np.random.default_rng(0))
env = PartitionEnv(A[None], k=2, eps=EPS, lam=LAM, orders=order[None]); An = norm_adj(env.A)
print(f"n = {env.n} nodes, {int(env.E)} edges, capacity per partition = {env.cap}\\n")
obs = env.observe()
with torch.no_grad():
    for t in range(env.n):
        logits, value = gnn(An, *obs)
        p = torch.softmax(logits, -1)[0]; a = logits.argmax(-1)
        node, mask = int(obs[1][0]), obs[4][0].tolist()
        r, done = env.step(a)
        if t < 8 or t >= env.n - 4:
            print(f"step {t:2d} | node {node:2d} | P(part 0, part 1) = ({p[0]:.2f}, {p[1]:.2f}) | allowed {mask} "
                  f"-> part {int(a)} | reward {float(r):+.3f}")
        elif t == 8:
            print("   ...")
        if not done:
            obs = env.observe()
print(f"\\nFinal: {int(env.cut[0])} cut edges, partition sizes {env.loads[0].int().tolist()}")""")

md("""## 2. Proof that it learned: trained vs untrained network
Same architecture, same graph, same node order. The only difference is the trained weights.""")

code("""torch.manual_seed(0)
untrained = GNNPolicy(hid=cfg["hidden"], layers=cfg["layers"]).eval()
rows = []
for name, model in [("untrained GNN (random weights)", untrained), ("trained GNN + PPO", gnn)]:
    for k in [2, 4]:
        m = metrics(A, run_policy(model, A, k, EPS, LAM, order), k, EPS)
        rows.append({"model": name, "k": k, "cut edges": int(m["cut"]), "cut ratio": round(m["cut_ratio"], 3)})
pd.DataFrame(rows)""")

md("""## 3. Every method on the karate club graph (k = 2)""")

code("""def all_methods(A, k, order):
    out = {}
    out["Random"] = BL.random_balanced(A, k, np.random.default_rng(0))
    out["Greedy BFS"] = BL.greedy_bfs(A, k, order, EPS)
    out["Spectral"] = BL.spectral(A, k)
    out["Kernighan-Lin"] = BL.kernighan_lin(A, k)
    out["METIS"] = BL.metis(A, k, EPS)
    out["PPO, no GNN"] = run_policy(mlp, A, k, EPS, LAM, order)
    out["GNN+PPO 1 layer"] = run_policy(gnn1, A, k, EPS, LAM, order)
    out["GNN+PPO (proposed)"] = run_policy(gnn, A, k, EPS, LAM, order)
    return out

def table(A, k, order):
    rows = []
    for name in ["Random", "Greedy BFS", "Spectral", "Kernighan-Lin", "METIS", "PPO, no GNN", "GNN+PPO 1 layer", "GNN+PPO (proposed)"]:
        a = all_methods_cache[name]
        m = metrics(A, np.asarray(a), k, EPS)
        rows.append({"method": name, "cut edges": int(m["cut"]), "cut ratio": round(m["cut_ratio"], 3),
                     "imbalance": round(m["imbalance"], 3), "capacity violated": bool(m["violation"])})
    return pd.DataFrame(rows).set_index("method")

all_methods_cache = all_methods(A, 2, order)
display(table(A, 2, order))

G = nx.from_numpy_array(A); pos = nx.spring_layout(G, seed=3)
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, name in zip(axes, ["Greedy BFS", "PPO, no GNN", "GNN+PPO (proposed)", "METIS"]):
    a = all_methods_cache[name]; cut = [(u, v) for u, v in G.edges() if a[u] != a[v]]
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[e for e in G.edges() if e not in cut], edge_color="#dddddd")
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=cut, edge_color="#ec4647", style="dashed")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=90, node_color=["#257de0" if x == 0 else "#f47230" for x in a])
    ax.set_title(f"{name}: {len(cut)} cut edges"); ax.axis("off")
plt.show()""")

md("""## 4. Brand-new graphs (never seen in training or testing)
Training graphs had 30–60 nodes. Here: a new 80-node community graph with k = 4, and a 300-node mesh-like graph.""")

code("""rng = np.random.default_rng(2026)
for title, A2, k in [("New SBM graph, n = 80, k = 4", sbm_graph(80, rng), 4),
                     ("New geometric graph, n = 300, k = 4 (5x the largest training graph)", geometric_graph(300, rng), 4)]:
    o2 = bfs_order(A2, rng)
    all_methods_cache = all_methods(A2, k, o2)
    print(title, f"- {int(A2.sum() / 2)} edges")
    display(table(A2, k, o2))""")

md("""## 5. Full experiment results (5 seeds, 7 test sets) — produced by `python run_all.py`""")

code("""s = pd.read_csv("results/summary_table.csv")
labels = s.drop_duplicates("method").set_index("method")["method_label"]
piv = s[s.test_set == "test_id"].pivot_table(index="method", columns="k", values=["cut_ratio_mean", "cut_ratio_std"])
piv.index = piv.index.map(labels)
print("In-distribution test set (40 graphs), edge-cut ratio, mean / std over 5 seeds")
piv.round(3).sort_values(("cut_ratio_mean", 4))""")

code("""for f in ["training_curves.png", "cut_ratio_by_testset_k4.png", "size_generalisation.png",
          "pareto_lambda_sweep.png", "runtime_n500.png"]:
    display(Image(filename=f"results/figures/{f}"))""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "demo.ipynb")
print("wrote demo.ipynb")
