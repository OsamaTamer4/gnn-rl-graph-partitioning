"""Build summary tables, statistical tests and figures from results/raw_results.csv.

    python analyze.py [results_dir]
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

MAIN = ["random", "greedy_bfs", "spectral", "kernighan_lin", "metis", "gnn_gap", "mlp_ppo", "gnn_ppo_1layer", "gnn_ppo"]
LABEL = {"random": "Random (balanced)", "greedy_bfs": "Greedy BFS", "spectral": "Spectral bisection",
         "kernighan_lin": "Kernighan-Lin", "metis": "METIS", "gnn_gap": "GNN, no RL (GAP-style)",
         "mlp_ppo": "PPO, no GNN (MLP)", "gnn_ppo_1layer": "GNN+PPO, 1 layer (ablation)",
         "gnn_ppo": "GNN+PPO (proposed)"}
SETS = {"test_id": "In-distribution", "test_n200": "Larger graphs n=200", "test_n500": "Larger graphs n=500",
        "test_unseen_family": "Unseen families (BA/WS/grid)", "test_noise10": "10% edges rewired",
        "test_noise30": "30% edges rewired", "test_real": "Real graphs (NetworkX)"}

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, INK, INK2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def summarize(df):
    """Per (method, test set, k): mean over graphs inside each seed, then mean/std over seeds."""
    per_seed = df.groupby(["method", "test_set", "k", "seed"]).agg(
        cut_ratio=("cut_ratio", "mean"), imbalance=("imbalance", "mean"), violation=("violation", "mean"),
        time_ms=("time_ms", "mean"), n_graphs=("graph", "nunique")).reset_index()
    s = per_seed.groupby(["method", "test_set", "k"]).agg(
        cut_ratio_mean=("cut_ratio", "mean"), cut_ratio_std=("cut_ratio", "std"),
        imbalance_mean=("imbalance", "mean"), violation_rate=("violation", "mean"),
        time_ms_mean=("time_ms", "mean"), n_seeds=("seed", "nunique"), n_graphs=("n_graphs", "first")).reset_index()
    s["cut_ratio_std"] = s["cut_ratio_std"].fillna(0.0)
    return s


def ratio_to_metis(df):
    met = df[df.method == "metis"][["test_set", "graph", "k", "cut"]].rename(columns={"cut": "metis_cut"})
    d = df.merge(met, on=["test_set", "graph", "k"])
    d["cut_vs_metis"] = (d["cut"] + 1) / (d["metis_cut"] + 1)
    return d.groupby(["method", "test_set", "k"])["cut_vs_metis"].mean().reset_index()


def stats_tests(df):
    out = []
    pairs = [("gnn_ppo", "mlp_ppo"), ("gnn_ppo", "greedy_bfs"), ("gnn_ppo", "gnn_gap"),
             ("gnn_ppo", "gnn_ppo_1layer"), ("gnn_ppo", "metis")]
    g = df.groupby(["method", "test_set", "k", "graph"])["cut_ratio"].mean()   # average over seeds per graph
    for ts in df.test_set.unique():
        for k in sorted(df.k.unique()):
            for a, b in pairs:
                try:
                    xa, xb = g.loc[a, ts, k], g.loc[b, ts, k]
                except KeyError:
                    continue
                xa, xb = xa.align(xb, join="inner")
                if len(xa) < 6 or np.allclose(xa.values, xb.values):
                    p = np.nan
                else:
                    p = wilcoxon(xa.values, xb.values).pvalue
                out.append({"test_set": ts, "k": k, "method_a": a, "method_b": b, "n_graphs": len(xa),
                            "mean_a": xa.mean(), "mean_b": xb.mean(), "mean_diff_a_minus_b": (xa - xb).mean(),
                            "a_better_on_frac_graphs": float((xa < xb - 1e-9).mean()), "wilcoxon_p": p})
    return pd.DataFrame(out)


def fig_main_bars(s, out, ncol=4, suffix=""):
    sets = [x for x in SETS if x in s.test_set.unique()]
    for k in sorted(s.k.unique()):
        nrow = int(np.ceil(len(sets) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), sharey=True)
        axes = np.atleast_1d(axes).ravel()
        for ax, ts in zip(axes, sets):
            d = s[(s.test_set == ts) & (s.k == k)].set_index("method").reindex(MAIN).dropna(subset=["cut_ratio_mean"])
            y = np.arange(len(d))
            cols = [BLUE if m == "gnn_ppo" else GRAY for m in d.index]
            ax.barh(y, d.cut_ratio_mean, xerr=d.cut_ratio_std, color=cols, height=0.62,
                    error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
            for yi, v in zip(y, d.cut_ratio_mean):
                ax.text(v + d.cut_ratio_mean.max() * 0.04, yi, f"{v:.3f}", va="center", fontsize=8, color=INK)
            ax.set_yticks(y, [LABEL[m] for m in d.index], fontsize=8)
            ax.set_title(SETS[ts], fontsize=10, color=INK, loc="left")
            ax.set_xlim(0, d.cut_ratio_mean.max() * 1.3)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("edge-cut ratio (lower is better)", fontsize=8)
        for ax in axes[len(sets):]:
            ax.axis("off")
        fig.suptitle(f"Edge-cut ratio by method, k = {k} partitions (mean ± std over seeds)", x=0.01, ha="left",
                     color=INK, fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "figures", f"cut_ratio_by_testset_k{k}{suffix}.png"))
        plt.close(fig)


def fig_training(out):
    logdir = os.path.join(out, "train_logs")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for m, col in [("gnn_ppo", BLUE), ("mlp_ppo", ORANGE), ("gnn_ppo_1layer", AQUA)]:
        fs = sorted(f for f in os.listdir(logdir) if f.startswith(m + "_seed"))
        if not fs:
            continue
        curves = [pd.read_csv(os.path.join(logdir, f)).dropna(subset=["val_score"]) for f in fs]
        x = curves[0]["graphs_seen"].values
        Y = np.stack([c["val_score"].values[: len(x)] for c in curves])
        mu, sd = Y.mean(0), Y.std(0)
        ax.plot(x, mu, color=col, lw=2, label=LABEL[m])
        ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
    ax.set_xlabel("training graphs seen")
    ax.set_ylabel("validation score\n(cut ratio + λ·imbalance, lower is better)")
    ax.set_title("PPO training curves (mean ± std over seeds)", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(out, "figures", "training_curves.png"))
    plt.close(fig)


def fig_size_generalisation(s, out):
    order = [("test_id", 45), ("test_n200", 200), ("test_n500", 500)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, k in zip(axes, [2, 4]):
        for m, col in [("gnn_ppo", BLUE), ("mlp_ppo", ORANGE), ("greedy_bfs", AQUA), ("metis", YELLOW)]:
            pts = []
            for ts, n in order:
                r = s[(s.method == m) & (s.test_set == ts) & (s.k == k)]
                if len(r):
                    pts.append((n, r.cut_ratio_mean.iloc[0], r.cut_ratio_std.iloc[0]))
            if not pts:
                continue
            x, y, e = map(np.array, zip(*pts))
            ax.errorbar(x, y, yerr=e, color=col, lw=2, marker="o", ms=6, capsize=2, label=LABEL[m])
        ax.set_xscale("log")
        ax.set_xticks([45, 200, 500], ["in-dist. test\n(n=40-80)", "200", "500"])
        ax.minorticks_off()
        ax.set_title(f"k = {k}", loc="left", color=INK)
        ax.set_xlabel("graph size (nodes)")
        ax.set_ylabel("edge-cut ratio")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Size generalisation: policies trained on n = 30-60", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "size_generalisation.png"))
    plt.close(fig)


def fig_pareto(df, out):
    d = df[df.method.str.startswith("sweep_")]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    lam_methods = sorted([m for m in d.method.unique() if "lam" in m], key=lambda m: float(m.split("lam")[1]))
    per_seed = d.groupby(["method", "seed"]).agg(c=("cut_ratio", "mean"), i=("imbalance", "mean")).reset_index()
    xs, ys = [], []
    for m in lam_methods:
        p = per_seed[per_seed.method == m]
        ax.scatter(p.i, p.c, color=BLUE, s=22, alpha=0.35, lw=0)
        xs.append(p.i.mean()); ys.append(p.c.mean())
        ax.annotate(f"λ = {m.split('lam')[1]}", (p.i.mean(), p.c.mean()), textcoords="offset points",
                    xytext=(8, 4), fontsize=8, color=INK)
    ax.plot(xs, ys, color=BLUE, lw=2, marker="o", ms=8, label="GNN+PPO (mean over seeds)")
    for m, col, mk in [("sweep_greedy_bfs", AQUA, "s"), ("sweep_metis", YELLOW, "D")]:
        p = per_seed[per_seed.method == m]
        if len(p):
            ax.scatter(p.i.mean(), p.c.mean(), color=col, marker=mk, s=70, edgecolor="white", lw=2,
                       label=LABEL[m.replace("sweep_", "")], zorder=3)
    ax.set_xlabel("imbalance  (max load / (n/k) − 1)")
    ax.set_ylabel("edge-cut ratio")
    ax.set_title("Cut vs. balance trade-off (k = 2, capacity slack ε = 0.30)", loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(out, "figures", "pareto_lambda_sweep.png"))
    plt.close(fig)


def fig_runtime(s, out):
    d = s[(s.test_set == "test_n500") & (s.k == 4)].set_index("method").reindex(MAIN).dropna(subset=["time_ms_mean"])
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(d))
    ax.barh(y, d.time_ms_mean, color=[BLUE if m == "gnn_ppo" else GRAY for m in d.index], height=0.62)
    ax.set_xscale("log")
    for yi, v in zip(y, d.time_ms_mean):
        ax.text(v * 1.15, yi, f"{v:.0f} ms" if v >= 1 else f"{v:.2f} ms", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [LABEL[m] for m in d.index], fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("inference time per graph, ms (log scale, single CPU thread)")
    ax.set_title("Runtime on n = 500 graphs, k = 4", loc="left", color=INK)
    fig.savefig(os.path.join(out, "figures", "runtime_n500.png"))
    plt.close(fig)


def fig_example(out):
    """Karate-club partitions from the proposed policy (seed 0) and METIS."""
    import torch, networkx as nx
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.train import make_policy, run_policy
    from src.baselines import metis, metrics
    from src.graphs import real_graphs
    from run_all import order_for
    ck = os.path.join(out, "checkpoints", "gnn_ppo_seed0.pt")
    if not os.path.exists(ck):
        return
    c = torch.load(ck, weights_only=False)
    model = make_policy(c["cfg"]); model.load_state_dict(c["state_dict"]); model.eval()
    A = real_graphs()["karate_club"]
    order = order_for("test_real", 0, A, c["cfg"]["eval_set_seed"])
    G = nx.from_numpy_array(A)
    pos = nx.spring_layout(G, seed=3)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (name, a) in zip(axes, [("GNN+PPO (proposed)", run_policy(model, A, 2, c["cfg"]["eps"], c["cfg"]["lam"], order)),
                                    ("METIS", metis(A, 2, c["cfg"]["eps"]))]):
        m = metrics(A, np.asarray(a), 2, c["cfg"]["eps"])
        cut_e = [(u, v) for u, v in G.edges() if a[u] != a[v]]
        keep_e = [(u, v) for u, v in G.edges() if a[u] == a[v]]
        nx.draw_networkx_edges(G, pos, edgelist=keep_e, ax=ax, edge_color=GRID, width=1)
        nx.draw_networkx_edges(G, pos, edgelist=cut_e, ax=ax, edge_color="#ec4647", width=1.2, style="dashed")
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[BLUE if x == 0 else ORANGE for x in a], node_size=110,
                               edgecolors="white", linewidths=1.5)
        ax.set_title(f"{name}: {int(m['cut'])} cut edges (dashed), imbalance {m['imbalance']:.2f}",
                     fontsize=9, color=INK, loc="left")
        ax.axis("off")
    fig.suptitle("Zachary karate club, k = 2", x=0.01, ha="left", color=INK)
    fig.savefig(os.path.join(out, "figures", "example_karate_partition.png"))
    plt.close(fig)


def analyze(out):
    df = pd.read_csv(os.path.join(out, "raw_results.csv"))
    main = df[~df.method.str.startswith("sweep_")]
    s = summarize(main)
    s = s.merge(ratio_to_metis(main), on=["method", "test_set", "k"], how="left")
    s["method_label"] = s.method.map(LABEL)
    s["order"] = s.method.map({m: i for i, m in enumerate(MAIN)})
    s = s.sort_values(["test_set", "k", "order"]).drop(columns="order")
    s.to_csv(os.path.join(out, "summary_table.csv"), index=False)
    sweep = df[df.method.str.startswith("sweep_")]
    if len(sweep):
        sw = sweep.groupby(["method", "seed"]).agg(cut_ratio=("cut_ratio", "mean"), imbalance=("imbalance", "mean")).reset_index()
        sw.groupby("method").agg(cut_ratio_mean=("cut_ratio", "mean"), cut_ratio_std=("cut_ratio", "std"),
                                 imbalance_mean=("imbalance", "mean"), imbalance_std=("imbalance", "std"),
                                 n_seeds=("seed", "nunique")).reset_index().to_csv(
            os.path.join(out, "lambda_sweep_table.csv"), index=False)
    stats_tests(main).to_csv(os.path.join(out, "stat_tests.csv"), index=False)
    # compact headline table (k=2 and k=4, all test sets) for the report
    piv = s.assign(cell=s.cut_ratio_mean.map("{:.3f}".format) + " ± " + s.cut_ratio_std.map("{:.3f}".format))
    piv = piv.pivot_table(index=["method_label"], columns=["k", "test_set"], values="cell", aggfunc="first")
    piv.reindex([LABEL[m] for m in MAIN]).to_csv(os.path.join(out, "headline_table.csv"))
    fig_main_bars(s, out)
    fig_main_bars(s, out, ncol=2, suffix="_tall")   # portrait version for the Word report
    fig_training(out)
    fig_size_generalisation(s, out)
    fig_pareto(df, out)
    fig_runtime(s, out)
    try:
        fig_example(out)
    except Exception as e:  # figure is optional
        print("example figure skipped:", e)
    print("Analysis written to", out)


if __name__ == "__main__":
    analyze(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
