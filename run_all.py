"""Run the full experiment: train every learned method for every seed, evaluate all
methods on all test sets, and write CSVs + figures.

    python run_all.py                 # full run (~1-1.5 h on 2 CPU cores)
    python run_all.py --quick         # smoke test (~3 min)
    python run_all.py --workers 4     # more parallel training jobs if you have cores
"""
import argparse, json, os, platform, sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.graphs import build_eval_sets, bfs_order
from src import baselines as BL
from src.baselines import metrics

SET_NAMES = ["test_id", "test_n200", "test_n500", "test_unseen_family", "test_noise10", "test_noise30", "test_real"]
EVAL_KS = [2, 4]


def order_for(set_name, i, A, eval_seed):
    rng = np.random.default_rng([eval_seed, SET_NAMES.index(set_name) if set_name in SET_NAMES else 99, i])
    return bfs_order(A, rng)


def evaluate_assignfn(fn, sets, set_names, ks, eps, eval_seed, method, seed):
    rows = []
    for sname in set_names:
        for i, (gid, A) in enumerate(sets[sname]):
            order = order_for(sname, i, A, eval_seed)
            for k in ks:
                t = time.perf_counter()
                a = fn(A, k, order)
                dt = (time.perf_counter() - t) * 1000
                m = metrics(A, np.asarray(a), k, eps)
                rows.append({"method": method, "seed": seed, "test_set": sname, "graph": gid, "n": len(A),
                             "m": int(A.sum() / 2), "k": k, "eps": eps, **m, "time_ms": dt})
    return rows


def job(args):
    kind, name, cfg, seed, out = args
    import torch
    torch.set_num_threads(1)
    from src.train import train_ppo, train_gap, run_policy, gap_partition
    sets = build_eval_sets(cfg["eval_set_seed"])
    tag = f"{name}_seed{seed}"
    log_p = os.path.join(out, "train_logs", tag + ".csv")
    ck_p = os.path.join(out, "checkpoints", tag + ".pt")
    if kind == "gap":
        model, ttrain = train_gap(cfg, seed, sets["val"], log_p, ck_p)
        fn = lambda A, k, order: gap_partition(model, A, k, cfg["eps"])
    else:
        model, ttrain = train_ppo(cfg, seed, sets["val"], log_p, ck_p)
        fn = lambda A, k, order: run_policy(model, A, k, cfg["eps"], cfg["lam"], order)
    set_names = cfg.get("_eval_sets", SET_NAMES)
    ks = cfg.get("_eval_ks", EVAL_KS)
    rows = evaluate_assignfn(fn, sets, set_names, ks, cfg["eps"], cfg["eval_set_seed"], name, seed)
    for r in rows:
        r["lam"] = cfg["lam"]
    n_params = sum(p.numel() for p in model.parameters())
    return rows, {"method": name, "seed": seed, "train_time_s": ttrain, "n_params": n_params}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "default.yaml"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    base = yaml.safe_load(open(args.config))
    if args.quick:
        base.update(iterations=20, val_every=10, seeds=[0, 1])
        base["lambda_sweep"]["seeds"] = [0]
    out = args.out
    for d in ["train_logs", "checkpoints", "figures"]:
        os.makedirs(os.path.join(out, d), exist_ok=True)

    # ----------------------------------------------------------- learned-method jobs
    jobs = []
    for name, over in base["methods"].items():
        for s in base["seeds"]:
            cfg = {**base, **over, "name": name}
            jobs.append(("ppo", name, cfg, s, out))
    for s in base["seeds"]:
        jobs.append(("gap", "gnn_gap", {**base, "name": "gnn_gap"}, s, out))
    sw = base["lambda_sweep"]
    for lam in sw["lams"]:
        for s in sw["seeds"]:
            cfg = {**base, "policy": "gnn", "name": f"sweep_lam{lam}", "eps": sw["eps"], "lam": lam,
                   "train_ks": sw["train_ks"], "_eval_sets": ["test_id"], "_eval_ks": [2]}
            jobs.append(("ppo", f"sweep_lam{lam}", cfg, s, out))

    t0 = time.time()
    rows, train_info = [], []
    print(f"Training {len(jobs)} jobs on {args.workers} workers ...", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for r, info in pool.imap_unordered(job, jobs):
            rows += r
            train_info.append(info)
            print(f"  finished {info['method']} seed {info['seed']} "
                  f"(train {info['train_time_s']:.0f}s, total elapsed {time.time() - t0:.0f}s)", flush=True)

    # ----------------------------------------------------------- classical baselines
    print("Evaluating classical baselines ...", flush=True)
    sets = build_eval_sets(base["eval_set_seed"])
    eps, es = base["eps"], base["eval_set_seed"]
    for s in base["seeds"]:
        rng = np.random.default_rng(1000 + s)
        rows += evaluate_assignfn(lambda A, k, o: BL.random_balanced(A, k, rng), sets, SET_NAMES, EVAL_KS, eps, es, "random", s)
    rows += evaluate_assignfn(lambda A, k, o: BL.greedy_bfs(A, k, o, eps), sets, SET_NAMES, EVAL_KS, eps, es, "greedy_bfs", 0)
    rows += evaluate_assignfn(lambda A, k, o: BL.spectral(A, k), sets, SET_NAMES, EVAL_KS, eps, es, "spectral", 0)
    rows += evaluate_assignfn(lambda A, k, o: BL.kernighan_lin(A, k, seed=0), sets, SET_NAMES, EVAL_KS, eps, es, "kernighan_lin", 0)
    rows += evaluate_assignfn(lambda A, k, o: BL.metis(A, k, eps), sets, SET_NAMES, EVAL_KS, eps, es, "metis", 0)
    # baselines under the looser lambda-sweep constraint
    e2 = sw["eps"]
    for nm, fn in [("greedy_bfs", lambda A, k, o: BL.greedy_bfs(A, k, o, e2)), ("metis", lambda A, k, o: BL.metis(A, k, e2))]:
        r = evaluate_assignfn(fn, sets, ["test_id"], [2], e2, es, f"sweep_{nm}", 0)
        rows += r

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "raw_results.csv"), index=False)
    pd.DataFrame(train_info).sort_values(["method", "seed"]).to_csv(os.path.join(out, "training_info.csv"), index=False)

    import torch, networkx
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "networkx": networkx.__version__,
           "numpy": np.__version__, "platform": platform.platform(), "processor": platform.processor(),
           "cpu_count": os.cpu_count(), "workers": args.workers, "total_wall_time_s": time.time() - t0,
           "quick": args.quick, "config": base}
    json.dump(env, open(os.path.join(out, "environment.json"), "w"), indent=2, default=str)

    from analyze import analyze
    analyze(out)
    print(f"All done in {time.time() - t0:.0f}s. Results in {out}")


if __name__ == "__main__":
    main()
