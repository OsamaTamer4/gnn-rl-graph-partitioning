"""Exports the numbers used in the Word report to report/report_data.json."""
import json, os, pandas as pd
R = os.path.join(os.path.dirname(__file__), "..", "results")
s = pd.read_csv(f"{R}/summary_table.csv")
st = pd.read_csv(f"{R}/stat_tests.csv")
sw = pd.read_csv(f"{R}/lambda_sweep_table.csv")
ti = pd.read_csv(f"{R}/training_info.csv")
M = ["random","greedy_bfs","spectral","kernighan_lin","metis","gnn_gap","mlp_ppo","gnn_ppo_1layer","gnn_ppo"]
SETS = ["test_id","test_n200","test_n500","test_unseen_family","test_noise10","test_noise30","test_real"]
out = {"main": {}, "imb": {}, "stats": [], "sweep": [], "train": [], "time": []}
for k in [2, 4]:
    rows = []
    for m in M:
        r = []
        for ts in SETS:
            x = s[(s.method == m) & (s.test_set == ts) & (s.k == k)].iloc[0]
            r.append([round(x.cut_ratio_mean, 3), round(x.cut_ratio_std, 3)])
        rows.append([m, r])
    out["main"][k] = rows
for m in M:
    r = []
    for k in [2, 4]:
        x = s[(s.method == m) & (s.test_set == "test_id") & (s.k == k)].iloc[0]
        r += [round(x.imbalance_mean, 3), round(x.violation_rate * 100, 1), round(x.cut_vs_metis, 2)]
    out["imb"][m] = r
for ts in ["test_id", "test_unseen_family", "test_noise30"]:
    for k in [2, 4]:
        for b in ["greedy_bfs", "mlp_ppo", "gnn_gap", "gnn_ppo_1layer", "metis"]:
            x = st[(st.test_set == ts) & (st.k == k) & (st.method_b == b)].iloc[0]
            out["stats"].append([ts, k, b, round(x.mean_a, 3), round(x.mean_b, 3), round(x.a_better_on_frac_graphs * 100),
                                 None if pd.isna(x.wilcoxon_p) else float(x.wilcoxon_p)])
for _, x in sw.iterrows():
    out["sweep"].append([x.method, round(x.cut_ratio_mean, 3), None if pd.isna(x.cut_ratio_std) else round(x.cut_ratio_std, 3),
                         round(x.imbalance_mean, 3), None if pd.isna(x.imbalance_std) else round(x.imbalance_std, 3), int(x.n_seeds)])
g = ti.groupby("method").agg(t=("train_time_s", "mean"), sd=("train_time_s", "std"), p=("n_params", "first")).reset_index()
for _, x in g.iterrows():
    out["train"].append([x.method, round(x.t), round(x.sd), int(x.p)])
for m in M:
    r = []
    for ts in ["test_id", "test_n200", "test_n500"]:
        r.append(round(float(s[(s.method == m) & (s.test_set == ts) & (s.k == 4)].time_ms_mean.iloc[0]), 2))
    out["time"].append([m, r])
json.dump(out, open(os.path.join(os.path.dirname(__file__), "report_data.json"), "w"), indent=1)
print("ok")
