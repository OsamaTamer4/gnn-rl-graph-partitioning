# Project 3 — Multi-Objective Graph Partitioning Using GNN + RL

**Student:** _fill in name / ID_ (individual project)
**Course:** _fill in_  **Instructor:** _fill in_

A GraphSAGE-style GNN encoder trained with PPO assigns the nodes of a graph, one at a
time, to one of *k* partitions. The goal is to minimise the edge cut while keeping the
partitions balanced. It is compared with classical heuristics (random, greedy, spectral,
Kernighan–Lin, METIS), an RL agent without a GNN, a GNN trained without RL, and an ablation.

## 1. Problem formulation

| Item | Definition |
|---|---|
| Graph | Undirected, unweighted, static, homogeneous. Nodes = vertices to partition, edges = communication/affinity links. |
| Node features (per partition view *p*) | degree / max degree, assigned?, is current node?, fraction of neighbours already assigned, node is in *p*, node is in another partition |
| Partition features | share of current node's neighbours in *p* (÷ degree and ÷ assigned neighbours), load / capacity, free capacity / n, share of 2-hop neighbours (via unassigned neighbours) in *p* |
| Global features | progress t/n, 1/k |
| State | graph + current partial assignment + current node (nodes visited in a seeded BFS order) |
| Action | partition index for the current node (k actions) |
| Constraint handling | action masking: a partition is invalid once load ≥ cap = ⌈(1+ε)·n/k⌉, so balance violations are impossible |
| Reward | r_t = −(edges newly cut)/\|E\|, plus −λ·imbalance at the final step → return = −(cut ratio) − λ·imbalance |
| Discount / termination | γ = 1; episode ends when all n nodes are assigned |
| Environment type | synthetic simulator (graphs generated on the fly); real graphs used only for testing |

**GNN + RL model.** The GNN (3 layers, mean aggregation, residual + LayerNorm, width 32)
runs once per partition "view", so every node embedding encodes how partition *p* is laid
out within 3 hops. A shared scoring head turns [current-node embedding, graph mean, partition
mean, partition features, global features] into one logit per partition. The network is
therefore independent of *k* (trained on k ∈ {2, 4}). Trained with PPO (clip 0.2, GAE 0.95,
3 epochs, 4 minibatches, entropy 0.01). The checkpoint with the best validation score is kept.

## 2. Methods compared

| Method | Type | Purpose in the study |
|---|---|---|
| `random` | heuristic | lower bound (balanced random split, 5 seeds) |
| `greedy_bfs` | heuristic | same node order as the RL agent; picks the feasible partition with most assigned neighbours |
| `spectral` | classical | recursive Fiedler-vector bisection |
| `kernighan_lin` | classical | recursive Kernighan–Lin bisection (NetworkX) |
| `metis` | classical | multilevel METIS (pymetis), state-of-the-art reference |
| `gnn_gap` | GNN, no RL | unsupervised GNN, expected normalised-cut + balance loss (GAP-style), capacity-respecting rounding |
| `mlp_ppo` | RL, no GNN | same PPO and scoring head, but only the current node's raw + hand-crafted features |
| `gnn_ppo_1layer` | ablation | proposed model with 1 message-passing layer instead of 3 |
| `gnn_ppo` | **proposed** | GNN + PPO |
| `sweep_lam*` | sensitivity | GNN+PPO with ε = 0.30 and λ ∈ {0, 0.5, 2} (cut-vs-balance trade-off) |

All learned methods see the same number of training graphs (600 iterations × 16 = 9,600) from the same distribution.

## 3. Data

No download is needed.
* **Training:** generated on the fly — stochastic block models (2–4 communities) and random geometric graphs, n ∈ [30, 60].
* **Validation** (checkpoint selection only) and **test sets** are generated with a separate fixed seed (12345):
  * `test_id` — 40 graphs from the training families, n = 40–80
  * `test_n200`, `test_n500` — larger graphs (size generalisation)
  * `test_unseen_family` — Barabási–Albert, Watts–Strogatz, 2-D grids (topology generalisation)
  * `test_noise10`, `test_noise30` — `test_id` with 10 % / 30 % of edges rewired (robustness)
  * `test_real` — Zachary karate club, Les Misérables, Florentine families, Davis southern women (ship with NetworkX; public-domain research datasets)
* Every test set is evaluated with k = 2 and k = 4.

## 4. Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.10+ (tested on 3.13). No GPU needed.

## 5. Run

```bash
python run_all.py --quick      # ~3 min smoke test, writes to results/
python run_all.py              # full experiment (~1 h on 2 CPU cores; add --workers N for more cores)
python analyze.py results      # rebuild tables/figures from results/raw_results.csv
python report/export_tables.py && node report/build_report.js   # rebuild the Word report (needs Node.js + `npm install docx`)
```

**Checkpoints are not stored in this repository.** `demo.ipynb` loads them from `results/checkpoints/`, so run
`python run_all.py` first to create them. The saved notebook outputs can be viewed without running anything.

## 6. Outputs (`results/`)

| File | Content |
|---|---|
| `raw_results.csv` | one row per method × seed × test graph × k (cut, cut ratio, imbalance, violation, runtime) |
| `summary_table.csv` | mean ± std over seeds per method / test set / k, plus cut relative to METIS |
| `headline_table.csv` | compact cut-ratio table for the report |
| `stat_tests.csv` | paired Wilcoxon tests (GNN+PPO vs each comparison method) |
| `lambda_sweep_table.csv` | trade-off results for the λ sensitivity study |
| `training_info.csv` | training time and parameter count per run |
| `environment.json` | software versions, hardware, config, total wall time |
| `train_logs/*.csv` | per-iteration training curves |
| `checkpoints/*.pt` | best-validation model per run |
| `figures/*.png` | all plots used in the report |

## 7. Configuration & seeds

All hyperparameters are in `configs/default.yaml`. Seeds 0–4 for the main methods, 0–2 for the λ sweep, 12345 for the evaluation sets.

## 8. Project structure

```
configs/default.yaml   hyperparameters
src/graphs.py          graph generators, test sets, BFS order
src/env.py             batched partitioning environment (masking, reward)
src/models.py          GNN policy, MLP policy, GAP network
src/train.py           PPO training, GAP training, policy rollout
src/baselines.py       random, greedy, spectral, Kernighan-Lin, METIS, metrics
run_all.py             full experiment driver
analyze.py             tables, statistical tests, figures
make_diagram.py        architecture figure for the report
demo.ipynb             proof-of-concept notebook (uses saved checkpoints, runs in ~10 s)
report/                Word report (GNN_RL_Graph_Partitioning_Report.docx) and the scripts that build it
```

## 9. Reused code and AI assistance

* Libraries: PyTorch, NetworkX (graph generators, Kernighan–Lin), pymetis (METIS), NumPy/SciPy, pandas, matplotlib.
* The PPO, GNN layers and environment are written from scratch for this project (no Stable-Baselines3 / PyTorch Geometric).
* The GAP-style baseline follows the loss idea of Nazi et al., "GAP: Generalizable Approximate Graph Partitioning Framework" (2019).
* _State here which parts were written with AI assistance, as required by the assignment._

## 10. Limitations

Synthetic training graphs; small graph sizes (dense adjacency, O(n²) memory); fixed BFS node order; unweighted graphs only. See the report for the full discussion.
