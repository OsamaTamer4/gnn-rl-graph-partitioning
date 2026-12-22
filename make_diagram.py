"""Draws the architecture diagram used in the report (results/figures/architecture.png)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
INK, INK2, BLUE, LB, GRAY = "#191919", "#666666", "#257de0", "#e3eefb", "#f2f2f2"
fig, ax = plt.subplots(figsize=(11, 3.4)); ax.set_xlim(0, 11); ax.set_ylim(-0.45, 3.4); ax.axis("off")
boxes = [
 (0.1, "Environment state", "graph A, partial\nassignment, current\nnode v (BFS order)", GRAY),
 (2.25, "Per-partition views", "k copies of node\nfeatures; view p marks\nnodes already in p", GRAY),
 (4.4, "GNN encoder", "3 × GraphSAGE-mean\nlayers, residual +\nLayerNorm, width 32", LB),
 (6.55, "Scoring head", "[h_v, mean h, mean h in p,\npartition & global\nfeatures] → MLP → logit p", LB),
 (8.7, "Masked softmax", "full partitions → −∞\nsample (train) /\nargmax (test)", GRAY),
]
for x, t, b, c in boxes:
    ax.add_patch(FancyBboxPatch((x, 0.9), 2.0, 1.7, boxstyle="round,pad=0.02,rounding_size=0.12", fc=c, ec="none"))
    ax.text(x + 1.0, 2.33, t, ha="center", va="center", fontsize=10.5, color=INK, weight="bold")
    ax.text(x + 1.0, 1.55, b, ha="center", va="center", fontsize=8.6, color=INK2, linespacing=1.35)
for x in [2.1, 4.25, 6.4, 8.55]:
    ax.add_patch(FancyArrowPatch((x, 1.75), (x + 0.15, 1.75), arrowstyle="-|>", mutation_scale=14, color=INK2, lw=1.4))
ax.add_patch(FancyArrowPatch((9.7, 0.85), (1.1, 0.85), connectionstyle="arc3,rad=-0.12", arrowstyle="-|>",
                             mutation_scale=14, color=BLUE, lw=1.6))
ax.text(5.4, -0.32, "action: assign v to partition p  →  reward −(new cut edges)/|E|  →  next node", ha="center",
        fontsize=9, color=BLUE)
ax.text(7.55, 3.05, "value head (critic) shares the same inputs, averaged over partitions", ha="center", fontsize=8.5,
        color=INK2, style="italic")
fig.savefig("results/figures/architecture.png", dpi=170, bbox_inches="tight"); print("ok")
