// Builds report/GNN_RL_Graph_Partitioning_Report.docx from results/ (run: node report/build_report.js)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, Footer, PageNumber, PageBreak, TableOfContents,
  VerticalAlign,
} = require("docx");

const ROOT = path.join(__dirname, "..");
const FIG = path.join(ROOT, "results", "figures");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "report_data.json"), "utf8"));

const FONT = "Arial";
const INK2 = "555555";
const PAGE_W = 11906, MARGIN = 1440, TEXT_W = PAGE_W - 2 * MARGIN; // A4, 1" margins -> 9026 DXA

// ---------------------------------------------------------------- helpers
function runs(text, base = {}) {
  const parts = text.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g).filter(Boolean);
  return parts.map((p) => {
    if (p.startsWith("**")) return new TextRun({ text: p.slice(2, -2), bold: true, ...base });
    if (p.startsWith("`")) return new TextRun({ text: p.slice(1, -1), font: "Consolas", size: 19, ...base });
    if (p.startsWith("*") && p.length > 2) return new TextRun({ text: p.slice(1, -1), italics: true, ...base });
    return new TextRun({ text: p, ...base });
  });
}
const P = (t, o = {}) => new Paragraph({ children: runs(t), spacing: { after: 140, line: 276 }, alignment: AlignmentType.JUSTIFIED, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const B = (t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(t), spacing: { after: 80, line: 264 } });
const N = (t) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs(t), spacing: { after: 80, line: 264 } });
const EQ = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 140 },
  children: [new TextRun({ text: t, font: "Cambria Math", size: 22 })] });
const CODE = (lines) => lines.map((l, i) => new Paragraph({
  shading: { type: ShadingType.CLEAR, fill: "F3F4F6", color: "auto" },
  spacing: { after: 0, before: i === 0 ? 80 : 0, line: 240 }, indent: { left: 200, right: 200 },
  children: [new TextRun({ text: l || " ", font: "Consolas", size: 17 })],
})).concat([new Paragraph({ spacing: { after: 120 }, children: [] })]);
const CAP = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 220 }, keepLines: true,
  children: runs(t, { size: 18, color: INK2 }) });
const TCAP = (t) => new Paragraph({ spacing: { before: 160, after: 80 }, keepNext: true, children: runs(t, { size: 18, color: INK2 }) });

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}
function FIGURE(name, widthIn, caption) {
  const { w, h, data } = pngSize(path.join(FIG, name));
  const wpx = widthIn * 96;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
      children: [new ImageRun({ type: "png", data, transformation: { width: wpx, height: wpx * h / w } })] }),
    CAP(caption),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function cell(content, width, opts = {}) {
  const paras = (Array.isArray(content) ? content : [content]).map((t) => new Paragraph({
    alignment: opts.align || AlignmentType.LEFT, spacing: { after: 0, line: 240 },
    children: runs(String(t), { size: opts.size || 18, bold: opts.bold, color: opts.color }),
  }));
  return new TableCell({
    borders, width: { size: width, type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    shading: opts.fill ? { fill: opts.fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 }, children: paras,
  });
}
function TABLE(header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const align = opts.align || widths.map((_, i) => (i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER));
  const hl = opts.highlightRow;
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], { bold: true, fill: "E8EEF7", align: align[i], size: opts.size })) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], {
        align: align[i], size: opts.size, fill: hl === ri ? "EAF2FD" : undefined, bold: hl === ri && i === 0 })) })),
    ],
  });
}

const LABEL = {
  random: "Random (balanced)", greedy_bfs: "Greedy BFS", spectral: "Spectral bisection", kernighan_lin: "Kernighan–Lin",
  metis: "METIS", gnn_gap: "GNN, no RL (GAP-style)", mlp_ppo: "PPO, no GNN (MLP)", gnn_ppo_1layer: "GNN+PPO, 1 layer (ablation)",
  gnn_ppo: "GNN+PPO (proposed)",
};
const SETLAB = ["In-dist.", "n=200", "n=500", "Unseen family", "10% rewired", "30% rewired", "Real"];

function mainTable(k) {
  const rows = D.main[k].map(([m, vals]) => {
    // bold the best learned value and mark the best overall per column
    return [LABEL[m], ...vals.map(([mu, sd]) => [mu.toFixed(3), "±" + sd.toFixed(3)])];
  });
  // find column minima
  const cols = SETLAB.length;
  for (let c = 0; c < cols; c++) {
    let best = Infinity, bi = -1;
    D.main[k].forEach(([m, vals], i) => { if (vals[c][0] < best) { best = vals[c][0]; bi = i; } });
    rows[bi][c + 1][0] = "**" + rows[bi][c + 1][0] + "**";
  }
  const w0 = 2300, wc = Math.floor((TEXT_W - w0) / cols);
  return TABLE(["Method", ...SETLAB], rows, [w0, ...Array(cols).fill(wc)], { size: 16, highlightRow: 8 });
}

const fmtP = (p) => (p === null ? "n/a" : p < 0.001 ? "<0.001" : p.toFixed(3));

// ---------------------------------------------------------------- content
const c = [];

// Title page
c.push(new Paragraph({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "Multi-Objective Graph Partitioning", font: FONT, size: 44, bold: true })] }));
c.push(new Paragraph({ spacing: { after: 400 }, alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "Using Graph Neural Networks and Reinforcement Learning", font: FONT, size: 30 })] }));
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1400 },
  children: [new TextRun({ text: "Experimental Results Report — Project 3", size: 24, color: INK2 })] }));
const tp = [["Course / Department", "________________________________"], ["Student name", "________________________________"],
  ["Student ID", "________________________________"], ["Instructor", "________________________________"],
  ["Submission date", "________________________________"]];
c.push(new Table({ width: { size: 7000, type: WidthType.DXA }, columnWidths: [2600, 4400], alignment: AlignmentType.CENTER,
  rows: tp.map(([a, b]) => new TableRow({ children: [
    new TableCell({ width: { size: 2600, type: WidthType.DXA }, borders: { top: { style: BorderStyle.NONE }, bottom: { style: BorderStyle.NONE }, left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE } },
      margins: { top: 80, bottom: 80 }, children: [new Paragraph({ children: [new TextRun({ text: a, bold: true, size: 22 })] })] }),
    new TableCell({ width: { size: 4400, type: WidthType.DXA }, borders: { top: { style: BorderStyle.NONE }, bottom: { style: BorderStyle.NONE }, left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE } },
      margins: { top: 80, bottom: 80 }, children: [new Paragraph({ children: [new TextRun({ text: b, size: 22 })] })] }),
  ] })) }));
c.push(new Paragraph({ children: [new PageBreak()] }));

// Abstract + TOC
c.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Abstract")] }));
c.push(P("Balanced graph partitioning — splitting a graph into *k* groups of nearly equal size while cutting as few edges as possible — is NP-hard and is normally solved with hand-designed heuristics such as METIS. This project studies whether a learned policy can do the same job. Partitioning is formulated as a sequential decision process in which an agent visits the nodes in breadth-first order and assigns each to a partition; capacity constraints are enforced by action masking and the reward is the negative number of newly cut edges plus a weighted imbalance penalty. The policy uses a three-layer GraphSAGE-style graph neural network that is run once per partition “view”, which makes one network usable for any *k*, and it is trained with Proximal Policy Optimization (PPO) on synthetic stochastic-block-model and random-geometric graphs of 30–60 nodes."));
c.push(P("Across 5 random seeds and seven test sets (in-distribution, 200- and 500-node graphs, unseen graph families, rewired edges and four real graphs), the GNN+PPO policy cuts about half as many edges as a greedy heuristic that uses the same node order (in-distribution edge-cut ratio 0.103 vs 0.195 for k=2; 0.239 vs 0.335 for k=4) and is significantly better than the same PPO agent without a GNN (0.132 and 0.286; Wilcoxon p<0.01). Three message-passing layers beat one layer at k=4, and GNN+PPO beats an unsupervised GNN without RL at k=4 (0.239 vs 0.261, p=0.036) but not at k=2. METIS remains clearly best (0.074 and 0.193), and the learned policy is 50–600 times slower at inference. The learned approach therefore narrows, but does not close, the gap to classical partitioners."));
c.push(new Paragraph({ children: [new TextRun({ text: "Keywords: ", bold: true }), new TextRun("graph partitioning, graph neural networks, reinforcement learning, PPO, combinatorial optimization, METIS")], spacing: { after: 300 } }));
c.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Contents")] }));
c.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
c.push(new Paragraph({ children: [new TextRun({ text: "(If the table of contents is empty, right-click it in Word and choose Update Field.)", size: 16, color: INK2, italics: true })] }));
c.push(new Paragraph({ children: [new PageBreak()] }));

// 1 Introduction
c.push(H1("1. Introduction and problem definition"));
c.push(H2("1.1 Motivation"));
c.push(P("Many computing problems require a graph to be divided into parts of similar size with few connections between them. Distributing a simulation mesh over processors, placing the shards of a database, laying out circuit components and splitting a social network for parallel analytics all reduce to this problem: balanced parts keep the workload even and few cut edges keep communication low. Even two-way balanced partitioning (graph bisection) is NP-complete [6], and balanced k-way partitioning cannot be approximated within any finite factor in polynomial time unless P=NP [7], so practical tools rely on heuristics refined over decades [1–4]."));
c.push(P("Graph neural networks (GNNs) learn representations of graph structure, and reinforcement learning (RL) learns sequential decision policies from reward alone. Their combination has produced competitive heuristics for several combinatorial problems [9, 10]. The question this project asks is narrower and practical: given a fair, controlled comparison, how close does a straightforward GNN+RL partitioner get to the established classical tools, and which of its components matter?"));
c.push(H2("1.2 Formal problem"));
c.push(P("Let G = (V, E) be an undirected graph with n = |V| nodes and m = |E| edges. A k-way partition is an assignment π : V → {1, …, k}. The two objectives are the edge-cut ratio and the imbalance:"));
c.push(EQ("cut(π) = |{(u,v) ∈ E : π(u) ≠ π(v)}| / m        imb(π) = max_p |V_p| / (n/k) − 1"));
c.push(P("A hard capacity constraint |V_p| ≤ cap = ⌈(1+ε)·n/k⌉ is imposed with ε = 0.05 in the main experiments. Within that constraint the agent minimises cut(π) + λ·imb(π), with λ = 1. Section 6.5 relaxes the constraint (ε = 0.30) and varies λ to expose the trade-off between the two objectives, as the assignment requires for multi-objective variants."));
c.push(H2("1.3 Research questions and scope"));
c.push(N("**RQ1 – Effectiveness.** Does a GNN+PPO policy produce better partitions than simple heuristics and than classical methods?"));
c.push(N("**RQ2 – Components.** Is the learned GNN encoder necessary, is RL necessary, and does message-passing depth matter?"));
c.push(N("**RQ3 – Generalisation and robustness.** Does a policy trained on small synthetic graphs transfer to larger graphs, unseen topologies, noisy edges and real graphs?"));
c.push(N("**RQ4 – Trade-offs and cost.** How does the reward weight λ trade cut against balance, and what does the learned approach cost in training and inference time?"));
c.push(P("The scope is undirected, unweighted graphs of up to 500 nodes with k ∈ {2, 4}, trained on a CPU. Combining an existing GNN layer with PPO is not claimed as a new method. The specific design choices studied here are (i) running the encoder once per partition view so that one policy works for any k, and (ii) a controlled evaluation protocol in which every order-dependent method uses the same node order and every learned method receives the same training budget."));

// 2 Related work
c.push(H1("2. Related work"));
c.push(P("**Classical partitioning.** Kernighan and Lin [1] introduced iterative improvement by swapping node pairs across a bisection, the basis of most refinement procedures. Spectral methods split the graph using the Fiedler vector of the Laplacian [2, 3]. Multilevel methods, most prominently METIS [4], coarsen the graph, partition the small coarse graph and refine while uncoarsening; they remain the standard tools in practice. Buluç et al. [5] survey the field."));
c.push(P("**Graph neural networks.** GraphSAGE [8] learns node embeddings by aggregating neighbour features and, unlike transductive embeddings, applies to graphs not seen in training. This inductive property is what allows one trained policy to partition new graphs of different sizes."));
c.push(P("**Learning combinatorial optimisation.** Khalil et al. [9] combined graph embeddings with Q-learning to build solutions to graph problems greedily, one node at a time; Kool et al. [10] trained attention models with policy gradients for routing problems; Bengio et al. [11] review the area and caution that learned heuristics must be compared against strong classical baselines. For partitioning specifically, GAP [12] trains a GNN without RL by minimising a differentiable expected normalised cut with a balance term, and Gatti et al. [13] combine GNNs with RL inside a multilevel scheme for partitioning and refinement."));
c.push(P("**RL algorithm.** PPO [14] is a policy-gradient method whose clipped surrogate objective allows several update epochs on each batch of experience; generalised advantage estimation (GAE) [15] reduces the variance of the advantage estimates. This project uses PPO with GAE and builds the GAP-style GNN model as the non-RL baseline."));

// 3 Dataset
c.push(H1("3. Dataset and graph construction"));
c.push(H2("3.1 Graph sources"));
c.push(P("The environment is **synthetic**: training graphs are generated on the fly, so no dataset is downloaded. Two generator families are used for training. **Stochastic block models** (SBM) [17] have 2–4 planted communities with within-community edge probability drawn from U(0.12, 0.30) and between-community probability from U(0.005, 0.03); they have a known community structure. **Random geometric graphs** place n points in the unit square and connect points closer than r = √(6/(πn)) (average degree ≈ 6); they resemble finite-element meshes, the traditional application of partitioning. Any disconnected component is joined to the largest one with a random edge so that every node has at least one neighbour."));
c.push(P("For testing, three further synthetic families are held out entirely from training — Barabási–Albert scale-free graphs [18] (m ∈ {2, 3}), Watts–Strogatz small-world graphs [19] (degree 6, rewiring 0.1) and 2-D grids (7×7, 8×8, 9×9) — together with four small real social networks distributed with NetworkX [20] (BSD-3 licence): Zachary’s karate club (34 nodes, 78 edges) [16], Les Misérables character co-occurrence (77, 254), Florentine families (15, 20) and Davis’ Southern women (32, 89). These are classic public research datasets with no personal data beyond historical or fictional names."));
c.push(H2("3.2 Graph definition and features"));
c.push(P("Each graph is **undirected, unweighted, static and homogeneous** (one node type and one edge type), stored as a dense adjacency matrix. The graph itself never changes during an episode; what changes is the partial assignment, which is part of the state. Node, partition and global features are listed in Table 1. All features are normalised so that they do not depend on the absolute graph size, which is what allows a policy trained on 30–60 nodes to run on 500-node graphs."));
c.push(TCAP("**Table 1.** Input features (computed fresh at every step). Node features are built once per partition view p."));
c.push(TABLE(["Level", "Feature", "Definition"], [
  ["Node (×k views)", "degree", "deg(v) / max degree in the graph"],
  ["", "assigned", "1 if v already has a partition"],
  ["", "current", "1 if v is the node being assigned now"],
  ["", "assigned-neighbour share", "fraction of v’s neighbours already assigned"],
  ["", "in p / in other", "1 if v is in partition p / in another partition (view-specific)"],
  ["Partition p", "neighbour share", "current node’s neighbours in p ÷ degree, and ÷ (assigned neighbours + 1)"],
  ["", "load", "|V_p| / cap and remaining capacity / n"],
  ["", "2-hop share", "share of 2-hop neighbours (reached via unassigned neighbours) that lie in p"],
  ["Global", "progress, k", "t / n and 1 / k"],
], [1900, 2300, 4826], { align: [AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.LEFT] }));
c.push(H2("3.3 Splits and leakage prevention"));
c.push(P("Training graphs are drawn from a random stream seeded by the training seed (0–4). Validation and test graphs are generated once from a separate fixed seed (12345); the validation set (20 graphs, n = 40–80) is used only to select the best checkpoint. The test sets are listed in Table 2. Because the generators are continuous random processes and the seeds differ, a test graph identical to a training graph is practically impossible, and no hyperparameter was tuned on any test set."));
c.push(TCAP("**Table 2.** Evaluation sets. Every set is evaluated at k = 2 and k = 4."));
c.push(TABLE(["Set", "Graphs", "Size (nodes)", "Purpose"], [
  ["Validation", "20", "40–80", "checkpoint selection only"],
  ["In-distribution (test_id)", "40", "40–80 (mean 60, 167 edges)", "main comparison"],
  ["Larger, n=200 / n=500", "10 / 5", "200 / 500", "size generalisation (≥3× training size)"],
  ["Unseen families", "30", "40–81", "topology generalisation (BA, WS, grid)"],
  ["10% / 30% rewired", "40 / 40", "40–80", "robustness to edge noise"],
  ["Real graphs", "4", "15–77", "transfer to real networks"],
], [2700, 1000, 2400, 2926], { align: [AlignmentType.LEFT, AlignmentType.CENTER, AlignmentType.CENTER, AlignmentType.LEFT] }));
c.push(H2("3.4 Limitations of the data"));
c.push(P("Synthetic graphs are cleaner than most real workloads, and the real-graph set is small (four graphs, 15–77 nodes), so it supports only qualitative conclusions. Edge and node weights, which matter in real applications such as load balancing, are not modelled."));

// 4 Methodology
c.push(H1("4. Methodology"));
c.push(H2("4.1 Markov decision process"));
c.push(P("**Order and state.** Before an episode, a node order is fixed by breadth-first search from a random start node, with neighbours visited in random order. At step t the state is the graph, the partial assignment of the first t nodes and the identity of the current node v_t. Visiting nodes in BFS order means that most nodes already have assigned neighbours when their turn comes, which gives the agent useful context."));
c.push(P("**Actions and constraints.** The action is a partition index a_t ∈ {1, …, k}. A partition is masked (its logit set to −10⁹) once its load reaches cap. Because k·cap ≥ n, at least one partition is always available, so infeasible actions cannot be chosen and capacity can never be violated."));
c.push(P("**Transitions, reward and termination.** The transition is deterministic: v_t is placed in a_t and the next node in the order becomes current. The reward is"));
c.push(EQ("r_t = − |{u ∈ N(v_t) : u assigned, π(u) ≠ a_t}| / m      (−λ·imb(π) added at t = n)"));
c.push(P("so with discount γ = 1 the episode return equals −cut(π) − λ·imb(π), the true objective. The episode ends after all n nodes are assigned. During training rewards are multiplied by 10 to keep value targets in a convenient range."));
c.push(H2("4.2 GNN encoder and policy"));
c.push(P("The key design choice is to encode the graph **once per partition**. For each p the node features include the indicator “node is in p”, so after L rounds of message passing a node’s embedding h_v^(p) summarises how partition p is laid out within L hops. Each layer is a GraphSAGE update with mean aggregation [8], a residual connection and layer normalisation:"));
c.push(EQ("h_v^(ℓ+1) = LayerNorm( ReLU( W_s h_v^(ℓ) + W_n · mean_{u∈N(v)} h_u^(ℓ) ) + h_v^(ℓ) )"));
c.push(P("For each partition the scoring head concatenates the current node’s embedding, the mean embedding over all nodes, the mean embedding over the nodes already in p, the partition features and the global features (z_p), and a two-hidden-layer MLP maps z_p to one logit. The same head scores every partition, so the network has no k-specific parameters: it was trained on a mixture of k = 2 and k = 4 and runs unchanged for both. The critic is a second MLP applied to the mean of z_p over partitions. Figure 1 shows the pipeline. The model has 15,490 parameters (embedding width 32, three layers)."));
c.push(...FIGURE("architecture.png", 6.3, "**Figure 1.** Proposed GNN+PPO pipeline for one decision step."));
c.push(H2("4.3 Training with PPO"));
c.push(P("Each iteration samples a graph size n ∈ [30, 60] and k ∈ {2, 4}, generates 16 training graphs of that size and rolls out the current stochastic policy on all of them in parallel. Advantages are computed with GAE (γ = 1, λ_GAE = 0.95) and normalised; the network is then updated for 3 epochs with 4 minibatches using the clipped PPO objective [14] with value-loss coefficient 0.5 and entropy bonus 0.01:"));
c.push(EQ("L = − E[ min(ρ_t Â_t, clip(ρ_t, 0.8, 1.2) Â_t) ] + 0.5·E[(V − R̂)²] − 0.01·E[H(π)]"));
c.push(P("Every 25 iterations the greedy (argmax) policy is evaluated on the validation set, and the checkpoint with the lowest validation score (cut + λ·imbalance) is kept. Training runs for 600 iterations, i.e. 9,600 training graphs."));
c.push(...CODE([
  "Algorithm 1: PPO training of the partitioning policy",
  "for iteration = 1 .. 600:",
  "    sample n ~ U[30, 60], k ~ {2, 4}; generate 16 graphs (SBM or geometric)",
  "    for each graph: fix BFS order; reset assignment",
  "    for t = 1 .. n:                                   # all graphs in parallel",
  "        build per-partition features X, partition features Pf, mask",
  "        logits, V = policy(A, X, Pf)                  # full partitions masked",
  "        a ~ Categorical(logits); assign current node to a; store (state, a, logp, V, r)",
  "    compute GAE advantages and returns (gamma = 1, lambda = 0.95)",
  "    repeat 3 epochs, 4 minibatches: minimise clipped PPO loss; clip grad norm 0.5",
  "    every 25 iterations: evaluate argmax policy on validation set; keep best weights",
]));
c.push(H2("4.4 Baselines and ablation"));
c.push(B("**Random (balanced):** labels 0…k−1 repeated and shuffled; a lower bound."));
c.push(B("**Greedy BFS:** the same node order as the agent; each node goes to the feasible partition holding most of its already-assigned neighbours (ties to the lightest). This is the heuristic the agent could learn with no lookahead, so the gap between the two measures what learning adds."));
c.push(B("**Spectral bisection:** recursive median split of the normalised-Laplacian Fiedler vector [2, 3]."));
c.push(B("**Kernighan–Lin:** recursive KL bisection (NetworkX implementation) [1]."));
c.push(B("**METIS:** multilevel k-way partitioning via pymetis with imbalance tolerance ufactor = 50 (5%) [4]."));
c.push(B("**GNN without RL (GAP-style) [12]:** the same encoder (3 layers, width 32) takes log-degree and the four smallest non-trivial Laplacian eigenvectors (random sign flips) as input and outputs soft assignments; it is trained without RL by minimising expected normalised cut plus a squared balance penalty, then rounded to a hard assignment that respects capacity (most confident node–partition pairs first). Same training distribution and number of graphs as PPO."));
c.push(B("**PPO without GNN (MLP):** identical PPO setup and scoring head, but each partition is scored only from the current node’s own features plus the hand-crafted partition features (including the 2-hop share); no learned message passing."));
c.push(B("**Ablation – 1 layer:** the proposed model with one message-passing layer instead of three, which shrinks the receptive field from 3 hops to 1."));
c.push(P("A sensitivity study on the multi-objective reward trains the proposed model with a looser capacity (ε = 0.30) and λ ∈ {0, 0.5, 2} (3 seeds each, k = 2)."));

// 5 Setup
c.push(H1("5. Experimental setup"));
c.push(TCAP("**Table 3.** Hyperparameters (all in configs/default.yaml). Learned methods share the same training distribution and budget."));
c.push(TABLE(["Parameter", "Value", "Parameter", "Value"], [
  ["Embedding width / layers", "32 / 3", "PPO learning rate (Adam)", "3·10⁻⁴"],
  ["Graphs per iteration", "16", "Iterations (training graphs)", "600 (9,600)"],
  ["Training graph size", "30–60 nodes", "Training k", "{2, 4}"],
  ["Capacity slack ε / λ", "0.05 / 1.0", "Reward scale", "10"],
  ["γ / GAE λ", "1.0 / 0.95", "PPO epochs × minibatches", "3 × 4"],
  ["Clip / value coef. / entropy", "0.2 / 0.5 / 0.01", "Max gradient norm", "0.5"],
  ["Validation interval", "25 iterations", "GAP lr / balance weight β", "10⁻³ / 1.0"],
  ["Seeds (main / λ sweep)", "0–4 / 0–2", "Evaluation-set seed", "12345"],
], [2700, 1813, 2700, 1813]));
c.push(P("**Evaluation protocol.** Learned policies act greedily (argmax) at test time. For each test graph a single BFS order is derived from the evaluation seed, the set name and the graph index, and that same order is used by every order-dependent method (all RL policies and greedy BFS). Reported metrics are edge-cut ratio, imbalance, constraint-violation rate (share of graphs where any partition exceeds cap), cut relative to METIS and wall-clock inference time per graph. Results are averaged over graphs within each seed; tables report the mean and standard deviation of those averages across seeds. Deterministic baselines have zero seed variance. Paired two-sided Wilcoxon signed-rank tests [21] compare GNN+PPO with each method on per-graph cut ratios averaged over seeds; they are omitted for sets with fewer than six graphs."));
c.push(P("**Hardware and software.** All experiments ran on a 2-core x86-64 Linux machine without a GPU, using Python 3.13, PyTorch 2.16 [22], NetworkX 3.7, NumPy 2.5, SciPy 1.18 and pymetis. Two training jobs ran in parallel with one thread each. The complete experiment (29 training runs and all evaluations) took 64 minutes. The GNN layers, PPO and the environment were implemented from scratch rather than through PyTorch Geometric or Stable-Baselines3, to keep the dense batched implementation small and transparent."));

// 6 Results
c.push(H1("6. Results and analysis"));
c.push(H2("6.1 Training behaviour"));
c.push(P("Figure 2 shows validation curves. All three PPO variants start from the same behaviour as the greedy heuristic (validation score ≈ 0.39), because an untrained policy with these features happens to prefer the partition holding the most neighbours. The proposed model improves steadily to a best validation score of 0.207 ± 0.002, the 1-layer ablation to 0.224 ± 0.005 and the MLP agent to 0.267 ± 0.007. Best checkpoints were reached late (after 6,800–9,600 graphs), so the curves had not fully converged and a longer budget would probably help all three. Training took 460 ± 21 s per seed for GNN+PPO, 244 s for the 1-layer variant, 64 s for the MLP agent and 30 s for the GAP model."));
c.push(...FIGURE("training_curves.png", 5.4, "**Figure 2.** Validation score (cut ratio + λ·imbalance, lower is better) during training; mean ± std over 5 seeds."));
c.push(H2("6.2 Main comparison (RQ1, RQ2)"));
c.push(P("Tables 4 and 5 give the edge-cut ratio of every method on every test set; Figure 3 visualises the k = 4 case. Every partition produced by a learned method or by the greedy, random, spectral and KL baselines satisfies the capacity constraint (0% violations). METIS occasionally exceeds it, always by exactly one node (5–10% of graphs, Table 9), because its tolerance is applied differently from our ceiling rule."));
c.push(TCAP("**Table 4.** Edge-cut ratio, k = 2 (mean ± std over seeds; lower is better; best per column in bold; proposed method shaded)."));
c.push(mainTable(2));
c.push(TCAP("**Table 5.** Edge-cut ratio, k = 4 (same format)."));
c.push(mainTable(4));
c.push(P("**Against heuristics.** GNN+PPO roughly halves the cut of greedy BFS on the in-distribution set (0.103 vs 0.195 at k=2; 0.239 vs 0.335 at k=4) and is better on 93% and 100% of the individual graphs (Table 6). Because both use identical node orders, this gain comes entirely from what the policy learned: it no longer simply follows its neighbours, but uses information about the unassigned part of the graph."));
c.push(P("**Against classical methods.** METIS is the best method on every test set at both k. On in-distribution graphs GNN+PPO’s cuts are on average 1.51× (k=2) and 1.26× (k=4) those of METIS, and it wins on only 5–8% of graphs. It is competitive with spectral bisection — slightly behind at k=2 (0.103 vs 0.096) and clearly ahead at k=4 (0.239 vs 0.261) — but behind Kernighan–Lin in all in-distribution and unseen-family comparisons."));
c.push(P("**Is the GNN needed?** Yes. Replacing the encoder with an MLP over hand-crafted features, even though those features include a 2-hop signal, raises the cut from 0.103 to 0.132 (k=2) and from 0.239 to 0.286 (k=4), both significant (p = 0.007 and p < 0.001), and the gap widens on larger graphs (0.117 vs 0.213 at n = 200, k = 2)."));
c.push(P("**Is RL needed?** Only partly. At k = 2 the GAP-style GNN trained without RL is statistically indistinguishable from GNN+PPO in distribution (0.105 vs 0.103, p = 0.93) and slightly better on unseen families (0.165 vs 0.178, p = 0.007) and on 30%-rewired graphs. At k = 4, GNN+PPO is better in distribution (0.239 vs 0.261, p = 0.036) and on rewired graphs (p ≤ 0.008). Part of the GAP model’s strength is that its inputs are Laplacian eigenvectors, which already encode the spectral partition; it is therefore not a pure “GNN only” baseline. The honest conclusion is that sequential RL adds value mainly when k is larger and the decision of *which* partition to grow is harder."));
c.push(...FIGURE("cut_ratio_by_testset_k4_tall.png", 5.2, "**Figure 3.** Edge-cut ratio by method and test set, k = 4 (mean ± std over seeds). The k = 2 version is in results/figures/cut_ratio_by_testset_k2.png."));
c.push(TCAP("**Table 6.** Paired Wilcoxon tests: GNN+PPO (A) vs each comparison method (B), per-graph cut ratio averaged over seeds. “A better” = share of graphs on which A has the lower cut."));
c.push(TABLE(["Test set", "k", "Method B", "A mean", "B mean", "A better", "p"],
  D.stats.map(([ts, k, b, a, bm, fr, p]) => [{ test_id: "In-distribution", test_unseen_family: "Unseen family", test_noise30: "30% rewired" }[ts], k, LABEL[b], a.toFixed(3), bm.toFixed(3), fr + "%", fmtP(p)]),
  [1700, 450, 2400, 1050, 1050, 1100, 1276], { size: 16 }));
c.push(H2("6.3 Ablation: message-passing depth (RQ2)"));
c.push(P("Reducing the encoder from three layers to one consistently hurts at k = 4: the cut rises from 0.239 to 0.250 in distribution (p = 0.009), from 0.260 to 0.297 at n = 200 (p = 0.002, worse on all 10 graphs), from 0.310 to 0.322 on unseen families (p < 0.001) and from 0.352 to 0.371 on 30%-rewired graphs (p < 0.001). At k = 2 the differences are small and not significant (p ≥ 0.22). Taken together with the MLP result, this ranks the components: removing message passing entirely costs the most, reducing its depth costs less, and the benefit of depth appears when there are more partitions to keep apart."));
c.push(H2("6.4 Generalisation and robustness (RQ3)"));
c.push(P("**Larger graphs.** The policies were trained on 30–60 nodes and tested on 200 and 500 (Figure 4). GNN+PPO transfers well: at k = 4 its cut on 500-node graphs (0.190) is within 18% of METIS (0.161) and far better than the MLP agent (0.241) and greedy BFS (0.307), although spectral bisection (0.175) is better on these larger, smoother graphs. At n = 500 and k = 2, however, spectral bisection (0.067) and the GAP model (0.079) beat it (0.091), and its seed variance grows (± 0.017), so size transfer is good but not uniform."));
c.push(...FIGURE("size_generalisation.png", 6.2, "**Figure 4.** Edge-cut ratio as test graphs grow beyond the training size (mean ± std over seeds)."));
c.push(P("**Unseen topologies.** On Barabási–Albert, Watts–Strogatz and grid graphs, which never appeared in training, GNN+PPO keeps its ordering relative to the heuristics (0.178 vs greedy 0.259 at k=2; 0.310 vs 0.416 at k=4) and ties the GAP model at k = 4. The gap to METIS widens slightly in relative terms (1.28× and 1.23×)."));
c.push(P("**Edge noise.** Rewiring 10% and 30% of the edges destroys part of the community structure, so every method’s cut rises. The ranking of methods is unchanged, and GNN+PPO’s ratio to METIS actually shrinks as noise increases (1.51× clean → 1.37× → 1.24× at k=2; 1.26× → 1.18× → 1.14× at k=4), i.e. the learned policy degrades no faster than the classical methods."));
c.push(P("**Real graphs.** On the four real networks GNN+PPO beats greedy and the MLP agent. At k = 2 it is behind the GAP model, the 1-layer variant and all classical methods; at k = 4 it is slightly ahead of spectral bisection (0.429 vs 0.433) but behind the GAP model, Kernighan–Lin and METIS. With only four small graphs these numbers are indicative only. Figure 5 shows the karate-club bisection: the proposed policy cuts 10 edges in all five seeds, the same as METIS and Kernighan–Lin (spectral bisection cuts 11)."));
c.push(...FIGURE("example_karate_partition.png", 6.0, "**Figure 5.** Karate-club bisection by GNN+PPO (seed 0) and METIS. Dashed red edges are cut."));
c.push(H2("6.5 Multi-objective trade-off (RQ4)"));
c.push(P("With a looser capacity (ε = 0.30) the agent can trade balance for cut. Table 7 and Figure 6 show that λ controls this trade-off as intended. With λ = 0 the agent ignores balance and uses most of the slack (imbalance 0.170, cut 0.081); λ = 0.5 halves the imbalance (0.082) at almost no cut cost (0.083); λ = 2 produces nearly perfect balance (0.013) at a 36% higher cut (0.110). All three points dominate greedy BFS, which fills partitions to capacity (imbalance 0.307, cut 0.183), but METIS (cut 0.068 at imbalance 0.053) lies below the learned trade-off curve. Reporting the two objectives separately, rather than only the weighted sum, makes this visible."));
c.push(TCAP("**Table 7.** λ sensitivity (k = 2, ε = 0.30, in-distribution test; mean ± std over 3 seeds)."));
c.push(TABLE(["Method", "Edge-cut ratio", "Imbalance"],
  [["sweep_lam0.0", "GNN+PPO, λ = 0"], ["sweep_lam0.5", "GNN+PPO, λ = 0.5"], ["sweep_lam2.0", "GNN+PPO, λ = 2"],
   ["sweep_greedy_bfs", "Greedy BFS"], ["sweep_metis", "METIS"]].map(([key, lab]) => {
    const r = D.sweep.find((x) => x[0] === key);
    return [lab, r[2] === null ? r[1].toFixed(3) : `${r[1].toFixed(3)} ± ${r[2].toFixed(3)}`, r[4] === null ? r[3].toFixed(3) : `${r[3].toFixed(3)} ± ${r[4].toFixed(3)}`];
  }), [3400, 2813, 2813]));
c.push(...FIGURE("pareto_lambda_sweep.png", 4.6, "**Figure 6.** Cut vs imbalance for different λ. Small dots are individual seeds."));
c.push(H2("6.6 Computational cost (RQ4)"));
c.push(P("Table 8 reports inference time per graph at k = 4 on a single CPU thread. The learned policies are by far the slowest: about 50 ms on in-distribution graphs and 1.8 s on 500-node graphs for GNN+PPO, against 0.4 ms and 3 ms for METIS, i.e. roughly 140× to 570× slower. The cost comes from making n sequential decisions, each requiring k GNN passes over a dense n×n adjacency matrix, so one episode costs O(k·L·n³) operations; the GAP model needs one GNN pass per graph and is correspondingly faster."));
c.push(TCAP("**Table 8.** Inference time per graph (ms, k = 4) and training cost per run."));
const tr = Object.fromEntries(D.train.map(([m, t, sd, p]) => [m, [t, sd, p]]));
c.push(TABLE(["Method", "n≈60", "n=200", "n=500", "Training time (s)", "Parameters"],
  D.time.map(([m, t]) => [LABEL[m], ...t.map((x) => (x < 1 ? x.toFixed(2) : x.toFixed(x < 10 ? 1 : 0))),
    tr[m] ? `${tr[m][0]} ± ${tr[m][1]}` : "–", tr[m] ? tr[m][2].toLocaleString("en-US") : "–"]),
  [2700, 950, 950, 950, 1700, 1776], { size: 17 }));
c.push(H2("6.7 Answers to the research questions"));
c.push(B("**RQ1:** GNN+PPO clearly beats the greedy heuristic and the random baseline and is competitive with spectral bisection, but it does not reach Kernighan–Lin or METIS on any test set."));
c.push(B("**RQ2:** The learned GNN encoder is essential (largest single effect); message-passing depth matters for k = 4; RL improves on a strong GNN-only baseline at k = 4 but not at k = 2."));
c.push(B("**RQ3:** The policy transfers to graphs 3–17× larger than its training graphs, to unseen topologies and to noisy graphs without changing the ranking of methods; evidence on real graphs is limited."));
c.push(B("**RQ4:** λ cleanly controls the cut–balance trade-off, but inference is two to three orders of magnitude slower than METIS."));

// 7 Discussion
c.push(H1("7. Discussion and limitations"));
c.push(P("**Why METIS still wins.** METIS sees the whole graph at several resolutions and repeatedly refines its partition, whereas the learned policy builds a partition in a single pass along a fixed BFS order and can never revise a decision. Early mistakes, made when little of the graph is assigned, are therefore permanent. Closing this gap would likely require either a refinement stage (learned or KL-style) or embedding the policy in a multilevel scheme, as in [13]."));
c.push(P("**Failure cases.** The learned policy is weakest where the BFS order is least informative: on the smallest real graphs (Florentine families has only 20 edges, so one wrong decision moves the cut ratio by 5 points) and on 500-node graphs at k = 2, where seed variance is highest. The 1-layer variant outperforming the 3-layer model on real graphs at k = 2 is another sign that results on those four graphs are noisy."));
c.push(P("**Threats to validity.** (i) Hyperparameters were set once and not tuned per method; classical baselines use library defaults apart from METIS’s balance tolerance, which may favour or disfavour either side. (ii) METIS exceeds the capacity by one node on 5–10% of graphs; this gives it a slight advantage in cut. (iii) The GAP baseline receives Laplacian eigenvectors as input, which blurs the line between “GNN” and “spectral” methods. (iv) Some test sets are small (5 graphs at n = 500, 4 real graphs), and significance tests were not run on them. (v) All order-dependent methods share one BFS order per graph; a different ordering strategy could change their results. (vi) Runtimes are Python wall-clock times on a 2-core CPU and include framework overhead; a compiled implementation would be faster but would not change the O(k·L·n³) scaling of the dense approach."));
c.push(P("**Computational cost and scalability.** The dense adjacency matrix limits the method to graphs of a few thousand nodes. Real partitioning workloads involve millions of nodes, where sparse message passing and multilevel coarsening would be essential. Training is cheap, however: one full GNN+PPO run takes under 8 minutes on a CPU."));
c.push(P("**Ethical and safety considerations.** The project uses only synthetic graphs and classic public datasets with no personal data, and the method has no direct societal risk. The total compute was about one CPU-hour. In line with the assignment, no claim of novelty is made for combining GraphSAGE with PPO, and negative results (METIS remains better; RL does not help at k = 2) are reported as found."));
c.push(P("**Use of AI assistance.** The source code, experiments and the first draft of this report were produced with the help of an AI assistant (Claude, Anthropic). All reported numbers come directly from the result files produced by the code (results/raw_results.csv and derived tables), and the student reviewed the work. *[Edit this paragraph to describe your own contributions accurately before submission.]*"));

// 8 Conclusion
c.push(H1("8. Conclusion and future work"));
c.push(P("This project formulated balanced graph partitioning as a masked sequential decision process and trained a GraphSAGE-style GNN policy with PPO. Under a controlled protocol with five seeds, seven test sets and five comparison methods, the learned policy halves the cut of a greedy heuristic with the same information, needs its GNN encoder to do so, generalises to graphs up to 17× larger than those seen in training, and exposes a controllable cut–balance trade-off. It does not, however, match Kernighan–Lin or METIS, and it is far slower. The main lesson is that a learned constructive heuristic can capture much of the structure that classical methods exploit, but single-pass construction without refinement leaves a consistent quality gap."));
c.push(P("Promising next steps are: (1) an RL refinement stage that starts from a METIS or greedy partition and learns node moves; (2) letting the agent choose which node to assign next instead of following a fixed BFS order; (3) sparse message passing and multilevel coarsening to reach realistic graph sizes; (4) weighted graphs and heterogeneous capacity constraints; and (5) a larger, more diverse set of real benchmark graphs such as those in SNAP or the Network Repository."));

// References
c.push(H1("References"));
const refs = [
  "B. W. Kernighan and S. Lin, “An efficient heuristic procedure for partitioning graphs,” Bell System Technical Journal, vol. 49, no. 2, pp. 291–307, 1970.",
  "M. Fiedler, “Algebraic connectivity of graphs,” Czechoslovak Mathematical Journal, vol. 23, no. 2, pp. 298–305, 1973.",
  "A. Pothen, H. D. Simon and K.-P. Liou, “Partitioning sparse matrices with eigenvectors of graphs,” SIAM Journal on Matrix Analysis and Applications, vol. 11, no. 3, pp. 430–452, 1990.",
  "G. Karypis and V. Kumar, “A fast and high quality multilevel scheme for partitioning irregular graphs,” SIAM Journal on Scientific Computing, vol. 20, no. 1, pp. 359–392, 1998.",
  "A. Buluç, H. Meyerhenke, I. Safro, P. Sanders and C. Schulz, “Recent advances in graph partitioning,” in Algorithm Engineering, LNCS 9220, Springer, pp. 117–158, 2016.",
  "M. R. Garey, D. S. Johnson and L. Stockmeyer, “Some simplified NP-complete graph problems,” Theoretical Computer Science, vol. 1, no. 3, pp. 237–267, 1976.",
  "K. Andreev and H. Räcke, “Balanced graph partitioning,” Theory of Computing Systems, vol. 39, no. 6, pp. 929–939, 2006.",
  "W. L. Hamilton, R. Ying and J. Leskovec, “Inductive representation learning on large graphs,” in Advances in Neural Information Processing Systems (NeurIPS), 2017.",
  "E. Khalil, H. Dai, Y. Zhang, B. Dilkina and L. Song, “Learning combinatorial optimization algorithms over graphs,” in Advances in Neural Information Processing Systems (NeurIPS), 2017.",
  "W. Kool, H. van Hoof and M. Welling, “Attention, learn to solve routing problems!,” in International Conference on Learning Representations (ICLR), 2019.",
  "Y. Bengio, A. Lodi and A. Prouvost, “Machine learning for combinatorial optimization: a methodological tour d’horizon,” European Journal of Operational Research, vol. 290, no. 2, pp. 405–421, 2021.",
  "A. Nazi, W. Hang, A. Goldie, S. Ravi and A. Mirhoseini, “GAP: Generalizable approximate graph partitioning framework,” arXiv:1903.00614, 2019.",
  "A. Gatti, Z. Hu, T. Smidt, E. G. Ng and P. Ghysels, “Graph partitioning and sparse matrix ordering using reinforcement learning and graph neural networks,” Journal of Machine Learning Research, vol. 23, 2022.",
  "J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, “Proximal policy optimization algorithms,” arXiv:1707.06347, 2017.",
  "J. Schulman, P. Moritz, S. Levine, M. Jordan and P. Abbeel, “High-dimensional continuous control using generalized advantage estimation,” in International Conference on Learning Representations (ICLR), 2016.",
  "W. W. Zachary, “An information flow model for conflict and fission in small groups,” Journal of Anthropological Research, vol. 33, no. 4, pp. 452–473, 1977.",
  "P. W. Holland, K. B. Laskey and S. Leinhardt, “Stochastic blockmodels: First steps,” Social Networks, vol. 5, no. 2, pp. 109–137, 1983.",
  "A.-L. Barabási and R. Albert, “Emergence of scaling in random networks,” Science, vol. 286, no. 5439, pp. 509–512, 1999.",
  "D. J. Watts and S. H. Strogatz, “Collective dynamics of ‘small-world’ networks,” Nature, vol. 393, pp. 440–442, 1998.",
  "A. A. Hagberg, D. A. Schult and P. J. Swart, “Exploring network structure, dynamics, and function using NetworkX,” in Proceedings of the 7th Python in Science Conference (SciPy), pp. 11–15, 2008.",
  "F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bulletin, vol. 1, no. 6, pp. 80–83, 1945.",
  "A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in Advances in Neural Information Processing Systems (NeurIPS), 2019.",
];
refs.forEach((r, i) => c.push(new Paragraph({ spacing: { after: 80, line: 252 }, indent: { left: 480, hanging: 480 },
  children: [new TextRun({ text: `[${i + 1}]\t`, size: 19 }), new TextRun({ text: r, size: 19 })],
  tabStops: [{ type: "left", position: 480 }] })));

// Appendix A
c.push(H1("Appendix A. Reproducibility"));
c.push(P("The source code accompanies this report. The README lists requirements and exact commands. To reproduce every table and figure:"));
c.push(...CODE([
  "pip install -r requirements.txt",
  "python run_all.py --quick      # ~3 min smoke test",
  "python run_all.py              # full experiment, ~1 h on 2 CPU cores",
  "python analyze.py results      # rebuild tables and figures",
  "python make_diagram.py         # Figure 1",
  "python report/export_tables.py && node report/build_report.js   # this report",
]));
c.push(P("Outputs: `results/raw_results.csv` (one row per method × seed × graph × k), `summary_table.csv`, `stat_tests.csv`, `lambda_sweep_table.csv`, `training_info.csv`, `environment.json` (software versions, hardware, full configuration), per-iteration training logs in `train_logs/` and best-validation checkpoints for every run in `checkpoints/`. Seeds: 0–4 (main), 0–2 (λ sweep), 12345 (evaluation sets)."));
c.push(H1("Appendix B. Balance and constraint results"));
c.push(TCAP("**Table 9.** In-distribution imbalance, constraint-violation rate (% of graphs exceeding cap) and cut relative to METIS (mean of per-graph ratios)."));
c.push(TABLE(["Method", "Imb. k=2", "Viol. k=2", "vs METIS k=2", "Imb. k=4", "Viol. k=4", "vs METIS k=4"],
  Object.entries(D.imb).map(([m, r]) => [LABEL[m], r[0].toFixed(3), r[1] + "%", r[2].toFixed(2) + "×", r[3].toFixed(3), r[4] + "%", r[5].toFixed(2) + "×"]),
  [2600, 1071, 1071, 1071, 1071, 1071, 1071], { size: 17, highlightRow: 8 }));
c.push(P("All methods except METIS satisfy the capacity constraint on every graph by construction (masking for RL and greedy, exact median splits for spectral and KL, capacity-aware rounding for GAP, balanced labels for random). The learned policies use part of the 5% slack (imbalance 0.03–0.08), which is permitted by the formulation and penalised through λ."));

// ---------------------------------------------------------------- document
const doc = new Document({
  creator: "Student", title: "Multi-Objective Graph Partitioning Using GNN + RL",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "2F5496" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 340 } } } }] },
  ] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } }, titlePage: true },
    footers: {
      default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: INK2 })] })] }),
      first: new Footer({ children: [new Paragraph({ children: [] })] }),
    },
    children: c,
  }],
});
const out = path.join(__dirname, "GNN_RL_Graph_Partitioning_Report.docx");
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(out, b); console.log("wrote", out); });
