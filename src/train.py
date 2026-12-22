"""PPO training for the partitioning policies, and training of the GAP baseline."""
import time
import numpy as np
import pandas as pd
import torch

from .env import PartitionEnv
from .graphs import sample_train_graph, bfs_order
from .models import GNNPolicy, MLPPolicy, GAPNet, norm_adj, spectral_features, gap_loss
from .baselines import metrics


def make_policy(cfg):
    if cfg["policy"] == "gnn":
        return GNNPolicy(hid=cfg["hidden"], layers=cfg["layers"])
    if cfg["policy"] == "mlp":
        return MLPPolicy(hid=cfg["hidden"])
    raise ValueError(cfg["policy"])


@torch.no_grad()
def run_policy(model, A, k, eps, lam, order, greedy=True):
    """Partition one graph with a trained policy. Returns assignment (numpy)."""
    env = PartitionEnv(A[None], k, eps, lam, orders=order[None])
    An = norm_adj(env.A)
    X, cur, Pf, Gf, mask = env.observe()
    for _ in range(env.n):
        logits, _ = model(An, X, cur, Pf, Gf, mask)
        a = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        env.step(a)
        if env.t < env.n:
            X, cur, Pf, Gf, mask = env.observe()
    return env.assign[0].numpy()


@torch.no_grad()
def run_policy_batch(model, As, k, eps, lam, orders):
    """Batched greedy rollout for several graphs with the same number of nodes."""
    env = PartitionEnv(np.stack(As), k, eps, lam, orders=np.stack(orders))
    An = norm_adj(env.A)
    obs = env.observe()
    for _ in range(env.n):
        logits, _ = model(An, *obs)
        env.step(logits.argmax(-1))
        if env.t < env.n:
            obs = env.observe()
    return env.assign.numpy()


def validate(model, val_set, ks, eps, lam, seed=0):
    rng = np.random.default_rng(seed)
    groups = {}
    for _, A in val_set:
        groups.setdefault(len(A), []).append((A, bfs_order(A, rng)))
    scores = []
    for n, items in groups.items():
        As, orders = zip(*items)
        for k in ks:
            assigns = run_policy_batch(model, As, k, eps, lam, orders)
            for A, a in zip(As, assigns):
                m = metrics(A, a, k, eps)
                scores.append(m["cut_ratio"] + lam * m["imbalance"])
    return float(np.mean(scores))


def train_ppo(cfg, seed, val_set, log_path=None, ckpt_path=None, verbose=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_policy(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    eps, lam, ks = cfg["eps"], cfg["lam"], cfg["train_ks"]
    B = cfg["batch_graphs"]
    log, best, best_state = [], np.inf, None
    t0 = time.time()
    for it in range(1, cfg["iterations"] + 1):
        n = int(rng.integers(cfg["n_min"], cfg["n_max"] + 1))
        k = int(rng.choice(ks))
        adjs = np.stack([sample_train_graph(n, rng) for _ in range(B)])
        env = PartitionEnv(adjs, k, eps, lam, rng=rng)
        An = norm_adj(env.A)
        buf = {key: [] for key in ["X", "Pf", "Gf", "cur", "mask", "a", "logp", "v", "r"]}
        with torch.no_grad():
            obs = env.observe()
            for t in range(n):
                logits, v = model(An, *obs)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                r, done = env.step(a)
                for key, val in zip(["X", "cur", "Pf", "Gf", "mask"], obs):
                    buf[key].append(val)
                buf["a"].append(a); buf["logp"].append(dist.log_prob(a)); buf["v"].append(v)
                buf["r"].append(r * cfg["reward_scale"])
                if not done:
                    obs = env.observe()
        S = {key: torch.stack(val) for key, val in buf.items()}          # (T, B, ...)
        # GAE (gamma = 1, finite horizon)
        T = n
        adv = torch.zeros(T, B)
        last = torch.zeros(B)
        for t in reversed(range(T)):
            nv = S["v"][t + 1] if t + 1 < T else torch.zeros(B)
            delta = S["r"][t] + cfg["gamma"] * nv - S["v"][t]
            last = delta + cfg["gamma"] * cfg["gae_lambda"] * last
            adv[t] = last
        ret = adv + S["v"]
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        # PPO update, minibatches over graphs (each holds the full trajectory)
        mb = max(1, B // cfg["minibatches"])
        stats = []
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(B)
            for s in range(0, B, mb):
                idx = perm[s:s + mb]
                logits, v = model(An[idx][None], S["X"][:, idx], S["cur"][:, idx],
                                  S["Pf"][:, idx], S["Gf"][:, idx], S["mask"][:, idx])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(S["a"][:, idx])
                ratio = torch.exp(logp - S["logp"][:, idx])
                A_ = adv_n[:, idx]
                pl = -torch.min(ratio * A_, ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * A_).mean()
                vl = ((v - ret[:, idx]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pl + cfg["vf_coef"] * vl - cfg["ent_coef"] * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
                opt.step()
                stats.append([pl.item(), vl.item(), ent.item()])
        cut_ratio = (env.cut / env.E).mean().item()
        imb = env.imbalance().mean().item()
        row = {"iter": it, "graphs_seen": it * B, "n": n, "k": k, "train_cut_ratio": cut_ratio,
               "train_imbalance": imb, "train_return": -(cut_ratio + lam * imb),
               "policy_loss": np.mean([s[0] for s in stats]), "value_loss": np.mean([s[1] for s in stats]),
               "entropy": np.mean([s[2] for s in stats]), "time_s": time.time() - t0, "val_score": np.nan}
        if it % cfg["val_every"] == 0 or it == cfg["iterations"]:
            model.eval()
            vs = validate(model, val_set, ks, eps, lam)
            model.train()
            row["val_score"] = vs
            if vs < best:
                best, best_state = vs, {kk: vv.clone() for kk, vv in model.state_dict().items()}
            if verbose:
                print(f"  [{cfg['name']} s{seed}] it {it:4d}  train cut {cut_ratio:.3f} imb {imb:.3f}  "
                      f"val {vs:.4f} (best {best:.4f})  {time.time() - t0:.0f}s", flush=True)
        log.append(row)
    model.load_state_dict(best_state)
    model.eval()
    if log_path:
        pd.DataFrame(log).to_csv(log_path, index=False)
    if ckpt_path:
        torch.save({"cfg": cfg, "seed": seed, "state_dict": model.state_dict(), "best_val": best}, ckpt_path)
    return model, time.time() - t0


# ----------------------------------------------------------------------------- GAP baseline

def balanced_round(Y, k, cap):
    """Turn soft assignments into a hard assignment that respects capacity:
    most confident (node, partition) pairs first."""
    n = len(Y)
    assign = -np.ones(n, int)
    loads = np.zeros(k)
    pairs = np.dstack(np.unravel_index(np.argsort(-Y, axis=None), Y.shape))[0]
    for v, p in pairs:
        if assign[v] < 0 and loads[p] < cap:
            assign[v] = p
            loads[p] += 1
    return assign


def gap_partition(model, A, k, eps, rng=None):
    import math
    with torch.no_grad():
        X = torch.as_tensor(spectral_features(A))
        An = norm_adj(torch.as_tensor(A))
        Y = model(An, X, k).numpy()
    return balanced_round(Y, k, math.ceil((1 + eps) * len(A) / k))


def train_gap(cfg, seed, val_set, log_path=None, ckpt_path=None, verbose=True):
    """Same training distribution and same number of training graphs as the PPO runs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GAPNet(hid=cfg["hidden"], layers=cfg["layers"], ks=tuple(cfg["train_ks"]))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["gap_lr"])
    eps, ks = cfg["eps"], cfg["train_ks"]
    total = cfg["iterations"] * cfg["batch_graphs"]
    log, best, best_state, t0 = [], np.inf, None, time.time()
    for g in range(1, total + 1):
        n = int(rng.integers(cfg["n_min"], cfg["n_max"] + 1))
        k = int(rng.choice(ks))
        A = sample_train_graph(n, rng)
        X = torch.as_tensor(spectral_features(A, rng=rng))
        At = torch.as_tensor(A)
        Y = model(norm_adj(At), X, k)
        loss = gap_loss(At, Y, k, cfg["gap_beta"])
        opt.zero_grad(); loss.backward(); opt.step()
        if g % (cfg["val_every"] * cfg["batch_graphs"]) == 0 or g == total:
            model.eval()
            sc = []
            for _, Av in val_set:
                for kk in ks:
                    m = metrics(Av, gap_partition(model, Av, kk, eps), kk, eps)
                    sc.append(m["cut_ratio"] + cfg["lam"] * m["imbalance"])
            model.train()
            vs = float(np.mean(sc))
            if vs < best:
                best, best_state = vs, {kk: vv.clone() for kk, vv in model.state_dict().items()}
            log.append({"graphs_seen": g, "loss": loss.item(), "val_score": vs, "time_s": time.time() - t0})
            if verbose:
                print(f"  [gap s{seed}] graphs {g:6d} loss {loss.item():.3f} val {vs:.4f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    if log_path:
        pd.DataFrame(log).to_csv(log_path, index=False)
    if ckpt_path:
        torch.save({"cfg": cfg, "seed": seed, "state_dict": model.state_dict(), "best_val": best}, ckpt_path)
    return model, time.time() - t0
