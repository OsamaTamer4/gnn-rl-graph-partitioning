"""Batched sequential graph-partitioning environment (Gymnasium-style API, torch tensors).

Episode: nodes are visited in a fixed BFS order. At step t the agent assigns the
current node to one of k partitions. A partition is masked (invalid) once its load
reaches the capacity cap = ceil((1 + eps) * n / k), so balance constraints can
never be violated. Episode ends after n steps.

Reward (per step):  r_t = -(edges newly cut by this assignment) / |E|
Terminal bonus:      r_T -= lam * imbalance,  imbalance = max_p load_p / (n/k) - 1
So the undiscounted return equals  -(cut ratio) - lam * imbalance.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from .graphs import bfs_order


class PartitionEnv:
    def __init__(self, adjs, k, eps=0.05, lam=1.0, orders=None, rng=None):
        A = torch.as_tensor(np.asarray(adjs), dtype=torch.float32)
        if A.dim() == 2:
            A = A[None]
        self.A = A
        self.B, self.n, _ = A.shape
        self.k, self.eps, self.lam = k, eps, lam
        self.deg = A.sum(-1)
        self.E = A.sum((1, 2)) / 2
        self.cap = math.ceil((1 + eps) * self.n / k)
        if orders is None:
            rng = rng or np.random.default_rng()
            orders = np.stack([bfs_order(a, rng) for a in np.asarray(A)])
        self.order = torch.as_tensor(np.asarray(orders), dtype=torch.long).reshape(self.B, self.n)
        self.ar = torch.arange(self.B)
        self.reset()

    def reset(self):
        self.t = 0
        self.assign = torch.full((self.B, self.n), -1, dtype=torch.long)
        self.loads = torch.zeros(self.B, self.k)
        self.cut = torch.zeros(self.B)
        return self.observe()

    @property
    def cur(self):
        return self.order[:, self.t]

    def mask(self):
        return self.loads < self.cap

    def observe(self):
        """Returns (X, cur, Pf, Gf, mask).
        X  : (B, k, n, 6) node features, one 'view' per partition p:
             [deg/maxdeg, assigned, is_current, frac_neighbours_assigned, in_p, in_other_partition]
        Pf : (B, k, 5) partition features w.r.t. the current node:
             [nbrs_in_p/deg, nbrs_in_p/(assigned nbrs+1), load/cap, free capacity/n, 2-hop share in p]
        Gf : (B, 2) global features [t/n, 1/k]
        """
        A, B, n, k = self.A, self.B, self.n, self.k
        cur = self.cur
        assigned = (self.assign >= 0).float()
        onehot = F.one_hot(self.assign.clamp(min=0), k).float() * assigned[..., None]
        in_p = onehot.permute(0, 2, 1)                                   # (B,k,n)
        in_other = assigned[:, None, :] - in_p
        deg = self.deg
        degn = deg / deg.max(1, keepdim=True).values
        frac_nbr_assigned = torch.bmm(A, assigned[..., None]).squeeze(-1) / deg.clamp(min=1)
        curoh = F.one_hot(cur, n).float()
        shared = torch.stack([degn, assigned, curoh, frac_nbr_assigned], -1)   # (B,n,4)
        X = torch.cat([shared[:, None].expand(B, k, n, 4), in_p[..., None], in_other[..., None]], -1)

        nbr_cur = A[self.ar, cur]                                         # (B,n)
        d = deg[self.ar, cur].clamp(min=1)
        nbr_in_p = (in_p * nbr_cur[:, None]).sum(-1)                       # (B,k)
        nbr_assigned = nbr_in_p.sum(-1, keepdim=True)
        two = torch.bmm((nbr_cur * (1 - assigned))[:, None], A).squeeze(1)  # 2-hop weights via unassigned nbrs
        two_in_p = (in_p * two[:, None]).sum(-1)
        Pf = torch.stack([
            nbr_in_p / d[:, None],
            nbr_in_p / (nbr_assigned + 1),
            self.loads / self.cap,
            (self.cap - self.loads) / n,
            two_in_p / (two_in_p.sum(-1, keepdim=True) + 1),
        ], -1)
        Gf = torch.stack([torch.full((B,), self.t / n), torch.full((B,), 1.0 / k)], -1)
        return X, cur.clone(), Pf, Gf, self.mask()

    def step(self, action):
        action = torch.as_tensor(action, dtype=torch.long)
        cur = self.cur
        nbr = self.A[self.ar, cur]
        other = (self.assign >= 0) & (self.assign != action[:, None])
        dcut = (nbr * other.float()).sum(-1)
        self.assign[self.ar, cur] = action
        self.loads[self.ar, action] += 1
        self.cut += dcut
        reward = -dcut / self.E
        self.t += 1
        done = self.t == self.n
        if done:
            reward = reward - self.lam * self.imbalance()
        return reward, done

    def imbalance(self):
        return self.loads.max(-1).values / (self.n / self.k) - 1
