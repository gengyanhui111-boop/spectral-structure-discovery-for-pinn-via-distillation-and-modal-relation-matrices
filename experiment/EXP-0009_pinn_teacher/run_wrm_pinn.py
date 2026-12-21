"""EXP-0004: faithful W-RM baseline.

Implements the Psi-NN-style weight relation matrix baseline that manuscript_v4
claims but was never actually implemented. Structure is extracted from the
distilled student's last hidden-layer weights by HAC on |W| rows, then imposed
on a reconstructed student by parameter tying (same cluster -> same trainable
weight row). Compared against plain and S-RM structured students at identical
teacher / distillation / finetune budgets.

Usage: python run_wrm.py [--limit-cases 1] [--seeds 0]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from scipy.cluster.hierarchy import linkage, fcluster
from method import cases as CASES
from method import common as C
from method.pipeline import _sym_residual


class TiedLinear(nn.Module):
    """Linear layer whose output rows are tied by cluster assignment."""

    def __init__(self, in_f, out_f, labels):
        super().__init__()
        labels = np.asarray(labels, dtype=int)
        self.n_clusters = int(labels.max()) + 1
        self.register_buffer("assign", torch.as_tensor(labels, dtype=torch.long))
        self.centers = nn.Parameter(torch.randn(self.n_clusters, in_f) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_f))

    def forward(self, x):
        W = self.centers[self.assign]
        return nn.functional.linear(x, W, self.bias)


class TiedMLP1D(nn.Module):
    def __init__(self, width, parity=None, labels=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, width), nn.Tanh(),
            TiedLinear(width, width, labels), nn.Tanh(),
            nn.Linear(width, 1))
        self.parity = parity

    def forward(self, x):
        if self.parity is None:
            return self.net(x)
        f = lambda z: self.net(z)
        return 0.5 * (f(x) - f(-x)) if self.parity == "odd" else 0.5 * (f(x) + f(-x))


class TiedMLP2D(nn.Module):
    def __init__(self, width, labels, sym=None, angular_order=4):
        super().__init__()
        self.core = nn.Sequential(
            nn.Linear(2, width), nn.Tanh(),
            TiedLinear(width, width, labels), nn.Tanh(),
            nn.Linear(width, 1))
        self.sym = sym
        self.angular_order = angular_order

    def forward(self, x):
        if self.sym is None:
            return self.core(x)
        theta = 2 * np.pi / self.angular_order
        c, s = float(np.cos(theta)), float(np.sin(theta))
        R = torch.tensor([[c, -s], [s, c]], dtype=x.dtype, device=x.device)
        xs = [x]
        P = x
        for _ in range(self.angular_order - 1):
            P = P @ R.T
            xs.append(P)
        return torch.stack([self.core(xi) for xi in xs], dim=0).mean(0)


def cluster_rows(W, mode, delta=0.1):
    """HAC average+euclidean on |W| rows. Returns 0-based labels."""
    aW = np.abs(np.asarray(W, dtype=float))
    Z = linkage(aW, method="average", metric="euclidean")
    if mode == "OFFICIAL":
        lab = fcluster(Z, t=delta, criterion="distance")
    else:
        k = int(mode[1:])
        lab = fcluster(Z, t=k, criterion="maxclust")
    return lab.astype(int) - 1


def middle_layer_W(model, width):
    for m in model.modules():
        if isinstance(m, nn.Linear) and m.in_features == width and m.out_features == width:
            return m.weight.detach().numpy()
    return None


def build_tied(is2d, width, labels):
    """W-RM reconstructed student: weight tying ONLY, no hard symmetry.

    Hard symmetry is the S-RM mechanism. Adding it here would make W-RM a
    disguised S-RM and invalidate the comparison. The Psi-NN claim is that
    weight relations alone induce structure.
    """
    torch.manual_seed(2026)
    if is2d:
        return TiedMLP2D(width, labels, sym=None, angular_order=4)
    return TiedMLP1D(width, parity=None, labels=labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-cases", type=int, default=0)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]

    outdir = os.path.dirname(os.path.abspath(__file__))
    recs = []
    modes = ["OFFICIAL", "K2", "K4", "K8"]
    case_items = list(CASES.CASES.items())
    if args.limit_cases:
        case_items = case_items[:args.limit_cases]

    for cname, fn in case_items:
        for seed in seeds:
            t0 = time.time()
            X, Y, Xt, Yt, X2, Y2, meta = fn()
            Xa = np.asarray(X)
            is2d = Xa.shape[-1] == 2
            structure = meta["structure"]
            sym_kind = {"parity": "odd", "parity_conservation": "odd",
                        "angular_order": "rot4", "rot2": "rot4"}.get(structure)
            ao = int(meta.get("angular_order", 4))
            high_freq = meta["case"] == "C3_wave"

            # PINN teacher (route B) + distillation, identical to S-RM pipeline.
            from method.pipeline import _train_pinn_teacher
            teacher, t_pred = _train_pinn_teacher(meta["case"], X, Y, meta, seed, high_freq)
            soft = np.asarray(t_pred(X)).reshape(-1)
            torch.manual_seed(seed + 1)
            s_w = C.MLP2D(width=20) if is2d else C.MLP1D(width=20)
            opt = torch.optim.Adam(s_w.parameters(), lr=3e-3)
            Xt_ = torch.as_tensor(np.asarray(X), dtype=torch.float32).reshape(len(X), -1)
            soft_ = torch.as_tensor(soft, dtype=torch.float32).reshape(-1, 1)
            gen = torch.Generator().manual_seed(seed + 1)
            for _ in range(250):
                idx = torch.randint(0, len(Xt_), (min(32, len(Xt_)),), generator=gen)
                loss = ((s_w(Xt_[idx]) - soft_[idx]) ** 2).mean()
                for p in s_w.parameters():
                    loss = loss + 1e-4 * p.pow(2).mean()
                opt.zero_grad(); loss.backward(); opt.step()

            W = middle_layer_W(s_w, 20)
            for mode in modes:
                labels = cluster_rows(W, mode, delta=0.1)
                n_clusters = int(labels.max()) + 1
                stu = build_tied(is2d, 20, labels)
                C.fit(stu, X, Y, epochs=300, lr=3e-3, seed=seed + 2)
                res = dict(
                    case=meta["case"], seed=seed, mode=mode, teacher_mode="pinn",
                    structure=structure,
                    n_clusters=n_clusters,
                    tie_reduction=round(1 - n_clusters / 20, 4),
                    sym_residual=round(_sym_residual(stu, X, sym_kind, ao), 5) if sym_kind else None,
                    heldout_mse=round(C.mse(stu, Xt, Yt), 8),
                    transfer_mse=round(C.mse(stu, X2, Y2), 8),
                    student_params=C.n_params(stu),
                    wall_seconds=round(time.time() - t0, 1),
                )
                recs.append(res)
                print(json.dumps(res, ensure_ascii=False), flush=True)

    out = os.path.join(outdir, "wrm_results_pinn.json")
    json.dump(recs, open(out, "w"), indent=2)
    print(f"\nDONE {len(recs)} records -> {out}")


if __name__ == "__main__":
    main()
