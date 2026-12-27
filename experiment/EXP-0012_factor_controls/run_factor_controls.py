"""EXP-0012: factor controls for representation, linkage and hard symmetry."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.cluster.hierarchy import fcluster, linkage


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method import cases, common as C  # noqa: E402


def sym_kind(meta: dict) -> tuple[str, int]:
    if meta["structure"] in ("parity", "parity_conservation"):
        return "odd", 0
    return "rot", int(meta["angular_order"])


def symmetry_residual(model, kind: str, order: int) -> float:
    if kind == "odd":
        grid = np.linspace(-1, 1, 513)
        values = C.predict_np(model, grid)
        return float(
            np.linalg.norm(values + values[::-1])
            / (np.linalg.norm(values) + 1e-12)
        )
    angles = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    radius = 0.7
    points = np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles)]
    )
    base = C.predict_np(model, points)
    theta = 2 * np.pi / order
    rotation = np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ]
    )
    current = points
    deviations = []
    for _ in range(order - 1):
        current = current @ rotation.T
        rotated = C.predict_np(model, current)
        deviations.append(
            np.linalg.norm(base - rotated)
            / (np.linalg.norm(base) + 1e-12)
        )
    return float(np.mean(deviations))


def cluster_features(
    features: np.ndarray,
    method: str,
    cluster_count: int = 4,
) -> np.ndarray:
    values = np.asarray(features, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    tree = linkage(values, method=method)
    labels = fcluster(tree, cluster_count, criterion="maxclust")
    return labels.astype(int) - 1


def hidden_weights(model) -> np.ndarray:
    linears = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    return np.abs(linears[-2].weight.detach().cpu().numpy())


class TiedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, labels):
        super().__init__()
        labels = np.asarray(labels, dtype=int)
        self.cluster_count = int(labels.max()) + 1
        self.register_buffer("assign", torch.as_tensor(labels, dtype=torch.long))
        self.centers = nn.Parameter(
            torch.randn(self.cluster_count, in_features) * 0.1
        )
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, values):
        return nn.functional.linear(
            values, self.centers[self.assign], self.bias
        )


class TiedMLP1D(nn.Module):
    def __init__(self, width: int, labels, parity=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, width),
            nn.Tanh(),
            TiedLinear(width, width, labels),
            nn.Tanh(),
            nn.Linear(width, 1),
        )
        self.parity = parity

    def forward(self, values):
        if self.parity is None:
            return self.net(values)
        function = lambda z: self.net(z)
        return 0.5 * (function(values) - function(-values))


class TiedMLP2D(nn.Module):
    def __init__(self, width: int, labels, sym=None, angular_order: int = 3):
        super().__init__()
        self.core = nn.Sequential(
            nn.Linear(2, width),
            nn.Tanh(),
            TiedLinear(width, width, labels),
            nn.Tanh(),
            nn.Linear(width, 1),
        )
        self.sym = sym
        self.angular_order = angular_order

    def forward(self, values):
        if self.sym is None:
            return self.core(values)
        theta = 2 * np.pi / self.angular_order
        rotation = torch.tensor(
            [
                [math.cos(theta), -math.sin(theta)],
                [math.sin(theta), math.cos(theta)],
            ],
            dtype=values.dtype,
            device=values.device,
        )
        rotated = [values]
        current = values
        for _ in range(self.angular_order - 1):
            current = current @ rotation.T
            rotated.append(current)
        return torch.stack([self.core(item) for item in rotated], dim=0).mean(0)


def make_hard_model(
    is_2d: bool,
    structure: str,
    order: int,
    seed: int,
):
    torch.manual_seed(seed)
    if is_2d:
        return C.MLP2D(width=20, sym="rot", angular_order=order)
    return C.MLP1D(width=20, parity="odd")


def make_plain_model(is_2d: bool, seed: int):
    torch.manual_seed(seed)
    return C.MLP2D(width=20) if is_2d else C.MLP1D(width=20)


def make_tied_model(
    is_2d: bool,
    labels: np.ndarray,
    structure: str,
    order: int,
    hard: bool,
    seed: int,
):
    torch.manual_seed(seed)
    if is_2d:
        return TiedMLP2D(
            width=20,
            labels=labels,
            sym="rot" if hard else None,
            angular_order=order,
        )
    return TiedMLP1D(
        width=20,
        labels=labels,
        parity="odd" if hard else None,
    )


def metrics(model, Xt, Yt, X_transfer, Y_transfer, kind, order):
    return {
        "symmetry_residual": symmetry_residual(model, kind, order),
        "heldout_mse": float(C.mse(model, Xt, Yt)),
        "transfer_mse": float(C.mse(model, X_transfer, Y_transfer)),
        "params": int(C.n_params(model)),
    }


def parameter_distance(first, second) -> float:
    a = torch.nn.utils.parameters_to_vector(first.parameters())
    b = torch.nn.utils.parameters_to_vector(second.parameters())
    return float(torch.max(torch.abs(a - b)).detach())


def run_one(case_name: str, seed: int, epochs: int) -> dict:
    started = time.time()
    X, Y, Xt, Yt, X_transfer, Y_transfer, meta = cases.CASES[case_name]()
    is_2d = np.asarray(X).reshape(len(X), -1).shape[1] == 2
    kind, order = sym_kind(meta)
    structure = meta["structure"]

    torch.manual_seed(seed + 1)
    front = C.MLP2D(width=20) if is_2d else C.MLP1D(width=20)
    C.fit(front, X, Y, epochs=epochs, lr=3e-3, batch=32, seed=seed + 1)

    weight_features = hidden_weights(front)
    labels_average = cluster_features(weight_features, "average", 4)
    labels_ward = cluster_features(weight_features, "ward", 4)

    spectral_ari = None
    if not is_2d:
        grid = np.linspace(-1, 1, 256, endpoint=False)
        prediction = C.predict_np(front, grid)
        coefficients = np.abs(np.fft.fft(prediction)[1 : len(grid) // 2])
        spectral_average = cluster_features(coefficients, "average", 2)
        spectral_ward = cluster_features(coefficients, "ward", 2)
        spectral_ari = float(
            C.adjusted_rand_score(spectral_average, spectral_ward)
        )

    models = {}
    models["plain"] = make_plain_model(is_2d, seed + 2)
    models["oracle_hard"] = make_hard_model(
        is_2d, structure, order, seed + 2
    )
    models["spectral_average_hard"] = make_hard_model(
        is_2d, structure, order, seed + 2
    )
    models["spectral_ward_hard"] = make_hard_model(
        is_2d, structure, order, seed + 2
    )
    models["weight_average_tie"] = make_tied_model(
        is_2d, labels_average, structure, order, False, seed + 2
    )
    models["weight_ward_tie"] = make_tied_model(
        is_2d, labels_ward, structure, order, False, seed + 2
    )
    models["weight_average_tie_hard"] = make_tied_model(
        is_2d, labels_average, structure, order, True, seed + 2
    )
    models["weight_ward_tie_hard"] = make_tied_model(
        is_2d, labels_ward, structure, order, True, seed + 2
    )

    for model in models.values():
        C.fit(model, X, Y, epochs=epochs, lr=3e-3, batch=32, seed=seed + 2)

    branch_metrics = {
        name: metrics(
            model,
            Xt,
            Yt,
            X_transfer,
            Y_transfer,
            kind,
            order,
        )
        for name, model in models.items()
    }
    equality = {
        "oracle_vs_spectral_average_max_param_diff": parameter_distance(
            models["oracle_hard"], models["spectral_average_hard"]
        ),
        "oracle_vs_spectral_ward_max_param_diff": parameter_distance(
            models["oracle_hard"], models["spectral_ward_hard"]
        ),
        "spectral_average_vs_ward_max_param_diff": parameter_distance(
            models["spectral_average_hard"], models["spectral_ward_hard"]
        ),
        "spectral_support_ari_average_vs_ward": spectral_ari,
        "support_labels_used_to_select_final_operator": False,
    }
    return {
        "experiment": "EXP-0012",
        "case": case_name,
        "case_family": meta["case"],
        "seed": seed,
        "structure": structure,
        "teacher_mode": None,
        "distillation": False,
        "epochs": epochs,
        "branches": branch_metrics,
        "equality": equality,
        "wall_seconds": round(time.time() - started, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cases_run = ["C1"] if args.smoke else ["C1", "C2", "C3", "C4", "C5"]
    seeds = [0] if args.smoke else [0, 1, 2, 3, 4]
    epochs = 5 if args.smoke else 300
    output = HERE / (
        "smoke_factor_controls.json"
        if args.smoke
        else "factor_controls.json"
    )
    records = []
    for case_name in cases_run:
        for seed in seeds:
            record = run_one(case_name, seed, epochs)
            records.append(record)
            print(
                f"OK {case_name} seed {seed}: "
                f"plain={record['branches']['plain']['symmetry_residual']:.5g} "
                f"hard={record['branches']['oracle_hard']['symmetry_residual']:.5g} "
                f"maxdiff={record['equality']['spectral_average_vs_ward_max_param_diff']:.3g}",
                flush=True,
            )
            output.write_text(
                json.dumps(records, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    print(f"DONE {len(records)} -> {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
