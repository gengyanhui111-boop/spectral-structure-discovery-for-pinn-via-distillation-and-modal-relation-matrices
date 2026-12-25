"""EXP-0011: teacher-free main pipeline for the S-RM/W-RM comparison.

The experiment is intentionally teacher-free. A single width-20 front-end
student is trained directly on the true training labels. Its spectral support
and weight rows are used as the two competing structure representations, so the
S-RM/W-RM comparison no longer changes the front-end protocol or capacity.

All outputs are written inside EXP-0011. Existing EXP-0009 and EXP-0010 records
are never modified.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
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


DEFAULT_CASES = "C1,C2,C3,C4,C5"
DEFAULT_SEEDS = "0,1,2,3,4"
DEFAULT_MODES = "OFFICIAL,K2,K4,K8"
FORMAL_OUTPUT = "teacher_free_main.json"
SMOKE_OUTPUT = "smoke_teacher_free.json"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(
        timespec="seconds"
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def git_info() -> dict:
    def run(args: list[str]) -> str:
        result = subprocess.run(
            args,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip()

    head = run(["git", "rev-parse", "HEAD"])
    status = run(["git", "status", "--porcelain"])
    return {
        "head": head or None,
        "dirty": bool(status),
        "status_excerpt": status[:2000],
    }


def parse_csv(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def finite_float(value) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def x_as_columns(X) -> np.ndarray:
    arr = np.asarray(X)
    return arr.reshape(len(arr), -1)


def make_direct_front(is_2d: bool, width: int, seed: int):
    torch.manual_seed(seed)
    return C.MLP2D(width=width) if is_2d else C.MLP1D(width=width)


def make_constrained_student(
    is_2d: bool,
    structure: str,
    angular_order: int,
    width: int,
):
    if is_2d:
        rotational = structure in ("angular_order", "rot2")
        return C.MLP2D(
            width=width,
            sym="rot" if rotational else None,
            angular_order=angular_order,
        )
    parity = "odd" if structure in ("parity", "parity_conservation") else None
    return C.MLP1D(width=width, parity=parity)


def sym_kind_and_order(meta: dict) -> tuple[str, int]:
    structure = meta["structure"]
    if structure in ("parity", "parity_conservation"):
        return "odd", int(meta.get("angular_order", 0))
    if structure in ("angular_order", "rot2"):
        return "rot", int(meta["angular_order"])
    raise ValueError(f"Unsupported structure: {structure}")


def symmetry_residual(model, kind: str, angular_order: int) -> float:
    """Functional symmetry residual, matching the existing manuscript metric."""
    if kind == "odd":
        # The grid must be closed under x -> -x. A half-open even-sized grid
        # makes f[::-1] samples at different coordinates, so even an exact odd
        # model has a nonzero numerical floor. Use 513 points including both
        # endpoints and zero; then grid[-i - 1] == -grid[i] exactly.
        grid = np.linspace(-1, 1, 513, endpoint=True)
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
    theta = 2 * np.pi / angular_order
    rotation = np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ]
    )
    shifted = points
    deviations = []
    for _ in range(angular_order - 1):
        shifted = shifted @ rotation.T
        rotated = C.predict_np(model, shifted)
        deviations.append(
            np.linalg.norm(base - rotated)
            / (np.linalg.norm(base) + 1e-12)
        )
    return float(np.mean(deviations))


def support_labels(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a two-cluster modal support from a 1D prediction."""
    coefficients = np.fft.fft(values)
    positive = np.arange(1, len(values) // 2)
    magnitudes = np.abs(coefficients[positive])
    labels = C.hac_labels(magnitudes, k=2)
    return labels, magnitudes, positive


def support_ari(front, meta: dict) -> float | None:
    if meta["structure"] not in ("parity", "parity_conservation"):
        return None
    grid = np.linspace(-1, 1, 256, endpoint=False)
    prediction = C.predict_np(front, grid)
    labels, magnitudes, _ = support_labels(prediction)
    reference_magnitudes = np.asarray(meta["energy"], dtype=float)
    if len(reference_magnitudes) != len(magnitudes):
        return None
    reference_labels = C.hac_labels(reference_magnitudes, k=2)
    return finite_float(C.adjusted_rand_score(reference_labels, labels))


def spectral_purity(front, meta: dict) -> float:
    if meta["structure"] in ("parity", "parity_conservation"):
        grid = np.linspace(-1, 1, 512, endpoint=False)
        values = C.predict_np(front, grid)
        coefficients = np.fft.fft(values)
        positive = np.arange(1, len(values) // 2)
        sine = np.sum(coefficients[positive].imag ** 2)
        cosine = np.sum(coefficients[positive].real ** 2)
        return float(sine / (sine + cosine + 1e-30))

    angular_order = int(meta["angular_order"])
    angles = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    radius = 0.7
    ring = np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles)]
    )
    values = C.predict_np(front, ring)
    energy = np.abs(np.fft.fft(values)) ** 2
    harmonics = np.arange(len(values))
    selected = np.mod(harmonics, angular_order) == 0
    return float(energy[selected].sum() / (energy.sum() + 1e-30))


def last_hidden_weights(model) -> np.ndarray:
    linears = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    if len(linears) < 2:
        raise ValueError("Expected at least two linear layers")
    return linears[-2].weight.detach().cpu().numpy()


def weight_antipodal_density(model) -> float:
    weights = last_hidden_weights(model)
    normalized = weights / (
        np.linalg.norm(weights, axis=1, keepdims=True) + 1e-12
    )
    similarities = normalized @ normalized.T
    np.fill_diagonal(similarities, 2.0)
    best_partner = np.min(similarities, axis=1)
    return float(np.mean(np.abs(best_partner)))


def cluster_weight_rows(
    weights: np.ndarray,
    mode: str,
    official_delta: float = 0.1,
) -> np.ndarray:
    """HAC on absolute weight rows: average linkage and Euclidean distance."""
    absolute = np.abs(np.asarray(weights, dtype=float))
    dendrogram = linkage(absolute, method="average", metric="euclidean")
    if mode == "OFFICIAL":
        labels = fcluster(dendrogram, t=official_delta, criterion="distance")
    else:
        if not mode.startswith("K"):
            raise ValueError(f"Unknown W-RM mode: {mode}")
        cluster_count = int(mode[1:])
        labels = fcluster(dendrogram, t=cluster_count, criterion="maxclust")
    return labels.astype(int) - 1


class TiedLinear(nn.Module):
    """Linear layer whose output rows are tied by cluster assignment."""

    def __init__(self, input_features: int, output_features: int, labels):
        super().__init__()
        labels = np.asarray(labels, dtype=int)
        self.cluster_count = int(labels.max()) + 1
        self.register_buffer("assign", torch.as_tensor(labels, dtype=torch.long))
        self.centers = nn.Parameter(
            torch.randn(self.cluster_count, input_features) * 0.1
        )
        self.bias = nn.Parameter(torch.zeros(output_features))

    def forward(self, values):
        weights = self.centers[self.assign]
        return nn.functional.linear(values, weights, self.bias)


class TiedMLP1D(nn.Module):
    def __init__(self, width: int, labels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, width),
            nn.Tanh(),
            TiedLinear(width, width, labels),
            nn.Tanh(),
            nn.Linear(width, 1),
        )

    def forward(self, values):
        return self.net(values)


class TiedMLP2D(nn.Module):
    def __init__(self, width: int, labels):
        super().__init__()
        self.core = nn.Sequential(
            nn.Linear(2, width),
            nn.Tanh(),
            TiedLinear(width, width, labels),
            nn.Tanh(),
            nn.Linear(width, 1),
        )

    def forward(self, values):
        return self.core(values)


def make_tied_model(is_2d: bool, width: int, labels, seed: int):
    torch.manual_seed(seed)
    if is_2d:
        return TiedMLP2D(width=width, labels=labels)
    return TiedMLP1D(width=width, labels=labels)


def run_one(
    case_name: str,
    seed: int,
    front_epochs: int,
    deployed_epochs: int,
    front_width: int,
    deployed_width: int,
    wrm_modes: list[str],
) -> dict:
    started = time.time()
    X, Y, X_test, Y_test, X_transfer, Y_transfer, meta = cases.CASES[
        case_name
    ]()
    is_2d = x_as_columns(X).shape[1] == 2
    kind, angular_order = sym_kind_and_order(meta)

    # One directly supervised front end supplies both representations.
    front = make_direct_front(is_2d, front_width, seed + 1)
    C.fit(
        front,
        X,
        Y,
        epochs=front_epochs,
        lr=3e-3,
        batch=32,
        seed=seed + 1,
    )

    # Plain and S-RM students reproduce EXP-0010's initialization order.
    torch.manual_seed(seed + 2)
    plain = C.MLP2D(width=deployed_width) if is_2d else C.MLP1D(
        width=deployed_width
    )
    srm_student = make_constrained_student(
        is_2d=is_2d,
        structure=meta["structure"],
        angular_order=angular_order,
        width=deployed_width,
    )
    C.fit(
        plain,
        X,
        Y,
        epochs=deployed_epochs,
        lr=3e-3,
        batch=32,
        seed=seed + 2,
    )
    C.fit(
        srm_student,
        X,
        Y,
        epochs=deployed_epochs,
        lr=3e-3,
        batch=32,
        seed=seed + 2,
    )
    srm_symmetry_residual = finite_float(
        symmetry_residual(srm_student, kind, angular_order)
    )
    if srm_symmetry_residual is None or srm_symmetry_residual > 1e-4:
        raise RuntimeError(
            f"S-RM hard constraint failed for {case_name} seed {seed}: "
            f"residual={srm_symmetry_residual}"
        )

    front_weights = last_hidden_weights(front)
    wrm_records = []
    for mode in wrm_modes:
        labels = cluster_weight_rows(front_weights, mode)
        cluster_count = int(labels.max()) + 1
        wrm_student = make_tied_model(
            is_2d=is_2d,
            width=deployed_width,
            labels=labels,
            seed=seed + 2,
        )
        C.fit(
            wrm_student,
            X,
            Y,
            epochs=deployed_epochs,
            lr=3e-3,
            batch=32,
            seed=seed + 2,
        )
        wrm_records.append(
            {
                "mode": mode,
                "cluster_count": cluster_count,
                "tie_reduction": round(
                    1.0 - cluster_count / float(deployed_width), 6
                ),
                "symmetry_residual": finite_float(
                    symmetry_residual(wrm_student, kind, angular_order)
                ),
                "heldout_mse": finite_float(
                    C.mse(wrm_student, X_test, Y_test)
                ),
                "transfer_mse": finite_float(
                    C.mse(wrm_student, X_transfer, Y_transfer)
                ),
                "student_params": int(C.n_params(wrm_student)),
            }
        )

    record = {
        "experiment": "EXP-0011",
        "case": case_name,
        "case_family": meta["case"],
        "seed": int(seed),
        "structure": meta["structure"],
        "teacher_mode": None,
        "distillation": False,
        "structure_source": "case_prior",
        "front_end": {
            "width": front_width,
            "epochs": front_epochs,
            "learning_rate": 3e-3,
            "batch_size": 32,
            "training_data": "true_training_labels",
            "params": int(C.n_params(front)),
            "heldout_mse": finite_float(C.mse(front, X_test, Y_test)),
            "symmetry_residual": finite_float(
                symmetry_residual(front, kind, angular_order)
            ),
            "support_ari": support_ari(front, meta),
            "spectral_purity": round(spectral_purity(front, meta), 6),
            "weight_antipodal_density": round(
                weight_antipodal_density(front), 6
            ),
        },
        "plain": {
            "width": deployed_width,
            "epochs": deployed_epochs,
            "symmetry_residual": finite_float(
                symmetry_residual(plain, kind, angular_order)
            ),
            "heldout_mse": finite_float(C.mse(plain, X_test, Y_test)),
            "transfer_mse": finite_float(
                C.mse(plain, X_transfer, Y_transfer)
            ),
            "params": int(C.n_params(plain)),
        },
        "srm": {
            "width": deployed_width,
            "epochs": deployed_epochs,
            "symmetry_residual": srm_symmetry_residual,
            "heldout_mse": finite_float(
                C.mse(srm_student, X_test, Y_test)
            ),
            "transfer_mse": finite_float(
                C.mse(srm_student, X_transfer, Y_transfer)
            ),
            "params": int(C.n_params(srm_student)),
        },
        "wrm": wrm_records,
        "wall_seconds": round(time.time() - started, 2),
        "recorded_at": utc_now(),
    }
    return record


def source_hashes() -> dict[str, str]:
    relative_paths = [
        "method/common.py",
        "method/cases.py",
        str(Path(__file__).resolve().relative_to(ROOT)),
    ]
    return {
        relative: sha256(ROOT / relative)
        for relative in relative_paths
        if (ROOT / relative).exists()
    }


def build_environment(config: dict) -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "workspace": str(ROOT),
        "config": config,
        "git": git_info(),
        "source_hashes": source_hashes(),
    }


def frozen_config_matches(existing: dict, config: dict) -> bool:
    frozen = existing.get("environment", {}).get("config")
    return frozen == config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cases", default=None)
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--front-epochs", type=int, default=None)
    parser.add_argument("--deployed-epochs", type=int, default=None)
    parser.add_argument("--front-width", type=int, default=None)
    parser.add_argument("--deployed-width", type=int, default=None)
    parser.add_argument("--wrm-modes", default=None)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke:
        defaults = {
            "cases": "C1",
            "seeds": "0",
            "front_epochs": 5,
            "deployed_epochs": 5,
            "front_width": 20,
            "deployed_width": 20,
            "wrm_modes": "K4",
            "output": SMOKE_OUTPUT,
        }
    else:
        defaults = {
            "cases": DEFAULT_CASES,
            "seeds": DEFAULT_SEEDS,
            "front_epochs": 250,
            "deployed_epochs": 300,
            "front_width": 20,
            "deployed_width": 20,
            "wrm_modes": DEFAULT_MODES,
            "output": FORMAL_OUTPUT,
        }

    case_names = parse_csv(args.cases or defaults["cases"])
    seeds = [int(value) for value in parse_csv(args.seeds or defaults["seeds"])]
    front_epochs = int(
        args.front_epochs
        if args.front_epochs is not None
        else defaults["front_epochs"]
    )
    deployed_epochs = int(
        args.deployed_epochs
        if args.deployed_epochs is not None
        else defaults["deployed_epochs"]
    )
    front_width = int(
        args.front_width
        if args.front_width is not None
        else defaults["front_width"]
    )
    deployed_width = int(
        args.deployed_width
        if args.deployed_width is not None
        else defaults["deployed_width"]
    )
    wrm_modes = parse_csv(args.wrm_modes or defaults["wrm_modes"])
    output_name = args.output or defaults["output"]
    output_path = HERE / output_name

    unknown_cases = [name for name in case_names if name not in cases.CASES]
    if unknown_cases:
        raise ValueError(f"Unknown cases: {unknown_cases}")

    config = {
        "teacher_mode": None,
        "distillation": False,
        "front_epochs": front_epochs,
        "deployed_epochs": deployed_epochs,
        "front_width": front_width,
        "deployed_width": deployed_width,
        "learning_rate": 3e-3,
        "batch_size": 32,
        "wrm_modes": wrm_modes,
        "symmetry_residual_grid": "closed_513_points_including_endpoints",
    }

    if output_path.exists():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if not frozen_config_matches(payload, config):
            raise RuntimeError(
                f"Refusing to mix configurations in existing output: {output_path}"
            )
    else:
        payload = {
            "experiment": "EXP-0011",
            "teacher_free_main": True,
            "environment": build_environment(config),
            "records": [],
        }

    completed = {
        (record.get("case"), record.get("seed"))
        for record in payload["records"]
        if "error" not in record
    }

    for case_name in case_names:
        for seed in seeds:
            if (case_name, seed) in completed:
                print(f"SKIP {case_name} seed {seed}", flush=True)
                continue
            try:
                record = run_one(
                    case_name=case_name,
                    seed=seed,
                    front_epochs=front_epochs,
                    deployed_epochs=deployed_epochs,
                    front_width=front_width,
                    deployed_width=deployed_width,
                    wrm_modes=wrm_modes,
                )
                payload["records"].append(record)
                print(
                    f"OK {case_name} seed {seed}: "
                    f"sym={record['plain']['symmetry_residual']:.6g}"
                    f"->{record['srm']['symmetry_residual']:.6g}, "
                    f"support_ari={record['front_end']['support_ari']}, "
                    f"wrm={len(record['wrm'])} modes, "
                    f"{record['wall_seconds']}s",
                    flush=True,
                )
            except Exception as error:  # keep failed attempts auditable
                payload["records"].append(
                    {
                        "experiment": "EXP-0011",
                        "case": case_name,
                        "seed": seed,
                        "error": repr(error),
                        "recorded_at": utc_now(),
                    }
                )
                print(
                    f"FAILED {case_name} seed {seed}: {error!r}",
                    file=sys.stderr,
                    flush=True,
                )
            output_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    errors = [record for record in payload["records"] if "error" in record]
    print(
        f"DONE {len(payload['records'])} total, {len(errors)} errors "
        f"-> {output_path}",
        flush=True,
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
