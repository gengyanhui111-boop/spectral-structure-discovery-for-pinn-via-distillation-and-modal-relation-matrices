"""EXP-0013: non-primary PDE stress suite for the teacher-free construction."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method import cases, common as C  # noqa: E402


FACTOR_PATH = ROOT / "experiment" / "EXP-0012_factor_controls" / "run_factor_controls.py"
SPEC = importlib.util.spec_from_file_location("EXP0012", FACTOR_PATH)
FACTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FACTOR)


CACHE = {}


def stress_cases():
    return {
        "S1_burgers_low_viscosity": (
            lambda: cases.burgers(
                nu=0.003 / np.pi,
                n_grid=512,
                t_end=0.5,
                n_steps=500,
            ),
            {"nu": 0.003 / np.pi, "n_grid": 512, "n_steps": 500},
        ),
        "S2_poisson_m5": (
            lambda: cases.poisson_disk(n=96, m_primary=5),
            {"n": 96, "angular_order": 5},
        ),
        "S3_darcy_sem_N11": (
            lambda: cases.darcy_sem(
                n=12,
                n_elem=2,
                dt=0.1,
                t_train=0.4,
                t_transfer=0.8,
                seed=0,
            ),
            {"N": 11, "pressure_nodes": 144, "dt": 0.1},
        ),
    }


def get_case(case_name: str, fn):
    if case_name not in CACHE:
        CACHE[case_name] = fn()
    return CACHE[case_name]


def run_one(case_name: str, fn, parameters: dict, seed: int, epochs: int):
    started = time.time()
    X, Y, Xt, Yt, X_transfer, Y_transfer, meta = get_case(case_name, fn)
    is_2d = np.asarray(X).reshape(len(X), -1).shape[1] == 2
    kind, order = FACTOR.sym_kind(meta)
    structure = meta["structure"]

    torch.manual_seed(seed + 1)
    front = C.MLP2D(width=20) if is_2d else C.MLP1D(width=20)
    C.fit(front, X, Y, epochs=250, lr=3e-3, batch=32, seed=seed + 1)

    weights = FACTOR.hidden_weights(front)
    labels_average = FACTOR.cluster_features(weights, "average", 4)
    labels_ward = FACTOR.cluster_features(weights, "ward", 4)

    models = {
        "plain": FACTOR.make_plain_model(is_2d, seed + 2),
        "hard": FACTOR.make_hard_model(
            is_2d, structure, order, seed + 2
        ),
        "weight_average_tie": FACTOR.make_tied_model(
            is_2d,
            labels_average,
            structure,
            order,
            False,
            seed + 2,
        ),
        "weight_ward_tie": FACTOR.make_tied_model(
            is_2d,
            labels_ward,
            structure,
            order,
            False,
            seed + 2,
        ),
    }
    for model in models.values():
        C.fit(
            model,
            X,
            Y,
            epochs=epochs,
            lr=3e-3,
            batch=32,
            seed=seed + 2,
        )

    branches = {
        name: FACTOR.metrics(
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
    return {
        "experiment": "EXP-0013",
        "case": case_name,
        "case_family": case_name,
        "seed": seed,
        "structure": structure,
        "parameters": parameters,
        "teacher_mode": None,
        "distillation": False,
        "train_observations": len(X),
        "heldout_observations": len(Xt),
        "transfer_observations": len(X_transfer),
        "branches": branches,
        "wall_seconds": round(time.time() - started, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    suite = stress_cases()
    names = ["S1_burgers_low_viscosity"] if args.smoke else list(suite)
    seeds = [0] if args.smoke else [0, 1, 2, 3, 4]
    epochs = 5 if args.smoke else 300
    output = HERE / (
        "smoke_stress_suite.json" if args.smoke else "stress_suite.json"
    )
    records = []
    for name in names:
        fn, parameters = suite[name]
        for seed in seeds:
            record = run_one(name, fn, parameters, seed, epochs)
            records.append(record)
            print(
                f"OK {name} seed {seed}: "
                f"plain={record['branches']['plain']['symmetry_residual']:.5g} "
                f"hard={record['branches']['hard']['symmetry_residual']:.5g}",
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
