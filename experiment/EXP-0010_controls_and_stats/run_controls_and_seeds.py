"""EXP-0010: oracle / no-distillation controls and 10-seed C1/C4 records.

All branches in a case-seed share one frozen PINN teacher, the same training
nodes and the same held-out nodes. Formal outputs are written incrementally to
raw_controls_stats.json; smoke outputs use a separate file and are never pooled.
"""
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

ROOT = "/Users/gyh/WorkBuddy/2026-12-04-18-33-11/psi-nn-project"
sys.path.insert(0, ROOT)

import numpy as np
import torch
from method import cases, common as C, pipeline as P

OUT = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.environ.get("SMOKE", "0") == "1"
ONLY_CASES = [x for x in os.environ.get("ONLY_CASES", "C1,C4").split(",") if x]
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0" if SMOKE else
                                        "0,1,2,3,4,5,6,7,8,9").split(",") if x]
PINN_EPOCHS = int(os.environ.get("PINN_EPOCHS", "30" if SMOKE else "3000"))
PINN_W_OBS = float(os.environ.get("PINN_W_OBS", "3.0"))
OUTPUT_JSON = os.environ.get(
    "OUTPUT_JSON", "smoke_controls_stats.json" if SMOKE else "raw_controls_stats.json")


def now():
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def git_info():
    def run(args):
        p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
        return p.stdout.strip()
    return {
        "head": run(["git", "rev-parse", "HEAD"]),
        "dirty": bool(run(["git", "status", "--porcelain"])),
        "status_excerpt": run(["git", "status", "--porcelain"])[:2000],
    }


def finite_float(x):
    x = float(x)
    return x if np.isfinite(x) else None


def sym_kind_and_order(meta):
    structure = meta["structure"]
    kind = {"parity": "odd", "parity_conservation": "odd",
            "angular_order": "rot4", "rot2": "rot4"}.get(structure)
    return kind, int(meta.get("angular_order", 4))


def make_student(is2d, kind, order, width=20, seed=0, reset_seed=True):
    """Build a width-20 student.

    `reset_seed=False` is required for the primary S-RM branch because the
    EXP-0009 pipeline initializes plain and structured students consecutively
    under one manual_seed(seed+2), not under two independent resets.
    """
    if reset_seed:
        torch.manual_seed(seed)
    if is2d:
        return C.MLP2D(width=width, sym="rot" if kind == "rot4" else None,
                       angular_order=order)
    return C.MLP1D(width=width, parity="odd" if kind == "odd" else None)


def make_front(is2d, seed):
    torch.manual_seed(seed)
    return C.MLP2D(width=32) if is2d else C.MLP1D(width=32)


def distill_snapshot(student, X, soft, seed):
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32).reshape(len(X), -1)
    soft_t = torch.as_tensor(np.asarray(soft), dtype=torch.float32).reshape(-1, 1)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(250):
        idx = torch.randint(0, len(Xt), (min(32, len(Xt)),), generator=gen)
        loss = ((student(Xt[idx]) - soft_t[idx]) ** 2).mean()
        for p in student.parameters():
            loss = loss + 1e-4 * p.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return student


def support_ari(model, meta):
    if meta["structure"] not in ("parity", "parity_conservation"):
        return None
    g = np.linspace(-1, 1, 256, endpoint=False)
    pred = C.predict_np(model, g)
    labels, _, _ = P._support_from_spectrum(pred, meta)
    ref_labels = C.hac_labels(np.asarray(meta["energy"]), k=2)
    if len(ref_labels) != len(labels):
        return None
    return finite_float(C.adjusted_rand_score(ref_labels, labels))


def run_one(cname, seed):
    t0 = time.time()
    case_fn = cases.CASES[cname]
    X, Y, Xt, Yt, X2, Y2, meta = case_fn()
    Xa = np.asarray(X)
    is2d = Xa.shape[-1] == 2
    kind, order = sym_kind_and_order(meta)

    teacher, teacher_predict = P._train_pinn_teacher(
        meta["case"], X, Y, meta, seed, meta["case"] == "C3_wave")
    soft = np.asarray(teacher_predict(X)).reshape(-1)

    # Front-end students: distillation vs direct supervision, matched width/budget.
    s_dist = distill_snapshot(make_front(is2d, seed + 1), X, soft, seed + 1)
    s_direct = C.fit(make_front(is2d, seed + 1), X, Y,
                     epochs=250, lr=3e-3, batch=32, seed=seed + 1)

    ari_dist = support_ari(s_dist, meta)
    ari_direct = support_ari(s_direct, meta)

    sym_front_dist = finite_float(P._sym_residual(s_dist, X, kind, order))
    sym_front_direct = finite_float(P._sym_residual(s_direct, X, kind, order))
    distill_gain = (finite_float(100 * (1 - sym_front_direct / sym_front_dist))
                    if sym_front_dist and sym_front_direct else None)

    # Deployed branches, each trained for the same 300 epochs on true labels.
    # Reproduce EXP-0009 exactly for the primary pair: plain and structured are
    # initialized consecutively after one manual_seed(seed+2).
    torch.manual_seed(seed + 2)
    plain = make_student(is2d, None, order, seed=seed + 2, reset_seed=False)
    distilled_spectral = make_student(is2d, kind, order, seed=seed + 2, reset_seed=False)
    C.fit(plain, X, Y, epochs=300, lr=3e-3, batch=32, seed=seed + 2)
    C.fit(distilled_spectral, X, Y, epochs=300, lr=3e-3, batch=32, seed=seed + 2)
    direct_no_distill = C.fit(make_student(is2d, kind, order, seed=seed + 3), X, Y,
                              epochs=300, lr=3e-3, batch=32, seed=seed + 3)
    oracle_hard = C.fit(make_student(is2d, kind, order, seed=seed + 4), X, Y,
                        epochs=300, lr=3e-3, batch=32, seed=seed + 4)

    rec = {
        "experiment": "EXP-0010",
        "case": cname,
        "seed": int(seed),
        "case_family": meta["case"],
        "structure": meta["structure"],
        "teacher_mode": "pinn",
        "teacher_epochs": PINN_EPOCHS,
        "teacher_w_obs": PINN_W_OBS,
        "front_end_epochs": 250,
        "deployed_epochs": 300,
        "teacher_params": int(C.n_params(teacher)),
        "deployed_params": int(C.n_params(distilled_spectral)),
        "teacher_mse": finite_float(np.mean((np.asarray(teacher_predict(Xt)).reshape(-1)
                                             - np.asarray(Yt).ravel()) ** 2)),
        "support_ari_distilled": ari_dist,
        "support_ari_direct": ari_direct,
        "front_sym_residual_distilled": sym_front_dist,
        "front_sym_residual_direct": sym_front_direct,
        "front_distill_gain_pct": distill_gain,
        "plain_sym_residual": finite_float(P._sym_residual(plain, X, kind, order)),
        "distilled_spectral_sym_residual": finite_float(
            P._sym_residual(distilled_spectral, X, kind, order)),
        "direct_no_distill_sym_residual": finite_float(
            P._sym_residual(direct_no_distill, X, kind, order)),
        "oracle_hard_sym_residual": finite_float(
            P._sym_residual(oracle_hard, X, kind, order)),
        "plain_mse": finite_float(C.mse(plain, Xt, Yt)),
        "distilled_spectral_mse": finite_float(C.mse(distilled_spectral, Xt, Yt)),
        "direct_no_distill_mse": finite_float(C.mse(direct_no_distill, Xt, Yt)),
        "oracle_hard_mse": finite_float(C.mse(oracle_hard, Xt, Yt)),
        "plain_transfer_mse": finite_float(C.mse(plain, X2, Y2)),
        "distilled_spectral_transfer_mse": finite_float(C.mse(distilled_spectral, X2, Y2)),
        "wall_seconds": round(time.time() - t0, 1),
        "recorded_at": now(),
    }
    return rec


def main():
    path = os.path.join(OUT, OUTPUT_JSON)
    records = []
    if os.path.exists(path):
        with open(path) as f:
            records = json.load(f)
    done = {(r.get("case"), r.get("seed")) for r in records if "error" not in r}

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "pinn_epochs": PINN_EPOCHS,
        "pinn_w_obs": PINN_W_OBS,
        "smoke": SMOKE,
        "only_cases": ONLY_CASES,
        "seeds": SEEDS,
        "git": git_info(),
        "source_hashes": {
            p: sha256(os.path.join(ROOT, p)) for p in [
                "method/common.py", "method/cases.py", "method/pipeline.py",
                "method/pinn_teacher.py",
                "experiment/EXP-0010_controls_and_stats/run_controls_and_seeds.py",
            ]
        },
    }

    for cname in ONLY_CASES:
        for seed in SEEDS:
            if (cname, seed) in done:
                print(f"SKIP {cname} seed {seed}", flush=True)
                continue
            try:
                rec = run_one(cname, seed)
                rec["environment"] = env
                records.append(rec)
                print(f"OK {cname} seed {seed}: "
                      f"plain={rec['plain_sym_residual']} "
                      f"distilled={rec['distilled_spectral_sym_residual']} "
                      f"direct={rec['direct_no_distill_sym_residual']} "
                      f"oracle={rec['oracle_hard_sym_residual']} "
                      f"({rec['wall_seconds']}s)", flush=True)
            except Exception as e:
                records.append({"experiment": "EXP-0010", "case": cname,
                                "seed": seed, "error": repr(e),
                                "recorded_at": now()})
                print(f"FAILED {cname} seed {seed}: {e!r}", file=sys.stderr, flush=True)
            with open(path, "w") as f:
                json.dump(records, f, indent=2)

    print(f"DONE {len(records)} records -> {path}", flush=True)


if __name__ == "__main__":
    main()
