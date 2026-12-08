"""Export ground-truth and model-predicted fields for FIG-0005 (NC-style field maps).

Uses the EXACT training protocol of method/pipeline.py::run_case with seed=0.
No new experiments: this only re-materializes the models to evaluate their
predicted fields on a dense grid, which were not saved in the original runs.

Outputs (per case) to data/:
  C1_burgers.npz, C2_poisson_disk.npz, C3_wave.npz, C4_darcy_sem.npz
Each stores: grid coords, ground truth, teacher/plain/struct predictions,
held-out node coords+values, and scalar metrics from the frozen results JSON.
"""
import os
import sys
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parents[2]          # psi-nn-project
sys.path.insert(0, str(BASE))

from method import cases, common as C   # noqa: E402
from method.pipeline import _sym_residual  # noqa: E402

SEED = 0
OUT = HERE / "data"
OUT.mkdir(parents=True, exist_ok=True)

# Frozen metrics (seed=0) from the authoritative results file.
res_path = BASE / "results" / "raw" / "full_results.json"
frozen = {r["case"]: r for r in json.load(open(res_path)) if r.get("seed") == SEED}

SYM_KIND = {"parity": "odd", "parity_conservation": "odd",
            "angular_order": "rot4", "rot2": "rot4"}


def build_models(case_fn):
    """Replicate run_case steps 1-5 exactly, returning models + case data."""
    X, Y, Xt, Yt, X2, Y2, meta = case_fn()
    Xa = np.asarray(X)
    is2d = Xa.shape[-1] == 2
    structure = meta["structure"]
    sym_kind = SYM_KIND.get(structure)
    high_freq = meta["case"] == "C3_wave"

    torch.manual_seed(SEED)
    teacher = C.MLP2D(width=64) if is2d else C.MLP1D(width=96 if high_freq else 64)
    C.fit(teacher, X, Y, epochs=(1200 if high_freq else 500), lr=3e-3,
          batch=48 if high_freq else 32, seed=SEED)

    torch.manual_seed(SEED + 1)
    s_s = C.MLP2D(width=32) if is2d else C.MLP1D(width=32)
    C.distill(teacher, s_s, X, epochs=250, seed=SEED + 1)

    torch.manual_seed(SEED + 2)
    if is2d:
        stu_plain = C.MLP2D(width=20)
        ao = int(meta.get("angular_order", 4))
        stu_struct = C.MLP2D(width=20, sym="rot" if sym_kind == "rot4" else None,
                             angular_order=ao)
    else:
        parity = "odd" if sym_kind == "odd" else None
        stu_plain = C.MLP1D(width=20)
        stu_struct = C.MLP1D(width=20, parity=parity)
    C.fit(stu_plain, X, Y, epochs=300, lr=3e-3, seed=SEED + 2)
    C.fit(stu_struct, X, Y, epochs=300, lr=3e-3, seed=SEED + 2)
    return dict(X=X, Y=Y, Xt=Xt, Yt=Yt, X2=X2, Y2=Y2, meta=meta,
                teacher=teacher, plain=stu_plain, struct=stu_struct,
                is2d=is2d)


def export_1d(res, name):
    """C1/C3: 1D solution profile on [-1, 1]; also x-t space-time truth."""
    meta = res["meta"]
    case_key = meta["case"]  # long key for branching / metrics lookup
    x = np.linspace(-1, 1, 600, endpoint=False)
    pred = {k: C.predict_np(res[k], x) for k in ("teacher", "plain", "struct")}

    # Ground-truth profile, generated from the analytic / spectral solution
    # with the SAME parameters as cases.py (no new physics).
    if case_key == "C1_burgers":
        xu, u = cases._burgers_solution(0.01 / np.pi, 512, 0.5, 250)
        truth = np.interp(x, np.concatenate([xu, [xu[0] + 2]]),
                          np.concatenate([u, [u[0]]]), period=2)
        # x-t evolution via the same Fourier spectral stepper
        tgrid = np.linspace(0, 0.5, 80)
        ut = np.sin(np.pi * xu)
        nu = 0.01 / np.pi
        k = np.fft.fftfreq(len(xu), d=2.0 / len(xu)) * 2 * np.pi
        dt = 0.5 / 250
        xt = np.zeros((len(tgrid), len(x)), dtype=np.float32)
        save_idx = np.linspace(0, 250, len(tgrid)).astype(int)
        si = 0
        for step in range(251):
            if step in save_idx:
                xt[si] = np.interp(x, np.concatenate([xu, [xu[0] + 2]]),
                                   np.concatenate([ut, [ut[0]]]), period=2)
                si += 1
            if step == 250:
                break
            uh = np.fft.fft(ut) * np.exp(-nu * k**2 * dt)
            ut = np.real(np.fft.ifft(uh))
            adv = lambda w: -w * np.fft.ifft(1j * k * np.fft.fft(w)).real
            u1 = ut + 0.5 * dt * adv(ut)
            ut = ut + dt * adv(u1)
        x_t_label = "t"
        xt_extent = [x[0], x[-1], tgrid[0], tgrid[-1]]
    else:  # C3_wave: u(x,t)=sin(pi x)cos(pi c t), k=1, c=1
        truth = np.sin(np.pi * x) * np.cos(np.pi * 0.3)
        tgrid = np.linspace(0, 1.0, 80)
        XT, TT = np.meshgrid(x, tgrid, indexing="ij")
        xt = (np.sin(np.pi * XT) * np.cos(np.pi * TT)).T.astype(np.float32)
        x_t_label = "t"
        xt_extent = [x[0], x[-1], tgrid[0], tgrid[-1]]

    np.savez_compressed(
        OUT / f"{name}.npz",
        dim=1, x=x, truth=truth,
        teacher=pred["teacher"], plain=pred["plain"], struct=pred["struct"],
        xt=xt, xt_extent=np.array(xt_extent),
        X=np.asarray(res["X"]), Y=np.asarray(res["Y"]),
        Xt=np.asarray(res["Xt"]), Yt=np.asarray(res["Yt"]),
        metrics=json.dumps(frozen.get(case_key, {})),
        meta=json.dumps(jsonable({k: v for k, v in meta.items()
                                  if k not in ("label", "energy")})),
    )
    print(f"[ok] {name}: 1D, {len(x)} grid pts, xt {xt.shape}")


def export_2d(res, name):
    """C2/C4: 2D field on a Cartesian grid in [-1,1]^2."""
    meta = res["meta"]
    n = 180
    g = np.linspace(-1, 1, n)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    Q = np.column_stack([GX.ravel(), GY.ravel()])

    pred = {k: C.predict_np(res[k], Q).reshape(n, n)
            for k in ("teacher", "plain", "struct")}

    case_key = meta["case"]  # long key, e.g. C2_poisson_disk
    if case_key == "C2_poisson_disk":
        m = int(meta["angular_order"])
        RR = np.hypot(GX, GY)
        TH = np.arctan2(GY, GX)
        truth = np.where(RR <= 1.0, RR**m * np.cos(m * TH), np.nan)
        mask = RR <= 0.95
        domain = "disk"
    else:  # C4_darcy_sem: real SEM pressure field, interpolated to grid
        from method.sem.solver import DarcySEM2D
        from scipy.interpolate import RegularGridInterpolator
        solver = DarcySEM2D(N=7, n_elem_x=2, n_elem_y=2,
                            domain_x=(0, 1), domain_y=(0, 1), alpha=1.0)
        sim = solver.run(dt=0.1, T_final=0.8, method="direct")
        xg = solver._phys_x_Nm1()
        yg = solver._phys_y_Nm1()
        itrain = int(np.argmin(np.abs(sim["t"] - 0.4)))
        P = sim["p"][itrain].reshape(len(xg), len(yg))
        interp = RegularGridInterpolator((2 * xg - 1, 2 * yg - 1), P,
                                         bounds_error=False, fill_value=None)
        truth = interp(Q).reshape(n, n)
        mask = np.ones((n, n), dtype=bool)
        domain = "square"

    np.savez_compressed(
        OUT / f"{name}.npz",
        dim=2, x=g, y=g, truth=truth, mask=mask, domain=domain,
        teacher=pred["teacher"], plain=pred["plain"], struct=pred["struct"],
        X=np.asarray(res["X"]), Y=np.asarray(res["Y"]),
        Xt=np.asarray(res["Xt"]), Yt=np.asarray(res["Yt"]),
        metrics=json.dumps(frozen.get(case_key, {})),
        meta=json.dumps(jsonable({k: v for k, v in meta.items()
                                  if k not in ("label", "energy")})),
    )
    print(f"[ok] {name}: 2D, {n}x{n} grid, domain={domain}, case={case_key}")


def jsonable(obj):
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    for cname, fn in cases.CASES.items():
        print(f"--- {cname} ---")
        res = build_models(fn)
        # sanity: recomputed metrics must match frozen JSON
        m = frozen.get(res["meta"]["case"], {})
        chk = {
            "teacher_mse": C.mse(res["teacher"], res["Xt"], res["Yt"]),
            "plain_student_mse": C.mse(res["plain"], res["Xt"], res["Yt"]),
            "struct_student_mse": C.mse(res["struct"], res["Xt"], res["Yt"]),
        }
        print("  recomputed:", {k: round(v, 6) for k, v in chk.items()})
        print("  frozen    :", {k: m.get(k) for k in chk})
        if res["is2d"]:
            export_2d(res, cname)
        else:
            export_1d(res, cname)
    print("DONE")


if __name__ == "__main__":
    main()
