"""EXP-0009 (route B): representation mechanism — symmetry diagonalizes in
spectral basis, now with a genuine PINN teacher (was supervised in EXP-0008).

Claim tested: a global symmetry admits a SPARSE SELECTION RULE in a spectral
basis (pure sine/cosine sector for parity; single angular harmonic for rotation)
but only a DENSE CORRELATED PATTERN in weight space (no low-dimensional rule).

Metrics (like-for-like, no length-alignment artifact):
  M1 spectral purity:
     - parity cases: sine-energy fraction = sum|Im c_k|^2 / sum|c_k|^2
       (an exactly odd function has fraction 1: cosine sector empty)
     - rotation cases: angular-harmonic concentration = energy in modes whose
       angular index is a multiple of m / total energy
  M2 weight-space degeneracy:
     - pairwise correlation of last-hidden-layer weight rows; an exact parity
       pairing needs every row to have a near-antipodal partner (dense, global),
       quantified by the mean |cos| between best-matched row pairs.
  M3 causal head-to-head (from EXP-0004): W-RM fails 4/4, S-RM succeeds 4/4.

Run: OMP_NUM_THREADS=2 TEACHER_MODE=pinn PINN_EPOCHS=3000 PINN_W_OBS=3.0 \
     PYTHONPATH=. <venv>/bin/python experiment/EXP-0009_pinn_teacher/run_representation_pinn.py
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from method import cases, common as C

OUT = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def spectral_purity_parity(u):
    """For odd symmetry: fraction of energy in sine (imaginary) modes."""
    c = np.fft.fft(u)
    pos = np.arange(1, len(u) // 2)
    sine = np.sum(c[pos].imag ** 2)
    cosine = np.sum(c[pos].real ** 2)
    return float(sine / (sine + cosine + 1e-30))


def spectral_purity_rotation(U, m):
    """For order-m rotation: energy fraction on angular harmonics k = q*m."""
    Cfft = np.fft.fft2(U)
    n = U.shape[0]
    ky = np.fft.fftfreq(n, d=2.0 / n) * 2 * np.pi
    KX, KY = np.meshgrid(ky, ky, indexing="ij")
    ang = np.arctan2(KY, KX)
    # angular harmonic index: project onto m sectors; aligned if cos(m*ang) ~ ±1
    aligned = np.abs(np.cos(m * ang)) > 0.7
    e = np.abs(Cfft) ** 2
    return float(e[aligned].sum() / (e.sum() + 1e-30))


def last_hidden_weights(model):
    """Weight matrix of the last HIDDEN layer (not the 1-row output layer)."""
    linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    if len(linears) < 2:
        return None
    return linears[-2].weight.detach().numpy()


def weight_pairing_density(model):
    """Mean |cos| between each weight row and its best-matching antipodal row.

    High value means parity is encoded by GLOBAL pairwise weight relations
    (a dense pattern needing all rows), not a local sparse rule.
    """
    W = last_hidden_weights(model)
    if W is None:
        return None
    Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
    S = Wn @ Wn.T
    # exclude self-correlation (diagonal = 1) by masking with a large positive value
    Sm = S.copy()
    np.fill_diagonal(Sm, 2.0)  # > any cosine, so min() ignores the diagonal
    # best antipodal partner per row: most negative cosine
    best = np.min(Sm, axis=1)
    return float(np.mean(np.abs(best)))


def main():
    source_hashes = {
        rel: sha256(os.path.join(ROOT, rel))
        for rel in ["method/cases.py", "method/common.py", "method/pipeline.py",
                    "method/pinn_teacher.py"]
    }
    rows = []
    configs = [
        ("C1_burgers", cases.burgers, "parity"),
        ("C2_poisson_disk", cases.poisson_disk, "rotation"),
        ("C3_wave", cases.wave_1d, "parity"),
        ("C5_darcy_source", cases.darcy_source_sem, "rotation"),
    ]
    for seed in [0, 1, 2]:
        for name, fn, kind in configs:
            X, Y, Xt, Yt, X2, Y2, meta = fn()
            is2d = np.asarray(X).shape[-1] == 2
            high_freq = meta["case"] == "C3_wave"

            # PINN teacher (route B), identical to the S-RM main pipeline.
            from method.pipeline import _train_pinn_teacher
            teacher, t_pred = _train_pinn_teacher(
                meta["case"], X, Y, meta, seed, high_freq)
            soft = np.asarray(t_pred(X)).reshape(-1)

            torch.manual_seed(seed + 1)
            student = C.MLP2D(32) if is2d else C.MLP1D(32)
            opt = torch.optim.Adam(student.parameters(), lr=3e-3)
            Xt_ = torch.as_tensor(np.asarray(X), dtype=torch.float32).reshape(len(X), -1)
            soft_ = torch.as_tensor(soft, dtype=torch.float32).reshape(-1, 1)
            gen = torch.Generator().manual_seed(seed + 1)
            for _ in range(250):
                idx = torch.randint(0, len(Xt_), (min(32, len(Xt_)),), generator=gen)
                loss = ((student(Xt_[idx]) - soft_[idx]) ** 2).mean()
                for p in student.parameters():
                    loss = loss + 1e-4 * p.pow(2).mean()
                opt.zero_grad(); loss.backward(); opt.step()

            rec = dict(case=name, seed=seed, symmetry=kind, teacher_mode="pinn")
            if kind == "parity":
                g = np.linspace(-1, 1, 512, endpoint=False)
                u_ref = np.sin(np.pi * g) if "burgers" in name else np.sin(np.pi * g) * np.cos(np.pi * 0.3)
                u_stu = C.predict_np(student, g)
                rec["spectral_purity_reference"] = round(spectral_purity_parity(u_ref), 4)
                rec["spectral_purity_student"] = round(spectral_purity_parity(u_stu), 4)
            else:
                m = int(meta.get("angular_order", 3))
                # 2D: evaluate the student on a polar ring and check angular
                # harmonic concentration via 1D FFT around the circle.
                ang = np.linspace(0, 2 * np.pi, 256, endpoint=False)
                r = 0.7
                ring = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
                f = C.predict_np(student, ring)
                cf = np.abs(np.fft.fft(f)) ** 2
                harm = np.arange(len(f))
                # order-m rotation: energy concentrated on harmonics k = q*m
                sel = np.mod(harm, m) == 0
                rec["spectral_purity_reference"] = None
                rec["spectral_purity_student"] = round(float(cf[sel].sum() / (cf.sum() + 1e-30)), 4)
                rec["angular_order"] = m
            rec["weight_antipodal_density"] = round(weight_pairing_density(student), 4)
            rows.append(rec)
            print(f"{name:18s} seed={seed} {kind:8s} "
                  f"spec_purity={rec['spectral_purity_student']} "
                  f"weight_antipodal={rec['weight_antipodal_density']}", flush=True)

    payload = dict(experiment="EXP-0009", teacher_mode="pinn",
                   source_hashes=source_hashes, records=rows,
                   note="Route B: genuine PINN teacher. M3 causal head-to-head is in "
                        "EXP-0009 wrm_results_pinn.json (W-RM fail vs S-RM success).")
    with open(os.path.join(OUT, "results_pinn.json"), "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {OUT}/results_pinn.json")


if __name__ == "__main__":
    main()
