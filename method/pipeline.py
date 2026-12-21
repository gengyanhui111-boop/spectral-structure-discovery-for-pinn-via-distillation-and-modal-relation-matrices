"""Full pipeline with scientifically valid, leakage-free metrics.

Metrics (all compare like with like, no length-alignment artifacts):
  1. sparsity_ratio     : spectral modes vs nodes for 99% energy (reference solution)
  2. support_ari        : does the distilled student recover the ACTIVE MODE SET?
                          (both sides are modal sets; same object, valid ARI)
  3. symmetry_residual  : functional constraint satisfaction of reconstructed student
                          (plain student vs structure-constrained student; same function object)
  4. compression_ratio  : teacher params / student params
  5. student_mse / transfer_mse : accuracy and parameter generalization

Psi-NN baseline (W-RM) and proposed (S-RM) differ ONLY in whether the discovered
structure is imposed through weight-space relations or spectral modal support.
"""
import os
import numpy as np
import torch
from method import common as C


def _train_pinn_teacher(case_name, X, Y, meta, seed, high_freq):
    """Train a physics-informed teacher; return (net, predict_callable).

    The returned predictor maps the training/held-out coordinates X to the
    solution at the snapshot time used by the regression task, so the rest of
    the pipeline (distillation, extraction, finetune) is unchanged.
    """
    from method import pinn_teacher as PT

    is2d = np.asarray(X).shape[-1] == 2
    epochs = int(os.environ.get("PINN_EPOCHS", "3000"))
    w_obs = float(os.environ.get("PINN_W_OBS", "3.0"))

    if case_name == "C1_burgers":
        net = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.Tanh(),
                                  torch.nn.Linear(64, 64), torch.nn.Tanh(),
                                  torch.nn.Linear(64, 1))
        nu = 0.01 / np.pi
        PT.fit_burgers(net, nu=nu, t_end=0.5, epochs=epochs, lr=3e-3,
                       seed=seed, obs=(X, Y), obs_t=0.5, w_obs=w_obs)
        snap_t = 0.5
    elif case_name == "C3_wave":
        net = torch.nn.Sequential(torch.nn.Linear(2, 96), torch.nn.Tanh(),
                                  torch.nn.Linear(96, 96), torch.nn.Tanh(),
                                  torch.nn.Linear(96, 1))
        PT.fit_wave(net, c=1.0, t_end=0.3, epochs=epochs, lr=3e-3,
                    seed=seed, obs=(X, Y), obs_t=0.3, w_obs=w_obs)
        snap_t = 0.3
    elif case_name == "C2_poisson_disk":
        net = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.Tanh(),
                                  torch.nn.Linear(64, 64), torch.nn.Tanh(),
                                  torch.nn.Linear(64, 1))
        PT.fit_poisson_disk(net, m=3, epochs=epochs, lr=3e-3,
                            seed=seed, obs=(X, Y), w_obs=w_obs)
        snap_t = None
    elif case_name in ("C4_darcy_sem", "C5_darcy_source"):
        net = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.Tanh(),
                                  torch.nn.Linear(64, 64), torch.nn.Tanh(),
                                  torch.nn.Linear(64, 1))
        forcing = None
        if case_name == "C5_darcy_source":
            from method.cases import _gaussian_source_gradphi
            forcing = _gaussian_source_gradphi()
        PT.fit_darcy_pressure(net, forcing_fn=forcing, t=0.4,
                              epochs=epochs, lr=3e-3, seed=seed,
                              obs=(X, Y), w_obs=w_obs)
        snap_t = None
    else:
        raise ValueError(f"no PINN teacher for {case_name}")

    def predict(xy):
        arr = np.asarray(xy)
        if snap_t is not None:
            q = np.column_stack([arr.reshape(len(arr), -1)[:, 0],
                                 np.full(len(arr), snap_t)])
        else:
            q = arr.reshape(len(arr), -1)
        return C.predict_np(net, q)

    return net, predict


def _support_from_spectrum(pred, case_meta):
    """Extract active/inactive modal support from a 1D prediction."""
    c = np.fft.fft(pred)
    pos = np.arange(1, len(pred) // 2)
    mag = np.abs(c[pos])
    return C.hac_labels(mag, k=2), mag, pos


def _sym_residual(model, X, kind, angular_order=4):
    """Functional symmetry residual on the same function object."""
    g = np.linspace(-1, 1, 512, endpoint=False)
    if kind == "odd":
        f = C.predict_np(model, g)
        return float(np.linalg.norm(f + f[::-1]) / (np.linalg.norm(f) + 1e-12))
    if kind == "rot4":
        ang = np.linspace(0, 2 * np.pi, 256, endpoint=False)
        r = 0.7
        XY = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
        f0 = C.predict_np(model, XY)
        th = 2 * np.pi / angular_order
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        fs = []
        P = XY
        for _ in range(angular_order - 1):
            P = P @ R.T
            fs.append(C.predict_np(model, P))
        dev = np.mean([np.linalg.norm(f0 - fk) / (np.linalg.norm(f0) + 1e-12) for fk in fs])
        return float(dev)
    return float("nan")


def run_case(case_fn, seed=0, verbose=True):
    X, Y, Xt, Yt, X2, Y2, meta = case_fn()
    Xa = np.asarray(X)
    is2d = Xa.shape[-1] == 2
    structure = meta["structure"]
    sym_kind = {"parity": "odd", "parity_conservation": "odd",
                "angular_order": "rot4", "rot2": "rot4"}.get(structure)

    # ---- Step 1: teacher (identical for both methods) ----
    # Higher-frequency cases need more capacity/training to avoid teacher underfit.
    high_freq = meta["case"] == "C3_wave"
    teacher_mode = os.environ.get("TEACHER_MODE", "supervised")
    teacher_sym = None
    if teacher_mode == "pinn":
        teacher, teacher_predict = _train_pinn_teacher(
            meta["case"], X, Y, meta, seed, high_freq)
        # PINN teacher may take (x,t); use its snapshot predictor everywhere.
        t_pred = teacher_predict
    else:
        torch.manual_seed(seed)
        teacher = C.MLP2D(width=64) if is2d else C.MLP1D(width=96 if high_freq else 64)
        C.fit(teacher, X, Y, epochs=(1200 if high_freq else 500), lr=3e-3,
              batch=48 if high_freq else 32, seed=seed)
        t_pred = lambda z: C.predict_np(teacher, z)

    # ---- Step 2: distillation (identical budget) ----
    torch.manual_seed(seed + 1)
    s_w = C.MLP2D(width=32) if is2d else C.MLP1D(width=32)
    torch.manual_seed(seed + 1)
    s_s = C.MLP2D(width=32) if is2d else C.MLP1D(width=32)
    if teacher_mode == "pinn":
        # PINN teacher forward needs (x,t); distill against its snapshot outputs.
        soft = np.asarray(t_pred(X)).reshape(-1)
        for student in (s_w, s_s):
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
    else:
        C.distill(teacher, s_w, X, epochs=250, seed=seed + 1)
        torch.manual_seed(seed + 1)
        C.distill(teacher, s_s, X, epochs=250, seed=seed + 1)

    # Ablation control: SAME width, SAME epochs, but trained directly on the
    # true labels (no distillation). This isolates the effect of distillation
    # itself from student capacity and training budget.
    torch.manual_seed(seed + 1)
    s_direct = C.MLP2D(width=32) if is2d else C.MLP1D(width=32)
    C.fit(s_direct, X, Y, epochs=250, lr=3e-3, seed=seed + 1)

    # ---- Step 3: structure extraction ----
    # Support recovery (S-RM): student output spectrum vs reference active modes.
    # Both sides are modal sets -> valid ARI, no length alignment.
    support_ari = float("nan")
    direct_support_ari = None
    ref_mag = np.asarray(meta["energy"])
    g = np.linspace(-1, 1, 256, endpoint=False)
    if not is2d:
        pred = C.predict_np(s_s, g)
        s_labels, s_mag, pos = _support_from_spectrum(pred, meta)
        if len(ref_mag) == len(s_mag):
            ref_labels = C.hac_labels(ref_mag, k=2)
            support_ari = C.adjusted_rand_score(ref_labels, s_labels)
        w = C.last_layer_weights(s_w)
        w_feat = np.abs(w).ravel()
        w_support = C.hac_labels(w_feat, k=2)  # reported qualitatively only
    else:
        w_support = None

    # ---- Ablation A: is distillation necessary for structure extraction? ----
    # Fair control: `s_direct` has the SAME width and training budget as the
    # distilled student `s_s`, but is trained on true labels. Any difference
    # is therefore attributable to distillation itself, not to capacity.
    teacher_sym_res = None
    student_sym_res = None
    direct_sym_res = None
    distill_sym_gain = None
    if sym_kind:
        ao = int(meta.get("angular_order", 4))
        if teacher_mode == "pinn":
            # PINN teacher: symmetry residual of its snapshot predictor on the probe grid.
            if sym_kind == "odd":
                pg = np.linspace(-1, 1, 512, endpoint=False)
                fp = np.asarray(t_pred(pg)).reshape(-1)
                teacher_sym_res = round(float(np.linalg.norm(fp + fp[::-1]) /
                                              (np.linalg.norm(fp) + 1e-12)), 5)
            else:
                teacher_sym_res = None
        else:
            teacher_sym_res = round(_sym_residual(teacher, X, sym_kind, ao), 5)
        student_sym_res = round(_sym_residual(s_s, X, sym_kind, ao), 5)
        direct_sym_res = round(_sym_residual(s_direct, X, sym_kind, ao), 5)
        distill_sym_gain = round(100 * (1 - student_sym_res / (direct_sym_res + 1e-12)), 1)
    if not is2d:
        dpred = C.predict_np(s_direct, g)
        d_labels, d_mag, _ = _support_from_spectrum(dpred, meta)
        if len(ref_mag) == len(d_mag):
            ref_labels = C.hac_labels(ref_mag, k=2)
            direct_support_ari = round(float(C.adjusted_rand_score(ref_labels, d_labels)), 4)

    # ---- Step 4: reconstruction: impose discovered structure as hard constraint ----
    torch.manual_seed(seed + 2)
    parity = "odd" if sym_kind == "odd" else None
    if is2d:
        stu_plain = C.MLP2D(width=20)
        angular_order = int(meta.get("angular_order", 4))
        stu_struct = C.MLP2D(width=20, sym="rot" if sym_kind == "rot4" else None,
                             angular_order=angular_order)
    else:
        stu_plain = C.MLP1D(width=20)
        stu_struct = C.MLP1D(width=20, parity=parity)

    # ---- Step 5: finetune (identical budget) ----
    C.fit(stu_plain, X, Y, epochs=300, lr=3e-3, seed=seed + 2)
    C.fit(stu_struct, X, Y, epochs=300, lr=3e-3, seed=seed + 2)

    # ---- Evaluation ----
    res = dict(
        case=meta["case"], seed=seed, structure=structure,
        teacher_mse=round(float(np.mean((np.asarray(t_pred(Xt)).reshape(-1) - np.asarray(Yt).ravel()) ** 2)), 8),
        train_mse=round(float(np.mean((np.asarray(t_pred(X)).reshape(-1) - np.asarray(Y).ravel()) ** 2)), 8),
        sparsity_ratio=round(C.energy_sparsity(meta["energy"]), 2),
        node_count=int(meta["node_count"]),
        support_ari=round(float(support_ari), 4) if np.isfinite(support_ari) else None,
        direct_support_ari=direct_support_ari,
        teacher_sym_residual=teacher_sym_res,
        direct_sym_residual=direct_sym_res,
        distilled_sym_residual=student_sym_res,
        distill_sym_gain_pct=distill_sym_gain,
        sym_residual_plain=round(_sym_residual(stu_plain, X, sym_kind,
                                              int(meta.get("angular_order", 4))), 5) if sym_kind else None,
        sym_residual_struct=round(_sym_residual(stu_struct, X, sym_kind,
                                               int(meta.get("angular_order", 4))), 5) if sym_kind else None,
        plain_student_mse=round(C.mse(stu_plain, Xt, Yt), 8),
        struct_student_mse=round(C.mse(stu_struct, Xt, Yt), 8),
        plain_transfer_mse=round(C.mse(stu_plain, X2, Y2), 8),
        struct_transfer_mse=round(C.mse(stu_struct, X2, Y2), 8),
        teacher_params=C.n_params(teacher),
        plain_params=C.n_params(stu_plain),
        struct_params=C.n_params(stu_struct),
    )
    res["compression_ratio"] = round(res["teacher_params"] / res["struct_params"], 2)
    if verbose:
        print(res)
    return res
