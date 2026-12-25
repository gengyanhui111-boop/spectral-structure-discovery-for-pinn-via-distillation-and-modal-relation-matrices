"""Regenerate main-text field maps from the EXP-0011 teacher-free protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
OBJECT_ROOT = HERE.parents[1]
if str(OBJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(OBJECT_ROOT))

from method import cases, common as C  # noqa: E402


FIGURES = OBJECT_ROOT / "paper" / "figures"
SOURCE = OBJECT_ROOT / "paper" / "source_data" / "v7"
RAW = json.loads((HERE / "teacher_free_main.json").read_text(encoding="utf-8"))
SEED = 0
BLUE = "#0072B2"
PLAIN = "#8C8C8C"
INK = "#1A1A1A"


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def raw_record(case: str) -> dict:
    return next(
        record
        for record in RAW["records"]
        if record.get("case") == case and record.get("seed") == SEED
    )


def build_models(case_name: str):
    X, Y, Xt, Yt, X2, Y2, meta = cases.CASES[case_name]()
    is_2d = np.asarray(X).reshape(len(X), -1).shape[1] == 2
    torch.manual_seed(SEED + 1)
    front = C.MLP2D(width=20) if is_2d else C.MLP1D(width=20)
    C.fit(front, X, Y, epochs=250, lr=3e-3, batch=32, seed=SEED + 1)

    torch.manual_seed(SEED + 2)
    plain = C.MLP2D(width=20) if is_2d else C.MLP1D(width=20)
    if is_2d:
        angular_order = int(meta["angular_order"])
        structured = C.MLP2D(
            width=20, sym="rot", angular_order=angular_order
        )
    else:
        structured = C.MLP1D(width=20, parity="odd")
    C.fit(plain, X, Y, epochs=300, lr=3e-3, batch=32, seed=SEED + 2)
    C.fit(
        structured, X, Y, epochs=300, lr=3e-3, batch=32, seed=SEED + 2
    )
    return {
        "X": X,
        "Y": Y,
        "Xt": Xt,
        "Yt": Yt,
        "X2": X2,
        "Y2": Y2,
        "meta": meta,
        "front": front,
        "plain": plain,
        "structured": structured,
        "is_2d": is_2d,
    }


def truth_1d(case_name: str):
    x = np.linspace(-1, 1, 600, endpoint=False)
    if case_name == "C1":
        xu, u = cases._burgers_solution(0.01 / np.pi, 512, 0.5, 250)
        truth = np.interp(
            x,
            np.concatenate([xu, [xu[0] + 2]]),
            np.concatenate([u, [u[0]]]),
            period=2,
        )
        tgrid = np.linspace(0, 0.5, 80)
        ut = np.sin(np.pi * xu)
        k = np.fft.fftfreq(len(xu), d=2.0 / len(xu)) * 2 * np.pi
        dt = 0.5 / 250
        surface = np.zeros((len(tgrid), len(x)), dtype=np.float32)
        save_idx = np.linspace(0, 250, len(tgrid)).astype(int)
        out_index = 0
        nu = 0.01 / np.pi
        for step in range(251):
            if step in save_idx:
                surface[out_index] = np.interp(
                    x,
                    np.concatenate([xu, [xu[0] + 2]]),
                    np.concatenate([ut, [ut[0]]]),
                    period=2,
                )
                out_index += 1
            if step == 250:
                break
            uh = np.fft.fft(ut) * np.exp(-nu * k**2 * dt)
            ut = np.real(np.fft.ifft(uh))
            adv = lambda values: -values * np.fft.ifft(
                1j * k * np.fft.fft(values)
            ).real
            u1 = ut + 0.5 * dt * adv(ut)
            ut = ut + dt * adv(u1)
    else:
        truth = np.sin(np.pi * x) * np.cos(np.pi * 0.3)
        tgrid = np.linspace(0, 1.0, 80)
        XT, TT = np.meshgrid(x, tgrid, indexing="ij")
        surface = (np.sin(np.pi * XT) * np.cos(np.pi * TT)).T
    return x, truth, surface, np.array([x[0], x[-1], tgrid[0], tgrid[-1]])


def save_field(case_name: str, result: dict) -> None:
    meta = result["meta"]
    if not result["is_2d"]:
        x, truth, surface, extent = truth_1d(case_name)
        plain = C.predict_np(result["plain"], x)
        structured = C.predict_np(result["structured"], x)
        np.savez_compressed(
            SOURCE / f"fields_{case_name}.npz",
            dim=1,
            x=x,
            truth=truth,
            xt=surface,
            xt_extent=extent,
            plain=plain,
            struct=structured,
        )
        return

    n = 180
    g = np.linspace(-1, 1, n)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    points = np.column_stack([GX.ravel(), GY.ravel()])
    plain = C.predict_np(result["plain"], points).reshape(n, n)
    structured = C.predict_np(
        result["structured"], points
    ).reshape(n, n)
    if meta["case"] == "C2_poisson_disk":
        radius = np.hypot(GX, GY)
        theta = np.arctan2(GY, GX)
        order = int(meta["angular_order"])
        truth = np.where(
            radius <= 1.0, radius**order * np.cos(order * theta), np.nan
        )
        mask = radius <= 0.95
    else:
        from method.sem.solver import DarcySEM2D
        from scipy.interpolate import RegularGridInterpolator

        solver = DarcySEM2D(
            N=7,
            n_elem_x=2,
            n_elem_y=2,
            domain_x=(0, 1),
            domain_y=(0, 1),
            alpha=1.0,
        )
        simulation = solver.run(dt=0.1, T_final=0.8, method="direct")
        xg = solver._phys_x_Nm1()
        yg = solver._phys_y_Nm1()
        time_index = int(np.argmin(np.abs(simulation["t"] - 0.4)))
        pressure = simulation["p"][time_index].reshape(len(xg), len(yg))
        interpolator = RegularGridInterpolator(
            (2 * xg - 1, 2 * yg - 1),
            pressure,
            bounds_error=False,
            fill_value=None,
        )
        truth = interpolator(points).reshape(n, n)
        mask = np.ones((n, n), dtype=bool)
    np.savez_compressed(
        SOURCE / f"fields_{case_name}.npz",
        dim=2,
        x=g,
        y=g,
        truth=truth,
        mask=mask,
        plain=plain,
        struct=structured,
    )


def plot_case(case_name: str) -> None:
    data = np.load(SOURCE / f"fields_{case_name}.npz")
    fig = plt.figure(figsize=(7.1, 2.35 if case_name in ("C1", "C3") else 2.15))
    axes = fig.subplots(1, 4)
    if data["dim"] == 1:
        x = data["x"]
        truth = data["truth"]
        plain = data["plain"]
        structured = data["struct"]
        time_value = 0.5 if case_name == "C1" else 0.3
        image = axes[0].imshow(
            data["xt"],
            origin="lower",
            extent=data["xt_extent"],
            aspect="auto",
            cmap="turbo",
        )
        axes[0].axhline(time_value, color="white", linewidth=0.8, linestyle="--")
        axes[0].set_ylabel("$t$")
        fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.03)
        axes[1].plot(x, truth, color=INK, label="Reference")
        axes[1].plot(x, plain, color=PLAIN, label="Plain")
        axes[2].plot(x, truth, color=INK, label="Reference")
        axes[2].plot(x, structured, color=BLUE, label="Structured")
        error = np.abs(structured - truth)
        axes[3].plot(x, error, color=BLUE)
        axes[3].fill_between(x, 0, error, color=BLUE, alpha=0.15)
        axes[1].legend(frameon=False, fontsize=6)
        axes[2].legend(frameon=False, fontsize=6)
        axes[3].set_ylabel("Absolute error")
    else:
        x, y = data["x"], data["y"]
        truth = data["truth"]
        mask = data["mask"]
        plain = data["plain"]
        structured = data["struct"]
        low = np.nanmin(truth[mask])
        high = np.nanmax(truth[mask])
        values = [
            (truth, low, high),
            (plain, low, high),
            (structured, low, high),
        ]
        error = np.abs(structured - truth)
        values.append((error, 0.0, max(np.nanmax(error[mask]), 1e-8)))
        for index, (field, vmin, vmax) in enumerate(values):
            masked = np.ma.masked_where(~mask, field)
            image = axes[index].imshow(
                masked,
                origin="lower",
                extent=[x[0], x[-1], y[0], y[-1]],
                aspect="equal",
                cmap="magma" if index == 3 else "turbo",
                vmin=vmin,
                vmax=vmax,
                interpolation="bilinear",
            )
            fig.colorbar(image, ax=axes[index], fraction=0.046, pad=0.03)
    titles = ["Reference", "Plain", "Structured", "Absolute error"]
    for index, (axis, title) in enumerate(zip(axes, titles)):
        axis.set_title(title, fontsize=7)
        axis.text(
            -0.16,
            1.10,
            "abcd"[index],
            transform=axis.transAxes,
            fontsize=8,
            fontweight="bold",
            color=INK,
        )
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"v7_fields_{case_name}.pdf", bbox_inches="tight")
    fig.savefig(
        FIGURES / f"v7_fields_{case_name}.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def main() -> None:
    configure_matplotlib()
    SOURCE.mkdir(parents=True, exist_ok=True)
    for case_name in ("C1", "C2", "C3", "C4"):
        result = build_models(case_name)
        record = raw_record(case_name)
        plain_mse = C.mse(result["plain"], result["Xt"], result["Yt"])
        struct_mse = C.mse(
            result["structured"], result["Xt"], result["Yt"]
        )
        if abs(plain_mse - record["plain"]["heldout_mse"]) > 1e-10:
            raise RuntimeError(f"{case_name} plain MSE mismatch")
        if abs(struct_mse - record["srm"]["heldout_mse"]) > 1e-10:
            raise RuntimeError(f"{case_name} structured MSE mismatch")
        save_field(case_name, result)
        plot_case(case_name)
        print(
            f"{case_name}: mse {plain_mse:.8f} -> {struct_mse:.8f}",
            flush=True,
        )
    print("V7_FIELD_MAPS_OK", flush=True)


if __name__ == "__main__":
    main()
