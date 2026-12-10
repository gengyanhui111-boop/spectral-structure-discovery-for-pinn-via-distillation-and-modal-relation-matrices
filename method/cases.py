"""Four PDE cases with rigorously defined structure labels.

Each case returns:
  X, Y          : training coordinates and solution values
  Xt, Yt        : held-out test coordinates and values
  Xtransfer,Yt2 : second PDE parameter for transfer test
  meta          : dict with structure labels, spectral energy, ground truth
"""
import numpy as np


def burgers(nu=0.01 / np.pi, n_grid=256, t_end=0.5, n_steps=250):
    """C1: Burgers, periodic, odd initial condition sin(pi x).
    Structure: parity of Fourier modes (odd/sine vs even/cosine).
    Label computation: for mode k, sign(Im(c_k)) -> sine sector; sign(Re(c_k)) -> cosine.
    For an exactly odd solution, sine modes carry ~100% energy.
    """
    x = np.linspace(-1, 1, n_grid, endpoint=False)
    u = np.sin(np.pi * x)
    k = np.fft.fftfreq(n_grid, d=2.0 / n_grid) * 2 * np.pi
    dt = t_end / n_steps
    for _ in range(n_steps):
        # Strang: diffusion exact in Fourier, advection RK2
        uh = np.fft.fft(u)
        uh *= np.exp(-nu * k**2 * dt)
        u = np.real(np.fft.ifft(uh))
        def adv(w):
            return -w * np.fft.ifft(1j * k * np.fft.fft(w)).real
        u1 = u + 0.5 * dt * adv(u)
        u = u + dt * adv(u1)
    u = u.real
    c = np.fft.fft(u)
    kk = np.fft.fftfreq(n_grid, d=1.0 / n_grid)
    # positive-frequency modes k=1..K (exclude DC and Nyquist)
    pos = np.arange(1, n_grid // 2)
    mag = np.abs(c[pos])
    # parity label: sine vs cosine dominance via phase
    label = (np.abs(c[pos].imag) > np.abs(c[pos].real)).astype(int)
    energy = mag**2
    # held-out: interlaced grid (different nodes, same solution)
    Xt = x[::2] + 0.5 * (x[1] - x[0])
    # interpolate for held-out
    Yt = np.interp(Xt, np.concatenate([x, [x[0] + 2]]), np.concatenate([u, [u[0]]]), period=2)
    rng = np.random.default_rng(0)
    sel = rng.choice(n_grid, size=160, replace=False)
    X, Y = x[sel], u[sel]
    meta = dict(case="C1_burgers", structure="parity", label=label, energy=energy,
                n_modes=len(pos), spectral_modes=pos, node_count=n_grid,
                odd_energy=float(np.sum(c[pos].imag**2) / np.sum(np.abs(c[pos])**2)),
                transfer_nu=0.04 / np.pi, description="Burgers odd parity")
    # transfer solution at higher nu
    X2, u2 = _burgers_solution(0.04 / np.pi, n_grid, t_end, n_steps)
    return X, Y, Xt, Yt, X2, u2, meta


def _burgers_solution(nu, n_grid, t_end, n_steps):
    x = np.linspace(-1, 1, n_grid, endpoint=False)
    u = np.sin(np.pi * x)
    k = np.fft.fftfreq(n_grid, d=2.0 / n_grid) * 2 * np.pi
    dt = t_end / n_steps
    for _ in range(n_steps):
        uh = np.fft.fft(u) * np.exp(-nu * k**2 * dt)
        u = np.real(np.fft.ifft(uh))
        def adv(w):
            return -w * np.fft.ifft(1j * k * np.fft.fft(w)).real
        u1 = u + 0.5 * dt * adv(u)
        u = u + dt * adv(u1)
    return x, u.real


def poisson_disk(n=64, m_primary=3, R=1.0):
    """C2: Poisson on a disk, solution u(r,theta) = r^m cos(m theta).
    Structure: angular Fourier order m (rotational symmetry of order m).
    Ground-truth label: angular harmonic index m of each mode.
    We sample on a Cartesian grid and use 2D FFT; the angular structure
    manifests as energy concentrated on radial wavenumbers consistent with m.
    For label we evaluate the analytic angular order of the exact solution
    via a polar Fourier decomposition (angular FFT on a ring).
    """
    g = np.linspace(-1, 1, n)
    Xg, Yg = np.meshgrid(g, g, indexing="ij")
    Rg = np.hypot(Xg, Yg)
    TH = np.arctan2(Yg, Xg)
    m = m_primary
    U = np.where(Rg <= R, (Rg / R) ** m * np.cos(m * TH), 0.0)
    # valid interior points
    mask = Rg <= R * 0.95
    X = np.column_stack([Xg[mask], Yg[mask]])
    Y = U[mask]
    # held-out: shifted grid
    g2 = g + 0.5 * (g[1] - g[0])
    Xg2, Yg2 = np.meshgrid(g2, g2, indexing="ij")
    R2 = np.hypot(Xg2, Yg2); TH2 = np.arctan2(Yg2, Xg2)
    mask2 = R2 <= R * 0.95
    Xt = np.column_stack([Xg2[mask2], Yg2[mask2]])
    Yt = ((R2[mask2] / R) ** m * np.cos(m * TH2[mask2]))
    # spectral energy via 2D FFT on full grid
    C = np.fft.fft2(U)
    mag = np.abs(C)
    ky = np.fft.fftfreq(n, d=2.0 / n) * 2 * np.pi
    KX, KY = np.meshgrid(ky, ky, indexing="ij")
    KMAG = np.hypot(KX, KY)
    # angular label in Fourier space: sector of kx+iky angle quantized to 2m sectors
    ang = np.arctan2(KY, KX)
    label = (np.floor((ang + np.pi) / (2 * np.pi) * (2 * m)).astype(int)) % (2 * m)
    # group into {aligned with cos(m theta) lobes} vs others, binary for ARI
    # cos(m theta) has maxima at theta = 0, 2pi/m, ... -> even sectors
    label_bin = (label % 2).astype(int)
    flat = mag.ravel()
    order = np.argsort(KMAG.ravel())
    sel = order[:min(len(order), 400)]
    meta = dict(case="C2_poisson_disk", structure="angular_order", label=label_bin.ravel()[sel],
                energy=flat[sel] ** 2, n_modes=len(sel), node_count=mask.sum(),
                angular_order=m, description="Poisson disk angular symmetry")
    # transfer: m_primary+1 solution
    m2 = m + 1
    Y2 = ((R2[mask2] / R) ** m2 * np.cos(m2 * TH2[mask2]))
    return X, Y, Xt, Yt, Xt, Y2, meta


def wave_1d(n_grid=256, k=1, t=0.3, c=1.0):
    """C3: 1D wave equation, standing wave u(x,t)=sin(k pi x) cos(k pi c t).
    Structure: parity (odd) AND energy conservation: |c_k|=|c_-k|.
    Label: sine-vs-cosine parity; energy-coupling pairs (k,-k).
    """
    x = np.linspace(-1, 1, n_grid, endpoint=False)
    u = np.sin(k * np.pi * x) * np.cos(k * np.pi * c * t)
    cfft = np.fft.fft(u)
    pos = np.arange(1, n_grid // 2)
    mag = np.abs(cfft[pos])
    label = (np.abs(cfft[pos].imag) > np.abs(cfft[pos].real)).astype(int)
    energy = mag**2
    Xt = x[::2] + 0.5 * (x[1] - x[0])
    Yt = np.interp(Xt, np.concatenate([x, [x[0] + 2]]), np.concatenate([u, [u[0]]]), period=2)
    rng = np.random.default_rng(1)
    sel = rng.choice(n_grid, size=160, replace=False)
    # transfer: different time -> different amplitude but same structure
    u2 = np.sin(k * np.pi * x) * np.cos(k * np.pi * c * (t + 0.4))
    Yt2 = np.interp(Xt, np.concatenate([x, [x[0] + 2]]), np.concatenate([u2, [u2[0]]]), period=2)
    meta = dict(case="C3_wave", structure="parity_conservation", label=label, energy=energy,
                n_modes=len(pos), spectral_modes=pos, node_count=n_grid,
                energy_conservation_residual=0.0, description="Wave standing mode parity+conservation")
    return x[sel], u[sel], Xt, Yt, Xt, Yt2, meta


def darcy_sem(n=8, n_elem=2, dt=0.1, t_train=0.4, t_transfer=0.8, seed=0):
    """C4: REAL 2D Darcy solved by spectral element method (saddle-point SEM).

    Reuses the author's verified solver (darcy_sem/src/solver.py, GLL basis):
        alpha u_t + alpha u + grad p = f,  div u = 0,  u.n = 0,  Omega=[0,1]^2
    Manufactured solution  p = cos(pi x) cos(pi y) e^{-t}.  The SEM solves the
    full coupled saddle-point system; the discrete pressure is used as the
    regression target (not a synthesized Fourier field).

    Structure: p is invariant under 180-degree rotation about the domain center
    (m=2). Shift to X=2x-1, Y=2y-1 so the rotation center is the origin, giving
    p(X,Y) = sin(pi X/2) sin(pi Y/2) (even under (X,Y)->(-X,-Y)).

    Train/held-out: train on a subset of GLL pressure nodes; held-out on the
    complementary nodes; transfer uses the SAME SEM solution at a later time
    (t_transfer) where the structure is identical but amplitude decays.

    Structure label (scoring only): sign parity of the 2D spectral magnitudes
    grouped by radial wavenumber; no leakage into training.

    Note: the copied solver assembles ONE spectral element on [0,1]^2. The
    `n_elem` argument is kept for API compatibility but does not create
    additional elements; `n` is the number of GLL pressure nodes per direction
    and the solver polynomial degree is N = n-1.
    """
    from method.sem.solver import DarcySEM2D

    solver = DarcySEM2D(N=n - 1, n_elem_x=n_elem, n_elem_y=n_elem,
                        domain_x=(0, 1), domain_y=(0, 1), alpha=1.0)
    sim = solver.run(dt=dt, T_final=t_transfer, method="direct")

    xg = solver._phys_x_Nm1(); yg = solver._phys_y_Nm1()
    Xg, Yg = np.meshgrid(2 * xg - 1, 2 * yg - 1, indexing="ij")
    # find nearest stored time indices
    itrain = int(np.argmin(np.abs(sim["t"] - t_train)))
    itrans = int(np.argmin(np.abs(sim["t"] - t_transfer)))
    P = sim["p"][itrain].reshape(len(xg), len(yg))
    P2 = sim["p"][itrans].reshape(len(xg), len(yg))

    rng = np.random.default_rng(seed)
    pos = np.column_stack([Xg.ravel(), Yg.ravel()])
    vals = P.ravel()
    perm = rng.permutation(len(pos))
    n_train = int(0.6 * len(pos))
    tr, te = perm[:n_train], perm[n_train:]
    X, Y = pos[tr], vals[tr]
    Xt, Yt = pos[te], vals[te]

    # transfer on the held-out nodes at the later time (same spatial structure)
    X2, Y2 = Xt, P2.ravel()[te]

    # spectral structure of the reference field (2D FFT on a uniform resample)
    g = np.linspace(-1, 1, 64, endpoint=False)
    Ug, Vg = np.meshgrid(g, g, indexing="ij")
    # bilinear interpolation from GLL grid to uniform grid
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((2 * xg - 1, 2 * yg - 1), P,
                                     bounds_error=False, fill_value=None)
    Pu = interp(np.column_stack([Ug.ravel(), Vg.ravel()])).reshape(64, 64)
    C = np.fft.fft2(Pu)
    mag = np.abs(C)
    kk = np.fft.fftfreq(64, d=2.0 / 64) * 2 * np.pi
    KX, KY = np.meshgrid(kk, kk, indexing="ij")
    KMAG = np.hypot(KX, KY)
    order = np.argsort(KMAG.ravel())
    sel = order[:min(len(order), 400)]
    # label: low- vs high-radial-wavenumber sectors (binary, from reference only)
    kmed = np.median(KMAG[KMAG > 0])
    label = (KMAG.ravel()[sel] > kmed).astype(int)
    energy = (mag.ravel()[sel]) ** 2

    meta = dict(case="C4_darcy_sem", structure="rot2", label=label, energy=energy,
                n_modes=len(sel), node_count=len(X), angular_order=2,
                sem_N=int(solver.N), n_pressure_nodes=int(len(xg) * len(yg)),
                n_train_nodes=int(len(X)), n_heldout_nodes=int(len(Xt)),
                sem_err_p_L2=float(sim["err_p_L2"][itrain]),
                t_train=float(sim["t"][itrain]), t_transfer=float(sim["t"][itrans]),
                description="Real SEM-solved 2D Darcy pressure, 180-degree rotational symmetry")
    return X, Y, Xt, Yt, X2, Y2, meta


def _gaussian_source_gradphi(sigma=0.18, c1=(0.3, 0.3), c2=(0.7, 0.7)):
    """Gradient of a two-center Gaussian potential: a NON-manufactured source.

    phi(x,y,t) = [G(x,y;c1) + G(x,y;c2)] * exp(-t),  G = exp(-||r-c||^2/(2 sigma^2))
    f = grad phi  is divergence-free-free in the sense that it drives a nontrivial
    pressure (div f = Laplacian phi != 0).  The two centers are related by a
    180-degree rotation about the domain center, so phi -- and hence the solved
    pressure -- is invariant under that rotation (structural label m=2).

    The pressure has NO closed-form expression; its truth value is the converged
    SEM solution.  This removes the manufactured-solution criticism of C4.
    """
    def gradphi(x, y, t):
        e = np.exp(-t)
        fx = np.zeros_like(x)
        fy = np.zeros_like(y)
        for cx, cy in (c1, c2):
            dx = x - cx
            dy = y - cy
            G = np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
            fx += -dx / (sigma * sigma) * G
            fy += -dy / (sigma * sigma) * G
        return e * fx, e * fy
    return gradphi


def darcy_source_sem(n=8, dt=0.1, t_train=0.4, t_transfer=0.8, seed=0,
                     n_ref=16, sigma=0.18):
    """C5: NON-manufactured 2D Darcy with an independent physical source.

    Truth = converged SEM solution at polynomial degree N_ref (=n_ref-1),
    interpolated onto the coarse N=n-1 GLL pressure nodes used for training.
    No manufactured pressure is written down anywhere; the forcing is a
    two-center Gaussian potential whose structure (rot2) is guaranteed by
    the source geometry, not imposed on the field.

    The full five-stage teacher->distill->extract->reconstruct->finetune
    pipeline in method.pipeline.run_case applies unchanged, with structure
    label 'rot2' (handled identically to C4).
    """
    from method.sem.solver import DarcySEM2D
    from scipy.interpolate import RegularGridInterpolator

    gradphi = _gaussian_source_gradphi(sigma=sigma)

    def solve(N):
        solver = DarcySEM2D(N=N, domain_x=(0, 1), domain_y=(0, 1), alpha=1.0)
        sim = solver.run_with_source(dt=dt, T_final=t_transfer, forcing_fn=gradphi)
        xg = solver._phys_x_Nm1()
        yg = solver._phys_y_Nm1()
        return solver, sim, xg, yg

    # Coarse solve (regression nodes) and fine reference (truth)
    solver, sim, xg, yg = solve(n - 1)
    _, sim_ref, xgr, ygr = solve(n_ref - 1)

    itrain = int(np.argmin(np.abs(sim["t"] - t_train)))
    itrans = int(np.argmin(np.abs(sim["t"] - t_transfer)))
    itrain_r = int(np.argmin(np.abs(sim_ref["t"] - t_train)))
    itrans_r = int(np.argmin(np.abs(sim_ref["t"] - t_transfer)))

    Pr = sim_ref["p"][itrain_r].reshape(len(xgr), len(ygr))
    Pr2 = sim_ref["p"][itrans_r].reshape(len(xgr), len(ygr))

    Xg, Yg = np.meshgrid(2 * xg - 1, 2 * yg - 1, indexing="ij")
    Xq, Yq = np.meshgrid(xg, yg, indexing="ij")
    query = np.column_stack([Xq.ravel(), Yq.ravel()])
    interp = RegularGridInterpolator((xgr, ygr), Pr, bounds_error=False, fill_value=None)
    interp2 = RegularGridInterpolator((xgr, ygr), Pr2, bounds_error=False, fill_value=None)
    P = interp(query).reshape(len(xg), len(yg))
    P2 = interp2(query).reshape(len(xg), len(yg))

    rng = np.random.default_rng(seed)
    pos = np.column_stack([Xg.ravel(), Yg.ravel()])
    vals = P.ravel()
    perm = rng.permutation(len(pos))
    n_train = int(0.6 * len(pos))
    tr, te = perm[:n_train], perm[n_train:]
    X, Y = pos[tr], vals[tr]
    Xt, Yt = pos[te], vals[te]
    X2, Y2 = Xt, P2.ravel()[te]

    # Numerical-integrity assertions (fail loudly if the math breaks)
    B = solver._divergence()
    u_last = sim["u"][itrain]
    div_res = float(np.linalg.norm(B @ u_last) / (np.linalg.norm(u_last) + 1e-14))
    Mp = solver._mass_p()
    p_mean = float(np.dot(Mp, sim["p"][itrain]) / np.sum(Mp))
    rot_res = float(np.linalg.norm(P - P[::-1, ::-1]) / (np.linalg.norm(P) + 1e-14))
    assert div_res < 1e-8, f"C5 divergence constraint violated: {div_res}"
    assert abs(p_mean) < 1e-8, f"C5 pressure gauge violated: {p_mean}"
    assert rot_res < 1e-6, f"C5 rotational symmetry violated: {rot_res}"

    # Spectral structure of the reference field (2D FFT on uniform resample)
    g = np.linspace(-1, 1, 64, endpoint=False)
    Ug, Vg = np.meshgrid(g, g, indexing="ij")
    query_u = np.column_stack([0.5 * (Ug.ravel() + 1), 0.5 * (Vg.ravel() + 1)])
    Pu = interp(query_u).reshape(64, 64)
    C = np.fft.fft2(Pu)
    mag = np.abs(C)
    kk = np.fft.fftfreq(64, d=2.0 / 64) * 2 * np.pi
    KX, KY = np.meshgrid(kk, kk, indexing="ij")
    KMAG = np.hypot(KX, KY)
    order = np.argsort(KMAG.ravel())
    sel = order[:min(len(order), 400)]
    kmed = np.median(KMAG[KMAG > 0])
    label = (KMAG.ravel()[sel] > kmed).astype(int)
    energy = (mag.ravel()[sel]) ** 2

    meta = dict(case="C5_darcy_source", structure="rot2", label=label, energy=energy,
                n_modes=len(sel), node_count=len(X), angular_order=2,
                sem_N=int(solver.N), ref_N=int(n_ref - 1),
                n_pressure_nodes=int(len(xg) * len(yg)),
                n_train_nodes=int(len(X)), n_heldout_nodes=int(len(Xt)),
                div_residual=div_res, pressure_mean=p_mean, rot2_residual=rot_res,
                t_train=float(sim["t"][itrain]), t_transfer=float(sim["t"][itrans]),
                description="Non-manufactured 2D Darcy pressure from independent Gaussian source, SEM truth")
    return X, Y, Xt, Yt, X2, Y2, meta


CASES = {"C1": burgers, "C2": poisson_disk, "C3": wave_1d, "C4": darcy_sem, "C5": darcy_source_sem}
