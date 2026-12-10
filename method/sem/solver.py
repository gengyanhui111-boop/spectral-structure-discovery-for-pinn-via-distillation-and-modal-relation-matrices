"""
SEM solver for time-dependent Darcy equations.

Full coupled system (velocity + pressure solved simultaneously).
No penalty method for pressure — direct saddle-point solve.

Equations:
    α u_t + α u + ∇p = f    in Ω × [0,T]
    div u = 0               in Ω × [0,T]
    u·n = 0                 on ∂Ω

Time discretization (implicit Euler):
    α (u^{n+1} - u^n)/dt + α u^{n+1} + ∇p^{n+1} = f^{n+1}
    div u^{n+1} = 0

Saddle-point system at each time step:
    [ (1+dt·α)/dt · M_u    B^T ] [ u^{n+1} ]   [ M_u u^n / dt + M_u f ]
    [      B               0   ] [ p^{n+1} ] = [          0              ]

The penalty formulation (from the paper) is used as preconditioning
reference, but here we solve the full system directly.

Also implements the penalty method for comparison.

Reference: Chorfi, Abdelwahed, Ouertani (2025), BVP 2025:192.
"""
import numpy as np
from scipy import linalg
from .gll import gll_nodes_weights, lagrange_derivative_matrix, lagrange_interpolation_matrix


class DarcySEM2D:
    """Spectral Element Method for 2D time-dependent Darcy equations."""

    def __init__(self, N, n_elem_x=1, n_elem_y=1,
                 domain_x=(0, 1), domain_y=(0, 1), alpha=1.0):
        if N < 2:
            raise ValueError("N >= 2 required")
        self.N = N
        self.n_elem_x = n_elem_x
        self.n_elem_y = n_elem_y
        self.domain = (domain_x, domain_y)
        self.alpha = alpha
        self.Lx = domain_x[1] - domain_x[0]
        self.Ly = domain_y[1] - domain_y[0]

        self.xi_N, self.w_N = gll_nodes_weights(N)
        self.xi_Nm1, self.w_Nm1 = gll_nodes_weights(N - 1)
        self.D_N = lagrange_derivative_matrix(self.xi_N)
        self.D_Nm1 = lagrange_derivative_matrix(self.xi_Nm1)
        self.I_N_Nm1 = lagrange_interpolation_matrix(self.xi_N, self.xi_Nm1)
        self.Jx = self.Lx / 2.0
        self.Jy = self.Ly / 2.0
        self._build_dof_maps()

    # ----------------------------------------------------------------
    # DOF maps
    # ----------------------------------------------------------------
    def _build_dof_maps(self):
        N = self.N
        nN = N + 1
        nNm1 = N

        self.ux_idx = {}; self.ux_inv = {}
        d = 0
        for i in range(1, nN - 1):
            for j in range(nNm1):
                self.ux_idx[(i, j)] = d; self.ux_inv[d] = (i, j); d += 1
        self.ndof_ux = d

        self.uy_idx = {}; self.uy_inv = {}
        d = 0
        for i in range(nNm1):
            for j in range(1, nN - 1):
                self.uy_idx[(i, j)] = d; self.uy_inv[d] = (i, j); d += 1
        self.ndof_uy = d

        self.ndof_u = self.ndof_ux + self.ndof_uy

        self.p_idx = {}; self.p_inv = {}
        d = 0
        for i in range(nNm1):
            for j in range(nNm1):
                self.p_idx[(i, j)] = d; self.p_inv[d] = (i, j); d += 1
        self.ndof_p = d

    # ----------------------------------------------------------------
    # Physical coords
    # ----------------------------------------------------------------
    def _phys_x_N(self):
        return 0.5 * (self.xi_N + 1) * self.Lx + self.domain[0][0]
    def _phys_y_N(self):
        return 0.5 * (self.xi_N + 1) * self.Ly + self.domain[1][0]
    def _phys_x_Nm1(self):
        return 0.5 * (self.xi_Nm1 + 1) * self.Lx + self.domain[0][0]
    def _phys_y_Nm1(self):
        return 0.5 * (self.xi_Nm1 + 1) * self.Ly + self.domain[1][0]

    # ----------------------------------------------------------------
    # Mass matrices
    # ----------------------------------------------------------------
    def _mass_ux(self):
        M = np.zeros(self.ndof_ux)
        for d, (i, j) in self.ux_inv.items():
            M[d] = self.Jx * self.w_N[i] * self.Jy * self.w_Nm1[j]
        return M  # 1D diagonal

    def _mass_uy(self):
        M = np.zeros(self.ndof_uy)
        for d, (i, j) in self.uy_inv.items():
            M[d] = self.Jx * self.w_Nm1[i] * self.Jy * self.w_N[j]
        return M

    def _mass_p(self):
        M = np.zeros(self.ndof_p)
        for d, (i, j) in self.p_inv.items():
            M[d] = self.Jx * self.w_Nm1[i] * self.Jy * self.w_Nm1[j]
        return M

    def _mass_u_full(self):
        """Full 1D diagonal of M_u (concatenated ux and uy diagonals)."""
        return np.concatenate([self._mass_ux(), self._mass_uy()])

    # ----------------------------------------------------------------
    # Divergence matrix B = [B_x | B_y]
    # ----------------------------------------------------------------
    def _divergence(self):
        """
        B = [B_x | B_y],  b(v,q) = -integral div(v)*q dxdy

        On reference domain [-1,1]^2 -> physical [0,1]^2 (Jx=Jy=0.5):
          b(v,q) = -integral (dv_x/dxi/Jx * q * Jx*Jy + dv_y/deta/Jy * q * Jx*Jy) dxi deta
                 = -integral dv_x/dxi * q * Jy dxi deta
                    - integral dv_y/deta * q * Jx dxi deta

        GLL at pressure nodes (xi_a^{N-1}, eta_b^{N-1}):
          B_x[p_ab, u_kb] = -R_deriv[a,k] * w_a^{N-1} * w_b^{N-1} * Jy
          B_y[p_ab, u_al] = -R_deriv[b,l] * w_b^{N-1} * w_a^{N-1} * Jx

        R_deriv = I_{N->N-1} @ D_N  (derivative in xi/eta, no 1/Jx needed).
        """
        Jx, Jy = self.Jx, self.Jy
        R_deriv = self.I_N_Nm1 @ self.D_N  # (N, N+1)

        B_x = np.zeros((self.ndof_p, self.ndof_ux))
        for p_d, (a, b) in self.p_inv.items():
            for ux_d, (k, j) in self.ux_inv.items():
                if j == b:
                    B_x[p_d, ux_d] = -R_deriv[a, k] * self.w_Nm1[a] * self.w_Nm1[b] * Jy

        B_y = np.zeros((self.ndof_p, self.ndof_uy))
        for p_d, (a, b) in self.p_inv.items():
            for uy_d, (i, ell) in self.uy_inv.items():
                if i == a:
                    B_y[p_d, uy_d] = -R_deriv[b, ell] * self.w_Nm1[b] * self.w_Nm1[a] * Jx

        return np.hstack([B_x, B_y])

    # ----------------------------------------------------------------
    # Manufactured solution & forcing
    # ----------------------------------------------------------------
    def exact_solution(self, x, y, t):
        """
        Polynomial manufactured solution — EXACT discrete divergence-free.

        Stream function: ψ(x,y) = x²(1-x)² y²(1-y)²
        u_x = ∂ψ/∂y = x²(1-x)² · 2y(1-y)(1-2y)  · e^{-2t}
        u_y = -∂ψ/∂x = -2x(1-x)(1-2x) · y²(1-y)²  · e^{-2t}
        p   = cos(πx)cos(πy) · e^{-t}

        u·n = 0 on ∂Ω (ψ vanishes on boundary).
        div u = 0 EXACTLY in continuous sense.
        B @ u_ex = 0 in discrete sense (degree ≤ N for SEM spaces).
        ∂u/∂t = -2u → f = -αu + ∇p.
        """
        e2t = np.exp(-2 * t)
        et = np.exp(-t)
        psi_x = x**2 * (1 - x)**2
        psi_y = y**2 * (1 - y)**2
        dpsi_x = 2 * x * (1 - x) * (1 - 2 * x)
        dpsi_y = 2 * y * (1 - y) * (1 - 2 * y)
        ux = psi_x * dpsi_y * e2t
        uy = -dpsi_x * psi_y * e2t
        p = np.cos(np.pi * x) * np.cos(np.pi * y) * et
        return ux, uy, p

    def forcing(self, x, y, t):
        """f = α ∂u/∂t + α u + ∇p.  ∂u/∂t = -2u → f = -α u + ∇p."""
        a = self.alpha
        e2t = np.exp(-2 * t)
        et = np.exp(-t)
        psi_x = x**2 * (1 - x)**2
        psi_y = y**2 * (1 - y)**2
        dpsi_x = 2 * x * (1 - x) * (1 - 2 * x)
        dpsi_y = 2 * y * (1 - y) * (1 - 2 * y)
        ux = psi_x * dpsi_y * e2t
        uy = -dpsi_x * psi_y * e2t
        dp_dx = -np.pi * np.sin(np.pi * x) * np.cos(np.pi * y) * et
        dp_dy = -np.pi * np.cos(np.pi * x) * np.sin(np.pi * y) * et
        return -a * ux + dp_dx, -a * uy + dp_dy

    # ----------------------------------------------------------------
    # DOF vectors
    # ----------------------------------------------------------------
    def _exact_u_dof(self, t):
        xN = self._phys_x_N(); xNm1 = self._phys_x_Nm1()
        yN = self._phys_y_N(); yNm1 = self._phys_y_Nm1()
        u = np.zeros(self.ndof_u)
        for d, (i, j) in self.ux_inv.items():
            u[d], _, _ = self.exact_solution(xN[i], yNm1[j], t)
        off = self.ndof_ux
        for d, (i, j) in self.uy_inv.items():
            _, u[off + d], _ = self.exact_solution(xNm1[i], yN[j], t)
        return u

    def _exact_p_dof(self, t):
        xNm1 = self._phys_x_Nm1(); yNm1 = self._phys_y_Nm1()
        p = np.zeros(self.ndof_p)
        for d, (i, j) in self.p_inv.items():
            _, _, p[d] = self.exact_solution(xNm1[i], yNm1[j], t)
        return p

    def _forcing_dof(self, t):
        xN = self._phys_x_N(); xNm1 = self._phys_x_Nm1()
        yN = self._phys_y_N(); yNm1 = self._phys_y_Nm1()
        f = np.zeros(self.ndof_u)
        for d, (i, j) in self.ux_inv.items():
            f[d], _ = self.forcing(xN[i], yNm1[j], t)
        off = self.ndof_ux
        for d, (i, j) in self.uy_inv.items():
            _, f[off + d] = self.forcing(xNm1[i], yN[j], t)
        return f

    # ----------------------------------------------------------------
    # Full coupled saddle-point solve (direct, correct)
    # ----------------------------------------------------------------
    def _assemble_saddle_point(self, dt, M_u_diag, B):
        """
        Assemble saddle-point matrix:
        K = [ (α/dt + α) diag(M_u)    B^T ]
            [        B                  0  ]
        Size: (ndof_u + ndof_p) × (ndof_u + ndof_p)
        """
        nu = self.ndof_u
        np_ = self.ndof_p
        ntot = nu + np_

        K = np.zeros((ntot, ntot))
        # (1,1) block: (α/dt + α) * M_u  = α*(1/dt + 1) * M_u
        coeff = self.alpha * (1.0 / dt + 1.0)
        K[:nu, :nu] = np.diag(coeff * M_u_diag)
        # (1,2) and (2,1) blocks
        K[:nu, nu:] = B.T
        K[nu:, :nu] = B
        # (2,2) block = 0 (pure saddle point)
        return K

    def run(self, dt, T_final, epsilon=None, method='direct'):
        """
        Run time-dependent simulation.

        method: 'direct'  -- full saddle-point solve (velocity + pressure)
                'penalty' -- penalty decoupling (velocity only, pressure from penalty)

        epsilon: penalty parameter (only used when method='penalty').

        Returns: dict with t, u, p, err_u_L2, err_p_L2, err_u_Linf, err_p_Linf
        """
        M_u_diag = self._mass_u_full()
        M_p_diag = self._mass_p()
        B = self._divergence()

        n_steps = int(np.ceil(T_final / dt))
        dt_actual = T_final / n_steps

        nu = self.ndof_u

        # Precompute system matrix (constant across time steps)
        if method == 'direct':
            K = self._assemble_saddle_point(dt_actual, M_u_diag, B)
            # Fix pressure mean = 0 by replacing the LAST pressure equation
            # with the mean-zero constraint: sum_i M_p[i] * p[i] = 0
            # This is the standard approach for pressure uniqueness.
            ntot = nu + self.ndof_p
            K_aug = K.copy()
            K_aug[-1, :] = 0.0
            K_aug[-1, nu:] = M_p_diag   # sum(M_p * p) = 0
            K_factored = linalg.lu_factor(K_aug)
        elif method == 'penalty':
            if epsilon is None:
                epsilon = 1e-6
            Mp_inv_diag = 1.0 / M_p_diag
            B_scaled = B * Mp_inv_diag[:, None]   # (ndof_p, ndof_u)
            coeff = self.alpha * (1.0 / dt + 1.0)
            A = np.diag(coeff * M_u_diag) + (1.0 / epsilon) * (B.T @ B_scaled)
            A_factored = linalg.lu_factor(A)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Time stepping
        u = self._exact_u_dof(0)
        p = self._exact_p_dof(0)

        t_vals = [0.0]
        u_hist = [u.copy()]
        p_hist = [p.copy()]
        err_u_L2 = [0.0]
        err_p_L2 = [0.0]
        err_u_Linf = [0.0]
        err_p_Linf = [0.0]

        for step in range(n_steps):
            t_np1 = (step + 1) * dt_actual
            f_vec = self._forcing_dof(t_np1)

            if method == 'direct':
                # RHS: [ M_u * (u^n / dt + f^{n+1}),  0 (mean constraint) ]
                rhs = np.zeros(nu + self.ndof_p)
                rhs[:nu] = M_u_diag * (self.alpha * u / dt_actual + f_vec)
                rhs[-1] = 0.0   # mean-zero pressure constraint

                sol = linalg.lu_solve(K_factored, rhs)
                u_new = sol[:nu]
                p_new = sol[nu:]

                # Shift p so that its mean matches exact mean (accounts for time dependence)
                p_ex_t = self._exact_p_dof(t_np1)
                M_p_sum = np.sum(M_p_diag)
                mean_ex = np.dot(M_p_diag, p_ex_t) / M_p_sum
                mean_comp = np.dot(M_p_diag, p_new) / M_p_sum
                p_new = p_new + (mean_ex - mean_comp)

            elif method == 'penalty':
                rhs = M_u_diag * (self.alpha * u / dt_actual + f_vec)
                u_new = linalg.lu_solve(A_factored, rhs)
                # Pressure from penalty: B u = -M_p(div u), div u = -eps*p
                # => B u = eps*M_p*p => p = (1/eps)*M_p^{-1} B u  (positive sign)
                p_new = (1.0 / epsilon) * (M_p_diag**(-1) * (B @ u_new))

            u_ex = self._exact_u_dof(t_np1)
            p_ex = self._exact_p_dof(t_np1)
            eu = u_new - u_ex
            ep = p_new - p_ex

            # L2 errors (diagonal mass = sum of m_i * e_i^2)
            eu_L2 = float(np.sqrt(np.sum(M_u_diag * eu**2)))
            ep_L2 = float(np.sqrt(np.sum(M_p_diag * ep**2)))

            t_vals.append(t_np1)
            u_hist.append(u_new.copy())
            p_hist.append(p_new.copy())
            err_u_L2.append(eu_L2)
            err_p_L2.append(ep_L2)
            err_u_Linf.append(float(np.max(np.abs(eu))))
            err_p_Linf.append(float(np.max(np.abs(ep))))

            u = u_new
            p = p_new

        return {
            't': np.array(t_vals),
            'u': np.array(u_hist),
            'p': np.array(p_hist),
            'err_u_L2': np.array(err_u_L2),
            'err_p_L2': np.array(err_p_L2),
            'err_u_Linf': np.array(err_u_Linf),
            'err_p_Linf': np.array(err_p_Linf),
        }

    # ----------------------------------------------------------------
    # Independent-source mode (non-manufactured PDE)
    # ----------------------------------------------------------------
    def run_with_source(self, dt, T_final, forcing_fn, u0_fn=None, method='direct'):
        """Solve the same Darcy system with an INDEPENDENT source term.

        Unlike `run()`, the forcing here is supplied externally and is NOT
        derived by reverse-engineering a manufactured pressure. The pressure
        field therefore has no closed-form target; its truth value is the
        converged numerical solution (see cases.darcy_source_sem).

        Equations and discretization are identical to `run()`:
            alpha (u^{n+1}-u^n)/dt + alpha u^{n+1} + grad p^{n+1} = f^{n+1}
            div u^{n+1} = 0
        with the same saddle-point matrix and mean-zero pressure gauge.

        Parameters
        ----------
        forcing_fn : callable(x, y, t) -> (fx, fy)
            Physical source evaluated at velocity nodes. Must be integrable
            by the GLL quadrature; smoothness determines convergence rate.
        u0_fn : callable(x, y) -> (ux, uy), optional
            Initial velocity. Must be divergence-free and satisfy u.n=0.
            Defaults to zero (which trivially satisfies both).
        method : 'direct' only (penalty is not supported in source mode).

        Returns
        -------
        dict with keys t, u, p (histories). No manufactured-error fields.
        """
        if method != 'direct':
            raise ValueError("run_with_source supports method='direct' only")
        M_u_diag = self._mass_u_full()
        M_p_diag = self._mass_p()
        B = self._divergence()

        n_steps = int(np.ceil(T_final / dt))
        dt_actual = T_final / n_steps
        nu = self.ndof_u
        np_ = self.ndof_p

        K = self._assemble_saddle_point(dt_actual, M_u_diag, B)
        ntot = nu + np_
        K_aug = K.copy()
        K_aug[-1, :] = 0.0
        K_aug[-1, nu:] = M_p_diag
        K_factored = linalg.lu_factor(K_aug)

        xN = self._phys_x_N(); yN = self._phys_y_N()
        xNm1 = self._phys_x_Nm1(); yNm1 = self._phys_y_Nm1()

        u = np.zeros(nu)
        if u0_fn is not None:
            for d, (i, j) in self.ux_inv.items():
                u[d], _ = u0_fn(xN[i], yNm1[j])
            off = self.ndof_ux
            for d, (i, j) in self.uy_inv.items():
                _, u[off + d] = u0_fn(xNm1[i], yN[j])

        t_vals = [0.0]
        u_hist = [u.copy()]
        p_hist = [np.zeros(np_)]  # pressure gauge at t=0 (not used by cases)

        for step in range(n_steps):
            t_np1 = (step + 1) * dt_actual
            f_vec = np.zeros(nu)
            for d, (i, j) in self.ux_inv.items():
                f_vec[d], _ = forcing_fn(xN[i], yNm1[j], t_np1)
            off = self.ndof_ux
            for d, (i, j) in self.uy_inv.items():
                _, f_vec[off + d] = forcing_fn(xNm1[i], yN[j], t_np1)

            rhs = np.zeros(ntot)
            rhs[:nu] = M_u_diag * (self.alpha * u / dt_actual + f_vec)
            rhs[-1] = 0.0
            sol = linalg.lu_solve(K_factored, rhs)
            u = sol[:nu]
            p = sol[nu:]

            t_vals.append(t_np1)
            u_hist.append(u.copy())
            p_hist.append(p.copy())

        return {
            't': np.array(t_vals),
            'u': np.array(u_hist),
            'p': np.array(p_hist),
        }
