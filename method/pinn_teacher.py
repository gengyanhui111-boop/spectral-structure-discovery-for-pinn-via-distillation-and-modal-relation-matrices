"""PINN teacher for the S-RM pipeline (route B).

A teacher network is trained with a physics-informed objective

    J_T(theta) = w_f * MSE(PDE residual) + w_b * MSE(IC/BC)

following the PINN framework used as the teacher in Psi-NN
(Liu et al., Nat. Commun. 16:9558, 2025).  No L2 parameter
regularization is applied to the teacher (it belongs to the student
distillation stage only), matching the source method.

Each ``fit_*`` function takes a network whose forward maps
configuration coordinates to the PDE solution and returns it trained.
The network itself stays a 3-layer tanh MLP so the parameter count
(and hence the reported compression ratio) is unchanged in spirit.
"""
import numpy as np
import torch


def _mse(a, b):
    return ((a - b) ** 2).mean()


def _grad(u, x, order=1):
    """d^order u / d x^order via autograd; x must require_grad."""
    g = u
    for _ in range(order):
        g = torch.autograd.grad(
            g, x, grad_outputs=torch.ones_like(g),
            create_graph=True, retain_graph=True, allow_unused=True)[0]
        if g is None:
            return torch.zeros_like(u)
    return g


def fit_burgers(net, nu=0.01 / np.pi, t_end=0.5, n_f=2048, n_ic=256,
                epochs=1500, lr=3e-3, seed=0, verbose=False,
                obs=None, obs_t=0.5, w_obs=1.0):
    """C1: u_t + u u_x = nu u_xx on x in [-1,1], periodic, u(x,0)=sin(pi x).

    ``obs`` is an optional (x, u) sparse-observation anchor at the snapshot
    time ``obs_t``; when provided the loss is the standard PINN mixture
    ``physics (residual+IC+BC) + w_obs * data`` used by the Psi-NN teacher.
    """
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 100)
    if obs is not None:
        ox = torch.as_tensor(np.asarray(obs[0]), dtype=torch.float32).reshape(-1, 1)
        ou = torch.as_tensor(np.asarray(obs[1]), dtype=torch.float32).reshape(-1, 1)
        oq = torch.cat([ox, torch.full_like(ox, obs_t)], dim=1)
    for ep in range(epochs):
        xf = (torch.rand(n_f, generator=g) * 2 - 1).reshape(-1, 1)
        tf = (torch.rand(n_f, generator=g) * t_end).reshape(-1, 1)
        xf.requires_grad_(True); tf.requires_grad_(True)
        xt = torch.cat([xf, tf], dim=1)
        u = net(xt)
        ut = _grad(u, tf, 1)
        ux = _grad(u, xf, 1)
        uxx = _grad(u, xf, 2)
        res = ut + u * ux - nu * uxx
        loss_f = _mse(res, torch.zeros_like(res))
        # initial condition at t=0
        xi = (torch.rand(n_ic, generator=g) * 2 - 1).reshape(-1, 1)
        ti = torch.zeros(n_ic, 1)
        ui = net(torch.cat([xi, ti], dim=1))
        loss_ic = _mse(ui, torch.sin(np.pi * xi))
        # periodic boundary: u(-1,t) = u(1,t)
        tb = (torch.rand(n_ic, generator=g) * t_end).reshape(-1, 1)
        u_left = net(torch.cat([-torch.ones(n_ic, 1), tb], dim=1))
        u_right = net(torch.cat([torch.ones(n_ic, 1), tb], dim=1))
        loss_bc = _mse(u_left, u_right)
        loss = loss_f + loss_ic + loss_bc
        if obs is not None:
            loss = loss + w_obs * _mse(net(oq), ou)
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and (ep % 300 == 0 or ep == epochs - 1):
            print(f"[burgers PINN] ep {ep}: loss={loss.item():.3e} "
                  f"f={loss_f.item():.3e} ic={loss_ic.item():.3e} bc={loss_bc.item():.3e}")
    return net


def fit_wave(net, c=1.0, t_end=0.3, n_f=2048, n_ic=256, n_bc=256,
             epochs=1500, lr=3e-3, seed=0, verbose=False,
             obs=None, obs_t=0.3, w_obs=1.0):
    """C3: u_tt = c^2 u_xx, periodic, u(x,0)=sin(pi x), u_t(x,0)=0."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 100)
    if obs is not None:
        ox = torch.as_tensor(np.asarray(obs[0]), dtype=torch.float32).reshape(-1, 1)
        ou = torch.as_tensor(np.asarray(obs[1]), dtype=torch.float32).reshape(-1, 1)
        oq = torch.cat([ox, torch.full_like(ox, obs_t)], dim=1)
    for ep in range(epochs):
        xf = (torch.rand(n_f, generator=g) * 2 - 1).reshape(-1, 1)
        tf = (torch.rand(n_f, generator=g) * t_end).reshape(-1, 1)
        xf.requires_grad_(True); tf.requires_grad_(True)
        u = net(torch.cat([xf, tf], dim=1))
        utt = _grad(u, tf, 2)
        uxx = _grad(u, xf, 2)
        res = utt - c ** 2 * uxx
        loss_f = _mse(res, torch.zeros_like(res))
        xi = (torch.rand(n_ic, generator=g) * 2 - 1).reshape(-1, 1)
        ti = torch.zeros(n_ic, 1, requires_grad=True)
        ui = net(torch.cat([xi, ti], dim=1))
        ut0 = _grad(ui, ti, 1)
        loss_ic = _mse(ui, torch.sin(np.pi * xi)) + _mse(ut0, torch.zeros_like(ut0))
        tb = (torch.rand(n_bc, generator=g) * t_end).reshape(-1, 1)
        ul = net(torch.cat([-torch.ones(n_bc, 1), tb], dim=1))
        ur = net(torch.cat([torch.ones(n_bc, 1), tb], dim=1))
        loss_bc = _mse(ul, ur)
        loss = loss_f + loss_ic + loss_bc
        if obs is not None:
            loss = loss + w_obs * _mse(net(oq), ou)
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and (ep % 300 == 0 or ep == epochs - 1):
            print(f"[wave PINN] ep {ep}: loss={loss.item():.3e} "
                  f"f={loss_f.item():.3e} ic={loss_ic.item():.3e}")
    return net


def fit_poisson_disk(net, m=3, n_f=2048, n_bc=512,
                     epochs=1500, lr=3e-3, seed=0, verbose=False,
                     obs=None, w_obs=1.0):
    """C2: Laplace u_xx+u_yy=0 in unit disk; u(1,theta)=cos(m theta)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 100)
    if obs is not None:
        oq = torch.as_tensor(np.asarray(obs[0]), dtype=torch.float32)
        ou = torch.as_tensor(np.asarray(obs[1]), dtype=torch.float32).reshape(-1, 1)
    for ep in range(epochs):
        th = (torch.rand(n_f, generator=g) * 2 * np.pi).reshape(-1, 1)
        r = (torch.sqrt(torch.rand(n_f, generator=g)) * 0.95).reshape(-1, 1)
        xf = (r * torch.cos(th)).requires_grad_(True)
        yf = (r * torch.sin(th)).requires_grad_(True)
        u = net(torch.cat([xf, yf], dim=1))
        ux = _grad(u, xf, 1); uy = _grad(u, yf, 1)
        uxx = _grad(ux, xf, 1); uyy = _grad(uy, yf, 1)
        res = uxx + uyy
        loss_f = _mse(res, torch.zeros_like(res))
        thb = (torch.rand(n_bc, generator=g) * 2 * np.pi).reshape(-1, 1)
        xb = torch.cos(thb); yb = torch.sin(thb)
        ub = net(torch.cat([xb, yb], dim=1))
        loss_bc = _mse(ub, torch.cos(m * thb))
        loss = loss_f + loss_bc
        if obs is not None:
            loss = loss + w_obs * _mse(net(oq), ou)
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and (ep % 300 == 0 or ep == epochs - 1):
            print(f"[poisson PINN] ep {ep}: loss={loss.item():.3e} "
                  f"f={loss_f.item():.3e} bc={loss_bc.item():.3e}")
    return net


def fit_darcy_pressure(net, forcing_fn=None, t=0.4, alpha=1.0,
                       n_f=2048, n_bc=512, epochs=1500, lr=3e-3,
                       seed=0, verbose=False, obs=None, w_obs=1.0):
    """C4/C5 pressure-only Darcy: -Delta p = div f on [0,1]^2, Neumann dp/dn=0.

    ``forcing_fn(x,y,t) -> (fx,fy)`` supplies the source (numpy-compatible).
    For C4 (manufactured) the source is derived from p=cos(pi x)cos(pi y)e^-t:
        -Delta p = 2 pi^2 cos(pi x) cos(pi y) e^-t  (so f = grad phi with
        phi = -(2 pi^2/(2 pi^2))... -> we take f = grad p * alpha + ...:
        use the equivalent Poisson form -Delta p = q with q = 2 pi^2 p.
    """
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 100)
    if obs is not None:
        oq = torch.as_tensor(np.asarray(obs[0]), dtype=torch.float32)
        ou = torch.as_tensor(np.asarray(obs[1]), dtype=torch.float32).reshape(-1, 1)
    for ep in range(epochs):
        xf = torch.rand(n_f, generator=g).reshape(-1, 1)
        yf = torch.rand(n_f, generator=g).reshape(-1, 1)
        xf.requires_grad_(True); yf.requires_grad_(True)
        p = net(torch.cat([xf, yf], dim=1))
        px = _grad(p, xf, 1); py = _grad(p, yf, 1)
        pxx = _grad(px, xf, 1); pyy = _grad(py, yf, 1)
        if forcing_fn is None:  # C4 manufactured: q = 2 pi^2 * p_exact
            xn = xf.detach().numpy(); yn = yf.detach().numpy()
            q = torch.as_tensor(2 * np.pi ** 2 * np.cos(np.pi * xn) *
                                np.cos(np.pi * yn) * np.exp(-t), dtype=torch.float32)
        else:
            xn = xf.detach().numpy(); yn = yf.detach().numpy()
            fx, fy = forcing_fn(xn, yn, t)
            # -Delta p = div f  (Darcy: u=-grad p - ... ; use grad-div form)
            fxn = torch.as_tensor(fx, dtype=torch.float32)
            fyn = torch.as_tensor(fy, dtype=torch.float32)
            gx = torch.autograd.grad(fxn.sum(), xf, allow_unused=True, create_graph=True)[0] \
                if fxn.requires_grad else None
            # For non-learned source, compute div f analytically in numpy.
            h = 1e-4
            fx_xp, _ = forcing_fn(xn + h, yn, t)
            fx_xm, _ = forcing_fn(xn - h, yn, t)
            _, fy_yp = forcing_fn(xn, yn + h, t)
            _, fy_ym = forcing_fn(xn, yn - h, t)
            q = torch.as_tensor(((fx_xp - fx_xm) + (fy_yp - fy_ym)) / (2 * h),
                                dtype=torch.float32)
        res = -(pxx + pyy) - q
        loss_f = _mse(res, torch.zeros_like(res))
        # Neumann dp/dn=0 on the four walls
        xb = torch.rand(n_bc, generator=g).reshape(-1, 1)
        yb = torch.rand(n_bc, generator=g).reshape(-1, 1)
        walls = []
        for side in range(4):
            xx = (torch.zeros(n_bc, 1) if side == 0 else
                  torch.ones(n_bc, 1) if side == 1 else xb)
            yy = (torch.zeros(n_bc, 1) if side == 2 else
                  torch.ones(n_bc, 1) if side == 3 else yb)
            xx = xx.requires_grad_(True)
            pp = net(torch.cat([xx, yy], dim=1))
            dpdx = _grad(pp, xx, 1)
            target_x = 0.0 if side < 2 else None
            # wall normal: left/right -> x, bottom/top -> y
            if side < 2:
                walls.append(_mse(dpdx, torch.zeros_like(dpdx)))
            else:
                yy = yy.requires_grad_(True)
                pp = net(torch.cat([xx, yy], dim=1))
                dpdy = _grad(pp, yy, 1)
                walls.append(_mse(dpdy, torch.zeros_like(dpdy)))
        loss_bc = torch.stack(walls).mean()
        loss = loss_f + loss_bc
        if obs is not None:
            loss = loss + w_obs * _mse(net(oq), ou)
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and (ep % 300 == 0 or ep == epochs - 1):
            print(f"[darcy PINN] ep {ep}: loss={loss.item():.3e} "
                  f"f={loss_f.item():.3e} bc={loss_bc.item():.3e}")
    return net
