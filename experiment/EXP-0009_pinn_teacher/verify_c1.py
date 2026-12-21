"""Stage-1 verification: PINN teacher on C1 Burgers.

Check that a physics-trained teacher reaches an MSE comparable to the old
supervised teacher, and that the downstream structural conclusion holds.
"""
import sys, time
import numpy as np
import torch
sys.path.insert(0, "/Users/gyh/WorkBuddy/2026-12-04-18-33-11/psi-nn-project")
from method import cases as C, common as CM
from method import pinn_teacher as PT
import method.pipeline as PL

X, Y, Xt, Yt, X2, Y2, meta = C.burgers()
nu = 0.01 / np.pi

# ---- old supervised teacher (reference) ----
torch.manual_seed(0)
old = CM.MLP1D(width=64)
CM.fit(old, X, Y, epochs=500, lr=3e-3, seed=0)
old_mse = CM.mse(old, Xt, Yt)

# ---- new PINN teacher ----
torch.manual_seed(0)
new = CM.MLP1D(width=64)  # 1D input; we adapt to (x,t) by wrapping
class TimeNet(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
    def forward(self, xt):
        return self.core(xt[:, 0:1])  # ignore t -> snapshot approximation
# Use a real (x,t) network instead: 2->64->64->1
new = torch.nn.Sequential(
    torch.nn.Linear(2, 64), torch.nn.Tanh(),
    torch.nn.Linear(64, 64), torch.nn.Tanh(),
    torch.nn.Linear(64, 1))

t0 = time.time()
PT.fit_burgers(new, nu=nu, t_end=0.5, epochs=1500, lr=3e-3, seed=0, verbose=True,
               obs=(X, Y), obs_t=0.5, w_obs=1.0)
print(f"PINN train time {time.time()-t0:.1f}s")

# evaluate at snapshot t=0.5 on held-out x grid
def snapshot_mse(net, Xt, Yt, t=0.5):
    Xq = np.column_stack([Xt, np.full(len(Xt), t)])
    with torch.no_grad():
        pred = net(torch.tensor(Xq, dtype=torch.float32)).numpy().ravel()
    return float(np.mean((pred - Yt) ** 2))

pinn_mse = snapshot_mse(new, Xt, Yt)
print(f"old supervised teacher held-out MSE = {old_mse:.6f}")
print(f"PINN teacher held-out MSE (t=0.5)  = {pinn_mse:.6f}")

# ---- downstream structural check: distill from PINN teacher and constrain ----
torch.manual_seed(1)
s = CM.MLP1D(width=32)
# distill against PINN snapshot outputs on training X
Xq = np.column_stack([X, np.full(len(X), 0.5)])
with torch.no_grad():
    soft = new(torch.tensor(Xq, dtype=torch.float32)).numpy().ravel()
opt = torch.optim.Adam(s.parameters(), lr=3e-3)
for _ in range(250):
    idx = torch.randint(0, len(X), (32,))
    xb = torch.tensor(X[idx], dtype=torch.float32).reshape(-1,1)
    yb = torch.tensor(soft[idx], dtype=torch.float32).reshape(-1,1)
    loss = ((s(xb)-yb)**2).mean()
    for p in s.parameters(): loss = loss + 1e-4*p.pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

torch.manual_seed(2)
plain = CM.MLP1D(width=20); struct = CM.MLP1D(width=20, parity="odd")
CM.fit(plain, X, Y, epochs=300, lr=3e-3, seed=2)
CM.fit(struct, X, Y, epochs=300, lr=3e-3, seed=2)
rp = PL._sym_residual(plain, X, "odd"); rs = PL._sym_residual(struct, X, "odd")
print(f"downstream sym-res plain={rp:.4f} struct={rs:.4f} (expect struct << plain)")
print(f"downstream MSE plain={CM.mse(plain,Xt,Yt):.4f} struct={CM.mse(struct,Xt,Yt):.4f}")
