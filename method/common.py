"""Shared utilities for SpeRM full-pipeline experiments."""
import numpy as np
import torch
from scipy.cluster.hierarchy import linkage, fcluster


# ---------------- clustering & metrics ----------------
def hac_labels(features, k=2):
    X = np.asarray(features, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if len(X) <= k:
        return np.arange(len(X)) % k
    Z = linkage(X, method="ward")
    return fcluster(Z, k, criterion="maxclust")


def adjusted_rand_score(a, b):
    a = np.asarray(a); b = np.asarray(b)
    n = len(a)
    ca = np.zeros((int(a.max()) + 1, int(b.max()) + 1), dtype=float)
    for i in range(n):
        ca[a[i], b[i]] += 1
    comb = lambda x: x * (x - 1) / 2.0
    sumij = sum(comb(ca[i, j]) for i in range(ca.shape[0]) for j in range(ca.shape[1]))
    suma = sum(comb(ca[i, :].sum()) for i in range(ca.shape[0]))
    sumb = sum(comb(ca[:, j].sum()) for j in range(ca.shape[1]))
    total = comb(n)
    if total == 0:
        return 1.0
    expected = suma * sumb / total
    maxsum = 0.5 * (suma + sumb)
    return float((sumij - expected) / (maxsum - expected)) if maxsum > expected else 0.0


def energy_sparsity(energy_desc, threshold=0.99):
    c = np.cumsum(energy_desc) / energy_desc.sum()
    return int(np.searchsorted(c, threshold) + 1)


# ---------------- models ----------------
class MLP1D(torch.nn.Module):
    """3-layer tanh MLP matching Psi-NN. Optional parity constraint."""
    def __init__(self, width=64, parity=None):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1, width), torch.nn.Tanh(),
            torch.nn.Linear(width, width), torch.nn.Tanh(),
            torch.nn.Linear(width, 1))
        self.parity = parity  # None | 'odd' | 'even'

    def forward(self, x):
        if self.parity is None:
            return self.net(x)
        f = lambda z: self.net(z)
        return 0.5 * (f(x) - f(-x)) if self.parity == "odd" else 0.5 * (f(x) + f(-x))


class MLP2D(torch.nn.Module):
    """3-layer tanh MLP for 2D inputs. Optional rotational constraint of order m."""
    def __init__(self, width=64, sym=None, angular_order=4):
        super().__init__()
        self.core = torch.nn.Sequential(
            torch.nn.Linear(2, width), torch.nn.Tanh(),
            torch.nn.Linear(width, width), torch.nn.Tanh(),
            torch.nn.Linear(width, 1))
        self.sym = sym  # None | 'rot'
        self.angular_order = angular_order

    def forward(self, x):
        if self.sym is None:
            return self.core(x)
        theta = 2 * np.pi / self.angular_order
        c, s = float(np.cos(theta)), float(np.sin(theta))
        R = torch.tensor([[c, -s], [s, c]], dtype=x.dtype, device=x.device)
        xs = [x]
        P = x
        for _ in range(self.angular_order - 1):
            P = P @ R.T
            xs.append(P)
        return torch.stack([self.core(xi) for xi in xs], dim=0).mean(0)


def fit(model, X, Y, epochs=400, lr=3e-3, batch=32, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.as_tensor(X, dtype=torch.float32).reshape(-1, np.asarray(X).shape[-1] if np.asarray(X).ndim > 1 else 1)
    Yt = torch.as_tensor(Y, dtype=torch.float32).reshape(-1, 1)
    for _ in range(epochs):
        idx = torch.randint(0, len(Xt), (min(batch, len(Xt)),))
        loss = ((model(Xt[idx]) - Yt[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def distill(teacher, student, X, epochs=250, lr=3e-3, reg=1e-4, seed=0):
    """Psi-NN style: soft labels + L2 parameter regularization."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    Xt = torch.as_tensor(X, dtype=torch.float32).reshape(-1, np.asarray(X).shape[-1] if np.asarray(X).ndim > 1 else 1)
    with torch.no_grad():
        soft = teacher(Xt)
    for _ in range(epochs):
        idx = torch.randint(0, len(Xt), (min(32, len(Xt)),))
        loss = ((student(Xt[idx]) - soft[idx]) ** 2).mean()
        for p in student.parameters():
            loss = loss + reg * p.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return student


def predict_np(model, X):
    Xt = torch.as_tensor(X, dtype=torch.float32).reshape(-1, np.asarray(X).shape[-1] if np.asarray(X).ndim > 1 else 1)
    with torch.no_grad():
        return model(Xt).numpy().ravel()


def mse(model, X, Y):
    return float(np.mean((predict_np(model, X) - np.asarray(Y).ravel()) ** 2))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def last_layer_weights(model):
    for m in reversed(list(model.modules())):
        if isinstance(m, torch.nn.Linear):
            return m.weight.detach().numpy()
    return None
