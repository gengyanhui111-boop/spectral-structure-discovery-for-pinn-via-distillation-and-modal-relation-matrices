"""
Gauss-Lobatto-Legendre (GLL) quadrature and Lagrange basis.

Reference: Chorfi, Abdelwahed, Ouertani (2025), BVP 2025:192.
"""
import numpy as np


def _legendre(N, x):
    """Evaluate Legendre polynomial P_N and P_{N-1} at x.

    Returns: P_N(x), P_{N-1}(x)
    """
    if N == 0:
        return np.ones_like(x), np.zeros_like(x)
    P_prev = np.ones_like(x)    # P_0
    P_curr = x.copy()           # P_1
    if N == 1:
        return P_curr, P_prev
    for k in range(2, N + 1):
        P_next = ((2*k - 1) * x * P_curr - (k - 1) * P_prev) / k
        P_prev, P_curr = P_curr, P_next
    return P_curr, P_prev


def _legendre_deriv(N, x):
    """Evaluate P_N'(x) = N*(x*P_N - P_{N-1})/(x^2-1)."""
    P_N, P_Nm1 = _legendre(N, x)
    denom = x**2 - 1
    # At x=±1, use limit: P_N'(±1) = (±1)^{N-1} * N*(N+1)/2
    if np.isscalar(x):
        if abs(x - 1) < 1e-14:
            return 0.5 * N * (N + 1)
        if abs(x + 1) < 1e-14:
            return 0.5 * N * (N + 1) * (-1)**(N - 1)
    return N * (x * P_N - P_Nm1) / denom


def _legendre_deriv2(N, x):
    """Evaluate P_N''(x) = (2*x*P_N' - N*(N+1)*P_N) / (1-x^2)."""
    P_N, _ = _legendre(N, x)
    dP = _legendre_deriv(N, x)
    denom = 1 - x**2
    num = 2 * x * dP - N * (N + 1) * P_N
    # Interior nodes are never at x=±1, safe to use general formula
    if np.isscalar(x):
        if abs(x - 1) < 1e-14 or abs(x + 1) < 1e-14:
            return ((N - 1) * N * (N + 1) * (N + 2)) / 8.0 * ((-1)**N if x > 0 else 1)
    return num / denom


def gll_nodes_weights(N: int):
    """
    Compute GLL nodes and weights on [-1, 1].

    Interior nodes are zeros of P_N'(x), found via Newton.

    Args:
        N: polynomial degree, yields N+1 nodes (ξ_0=-1, ξ_N=1).

    Returns:
        nodes: (N+1,) array
        weights: (N+1,) array
    """
    if N == 1:
        return np.array([-1.0, 1.0]), np.array([1.0, 1.0])

    # Initial guess for interior nodes: Chebyshev-Gauss-Lobatto
    interior = -np.cos(np.pi * np.arange(1, N) / N)

    # Newton: find zeros of P_N'(x)
    tol = 1e-14
    max_iter = 50
    for _ in range(max_iter):
        dP = _legendre_deriv(N, interior)
        d2P = _legendre_deriv2(N, interior)
        delta = dP / d2P
        interior -= delta
        if np.max(np.abs(delta)) < tol:
            break

    nodes = np.concatenate([[-1.0], interior, [1.0]])

    # Weights: w_k = 2 / (N*(N+1) * [P_N(ξ_k)]^2)
    P_N, _ = _legendre(N, nodes)
    weights = 2.0 / (N * (N + 1) * P_N**2)

    return nodes, weights


def lagrange_derivative_matrix(nodes: np.ndarray):
    """
    Compute the Lagrange derivative matrix D_ij = L_j'(ξ_i).

    Args:
        nodes: (M,) array of collocation points.

    Returns:
        D: (M, M) derivative matrix.
    """
    M = len(nodes)
    # Barycentric weights
    w = np.ones(M)
    for j in range(M):
        mask = np.ones(M, dtype=bool)
        mask[j] = False
        w[j] = np.prod(1.0 / (nodes[j] - nodes[mask]))

    D = np.zeros((M, M))
    for i in range(M):
        for j in range(M):
            if i != j:
                D[i, j] = (w[j] / w[i]) / (nodes[i] - nodes[j])
        D[i, i] = -np.sum(D[i, :])

    return D


def lagrange_interpolation_matrix(src_nodes: np.ndarray,
                                   tgt_nodes: np.ndarray):
    """
    Interpolation matrix from src_nodes to tgt_nodes.

    Returns L of shape (len(tgt_nodes), len(src_nodes)) such that
    f(tgt_nodes) = L @ f(src_nodes).
    """
    M_src = len(src_nodes)
    M_tgt = len(tgt_nodes)

    w = np.ones(M_src)
    for j in range(M_src):
        mask = np.ones(M_src, dtype=bool)
        mask[j] = False
        w[j] = np.prod(1.0 / (src_nodes[j] - src_nodes[mask]))

    L = np.zeros((M_tgt, M_src))
    for i, x in enumerate(tgt_nodes):
        dist = np.abs(x - src_nodes)
        idx = np.argmin(dist)
        if dist[idx] < 1e-14:
            L[i, idx] = 1.0
        else:
            s = np.sum(w / (x - src_nodes))
            L[i, :] = w / ((x - src_nodes) * s)

    return L
