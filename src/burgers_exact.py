"""Analytical / ultra-high-precision reference solver for the 1D viscous Burgers equation.

PDE:
    u_t + u * u_x = nu * u_xx,   x in [-1, 1], t in [0, 1]
    u(x, 0) = -sin(pi * x)
    u(-1, t) = u(1, t) = 0
    nu = 0.01 / pi

Solved via the exact Cole-Hopf transformation evaluated with log-sum-exp stabilized
Gauss-Hermite quadrature (Basdevant et al., 1986; Raissi et al., 2019).
"""

import numpy as np


NU_TRUE = 0.01 / np.pi


def burgers_exact_solution(x: np.ndarray, t: np.ndarray, nu: float = NU_TRUE, n_quad: int = 120) -> np.ndarray:
    """Compute exact 1D Burgers solution u(x, t) on a 2D meshgrid (x: (Nx,), t: (Nt,)).

    Returns:
        U: array of shape (Nx, Nt) where U[i, j] = u(x[i], t[j]).
    """
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    U = np.zeros((x.size, t.size), dtype=np.float64)

    # Gauss-Hermite nodes and weights for integral exp(-z^2) g(z) dz
    z, w = np.polynomial.hermite.hermgauss(n_quad)
    log_w = np.log(w)

    for j, tj in enumerate(t):
        if tj <= 1e-12:
            U[:, j] = -np.sin(np.pi * x)
            continue
        # Change of variable: eta = sqrt(4 * nu * t) * z
        # y = x - eta, shape: (Nx, n_quad)
        y = x[:, None] - np.sqrt(4.0 * nu * tj) * z[None, :]
        # Log of Cole-Hopf kernel: -cos(pi * y) / (2 * pi * nu)
        log_k = -np.cos(np.pi * y) / (2.0 * np.pi * nu) + log_w[None, :]
        # Stabilize by subtracting row-wise maximum
        m = np.max(log_k, axis=1, keepdims=True)
        weights = np.exp(log_k - m)
        num = np.sum(np.sin(np.pi * y) * weights, axis=1)
        den = np.sum(weights, axis=1)
        U[:, j] = -num / den

    # Enforce exact homogeneous Dirichlet boundary conditions at x = +/- 1
    U[np.isclose(np.abs(x), 1.0), :] = 0.0
    return U


if __name__ == "__main__":
    x = np.linspace(-1.0, 1.0, 256)
    t = np.linspace(0.0, 1.0, 101)
    U = burgers_exact_solution(x, t)
    print(f"Exact Burgers grid shape: {U.shape}, min={U.min():.6f}, max={U.max():.6f}")
    print(f"Max abs boundary error: {max(np.abs(U[0]).max(), np.abs(U[-1]).max()):.2e}")
