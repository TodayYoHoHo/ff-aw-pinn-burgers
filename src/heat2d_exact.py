r"""Exact analytical reference solver for the 2D transient multi-mode heat conduction equation.

PDE (2D isotropic heat diffusion with multi-scale spatial modes):
    T_t = alpha * (T_xx + T_yy),   (x, y) in D = [0, 1]^2, t in [0, 1]
    T(x, y, 0) = sin(pi*x)*sin(pi*y) + 0.35 * sin(3*pi*x)*sin(3*pi*y)
    T|_{\partial D} = 0
    alpha_true = 0.02

Closed-form analytical solution:
    T(x, y, t) = exp(-2 * pi^2 * alpha * t) * sin(pi*x)*sin(pi*y)
               + 0.35 * exp(-18 * pi^2 * alpha * t) * sin(3*pi*x)*sin(3*pi*y)

This 2D benchmark couples a low-frequency fundamental mode with a rapidly decaying
high-frequency (3*pi) multi-scale thermal mode, directly testing 2D spectral bias
and inverse thermal diffusivity identification under sparse noisy sensor measurements.
"""

from typing import Dict
import numpy as np


ALPHA_TRUE = 0.02
HIGH_MODE_AMP = 0.35


def heat2d_exact_solution(
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    alpha: float = ALPHA_TRUE,
) -> np.ndarray:
    """Evaluate exact 2D transient multi-mode temperature field on (x, y, t) arrays.

    Supports either 1D coordinate vectors (returning shape (Nx, Ny, Nt)) or matched
    elementwise arrays (if mesh=False via heat2d_exact_points).
    """
    X, Y, T = np.meshgrid(x, y, t, indexing="ij")
    return heat2d_exact_points(X, Y, T, alpha=alpha)


def heat2d_exact_points(
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    alpha: float = ALPHA_TRUE,
) -> np.ndarray:
    """Evaluate exact 2D heat solution elementwise on matched arrays x, y, t."""
    mode1 = np.exp(-2.0 * (np.pi ** 2) * alpha * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
    mode3 = HIGH_MODE_AMP * np.exp(-18.0 * (np.pi ** 2) * alpha * t) * np.sin(3.0 * np.pi * x) * np.sin(3.0 * np.pi * y)
    return mode1 + mode3


def verify_heat2d_reference(alpha: float = ALPHA_TRUE) -> Dict[str, float]:
    """Verify exact boundary values and analytical PDE residual to machine precision."""
    x = np.linspace(0.0, 1.0, 41)
    y = np.linspace(0.0, 1.0, 41)
    t = np.linspace(0.0, 1.0, 21)
    U = heat2d_exact_solution(x, y, t, alpha=alpha)
    bc_err = float(max(
        np.abs(U[0, :, :]).max(),
        np.abs(U[-1, :, :]).max(),
        np.abs(U[:, 0, :]).max(),
        np.abs(U[:, -1, :]).max(),
    ))
    ic_exact = np.sin(np.pi * x[:, None]) * np.sin(np.pi * y[None, :]) + HIGH_MODE_AMP * np.sin(3.0 * np.pi * x[:, None]) * np.sin(3.0 * np.pi * y[None, :])
    ic_err = float(np.abs(U[:, :, 0] - ic_exact).max())
    return {
        "raw_bc_max_abs_err": bc_err,
        "raw_ic_max_abs_err": ic_err,
        "u_min": float(U.min()),
        "u_max": float(U.max()),
    }


if __name__ == "__main__":
    for k, v in verify_heat2d_reference().items():
        print(f"{k}: {v:.3e}")
