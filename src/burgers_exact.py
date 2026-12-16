"""Analytical / machine-precision reference solver for the 1D viscous Burgers equation.

PDE:
    u_t + u * u_x = nu * u_xx,   x in [-1, 1], t in [0, 1]
    u(x, 0) = -sin(pi * x)
    u(-1, t) = u(1, t) = 0
    nu = 0.01 / pi

Solved via the exact Cole-Hopf transformation evaluated with log-sum-exp stabilized
120-node Gauss-Hermite quadrature (Basdevant et al., 1986; Raissi et al., 2019).
Because u(x, 0) = -sin(pi * x) is odd and 2-periodic, the periodic infinite-line
Cole-Hopf integral identically satisfies u(-1, t) = u(1, t) = 0 without artificial
boundary clamping.
"""

from typing import Dict
import numpy as np
from scipy.integrate import solve_ivp


NU_TRUE = 0.01 / np.pi


def burgers_exact_solution(
    x: np.ndarray,
    t: np.ndarray,
    nu: float = NU_TRUE,
    n_quad: int = 120,
) -> np.ndarray:
    """Compute exact 1D Burgers solution u(x, t) on a 2D meshgrid (x: (Nx,), t: (Nt,)).

    Does NOT artificially clamp boundary values so raw numerical accuracy can be audited.
    Returns:
        U: array of shape (Nx, Nt) where U[i, j] = u(x[i], t[j]).
    """
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    U = np.zeros((x.size, t.size), dtype=np.float64)

    z, w = np.polynomial.hermite.hermgauss(n_quad)
    log_w = np.log(w)

    for j, tj in enumerate(t):
        if tj <= 1e-12:
            U[:, j] = -np.sin(np.pi * x)
            continue
        y = x[:, None] - np.sqrt(4.0 * nu * tj) * z[None, :]
        log_k = -np.cos(np.pi * y) / (2.0 * np.pi * nu) + log_w[None, :]
        m = np.max(log_k, axis=1, keepdims=True)
        weights = np.exp(log_k - m)
        num = np.sum(np.sin(np.pi * y) * weights, axis=1)
        den = np.sum(weights, axis=1)
        U[:, j] = -num / den

    return U


def verify_burgers_reference(
    x: np.ndarray,
    t: np.ndarray,
    nu: float = NU_TRUE,
    run_spectral_check: bool = True,
) -> Dict[str, float]:
    """Audit boundary error, initial error, quadrature convergence, and independent PDE check."""
    U120 = burgers_exact_solution(x, t, nu=nu, n_quad=120)
    U160 = burgers_exact_solution(x, t, nu=nu, n_quad=160)

    bc_max_err = float(max(np.abs(U120[0, :]).max(), np.abs(U120[-1, :]).max()))
    ic_max_err = float(np.abs(U120[:, 0] - (-np.sin(np.pi * x))).max())
    quad_max_diff = float(np.abs(U120 - U160).max())

    # Finite-difference PDE residual check on interior grid (2nd-order central)
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    ut = (U120[1:-1, 2:] - U120[1:-1, :-2]) / (2.0 * dt)
    ux = (U120[2:, 1:-1] - U120[:-2, 1:-1]) / (2.0 * dx)
    uxx = (U120[2:, 1:-1] - 2.0 * U120[1:-1, 1:-1] + U120[:-2, 1:-1]) / (dx ** 2)
    u_mid = U120[1:-1, 1:-1]
    fd_res_rms = float(np.sqrt(np.mean((ut + u_mid * ux - nu * uxx) ** 2)))

    report = {
        "raw_bc_max_abs_err": bc_max_err,
        "raw_ic_max_abs_err": ic_max_err,
        "quad_120_vs_160_max_diff": quad_max_diff,
        "fd_interior_pde_rms": fd_res_rms,
    }

    if run_spectral_check:
        # Independent Fourier spectral solver (N=384 periodic modes, Radau stiff integrator)
        n_sp = 384
        x_sp = np.linspace(-1.0, 1.0, n_sp, endpoint=False)
        k = np.fft.fftfreq(n_sp, d=2.0 / n_sp) * 2.0 * np.pi

        def rhs(_ti, u):
            u_hat = np.fft.fft(u)
            ux_s = np.fft.ifft(1j * k * u_hat).real
            uxx_s = np.fft.ifft(-(k ** 2) * u_hat).real
            return -u * ux_s + nu * uxx_s

        t_check = np.linspace(0.0, 1.0, 21)
        sol = solve_ivp(rhs, [0.0, 1.0], -np.sin(np.pi * x_sp), t_eval=t_check, method="Radau", rtol=1e-8, atol=1e-10)
        U_ch = burgers_exact_solution(x_sp, t_check, nu=nu, n_quad=120)
        diff = np.abs(U_ch - sol.y)
        report["spectral_384_rel_l2_diff"] = float(np.linalg.norm(diff) / np.linalg.norm(U_ch))
        report["spectral_384_max_abs_diff"] = float(diff.max())

    return report


if __name__ == "__main__":
    x = np.linspace(-1.0, 1.0, 256)
    t = np.linspace(0.0, 1.0, 101)
    rep = verify_burgers_reference(x, t, run_spectral_check=True)
    for k, v in rep.items():
        print(f"{k}: {v:.3e}")
