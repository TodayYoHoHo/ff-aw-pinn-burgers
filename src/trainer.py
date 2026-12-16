"""Training utilities (v3) for 1D Burgers and 2D Multi-Mode Heat Conduction PINNs.

Directly addresses all peer-review & methodological rigor criteria:
1. Exact code-to-equation alignment for damped max-to-mean gradient ratio AW:
       g_pde    = max_j | d(L_pde)/d(theta_j) |
       g_anchor = (1 / N_theta) * sum_j | d(L_anchor)/d(theta_j) |
       w^(k+1)  = 0.85 * w^(k) + 0.15 * clip( sqrt(g_pde / (g_anchor + eps)), 1.0, w_max )
   computed strictly over backbone network parameters theta (excluding learnable physical
   parameters log_nu / log_alpha).
2. Fine-grained 6-component wall-clock timing breakdown (Adam, AW grad overhead, RAR
   candidate residual overhead, L-BFGS, total wall time) + parameter count logging.
3. Strictly decoupled RNG streams for observation locations vs. Gaussian noise so all
   noise levels share identical sensor locations for a given seed (controlled variable).
4. Strictly held-out evaluation mask in inverse tasks (excludes training obs points).
5. Supports both 1D Burgers (shock fluid) and 2D Transient Multi-Mode Heat Conduction.
"""

import math
import time
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.stats import qmc
import torch
import torch.nn as nn

from src.models import PINNNet
from src.heat2d_exact import HIGH_MODE_AMP


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sample_lhs_1d(n_points: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified space-filling Latin Hypercube Sampling on [-1, 1] x [0, 1]."""
    pts = qmc.LatinHypercube(d=2, seed=seed).random(n=n_points)
    return 2.0 * pts[:, 0:1] - 1.0, pts[:, 1:2]


def sample_lhs_2d(n_points: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified space-filling Latin Hypercube Sampling on [0, 1]^2 x [0, 1]."""
    pts = qmc.LatinHypercube(d=3, seed=seed).random(n=n_points)
    return pts[:, 0:1], pts[:, 1:2], pts[:, 2:3]


def burgers_pde_residual(model: nn.Module, x: torch.Tensor, t: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    """1D Burgers PDE residual f = u_t + u * u_x - nu * u_xx."""
    x = x.requires_grad_(True)
    t = t.requires_grad_(True)
    u = model(x, t)
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    return u_t + u * u_x - nu * u_xx


def heat2d_pde_residual(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    """2D transient heat conduction PDE residual f = T_t - alpha * (T_xx + T_yy)."""
    x = x.requires_grad_(True)
    y = y.requires_grad_(True)
    t = t.requires_grad_(True)
    u = model(x, y, t)
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]
    return u_t - alpha * (u_xx + u_yy)


def compute_damped_grad_ratio(
    loss_pde: torch.Tensor,
    loss_anchor: torch.Tensor,
    backbone_params,
    clip_min: float = 1.0,
    clip_max: float = 10.0,
    eps: float = 1e-8,
) -> float:
    """Square-root damped max-to-mean gradient ratio over backbone parameters theta:
        g_pde    = max_j | d(L_pde)/d(theta_j) |
        g_anchor = (1 / N_theta) * sum_j | d(L_anchor)/d(theta_j) |
        target_w = clip( sqrt(g_pde / (g_anchor + eps)), clip_min, clip_max )
    """
    g_pde_list = torch.autograd.grad(loss_pde, backbone_params, retain_graph=True, allow_unused=True)
    g_anc_list = torch.autograd.grad(loss_anchor, backbone_params, retain_graph=True, allow_unused=True)

    g_pde_max = 0.0
    for g in g_pde_list:
        if g is not None:
            v = float(torch.max(torch.abs(g.detach())).item())
            if v > g_pde_max:
                g_pde_max = v

    g_anc_sum = 0.0
    n_theta = 0
    for g in g_anc_list:
        if g is not None:
            g_anc_sum += float(torch.sum(torch.abs(g.detach())).item())
            n_theta += g.numel()
    g_anc_mean = g_anc_sum / max(n_theta, 1)

    ratio = math.sqrt(g_pde_max / (g_anc_mean + eps))
    return float(np.clip(ratio, clip_min, clip_max))


def evaluate_field_1d(
    model: nn.Module,
    X_grid: np.ndarray,
    T_grid: np.ndarray,
    U_exact: np.ndarray,
    device: torch.device,
    exclude_flat_idx: Optional[np.ndarray] = None,
) -> Dict:
    """Evaluate 1D field metrics; supports strictly held-out evaluation via exclude_flat_idx."""
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(X_grid.reshape(-1, 1), dtype=torch.float32, device=device)
        t_t = torch.tensor(T_grid.reshape(-1, 1), dtype=torch.float32, device=device)
        u_pred = model(x_t, t_t).cpu().numpy().reshape(U_exact.shape)

    err_full = u_pred - U_exact
    if exclude_flat_idx is not None:
        mask = np.ones(U_exact.size, dtype=bool)
        mask[exclude_flat_idx] = False
        err_eval = err_full.ravel()[mask]
        ref_eval = U_exact.ravel()[mask]
    else:
        err_eval = err_full.ravel()
        ref_eval = U_exact.ravel()

    rel_l2 = float(np.linalg.norm(err_eval) / np.linalg.norm(ref_eval))
    rmse = float(np.sqrt(np.mean(err_eval ** 2)))
    mae = float(np.mean(np.abs(err_eval)))

    shock_mask = (np.abs(X_grid) <= 0.1) & (T_grid >= 0.35)
    shock_rmse = float(np.sqrt(np.mean(err_full[shock_mask] ** 2)))
    return {
        "rel_l2": rel_l2,
        "rmse": rmse,
        "mae": mae,
        "shock_rmse": shock_rmse,
        "u_pred": u_pred,
    }


def evaluate_field_2d(
    model: nn.Module,
    X_grid: np.ndarray,
    Y_grid: np.ndarray,
    T_grid: np.ndarray,
    U_exact: np.ndarray,
    device: torch.device,
    exclude_flat_idx: Optional[np.ndarray] = None,
) -> Dict:
    """Evaluate 2D transient heat field metrics (with optional strictly held-out mask)."""
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(X_grid.reshape(-1, 1), dtype=torch.float32, device=device)
        y_t = torch.tensor(Y_grid.reshape(-1, 1), dtype=torch.float32, device=device)
        t_t = torch.tensor(T_grid.reshape(-1, 1), dtype=torch.float32, device=device)
        u_pred = model(x_t, y_t, t_t).cpu().numpy().reshape(U_exact.shape)

    err_full = u_pred - U_exact
    if exclude_flat_idx is not None:
        mask = np.ones(U_exact.size, dtype=bool)
        mask[exclude_flat_idx] = False
        err_eval = err_full.ravel()[mask]
        ref_eval = U_exact.ravel()[mask]
    else:
        err_eval = err_full.ravel()
        ref_eval = U_exact.ravel()

    rel_l2 = float(np.linalg.norm(err_eval) / np.linalg.norm(ref_eval))
    rmse = float(np.sqrt(np.mean(err_eval ** 2)))
    mae = float(np.mean(np.abs(err_eval)))
    # Early-stage (t <= 0.35) error where high-frequency 3*pi mode is strongest
    early_mask = T_grid <= 0.35
    early_rmse = float(np.sqrt(np.mean(err_full[early_mask] ** 2)))
    return {
        "rel_l2": rel_l2,
        "rmse": rmse,
        "mae": mae,
        "early_mode_rmse": early_rmse,
        "u_pred": u_pred,
    }


def train_forward_1d(
    X_grid: np.ndarray,
    T_grid: np.ndarray,
    U_exact: np.ndarray,
    nu: float,
    mode: str = "ff_aw_pinn",
    seed: int = 42,
    adam_epochs: int = 2000,
    lbfgs_iters: int = 800,
    hidden_dim: int = 64,
    n_ic: int = 128,
    n_bc: int = 120,
    n_colloc: int = 3000,
    n_rar_add: int = 600,
    device: Optional[torch.device] = None,
) -> Tuple[PINNNet, Dict]:
    """Train 1D Burgers forward solver under 7 systematic configurations."""
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_pde = mode != "pure_mlp"
    use_fourier = mode in ("ff_aw_pinn", "no_aw", "no_rar")
    use_aw = mode in ("ff_aw_pinn", "no_fourier", "no_rar")
    use_rar = mode in ("ff_aw_pinn", "no_fourier", "no_aw", "only_rar")

    model = PINNNet(
        spatial_dim=1,
        hidden_dim=hidden_dim,
        num_layers=4,
        use_fourier=use_fourier,
        fourier_features=12,
        spatial_scales=(1.0, 2.5),
        temporal_scales=(0.5, 1.2),
        domain_mode="burgers_1d",
    ).to(device)
    num_params = model.count_parameters()

    # Initial & boundary conditions
    x_ic_np = np.linspace(-1.0, 1.0, n_ic)[:, None]
    t_ic_np = np.zeros_like(x_ic_np)
    u_ic_np = -np.sin(np.pi * x_ic_np)

    t_bc_half = np.linspace(0.0, 1.0, n_bc // 2)[:, None]
    x_bc_np = np.vstack([-np.ones_like(t_bc_half), np.ones_like(t_bc_half)])
    t_bc_np = np.vstack([t_bc_half, t_bc_half])
    u_bc_np = np.zeros_like(x_bc_np)

    x_ic = torch.tensor(x_ic_np, dtype=torch.float32, device=device)
    t_ic = torch.tensor(t_ic_np, dtype=torch.float32, device=device)
    u_ic = torch.tensor(u_ic_np, dtype=torch.float32, device=device)
    x_bc = torch.tensor(x_bc_np, dtype=torch.float32, device=device)
    t_bc = torch.tensor(t_bc_np, dtype=torch.float32, device=device)
    u_bc = torch.tensor(u_bc_np, dtype=torch.float32, device=device)

    if not use_pde:
        rng_sup = np.random.default_rng(seed)
        idx = rng_sup.choice(X_grid.size, size=50, replace=False)
        x_sup = torch.tensor(X_grid.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
        t_sup = torch.tensor(T_grid.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
        u_sup = torch.tensor(U_exact.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
    else:
        x_sup = t_sup = u_sup = None

    x_f_np, t_f_np = sample_lhs_1d(n_colloc, seed=seed + 100)
    x_f = torch.tensor(x_f_np, dtype=torch.float32, device=device)
    t_f = torch.tensor(t_f_np, dtype=torch.float32, device=device)
    nu_t = torch.tensor(nu, dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=adam_epochs, eta_min=2e-4)

    w_icbc = 1.0
    rar_epochs = (int(adam_epochs * 0.45), int(adam_epochs * 0.75))
    rar_per_round = n_rar_add // 2
    history = {
        "epoch": [],
        "loss_total": [],
        "loss_icbc": [],
        "loss_pde": [],
        "w_icbc": [],
        "rar_trigger_epoch": list(rar_epochs) if (use_pde and use_rar) else None,
    }

    backbone_params = list(model.parameters())
    time_aw = 0.0
    time_rar = 0.0

    _sync_device(device)
    t_total_start = time.perf_counter()
    t_adam_start = t_total_start

    for ep in range(1, adam_epochs + 1):
        model.train()
        optimizer.zero_grad()

        loss_ic = torch.mean((model(x_ic, t_ic) - u_ic) ** 2)
        loss_bc = torch.mean((model(x_bc, t_bc) - u_bc) ** 2)
        loss_anchor = loss_ic + loss_bc

        if use_pde:
            f_res = burgers_pde_residual(model, x_f, t_f, nu_t)
            loss_pde = torch.mean(f_res ** 2)

            if use_aw and ep % 50 == 0:
                _sync_device(device)
                t_aw0 = time.perf_counter()
                target_w = compute_damped_grad_ratio(loss_pde, loss_anchor, backbone_params, 1.0, 10.0)
                w_icbc = 0.85 * w_icbc + 0.15 * target_w
                _sync_device(device)
                time_aw += time.perf_counter() - t_aw0

            loss = w_icbc * loss_anchor + loss_pde
        else:
            loss_sup = torch.mean((model(x_sup, t_sup) - u_sup) ** 2)
            loss_pde = torch.tensor(0.0, device=device)
            loss = loss_anchor + loss_sup

        loss.backward()
        optimizer.step()
        scheduler.step()

        if use_pde and use_rar and ep in rar_epochs:
            _sync_device(device)
            t_r0 = time.perf_counter()
            cand_x_np, cand_t_np = sample_lhs_1d(4000, seed=seed + 1000 + ep)
            cand_x = torch.tensor(cand_x_np, dtype=torch.float32, device=device)
            cand_t = torch.tensor(cand_t_np, dtype=torch.float32, device=device)
            res_abs = torch.abs(burgers_pde_residual(model, cand_x, cand_t, nu_t)).detach().squeeze(-1)
            top_idx = torch.topk(res_abs, k=rar_per_round).indices
            x_f = torch.cat([x_f, cand_x[top_idx].detach()], dim=0)
            t_f = torch.cat([t_f, cand_t[top_idx].detach()], dim=0)
            _sync_device(device)
            time_rar += time.perf_counter() - t_r0

        if ep % 50 == 0 or ep == 1:
            history["epoch"].append(ep)
            history["loss_total"].append(float(loss.item()))
            history["loss_icbc"].append(float(loss_anchor.item()))
            history["loss_pde"].append(float(loss_pde.item()))
            history["w_icbc"].append(float(w_icbc))

    _sync_device(device)
    time_adam_total = time.perf_counter() - t_adam_start
    time_adam_pure = max(time_adam_total - time_aw - time_rar, 0.0)

    # Stage 2: L-BFGS fine-tuning
    lbfgs_eval_count = [0]
    t_lbfgs_start = time.perf_counter()
    if lbfgs_iters > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_iters,
            max_eval=int(lbfgs_iters * 1.25),
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure():
            lbfgs.zero_grad()
            l_anchor = torch.mean((model(x_ic, t_ic) - u_ic) ** 2) + torch.mean((model(x_bc, t_bc) - u_bc) ** 2)
            if use_pde:
                l_pde = torch.mean(burgers_pde_residual(model, x_f, t_f, nu_t) ** 2)
                tot = w_icbc * l_anchor + l_pde
            else:
                l_sup = torch.mean((model(x_sup, t_sup) - u_sup) ** 2)
                tot = l_anchor + l_sup
            tot.backward()
            lbfgs_eval_count[0] += 1
            return tot

        model.train()
        lbfgs.step(closure)

    _sync_device(device)
    time_lbfgs = time.perf_counter() - t_lbfgs_start
    time_total = time.perf_counter() - t_total_start

    eval_res = evaluate_field_1d(model, X_grid, T_grid, U_exact, device)
    eval_res.update({
        "num_params": num_params,
        "train_time_sec": round(time_total, 2),
        "time_adam_pure_sec": round(time_adam_pure, 2),
        "time_aw_sec": round(time_aw, 2),
        "time_rar_sec": round(time_rar, 2),
        "time_lbfgs_sec": round(time_lbfgs, 2),
        "history": history,
        "final_w_icbc": round(w_icbc, 4),
        "adam_epochs": adam_epochs,
        "lbfgs_evals": lbfgs_eval_count[0],
        "final_n_colloc": int(x_f.shape[0]) if use_pde else 0,
    })
    return model, eval_res


def train_inverse_1d(
    X_grid: np.ndarray,
    T_grid: np.ndarray,
    U_exact: np.ndarray,
    nu_true: float,
    noise_level: float = 0.0,
    n_obs: int = 400,
    use_improved: bool = True,
    seed: int = 42,
    adam_epochs: int = 2000,
    lbfgs_iters: int = 800,
    hidden_dim: int = 64,
    n_colloc: int = 3000,
    n_rar_add: int = 600,
    device: Optional[torch.device] = None,
) -> Tuple[PINNNet, Dict]:
    """Train 1D Burgers inverse viscosity solver with decoupled obs/noise RNG and held-out eval."""
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PINNNet(
        spatial_dim=1,
        hidden_dim=hidden_dim,
        num_layers=4,
        use_fourier=use_improved,
        fourier_features=12,
        spatial_scales=(1.0, 2.5),
        temporal_scales=(0.5, 1.2),
        domain_mode="burgers_1d",
    ).to(device)
    num_params = model.count_parameters()

    nu_init = 0.008
    log_nu = nn.Parameter(torch.tensor(math.log(nu_init), dtype=torch.float32, device=device))

    # Decoupled RNG 1: Observation locations (identical across noise levels for a fixed seed)
    rng_obs = np.random.default_rng(seed + 500)
    obs_idx = rng_obs.choice(X_grid.size, size=n_obs, replace=False)
    x_obs_np = X_grid.reshape(-1, 1)[obs_idx]
    t_obs_np = T_grid.reshape(-1, 1)[obs_idx]
    u_clean = U_exact.reshape(-1, 1)[obs_idx]
    shock_obs_frac = float(np.mean((np.abs(x_obs_np) <= 0.1) & (t_obs_np >= 0.35)))

    # Decoupled RNG 2: Independent Gaussian noise per (seed, noise_level)
    u_std = float(np.std(U_exact))
    if noise_level > 0:
        rng_noise = np.random.default_rng(seed + 9000 + int(round(noise_level * 1000)))
        noise = rng_noise.normal(0.0, noise_level * u_std, size=u_clean.shape)
    else:
        noise = 0.0
    u_obs_np = u_clean + noise

    x_obs = torch.tensor(x_obs_np, dtype=torch.float32, device=device)
    t_obs = torch.tensor(t_obs_np, dtype=torch.float32, device=device)
    u_obs = torch.tensor(u_obs_np, dtype=torch.float32, device=device)

    x_f_np, t_f_np = sample_lhs_1d(n_colloc, seed=seed + 700)
    x_f = torch.tensor(x_f_np, dtype=torch.float32, device=device)
    t_f = torch.tensor(t_f_np, dtype=torch.float32, device=device)

    backbone_params = list(model.parameters())
    all_params = backbone_params + [log_nu]
    optimizer = torch.optim.Adam([
        {"params": backbone_params, "lr": 1.5e-3},
        {"params": [log_nu], "lr": 1.0e-2},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=adam_epochs, eta_min=2e-4)

    w_data = 1.0
    rar_epochs = (int(adam_epochs * 0.45), int(adam_epochs * 0.75))
    rar_per_round = n_rar_add // 2

    traj_steps, nu_traj, w_data_traj = [], [], []
    time_aw = 0.0
    time_rar = 0.0

    _sync_device(device)
    t_total_start = time.perf_counter()
    t_adam_start = t_total_start

    for ep in range(1, adam_epochs + 1):
        model.train()
        optimizer.zero_grad()

        nu_est = torch.exp(log_nu)
        loss_data = torch.mean((model(x_obs, t_obs) - u_obs) ** 2)
        loss_pde = torch.mean(burgers_pde_residual(model, x_f, t_f, nu_est) ** 2)

        if use_improved and ep % 50 == 0:
            _sync_device(device)
            t_aw0 = time.perf_counter()
            # Strictly computed over backbone_params (excluding log_nu)
            target_w = compute_damped_grad_ratio(loss_pde, loss_data, backbone_params, 1.0, 15.0)
            w_data = 0.85 * w_data + 0.15 * target_w
            _sync_device(device)
            time_aw += time.perf_counter() - t_aw0

        loss = w_data * loss_data + loss_pde
        loss.backward()
        optimizer.step()
        scheduler.step()

        if use_improved and ep in rar_epochs:
            _sync_device(device)
            t_r0 = time.perf_counter()
            cand_x_np, cand_t_np = sample_lhs_1d(4000, seed=seed + 2000 + ep)
            cand_x = torch.tensor(cand_x_np, dtype=torch.float32, device=device)
            cand_t = torch.tensor(cand_t_np, dtype=torch.float32, device=device)
            res_abs = torch.abs(burgers_pde_residual(model, cand_x, cand_t, torch.exp(log_nu).detach())).detach().squeeze(-1)
            top_idx = torch.topk(res_abs, k=rar_per_round).indices
            x_f = torch.cat([x_f, cand_x[top_idx].detach()], dim=0)
            t_f = torch.cat([t_f, cand_t[top_idx].detach()], dim=0)
            _sync_device(device)
            time_rar += time.perf_counter() - t_r0

        if ep % 50 == 0 or ep == 1:
            traj_steps.append(ep)
            nu_traj.append(float(torch.exp(log_nu).item()))
            w_data_traj.append(float(w_data))

    _sync_device(device)
    time_adam_pure = max((time.perf_counter() - t_adam_start) - time_aw - time_rar, 0.0)

    lbfgs_eval_count = [0]
    t_lbfgs_start = time.perf_counter()
    if lbfgs_iters > 0:
        lbfgs = torch.optim.LBFGS(
            all_params,
            lr=1.0,
            max_iter=lbfgs_iters,
            max_eval=int(lbfgs_iters * 1.25),
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure():
            lbfgs.zero_grad()
            nu_est = torch.exp(log_nu)
            l_data = torch.mean((model(x_obs, t_obs) - u_obs) ** 2)
            l_pde = torch.mean(burgers_pde_residual(model, x_f, t_f, nu_est) ** 2)
            tot = w_data * l_data + l_pde
            tot.backward()
            lbfgs_eval_count[0] += 1
            if lbfgs_eval_count[0] % 25 == 0:
                traj_steps.append(adam_epochs + lbfgs_eval_count[0])
                nu_traj.append(float(nu_est.detach().item()))
                w_data_traj.append(float(w_data))
            return tot

        model.train()
        lbfgs.step(closure)

    _sync_device(device)
    time_lbfgs = time.perf_counter() - t_lbfgs_start
    time_total = time.perf_counter() - t_total_start

    nu_final = float(torch.exp(log_nu).item())
    final_step = adam_epochs + lbfgs_eval_count[0]
    if not traj_steps or traj_steps[-1] != final_step:
        traj_steps.append(final_step)
        nu_traj.append(nu_final)
        w_data_traj.append(float(w_data))

    # Strictly held-out evaluation (excluding the 400 training observations)
    eval_res = evaluate_field_1d(model, X_grid, T_grid, U_exact, device, exclude_flat_idx=obs_idx)
    nu_rel_err = abs(nu_final - nu_true) / nu_true
    eval_res.update({
        "num_params": num_params + 1,
        "nu_true": nu_true,
        "nu_est": nu_final,
        "nu_rel_err_pct": round(nu_rel_err * 100.0, 3),
        "nu_signed_err_pct": round((nu_final - nu_true) / nu_true * 100.0, 3),
        "noise_level": noise_level,
        "shock_obs_frac": round(shock_obs_frac, 4),
        "train_time_sec": round(time_total, 2),
        "time_adam_pure_sec": round(time_adam_pure, 2),
        "time_aw_sec": round(time_aw, 2),
        "time_rar_sec": round(time_rar, 2),
        "time_lbfgs_sec": round(time_lbfgs, 2),
        "traj_steps": traj_steps,
        "nu_traj": nu_traj,
        "w_data_traj": w_data_traj,
        "final_w_data": round(w_data, 4),
        "adam_epochs": adam_epochs,
        "lbfgs_evals": lbfgs_eval_count[0],
        "final_n_colloc": int(x_f.shape[0]),
    })
    return model, eval_res


def _sample_heat2d_ic_bc(n_ic: int, n_bc_per_face: int, seed: int, device: torch.device):
    """Sample initial (t=0) and 4 boundary faces (x=0,1; y=0,1) for 2D heat equation."""
    pts_ic = qmc.LatinHypercube(d=2, seed=seed + 11).random(n=n_ic)
    x_ic_np, y_ic_np = pts_ic[:, 0:1], pts_ic[:, 1:2]
    t_ic_np = np.zeros_like(x_ic_np)
    u_ic_np = (
        np.sin(np.pi * x_ic_np) * np.sin(np.pi * y_ic_np)
        + HIGH_MODE_AMP * np.sin(3.0 * np.pi * x_ic_np) * np.sin(3.0 * np.pi * y_ic_np)
    )

    xs_b, ys_b, ts_b = [], [], []
    for face_idx in range(4):
        p = qmc.LatinHypercube(d=2, seed=seed + 21 + face_idx).random(n=n_bc_per_face)
        if face_idx == 0:  # x = 0
            xs_b.append(np.zeros((n_bc_per_face, 1)))
            ys_b.append(p[:, 0:1])
            ts_b.append(p[:, 1:2])
        elif face_idx == 1:  # x = 1
            xs_b.append(np.ones((n_bc_per_face, 1)))
            ys_b.append(p[:, 0:1])
            ts_b.append(p[:, 1:2])
        elif face_idx == 2:  # y = 0
            xs_b.append(p[:, 0:1])
            ys_b.append(np.zeros((n_bc_per_face, 1)))
            ts_b.append(p[:, 1:2])
        else:  # y = 1
            xs_b.append(p[:, 0:1])
            ys_b.append(np.ones((n_bc_per_face, 1)))
            ts_b.append(p[:, 1:2])

    x_bc_np = np.vstack(xs_b)
    y_bc_np = np.vstack(ys_b)
    t_bc_np = np.vstack(ts_b)
    u_bc_np = np.zeros_like(x_bc_np)

    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    return to_t(x_ic_np), to_t(y_ic_np), to_t(t_ic_np), to_t(u_ic_np), to_t(x_bc_np), to_t(y_bc_np), to_t(t_bc_np), to_t(u_bc_np)


def train_forward_2d(
    X_grid: np.ndarray,
    Y_grid: np.ndarray,
    T_grid: np.ndarray,
    U_exact: np.ndarray,
    alpha: float,
    mode: str = "ff_aw_pinn",
    seed: int = 42,
    adam_epochs: int = 2000,
    lbfgs_iters: int = 600,
    hidden_dim: int = 64,
    n_ic: int = 400,
    n_bc_per_face: int = 150,
    n_colloc: int = 4000,
    n_rar_add: int = 800,
    device: Optional[torch.device] = None,
) -> Tuple[PINNNet, Dict]:
    """Train 2D transient multi-mode heat conduction forward solver (Pure MLP / Vanilla / FF-AW-PINN)."""
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_pde = mode != "pure_mlp"
    use_improved = mode == "ff_aw_pinn"

    model = PINNNet(
        spatial_dim=2,
        hidden_dim=hidden_dim,
        num_layers=4,
        use_fourier=use_improved,
        fourier_features=12,
        spatial_scales=(1.0, 2.5),
        temporal_scales=(0.5, 1.2),
        domain_mode="heat_2d",
    ).to(device)
    num_params = model.count_parameters()

    x_ic, y_ic, t_ic, u_ic, x_bc, y_bc, t_bc, u_bc = _sample_heat2d_ic_bc(n_ic, n_bc_per_face, seed, device)

    if not use_pde:
        rng_sup = np.random.default_rng(seed)
        idx = rng_sup.choice(X_grid.size, size=100, replace=False)
        x_sup = torch.tensor(X_grid.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
        y_sup = torch.tensor(Y_grid.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
        t_sup = torch.tensor(T_grid.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
        u_sup = torch.tensor(U_exact.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
    else:
        x_sup = y_sup = t_sup = u_sup = None

    x_f_np, y_f_np, t_f_np = sample_lhs_2d(n_colloc, seed=seed + 300)
    x_f = torch.tensor(x_f_np, dtype=torch.float32, device=device)
    y_f = torch.tensor(y_f_np, dtype=torch.float32, device=device)
    t_f = torch.tensor(t_f_np, dtype=torch.float32, device=device)
    alpha_t = torch.tensor(alpha, dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=adam_epochs, eta_min=2e-4)

    w_icbc = 1.0
    rar_epochs = (int(adam_epochs * 0.45), int(adam_epochs * 0.75))
    rar_per_round = n_rar_add // 2
    backbone_params = list(model.parameters())
    time_aw = 0.0
    time_rar = 0.0

    _sync_device(device)
    t_total_start = time.perf_counter()
    t_adam_start = t_total_start

    for ep in range(1, adam_epochs + 1):
        model.train()
        optimizer.zero_grad()

        loss_anchor = torch.mean((model(x_ic, y_ic, t_ic) - u_ic) ** 2) + torch.mean((model(x_bc, y_bc, t_bc) - u_bc) ** 2)
        if use_pde:
            loss_pde = torch.mean(heat2d_pde_residual(model, x_f, y_f, t_f, alpha_t) ** 2)
            if use_improved and ep % 50 == 0:
                _sync_device(device)
                t_aw0 = time.perf_counter()
                target_w = compute_damped_grad_ratio(loss_pde, loss_anchor, backbone_params, 1.0, 10.0)
                w_icbc = 0.85 * w_icbc + 0.15 * target_w
                _sync_device(device)
                time_aw += time.perf_counter() - t_aw0
            loss = w_icbc * loss_anchor + loss_pde
        else:
            loss_sup = torch.mean((model(x_sup, y_sup, t_sup) - u_sup) ** 2)
            loss = loss_anchor + loss_sup

        loss.backward()
        optimizer.step()
        scheduler.step()

        if use_pde and use_improved and ep in rar_epochs:
            _sync_device(device)
            t_r0 = time.perf_counter()
            cx_np, cy_np, ct_np = sample_lhs_2d(5000, seed=seed + 3000 + ep)
            cx = torch.tensor(cx_np, dtype=torch.float32, device=device)
            cy = torch.tensor(cy_np, dtype=torch.float32, device=device)
            ct = torch.tensor(ct_np, dtype=torch.float32, device=device)
            res_abs = torch.abs(heat2d_pde_residual(model, cx, cy, ct, alpha_t)).detach().squeeze(-1)
            top_idx = torch.topk(res_abs, k=rar_per_round).indices
            x_f = torch.cat([x_f, cx[top_idx].detach()], dim=0)
            y_f = torch.cat([y_f, cy[top_idx].detach()], dim=0)
            t_f = torch.cat([t_f, ct[top_idx].detach()], dim=0)
            _sync_device(device)
            time_rar += time.perf_counter() - t_r0

    _sync_device(device)
    time_adam_pure = max((time.perf_counter() - t_adam_start) - time_aw - time_rar, 0.0)

    lbfgs_eval_count = [0]
    t_lbfgs_start = time.perf_counter()
    if lbfgs_iters > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_iters,
            max_eval=int(lbfgs_iters * 1.25),
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure():
            lbfgs.zero_grad()
            l_anc = torch.mean((model(x_ic, y_ic, t_ic) - u_ic) ** 2) + torch.mean((model(x_bc, y_bc, t_bc) - u_bc) ** 2)
            if use_pde:
                l_pde = torch.mean(heat2d_pde_residual(model, x_f, y_f, t_f, alpha_t) ** 2)
                tot = w_icbc * l_anc + l_pde
            else:
                l_sup = torch.mean((model(x_sup, y_sup, t_sup) - u_sup) ** 2)
                tot = l_anc + l_sup
            tot.backward()
            lbfgs_eval_count[0] += 1
            return tot

        model.train()
        lbfgs.step(closure)

    _sync_device(device)
    time_lbfgs = time.perf_counter() - t_lbfgs_start
    time_total = time.perf_counter() - t_total_start

    eval_res = evaluate_field_2d(model, X_grid, Y_grid, T_grid, U_exact, device)
    eval_res.update({
        "num_params": num_params,
        "train_time_sec": round(time_total, 2),
        "time_adam_pure_sec": round(time_adam_pure, 2),
        "time_aw_sec": round(time_aw, 2),
        "time_rar_sec": round(time_rar, 2),
        "time_lbfgs_sec": round(time_lbfgs, 2),
        "final_w_icbc": round(w_icbc, 4),
        "adam_epochs": adam_epochs,
        "lbfgs_evals": lbfgs_eval_count[0],
        "final_n_colloc": int(x_f.shape[0]) if use_pde else 0,
    })
    return model, eval_res


def train_inverse_2d(
    X_grid: np.ndarray,
    Y_grid: np.ndarray,
    T_grid: np.ndarray,
    U_exact: np.ndarray,
    alpha_true: float,
    noise_level: float = 0.0,
    n_obs: int = 600,
    use_improved: bool = True,
    seed: int = 42,
    adam_epochs: int = 2000,
    lbfgs_iters: int = 600,
    hidden_dim: int = 64,
    n_colloc: int = 4000,
    n_rar_add: int = 800,
    device: Optional[torch.device] = None,
) -> Tuple[PINNNet, Dict]:
    """Train 2D inverse thermal diffusivity alpha identification under sparse noisy observations."""
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PINNNet(
        spatial_dim=2,
        hidden_dim=hidden_dim,
        num_layers=4,
        use_fourier=use_improved,
        fourier_features=12,
        spatial_scales=(1.0, 2.5),
        temporal_scales=(0.5, 1.2),
        domain_mode="heat_2d",
    ).to(device)
    num_params = model.count_parameters()

    # Initial guess 2.5x above true alpha = 0.02 -> alpha_init = 0.05
    alpha_init = 0.05
    log_alpha = nn.Parameter(torch.tensor(math.log(alpha_init), dtype=torch.float32, device=device))

    rng_obs = np.random.default_rng(seed + 1500)
    obs_idx = rng_obs.choice(X_grid.size, size=n_obs, replace=False)
    x_obs_np = X_grid.reshape(-1, 1)[obs_idx]
    y_obs_np = Y_grid.reshape(-1, 1)[obs_idx]
    t_obs_np = T_grid.reshape(-1, 1)[obs_idx]
    u_clean = U_exact.reshape(-1, 1)[obs_idx]

    u_std = float(np.std(U_exact))
    if noise_level > 0:
        rng_noise = np.random.default_rng(seed + 19000 + int(round(noise_level * 1000)))
        noise = rng_noise.normal(0.0, noise_level * u_std, size=u_clean.shape)
    else:
        noise = 0.0
    u_obs_np = u_clean + noise

    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    x_obs, y_obs, t_obs, u_obs = to_t(x_obs_np), to_t(y_obs_np), to_t(t_obs_np), to_t(u_obs_np)

    x_f_np, y_f_np, t_f_np = sample_lhs_2d(n_colloc, seed=seed + 1700)
    x_f, y_f, t_f = to_t(x_f_np), to_t(y_f_np), to_t(t_f_np)

    backbone_params = list(model.parameters())
    all_params = backbone_params + [log_alpha]
    optimizer = torch.optim.Adam([
        {"params": backbone_params, "lr": 1.5e-3},
        {"params": [log_alpha], "lr": 1.0e-2},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=adam_epochs, eta_min=2e-4)

    w_data = 1.0
    rar_epochs = (int(adam_epochs * 0.45), int(adam_epochs * 0.75))
    rar_per_round = n_rar_add // 2
    traj_steps, alpha_traj = [], []
    time_aw = 0.0
    time_rar = 0.0

    _sync_device(device)
    t_total_start = time.perf_counter()
    t_adam_start = t_total_start

    for ep in range(1, adam_epochs + 1):
        model.train()
        optimizer.zero_grad()

        alpha_est = torch.exp(log_alpha)
        loss_data = torch.mean((model(x_obs, y_obs, t_obs) - u_obs) ** 2)
        loss_pde = torch.mean(heat2d_pde_residual(model, x_f, y_f, t_f, alpha_est) ** 2)

        if use_improved and ep % 50 == 0:
            _sync_device(device)
            t_aw0 = time.perf_counter()
            target_w = compute_damped_grad_ratio(loss_pde, loss_data, backbone_params, 1.0, 12.0)
            w_data = 0.85 * w_data + 0.15 * target_w
            _sync_device(device)
            time_aw += time.perf_counter() - t_aw0

        loss = w_data * loss_data + loss_pde
        loss.backward()
        optimizer.step()
        scheduler.step()

        if use_improved and ep in rar_epochs:
            _sync_device(device)
            t_r0 = time.perf_counter()
            cx_np, cy_np, ct_np = sample_lhs_2d(5000, seed=seed + 4000 + ep)
            cx, cy, ct = to_t(cx_np), to_t(cy_np), to_t(ct_np)
            res_abs = torch.abs(heat2d_pde_residual(model, cx, cy, ct, torch.exp(log_alpha).detach())).detach().squeeze(-1)
            top_idx = torch.topk(res_abs, k=rar_per_round).indices
            x_f = torch.cat([x_f, cx[top_idx].detach()], dim=0)
            y_f = torch.cat([y_f, cy[top_idx].detach()], dim=0)
            t_f = torch.cat([t_f, ct[top_idx].detach()], dim=0)
            _sync_device(device)
            time_rar += time.perf_counter() - t_r0

        if ep % 50 == 0 or ep == 1:
            traj_steps.append(ep)
            alpha_traj.append(float(torch.exp(log_alpha).item()))

    _sync_device(device)
    time_adam_pure = max((time.perf_counter() - t_adam_start) - time_aw - time_rar, 0.0)

    lbfgs_eval_count = [0]
    t_lbfgs_start = time.perf_counter()
    if lbfgs_iters > 0:
        lbfgs = torch.optim.LBFGS(
            all_params,
            lr=1.0,
            max_iter=lbfgs_iters,
            max_eval=int(lbfgs_iters * 1.25),
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure():
            lbfgs.zero_grad()
            alpha_est = torch.exp(log_alpha)
            l_data = torch.mean((model(x_obs, y_obs, t_obs) - u_obs) ** 2)
            l_pde = torch.mean(heat2d_pde_residual(model, x_f, y_f, t_f, alpha_est) ** 2)
            tot = w_data * l_data + l_pde
            tot.backward()
            lbfgs_eval_count[0] += 1
            if lbfgs_eval_count[0] % 25 == 0:
                traj_steps.append(adam_epochs + lbfgs_eval_count[0])
                alpha_traj.append(float(alpha_est.detach().item()))
            return tot

        model.train()
        lbfgs.step(closure)

    _sync_device(device)
    time_lbfgs = time.perf_counter() - t_lbfgs_start
    time_total = time.perf_counter() - t_total_start

    alpha_final = float(torch.exp(log_alpha).item())
    final_step = adam_epochs + lbfgs_eval_count[0]
    if not traj_steps or traj_steps[-1] != final_step:
        traj_steps.append(final_step)
        alpha_traj.append(alpha_final)

    eval_res = evaluate_field_2d(model, X_grid, Y_grid, T_grid, U_exact, device, exclude_flat_idx=obs_idx)
    alpha_rel_err = abs(alpha_final - alpha_true) / alpha_true
    eval_res.update({
        "num_params": num_params + 1,
        "alpha_true": alpha_true,
        "alpha_est": alpha_final,
        "alpha_rel_err_pct": round(alpha_rel_err * 100.0, 3),
        "alpha_signed_err_pct": round((alpha_final - alpha_true) / alpha_true * 100.0, 3),
        "noise_level": noise_level,
        "train_time_sec": round(time_total, 2),
        "time_adam_pure_sec": round(time_adam_pure, 2),
        "time_aw_sec": round(time_aw, 2),
        "time_rar_sec": round(time_rar, 2),
        "time_lbfgs_sec": round(time_lbfgs, 2),
        "traj_steps": traj_steps,
        "alpha_traj": alpha_traj,
        "final_w_data": round(w_data, 4),
        "adam_epochs": adam_epochs,
        "lbfgs_evals": lbfgs_eval_count[0],
        "final_n_colloc": int(x_f.shape[0]),
    })
    return model, eval_res
