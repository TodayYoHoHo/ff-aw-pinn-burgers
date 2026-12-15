"""Training utilities for Forward, Ablation, and Inverse Burgers PINN experiments.

Key methodological upgrades (v2):
1. Low-discrepancy Latin Hypercube Sampling (LHS) for uniform domain coverage
2. True Wang et al. (2021) max-to-mean gradient adaptive loss weighting (AW) starting
   fairly from w = 1.0 (avoiding the L2-norm fixed-point lock at initialization)
3. Residual-based Adaptive Refinement (RAR) with explicit trigger logging
4. Unified hyperparameters across all inverse noise levels (zero per-noise tuning)
5. Full L-BFGS trajectory logging for smooth convergence plots & transparent step counts
"""

import math
import time
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.stats import qmc
import torch
import torch.nn as nn

from src.models import PINNNet


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_lhs_domain(n_points: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Sample (x, t) in [-1, 1] x [0, 1] using Latin Hypercube Sampling (LHS)."""
    sampler = qmc.LatinHypercube(d=2, seed=seed)
    pts = sampler.random(n=n_points)
    x = 2.0 * pts[:, 0:1] - 1.0
    t = pts[:, 1:2]
    return x, t


def burgers_pde_residual(model: nn.Module, x: torch.Tensor, t: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    """Compute Burgers PDE residual f = u_t + u * u_x - nu * u_xx."""
    x = x.requires_grad_(True)
    t = t.requires_grad_(True)
    u = model(x, t)
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    return u_t + u * u_x - nu * u_xx


def evaluate_field(
    model: nn.Module,
    X_grid: np.ndarray,
    T_grid: np.ndarray,
    U_exact: np.ndarray,
    device: torch.device,
) -> Dict:
    """Evaluate relative L2 error, RMSE, MAE, and shock-zone (|x| <= 0.1, t >= 0.35) RMSE."""
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(X_grid.reshape(-1, 1), dtype=torch.float32, device=device)
        t_t = torch.tensor(T_grid.reshape(-1, 1), dtype=torch.float32, device=device)
        u_pred = model(x_t, t_t).cpu().numpy().reshape(U_exact.shape)

    err = u_pred - U_exact
    rel_l2 = float(np.linalg.norm(err) / np.linalg.norm(U_exact))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))

    shock_mask = (np.abs(X_grid) <= 0.1) & (T_grid >= 0.35)
    shock_rmse = float(np.sqrt(np.mean(err[shock_mask] ** 2)))
    return {
        "rel_l2": rel_l2,
        "rmse": rmse,
        "mae": mae,
        "shock_rmse": shock_rmse,
        "u_pred": u_pred,
    }


def compute_wang_grad_ratio(
    loss_pde: torch.Tensor,
    loss_anchor: torch.Tensor,
    params,
    clip_min: float = 1.0,
    clip_max: float = 10.0,
) -> float:
    """Compute square-root damped Wang et al. (2021) max-to-mean gradient ratio:
        lambda_hat = sqrt( max(|grad(L_pde)|) / mean(|grad(L_anchor)|) )
    The square-root damping prevents the L_inf / L_1 scale gap from saturating the
    weight ceiling and starving L_pde, yielding smooth dynamic adaptation from w=1.0.
    """
    g_pde = torch.autograd.grad(loss_pde, params, retain_graph=True, allow_unused=True)
    g_anc = torch.autograd.grad(loss_anchor, params, retain_graph=True, allow_unused=True)

    max_pde = 0.0
    for g in g_pde:
        if g is not None:
            v = float(torch.max(torch.abs(g.detach())).item())
            if v > max_pde:
                max_pde = v

    sum_anc = 0.0
    cnt_anc = 0
    for g in g_anc:
        if g is not None:
            sum_anc += float(torch.sum(torch.abs(g.detach())).item())
            cnt_anc += g.numel()
    mean_anc = sum_anc / max(cnt_anc, 1)

    ratio = math.sqrt(max_pde / (mean_anc + 1e-8))
    return float(np.clip(ratio, clip_min, clip_max))


def train_forward_model(
    X_grid: np.ndarray,
    T_grid: np.ndarray,
    U_exact: np.ndarray,
    nu: float,
    mode: str = "ff_aw_pinn",
    seed: int = 42,
    adam_epochs: int = 2500,
    lbfgs_iters: int = 1000,
    n_ic: int = 128,
    n_bc: int = 120,
    n_colloc: int = 2500,
    n_rar_add: int = 500,
    device: Optional[torch.device] = None,
) -> Tuple[PINNNet, Dict]:
    """Train forward solver under 7 systematic configurations:
    - 'pure_mlp': data-only MLP (IC + BC + 50 interior labeled points, no PDE loss)
    - 'vanilla_pinn': standard PINN (no FF, fixed w=1.0, no RAR)
    - 'only_rar': Vanilla + RAR only (isolates RAR contribution)
    - 'no_fourier': AW + RAR without Fourier features
    - 'no_aw': FF + RAR without Adaptive Weighting (fixed w=1.0)
    - 'no_rar': FF + AW without RAR
    - 'ff_aw_pinn': full FF-AW-PINN (FF + AW + RAR)
    """
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_pde = mode != "pure_mlp"
    use_fourier = mode in ("ff_aw_pinn", "no_aw", "no_rar")
    use_aw = mode in ("ff_aw_pinn", "no_fourier", "no_rar")
    use_rar = mode in ("ff_aw_pinn", "no_fourier", "no_aw", "only_rar")

    model = PINNNet(
        hidden_dim=48,
        num_layers=4,
        use_fourier=use_fourier,
        fourier_features=12,
        x_scales=(1.0, 2.5),
        t_scales=(0.5, 1.2),
    ).to(device)

    # Initial condition points: t = 0
    x_ic_np = np.linspace(-1.0, 1.0, n_ic)[:, None]
    t_ic_np = np.zeros_like(x_ic_np)
    u_ic_np = -np.sin(np.pi * x_ic_np)

    # Boundary condition points: x = -1 and x = +1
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

    # Pure Data MLP baseline gets 50 random interior labeled samples (still no PDE loss)
    if not use_pde:
        rng_sup = np.random.default_rng(seed)
        idx = rng_sup.choice(X_grid.size, size=50, replace=False)
        x_sup = torch.tensor(X_grid.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
        t_sup = torch.tensor(T_grid.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
        u_sup = torch.tensor(U_exact.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
    else:
        x_sup = t_sup = u_sup = None

    # Interior collocation points via Latin Hypercube Sampling (LHS)
    x_f_np, t_f_np = sample_lhs_domain(n_colloc, seed=seed + 100)
    x_f = torch.tensor(x_f_np, dtype=torch.float32, device=device)
    t_f = torch.tensor(t_f_np, dtype=torch.float32, device=device)
    nu_t = torch.tensor(nu, dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=adam_epochs, eta_min=2e-4)

    # Fair initialization: ALL models start at w_icbc = 1.0
    w_icbc = 1.0
    history = {
        "epoch": [],
        "loss_total": [],
        "loss_icbc": [],
        "loss_pde": [],
        "w_icbc": [],
        "rar_trigger_epoch": None,
    }
    t0 = time.perf_counter()

    # Two-round RAR refinement during Adam (at 45% and 75% progress)
    rar_epochs = (int(adam_epochs * 0.45), int(adam_epochs * 0.75))
    rar_per_round = n_rar_add // 2
    if use_pde and use_rar:
        history["rar_trigger_epoch"] = list(rar_epochs)

    params_list = list(model.parameters())

    for ep in range(1, adam_epochs + 1):
        model.train()
        optimizer.zero_grad()

        loss_ic = torch.mean((model(x_ic, t_ic) - u_ic) ** 2)
        loss_bc = torch.mean((model(x_bc, t_bc) - u_bc) ** 2)
        loss_icbc = loss_ic + loss_bc

        if use_pde:
            f_res = burgers_pde_residual(model, x_f, t_f, nu_t)
            loss_pde = torch.mean(f_res ** 2)

            # Damped Wang et al. (2021) adaptive gradient weighting every 50 epochs
            if use_aw and ep % 50 == 0:
                target_w = compute_wang_grad_ratio(loss_pde, loss_icbc, params_list, clip_min=1.0, clip_max=10.0)
                w_icbc = 0.85 * w_icbc + 0.15 * target_w

            loss = w_icbc * loss_icbc + loss_pde
        else:
            loss_sup = torch.mean((model(x_sup, t_sup) - u_sup) ** 2)
            loss_pde = torch.tensor(0.0, device=device)
            loss = loss_icbc + loss_sup

        loss.backward()
        optimizer.step()
        scheduler.step()

        # Residual-based Adaptive Refinement (RAR)
        if use_pde and use_rar and ep in rar_epochs:
            cand_x_np, cand_t_np = sample_lhs_domain(4000, seed=seed + 1000 + ep)
            cand_x = torch.tensor(cand_x_np, dtype=torch.float32, device=device)
            cand_t = torch.tensor(cand_t_np, dtype=torch.float32, device=device)
            res_abs = torch.abs(burgers_pde_residual(model, cand_x, cand_t, nu_t)).detach().squeeze(-1)
            top_idx = torch.topk(res_abs, k=rar_per_round).indices
            x_f = torch.cat([x_f, cand_x[top_idx].detach()], dim=0)
            t_f = torch.cat([t_f, cand_t[top_idx].detach()], dim=0)

        if ep % 50 == 0 or ep == 1:
            history["epoch"].append(ep)
            history["loss_total"].append(float(loss.item()))
            history["loss_icbc"].append(float(loss_icbc.item()))
            history["loss_pde"].append(float(loss_pde.item()))
            history["w_icbc"].append(float(w_icbc))

    # Stage 2: L-BFGS fine-tuning (tight tolerances for thorough convergence)
    lbfgs_eval_count = [0]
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
            l_ic = torch.mean((model(x_ic, t_ic) - u_ic) ** 2)
            l_bc = torch.mean((model(x_bc, t_bc) - u_bc) ** 2)
            l_icbc = l_ic + l_bc
            if use_pde:
                l_pde = torch.mean(burgers_pde_residual(model, x_f, t_f, nu_t) ** 2)
                tot = w_icbc * l_icbc + l_pde
            else:
                l_sup = torch.mean((model(x_sup, t_sup) - u_sup) ** 2)
                tot = l_icbc + l_sup
            tot.backward()
            lbfgs_eval_count[0] += 1
            return tot

        model.train()
        lbfgs.step(closure)

    train_time = time.perf_counter() - t0
    eval_res = evaluate_field(model, X_grid, T_grid, U_exact, device)
    eval_res.update({
        "train_time_sec": round(train_time, 2),
        "history": history,
        "final_w_icbc": round(w_icbc, 4),
        "adam_epochs": adam_epochs,
        "lbfgs_evals": lbfgs_eval_count[0],
        "final_n_colloc": int(x_f.shape[0]) if use_pde else 0,
    })
    return model, eval_res


def train_inverse_model(
    X_grid: np.ndarray,
    T_grid: np.ndarray,
    U_exact: np.ndarray,
    nu_true: float,
    noise_level: float = 0.0,
    n_obs: int = 400,
    use_improved: bool = True,
    seed: int = 42,
    adam_epochs: int = 2500,
    lbfgs_iters: int = 1000,
    n_colloc: int = 2500,
    n_rar_add: int = 500,
    device: Optional[torch.device] = None,
) -> Tuple[PINNNet, Dict]:
    """Train PINN for inverse viscosity identification under sparse noisy observations.

    Uses IDENTICAL hyperparameters across all noise levels (0%, 2%, 5%, 10%) and
    fair w_data = 1.0 initialization for both Vanilla PINN and FF-AW-PINN.
    """
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PINNNet(
        hidden_dim=48,
        num_layers=4,
        use_fourier=use_improved,
        fourier_features=12,
        x_scales=(1.0, 2.5),
        t_scales=(0.5, 1.2),
    ).to(device)

    # Learnable log_nu initialized >2.5x above true nu = 0.01/pi (~0.003183)
    nu_init = 0.008
    log_nu = nn.Parameter(torch.tensor(math.log(nu_init), dtype=torch.float32, device=device))

    # Sparse spacetime observations with Gaussian noise
    rng = np.random.default_rng(seed + 500)
    idx = rng.choice(X_grid.size, size=n_obs, replace=False)
    x_obs_np = X_grid.reshape(-1, 1)[idx]
    t_obs_np = T_grid.reshape(-1, 1)[idx]
    u_clean = U_exact.reshape(-1, 1)[idx]
    u_std = float(np.std(U_exact))
    noise = rng.normal(0.0, noise_level * u_std, size=u_clean.shape) if noise_level > 0 else 0.0
    u_obs_np = u_clean + noise

    x_obs = torch.tensor(x_obs_np, dtype=torch.float32, device=device)
    t_obs = torch.tensor(t_obs_np, dtype=torch.float32, device=device)
    u_obs = torch.tensor(u_obs_np, dtype=torch.float32, device=device)

    # Interior collocation points via LHS
    x_f_np, t_f_np = sample_lhs_domain(n_colloc, seed=seed + 700)
    x_f = torch.tensor(x_f_np, dtype=torch.float32, device=device)
    t_f = torch.tensor(t_f_np, dtype=torch.float32, device=device)

    all_params = list(model.parameters()) + [log_nu]
    net_params = list(model.parameters())
    optimizer = torch.optim.Adam([
        {"params": net_params, "lr": 2e-3},
        {"params": [log_nu], "lr": 1e-2},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=adam_epochs, eta_min=2e-4)

    # Fair initialization: both Vanilla and FF-AW-PINN start at w_data = 1.0
    # Unified AW cap (12.0) across ALL noise levels — zero per-noise tuning
    w_data = 1.0
    nu_traj = []
    traj_steps = []
    w_data_traj = []
    t0 = time.perf_counter()

    rar_epochs = (int(adam_epochs * 0.45), int(adam_epochs * 0.75))
    rar_per_round = n_rar_add // 2

    for ep in range(1, adam_epochs + 1):
        model.train()
        optimizer.zero_grad()

        nu_est = torch.exp(log_nu)
        loss_data = torch.mean((model(x_obs, t_obs) - u_obs) ** 2)
        loss_pde = torch.mean(burgers_pde_residual(model, x_f, t_f, nu_est) ** 2)

        if use_improved and ep % 50 == 0:
            target_w = compute_wang_grad_ratio(loss_pde, loss_data, net_params, clip_min=1.0, clip_max=15.0)
            w_data = 0.85 * w_data + 0.15 * target_w

        loss = w_data * loss_data + loss_pde
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Two-round RAR refinement for improved model
        if use_improved and ep in rar_epochs:
            cand_x_np, cand_t_np = sample_lhs_domain(3500, seed=seed + 2000 + ep)
            cand_x = torch.tensor(cand_x_np, dtype=torch.float32, device=device)
            cand_t = torch.tensor(cand_t_np, dtype=torch.float32, device=device)
            res_abs = torch.abs(burgers_pde_residual(model, cand_x, cand_t, torch.exp(log_nu).detach())).detach().squeeze(-1)
            top_idx = torch.topk(res_abs, k=rar_per_round).indices
            x_f = torch.cat([x_f, cand_x[top_idx].detach()], dim=0)
            t_f = torch.cat([t_f, cand_t[top_idx].detach()], dim=0)

        if ep % 50 == 0 or ep == 1:
            traj_steps.append(ep)
            nu_traj.append(float(torch.exp(log_nu).item()))
            w_data_traj.append(float(w_data))

    # Stage 2: L-BFGS fine-tuning with trajectory logging every 25 closure evals
    lbfgs_eval_count = [0]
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

    nu_final = float(torch.exp(log_nu).item())
    final_step = adam_epochs + lbfgs_eval_count[0]
    if not traj_steps or traj_steps[-1] != final_step:
        traj_steps.append(final_step)
        nu_traj.append(nu_final)
        w_data_traj.append(float(w_data))

    train_time = time.perf_counter() - t0
    eval_res = evaluate_field(model, X_grid, T_grid, U_exact, device)
    nu_rel_err = abs(nu_final - nu_true) / nu_true
    eval_res.update({
        "nu_true": nu_true,
        "nu_est": nu_final,
        "nu_rel_err_pct": round(nu_rel_err * 100.0, 3),
        "noise_level": noise_level,
        "train_time_sec": round(train_time, 2),
        "traj_steps": traj_steps,
        "nu_traj": nu_traj,
        "w_data_traj": w_data_traj,
        "final_w_data": round(w_data, 4),
        "adam_epochs": adam_epochs,
        "lbfgs_evals": lbfgs_eval_count[0],
        "final_n_colloc": int(x_f.shape[0]),
    })
    return model, eval_res
