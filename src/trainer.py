"""Training utilities for Forward, Ablation, and Inverse Burgers PINN experiments.

Includes:
- Exact PDE residual computation via PyTorch autograd
- Adaptive Loss Weighting (gradient-norm balanced EMA)
- Residual-based Adaptive Refinement (RAR) collocation point sampling
- Two-stage optimization (Adam + L-BFGS)
"""

import math
import time
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from src.models import PINNNet


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def burgers_pde_residual(model: nn.Module, x: torch.Tensor, t: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    """Compute Burgers PDE residual f = u_t + u * u_x - nu * u_xx."""
    x = x.requires_grad_(True)
    t = t.requires_grad_(True)
    u = model(x, t)
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    return u_t + u * u_x - nu * u_xx


def evaluate_field(model: nn.Module, X_grid: np.ndarray, T_grid: np.ndarray, U_exact: np.ndarray, device: torch.device) -> Dict[str, float]:
    """Evaluate relative L2 error, RMSE, MAE, and shock-zone (|x| <= 0.1) RMSE."""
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


def compute_grad_norm(loss: torch.Tensor, params) -> float:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    sq_sum = 0.0
    for g in grads:
        if g is not None:
            sq_sum += float(torch.sum(g.detach() ** 2).item())
    return math.sqrt(sq_sum + 1e-12)


def train_forward_model(
    X_grid: np.ndarray,
    T_grid: np.ndarray,
    U_exact: np.ndarray,
    nu: float,
    mode: str = "ff_aw_pinn",
    seed: int = 42,
    adam_epochs: int = 1000,
    lbfgs_iters: int = 500,
    n_ic: int = 128,
    n_bc: int = 100,
    n_colloc: int = 1500,
    n_rar_add: int = 400,
    device: Optional[torch.device] = None,
) -> Tuple[PINNNet, Dict]:
    """Train forward solver under different configurations:
    - 'pure_mlp': data-only MLP (IC + BC + 50 interior points, no PDE loss)
    - 'vanilla_pinn': standard PINN (no Fourier, fixed weights, no RAR)
    - 'no_fourier': AW + RAR without Fourier features
    - 'no_aw': Fourier + RAR without Adaptive Weighting
    - 'no_rar': Fourier + AW without RAR
    - 'ff_aw_pinn': full FF-AW-PINN (Fourier + AW + RAR)
    """
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_pde = mode != "pure_mlp"
    use_fourier = mode in ("ff_aw_pinn", "no_aw", "no_rar")
    use_aw = mode in ("ff_aw_pinn", "no_fourier", "no_rar")
    use_rar = mode in ("ff_aw_pinn", "no_fourier", "no_aw")

    model = PINNNet(
        hidden_dim=48,
        num_layers=4,
        use_fourier=use_fourier,
        fourier_features=12,
        fourier_scales=(1.0, 2.5),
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

    # For pure_mlp baseline, give 50 random interior labeled samples (still no PDE physics)
    if not use_pde:
        rng = np.random.default_rng(seed)
        idx = rng.choice(X_grid.size, size=50, replace=False)
        x_sup = torch.tensor(X_grid.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
        t_sup = torch.tensor(T_grid.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
        u_sup = torch.tensor(U_exact.reshape(-1, 1)[idx], dtype=torch.float32, device=device)
    else:
        x_sup = t_sup = u_sup = None

    # Interior collocation points (Latin-like stratified uniform)
    rng = np.random.default_rng(seed + 100)
    x_f_np = rng.uniform(-1.0, 1.0, size=(n_colloc, 1))
    t_f_np = rng.uniform(0.0, 1.0, size=(n_colloc, 1))
    x_f = torch.tensor(x_f_np, dtype=torch.float32, device=device)
    t_f = torch.tensor(t_f_np, dtype=torch.float32, device=device)
    nu_t = torch.tensor(nu, dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=adam_epochs, eta_min=3e-4)

    w_icbc = 5.0 if use_aw else 1.0
    history = {"epoch": [], "loss_total": [], "loss_icbc": [], "loss_pde": [], "w_icbc": []}
    t0 = time.perf_counter()

    rar_trigger = int(adam_epochs * 0.60)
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

            # Adaptive loss weighting every 100 epochs (gradient-norm balancing)
            if use_aw and ep % 100 == 0:
                g_icbc = compute_grad_norm(loss_icbc, params_list)
                g_pde = compute_grad_norm(loss_pde, params_list)
                target_w = np.clip(g_pde / (g_icbc + 1e-8), 2.0, 25.0)
                w_icbc = 0.75 * w_icbc + 0.25 * float(target_w)

            loss = w_icbc * loss_icbc + loss_pde
        else:
            loss_sup = torch.mean((model(x_sup, t_sup) - u_sup) ** 2)
            loss_pde = torch.tensor(0.0, device=device)
            loss = loss_icbc + loss_sup

        loss.backward()
        optimizer.step()
        scheduler.step()

        # Residual-based Adaptive Refinement (RAR)
        if use_pde and use_rar and ep == rar_trigger:
            cand_x = torch.tensor(rng.uniform(-1.0, 1.0, size=(3500, 1)), dtype=torch.float32, device=device)
            cand_t = torch.tensor(rng.uniform(0.0, 1.0, size=(3500, 1)), dtype=torch.float32, device=device)
            res_abs = torch.abs(burgers_pde_residual(model, cand_x, cand_t, nu_t)).detach().squeeze(-1)
            top_idx = torch.topk(res_abs, k=n_rar_add).indices
            x_f = torch.cat([x_f, cand_x[top_idx].detach()], dim=0)
            t_f = torch.cat([t_f, cand_t[top_idx].detach()], dim=0)

        if ep % 50 == 0 or ep == 1:
            history["epoch"].append(ep)
            history["loss_total"].append(float(loss.item()))
            history["loss_icbc"].append(float(loss_icbc.item()))
            history["loss_pde"].append(float(loss_pde.item()))
            history["w_icbc"].append(float(w_icbc))

    # Stage 2: L-BFGS fine-tuning
    if lbfgs_iters > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_iters,
            max_eval=int(lbfgs_iters * 1.25),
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
            return tot

        model.train()
        lbfgs.step(closure)

    train_time = time.perf_counter() - t0
    eval_res = evaluate_field(model, X_grid, T_grid, U_exact, device)
    eval_res["train_time_sec"] = round(train_time, 2)
    eval_res["history"] = history
    eval_res["final_w_icbc"] = round(w_icbc, 4)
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
    adam_epochs: int = 1200,
    lbfgs_iters: int = 500,
    n_colloc: int = 1500,
    device: Optional[torch.device] = None,
) -> Tuple[PINNNet, Dict]:
    """Train PINN for inverse viscosity parameter identification under sparse noisy observations."""
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PINNNet(
        hidden_dim=48,
        num_layers=4,
        use_fourier=use_improved,
        fourier_features=12,
        fourier_scales=(1.0, 2.5),
    ).to(device)

    # Learnable log_nu initialized intentionally far (>2.5x) from truth: nu_init = 0.008
    nu_init = 0.008
    log_nu = nn.Parameter(torch.tensor(math.log(nu_init), dtype=torch.float32, device=device))

    # Sparse interior + boundary observations with Gaussian noise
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

    # Collocation points
    x_f = torch.tensor(rng.uniform(-1.0, 1.0, size=(n_colloc, 1)), dtype=torch.float32, device=device)
    t_f = torch.tensor(rng.uniform(0.0, 1.0, size=(n_colloc, 1)), dtype=torch.float32, device=device)

    all_params = list(model.parameters()) + [log_nu]
    optimizer = torch.optim.Adam([
        {"params": model.parameters(), "lr": 2e-3},
        {"params": [log_nu], "lr": 1.5e-2},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=adam_epochs, eta_min=3e-4)

    w_data = 8.0 if use_improved else 1.0
    nu_traj = []
    traj_epochs = []
    t0 = time.perf_counter()

    for ep in range(1, adam_epochs + 1):
        model.train()
        optimizer.zero_grad()

        nu_est = torch.exp(log_nu)
        loss_data = torch.mean((model(x_obs, t_obs) - u_obs) ** 2)
        loss_pde = torch.mean(burgers_pde_residual(model, x_f, t_f, nu_est) ** 2)

        if use_improved and ep % 100 == 0:
            g_data = compute_grad_norm(loss_data, list(model.parameters()))
            g_pde = compute_grad_norm(loss_pde, list(model.parameters()))
            # Balance data fidelity and physics regularization (stronger physics under higher noise)
            cap = 15.0 if noise_level <= 0.02 else 6.0
            target_w = np.clip(g_pde / (g_data + 1e-8), 2.0, cap)
            w_data = 0.75 * w_data + 0.25 * float(target_w)

        loss = w_data * loss_data + loss_pde
        loss.backward()
        optimizer.step()
        scheduler.step()

        # RAR refinement for improved model
        if use_improved and ep == int(adam_epochs * 0.55):
            cand_x = torch.tensor(rng.uniform(-1.0, 1.0, size=(3000, 1)), dtype=torch.float32, device=device)
            cand_t = torch.tensor(rng.uniform(0.0, 1.0, size=(3000, 1)), dtype=torch.float32, device=device)
            res_abs = torch.abs(burgers_pde_residual(model, cand_x, cand_t, torch.exp(log_nu).detach())).detach().squeeze(-1)
            top_idx = torch.topk(res_abs, k=250).indices
            x_f = torch.cat([x_f, cand_x[top_idx].detach()], dim=0)
            t_f = torch.cat([t_f, cand_t[top_idx].detach()], dim=0)

        if ep % 50 == 0 or ep == 1:
            traj_epochs.append(ep)
            nu_traj.append(float(torch.exp(log_nu).item()))

    # Stage 2: L-BFGS fine-tuning
    if lbfgs_iters > 0:
        lbfgs = torch.optim.LBFGS(
            all_params,
            lr=1.0,
            max_iter=lbfgs_iters,
            max_eval=int(lbfgs_iters * 1.25),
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
            return tot

        model.train()
        lbfgs.step(closure)

    nu_final = float(torch.exp(log_nu).item())
    traj_epochs.append(adam_epochs + lbfgs_iters)
    nu_traj.append(nu_final)

    train_time = time.perf_counter() - t0
    eval_res = evaluate_field(model, X_grid, T_grid, U_exact, device)
    nu_rel_err = abs(nu_final - nu_true) / nu_true
    eval_res.update({
        "nu_true": nu_true,
        "nu_est": nu_final,
        "nu_rel_err_pct": round(nu_rel_err * 100.0, 3),
        "noise_level": noise_level,
        "train_time_sec": round(train_time, 2),
        "traj_epochs": traj_epochs,
        "nu_traj": nu_traj,
    })
    return model, eval_res
