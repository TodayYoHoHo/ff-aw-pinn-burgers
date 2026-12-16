"""Quick standalone inference demo verifying saved pretrained FF-AW-PINN (.pt) models.

Loads saved checkpoints from results/ and evaluates exact relative L2 error on both
1D Burgers and 2D Transient Multi-Mode Heat Conduction in < 1 second on CPU.
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import json
from pathlib import Path
import numpy as np
import torch

from src.burgers_exact import NU_TRUE, burgers_exact_solution
from src.heat2d_exact import ALPHA_TRUE, HIGH_MODE_AMP, heat2d_exact_solution
from src.models import PINNNet
from src.trainer import evaluate_field_1d, evaluate_field_2d


def main():
    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(res_dir / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    hidden_dim = metrics.get("config", {}).get("hidden_dim", 64)

    # 1. Verify 1D Burgers forward checkpoint
    ckpt_1d = res_dir / "ff_aw_pinn_1d_forward.pt"
    if ckpt_1d.exists():
        x = np.linspace(-1.0, 1.0, 256)
        t = np.linspace(0.0, 1.0, 101)
        U_exact = burgers_exact_solution(x, t, nu=NU_TRUE)
        T_grid, X_grid = np.meshgrid(t, x)
        model_1d = PINNNet(spatial_dim=1, hidden_dim=hidden_dim, num_layers=4, use_fourier=True, domain_mode="burgers_1d").to(device)
        model_1d.load_state_dict(torch.load(ckpt_1d, map_location=device, weights_only=True))
        ev = evaluate_field_1d(model_1d, X_grid, T_grid, U_exact, device)
        print(f"[1D Burgers Forward] Loaded {ckpt_1d.name} ({model_1d.count_parameters()} params) -> "
              f"Rel L2 = {ev['rel_l2']*100:.3f}%, RMSE = {ev['rmse']:.5f}, Shock RMSE = {ev['shock_rmse']:.5f}")

    # 2. Verify 2D Heat forward checkpoints + true phi_3 spatial modal projection error
    ckpt_2d = res_dir / "ff_aw_pinn_2d_forward.pt"
    ckpt_2d_van = res_dir / "vanilla_pinn_2d_forward.pt"
    if ckpt_2d.exists():
        x = np.linspace(0.0, 1.0, 41)
        y = np.linspace(0.0, 1.0, 41)
        t = np.linspace(0.0, 1.0, 21)
        U_exact = heat2d_exact_solution(x, y, t, alpha=ALPHA_TRUE)
        X_grid, Y_grid, T_grid = np.meshgrid(x, y, t, indexing="ij")
        phi3 = np.sin(3.0 * np.pi * X_grid[:, :, 0]) * np.sin(3.0 * np.pi * Y_grid[:, :, 0])
        c3_exact = HIGH_MODE_AMP * np.exp(-18.0 * (np.pi ** 2) * ALPHA_TRUE * t)

        xt = torch.tensor(X_grid.reshape(-1, 1), dtype=torch.float32, device=device)
        yt = torch.tensor(Y_grid.reshape(-1, 1), dtype=torch.float32, device=device)
        tt = torch.tensor(T_grid.reshape(-1, 1), dtype=torch.float32, device=device)

        model_2d = PINNNet(spatial_dim=2, hidden_dim=hidden_dim, num_layers=4, use_fourier=True, domain_mode="heat_2d").to(device)
        model_2d.load_state_dict(torch.load(ckpt_2d, map_location=device, weights_only=True))
        ev = evaluate_field_2d(model_2d, X_grid, Y_grid, T_grid, U_exact, device)
        with torch.no_grad():
            u_ours = model_2d(xt, yt, tt).cpu().numpy().reshape(U_exact.shape)
        c3_ours = np.array([4.0 * np.trapezoid(np.trapezoid(u_ours[:, :, j] * phi3, y, axis=1), x, axis=0) for j in range(len(t))])
        c3_ours_all = float(np.sqrt(np.mean((c3_ours - c3_exact) ** 2)))
        c3_ours_early = float(np.sqrt(np.mean((c3_ours[t <= 0.35] - c3_exact[t <= 0.35]) ** 2)))
        print(f"[2D Heat Forward]    Loaded {ckpt_2d.name} ({model_2d.count_parameters()} params) -> "
              f"Rel L2 = {ev['rel_l2']*100:.3f}%, RMSE = {ev['rmse']:.5f}, Early-Window RMSE (t<=0.35) = {ev['early_mode_rmse']:.5f}")
        print(f"   -> True phi3 modal RMSE: all={c3_ours_all:.6f}, early(t<=0.35)={c3_ours_early:.6f}")

        if ckpt_2d_van.exists():
            model_van = PINNNet(spatial_dim=2, hidden_dim=hidden_dim, num_layers=4, use_fourier=False, domain_mode="heat_2d").to(device)
            model_van.load_state_dict(torch.load(ckpt_2d_van, map_location=device, weights_only=True))
            model_van.eval()
            with torch.no_grad():
                u_van = model_van(xt, yt, tt).cpu().numpy().reshape(U_exact.shape)
            c3_van = np.array([4.0 * np.trapezoid(np.trapezoid(u_van[:, :, j] * phi3, y, axis=1), x, axis=0) for j in range(len(t))])
            c3_van_all = float(np.sqrt(np.mean((c3_van - c3_exact) ** 2)))
            c3_van_early = float(np.sqrt(np.mean((c3_van[t <= 0.35] - c3_exact[t <= 0.35]) ** 2)))
            print(f"[2D Heat Baseline]   Loaded {ckpt_2d_van.name} ({model_van.count_parameters()} params) -> "
                  f"True phi3 modal RMSE: all={c3_van_all:.6f}, early(t<=0.35)={c3_van_early:.6f}")


if __name__ == "__main__":
    main()
