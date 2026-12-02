"""Main reproducible experiment suite for FF-AW-PINN on the 1D viscous Burgers equation.

Runs:
1. Main forward solving comparison (Pure MLP vs. Vanilla PINN vs. FF-AW-PINN)
2. Ablation study (Full FF-AW-PINN vs. w/o Fourier, w/o AW, w/o RAR)
3. Inverse viscosity identification under sparse noisy observations (0%, 2%, 5%, 10% noise)

Saves quantitative results to results/metrics.json & results/summary_tables.csv,
prediction arrays to results/predictions.npz, and trained weights to results/*.pt.
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.burgers_exact import NU_TRUE, burgers_exact_solution
from src.trainer import train_forward_model, train_inverse_model


def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Running FF-AW-PINN experiment suite on device: {device}")

    # 1. Generate high-precision exact reference solution (256 x 101 grid)
    x = np.linspace(-1.0, 1.0, 256)
    t = np.linspace(0.0, 1.0, 101)
    U_exact = burgers_exact_solution(x, t, nu=NU_TRUE)
    T_grid, X_grid = np.meshgrid(t, x)  # both shape (256, 101)
    print(f"[Info] Exact Burgers reference generated: shape={U_exact.shape}, nu={NU_TRUE:.6f}")

    # 2. Forward & Ablation Experiments (multi-seed: 42, 43 for mean/std stability)
    seeds = [42, 43]
    forward_modes = [
        ("pure_mlp", "Pure Data MLP"),
        ("vanilla_pinn", "Vanilla PINN"),
        ("no_fourier", "FF-AW-PINN (w/o FF)"),
        ("no_aw", "FF-AW-PINN (w/o AW)"),
        ("no_rar", "FF-AW-PINN (w/o RAR)"),
        ("ff_aw_pinn", "FF-AW-PINN (Ours)"),
    ]

    forward_summary = {}
    saved_preds = {"x": x, "t": t, "U_exact": U_exact}
    loss_histories = {}

    for mode_key, mode_label in forward_modes:
        rel_l2s, rmses, maes, shock_rmses, times = [], [], [], [], []
        for s in seeds:
            print(f"[Forward] Training {mode_label} (seed={s})...")
            model, res = train_forward_model(
                X_grid, T_grid, U_exact, nu=NU_TRUE, mode=mode_key, seed=s, device=device
            )
            rel_l2s.append(res["rel_l2"])
            rmses.append(res["rmse"])
            maes.append(res["mae"])
            shock_rmses.append(res["shock_rmse"])
            times.append(res["train_time_sec"])
            print(
                f"   -> Rel L2={res['rel_l2']:.5f}, RMSE={res['rmse']:.5f}, "
                f"Shock RMSE={res['shock_rmse']:.5f}, Time={res['train_time_sec']:.1f}s"
            )
            if s == seeds[0]:
                saved_preds[f"pred_{mode_key}"] = res["u_pred"]
                loss_histories[mode_key] = res["history"]
                if mode_key in ("vanilla_pinn", "ff_aw_pinn"):
                    torch.save(model.state_dict(), res_dir / f"{mode_key}_forward.pt")

        forward_summary[mode_key] = {
            "label": mode_label,
            "rel_l2_mean": float(np.mean(rel_l2s)),
            "rel_l2_std": float(np.std(rel_l2s)),
            "rmse_mean": float(np.mean(rmses)),
            "mae_mean": float(np.mean(maes)),
            "shock_rmse_mean": float(np.mean(shock_rmses)),
            "train_time_mean": float(np.mean(times)),
        }

    # 3. Inverse Parameter Identification & Noise Robustness Experiments
    noise_levels = [0.0, 0.02, 0.05, 0.10]
    inverse_summary = {"vanilla_pinn": {}, "ff_aw_pinn": {}}
    inverse_trajs = {}

    for noise in noise_levels:
        noise_key = f"{int(noise * 100)}%"
        for model_key, use_imp in [("vanilla_pinn", False), ("ff_aw_pinn", True)]:
            print(f"[Inverse] {model_key} | noise={noise_key}...")
            model, res = train_inverse_model(
                X_grid, T_grid, U_exact,
                nu_true=NU_TRUE,
                noise_level=noise,
                n_obs=400,
                use_improved=use_imp,
                seed=42,
                device=device,
            )
            print(
                f"   -> nu_est={res['nu_est']:.6f} (true={NU_TRUE:.6f}), "
                f"nu_err={res['nu_rel_err_pct']:.2f}%, field_L2={res['rel_l2']:.5f}, "
                f"Time={res['train_time_sec']:.1f}s"
            )
            inverse_summary[model_key][noise_key] = {
                "nu_true": NU_TRUE,
                "nu_est": res["nu_est"],
                "nu_rel_err_pct": res["nu_rel_err_pct"],
                "field_rel_l2": res["rel_l2"],
                "field_rmse": res["rmse"],
                "train_time_sec": res["train_time_sec"],
            }
            if noise in (0.0, 0.05):
                inverse_trajs[f"{model_key}_{noise_key}"] = {
                    "epochs": res["traj_epochs"],
                    "nu_traj": res["nu_traj"],
                }
            if model_key == "ff_aw_pinn" and noise == 0.05:
                torch.save(model.state_dict(), res_dir / "ff_aw_pinn_inverse_5pct.pt")

    # Save all outputs
    np.savez_compressed(res_dir / "predictions.npz", **saved_preds)
    full_metrics = {
        "nu_true": NU_TRUE,
        "forward": forward_summary,
        "loss_histories": loss_histories,
        "inverse": inverse_summary,
        "inverse_trajs": inverse_trajs,
    }
    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2, ensure_ascii=False)

    # Export clean CSV summary table for paper
    rows = []
    for k, v in forward_summary.items():
        rows.append({
            "Model": v["label"],
            "Rel_L2_Mean": round(v["rel_l2_mean"], 5),
            "Rel_L2_Std": round(v["rel_l2_std"], 5),
            "RMSE": round(v["rmse_mean"], 5),
            "MAE": round(v["mae_mean"], 5),
            "Shock_RMSE": round(v["shock_rmse_mean"], 5),
            "Train_Time_s": round(v["train_time_mean"], 2),
        })
    pd.DataFrame(rows).to_csv(res_dir / "forward_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\n[Done] All results and models saved to: {res_dir}")


if __name__ == "__main__":
    main()
