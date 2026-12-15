"""Reproducible experiment suite (v2) for FF-AW-PINN on the 1D viscous Burgers equation.

Upgrades addressing peer-review feedback:
1. 7 forward/ablation models (adds 'only_rar' to isolate RAR vs. FF/AW synergy)
2. 5 random seeds (42..46) for forward/ablation with full per-seed logging & CSV export
3. 3 random seeds (42..44) for inverse noise robustness (0%, 2%, 5%, 10%) with unified hyperparams
4. Fair w=1.0 initialization + true dynamic Wang et al. (2021) max-to-mean gradient AW
5. Transparent metadata (Adam epochs, actual L-BFGS evals, collocation counts, wall time)
6. Supports both GPU (e.g., Kaggle T4/P100: ~4 min full suite) and CPU (--quick for fast check)

Usage:
    python run_experiments.py           # Full publication suite (5 forward seeds + 3 inverse seeds)
    python run_experiments.py --quick   # Fast 1-seed local sanity verification
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.burgers_exact import NU_TRUE, burgers_exact_solution
from src.trainer import train_forward_model, train_inverse_model


def parse_args():
    parser = argparse.ArgumentParser(description="FF-AW-PINN Burgers Experiment Suite (v2)")
    parser.add_argument("--quick", action="store_true", help="Run fast 1-seed sanity check (fewer epochs)")
    parser.add_argument("--forward-seeds", type=int, nargs="+", default=None, help="Override forward seeds")
    parser.add_argument("--inverse-seeds", type=int, nargs="+", default=None, help="Override inverse seeds")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 2))

    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        fwd_seeds = args.forward_seeds or [42]
        inv_seeds = args.inverse_seeds or [42]
        fwd_adam, fwd_lbfgs, fwd_colloc, fwd_rar = 1200, 400, 1500, 300
        inv_adam, inv_lbfgs, inv_colloc, inv_rar = 1200, 400, 1500, 300
        noise_levels = [0.0, 0.05]
    else:
        fwd_seeds = args.forward_seeds or [42, 43, 44, 45, 46]
        inv_seeds = args.inverse_seeds or [42, 43, 44]
        fwd_adam, fwd_lbfgs, fwd_colloc, fwd_rar = 2500, 1000, 2500, 500
        inv_adam, inv_lbfgs, inv_colloc, inv_rar = 2500, 1000, 2500, 500
        noise_levels = [0.0, 0.02, 0.05, 0.10]

    suite_t0 = time.perf_counter()
    print(f"[Info] Running FF-AW-PINN v2 suite on device: {device} (quick={args.quick})")
    print(f"[Info] Forward: seeds={fwd_seeds}, Adam={fwd_adam}, L-BFGS={fwd_lbfgs}, N_f={fwd_colloc}+{fwd_rar}(RAR)")
    print(f"[Info] Inverse: seeds={inv_seeds}, Adam={inv_adam}, L-BFGS={inv_lbfgs}, N_f={inv_colloc}+{inv_rar}(RAR), N_obs=400")

    # 1. Exact Cole-Hopf reference solution (256 x 101 grid)
    x = np.linspace(-1.0, 1.0, 256)
    t = np.linspace(0.0, 1.0, 101)
    U_exact = burgers_exact_solution(x, t, nu=NU_TRUE)
    T_grid, X_grid = np.meshgrid(t, x)

    # 2. Forward & Complete 7-Model Ablation Suite
    forward_modes = [
        ("pure_mlp", "Pure Data MLP"),
        ("vanilla_pinn", "Vanilla PINN"),
        ("only_rar", "Vanilla + RAR only"),
        ("no_fourier", "FF-AW-PINN (w/o FF)"),
        ("no_aw", "FF-AW-PINN (w/o AW)"),
        ("no_rar", "FF-AW-PINN (w/o RAR)"),
        ("ff_aw_pinn", "FF-AW-PINN (Ours)"),
    ]

    forward_summary = {}
    per_seed_rows = []
    saved_preds = {"x": x, "t": t, "U_exact": U_exact}
    loss_histories = {}

    for mode_key, mode_label in forward_modes:
        seed_records = []
        best_l2 = float("inf")
        best_pred = None
        best_model_state = None

        for s in fwd_seeds:
            print(f"[Forward] {mode_label} | seed={s}...")
            model, res = train_forward_model(
                X_grid, T_grid, U_exact,
                nu=NU_TRUE,
                mode=mode_key,
                seed=s,
                adam_epochs=fwd_adam,
                lbfgs_iters=fwd_lbfgs,
                n_colloc=fwd_colloc,
                n_rar_add=fwd_rar,
                device=device,
            )
            rec = {
                "seed": s,
                "rel_l2": res["rel_l2"],
                "rmse": res["rmse"],
                "mae": res["mae"],
                "shock_rmse": res["shock_rmse"],
                "train_time_sec": res["train_time_sec"],
                "final_w_icbc": res["final_w_icbc"],
                "lbfgs_evals": res["lbfgs_evals"],
                "final_n_colloc": res["final_n_colloc"],
            }
            seed_records.append(rec)
            per_seed_rows.append({"Model_Key": mode_key, "Model": mode_label, **rec})
            print(
                f"   -> Rel L2={res['rel_l2']*100:.2f}%, RMSE={res['rmse']:.5f}, "
                f"MAE={res['mae']:.5f}, Shock={res['shock_rmse']:.5f}, "
                f"w_final={res['final_w_icbc']:.2f}, LBFGS={res['lbfgs_evals']}, Time={res['train_time_sec']:.1f}s"
            )
            if s == fwd_seeds[0]:
                loss_histories[mode_key] = res["history"]
            if res["rel_l2"] < best_l2:
                best_l2 = res["rel_l2"]
                best_pred = res["u_pred"]
                best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}

        saved_preds[f"pred_{mode_key}"] = best_pred
        if mode_key in ("vanilla_pinn", "ff_aw_pinn"):
            torch.save(best_model_state, res_dir / f"{mode_key}_forward.pt")

        rel_l2s = [r["rel_l2"] for r in seed_records]
        rmses = [r["rmse"] for r in seed_records]
        maes = [r["mae"] for r in seed_records]
        shocks = [r["shock_rmse"] for r in seed_records]
        times = [r["train_time_sec"] for r in seed_records]
        w_finals = [r["final_w_icbc"] for r in seed_records]

        forward_summary[mode_key] = {
            "label": mode_label,
            "n_seeds": len(fwd_seeds),
            "rel_l2_mean": float(np.mean(rel_l2s)),
            "rel_l2_std": float(np.std(rel_l2s)),
            "rel_l2_median": float(np.median(rel_l2s)),
            "rel_l2_min": float(np.min(rel_l2s)),
            "rel_l2_max": float(np.max(rel_l2s)),
            "cv_pct": float(np.std(rel_l2s) / (np.mean(rel_l2s) + 1e-12) * 100.0),
            "rmse_mean": float(np.mean(rmses)),
            "mae_mean": float(np.mean(maes)),
            "shock_rmse_mean": float(np.mean(shocks)),
            "train_time_mean": float(np.mean(times)),
            "final_w_icbc_mean": float(np.mean(w_finals)),
            "per_seed": seed_records,
        }

    # 3. Inverse Viscosity Identification & Multi-Seed Noise Robustness
    inverse_summary = {"vanilla_pinn": {}, "ff_aw_pinn": {}}
    inverse_trajs = {}
    inverse_rows = []

    for noise in noise_levels:
        noise_key = f"{int(noise * 100)}%"
        for model_key, use_imp in [("vanilla_pinn", False), ("ff_aw_pinn", True)]:
            inv_records = []
            for s in inv_seeds:
                print(f"[Inverse] {model_key} | noise={noise_key} | seed={s}...")
                model, res = train_inverse_model(
                    X_grid, T_grid, U_exact,
                    nu_true=NU_TRUE,
                    noise_level=noise,
                    n_obs=400,
                    use_improved=use_imp,
                    seed=s,
                    adam_epochs=inv_adam,
                    lbfgs_iters=inv_lbfgs,
                    n_colloc=inv_colloc,
                    n_rar_add=inv_rar,
                    device=device,
                )
                rec = {
                    "seed": s,
                    "nu_est": res["nu_est"],
                    "nu_rel_err_pct": res["nu_rel_err_pct"],
                    "nu_signed_err_pct": round((res["nu_est"] - NU_TRUE) / NU_TRUE * 100.0, 3),
                    "field_rel_l2": res["rel_l2"],
                    "field_rmse": res["rmse"],
                    "final_w_data": res["final_w_data"],
                    "lbfgs_evals": res["lbfgs_evals"],
                    "final_n_colloc": res["final_n_colloc"],
                    "train_time_sec": res["train_time_sec"],
                }
                inv_records.append(rec)
                print(
                    f"   -> nu_est={res['nu_est']:.6f} (true={NU_TRUE:.6f}), "
                    f"nu_err={res['nu_rel_err_pct']:.2f}% (signed={rec['nu_signed_err_pct']:+.2f}%), "
                    f"field_L2={res['rel_l2']*100:.2f}%, w_data={res['final_w_data']:.2f}, "
                    f"LBFGS={res['lbfgs_evals']}, Time={res['train_time_sec']:.1f}s"
                )
                if s == inv_seeds[0] and noise in (0.0, 0.05):
                    inverse_trajs[f"{model_key}_{noise_key}"] = {
                        "steps": res["traj_steps"],
                        "nu_traj": res["nu_traj"],
                        "w_data_traj": res["w_data_traj"],
                        "adam_epochs": inv_adam,
                    }
                if s == inv_seeds[0] and model_key == "ff_aw_pinn" and noise == 0.05:
                    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, res_dir / "ff_aw_pinn_inverse_5pct.pt")

            nu_ests = [r["nu_est"] for r in inv_records]
            nu_errs = [r["nu_rel_err_pct"] for r in inv_records]
            signed_errs = [r["nu_signed_err_pct"] for r in inv_records]
            field_l2s = [r["field_rel_l2"] for r in inv_records]
            field_rmses = [r["field_rmse"] for r in inv_records]
            times = [r["train_time_sec"] for r in inv_records]

            inverse_summary[model_key][noise_key] = {
                "nu_true": NU_TRUE,
                "n_seeds": len(inv_seeds),
                "nu_est_mean": float(np.mean(nu_ests)),
                "nu_est_std": float(np.std(nu_ests)),
                "nu_rel_err_pct_mean": float(np.mean(nu_errs)),
                "nu_rel_err_pct_std": float(np.std(nu_errs)),
                "nu_signed_err_pct_mean": float(np.mean(signed_errs)),
                "field_rel_l2_mean": float(np.mean(field_l2s)),
                "field_rel_l2_std": float(np.std(field_l2s)),
                "field_rmse_mean": float(np.mean(field_rmses)),
                "train_time_mean": float(np.mean(times)),
                "per_seed": inv_records,
            }
            inverse_rows.append({
                "Model": model_key,
                "Noise": noise_key,
                "nu_est_mean": round(float(np.mean(nu_ests)), 6),
                "nu_err_pct_mean": round(float(np.mean(nu_errs)), 2),
                "nu_err_pct_std": round(float(np.std(nu_errs)), 2),
                "nu_signed_err_pct_mean": round(float(np.mean(signed_errs)), 2),
                "field_L2_pct_mean": round(float(np.mean(field_l2s)) * 100.0, 2),
                "field_L2_pct_std": round(float(np.std(field_l2s)) * 100.0, 2),
                "time_s_mean": round(float(np.mean(times)), 2),
            })

    # 4. Save all results, tables, and metadata
    np.savez_compressed(res_dir / "predictions.npz", **saved_preds)
    full_metrics = {
        "version": "v2",
        "device": str(device),
        "quick_mode": args.quick,
        "nu_true": NU_TRUE,
        "config": {
            "forward_seeds": fwd_seeds,
            "inverse_seeds": inv_seeds,
            "forward_adam_epochs": fwd_adam,
            "forward_lbfgs_max_iter": fwd_lbfgs,
            "forward_n_colloc_init": fwd_colloc,
            "forward_n_rar_add": fwd_rar,
            "inverse_adam_epochs": inv_adam,
            "inverse_lbfgs_max_iter": inv_lbfgs,
            "inverse_n_colloc_init": inv_colloc,
            "inverse_n_rar_add": inv_rar,
            "inverse_n_obs": 400,
        },
        "total_wall_time_sec": round(time.perf_counter() - suite_t0, 2),
        "forward": forward_summary,
        "loss_histories": loss_histories,
        "inverse": inverse_summary,
        "inverse_trajs": inverse_trajs,
    }
    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2, ensure_ascii=False)

    fwd_rows = []
    for k, v in forward_summary.items():
        fwd_rows.append({
            "Model": v["label"],
            "Rel_L2_Mean": round(v["rel_l2_mean"], 5),
            "Rel_L2_Std": round(v["rel_l2_std"], 5),
            "Rel_L2_Median": round(v["rel_l2_median"], 5),
            "Rel_L2_Best": round(v["rel_l2_min"], 5),
            "CV_Pct": round(v["cv_pct"], 1),
            "RMSE": round(v["rmse_mean"], 5),
            "MAE": round(v["mae_mean"], 5),
            "Shock_RMSE": round(v["shock_rmse_mean"], 5),
            "Final_w_icbc": round(v["final_w_icbc_mean"], 2),
            "Train_Time_s": round(v["train_time_mean"], 2),
        })
    pd.DataFrame(fwd_rows).to_csv(res_dir / "forward_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_seed_rows).to_csv(res_dir / "per_seed_forward.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(inverse_rows).to_csv(res_dir / "inverse_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\n[Done] Suite finished in {full_metrics['total_wall_time_sec']:.1f}s. Saved to: {res_dir}")


if __name__ == "__main__":
    main()
