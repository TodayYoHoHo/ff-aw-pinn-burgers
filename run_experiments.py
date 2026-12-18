"""GPU-native reproducible experiment suite (v3) for FF-AW-PINN across 1D & 2D PDE benchmarks.

Supports automatic Dual-GPU parallelism (e.g., Kaggle GPU T4 x2) via multiprocessing,
gracefully falling back to single GPU or CPU.

Benchmarks (145 total runs in full publication mode; ~22-30 min on Kaggle GPU T4 x2):
  1. 1D Viscous Burgers Equation (nu = 0.01/pi):
     - Forward & 7-model complete ablation: 10 seeds (42..51) -> 70 runs + Wilcoxon p-values
     - Inverse viscosity identification (0%, 2%, 5%, 10% noise, N_obs=400, strictly held-out eval):
       5 seeds (42..46) x 2 models x 4 noise levels -> 40 runs
  2. 2D Transient Multi-Mode Heat Conduction (alpha = 0.02):
     - Forward comparison (Pure MLP, Vanilla PINN, FF-AW-PINN): 5 seeds (42..46) -> 15 runs
     - Inverse thermal diffusivity identification (0%, 5% noise, N_obs=600, held-out eval):
       5 seeds (42..46) x 2 models x 2 noise levels -> 20 runs

Usage:
    python run_experiments.py           # Full 145-run GPU publication suite
    python run_experiments.py --quick   # Fast 1-seed local sanity check (1D + 2D)
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch

from src.burgers_exact import NU_TRUE, burgers_exact_solution, verify_burgers_reference
from src.heat2d_exact import ALPHA_TRUE, heat2d_exact_solution, verify_heat2d_reference
from src.trainer import (
    train_forward_1d,
    train_inverse_1d,
    train_forward_2d,
    train_inverse_2d,
)


def parse_args():
    p = argparse.ArgumentParser(description="FF-AW-PINN v3 Dual-GPU Multi-Physics Suite")
    p.add_argument("--quick", action="store_true", help="Fast 1-seed local verification (1D + 2D)")
    p.add_argument("--workers", type=int, default=0, help="Override GPU worker count (0 = auto detect GPUs)")
    return p.parse_args()


def _run_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entrypoint executed on assigned GPU (or CPU)."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")

    gpu_id = task["gpu_id"]
    if gpu_id is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
        torch.set_num_threads(min(4, os.cpu_count() or 2))

    kind = task["kind"]
    if kind == "fwd_1d":
        x = np.linspace(-1.0, 1.0, 256)
        t = np.linspace(0.0, 1.0, 101)
        U_exact = burgers_exact_solution(x, t, nu=NU_TRUE)
        T_grid, X_grid = np.meshgrid(t, x)
        model, res = train_forward_1d(
            X_grid, T_grid, U_exact,
            nu=NU_TRUE,
            mode=task["mode"],
            seed=task["seed"],
            adam_epochs=task["adam_epochs"],
            lbfgs_iters=task["lbfgs_iters"],
            hidden_dim=task["hidden_dim"],
            n_colloc=task["n_colloc"],
            n_rar_add=task["n_rar_add"],
            device=device,
        )
        state = {k: v.cpu() for k, v in model.state_dict().items()} if task.get("keep_state") else None
        return {"task": task, "res": res, "state": state}

    elif kind == "inv_1d":
        x = np.linspace(-1.0, 1.0, 256)
        t = np.linspace(0.0, 1.0, 101)
        U_exact = burgers_exact_solution(x, t, nu=NU_TRUE)
        T_grid, X_grid = np.meshgrid(t, x)
        model, res = train_inverse_1d(
            X_grid, T_grid, U_exact,
            nu_true=NU_TRUE,
            noise_level=task["noise"],
            n_obs=400,
            use_improved=task["use_improved"],
            seed=task["seed"],
            adam_epochs=task["adam_epochs"],
            lbfgs_iters=task["lbfgs_iters"],
            hidden_dim=task["hidden_dim"],
            n_colloc=task["n_colloc"],
            n_rar_add=task["n_rar_add"],
            device=device,
        )
        # Drop large 2D prediction array for inverse runs to save IPC bandwidth
        res.pop("u_pred", None)
        state = {k: v.cpu() for k, v in model.state_dict().items()} if task.get("keep_state") else None
        return {"task": task, "res": res, "state": state}

    elif kind == "fwd_2d":
        x = np.linspace(0.0, 1.0, 41)
        y = np.linspace(0.0, 1.0, 41)
        t = np.linspace(0.0, 1.0, 21)
        U_exact = heat2d_exact_solution(x, y, t, alpha=ALPHA_TRUE)
        X_grid, Y_grid, T_grid = np.meshgrid(x, y, t, indexing="ij")
        model, res = train_forward_2d(
            X_grid, Y_grid, T_grid, U_exact,
            alpha=ALPHA_TRUE,
            mode=task["mode"],
            seed=task["seed"],
            adam_epochs=task["adam_epochs"],
            lbfgs_iters=task["lbfgs_iters"],
            hidden_dim=task["hidden_dim"],
            n_colloc=task["n_colloc"],
            n_rar_add=task["n_rar_add"],
            device=device,
        )
        # Keep only the t=0.20 slice (index 4) to keep IPC & npz lightweight
        t_idx = int(np.argmin(np.abs(t - 0.20)))
        res["u_pred_slice_t020"] = res.pop("u_pred")[:, :, t_idx]
        state = {k: v.cpu() for k, v in model.state_dict().items()} if task.get("keep_state") else None
        return {"task": task, "res": res, "state": state}

    elif kind == "inv_2d":
        x = np.linspace(0.0, 1.0, 41)
        y = np.linspace(0.0, 1.0, 41)
        t = np.linspace(0.0, 1.0, 21)
        U_exact = heat2d_exact_solution(x, y, t, alpha=ALPHA_TRUE)
        X_grid, Y_grid, T_grid = np.meshgrid(x, y, t, indexing="ij")
        model, res = train_inverse_2d(
            X_grid, Y_grid, T_grid, U_exact,
            alpha_true=ALPHA_TRUE,
            noise_level=task["noise"],
            n_obs=600,
            use_improved=task["use_improved"],
            seed=task["seed"],
            adam_epochs=task["adam_epochs"],
            lbfgs_iters=task["lbfgs_iters"],
            hidden_dim=task["hidden_dim"],
            n_colloc=task["n_colloc"],
            n_rar_add=task["n_rar_add"],
            device=device,
        )
        res.pop("u_pred", None)
        state = {k: v.cpu() for k, v in model.state_dict().items()} if task.get("keep_state") else None
        return {"task": task, "res": res, "state": state}

    raise ValueError(f"Unknown task kind: {kind}")


def dispatch_tasks(tasks: List[Dict[str, Any]], n_gpus: int, workers_override: int = 0) -> List[Dict[str, Any]]:
    """Run tasks in parallel across available GPUs (or sequentially if 1 worker)."""
    n_workers = workers_override if workers_override > 0 else (n_gpus if n_gpus >= 2 else 1)
    for idx, t in enumerate(tasks):
        t["gpu_id"] = (idx % n_gpus) if n_gpus >= 1 else None

    outputs = []
    if n_workers <= 1:
        for i, t in enumerate(tasks, 1):
            out = _run_task(t)
            outputs.append(out)
            _log_task_progress(i, len(tasks), out)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = [ex.submit(_run_task, t) for t in tasks]
            done_cnt = 0
            for fut in as_completed(futs):
                out = fut.result()
                done_cnt += 1
                outputs.append(out)
                _log_task_progress(done_cnt, len(tasks), out)
    return outputs


def _log_task_progress(idx: int, total: int, out: Dict[str, Any]) -> None:
    t = out["task"]
    r = out["res"]
    kind = t["kind"]
    gpu_tag = f"cuda:{t['gpu_id']}" if t["gpu_id"] is not None else "cpu"
    if kind == "fwd_1d":
        print(
            f"[{idx:03d}/{total:03d}][{gpu_tag}][1D-FWD] {t['mode']:12s} s={t['seed']} | "
            f"L2={r['rel_l2']*100:5.2f}%, Shock={r['shock_rmse']:.4f}, w={r['final_w_icbc']:5.2f}, "
            f"t={r['train_time_sec']:5.1f}s (Adam={r['time_adam_pure_sec']}s AW={r['time_aw_sec']}s "
            f"RAR={r['time_rar_sec']}s LBFGS={r['time_lbfgs_sec']}s)"
        )
    elif kind == "inv_1d":
        m = "ff_aw_pinn" if t["use_improved"] else "vanilla_pinn"
        print(
            f"[{idx:03d}/{total:03d}][{gpu_tag}][1D-INV] {m:12s} n={int(t['noise']*100):2d}% s={t['seed']} | "
            f"nu={r['nu_est']:.6f} err={r['nu_rel_err_pct']:5.2f}% ({r['nu_signed_err_pct']:+6.2f}%), "
            f"heldout_L2={r['rel_l2']*100:4.2f}%, t={r['train_time_sec']:5.1f}s"
        )
    elif kind == "fwd_2d":
        print(
            f"[{idx:03d}/{total:03d}][{gpu_tag}][2D-FWD] {t['mode']:12s} s={t['seed']} | "
            f"L2={r['rel_l2']*100:5.2f}%, earlyRMSE={r['early_mode_rmse']:.4f}, w={r['final_w_icbc']:5.2f}, "
            f"t={r['train_time_sec']:5.1f}s"
        )
    elif kind == "inv_2d":
        m = "ff_aw_pinn" if t["use_improved"] else "vanilla_pinn"
        print(
            f"[{idx:03d}/{total:03d}][{gpu_tag}][2D-INV] {m:12s} n={int(t['noise']*100):2d}% s={t['seed']} | "
            f"alpha={r['alpha_est']:.5f} err={r['alpha_rel_err_pct']:5.2f}% ({r['alpha_signed_err_pct']:+6.2f}%), "
            f"heldout_L2={r['rel_l2']*100:4.2f}%, t={r['train_time_sec']:5.1f}s"
        )


def safe_wilcoxon(a: List[float], b: List[float]) -> Dict[str, Any]:
    """Paired two-sided Wilcoxon signed-rank test (a vs b); safe for small N or zero diffs."""
    if len(a) < 5 or len(a) != len(b):
        return {"p_value": None, "statistic": None, "n": len(a)}
    diffs = np.asarray(a) - np.asarray(b)
    if np.allclose(diffs, 0.0):
        return {"p_value": 1.0, "statistic": 0.0, "n": len(a)}
    stat, pval = wilcoxon(a, b, alternative="two-sided")
    return {"p_value": float(pval), "statistic": float(stat), "n": len(a)}


def sample_std(vals: List[float]) -> float:
    """Return sample standard deviation (ddof=1), or 0.0 for single-seed quick runs."""
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def select_median_record(records: List[Dict[str, Any]], key: str = "rel_l2") -> Dict[str, Any]:
    """Return the record closest to the median value (eliminates best-seed cherry-picking)."""
    vals = np.array([r[key] for r in records])
    med = float(np.median(vals))
    idx = int(np.argmin(np.abs(vals - med)))
    return records[idx]


def main():
    args = parse_args()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus > 0 else ["CPU"]

    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    suite_t0 = time.perf_counter()
    print(f"[Info] FF-AW-PINN v3 Suite | GPUs={n_gpus} ({gpu_names}) | quick={args.quick}")

    # 0. Audit exact reference solutions (no boundary clamping!)
    x1d = np.linspace(-1.0, 1.0, 256)
    t1d = np.linspace(0.0, 1.0, 101)
    U1d_exact = burgers_exact_solution(x1d, t1d, nu=NU_TRUE)
    ref_audit_1d = verify_burgers_reference(x1d, t1d, nu=NU_TRUE, run_spectral_check=True)

    x2d = np.linspace(0.0, 1.0, 41)
    y2d = np.linspace(0.0, 1.0, 41)
    t2d = np.linspace(0.0, 1.0, 21)
    U2d_exact = heat2d_exact_solution(x2d, y2d, t2d, alpha=ALPHA_TRUE)
    t2d_slice_idx = int(np.argmin(np.abs(t2d - 0.20)))
    ref_audit_2d = verify_heat2d_reference(alpha=ALPHA_TRUE)

    print(f"[Audit 1D Burgers] raw_bc_err={ref_audit_1d['raw_bc_max_abs_err']:.2e}, "
          f"quad_120_vs_160={ref_audit_1d['quad_120_vs_160_max_diff']:.2e}, "
          f"spectral384_L2={ref_audit_1d['spectral_384_rel_l2_diff']:.2e}")
    print(f"[Audit 2D Heat]    raw_bc_err={ref_audit_2d['raw_bc_max_abs_err']:.2e}, "
          f"raw_ic_err={ref_audit_2d['raw_ic_max_abs_err']:.2e}")

    # Hyperparameters (GPU-native 4x64 width & dense LHS+RAR collocation)
    if args.quick:
        fwd1d_seeds = [42]
        inv1d_seeds = [42]
        fwd2d_seeds = [42]
        inv2d_seeds = [42]
        hidden_dim = 48
        adam_1d, lbfgs_1d, colloc_1d, rar_1d = 400, 150, 1000, 200
        adam_2d, lbfgs_2d, colloc_2d, rar_2d = 400, 150, 1500, 300
        noise_1d = [0.0, 0.05]
        noise_2d = [0.0, 0.05]
    else:
        fwd1d_seeds = list(range(42, 52))   # 10 seeds: 42..51
        inv1d_seeds = list(range(42, 47))   # 5 seeds:  42..46
        fwd2d_seeds = list(range(42, 47))   # 5 seeds:  42..46
        inv2d_seeds = list(range(42, 47))   # 5 seeds:  42..46
        hidden_dim = 64
        adam_1d, lbfgs_1d, colloc_1d, rar_1d = 2000, 800, 3000, 600
        adam_2d, lbfgs_2d, colloc_2d, rar_2d = 2000, 600, 4000, 800
        noise_1d = [0.0, 0.02, 0.05, 0.10]
        noise_2d = [0.0, 0.05]

    fwd1d_modes = [
        ("pure_mlp", "Pure Data MLP"),
        ("vanilla_pinn", "Vanilla PINN"),
        ("only_rar", "Vanilla + RAR only"),
        ("no_fourier", "FF-AW-PINN (w/o FF)"),
        ("no_aw", "FF-AW-PINN (w/o AW)"),
        ("no_rar", "FF-AW-PINN (w/o RAR)"),
        ("ff_aw_pinn", "FF-AW-PINN (Ours)"),
    ]
    fwd2d_modes = [
        ("pure_mlp", "Pure Data MLP"),
        ("vanilla_pinn", "Vanilla PINN"),
        ("ff_aw_pinn", "FF-AW-PINN (Ours)"),
    ]

    # Build complete task queue
    tasks: List[Dict[str, Any]] = []
    for mode_key, _ in fwd1d_modes:
        for s in fwd1d_seeds:
            tasks.append({
                "kind": "fwd_1d", "mode": mode_key, "seed": s,
                "adam_epochs": adam_1d, "lbfgs_iters": lbfgs_1d,
                "hidden_dim": hidden_dim, "n_colloc": colloc_1d, "n_rar_add": rar_1d,
                "keep_state": mode_key in ("vanilla_pinn", "ff_aw_pinn"),
            })
    for noise in noise_1d:
        for mkey, use_imp in [("vanilla_pinn", False), ("ff_aw_pinn", True)]:
            for s in inv1d_seeds:
                tasks.append({
                    "kind": "inv_1d", "model_key": mkey, "use_improved": use_imp,
                    "noise": noise, "seed": s,
                    "adam_epochs": adam_1d, "lbfgs_iters": lbfgs_1d,
                    "hidden_dim": hidden_dim, "n_colloc": colloc_1d, "n_rar_add": rar_1d,
                    "keep_state": (mkey == "ff_aw_pinn" and abs(noise - 0.05) < 1e-9 and s == inv1d_seeds[0]),
                })
    for mode_key, _ in fwd2d_modes:
        for s in fwd2d_seeds:
            tasks.append({
                "kind": "fwd_2d", "mode": mode_key, "seed": s,
                "adam_epochs": adam_2d, "lbfgs_iters": lbfgs_2d,
                "hidden_dim": hidden_dim, "n_colloc": colloc_2d, "n_rar_add": rar_2d,
                "keep_state": mode_key in ("vanilla_pinn", "ff_aw_pinn"),
            })
    for noise in noise_2d:
        for mkey, use_imp in [("vanilla_pinn", False), ("ff_aw_pinn", True)]:
            for s in inv2d_seeds:
                tasks.append({
                    "kind": "inv_2d", "model_key": mkey, "use_improved": use_imp,
                    "noise": noise, "seed": s,
                    "adam_epochs": adam_2d, "lbfgs_iters": lbfgs_2d,
                    "hidden_dim": hidden_dim, "n_colloc": colloc_2d, "n_rar_add": rar_2d,
                    "keep_state": (mkey == "ff_aw_pinn" and abs(noise - 0.05) < 1e-9 and s == inv2d_seeds[0]),
                })

    print(f"[Info] Dispatching {len(tasks)} total tasks across {max(1, n_gpus)} device(s)...")
    outputs = dispatch_tasks(tasks, n_gpus=n_gpus, workers_override=args.workers)

    # ---- Aggregate results cleanly ----
    saved_preds: Dict[str, np.ndarray] = {
        "x_1d": x1d, "t_1d": t1d, "U_1d_exact": U1d_exact,
        "x_2d": x2d, "y_2d": y2d, "t_2d_slice": np.array([t2d[t2d_slice_idx]]),
        "U_2d_exact_t020": U2d_exact[:, :, t2d_slice_idx],
    }

    # 1D Forward aggregation
    fwd1d_grouped: Dict[str, List[Dict[str, Any]]] = {k: [] for k, _ in fwd1d_modes}
    for out in outputs:
        if out["task"]["kind"] == "fwd_1d":
            fwd1d_grouped[out["task"]["mode"]].append(out)

    fwd1d_summary: Dict[str, Any] = {}
    fwd1d_loss_histories: Dict[str, Any] = {}
    per_seed_1d_rows: List[Dict[str, Any]] = []
    timing_rows: List[Dict[str, Any]] = []

    for mode_key, mode_label in fwd1d_modes:
        outs = sorted(fwd1d_grouped[mode_key], key=lambda o: o["task"]["seed"])
        recs = []
        for o in outs:
            r = o["res"]
            s = o["task"]["seed"]
            rec = {
                "seed": s, "rel_l2": r["rel_l2"], "rmse": r["rmse"], "mae": r["mae"],
                "shock_rmse": r["shock_rmse"], "num_params": r["num_params"],
                "train_time_sec": r["train_time_sec"], "time_adam_pure_sec": r["time_adam_pure_sec"],
                "time_aw_sec": r["time_aw_sec"], "time_rar_sec": r["time_rar_sec"],
                "time_lbfgs_sec": r["time_lbfgs_sec"], "final_w_icbc": r["final_w_icbc"],
                "lbfgs_evals": r["lbfgs_evals"], "final_n_colloc": r["final_n_colloc"],
            }
            recs.append(rec)
            per_seed_1d_rows.append({"Model_Key": mode_key, "Model": mode_label, **rec})

        # Select MEDIAN representative seed (transparent, non-cherry-picked)
        med_rec = select_median_record(recs, "rel_l2")
        med_out = [o for o in outs if o["task"]["seed"] == med_rec["seed"]][0]
        saved_preds[f"pred_1d_{mode_key}"] = med_out["res"]["u_pred"]
        fwd1d_loss_histories[mode_key] = med_out["res"]["history"]
        if mode_key in ("vanilla_pinn", "ff_aw_pinn") and med_out["state"] is not None:
            torch.save(med_out["state"], res_dir / f"{mode_key}_1d_forward.pt")

        l2s = [r["rel_l2"] for r in recs]
        q25, q75 = np.percentile(l2s, [25, 75])
        fwd1d_summary[mode_key] = {
            "label": mode_label,
            "n_seeds": len(recs),
            "num_params": recs[0]["num_params"],
            "median_seed": med_rec["seed"],
            "rel_l2_mean": float(np.mean(l2s)),
            "rel_l2_std": sample_std(l2s),
            "rel_l2_median": float(np.median(l2s)),
            "rel_l2_iqr": float(q75 - q25),
            "rel_l2_min": float(np.min(l2s)),
            "rel_l2_max": float(np.max(l2s)),
            "sub1pct_count": int(sum(v < 0.01 for v in l2s)),
            "rmse_mean": float(np.mean([r["rmse"] for r in recs])),
            "mae_mean": float(np.mean([r["mae"] for r in recs])),
            "shock_rmse_mean": float(np.mean([r["shock_rmse"] for r in recs])),
            "final_w_icbc_mean": float(np.mean([r["final_w_icbc"] for r in recs])),
            "train_time_mean": float(np.mean([r["train_time_sec"] for r in recs])),
            "time_adam_pure_mean": float(np.mean([r["time_adam_pure_sec"] for r in recs])),
            "time_aw_mean": float(np.mean([r["time_aw_sec"] for r in recs])),
            "time_rar_mean": float(np.mean([r["time_rar_sec"] for r in recs])),
            "time_lbfgs_mean": float(np.mean([r["time_lbfgs_sec"] for r in recs])),
            "per_seed": recs,
        }
        timing_rows.append({
            "Benchmark": "1D Burgers Forward", "Model": mode_label,
            "Params": recs[0]["num_params"], "Colloc_Final": recs[0]["final_n_colloc"],
            "Adam_s": round(fwd1d_summary[mode_key]["time_adam_pure_mean"], 2),
            "AW_s": round(fwd1d_summary[mode_key]["time_aw_mean"], 2),
            "RAR_s": round(fwd1d_summary[mode_key]["time_rar_mean"], 2),
            "LBFGS_s": round(fwd1d_summary[mode_key]["time_lbfgs_mean"], 2),
            "Total_s": round(fwd1d_summary[mode_key]["train_time_mean"], 2),
        })

    # Wilcoxon statistical significance tests on 1D Forward (FF-AW-PINN vs each baseline/ablation)
    ours_1d_l2 = [r["rel_l2"] for r in fwd1d_summary["ff_aw_pinn"]["per_seed"]]
    wilcoxon_1d_fwd = {}
    for mk, _ in fwd1d_modes:
        if mk != "ff_aw_pinn":
            other_l2 = [r["rel_l2"] for r in fwd1d_summary[mk]["per_seed"]]
            wilcoxon_1d_fwd[f"ff_aw_pinn_vs_{mk}"] = safe_wilcoxon(ours_1d_l2, other_l2)

    # 1D Inverse aggregation
    inv1d_summary: Dict[str, Dict[str, Any]] = {"vanilla_pinn": {}, "ff_aw_pinn": {}}
    inv1d_trajs: Dict[str, Any] = {}
    inv1d_rows: List[Dict[str, Any]] = []
    wilcoxon_1d_inv: Dict[str, Any] = {}

    for noise in noise_1d:
        nkey = f"{int(noise * 100)}%"
        for mkey in ("vanilla_pinn", "ff_aw_pinn"):
            outs = sorted(
                [o for o in outputs if o["task"]["kind"] == "inv_1d"
                 and o["task"]["model_key"] == mkey and abs(o["task"]["noise"] - noise) < 1e-9],
                key=lambda o: o["task"]["seed"],
            )
            recs = []
            for o in outs:
                r = o["res"]
                recs.append({
                    "seed": o["task"]["seed"], "nu_est": r["nu_est"],
                    "nu_rel_err_pct": r["nu_rel_err_pct"], "nu_signed_err_pct": r["nu_signed_err_pct"],
                    "field_rel_l2": r["rel_l2"], "field_rmse": r["rmse"],
                    "shock_obs_frac": r["shock_obs_frac"], "final_w_data": r["final_w_data"],
                    "train_time_sec": r["train_time_sec"], "lbfgs_evals": r["lbfgs_evals"],
                })
                if o["state"] is not None:
                    torch.save(o["state"], res_dir / "ff_aw_pinn_1d_inverse_5pct.pt")

            med_rec = select_median_record(recs, "nu_rel_err_pct")
            med_out = [o for o in outs if o["task"]["seed"] == med_rec["seed"]][0]
            if noise in (0.0, 0.05):
                inv1d_trajs[f"{mkey}_{nkey}"] = {
                    "seed": med_rec["seed"],
                    "steps": med_out["res"]["traj_steps"],
                    "nu_traj": med_out["res"]["nu_traj"],
                    "adam_epochs": adam_1d,
                }

            nu_errs = [r["nu_rel_err_pct"] for r in recs]
            signed_errs = [r["nu_signed_err_pct"] for r in recs]
            fl2s = [r["field_rel_l2"] for r in recs]
            inv1d_summary[mkey][nkey] = {
                "nu_true": NU_TRUE, "n_seeds": len(recs), "median_seed": med_rec["seed"],
                "nu_est_mean": float(np.mean([r["nu_est"] for r in recs])),
                "nu_est_std": sample_std([r["nu_est"] for r in recs]),
                "nu_rel_err_pct_mean": float(np.mean(nu_errs)),
                "nu_rel_err_pct_std": sample_std(nu_errs),
                "nu_rel_err_pct_median": float(np.median(nu_errs)),
                "nu_signed_err_pct_mean": float(np.mean(signed_errs)),
                "field_rel_l2_mean": float(np.mean(fl2s)),
                "field_rel_l2_std": sample_std(fl2s),
                "shock_obs_frac_mean": float(np.mean([r["shock_obs_frac"] for r in recs])),
                "train_time_mean": float(np.mean([r["train_time_sec"] for r in recs])),
                "per_seed": recs,
            }
            inv1d_rows.append({
                "Model": mkey, "Noise": nkey,
                "nu_est_mean": round(inv1d_summary[mkey][nkey]["nu_est_mean"], 6),
                "nu_err_mean": round(inv1d_summary[mkey][nkey]["nu_rel_err_pct_mean"], 2),
                "nu_err_std": round(inv1d_summary[mkey][nkey]["nu_rel_err_pct_std"], 2),
                "nu_err_median": round(inv1d_summary[mkey][nkey]["nu_rel_err_pct_median"], 2),
                "nu_signed_mean": round(inv1d_summary[mkey][nkey]["nu_signed_err_pct_mean"], 2),
                "heldout_L2_pct_mean": round(inv1d_summary[mkey][nkey]["field_rel_l2_mean"] * 100.0, 2),
                "heldout_L2_pct_std": round(inv1d_summary[mkey][nkey]["field_rel_l2_std"] * 100.0, 2),
                "time_s": round(inv1d_summary[mkey][nkey]["train_time_mean"], 2),
            })
        v_errs = [r["nu_rel_err_pct"] for r in inv1d_summary["vanilla_pinn"][nkey]["per_seed"]]
        o_errs = [r["nu_rel_err_pct"] for r in inv1d_summary["ff_aw_pinn"][nkey]["per_seed"]]
        wilcoxon_1d_inv[nkey] = safe_wilcoxon(o_errs, v_errs)

    # 2D Heat Forward aggregation
    fwd2d_summary: Dict[str, Any] = {}
    fwd2d_rows: List[Dict[str, Any]] = []
    for mode_key, mode_label in fwd2d_modes:
        outs = sorted(
            [o for o in outputs if o["task"]["kind"] == "fwd_2d" and o["task"]["mode"] == mode_key],
            key=lambda o: o["task"]["seed"],
        )
        recs = []
        for o in outs:
            r = o["res"]
            recs.append({
                "seed": o["task"]["seed"], "rel_l2": r["rel_l2"], "rmse": r["rmse"],
                "mae": r["mae"], "early_mode_rmse": r["early_mode_rmse"],
                "num_params": r["num_params"], "train_time_sec": r["train_time_sec"],
                "time_adam_pure_sec": r["time_adam_pure_sec"], "time_aw_sec": r["time_aw_sec"],
                "time_rar_sec": r["time_rar_sec"], "time_lbfgs_sec": r["time_lbfgs_sec"],
                "final_w_icbc": r["final_w_icbc"], "final_n_colloc": r["final_n_colloc"],
            })
        med_rec = select_median_record(recs, "rel_l2")
        med_out = [o for o in outs if o["task"]["seed"] == med_rec["seed"]][0]
        saved_preds[f"pred_2d_{mode_key}_t020"] = med_out["res"]["u_pred_slice_t020"]
        if mode_key in ("vanilla_pinn", "ff_aw_pinn") and med_out["state"] is not None:
            torch.save(med_out["state"], res_dir / f"{mode_key}_2d_forward.pt")

        l2s = [r["rel_l2"] for r in recs]
        fwd2d_summary[mode_key] = {
            "label": mode_label, "n_seeds": len(recs), "median_seed": med_rec["seed"],
            "num_params": recs[0]["num_params"],
            "rel_l2_mean": float(np.mean(l2s)), "rel_l2_std": sample_std(l2s),
            "rel_l2_median": float(np.median(l2s)),
            "rmse_mean": float(np.mean([r["rmse"] for r in recs])),
            "mae_mean": float(np.mean([r["mae"] for r in recs])),
            "early_mode_rmse_mean": float(np.mean([r["early_mode_rmse"] for r in recs])),
            "train_time_mean": float(np.mean([r["train_time_sec"] for r in recs])),
            "per_seed": recs,
        }
        fwd2d_rows.append({
            "Model": mode_label, "Params": recs[0]["num_params"],
            "Rel_L2_Mean": round(fwd2d_summary[mode_key]["rel_l2_mean"], 5),
            "Rel_L2_Std": round(fwd2d_summary[mode_key]["rel_l2_std"], 5),
            "Rel_L2_Median": round(fwd2d_summary[mode_key]["rel_l2_median"], 5),
            "Early_Mode_RMSE": round(fwd2d_summary[mode_key]["early_mode_rmse_mean"], 5),
            "Train_Time_s": round(fwd2d_summary[mode_key]["train_time_mean"], 2),
        })
        timing_rows.append({
            "Benchmark": "2D Heat Forward", "Model": mode_label,
            "Params": recs[0]["num_params"], "Colloc_Final": recs[0]["final_n_colloc"],
            "Adam_s": round(float(np.mean([r["time_adam_pure_sec"] for r in recs])), 2),
            "AW_s": round(float(np.mean([r["time_aw_sec"] for r in recs])), 2),
            "RAR_s": round(float(np.mean([r["time_rar_sec"] for r in recs])), 2),
            "LBFGS_s": round(float(np.mean([r["time_lbfgs_sec"] for r in recs])), 2),
            "Total_s": round(fwd2d_summary[mode_key]["train_time_mean"], 2),
        })

    # 2D Heat Inverse aggregation
    inv2d_summary: Dict[str, Dict[str, Any]] = {"vanilla_pinn": {}, "ff_aw_pinn": {}}
    inv2d_trajs: Dict[str, Any] = {}
    inv2d_rows: List[Dict[str, Any]] = []
    for noise in noise_2d:
        nkey = f"{int(noise * 100)}%"
        for mkey in ("vanilla_pinn", "ff_aw_pinn"):
            outs = sorted(
                [o for o in outputs if o["task"]["kind"] == "inv_2d"
                 and o["task"]["model_key"] == mkey and abs(o["task"]["noise"] - noise) < 1e-9],
                key=lambda o: o["task"]["seed"],
            )
            recs = []
            for o in outs:
                r = o["res"]
                recs.append({
                    "seed": o["task"]["seed"], "alpha_est": r["alpha_est"],
                    "alpha_rel_err_pct": r["alpha_rel_err_pct"],
                    "alpha_signed_err_pct": r["alpha_signed_err_pct"],
                    "field_rel_l2": r["rel_l2"], "train_time_sec": r["train_time_sec"],
                })
                if o["state"] is not None:
                    torch.save(o["state"], res_dir / "ff_aw_pinn_2d_inverse_5pct.pt")
            med_rec = select_median_record(recs, "alpha_rel_err_pct")
            med_out = [o for o in outs if o["task"]["seed"] == med_rec["seed"]][0]
            inv2d_trajs[f"{mkey}_{nkey}"] = {
                "seed": med_rec["seed"], "steps": med_out["res"]["traj_steps"],
                "alpha_traj": med_out["res"]["alpha_traj"], "adam_epochs": adam_2d,
            }
            a_errs = [r["alpha_rel_err_pct"] for r in recs]
            fl2s = [r["field_rel_l2"] for r in recs]
            inv2d_summary[mkey][nkey] = {
                "alpha_true": ALPHA_TRUE, "n_seeds": len(recs), "median_seed": med_rec["seed"],
                "alpha_est_mean": float(np.mean([r["alpha_est"] for r in recs])),
                "alpha_rel_err_pct_mean": float(np.mean(a_errs)),
                "alpha_rel_err_pct_std": sample_std(a_errs),
                "alpha_rel_err_pct_median": float(np.median(a_errs)),
                "alpha_signed_err_pct_mean": float(np.mean([r["alpha_signed_err_pct"] for r in recs])),
                "field_rel_l2_mean": float(np.mean(fl2s)),
                "field_rel_l2_std": sample_std(fl2s),
                "train_time_mean": float(np.mean([r["train_time_sec"] for r in recs])),
                "per_seed": recs,
            }
            inv2d_rows.append({
                "Model": mkey, "Noise": nkey,
                "alpha_est_mean": round(inv2d_summary[mkey][nkey]["alpha_est_mean"], 5),
                "alpha_err_mean": round(inv2d_summary[mkey][nkey]["alpha_rel_err_pct_mean"], 2),
                "alpha_err_std": round(inv2d_summary[mkey][nkey]["alpha_rel_err_pct_std"], 2),
                "heldout_L2_pct_mean": round(inv2d_summary[mkey][nkey]["field_rel_l2_mean"] * 100.0, 2),
                "time_s": round(inv2d_summary[mkey][nkey]["train_time_mean"], 2),
            })

    # Save everything
    np.savez_compressed(res_dir / "predictions.npz", **saved_preds)
    full_metrics = {
        "version": "v3",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "n_gpus": n_gpus,
            "gpu_names": gpu_names,
            "platform": platform.platform(),
        },
        "quick_mode": args.quick,
        "nu_true": NU_TRUE,
        "alpha_true": ALPHA_TRUE,
        "reference_audit": {"burgers_1d": ref_audit_1d, "heat_2d": ref_audit_2d},
        "config": {
            "hidden_dim": hidden_dim, "num_layers": 4,
            "fwd1d_seeds": fwd1d_seeds, "inv1d_seeds": inv1d_seeds,
            "fwd2d_seeds": fwd2d_seeds, "inv2d_seeds": inv2d_seeds,
            "adam_1d": adam_1d, "lbfgs_1d": lbfgs_1d, "colloc_1d": colloc_1d, "rar_1d": rar_1d,
            "adam_2d": adam_2d, "lbfgs_2d": lbfgs_2d, "colloc_2d": colloc_2d, "rar_2d": rar_2d,
            "inv1d_n_obs": 400, "inv2d_n_obs": 600,
        },
        "total_wall_time_sec": round(time.perf_counter() - suite_t0, 2),
        "forward_1d": fwd1d_summary,
        "loss_histories_1d": fwd1d_loss_histories,
        "wilcoxon_1d_forward": wilcoxon_1d_fwd,
        "inverse_1d": inv1d_summary,
        "inverse_1d_trajs": inv1d_trajs,
        "wilcoxon_1d_inverse": wilcoxon_1d_inv,
        "forward_2d": fwd2d_summary,
        "inverse_2d": inv2d_summary,
        "inverse_2d_trajs": inv2d_trajs,
    }
    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2, ensure_ascii=False)

    fwd1d_csv = []
    for k, v in fwd1d_summary.items():
        fwd1d_csv.append({
            "Model": v["label"], "Params": v["num_params"], "Median_Seed": v["median_seed"],
            "Rel_L2_Mean": round(v["rel_l2_mean"], 5), "Rel_L2_Std": round(v["rel_l2_std"], 5),
            "Rel_L2_Median": round(v["rel_l2_median"], 5), "Rel_L2_IQR": round(v["rel_l2_iqr"], 5),
            "Rel_L2_Best": round(v["rel_l2_min"], 5), "Sub1Pct": f"{v['sub1pct_count']}/{v['n_seeds']}",
            "RMSE": round(v["rmse_mean"], 5), "MAE": round(v["mae_mean"], 5),
            "Shock_RMSE": round(v["shock_rmse_mean"], 5), "Train_Time_s": round(v["train_time_mean"], 2),
        })
    pd.DataFrame(fwd1d_csv).to_csv(res_dir / "forward_1d_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_seed_1d_rows).to_csv(res_dir / "per_seed_forward_1d.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(inv1d_rows).to_csv(res_dir / "inverse_1d_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fwd2d_rows).to_csv(res_dir / "forward_2d_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(inv2d_rows).to_csv(res_dir / "inverse_2d_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(timing_rows).to_csv(res_dir / "timing_breakdown.csv", index=False, encoding="utf-8-sig")
    print(f"\n[Done] v3 Suite ({len(tasks)} runs) finished in {full_metrics['total_wall_time_sec']:.1f}s -> {res_dir}")


if __name__ == "__main__":
    main()
