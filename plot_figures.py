"""Generate 6 publication-quality (300 DPI) figures for the FF-AW-PINN paper (v3).

Fixes all visual polish findings & adds 2D Multi-Mode Heat Conduction benchmark (Fig 6):
- Fig 1: Clean architecture diagram (fixed RAR feedback arrow vs. label alignment)
- Fig 2: 1D Burgers exact solution & error heatmaps using MEDIAN seed (explicitly labeled)
- Fig 3: 1D Burgers spatial slices using MEDIAN seed (fixed inset title margin)
- Fig 4: 1D Burgers 3-panel (Adam loss + RAR triggers, dynamic w_icbc curve, 10-seed boxplot)
- Fig 5: 1D Burgers inverse smooth Adam+L-BFGS trajectory + 5-seed noise robustness bars
- Fig 6: 2D Multi-Mode Heat Conduction (exact field, Vanilla vs. FF-AW-PINN error maps, alpha inverse)
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.linewidth"] = 0.9


def save_fig(fig: plt.Figure, name: str, out_dirs):
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved {name}")


def plot_fig1_architecture(out_dirs):
    """Figure 1: FF-AW-PINN framework schematic (zero arrow-text overlap)."""
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc, ec="#2c3e50", fs=8.5, bold=False):
        box = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.3
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#1a252f"
        )

    def arrow(x1, y1, x2, y2, color="#34495e"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.4, color=color)
        )

    ax.text(
        5.5, 4.30,
        "FF-AW-PINN 通用框架（1D 激波流体 & 2D 多模传热）：LHS 采样 + 各向异性傅里叶特征 + 阻尼 AW + 两轮 RAR",
        ha="center", va="center", fontsize=10.8, fontweight="bold", color="#1a252f"
    )

    draw_box(0.25, 2.45, 1.55, 1.15, "时空输入 v\n1D: (x, t)\n2D: (x, y, t)\nLHS 配点 + 观测点", "#e8f4f8", "#2980b9", fs=8.3, bold=True)
    draw_box(0.25, 0.45, 1.55, 1.18, "两轮 RAR 残差采样\n(45% & 75% Adam)\n\n自动聚焦高梯度区域", "#fef5e7", "#d35400", fs=8.1)
    draw_box(2.25, 2.45, 1.95, 1.15, "各向异性有界傅里叶\n$\\gamma(v)=[v,\\sin(vB),\\cos(vB)]$\n截断正态固定矩阵 B\n(缓解频谱偏差)", "#eafaf1", "#27ae60", fs=8.0, bold=True)
    draw_box(4.65, 2.45, 1.65, 1.15, "紧凑 Tanh MLP\n4 × 64 隐藏层\n\n输出场预测\n$\\hat{u}(x,[y,]t)$", "#ebf5fb", "#2471a3", fs=8.4, bold=True)
    draw_box(6.75, 2.45, 1.90, 1.15, "PyTorch 自动微分\n一阶/二阶时空偏导\n1D Burgers / 2D 热传导\nPDE 残差 $f$", "#f4ecf7", "#8e44ad", fs=8.1, bold=True)
    draw_box(9.10, 2.45, 1.65, 1.15, "平方根阻尼梯度比 AW\n$w^{(0)}=1.0$ 公平起步\n仅统计主干参数 $\\theta$\n$\\mathcal{L}=w\\mathcal{L}_{anchor}+\\mathcal{L}_{PDE}$", "#fdedec", "#c0392b", fs=7.8, bold=True)

    draw_box(4.50, 0.45, 2.95, 1.18, "两阶段联合优化 (Adam + L-BFGS)\n• 正演：固定物理参数，求解全场演化\n• 反演：联合优化 $\\log(\\hat{\\nu})$ 或 $\\log(\\hat{\\alpha})$", "#f2f4f4", "#34495e", fs=8.1)
    draw_box(7.90, 0.45, 2.85, 1.18, "跨维度验证与输出\n• 1D 激波重建与粘性系数 $\\nu$ 反演\n• 2D 多模温度场与热扩散率 $\\alpha$ 反演", "#e8f8f5", "#16a085", fs=8.1)

    arrow(1.82, 3.02, 2.23, 3.02)
    arrow(4.22, 3.02, 4.63, 3.02)
    arrow(6.32, 3.02, 6.73, 3.02)
    arrow(8.67, 3.02, 9.08, 3.02)
    arrow(1.02, 1.65, 1.02, 2.43, "#d35400")
    arrow(7.70, 2.43, 7.70, 2.02, "#8e44ad")
    ax.plot([7.70, 1.02], [2.02, 2.02], color="#d35400", lw=1.25, ls="--")
    # Place text cleanly in the left half (away from the vertical arrow at x=5.48)
    ax.text(3.15, 2.16, "高 PDE 残差反馈引导两轮 RAR 加密采样", ha="center", va="center", fontsize=8.0, color="#b94a00")
    arrow(9.92, 2.43, 9.92, 1.65, "#c0392b")
    arrow(7.88, 1.04, 7.47, 1.04, "#34495e")
    arrow(5.48, 1.65, 5.48, 2.43, "#34495e")

    save_fig(fig, "fig1_ff_aw_pinn_architecture.png", out_dirs)


def plot_fig2_heatmaps_1d(preds, metrics, out_dirs):
    """Figure 2: 1D Burgers exact solution + MEDIAN-seed absolute error heatmaps."""
    x, t, U_exact = preds["x_1d"], preds["t_1d"], preds["U_1d_exact"]
    u_mlp = preds["pred_1d_pure_mlp"]
    u_van = preds["pred_1d_vanilla_pinn"]
    u_ours = preds["pred_1d_ff_aw_pinn"]

    s_mlp = metrics["forward_1d"]["pure_mlp"]["median_seed"]
    s_van = metrics["forward_1d"]["vanilla_pinn"]["median_seed"]
    s_ours = metrics["forward_1d"]["ff_aw_pinn"]["median_seed"]

    err_mlp = np.abs(u_mlp - U_exact)
    err_van = np.abs(u_van - U_exact)
    err_ours = np.abs(u_ours - U_exact)
    vmax_pinn = max(float(np.percentile(np.concatenate([err_van.ravel(), err_ours.ravel()]), 99.5)), 0.015)

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.5), sharex=True, sharey=True)
    extent = [t.min(), t.max(), x.min(), x.max()]

    im0 = axes[0, 0].imshow(U_exact, extent=extent, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0, 0].set_title("(a) 1D Burgers 精确参考解 $u(x, t)$", fontsize=10.5, fontweight="bold")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.03, label="$u(x, t)$")

    im1 = axes[0, 1].imshow(err_mlp, extent=extent, origin="lower", aspect="auto", cmap="inferno",
                            vmin=0, vmax=max(0.25, float(np.percentile(err_mlp, 98))))
    axes[0, 1].set_title(f"(b) 纯数据 MLP 绝对误差（中位数代表 seed={s_mlp}）", fontsize=10.2, fontweight="bold")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.03, label="绝对误差")

    im2 = axes[1, 0].imshow(err_van, extent=extent, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=vmax_pinn)
    axes[1, 0].set_title(f"(c) 标准 PINN 绝对误差（中位数代表 seed={s_van}）", fontsize=10.2, fontweight="bold")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.03, label="绝对误差")

    im3 = axes[1, 1].imshow(err_ours, extent=extent, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=vmax_pinn)
    axes[1, 1].set_title(f"(d) 本文 FF-AW-PINN 绝对误差（中位数代表 seed={s_ours}）", fontsize=10.2, fontweight="bold")
    fig.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.03, label="绝对误差")

    for ax in axes[1, :]:
        ax.set_xlabel("时间 $t$")
    for ax in axes[:, 0]:
        ax.set_ylabel("空间位置 $x$")

    fig.suptitle("一维粘性 Burgers 方程正演流场与绝对误差时空分布对比（均取中位数代表性种子）", fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig2_spacetime_error_heatmaps.png", out_dirs)


def plot_fig3_slices_1d(preds, metrics, out_dirs):
    """Figure 3: 1D spatial profiles at t = 0.25, 0.50, 0.75 (median seeds, clean inset margin)."""
    x, t, U_exact = preds["x_1d"], preds["t_1d"], preds["U_1d_exact"]
    u_mlp = preds["pred_1d_pure_mlp"]
    u_van = preds["pred_1d_vanilla_pinn"]
    u_ours = preds["pred_1d_ff_aw_pinn"]

    s_van = metrics["forward_1d"]["vanilla_pinn"]["median_seed"]
    s_ours = metrics["forward_1d"]["ff_aw_pinn"]["median_seed"]

    times_show = [0.25, 0.50, 0.75]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2), sharey=True)

    for idx, t_val in enumerate(times_show):
        j = int(np.argmin(np.abs(t - t_val)))
        ax = axes[idx]
        ax.plot(x, U_exact[:, j], color="#111111", lw=2.2, label="精确参考解")
        ax.plot(x, u_mlp[:, j], color="#95a5a6", lw=1.6, ls=":", label="纯数据 MLP (中位数)")
        ax.plot(x, u_van[:, j], color="#2980b9", lw=1.7, ls="--", label=f"标准 PINN (seed={s_van})")
        ax.plot(x, u_ours[:, j], color="#e74c3c", lw=1.8, ls="-.", label=f"FF-AW-PINN (seed={s_ours})")
        ax.set_title(f"$t = {t[j]:.2f}$", fontsize=11, fontweight="bold")
        ax.set_xlabel("空间位置 $x$")
        ax.set_ylim(-1.15, 1.15)
        ax.grid(True, alpha=0.3, ls="--")

        if t_val >= 0.50:
            # Clean inset lowered slightly so title never touches top axes border
            ins = ax.inset_axes([0.55, 0.46, 0.41, 0.39])
            mask = (x >= -0.10) & (x <= 0.10)
            ins.plot(x[mask], U_exact[mask, j], color="#111111", lw=1.8)
            ins.plot(x[mask], u_van[mask, j], color="#2980b9", lw=1.4, ls="--")
            ins.plot(x[mask], u_ours[mask, j], color="#e74c3c", lw=1.5, ls="-.")
            ins.set_xlim(-0.10, 0.10)
            ins.set_xticks([-0.1, 0.0, 0.1])
            ins.tick_params(labelsize=7.3)
            ins.grid(True, alpha=0.25)
            ins.set_title("激波区放大", fontsize=7.8, pad=2.5)

    axes[0].set_ylabel("$u(x, t)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9.4, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig3_spatial_slices_comparison.png", out_dirs)


def plot_fig4_loss_aw_ablation_1d(metrics, out_dirs):
    """Figure 4 (3 panels): Loss + RAR triggers, dynamic w_icbc curve, 10-seed ablation boxplot."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.5))

    hist_van = metrics["loss_histories_1d"]["vanilla_pinn"]
    hist_ours = metrics["loss_histories_1d"]["ff_aw_pinn"]

    ax1.semilogy(hist_van["epoch"], hist_van["loss_icbc"], color="#2980b9", lw=1.5, ls="--", label="标准 PINN ($\\mathcal{L}_{IC/BC}$)")
    ax1.semilogy(hist_van["epoch"], hist_van["loss_pde"], color="#85c1e9", lw=1.5, ls=":", label="标准 PINN ($\\mathcal{L}_{PDE}$)")
    ax1.semilogy(hist_ours["epoch"], hist_ours["loss_icbc"], color="#c0392b", lw=1.8, label="FF-AW-PINN ($\\mathcal{L}_{IC/BC}$)")
    ax1.semilogy(hist_ours["epoch"], hist_ours["loss_pde"], color="#e67e22", lw=1.8, ls="-.", label="FF-AW-PINN ($\\mathcal{L}_{PDE}$)")
    rar_eps = hist_ours.get("rar_trigger_epoch") or []
    for idx, rep in enumerate(rar_eps):
        ax1.axvline(rep, color="#7d3c98", lw=1.1, ls="--", alpha=0.75, label="RAR 触发点" if idx == 0 else None)
    ax1.set_title("(a) Adam 阶段损失收敛与 RAR 触发点", fontsize=10.4, fontweight="bold")
    ax1.set_xlabel("迭代步数 (Epoch)")
    ax1.set_ylabel("损失值（对数坐标）")
    ax1.grid(True, which="both", alpha=0.25, ls="--")
    ax1.legend(fontsize=7.6, frameon=True, loc="upper right")

    ax2.plot(hist_van["epoch"], hist_van["w_icbc"], color="#7f8c8d", lw=1.7, ls="--", label="标准 PINN (固定 $w=1.0$)")
    ax2.plot(hist_ours["epoch"], hist_ours["w_icbc"], color="#c0392b", lw=2.1, label="FF-AW-PINN (动态 $w_{IC/BC}$)")
    if "no_fourier" in metrics["loss_histories_1d"]:
        h_nf = metrics["loss_histories_1d"]["no_fourier"]
        ax2.plot(h_nf["epoch"], h_nf["w_icbc"], color="#2980b9", lw=1.6, ls="-.", label="w/o FF (动态 $w_{IC/BC}$)")
    for rep in rar_eps:
        ax2.axvline(rep, color="#7d3c98", lw=1.0, ls="--", alpha=0.6)
    ax2.set_title("(b) 阻尼自适应权重 $w_{IC/BC}$ 动态演化轨迹", fontsize=10.4, fontweight="bold")
    ax2.set_xlabel("迭代步数 (Epoch)")
    ax2.set_ylabel("自适应权重 $w_{IC/BC}$")
    ax2.grid(True, alpha=0.3, ls="--")
    ax2.legend(fontsize=8.0, frameon=True)

    ablation_keys = ["vanilla_pinn", "only_rar", "no_fourier", "no_aw", "no_rar", "ff_aw_pinn"]
    ablation_keys = [k for k in ablation_keys if k in metrics["forward_1d"]]
    label_map = {
        "vanilla_pinn": "标准\nPINN",
        "only_rar": "仅 RAR",
        "no_fourier": "去 FF\n(AW+RAR)",
        "no_aw": "去 AW\n(FF+RAR)",
        "no_rar": "去 RAR\n(FF+AW)",
        "ff_aw_pinn": "完整\nFF-AW-PINN",
    }
    colors = ["#95a5a6", "#af7ac5", "#5dade2", "#58d68d", "#f5b041", "#e74c3c"][:len(ablation_keys)]
    data_groups = [[r["rel_l2"] * 100.0 for r in metrics["forward_1d"][k]["per_seed"]] for k in ablation_keys]

    bp = ax3.boxplot(data_groups, patch_artist=True, widths=0.52, showfliers=False,
                     medianprops=dict(color="#111111", lw=1.6))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
        patch.set_edgecolor("#2c3e50")

    rng = np.random.default_rng(0)
    global_max = max(max(g) for g in data_groups)
    for i, vals in enumerate(data_groups, start=1):
        xs = i + rng.uniform(-0.14, 0.14, size=len(vals))
        ax3.scatter(xs, vals, color="#1a252f", s=18, zorder=4, alpha=0.82)
        mean_v = float(np.mean(vals))
        ax3.text(i, max(vals) + global_max * 0.035,
                 f"{mean_v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax3.set_ylim(-1.2, global_max * 1.18)
    ax3.set_xticks(range(1, len(ablation_keys) + 1))
    ax3.set_xticklabels([label_map[k] for k in ablation_keys], fontsize=8.3)
    ax3.set_ylabel("全场相对 $L_2$ 误差 (%)")
    n_seeds = metrics["forward_1d"][ablation_keys[0]]["n_seeds"]
    ax3.set_title(f"(c) 1D 消融实验分布（{n_seeds} 种子箱线图与均值）", fontsize=10.4, fontweight="bold")
    ax3.grid(True, axis="y", alpha=0.3, ls="--")

    fig.tight_layout()
    save_fig(fig, "fig4_convergence_and_ablation.png", out_dirs)


def plot_fig5_inverse_1d(metrics, out_dirs):
    """Figure 5: 1D Burgers inverse nu trajectory + 5-seed noise robustness."""
    nu_true = metrics["nu_true"]
    trajs = metrics["inverse_1d_trajs"]
    inv = metrics["inverse_1d"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    ax1.axhline(nu_true, color="#111111", lw=1.8, ls="--", label=f"真实值 $\\nu = 0.01/\\pi \\approx {nu_true:.5f}$")
    adam_boundary = None
    for key, lbl, col, ls in [
        ("vanilla_pinn_0%", "标准 PINN (0% 噪声)", "#2980b9", ":"),
        ("ff_aw_pinn_0%", "FF-AW-PINN (0% 噪声)", "#27ae60", "-"),
        ("vanilla_pinn_5%", "标准 PINN (5% 噪声)", "#8e44ad", "--"),
        ("ff_aw_pinn_5%", "FF-AW-PINN (5% 噪声)", "#e74c3c", "-."),
    ]:
        if key in trajs:
            ax1.plot(trajs[key]["steps"], trajs[key]["nu_traj"], color=col, lw=1.9, ls=ls, label=lbl)
            adam_boundary = trajs[key].get("adam_epochs")

    if adam_boundary is not None:
        ax1.axvline(adam_boundary, color="#7f8c8d", lw=1.1, ls="--", alpha=0.8)
        ax1.text(adam_boundary + 30, ax1.get_ylim()[1] * 0.85, "切换 L-BFGS", fontsize=8.2, color="#555555")

    ax1.set_title("(a) 1D 未知粘性系数 $\\nu$ 反演轨迹（中位数种子）", fontsize=10.4, fontweight="bold")
    ax1.set_xlabel("累计优化步数（Adam + L-BFGS 评估次数）")
    ax1.set_ylabel("辨识粘性系数 $\\hat{\\nu}$")
    ax1.grid(True, alpha=0.3, ls="--")
    ax1.legend(fontsize=8.0, frameon=True)

    noise_keys = [nk for nk in ["0%", "2%", "5%", "10%"] if nk in inv["ff_aw_pinn"]]
    x_pos = np.arange(len(noise_keys))
    van_means = [inv["vanilla_pinn"][nk]["nu_rel_err_pct_mean"] for nk in noise_keys]
    van_stds = [inv["vanilla_pinn"][nk]["nu_rel_err_pct_std"] for nk in noise_keys]
    ours_means = [inv["ff_aw_pinn"][nk]["nu_rel_err_pct_mean"] for nk in noise_keys]
    ours_stds = [inv["ff_aw_pinn"][nk]["nu_rel_err_pct_std"] for nk in noise_keys]

    w = 0.34
    van_low = [min(m, s) for m, s in zip(van_means, van_stds)]
    ours_low = [min(m, s) for m, s in zip(ours_means, ours_stds)]
    b1 = ax2.bar(x_pos - w / 2, van_means, yerr=[van_low, van_stds], capsize=3.5, width=w,
                 color="#5dade2", edgecolor="#2c3e50", label="标准 PINN")
    b2 = ax2.bar(x_pos + w / 2, ours_means, yerr=[ours_low, ours_stds], capsize=3.5, width=w,
                 color="#e74c3c", edgecolor="#2c3e50", label="FF-AW-PINN (本文)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(noise_keys)
    n_inv_seeds = inv["ff_aw_pinn"][noise_keys[0]]["n_seeds"]
    ax2.set_xlabel(f"高斯观测噪声水平（$N_{{obs}}=400$，{n_inv_seeds} 种子均值 $\\pm$ 标准差）")
    ax2.set_ylabel("参数 $\\nu$ 反演相对误差 (%)")
    ax2.set_title("(b) 不同观测噪声下的物理参数反演鲁棒性", fontsize=10.4, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3, ls="--")
    ax2.legend(fontsize=9)

    y_top = max([m + s for m, s in zip(van_means, van_stds)] + [m + s for m, s in zip(ours_means, ours_stds)])
    ax2.set_ylim(0, max(y_top * 1.15, 5.0))
    for bars, stds in ((b1, van_stds), (b2, ours_stds)):
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + sd + y_top * 0.02,
                     f"{h:.2f}%", ha="center", va="bottom", fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig5_inverse_identification_and_robustness.png", out_dirs)


def plot_fig6_heat2d(preds, metrics, out_dirs):
    """Figure 6: 2D Multi-Mode Transient Heat Conduction forward error & alpha inverse comparison."""
    x, y = preds["x_2d"], preds["y_2d"]
    U_ex = preds["U_2d_exact_t020"]
    U_van = preds["pred_2d_vanilla_pinn_t020"]
    U_ours = preds["pred_2d_ff_aw_pinn_t020"]
    t_val = float(preds["t_2d_slice"][0])

    s_van = metrics["forward_2d"]["vanilla_pinn"]["median_seed"]
    s_ours = metrics["forward_2d"]["ff_aw_pinn"]["median_seed"]
    err_van = np.abs(U_van - U_ex)
    err_ours = np.abs(U_ours - U_ex)
    vmax_err = max(float(np.percentile(np.concatenate([err_van.ravel(), err_ours.ravel()]), 99.5)), 0.005)

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 3.9))
    extent = [x.min(), x.max(), y.min(), y.max()]

    im0 = axes[0].imshow(U_ex.T, extent=extent, origin="lower", aspect="equal", cmap="coolwarm")
    axes[0].set_title(f"(a) 2D 精确温度场 ($t={t_val:.2f}$)", fontsize=10.0, fontweight="bold")
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(err_van.T, extent=extent, origin="lower", aspect="equal", cmap="inferno", vmin=0, vmax=vmax_err)
    axes[1].set_title(f"(b) 标准 PINN 误差 (seed={s_van})", fontsize=10.0, fontweight="bold")
    axes[1].set_xlabel("$x$")
    axes[1].set_ylabel("$y$")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(err_ours.T, extent=extent, origin="lower", aspect="equal", cmap="inferno", vmin=0, vmax=vmax_err)
    axes[2].set_title(f"(c) FF-AW-PINN 误差 (seed={s_ours})", fontsize=10.0, fontweight="bold")
    axes[2].set_xlabel("$x$")
    axes[2].set_ylabel("$y$")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    # Panel (d): 2D Inverse alpha identification error across 0% and 5% noise
    inv2d = metrics["inverse_2d"]
    nkeys = [nk for nk in ["0%", "5%"] if nk in inv2d["ff_aw_pinn"]]
    xp = np.arange(len(nkeys))
    vm = [inv2d["vanilla_pinn"][nk]["alpha_rel_err_pct_mean"] for nk in nkeys]
    vs = [inv2d["vanilla_pinn"][nk]["alpha_rel_err_pct_std"] for nk in nkeys]
    om = [inv2d["ff_aw_pinn"][nk]["alpha_rel_err_pct_mean"] for nk in nkeys]
    os_ = [inv2d["ff_aw_pinn"][nk]["alpha_rel_err_pct_std"] for nk in nkeys]
    vl = [min(m, s) for m, s in zip(vm, vs)]
    ol = [min(m, s) for m, s in zip(om, os_)]

    w = 0.32
    b1 = axes[3].bar(xp - w / 2, vm, yerr=[vl, vs], capsize=3.5, width=w, color="#5dade2", edgecolor="#2c3e50", label="标准 PINN")
    b2 = axes[3].bar(xp + w / 2, om, yerr=[ol, os_], capsize=3.5, width=w, color="#e74c3c", edgecolor="#2c3e50", label="FF-AW-PINN")
    axes[3].set_xticks(xp)
    axes[3].set_xticklabels([f"{nk} 噪声" for nk in nkeys])
    axes[3].set_ylabel("热扩散系数 $\\alpha$ 反演误差 (%)")
    n2s = inv2d["ff_aw_pinn"][nkeys[0]]["n_seeds"]
    axes[3].set_title(f"(d) 2D 热扩散率反演（{n2s} 种子）", fontsize=10.0, fontweight="bold")
    axes[3].grid(True, axis="y", alpha=0.3, ls="--")
    axes[3].legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True)
    yt = max([m + s for m, s in zip(vm, vs)] + [m + s for m, s in zip(om, os_)])
    axes[3].set_ylim(0, max(yt * 1.32, 2.5))
    for bars, stds in ((b1, vs), (b2, os_)):
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            axes[3].text(bar.get_x() + bar.get_width() / 2, h + sd + max(yt, 2.0) * 0.025,
                         f"{h:.2f}%", ha="center", va="bottom", fontsize=8.0)

    fig.suptitle("二维瞬态多模态热传导跨维度验证：正演误差对比与未知热扩散系数 $\\alpha$ 反演", fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig6_heat2d_multiphysics_validation.png", out_dirs)


def main():
    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    out_dirs = [root.parent / "figures", root / "figures"]

    with open(res_dir / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    preds = np.load(res_dir / "predictions.npz")

    plot_fig1_architecture(out_dirs)
    plot_fig2_heatmaps_1d(preds, metrics, out_dirs)
    plot_fig3_slices_1d(preds, metrics, out_dirs)
    plot_fig4_loss_aw_ablation_1d(metrics, out_dirs)
    plot_fig5_inverse_1d(metrics, out_dirs)
    if "U_2d_exact_t020" in preds and "forward_2d" in metrics:
        plot_fig6_heat2d(preds, metrics, out_dirs)
    print("[Done] All 6 publication figures (v3) generated at 300 DPI.")


if __name__ == "__main__":
    main()
