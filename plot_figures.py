"""Generate 5 publication-quality (300 DPI) figures for the FF-AW-PINN paper (v2).

Upgrades:
- Fig 1: Reflects LHS sampling, Wang et al. (2021) max-to-mean gradient AW, and 2-round RAR
- Fig 2: Exact solution + absolute error heatmaps (Pure MLP vs. Vanilla PINN vs. FF-AW-PINN)
- Fig 3: Spatial slices at t = 0.25, 0.50, 0.75 with zoomed shock inset
- Fig 4 (3 panels): (a) Adam loss curves with RAR trigger vertical markers;
                    (b) Dynamic adaptive weight w_icbc trajectory (starting fairly at 1.0);
                    (c) 5-seed ablation boxplot + jittered per-seed points (including 'only_rar')
- Fig 5 (2 panels): (a) Smooth Adam + L-BFGS nu convergence trajectories;
                    (b) Multi-seed (mean +/- std) noise robustness across 0%-10% noise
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
    """Figure 1: FF-AW-PINN framework & physics-embedding schematic."""
    fig, ax = plt.subplots(figsize=(10.8, 4.5))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc, ec="#2c3e50", fs=8.6, bold=False):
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
        5.4, 4.22,
        "FF-AW-PINN 整体框架：LHS 采样 + 多尺度傅里叶特征 + 梯度比动态权重 + 两轮 RAR 加密",
        ha="center", va="center", fontsize=11.2, fontweight="bold", color="#1a252f"
    )

    draw_box(0.25, 2.38, 1.50, 1.15, "时空输入 (x, t)\n\n初边值 + LHS 配点\n+ 稀疏含噪观测点", "#e8f4f8", "#2980b9", fs=8.5, bold=True)
    draw_box(0.25, 0.52, 1.50, 1.18, "两轮 RAR 残差采样\n(45% & 75% Adam)\n\n自动聚焦高梯度激波区", "#fef5e7", "#d35400", fs=8.2)
    draw_box(2.20, 2.38, 1.90, 1.15, "多尺度有界傅里叶特征\n$\\gamma(v)=[v,\\sin(vB),\\cos(vB)]$\n空间/时间各向异性尺度\n(缓解频谱偏差)", "#eafaf1", "#27ae60", fs=8.1, bold=True)
    draw_box(4.55, 2.38, 1.65, 1.15, "轻量 Tanh MLP\n4 × 48 隐藏层\n\n输出流场预测\n$\\hat{u}(x, t)$", "#ebf5fb", "#2471a3", fs=8.5, bold=True)
    draw_box(6.65, 2.38, 1.85, 1.15, "PyTorch 自动微分\n$\\partial\\hat{u}/\\partial t,\\;\\partial\\hat{u}/\\partial x,\\;\\partial^2\\hat{u}/\\partial x^2$\nBurgers PDE 残差\n$f = \\hat{u}_t + \\hat{u}\\hat{u}_x - \\hat{\\nu}\\hat{u}_{xx}$", "#f4ecf7", "#8e44ad", fs=8.1, bold=True)
    draw_box(8.95, 2.38, 1.60, 1.15, "最大-均值梯度比 AW\n$w^{(0)} = 1.0$ 公平起步\n$\\mathcal{L}=w\\mathcal{L}_{IC/BC/data}+\\mathcal{L}_{PDE}$", "#fdedec", "#c0392b", fs=8.0, bold=True)

    draw_box(4.55, 0.52, 2.75, 1.18, "两阶段联合优化 (Adam + L-BFGS)\n• 正演：固定 $\\nu$，求解全场 $\\hat{u}(x, t)$\n• 反演：联合优化可学习 $\\log(\\hat{\\nu})$", "#f2f4f4", "#34495e", fs=8.2)
    draw_box(7.75, 0.52, 2.80, 1.18, "科学机理与工程输出\n• 激波过渡层高精度无网格重建\n• 0%–10% 含噪稀疏观测下反演 $\\nu$", "#e8f8f5", "#16a085", fs=8.2)

    arrow(1.77, 2.95, 2.18, 2.95)
    arrow(4.12, 2.95, 4.53, 2.95)
    arrow(6.22, 2.95, 6.63, 2.95)
    arrow(8.52, 2.95, 8.93, 2.95)
    arrow(1.00, 1.72, 1.00, 2.36, "#d35400")
    arrow(7.55, 2.36, 7.55, 2.00, "#8e44ad")
    ax.plot([7.55, 1.00], [2.00, 2.00], color="#d35400", lw=1.2, ls="--")
    ax.text(4.3, 2.11, "高 PDE 残差反馈引导两轮 RAR 加密采样", ha="center", va="center", fontsize=8.0, color="#b94a00")
    arrow(9.75, 2.36, 9.75, 1.72, "#c0392b")
    arrow(7.73, 1.11, 7.32, 1.11, "#34495e")
    arrow(5.38, 1.72, 5.38, 2.36, "#34495e")

    save_fig(fig, "fig1_ff_aw_pinn_architecture.png", out_dirs)


def plot_fig2_heatmaps(preds, out_dirs):
    """Figure 2: Exact solution + Absolute error heatmaps across 3 models."""
    x, t, U_exact = preds["x"], preds["t"], preds["U_exact"]
    u_mlp = preds["pred_pure_mlp"]
    u_van = preds["pred_vanilla_pinn"]
    u_ours = preds["pred_ff_aw_pinn"]

    err_mlp = np.abs(u_mlp - U_exact)
    err_van = np.abs(u_van - U_exact)
    err_ours = np.abs(u_ours - U_exact)
    vmax_pinn = max(float(np.percentile(np.concatenate([err_van.ravel(), err_ours.ravel()]), 99.5)), 0.015)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), sharex=True, sharey=True)
    extent = [t.min(), t.max(), x.min(), x.max()]

    im0 = axes[0, 0].imshow(U_exact, extent=extent, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0, 0].set_title("(a) Burgers 方程精确参考解 $u(x, t)$", fontsize=10.5, fontweight="bold")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.03, label="$u(x, t)$")

    im1 = axes[0, 1].imshow(err_mlp, extent=extent, origin="lower", aspect="auto", cmap="inferno",
                            vmin=0, vmax=max(0.25, float(np.percentile(err_mlp, 98))))
    axes[0, 1].set_title("(b) 纯数据 MLP 绝对误差 $|\\hat{u} - u|$", fontsize=10.5, fontweight="bold")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.03, label="绝对误差")

    im2 = axes[1, 0].imshow(err_van, extent=extent, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=vmax_pinn)
    axes[1, 0].set_title("(c) 标准 PINN 绝对误差 $|\\hat{u} - u|$", fontsize=10.5, fontweight="bold")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.03, label="绝对误差")

    im3 = axes[1, 1].imshow(err_ours, extent=extent, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=vmax_pinn)
    axes[1, 1].set_title("(d) 本文 FF-AW-PINN 绝对误差 $|\\hat{u} - u|$", fontsize=10.5, fontweight="bold")
    fig.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.03, label="绝对误差")

    for ax in axes[1, :]:
        ax.set_xlabel("时间 $t$")
    for ax in axes[:, 0]:
        ax.set_ylabel("空间位置 $x$")

    fig.suptitle("一维粘性 Burgers 方程正演流场与绝对误差时空分布对比", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig2_spacetime_error_heatmaps.png", out_dirs)


def plot_fig3_slices(preds, out_dirs):
    """Figure 3: Spatial profile comparison at t = 0.25, 0.50, 0.75 with shock-zone zoom."""
    x, t, U_exact = preds["x"], preds["t"], preds["U_exact"]
    u_mlp = preds["pred_pure_mlp"]
    u_van = preds["pred_vanilla_pinn"]
    u_ours = preds["pred_ff_aw_pinn"]

    times_show = [0.25, 0.50, 0.75]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharey=True)

    for idx, t_val in enumerate(times_show):
        j = int(np.argmin(np.abs(t - t_val)))
        ax = axes[idx]
        ax.plot(x, U_exact[:, j], color="#111111", lw=2.2, label="精确参考解")
        ax.plot(x, u_mlp[:, j], color="#95a5a6", lw=1.6, ls=":", label="纯数据 MLP")
        ax.plot(x, u_van[:, j], color="#2980b9", lw=1.7, ls="--", label="标准 PINN")
        ax.plot(x, u_ours[:, j], color="#e74c3c", lw=1.8, ls="-.", label="FF-AW-PINN (本文)")
        ax.set_title(f"$t = {t[j]:.2f}$", fontsize=11, fontweight="bold")
        ax.set_xlabel("空间位置 $x$")
        ax.grid(True, alpha=0.3, ls="--")

        if t_val >= 0.50:
            ins = ax.inset_axes([0.55, 0.54, 0.41, 0.41])
            mask = (x >= -0.12) & (x <= 0.12)
            ins.plot(x[mask], U_exact[mask, j], color="#111111", lw=1.8)
            ins.plot(x[mask], u_van[mask, j], color="#2980b9", lw=1.4, ls="--")
            ins.plot(x[mask], u_ours[mask, j], color="#e74c3c", lw=1.5, ls="-.")
            ins.set_xlim(-0.12, 0.12)
            ins.set_xticks([-0.1, 0.0, 0.1])
            ins.tick_params(labelsize=7.5)
            ins.grid(True, alpha=0.25)
            ins.set_title("激波区局部放大", fontsize=7.5)

    axes[0].set_ylabel("$u(x, t)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9.8, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig3_spatial_slices_comparison.png", out_dirs)


def plot_fig4_loss_aw_ablation(metrics, out_dirs):
    """Figure 4 (3 panels): (a) Loss curves + RAR triggers; (b) Dynamic w_icbc curve; (c) 5-seed ablation boxplot."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))

    hist_van = metrics["loss_histories"]["vanilla_pinn"]
    hist_ours = metrics["loss_histories"]["ff_aw_pinn"]

    # (a) Training loss curves with RAR trigger markers
    ax1.semilogy(hist_van["epoch"], hist_van["loss_icbc"], color="#2980b9", lw=1.5, ls="--", label="标准 PINN ($\\mathcal{L}_{IC/BC}$)")
    ax1.semilogy(hist_van["epoch"], hist_van["loss_pde"], color="#85c1e9", lw=1.5, ls=":", label="标准 PINN ($\\mathcal{L}_{PDE}$)")
    ax1.semilogy(hist_ours["epoch"], hist_ours["loss_icbc"], color="#c0392b", lw=1.8, label="FF-AW-PINN ($\\mathcal{L}_{IC/BC}$)")
    ax1.semilogy(hist_ours["epoch"], hist_ours["loss_pde"], color="#e67e22", lw=1.8, ls="-.", label="FF-AW-PINN ($\\mathcal{L}_{PDE}$)")
    rar_eps = hist_ours.get("rar_trigger_epoch") or []
    for idx, rep in enumerate(rar_eps):
        ax1.axvline(rep, color="#7d3c98", lw=1.1, ls="--", alpha=0.75, label="RAR 触发点" if idx == 0 else None)
    ax1.set_title("(a) Adam 阶段损失收敛与 RAR 触发点", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("迭代步数 (Epoch)")
    ax1.set_ylabel("损失值（对数坐标）")
    ax1.grid(True, which="both", alpha=0.25, ls="--")
    ax1.legend(fontsize=7.6, frameon=True, loc="upper right")

    # (b) Dynamic adaptive weight w_icbc trajectory (starting fairly at 1.0)
    ax2.plot(hist_van["epoch"], hist_van["w_icbc"], color="#7f8c8d", lw=1.7, ls="--", label="标准 PINN (固定 $w=1.0$)")
    ax2.plot(hist_ours["epoch"], hist_ours["w_icbc"], color="#c0392b", lw=2.1, label="FF-AW-PINN (动态 $w_{IC/BC}$)")
    if "no_fourier" in metrics["loss_histories"]:
        h_nf = metrics["loss_histories"]["no_fourier"]
        ax2.plot(h_nf["epoch"], h_nf["w_icbc"], color="#2980b9", lw=1.6, ls="-.", label="w/o FF (动态 $w_{IC/BC}$)")
    for rep in rar_eps:
        ax2.axvline(rep, color="#7d3c98", lw=1.0, ls="--", alpha=0.6)
    ax2.set_title("(b) 自适应损失权重 $w_{IC/BC}$ 动态演化轨迹", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("迭代步数 (Epoch)")
    ax2.set_ylabel("自适应权重 $w_{IC/BC}$")
    ax2.grid(True, alpha=0.3, ls="--")
    ax2.legend(fontsize=8.0, frameon=True)

    # (c) Multi-seed ablation boxplot + individual seed scatter
    ablation_keys = ["vanilla_pinn", "only_rar", "no_fourier", "no_aw", "no_rar", "ff_aw_pinn"]
    ablation_keys = [k for k in ablation_keys if k in metrics["forward"]]
    label_map = {
        "vanilla_pinn": "标准\nPINN",
        "only_rar": "仅 RAR",
        "no_fourier": "去 FF\n(AW+RAR)",
        "no_aw": "去 AW\n(FF+RAR)",
        "no_rar": "去 RAR\n(FF+AW)",
        "ff_aw_pinn": "完整\nFF-AW-PINN",
    }
    colors = ["#95a5a6", "#af7ac5", "#5dade2", "#58d68d", "#f5b041", "#e74c3c"][:len(ablation_keys)]

    data_groups = []
    for k in ablation_keys:
        vals = [r["rel_l2"] * 100.0 for r in metrics["forward"][k]["per_seed"]]
        data_groups.append(vals)

    bp = ax3.boxplot(data_groups, patch_artist=True, widths=0.52, showfliers=False,
                     medianprops=dict(color="#111111", lw=1.6))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
        patch.set_edgecolor("#2c3e50")

    rng = np.random.default_rng(0)
    global_max = max(max(g) for g in data_groups)
    for i, vals in enumerate(data_groups, start=1):
        xs = i + rng.uniform(-0.12, 0.12, size=len(vals))
        ax3.scatter(xs, vals, color="#1a252f", s=22, zorder=4, alpha=0.85)
        mean_v = float(np.mean(vals))
        ax3.text(i, max(vals) + global_max * 0.035,
                 f"{mean_v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax3.set_ylim(-1.2, global_max * 1.18)
    ax3.set_xticks(range(1, len(ablation_keys) + 1))
    ax3.set_xticklabels([label_map[k] for k in ablation_keys], fontsize=8.3)
    ax3.set_ylabel("全场相对 $L_2$ 误差 (%)")
    n_seeds = metrics["forward"][ablation_keys[0]]["n_seeds"]
    ax3.set_title(f"(c) 消融实验分布（{n_seeds} 种子箱线图与均值）", fontsize=10.5, fontweight="bold")
    ax3.grid(True, axis="y", alpha=0.3, ls="--")

    fig.tight_layout()
    save_fig(fig, "fig4_convergence_and_ablation.png", out_dirs)


def plot_fig5_inverse_and_noise(metrics, out_dirs):
    """Figure 5: (a) Smooth Adam+L-BFGS nu trajectory; (b) Multi-seed noise robustness."""
    nu_true = metrics["nu_true"]
    trajs = metrics["inverse_trajs"]
    inv = metrics["inverse"]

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

    ax1.set_title("(a) 未知粘性系数 $\\nu$ 反演完整轨迹（Adam + L-BFGS）", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("累计优化步数（Adam + L-BFGS 评估次数）")
    ax1.set_ylabel("辨识粘性系数 $\\hat{\\nu}$")
    ax1.grid(True, alpha=0.3, ls="--")
    ax1.legend(fontsize=8.2, frameon=True)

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
    ax2.set_xlabel(f"高斯观测噪声水平（稀疏采样 $N_{{obs}}=400$，{n_inv_seeds} 种子均值 $\\pm$ 标准差）")
    ax2.set_ylabel("参数 $\\nu$ 反演相对误差 (%)")
    ax2.set_title("(b) 不同观测噪声下的物理参数反演鲁棒性", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3, ls="--")
    ax2.legend(fontsize=9)

    y_top = max([m + s for m, s in zip(van_means, van_stds)] + [m + s for m, s in zip(ours_means, ours_stds)])
    ax2.set_ylim(0, y_top * 1.15)
    for bars, stds in ((b1, van_stds), (b2, ours_stds)):
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + sd + y_top * 0.02,
                     f"{h:.2f}%", ha="center", va="bottom", fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig5_inverse_identification_and_robustness.png", out_dirs)


def main():
    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    out_dirs = [root.parent / "figures", root / "figures"]

    with open(res_dir / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    preds = np.load(res_dir / "predictions.npz")

    plot_fig1_architecture(out_dirs)
    plot_fig2_heatmaps(preds, out_dirs)
    plot_fig3_slices(preds, out_dirs)
    plot_fig4_loss_aw_ablation(metrics, out_dirs)
    plot_fig5_inverse_and_noise(metrics, out_dirs)
    print("[Done] All 5 publication figures (v2) generated at 300 DPI.")


if __name__ == "__main__":
    main()
