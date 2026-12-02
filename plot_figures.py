"""Generate 5 publication-quality (300 DPI) figures for the FF-AW-PINN paper.

Outputs PNG files to both:
- ../figures/       (for the paper draft)
- ./figures/        (for the GitHub repository README)
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# Configure clean academic font styling (with Chinese support on Windows)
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
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc, ec="#2c3e50", fs=9.5, bold=False):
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

    # Top title
    ax.text(5.25, 4.15, "FF-AW-PINN 整体框架：多尺度傅里叶特征 + 物理方程自动微分 + 自适应权重与 RAR 采样",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1a252f")

    # Left: Input & Sampling
    draw_box(0.25, 2.35, 1.45, 1.1, "时空输入\n(x, t)\n\n初边值 / 配点\n+ 稀疏观测点", "#e8f4f8", "#2980b9", fs=8.8, bold=True)
    draw_box(0.25, 0.55, 1.45, 1.15, "RAR 残差驱动\n自适应采样\n\n在高梯度激波区\n动态加密配点", "#fef5e7", "#d35400", fs=8.5)

    # Fourier Feature Embedding
    draw_box(2.15, 2.35, 1.85, 1.1, "多尺度傅里叶特征\nγ(v) = [v, sin(2πBv),\ncos(2πBv)]\n(缓解频谱偏差)", "#eafaf1", "#27ae60", fs=8.5, bold=True)

    # Backbone MLP
    draw_box(4.45, 2.35, 1.65, 1.1, "轻量 Tanh MLP\n4 × 48 隐藏层\n\n输出场预测\n$\\hat{u}(x, t)$", "#ebf5fb", "#2471a3", fs=8.8, bold=True)

    # Automatic Differentiation
    draw_box(6.55, 2.35, 1.75, 1.1, "PyTorch 自动微分\n$\\partial\\hat{u}/\\partial t, \\partial\\hat{u}/\\partial x, \\partial^2\\hat{u}/\\partial x^2$\n\nBurgers PDE 残差\n$f = \\hat{u}_t + \\hat{u}\\hat{u}_x - \\nu\\hat{u}_{xx}$", "#f4ecf7", "#8e44ad", fs=8.3, bold=True)

    # Loss & Adaptive Weighting
    draw_box(8.7, 2.35, 1.55, 1.1, "自适应权重损失\n$L = w\\cdot L_{IC/BC/data}$\n$+ L_{PDE}$\n(梯度范数 EMA)", "#fdedec", "#c0392b", fs=8.4, bold=True)

    # Bottom optimization & inverse branch
    draw_box(4.45, 0.55, 2.65, 1.15, "两阶段联合优化 (Adam + L-BFGS)\n• 正问题：固定 $\\nu$，求解全场 $\\hat{u}(x, t)$\n• 反问题：联合优化可学习参数 $\\log(\\hat{\\nu})$", "#f2f4f4", "#34495e", fs=8.4)
    draw_box(7.6, 0.55, 2.65, 1.15, "物理约束与工程输出\n• 激波区高精度时空流场重建\n• 含噪稀疏观测下未知粘性系数 ν 反演", "#e8f8f5", "#16a085", fs=8.4)

    # Arrows
    arrow(1.72, 2.9, 2.13, 2.9)
    arrow(4.02, 2.9, 4.43, 2.9)
    arrow(6.12, 2.9, 6.53, 2.9)
    arrow(8.32, 2.9, 8.68, 2.9)
    arrow(0.98, 1.72, 0.98, 2.33, "#d35400")
    arrow(7.42, 2.33, 7.42, 1.98, "#8e44ad")
    ax.plot([7.42, 0.98], [1.98, 1.98], color="#d35400", lw=1.2, ls="--")
    ax.text(4.2, 2.08, "高 PDE 残差反馈引导 RAR 加密采样", ha="center", va="center", fontsize=8.0, color="#b94a00")
    arrow(9.45, 2.33, 9.45, 1.72, "#c0392b")
    arrow(7.58, 1.12, 7.12, 1.12, "#34495e")
    arrow(5.28, 1.72, 5.28, 2.33, "#34495e")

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
    vmax_err = float(np.percentile(np.concatenate([err_van.ravel(), err_ours.ravel()]), 99.5))
    vmax_err = max(vmax_err, 0.02)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), sharex=True, sharey=True)
    extent = [t.min(), t.max(), x.min(), x.max()]

    im0 = axes[0, 0].imshow(U_exact, extent=extent, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0, 0].set_title("(a) Burgers 方程精确参考解 $u(x, t)$", fontsize=10.5, fontweight="bold")
    cbar0 = fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.03)
    cbar0.set_label("$u(x, t)$")

    im1 = axes[0, 1].imshow(err_mlp, extent=extent, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=max(0.25, float(np.percentile(err_mlp, 98))))
    axes[0, 1].set_title("(b) 纯数据 MLP 绝对误差 $|\\hat{u} - u|$", fontsize=10.5, fontweight="bold")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.03, label="绝对误差")

    im2 = axes[1, 0].imshow(err_van, extent=extent, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=vmax_err)
    axes[1, 0].set_title("(c) 标准 PINN 绝对误差 $|\\hat{u} - u|$", fontsize=10.5, fontweight="bold")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.03, label="绝对误差")

    im3 = axes[1, 1].imshow(err_ours, extent=extent, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=vmax_err)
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

        # Add zoomed inset around shock x in [-0.12, 0.12] for t >= 0.50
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


def plot_fig4_loss_and_ablation(metrics, out_dirs):
    """Figure 4: (a) Training PDE/Total loss convergence; (b) Ablation study bar chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    # Left: Training loss curves (Adam phase)
    hist_van = metrics["loss_histories"]["vanilla_pinn"]
    hist_ours = metrics["loss_histories"]["ff_aw_pinn"]
    ax1.semilogy(hist_van["epoch"], hist_van["loss_icbc"], color="#2980b9", lw=1.6, ls="--", label="标准 PINN ($\\mathcal{L}_{IC/BC}$)")
    ax1.semilogy(hist_van["epoch"], hist_van["loss_pde"], color="#85c1e9", lw=1.6, ls=":", label="标准 PINN ($\\mathcal{L}_{PDE}$)")
    ax1.semilogy(hist_ours["epoch"], hist_ours["loss_icbc"], color="#c0392b", lw=1.9, label="FF-AW-PINN ($\\mathcal{L}_{IC/BC}$)")
    ax1.semilogy(hist_ours["epoch"], hist_ours["loss_pde"], color="#e67e22", lw=1.9, ls="-.", label="FF-AW-PINN ($\\mathcal{L}_{PDE}$)")
    ax1.set_title("(a) Adam 阶段训练损失收敛曲线", fontsize=11, fontweight="bold")
    ax1.set_xlabel("迭代步数 (Epoch)")
    ax1.set_ylabel("损失值（对数坐标）")
    ax1.grid(True, which="both", alpha=0.25, ls="--")
    ax1.legend(fontsize=8.5, frameon=True)

    # Right: Ablation bar chart (Rel L2 error %)
    ablation_keys = ["vanilla_pinn", "no_fourier", "no_aw", "no_rar", "ff_aw_pinn"]
    labels = ["标准 PINN", "去傅里叶\n(w/o FF)", "去自适应权重\n(w/o AW)", "去 RAR 采样\n(w/o RAR)", "完整\nFF-AW-PINN"]
    means = [metrics["forward"][k]["rel_l2_mean"] * 100 for k in ablation_keys]
    stds = [metrics["forward"][k]["rel_l2_std"] * 100 for k in ablation_keys]
    colors = ["#7f8c8d", "#5dade2", "#58d68d", "#f5b041", "#e74c3c"]

    x_pos = np.arange(len(ablation_keys))
    bars = ax2.bar(x_pos, means, yerr=stds, capsize=4, color=colors, edgecolor="#2c3e50", linewidth=0.9, width=0.58)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("全场相对 $L_2$ 误差 (%)")
    ax2.set_title("(b) 消融实验：各改进模块对正演精度的贡献", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3, ls="--")
    for bar, m in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width() / 2, m + max(stds) * 0.35 + max(means) * 0.02,
                 f"{m:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig4_convergence_and_ablation.png", out_dirs)


def plot_fig5_inverse_and_noise(metrics, out_dirs):
    """Figure 5: (a) Inverse viscosity convergence trajectory; (b) Noise robustness."""
    nu_true = metrics["nu_true"]
    trajs = metrics["inverse_trajs"]
    inv = metrics["inverse"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    # Left: nu trajectory at 0% and 5% noise
    ax1.axhline(nu_true, color="#111111", lw=1.8, ls="--", label=f"真实值 $\\nu = {nu_true:.5f}$")
    for key, lbl, col, ls in [
        ("vanilla_pinn_0%", "标准 PINN (0% 噪声)", "#2980b9", ":"),
        ("ff_aw_pinn_0%", "FF-AW-PINN (0% 噪声)", "#27ae60", "-"),
        ("vanilla_pinn_5%", "标准 PINN (5% 噪声)", "#8e44ad", "--"),
        ("ff_aw_pinn_5%", "FF-AW-PINN (5% 噪声)", "#e74c3c", "-."),
    ]:
        if key in trajs:
            ax1.plot(trajs[key]["epochs"], trajs[key]["nu_traj"], color=col, lw=1.9, ls=ls, label=lbl)

    ax1.set_title("(a) 未知粘性系数 $\\nu$ 反演收敛轨迹（初值 $\\hat{\\nu}_0=0.008$）", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("优化步数（含 L-BFGS 微调终点）")
    ax1.set_ylabel("辨识粘性系数 $\\hat{\\nu}$")
    ax1.grid(True, alpha=0.3, ls="--")
    ax1.legend(fontsize=8.3, frameon=True)

    # Right: Noise robustness (nu relative error % across 0%, 2%, 5%, 10%)
    noise_keys = ["0%", "2%", "5%", "10%"]
    x_pos = np.arange(len(noise_keys))
    van_errs = [inv["vanilla_pinn"][nk]["nu_rel_err_pct"] for nk in noise_keys]
    ours_errs = [inv["ff_aw_pinn"][nk]["nu_rel_err_pct"] for nk in noise_keys]

    w = 0.34
    b1 = ax2.bar(x_pos - w / 2, van_errs, width=w, color="#5dade2", edgecolor="#2c3e50", label="标准 PINN")
    b2 = ax2.bar(x_pos + w / 2, ours_errs, width=w, color="#e74c3c", edgecolor="#2c3e50", label="FF-AW-PINN (本文)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(noise_keys)
    ax2.set_xlabel("高斯观测噪声水平（稀疏采样 $N_{obs}=400$，占全场 1.5%）")
    ax2.set_ylabel("参数 $\\nu$ 反演相对误差 (%)")
    ax2.set_title("(b) 不同观测噪声下的物理参数反演鲁棒性", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3, ls="--")
    ax2.legend(fontsize=9)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + max(van_errs + ours_errs) * 0.02,
                     f"{h:.2f}%", ha="center", va="bottom", fontsize=8.2)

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
    plot_fig4_loss_and_ablation(metrics, out_dirs)
    plot_fig5_inverse_and_noise(metrics, out_dirs)
    print("[Done] All 5 publication figures generated at 300 DPI.")


if __name__ == "__main__":
    main()
