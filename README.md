# FF-AW-PINN: 改进物理信息神经网络用于非线性偏微分方程求解与参数反演

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-ee4c2c.svg)](https://pytorch.org/)

本仓库为 Python AI+ 课程研究论文**《基于改进物理信息神经网络的非线性偏微分方程求解与参数反演》**的配套实验代码、预训练模型权重与可视化复现工程。

- **GitHub 公开仓库**：https://github.com/TodayYoHoHo/ff-aw-pinn-burgers

---

## 一、研究背景与核心创新

针对标准物理信息神经网络（Vanilla PINN）在求解含陡峭激波/大梯度的非线性偏微分方程（一维粘性 Burgers 方程）时普遍存在的**频谱偏差（Spectral Bias）**、**初边值/数据损失与 PDE 残差损失梯度失衡**以及**含噪稀疏观测下参数反演困难**三大工程痛点，本文提出轻量级改进框架 **FF-AW-PINN**：

1. **多尺度傅里叶特征映射（Multi-Scale Fourier Feature Embedding）**：在时空坐标输入端引入多频段正余弦特征并与原始坐标拼接，增强网络对 $x=0$ 附近激波大梯度区域的高频表达能力；
2. **梯度范数自适应损失权重（Adaptive Loss Weighting, AW）**：周期性追踪初边值/数据项与 PDE 残差项的梯度范数比值，通过指数滑动平均（EMA）动态平衡多目标损失；
3. **残差驱动自适应配点采样（Residual-based Adaptive Refinement, RAR）**：训练中期依据当前 PDE 残差分布在高误差区域动态加密配点，在普通笔记本 CPU 算力下显著提升精度。

![FF-AW-PINN Architecture](figures/fig1_ff_aw_pinn_architecture.png)

---

## 二、目录结构

```text
.
├── README.md                 # 项目说明、复现指南与核心实验结果
├── requirements.txt          # Python 依赖清单
├── run_experiments.py        # 一键复现正演对比、消融实验与含噪参数反演
├── plot_figures.py           # 一键生成论文全部 5 张 300 DPI 图表
├── src/
│   ├── burgers_exact.py      # 基于 Cole-Hopf 变换与 Gauss-Hermite 积分的精确参考解
│   ├── models.py             # 多尺度傅里叶特征嵌入与轻量 Tanh MLP
│   └── trainer.py            # 正演/反演训练、自适应权重、RAR 采样与两阶段优化器
├── results/
│   ├── metrics.json          # 全部实验量化指标与收敛轨迹
│   ├── forward_summary.csv   # 正演与消融实验汇总表
│   ├── predictions.npz       # 精确解与各模型时空预测网格
│   ├── vanilla_pinn_forward.pt       # 标准 PINN 正演模型权重
│   ├── ff_aw_pinn_forward.pt         # FF-AW-PINN 正演模型权重
│   └── ff_aw_pinn_inverse_5pct.pt    # FF-AW-PINN 5% 含噪反演模型权重
└── figures/                  # 5 张 300 DPI 论文高清图表
```

---

## 三、环境安装与一键复现

本实验完全兼容普通 CPU（已在 Intel Core i5-4210M 纯 CPU 环境下验证通过）及 GPU（**推荐 Kaggle 免费 T4/P100 GPU 跑完整 5 种子 v2 套件，约 3–5 分钟**）：

### 方式 A：在 Kaggle Notebooks 免费 GPU 上一键跑完整 5 种子套件（最推荐）
新建 Kaggle Notebook（右侧 Settings → Accelerator 选择 `GPU T4 x2` 或 `GPU P100`，Internet 开启），在单元格中运行：

```bash
!git clone https://github.com/TodayYoHoHo/ff-aw-pinn-burgers.git
%cd ff-aw-pinn-burgers
!python run_experiments.py
!python plot_figures.py
```

运行完成后将生成的 `results/` 和 `figures/` 打包下载回本地即可。

### 方式 B：本地 Windows / Linux 运行

```bash
# 1. 创建虚拟环境并安装依赖（Windows 若首次装 PyTorch 报 WinError 126，请先安装 Microsoft VC++ 2015-2022 x64 运行库）
pip install numpy scipy matplotlib seaborn pandas
pip install torch --index-url https://download.pytorch.org/whl/cpu   # 若有 CUDA 显卡请改用对应 cu124 源

# 2. 快速 1 种子验证（适合普通双核 CPU，约 3–5 分钟）
python run_experiments.py --quick

# 3. 完整 5 种子正演消融 + 3 种子含噪反演套件
python run_experiments.py

# 4. 生成全部 5 张 300 DPI 论文图表（含动态权重曲线与多种子箱线图）
python plot_figures.py
```

---

## 四、核心实验结果汇总（Kaggle GPU 完整 v2 套件实测）

> 统一优化预算：正演与反演均采用 `2500 Adam + 1000 L-BFGS`、LHS 初始配点 `N_f = 2500`（启用 RAR 时分两轮追加 500 点至 `3000`），全部模型公平从 `w = 1.0` 起步，反演全噪声档使用完全统一超参数。

### 1. 正演求解与完整 7 组消融实验（5 组随机种子 `42–46`）

| 模型配置 | 相对 $L_2$ 均值 ± 标准差 | **中位数 $L_2$** | 最优种子 $L_2$ | RMSE | MAE | 激波区 RMSE | 终态权重 $w$ | 平均耗时 (GPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 纯数据驱动 MLP（无 PDE） | 24.45% ± 3.89% | 27.48% | 18.26% | 0.1498 | 0.0487 | 0.4894 | 1.00 | 20.9 s |
| 标准 PINN (Vanilla PINN) | 13.95% ± 8.25% | 11.94% | 2.59% | 0.0855 | 0.0123 | 0.3298 | 1.00 | 38.4 s |
| Vanilla + 仅 RAR | 8.97% ± 6.99% | 4.72% | 4.25% | 0.0550 | 0.0101 | 0.2074 | 1.00 | 38.9 s |
| FF-AW-PINN (w/o 傅里叶特征) | 4.98% ± 6.06% | 3.19% | 0.45% | 0.0305 | 0.0055 | 0.1161 | 10.00 | 39.7 s |
| FF-AW-PINN (w/o 自适应权重) | 6.56% ± 11.82% | 0.81% | 0.38% | 0.0402 | 0.0065 | 0.1527 | 1.00 | 48.1 s |
| FF-AW-PINN (w/o RAR 采样) | 19.62% ± 9.29% | 18.82% | 7.72% | 0.1202 | 0.0148 | 0.4662 | 10.00 | 48.2 s |
| **FF-AW-PINN (本文完整模型)** | **2.50% ± 4.51%** | **0.23%** | **0.13%** | **0.0153** | **0.0021** | **0.0584** | 10.00 | 48.3 s |

*(注：完整 `FF-AW-PINN` 在 5 颗种子中有 4 颗达到 `0.13%–0.40%` 亚 0.5% 级高精度，仅 `seed=43` 为 `11.51%`，而去掉 AW 时该种子恶化至 `30.20%`；完整明细见 `results/per_seed_forward.csv`。)*

### 2. 含噪稀疏观测下的未知粘性系数 $\nu$ 反演（3 种子 `42–44` 均值 ± 标准差，真值 $\nu = 0.01/\pi \approx 0.003183$，初值 $\hat{\nu}_0 = 0.008$，$N_{obs}=400$）

| 高斯噪声 | Vanilla 辨识 $\hat{\nu}$ | Vanilla 参数误差 | Vanilla 场 $L_2$ | **FF-AW-PINN 辨识 $\hat{\nu}$** | **FF-AW-PINN 参数误差** | **FF-AW-PINN 场 $L_2$** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0%** | 0.003991 | 25.37% ± 11.27% | 2.04% ± 1.00% | **0.003292** | **3.42% ± 3.57%** | **0.41% ± 0.34%** |
| **2%** | 0.004000 | 25.65% ± 12.26% | 2.12% ± 0.98% | **0.003335** | **6.78% ± 7.07%** | **0.94% ± 0.39%** |
| **5%** | 0.004095 | 28.63% ± 21.26% | 2.58% ± 1.16% | **0.003242** | **13.85% ± 6.89%** | **1.87% ± 0.32%** |
| **10%** | 0.004126 | 30.03% ± 26.64% | 3.37% ± 0.92% | **0.003213** | **21.97% ± 8.77%** | **3.54% ± 0.49%** |

---

## 五、可视化结果预览

| 正演流场与误差热力图 | 空间剖面与激波区放大 |
| :---: | :---: |
| ![Heatmaps](figures/fig2_spacetime_error_heatmaps.png) | ![Slices](figures/fig3_spatial_slices_comparison.png) |

| 训练收敛与消融对比 | 参数反演收敛与抗噪鲁棒性 |
| :---: | :---: |
| ![Ablation](figures/fig4_convergence_and_ablation.png) | ![Inverse](figures/fig5_inverse_identification_and_robustness.png) |
