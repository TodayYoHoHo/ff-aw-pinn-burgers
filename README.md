# FF-AW-PINN: 改进物理信息神经网络用于 1D/2D 偏微分方程求解与参数反演（v3）

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20Multi--GPU-ee4c2c.svg)](https://pytorch.org/)

本仓库为 Python AI+ 课程研究论文**《基于改进物理信息神经网络的偏微分方程求解与参数反演》**的完整配套实验代码、预训练 `.pt` 模型权重、145 组双卡 GPU 实测数据与 6 张 300 DPI 可视化复现工程。

- **GitHub 公开仓库**：https://github.com/TodayYoHoHo/ff-aw-pinn-burgers

---

## 一、方法核心与架构（v3 双物理场通用版）

针对物理信息神经网络（PINN）面临的**频谱偏差**、**多目标损失梯度失衡**与**激波/高频区配点不足**问题，本文构建轻量化协同改进框架 **FF-AW-PINN**：

1. **时空各向异性有界多尺度傅里叶特征（FF）**：采用裁剪标准正态固定投影矩阵 $\mathbf{B} \in \mathbb{R}^{d \times 24}$（空间尺度 $\{1.0, 2.5\}$、时间尺度 $\{0.5, 1.2\}$，裁剪区间 $[-2, 2]$），缓解高梯度/高频频谱偏差并抑制跨种子震荡；
2. **平方根阻尼最大-均值梯度比自适应权重（AW）**：与标准 PINN 公平同从 $w^{(0)} = 1.0$ 起步，仅在主干网络参数 $\theta$ 上统计 $g_{\text{PDE}} = \max_j |\partial \mathcal{L}_{\text{PDE}}/\partial \theta_j|$ 与 $g_{\text{anchor}} = \frac{1}{N_\theta}\sum_j |\partial \mathcal{L}_{\text{anchor}}/\partial \theta_j|$，以平方根阻尼与 EMA（0.85/0.15）平滑平衡多目标损失；
3. **LHS 分层采样 + 两轮残差自适应加密（RAR）**：使用拉丁超立方分层空间填充采样初始化配点，并于 Adam 45% 和 75% 进度时分两轮追加高残差点。

![FF-AW-PINN Architecture](figures/fig1_ff_aw_pinn_architecture.png)

---

## 二、目录结构

```text
.
├── README.md                 # 项目说明、一键复现与完整 145 组实测汇总
├── requirements.txt          # Python 依赖清单
├── run_experiments.py        # 双卡 GPU 并行 / 单卡 / CPU 完整 145 组实验入口（支持 --quick）
├── infer_demo.py             # 1 秒加载已保存 .pt 模型权重验证 1D/2D 精度
├── plot_figures.py           # 一键生成全部 6 张 300 DPI 论文高清图表
├── src/
│   ├── burgers_exact.py      # 1D Burgers Cole-Hopf 精确解与无置零误差/谱方法核查
│   ├── heat2d_exact.py       # 2D 瞬态多模态热传导精确解析解与误差核查
│   ├── models.py             # 1D/2D 通用各向异性有界傅里叶特征与 4×64 Tanh MLP
│   └── trainer.py            # 1D/2D 正反演训练器、精细分段计时与严格留出评估
├── results/
│   ├── metrics.json          # 完整实验指标、参考解核查、Wilcoxon p 值与收敛轨迹
│   ├── forward_1d_summary.csv / per_seed_forward_1d.csv / inverse_1d_summary.csv
│   ├── forward_2d_summary.csv / inverse_2d_summary.csv / timing_breakdown.csv
│   ├── predictions.npz       # 中位数代表性种子预测场（杜绝最优种子挑选偏差）
│   ├── ff_aw_pinn_1d_forward.pt / ff_aw_pinn_1d_inverse_5pct.pt / vanilla_pinn_1d_forward.pt
│   └── ff_aw_pinn_2d_forward.pt / ff_aw_pinn_2d_inverse_5pct.pt / vanilla_pinn_2d_forward.pt
└── figures/                  # 6 张 300 DPI 论文高清图表
```

---

## 三、快速验证预训练模型与一键复现

### 1. 直接验证已保存 `.pt` 预训练模型（普通 CPU 仅需 < 1 秒）

```bash
python infer_demo.py
```

实测输出：
- `ff_aw_pinn_1d_forward.pt`（15,809 参数）：1D Burgers 中位数代表种子全场相对 $L_2 = 0.450\%$，激波区 RMSE $= 0.00992$；
- `ff_aw_pinn_2d_forward.pt`（15,873 参数）：2D 多模热传导中位数代表种子全场相对 $L_2 = 0.119\%$，早期时间区间场误差 RMSE（$t \le 0.35$）$= 0.00053$，真实 $\phi_3$ 空间模态投影早期 RMSE $= 0.000150$（对比标准 PINN `0.001251`，降低 **8.3 倍**）。

### 2. 在 Kaggle 双 T4 GPU 完整复现全部 145 组实验

新建 Kaggle Notebook，右侧 `Settings` 开启 `Internet = On`、`Accelerator = GPU T4 x2`，运行并点右上角 `Save Version -> Save & Run All (Commit)`：

```bash
!git clone https://github.com/TodayYoHoHo/ff-aw-pinn-burgers.git
%cd ff-aw-pinn-burgers
!python -u run_experiments.py
!zip -r /kaggle/working/v3_results.zip results/
```

*(Windows 本地若首次导入 PyTorch 报 `WinError 126`，请先安装微软官方 Visual C++ 2015–2022 x64 运行库，并用 `pip install torch --index-url https://download.pytorch.org/whl/cpu` 安装 CPU 版。)*

---

## 四、核心实测结果汇总（Kaggle `2× Tesla T4` GPU，145 组运行；`±` 均为样本标准差 `ddof=1`）

### 1. 基准一：1D Burgers 正演与 7 组完整消融（10 种子 `42–51`）

| 模型配置 | 参数量 | 相对 $L_2$ 均值 ± 标准差 | **中位数 $L_2$（IQR）** | 亚 1% 达标 | 激波区 RMSE | 单次 GPU 耗时（Adam / AW / RAR / L-BFGS） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 纯数据 MLP（无 PDE） | 12,737 | 25.70% ± 5.15% | 24.85% (4.24%) | 0/10 | 0.5192 | 18.29 s (8.96 / 0 / 0 / 9.33) |
| 标准 PINN | 12,737 | 11.70% ± 5.97% | 12.26% (9.44%) | 0/10 | 0.2701 | 33.96 s (19.73 / 0 / 0 / 14.23) |
| Vanilla + 仅 RAR | 12,737 | 5.33% ± 3.61% | 3.87% (4.67%) | 0/10 | 0.1149 | 34.55 s (20.10 / 0 / 0.03 / 14.43) |
| FF-AW-PINN (w/o FF) | 12,737 | 2.87% ± 2.21% | 2.07% (2.12%) | 2/10 | 0.0657 | 34.47 s (19.92 / 0.27 / 0.01 / 14.27) |
| FF-AW-PINN (w/o AW) | 15,809 | 3.52% ± 4.99% | 1.73% (1.99%) | 3/10 | 0.0804 | 41.92 s (25.23 / 0 / 0.01 / 16.68) |
| FF-AW-PINN (w/o RAR) | 15,809 | 18.00% ± 14.61% | 15.57% (23.58%) | 1/10 | 0.4271 | 42.02 s (25.34 / 0.30 / 0 / 16.39) |
| **FF-AW-PINN（本文）** | 15,809 | **2.68% ± 6.31%** | **0.46% (0.81%)** | **7/10** | **0.0628** | 42.22 s (25.24 / 0.30 / 0.01 / 16.67) |

### 2. 基准一：1D Burgers 含噪稀疏反演（5 种子 `42–46`，严格留出评估，$N_{obs}=400$）

| 高斯噪声 | Vanilla $\nu$ 误差（中位数） | Vanilla 留出场 $L_2$ | **FF-AW-PINN $\nu$ 误差（中位数）** | **FF-AW-PINN 留出场 $L_2$** |
| :---: | :---: | :---: | :---: | :---: |
| **0%** | 59.46% ± 26.05% (61.23%) | 3.54% ± 0.60% | **4.39% ± 4.39% (1.57%)** | **0.39% ± 0.29%** |
| **2%** | 61.96% ± 29.24% (66.78%) | 3.61% ± 0.48% | **4.99% ± 4.83% (3.40%)** | **0.73% ± 0.16%** |
| **5%** | 54.73% ± 21.31% (54.65%) | 3.43% ± 0.42% | **5.14% ± 4.93% (2.33%)** | **1.49% ± 0.22%** |
| **10%** | 51.01% ± 20.99% (61.42%) | 3.80% ± 0.48% | **13.67% ± 15.45% (3.18%)** | **3.55% ± 0.66%** |

### 3. 基准二：2D 瞬态多模态热传导跨维度适用性验证（5 种子 `42–46`，$\alpha_{\text{true}} = 0.02$）

| 任务与配置 | 纯数据 MLP | 标准 PINN | **FF-AW-PINN（本文）** |
| :--- | :---: | :---: | :---: |
| **2D 正演相对 $L_2$ 均值 ± 标准差** | 3.62% ± 0.88% | 0.66% ± 0.28% | **0.12% ± 0.017%**（提升 **5.5 倍**） |
| **2D 正演早期时间区间场误差 RMSE（$t \le 0.35$）** | 0.01578 | 0.00392 | **0.00051**（提升 **7.7 倍**） |
| **2D 真实 $\phi_3$ 高频模态投影早期 RMSE（中位数权重）** | — | 0.001251 | **0.000150**（降低 **8.3 倍**） |
| **2D 反演 $\alpha$ 误差（0% 噪声 / 留出场 $L_2$）** | — | 3.40% ± 2.75% / 4.69% | **0.25% ± 0.19% / 0.58%** |
| **2D 反演 $\alpha$ 误差（5% 噪声 / 留出场 $L_2$）** | — | 3.20% ± 2.78% / 4.71% | **1.10% ± 0.51% / 1.97%** |

---

## 五、可视化结果预览

| 1D 正演中位数误差热力图 | 1D 空间剖面与激波区放大 |
| :---: | :---: |
| ![Fig2](figures/fig2_spacetime_error_heatmaps.png) | ![Fig3](figures/fig3_spatial_slices_comparison.png) |

| 1D 损失收敛、动态权重与 10 种子消融 | 1D 参数反演轨迹与 5 种子抗噪对比 |
| :---: | :---: |
| ![Fig4](figures/fig4_convergence_and_ablation.png) | ![Fig5](figures/fig5_inverse_identification_and_robustness.png) |

### 2D 瞬态多模态热传导跨维度适用性验证
![Fig6](figures/fig6_heat2d_multiphysics_validation.png)
