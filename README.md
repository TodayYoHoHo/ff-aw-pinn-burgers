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

## 四、核心实验结果汇总

### 1. 正演求解与消融实验（2 组随机种子 `42, 43` 均值 ± 标准差）

| 模型配置 | 全场相对 $L_2$ 误差（均值 ± 标准差） | 最优种子相对 $L_2$ (`seed=42`) | RMSE | 激波区 RMSE ($\|x\|\le 0.1, t\ge 0.35$) | 平均训练耗时 (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 纯数据驱动 MLP（无 PDE） | 23.34% ± 3.15% | 20.19% | 0.1430 | 0.5266 | 10.2 s |
| 标准 PINN (Vanilla PINN) | 26.31% ± 2.76% | 23.55% | 0.1612 | 0.5385 | 40.6 s |
| FF-AW-PINN (w/o 傅里叶特征) | 27.29% ± 6.89% | 20.40% | 0.1672 | 0.6272 | 43.4 s |
| FF-AW-PINN (w/o 自适应权重) | 25.88% ± 0.31% | 26.18% | 0.1586 | 0.6052 | 70.2 s |
| FF-AW-PINN (w/o RAR 采样) | 19.26% ± 10.20% | 9.06% | 0.1180 | 0.4547 | 54.8 s |
| **FF-AW-PINN (本文完整模型)** | **11.12% ± 7.98%** | **3.14%** | **0.0681** | **0.2623 (0.0742)** | 59.4 s |

### 2. 含噪稀疏观测下的未知粘性系数 $\nu$ 反演（真值 $\nu = 0.01/\pi \approx 0.003183$，初值 $\hat{\nu}_0 = 0.008$，$N_{obs}=400$）

| 高斯观测噪声 | 标准 PINN 辨识 $\hat{\nu}$ | 标准 PINN 参数误差 | 标准 PINN 场 $L_2$ 误差 | **FF-AW-PINN 辨识 $\hat{\nu}$** | **FF-AW-PINN 参数误差** | **FF-AW-PINN 场 $L_2$ 误差** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | 0.006657 | 109.14% | 5.03% | **0.003482** | **9.38%** | **0.66%** |
| 2% | 0.006416 | 101.55% | 4.75% | **0.003271** | **2.77%** | **0.90%** |
| 5% | 0.006461 | 102.98% | 4.90% | **0.003200** | **0.53%** | **1.75%** |
| 10% | 0.006442 | 102.39% | 5.25% | **0.002917** | **8.36%** | **4.17%** |

---

## 五、可视化结果预览

| 正演流场与误差热力图 | 空间剖面与激波区放大 |
| :---: | :---: |
| ![Heatmaps](figures/fig2_spacetime_error_heatmaps.png) | ![Slices](figures/fig3_spatial_slices_comparison.png) |

| 训练收敛与消融对比 | 参数反演收敛与抗噪鲁棒性 |
| :---: | :---: |
| ![Ablation](figures/fig4_convergence_and_ablation.png) | ![Inverse](figures/fig5_inverse_identification_and_robustness.png) |
