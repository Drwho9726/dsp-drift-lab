# dsp-drift-lab

[简体中文](README.md) | [English](README_EN.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/Drwho9726/dsp-drift-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Drwho9726/dsp-drift-lab/actions/workflows/ci.yml)

本仓库发布一组基于 UCI 气体传感器漂移公开数据的信号处理实验：滤波、漂移补偿与检测；所有指标由脚本运行产出，包含合成信号与真实公开数据实验。

三组实验：

- **滤波**：移动平均、滑动中值、一维 Kalman；合成信号上有真值，可算 RMSE；
- **漂移补偿**：以 batch 1 为参考，基线校正与逐特征仿射回归，比较补偿前后的 6 类准确率；
- **检测与估计**：匹配滤波 + ROC/AUC（合成脉冲），以及真实数据上两类气体的二分类检测。

> 数据集只限研究用途，**不随仓库分发**。`scripts/download_data.py` 从 UCI 官方地址下载到本地 `data/raw/`（git 忽略）。

## 数据集

**Gas Sensor Array Drift Dataset**，UCI Machine Learning Repository（编号 224）。

| 项目 | 内容 |
|---|---|
| 规模 | 13,910 次测量；16 个化学传感器；128 维特征；6 类气体；10 个 batch；36 个月 |
| 许可 | 仅限研究用途，商业用途明确排除 |
| 引用 | A. Vergara, "Gas Sensor Array Drift Dataset", UCI ML Repository, 2012. DOI: [10.24432/C5RP6W](https://doi.org/10.24432/C5RP6W) |
| 分发 | 原始 `.dat` 文件不进入 git；只保留脚本、派生指标和引用 |

**本次运行范围**：完整 10 个 batch，共 13,910 条测量、128 维特征。表中 `batch` 列保留原始编号。

## 快速开始

要求 Python 3.9+。

```bash
git clone https://github.com/Drwho9726/dsp-drift-lab.git
cd dsp-drift-lab

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate

python -m pip install -e ".[dev]"
python -m pytest -q                       # 39 项测试
python scripts/run_all.py --synthetic     # 无需数据集
python examples/quickstart.py

# 可选：真实 UCI 数据
python scripts/download_data.py
python scripts/run_all.py
```

`scripts/download_data.py` 只从 UCI 下载，不做镜像；原始数据保留在 `data/raw/`。如果网络慢，可以先只跑 `--synthetic`，或手动把 `batch*.dat` 放进 `data/raw/`。

## 结果

运行环境：Python 3.14.2、NumPy 2.4.6。合成实验的种子固定，数字可复现；真实数据实验依赖本地数据文件。

### 1. 合成滤波对比

1200 点信号（两个正弦 + 两个阶跃），高斯噪声 σ = 0.2，seed 0。

| 方法 | 参数 | RMSE | MAE | 与干净信号相关性 |
|---|---|---:|---:|---:|
| 无滤波 | — | 0.1957 | 0.1558 | 0.9620 |
| 移动平均 | w=5 | 0.0930 | 0.0726 | 0.9910 |
| 移动平均 | w=11 | 0.0735 | 0.0532 | 0.9943 |
| 移动平均 | w=21 | 0.0726 | 0.0463 | 0.9945 |
| 中值 | w=5 | 0.1059 | 0.0856 | 0.9886 |
| 中值 | w=11 | 0.0810 | 0.0633 | 0.9932 |
| 中值 | w=21 | **0.0696** | 0.0528 | **0.9950** |
| Kalman | q=1e-4, r=0.04 | 0.2625 | 0.2061 | 0.9242 |
| Kalman | q=1e-3, r=0.04 | 0.1295 | 0.1001 | 0.9821 |
| Kalman | q=1e-2, r=0.04 | 0.1073 | 0.0831 | 0.9880 |

**解读**：

- 最佳为**中值 w=21**，RMSE 从 0.1957 降到 0.0696（−64.4%）。
- 移动平均/中值在所有窗口下都优于无滤波；中值在阶跃处更稳。
- Kalman `q=1e-4` 比不滤波还差：过程噪声太小，跟不上阶跃。Kalman 不是“默认更好”，参数必须匹配信号动态。

### 2. 真实特征轨迹

取 batch 1 的第 0 个特征（第一个传感器的 DR）共 445 点，窗口 11：

| 方法 | 粗糙度比 | 与原始轨迹相关性 |
|---|---:|---:|
| 无滤波 | 1.000 | 1.000 |
| 移动平均 | 0.216 | 0.927 |
| 中值 | 0.368 | 0.952 |
| Kalman（q=1e-3, r=0.04） | 0.204 | 0.888 |

真实数据没有干净真值，因此这里只报告粗糙度与相关性，**不报告 RMSE/准确率**。

### 3. 真实 UCI 漂移补偿

协议：batch 1 为参考；每个 batch 每类取前 20 个样本做有监督标定，剩余样本测试；收缩 LDA（α=0.1）只在 batch 1 标定集训练。

| batch | 测试样本 | raw 准确率 | baseline 准确率 | regression 准确率 | 类均值漂移（前 → 后） |
|---:|---:|---:|---:|---:|---:|
| 1 | 330 | 0.939 | 0.939 | 0.939 | 0.000 → 0.000 |
| 2 | 1,142 | 0.272 | 0.438 | 0.706 | 9.918 → 3.286 |
| 3 | 1,486 | 0.308 | 0.164 | 0.423 | 28.340 → 4.730 |
| 4 | 94 | 0.181 | 0.117 | 0.383 | 30.542 → 4.862 |
| 5 | 113 | 0.265 | 0.009 | 0.611 | 20.831 → 4.683 |
| 6 | 2,186 | 0.404 | 0.378 | 0.316 | 21.449 → 4.518 |
| 7 | 3,493 | 0.217 | 0.129 | 0.283 | 18.002 → 5.259 |
| 8 | 199 | 0.256 | 0.201 | 0.281 | 11.985 → 5.341 |
| 9 | 350 | 0.423 | 0.449 | 0.260 | 14.285 → 4.973 |
| 10 | 3,480 | 0.291 | 0.276 | 0.303 | 16.026 → 5.367 |
| **均值（2–10）** | — | **0.291** | **0.240** | **0.396** | **19.042 → 4.780** |

**解读**：

- 回归补偿把平均准确率从 **29.1% 提到 39.6%**（+10.5 个百分点），类均值漂移从 **19.04 降到 4.78**（−74.9%）。
- 基线校正只去加性均值，平均反而比 raw 差（24.0%）：传感器漂移主要是乘性/逐特征尺度变化，单去均值不够。
- batch 6 与 batch 9 的回归补偿低于 raw（31.6% vs 40.4%；26.0% vs 42.3%）；说明“平均有效”不等于“每批都有效”。真实部署需要按批次验证，不能盲套补偿。
- 随机基线是 16.7%（6 类）；raw 的 29.1% 仍高于随机，但远低于 batch 1 的 93.9%，漂移影响很清楚。

### 4. 检测与估计

**合成脉冲**：512 点信号，41 点高斯模板，延迟 180，噪声 σ = 0.5，200 次 trial。匹配滤波 AUC **0.987**，延迟估计 **180**（真值 180）。

**真实二分类**：batch 1 的全部 1/2 类样本训练二分类收缩 LDA，batch 10 的测试集评估，AUC **0.767**。这比 batch 1 内部低，说明 36 个月漂移确实削弱了判别能力；仍高于随机（0.5），但不应把 AUC 当作工程误报率承诺。

## 结果文件

| 文件 | 内容 |
|---|---|
| `results/summary.json` | 所有关键指标、数据来源、运行环境和模型级别 |
| `results/synthetic_filter_comparison.csv` | 合成滤波 RMSE/MAE/相关性 |
| `results/synthetic_detection_roc.csv` | 合成脉冲检测 ROC |
| `results/dataset_summary.json` | 数据集批次/类别计数与引用（不含原始数据） |
| `results/real_filter_trace.csv` | 真实特征轨迹的粗糙度/相关性 |
| `results/drift_accuracy.csv` | 每 batch 的 raw/baseline/regression 准确率与类均值漂移 |
| `results/real_detection_roc.csv` | 真实二分类检测 ROC |

## 仓库结构

```text
dsp-drift-lab/
├── .github/workflows/ci.yml
├── data/                     # 原始数据（git 忽略，不随仓库分发）
├── docs/
│   ├── SCOPE.md
│   └── technical-report.md
├── examples/quickstart.py
├── results/
├── scripts/
│   ├── download_data.py
│   └── run_all.py
├── src/dsp_drift_lab/
│   ├── classifiers.py
│   ├── data.py
│   ├── detection.py
│   ├── drift.py
│   └── filters.py
├── tests/
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
├── NOTICE.md
├── README.md / README_EN.md
├── pyproject.toml
└── .zenodo.json
```

## 模型边界

1. 真实数据没有干净真值，滤波部分只报告粗糙度/相关性，不报告 RMSE。
2. 漂移补偿是**有监督小样本标定**；标定集与测试集不重叠，但不是无监督域适应。
3. 回归补偿假设逐特征仿射漂移；不处理旋转、非线性、传感器失效或新气体（开集）。
4. 收缩 LDA 是线性基线；准确率只反映这个基线，不代表最优方法。
5. 检测实验没有做阈值选择、代价分析或在线检测；AUC 不等于工程指标。
6. 本项目只包含公开数据集与合成信号，不包含硬件实测数据；不得把这里的数字写成实测。
7. 原始数据只限研究用途；本仓库不 redistribut 数据，也不提供商业使用授权。

更详细的公式、协议和误差讨论见 [`docs/technical-report.md`](docs/technical-report.md)。

## 数据、许可与引用

- 自有代码与文档：MIT + NO CLAUDE License (MITNC-1.0)（`LicenseRef-MITNC-1.0`），见 [LICENSE](LICENSE)。
- 第三方依赖与数据集许可：见 [NOTICE.md](NOTICE.md)。
- 数据集：A. Vergara, *Gas Sensor Array Drift Dataset*, UCI ML Repository, 2012, DOI [10.24432/C5RP6W](https://doi.org/10.24432/C5RP6W)。
- 相关论文：A. Vergara et al., "Chemical gas sensor drift compensation using classifier ensembles", *Sensors and Actuators B*, 2012, doi: 10.1016/j.snb.2012.01.074。
- 引用信息：[CITATION.cff](CITATION.cff)；发布后可用 `.zenodo.json` 在 Zenodo 获取 DOI。
- 版本记录：[CHANGELOG.md](CHANGELOG.md)。

## 参考

1. A. Vergara, S. Vembu, T. Ayhan, M. A. Ryan, M. L. Homer, R. Huerta, "Chemical gas sensor drift compensation using classifier ensembles", *Sensors and Actuators B: Chemical*, 166–167 (2012) 320–329.
2. A. Vergara, "Gas Sensor Array Drift Dataset", UCI Machine Learning Repository, 2012, DOI 10.24432/C5RP6W.
3. R. O. Duda, P. E. Hart, D. G. Stork, *Pattern Classification*, 2nd ed., Wiley, 2001.
4. S. M. Kay, *Fundamentals of Statistical Signal Processing, Volume II: Detection Theory*, Prentice Hall, 1998.
