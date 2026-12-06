# Results

所有文件由以下命令真实运行产出：

```bash
python scripts/run_all.py --synthetic   # 合成实验，无需数据集
python scripts/run_all.py               # 额外运行真实 UCI 数据实验
```

## 数据与模型级别

- 合成实验：`analytical/simulated`，已知干净信号，可计算 RMSE。
- 真实数据实验：UCI Gas Sensor Array Drift Dataset（13,910 次测量，10 个批次）。
- 原始 `.dat` 文件**不在这里**，也不在仓库中；它们只存在于本地 `data/raw/`（git 忽略），仅限研究用途。
- 真实数据实验的指标由脚本计算；没有手工修改 CSV。

## 文件

| 文件 | 内容 |
|---|---|
| `summary.json` | 关键指标、数据来源、运行环境和模型级别 |
| `synthetic_filter_comparison.csv` | 合成信号上无滤波/移动平均/中值/Kalman 的 RMSE、MAE、相关性 |
| `synthetic_detection_roc.csv` | 合成脉冲检测的 ROC 曲线 |
| `dataset_summary.json` | UCI 数据集的批次/类别计数与引用（不含原始数据） |
| `real_filter_trace.csv` | 真实特征轨迹上的粗糙度比与相关性（无真值，不是准确率） |
| `drift_accuracy.csv` | batch 1 → batch 2–10 的 raw/baseline/regression 准确率与类均值漂移 |
| `real_detection_roc.csv` | 真实二分类检测（batch 1 训练，最后一个 batch 测试）的 ROC |
