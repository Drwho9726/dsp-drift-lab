# Changelog

所有重要变更记录在此文件。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [0.1.0] - 2026-12-05

### Added

- UCI Gas Sensor Array Drift 数据加载器（稀疏 `index:value` 格式 + 稠密回退）。
- 移动平均、滑动中值、一维 Kalman 滤波及合成信号 RMSE 对比。
- 基线校正与基于类均值的逐特征仿射回归漂移补偿。
- 收缩 LDA 分类器与批间准确率评估（batch 1 → batch 2–10）。
- 匹配滤波、ROC/AUC、合成脉冲检测与真实数据二分类检测。
- 39 项 pytest 测试、GitHub Actions CI（Ruff + pytest + 合成实验复现）。
- `results/` 原始 CSV/JSON（合成实验始终生成；真实数据实验需本地下载数据集）。
- 双语 README、技术报告、数据集许可说明、MIT LICENSE、CITATION、Zenodo 元数据。

### Notes

- 原始 UCI 数据仅限研究用途，不随仓库分发；`data/` 已被 git 忽略。
- 所有指标由脚本真实运行产出；本仓库不包含硬件实测数据。
