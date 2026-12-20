# 第三方组件与数据说明

本仓库的自有源代码以 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`LicenseRef-MITNC-1.0`）发布。以下组件与数据不由本仓库打包，由用户自行安装或下载。

## 运行依赖

| 组件 | 用途 | 许可证 | 链接 |
|---|---|---|---|
| NumPy | 数值计算、滤波、LDA | BSD-3-Clause | https://numpy.org/ |

## 开发依赖

| 组件 | 用途 | 许可证 | 链接 |
|---|---|---|---|
| pytest | 单元测试 | MIT | https://pytest.org/ |
| Ruff | 静态检查 | MIT | https://docs.astral.sh/ruff/ |

## 数据集

**Gas Sensor Array Drift Dataset**，UCI Machine Learning Repository（数据集编号 224）。

- 作者/捐赠者：Alexander Vergara（UC San Diego, BioCircuits Institute）。
- 引用：A. Vergara, "Gas Sensor Array Drift Dataset", UCI Machine Learning Repository, 2012. DOI: [10.24432/C5RP6W](https://doi.org/10.24432/C5RP6W)。
- 相关论文：A. Vergara, S. Vembu, T. Ayhan, M. A. Ryan, M. L. Homer, R. Huerta, "Chemical gas sensor drift compensation using classifier ensembles", *Sensors and Actuators B: Chemical*, 2012, doi: 10.1016/j.snb.2012.01.074。
- 许可：数据集仅限研究用途，**明确排除商业用途**。原始 `.dat` 文件不随本仓库分发；`scripts/download_data.py` 仅从 UCI 官方地址下载到本地 `data/raw/`（git 忽略）。

使用本仓库代码或数据集时，请同时遵守数据集提供方的许可与引用要求。

## 代码与文献

- 本仓库代码为独立实现，未复制第三方源码。
- 滤波、LDA、ROC/AUC 与匹配滤波均为标准教材方法；实现细节见 `docs/technical-report.md`。
- 不含全波仿真、硬件实测或未公开的硬件数据。

## 商标

文中出现的平台与产品名称仅用于技术说明，商标归各自权利人所有。本项目与 UCI、UC San Diego 或任何传感器厂商无关联。
