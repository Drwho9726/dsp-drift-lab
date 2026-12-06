# Contributing

这个仓库是一个小型、可复现的信号处理实验。优先保证“数据来源清楚、指标可重跑、结论不越界”。

## 环境

- Python 3.9+
- 建议使用虚拟环境：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## 数据

原始 UCI 数据**不随仓库分发**：

```bash
python scripts/download_data.py
```

数据会写入 `data/raw/`（git 忽略）。数据集仅限研究用途，商业用途被明确排除；引用与许可见 [NOTICE.md](NOTICE.md)。

## 本地检查

```bash
ruff check .
python -m pytest -q
python scripts/run_all.py --synthetic   # 无需数据集
# 可选：下载数据后运行真实数据实验
python scripts/run_all.py
```

## 代码风格

- 遵循 PEP 8，行宽 100；
- 公开函数写类型标注和简短 docstring；
- 物理量/数组在变量名中带含义（`_mm`、`_hz`、`scores`、`labels`）；
- 新增算法时，在 `docs/technical-report.md` 补充公式、协议和局限；
- 不引入未声明的第三方依赖。

## 证据与数据红线

1. 所有指标必须由脚本真实运行产出，不能手改 CSV 或摘要。
2. 真实数据实验必须注明数据集版本、批次划分、标定/测试协议。
3. 不得把公开数据集结果写成硬件实测；本项目与硬件实验是不同证据。
4. 不得提交原始 UCI 数据、派生的大体积特征文件或未授权的第三方数据。
5. 不写未实现的功能；局限必须写进 README 或技术报告。
6. 不回填 commit 日期、不刷 star、不买 commit。

## 隐私

- 不提交真实姓名、电话、邮箱、身份证号、住址、学号、申请号等个人数据。
- 不提交本机绝对路径、用户名、主机名、Cookie、token、API key。
- 公开前可运行：

```bash
grep -rInE 'C:\\\\Users\\\\|/home/|@|api[_-]?key|secret|password|Bearer ' . \
  --exclude-dir=.git --exclude-dir=.venv --exclude-dir=data
git status --ignored
git ls-files
```

## Pull request 检查清单

- [ ] `ruff check .` 通过
- [ ] `pytest` 全绿
- [ ] `python scripts/run_all.py --synthetic` 可复现
- [ ] 真实数据结果注明数据集与协议
- [ ] README / 技术报告数字同步
- [ ] 脱敏扫描无命中
- [ ] `data/` 未被跟踪
