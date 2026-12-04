# QUANT

A 股量化研究工作区。目前保存日线数据说明，并将 Microsoft Qlib 作为上游依赖。行情数据保留在本地，不上传到此仓库。

## 获取项目

```bash
git clone --recurse-submodules <本仓库地址>
```

如果已经克隆了仓库，可以运行 `git submodule update --init --recursive` 获取 Qlib 源码。子模块固定在 Qlib v0.9.7 对应的提交。

## Python 环境

本机在项目根目录运行 `conda activate ./.conda-env` 即可使用项目解释器。VS Code 通过 “Python: Select Interpreter” 选择该目录里的 Python，Notebook 在内核选择器中选择同一环境。

在其他电脑上，从包含 Qlib 子模块的项目根目录创建环境：

```bash
conda env create --prefix ./.conda-env --file environment.yml
conda activate ./.conda-env
python scripts/check_data.py
```

最后一条命令需要先完成本机的数据目录配置。Qlib 从固定版本的子模块安装；源码构建需要系统 C++ 编译器。环境目录只保存在本机。

## 数据

原始行情通过 `data/raw/` 读取，转换数据与缓存使用 `data/interim/`，模型与回测结果使用 `artifacts/`。新电脑按[数据存储方案](docs/data-storage.md)配置一次，即可在多个 Python 环境中复用。日线字段和口径见[日线数据说明](docs/stock_daily.md)。

当前仓库还没有行情下载、Parquet 转 Qlib、因子或训练脚本。
