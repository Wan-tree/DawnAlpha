# QUANT 数据存储方案

每个项目副本配置一次目录映射。训练、回测和 Notebook 均使用项目目录下的逻辑路径。换 Python 环境即可复用同一映射。

| 项目路径 | 内容与用途 | 当前存储 |
|---|---|---|
| `data/raw/stock_daily/` | 年度日线 Parquet，按需读取年度文件 | WCY1 |
| `data/raw/1m_price/YYYY/` | 分钟行情，每个交易日一个 Parquet | WCY1 |
| `data/interim/qlib_data/` | 原始行情转换生成的 Qlib 数据 | 系统盘 |
| `data/interim/features/`、`cache/` | 因子与可重建缓存 | 系统盘 |
| `artifacts/models/`、`outputs/`（位于 artifacts 下） | 模型、预测、回测报告 | 系统盘 |

## 配置新电脑

克隆项目并挂载数据盘。将终端切换到项目根目录，按系统选择一条命令。参数应指向直接包含 stock_daily 和 1m_price 的目录。

```sh
# macOS
python scripts/setup_data.py --raw "/Volumes/WCY1/data"
# Windows，替换为实际盘符
python scripts/setup_data.py --raw "E:/data"
# Linux，替换为实际挂载点
python scripts/setup_data.py --raw "/mnt/WCY1/data"
```

初始化脚本使用 Python 标准库。macOS/Linux 使用目录符号链接，Windows 本地磁盘使用目录联接。对相同目录重复运行即可核对映射。data 和 artifacts 由 Git 忽略，新克隆的副本需要初始化一次。WCY1 按只读输入使用；目录链接本身不强制写保护。原始盘离线时，读取原始行情需要重新挂载。

## 读取与转换

在项目根目录的 Notebook 或可导入项目根模块的程序中使用以下路径。独立脚本可参照 scripts/check_data.py 按脚本位置导入根模块，这样从其他工作目录启动也有效。

```python
from data_paths import RAW, QLIB_DATA, FEATURES, CACHE, ARTIFACTS
import pandas as pd

daily = pd.read_parquet(RAW / "stock_daily" / "stock_daily_2026.parquet")
```

使用装有 PyArrow 的研究环境运行 `python scripts/check_data.py`，分别解码一条日线和分钟记录。项目环境 `./.conda-env` 的 PyArrow 19.0.1 已可读取年度日线。原始日线按年度读取，日分片用于回补，避免两者重复拼接。分钟文件按年份和日期选择。

转换程序应写入 QLIB_DATA，生成 calendars、instruments 和 features 后，再调用 `qlib.init(provider_uri=str(QLIB_DATA), region="cn")`。数据转换与模型训练是后续研究步骤。缓存随数据、股票池、区间、复权口径或特征配置变化重新生成；保留实验时一并记录这些参数、代码提交及依赖版本。

## 迁移中间数据

暂停写入，在另一磁盘建好目标目录，把 data/interim 的内容复制进去并核对文件数量、大小和必要的校验和。将原 data/interim 改名保存为备份，再运行初始化命令，附加 `--interim "/新磁盘/quant-interim"`（Windows 使用实际盘符）。脚本会为原逻辑路径建立链接。验证已有特征或 Qlib 查询可读取后再处置备份。迁移目的地应与 WCY1 分开，以维持原始数据盘的用途。

若原始盘改名或盘符变化，将旧的 data/raw 链接改名，再以新 --raw 路径运行初始化。处理链接时应操作项目里的链接本身。
