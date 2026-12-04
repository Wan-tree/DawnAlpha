# A 股日线数据说明

> 数据源：tushare pro `daily` 接口。下载脚本：项目根目录 `download_stock_daily.py`。
> 生成时间：2026-12-01；行情区间：2020-01-02 ~ 2026-11-30。
> 按交易日拉取全市场，包含之后退市的股票，避免幸存者偏差。
> 每个年度文件同时包含 `adj_factor`（Tushare 复权因子）。

## 文件清单

| 文件 | 行数 | 股票数 | 区间 |
|---|---:|---:|---|
| `stock_daily_2020.parquet` | 963,888 | 4,363 | 2020-01-02 ~ 2020-12-31 |
| `stock_daily_2021.parquet` | 1,085,202 | 4,839 | 2021-01-04 ~ 2021-12-31 |
| `stock_daily_2022.parquet` | 1,178,830 | 5,181 | 2022-01-04 ~ 2022-12-30 |
| `stock_daily_2023.parquet` | 1,258,502 | 5,380 | 2023-01-03 ~ 2023-12-29 |
| `stock_daily_2024.parquet` | 1,293,651 | 5,432 | 2024-01-02 ~ 2024-12-31 |
| `stock_daily_2025.parquet` | 1,313,872 | 5,499 | 2025-01-02 ~ 2025-12-31 |
| `stock_daily_2026.parquet` | 1,207,885 | 5,606 | 2026-01-05 ~ 2026-11-30 |

合计 8,301,830 行、5,815 个股票代码、1,674 个交易日；主键 `(ts_code, trade_date)` 无重复。

`_parts/` 是逐交易日行情分片，`_adj_parts/` 是逐交易日复权因子分片，均用于断点续传。
确认年度文件无误后可以删除以节省空间；后续更新时仍会把已有年度文件与新增分片合并。

## 字段说明

| 列 | 类型 | 说明 |
|---|---|---|
| `ts_code` | string | 股票代码，如 `000001.SZ`、`600000.SH`、`920001.BJ` |
| `trade_date` | datetime64 | 交易日 |
| `open/high/low/close` | float64 | 开/高/低/收（元，未复权） |
| `pre_close` | float64 | 昨收（元） |
| `change` | float64 | 涨跌额（元） |
| `pct_chg` | float64 | 涨跌幅（%） |
| `vol` | float64 | 成交量（手，1 手 = 100 股） |
| `amount` | float64 | 成交额（千元） |
| `adj_factor` | float64 | Tushare 复权因子，用于生成前复权/后复权价格 |

复权因子覆盖率 99.589%（8,267,678 / 8,301,830 行）。缺失 34,152 行，
全部是北交所 2020-2022 年早期数据；源数据没有因子时保留 `NaN`，不做猜测性填充。

## 复权

```python
# df 必须是含完整历史的 DataFrame；当前最新因子取每只股票的最后一条
df = df.sort_values(["ts_code", "trade_date"])
latest = df.dropna(subset=["adj_factor"]).groupby("ts_code")["adj_factor"].last()
df["latest_adj_factor"] = df["ts_code"].map(latest)

for col in ["open", "high", "low", "close", "pre_close"]:
    df[f"{col}_hfq"] = df[col] * df["adj_factor"]
    df[f"{col}_qfq"] = df[col] * df["adj_factor"] / df["latest_adj_factor"]
```

- 后复权 `*_hfq` 是绝对序列，适合跨期收益计算。
- 前复权 `*_qfq` 以当前最新因子为基准，发生新除权除息后会变化。
- `pct_chg` 已包含除权除息调整，不需要再次复权。
- 1 分钟数据也可按 `trade_date` 合并日频 `adj_factor` 后使用同一公式。

## 读取与更新

```python
import glob
import pandas as pd

df = pd.concat(
    [pd.read_parquet(p) for p in sorted(glob.glob("data/stock_daily/stock_daily_*.parquet"))],
    ignore_index=True,
)
```

```bash
# 首次全量或日常增量：已存在的分片会自动跳过
python download_stock_daily.py --start 20200101

# 回补/增量复权因子，并合并进年度日线文件
python download_adj_factor.py --start 20200101

# 只合并已有分片
python download_stock_daily.py --merge-only
python download_adj_factor.py --merge-only

# 重下指定区间（覆盖分片）
python download_stock_daily.py --start 20200101 --end 20261130 --force
```

## 口径与注意

- `open/high/low/close/pre_close` 为**未复权**原始成交价；复权请使用 `adj_factor` 按上式生成。
  短期收益可直接用 `pct_chg`，长周期收益建议使用后复权价格。
- 包含当时在 A 股（沪深北交易所）交易的股票；退市股票保留其退市前行情。
- `300114.SZ` 已从数据中剔除：该公司 2025 年变更为 `302132.SZ`，Tushare 在
  `302132.SZ` 下回填了完整历史，两者重叠 1,228 个交易日的价格完全一致，保留旧代码会重复计数。
- `pre_close/change/pct_chg` 有 52 行为空，均为北交所 `920xxx.BJ` 的历史首条记录，源数据无前收盘价。
- 交易日覆盖与 tushare SSE 交易日历完全一致；盘中运行可能拿不到当日尚未发布的数据，脚本会跳过，
  收盘后重跑即可补齐。
- tushare `daily` 单次最多返回 6,000 行；当前全市场约 5,500~5,600 行。若未来超过上限，脚本会告警，
  需要改为按交易所或股票代码拆分下载。
