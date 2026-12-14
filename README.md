# dawnAlpha — A 股早盘多周期分钟级量价选股与行业中性凸优化系统 (v1.0)

**dawnAlpha**（「晨曦 Alpha」）是面向 A 股 `09:45` 早盘决策时钟（`MorningB_0945`）构建的量化选股与组合优化系统，基于 **Microsoft Qlib** 进行深度扩展，经过 **11.3 年跨牛熊实盘风控回测（2015-01-06 至 2026-04-09，2,735 个交易日，12 折年度滚动）** 与 **四模块受控消融** 验证后提取为 `main` 发布版。

> **设计原则**：100% 零未来函数（特征截点 `≤ 09:45`、逐折动态特征筛选、跨折多周期标签清空、官方 Point-in-Time 申万一级行业 `start_date ≤ T`）、15:00 收盘价市值对齐、严格 A 股 `T+1` 与因果开盘涨跌停校验；**所有本地行情数据、缓存与权重均不纳入 Git**，路径全部通过环境变量或 CLI 参数配置。

---

## 核心架构一览

```text
T-1 15:00 日线/分钟基础数据         T 09:30–09:45 早盘实时行情
 ├── Alpha42 结构化日频 (42列)       └── Snap8 早盘动量/路径/量比 (8列)
 ├── Style2 流动性与市值 (2列)                 │
 └── Minute108 候选池 ──► 折内4步因果精选 20列 ─┤
                                               ▼
                      Dynamic72 特征矩阵 (72列，零名单回看偏置)
                                               │
            ┌──────────────────┬───────────────┴───────────────┐
            ▼                  ▼                               ▼
     FastDEnsemble (1d)  FastDEnsemble (3d)             FastDEnsemble (5d)
     (严格 avail_1 清空)   (严格 avail_3 清空)            (严格 avail_5 清空)
            └──────────────────┴───────────────┬───────────────┘
                                               ▼
                多周期截面 Z-Score 融合：CausalCV（或零自由度 Prior 50/30/20）
                                               │
                                               ▼
          Barra 风格混合凸优化器 (CVXPY / CLARABEL)：
           • 风险模型：过去 60 日 PIT 申万一级行业协方差 + K=8 行业残差 SVD + 特质风险
           • 约束条件：单股 ≤2.0%、双边换手 ≤21%、双创(20cm) ≤45%、申万行业偏离 ±8%(或±3%)
           • 可选开关：1 亿资金容量流动性上限 / Stage 5 因果目标波动率仓位控制 (VolTarget18/22)
                                               │
                                               ▼
          T 09:46–10:00 VWAP 成交（严格 T+1 与开盘窗口涨跌停校验）+ 100 股整手调仓单 CSV
```

---

## 11.3 年演进核心表现（`INST_CLEAN` 实盘池，15:00 收盘估值对齐）

| 演进阶段 / 预设代号 | 净年化 | 11.3 年倍数 | 净夏普 | Calmar | 绝对最大回撤 | **2016+ 超额 IR** | **2016+ 超额回撤** | 日均换手 | 定位 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Stage 0: `Dynamic72 + Top50/d5` | `43.86%` | `51.4×` | `1.39` | `0.86` | `-51.07%` | `2.43` | `-16.92%` | `19.4%` | 启发式基线 |
| Stage 1: `+ 统计风险凸优化` | `39.19%` | `35.4×` | `1.33` | `0.81` | `-48.36%` | `3.69` | `-5.79%` | `20.9%` | 组合风控飞跃 |
| Stage 3: `stage3_stat_qp` (`+多周期 CausalCV`) | `44.78%` | `55.6×` | `1.46` | `0.94` | `-47.55%` | `3.95` | `-5.46%` | `20.5%` | 纯统计风险多周期 |
| **Stage 4 默认: `stage4_indsoft8` (`+PIT申万±8%`)** | **`44.36%`** | **`53.8×`** | **`1.44`** | **`0.92`** | `-48.20%` | **`3.82`** | **`-5.34%`** | **`20.6%`** | **满仓指增旗舰（12/12 年正超额）** |
| Stage 4 严中性: `stage4_indtight3` (`PIT申万±3%`) | `43.43%` | `50.2×` | `1.42` | `0.91` | `-47.58%` | `3.78` | **`-4.96%`** | `20.7%` | 严控行业偏离（>95% 行业内选股） |
| Stage 4 稳健版: `stage4_prior_indsoft8` (`50/30/20`) | `43.84%` | `51.4×` | `1.43` | `0.91` | `-47.90%` | `3.63` | `-5.40%` | `19.2%` | **零融合自由度（推荐模拟盘基准）** |
| Stage 4 1亿容量: `stage4_cap100m` (`5%早盘参与率`) | `42.26%` | `45.7×` | `1.40` | `0.89` | `-47.70%` | `3.59` | `-5.57%` | `20.2%` | 1 亿资金实盘容量约束 |
| **Stage 5 防守: `stage5_voltarget18` (`18%波动控仓`)** | **`29.05%`** | `15.7×` | **`1.45`** | **`1.07`** | **`-27.25%`** | — | — | `13.4%` | **低回撤绝对收益旗舰（回撤砍半）** |
| **Stage 5 均衡: `stage5_voltarget22` (`22%波动控仓`)** | **`32.74%`** | `21.1×` | **`1.45`** | **`1.10`** | **`-29.85%`** | — | — | `15.3%` | 收益与回撤均衡型绝对收益 |

- **抗滑点压力测试（额外双边 +10bp，总单边买 15bp / 卖 25bp）**：`stage4_indsoft8` 仍保持 **`38.17%`** 净年化与 **`3.17`** 的 2016+ 超额 IR（反超无行业约束对照组 `38.03%`）。
- **收益经济学归因**：模型 1d 树增益由早盘 15 分钟微结构（`37.5%`）、日线价量形态（`32.6%`）、前日分钟微结构（`22.5%`）与流动性市值风格（`7.5%`）共同驱动；5d 树则转向中短期日线与分钟量价分布，低相关性平滑了高频换手噪声。

### 精选核心验证图表

![六阶段系统演进净值曲线](docs/figures/fig1_six_stage_staircase.png)
![模块二多周期融合与滑点衰减](docs/figures/fig2_module2_multi_horizon.png)
![模块四因果目标波动率控仓对比](docs/figures/fig3_module4_tail_overlay.png)

---

## 快速开始

### 1. 克隆仓库与安装环境

```bash
git clone --recurse-submodules git@github.com:Wan-tree/dawnAlpha.git
cd dawnAlpha

# 方式 A：Conda（推荐，自动编译安装锁定版本 vendor/qlib 与本包）
conda env create --prefix ./.conda-env --file environment.yml
conda activate ./.conda-env

# 方式 B：已有 Python 3.11+ 环境使用 pip
pip install -r requirements.txt
```

### 2. 配置数据与输出路径（无硬编码路径）

默认读取仓库内 `data/raw/`、`data/interim/` 与 `artifacts/`，也支持通过环境变量指向外接盘或共享存储：

```bash
export QUANT_RAW_DIR="/path/to/raw_market_data"
export QUANT_DATA_DIR="/path/to/interim_data"
export QUANT_ARTIFACTS_DIR="/path/to/artifacts"
```

原始行情目录规范与日线字段说明见 [数据存储方案](docs/data-storage.md) 与 [日线数据说明](docs/stock_daily.md)。

### 3. 一键查看所有旗舰预设

```bash
quant-flagship list-presets
# 或不安装直接运行：
python scripts/run_flagship.py list-presets
```

### 4. 端到端完整复现流程

```bash
# Step 1: 从原始日线与 1 分钟行情构建 2010–2026 数据底座（日线融合 -> Alpha158 -> Minute108 -> 09:45执行面板）
quant-flagship prepare-data --stage all --workers 6

# Step 2: 拉取并构建官方 Point-in-Time 申万一级行业历史表（1990–2026，含退市股，零前视偏差）
quant-flagship fetch-industry

# Step 3: 运行 12 折嵌套滚动动态选因子 + 多周期 (1d/3d/5d) FastDEnsemble 训练（自动保存可部署模型包）
quant-flagship train --threads 8

# Step 4: 运行任意预设的 11.3 年 15:00 收盘对齐混合凸优化回测
quant-flagship backtest --preset stage4_indsoft8
quant-flagship backtest --preset stage4_indsoft8 --slippage-bp 10
quant-flagship backtest --preset stage4_prior_indsoft8
quant-flagship backtest --preset stage4_indtight3
quant-flagship backtest --preset stage4_cap100m
quant-flagship backtest --preset stage5_voltarget18
```

---

## 每日 09:45 实盘 / 模拟盘推理入口（QMT / Ptrade 就绪）

在每个交易日 `09:45:05` 获取截至 `09:45` 的早盘特征快照与当前账户持仓后，直接生成目标权重与按 A 股 **100 股整手** 取整、先卖后买的调仓清单：

```bash
# 模式 A：接入实时 09:45 快照 CSV/Parquet（推荐对接 QMT / Ptrade 模拟盘）
quant-flagship infer-0945 \
  --trade-date 2026-04-09 \
  --preset stage4_prior_indsoft8 \
  --bundle-dir artifacts/flagship_models/fold_2026/bundle \
  --snapshot-file /path/to/today_0945_snapshot.parquet \
  --holdings-csv /path/to/current_holdings.csv \
  --cash 1200000 \
  --out-dir artifacts/live_orders/2026-04-09

# 模式 B：基于本地数据底座做历史日期模拟盘回放
quant-flagship infer-0945 \
  --trade-date 2026-04-09 \
  --preset stage4_indsoft8 \
  --total-nav 10000000
```

输入 `holdings.csv` 格式：
```csv
instrument,shares,hold_days
SH600519,200,3
SZ000001,15000,0
```
> `hold_days = 0` 的当日买入仓位会自动被 A 股 `T+1` 约束锁定，绝不会生成违规卖单。

输出结果目录包含：
- `target_weights.csv`：每只股票的 `1d/3d/5d` 得分、申万一级行业、前权重、目标权重、目标整手股数与目标市值；
- `rebalance_orders.csv`：按 `SELL` 优先、`BUY` 在后排序的 100 股整手委托清单（可直接导入交易终端）；
- `rebalance_summary.json`：目标仓位、预估双边换手、佣金印花税、双创权重及最大单行业主动偏离审计。

---

## 仓库目录结构

```text
dawnAlpha/ (main)
├── LICENSE                                # MIT License
├── THIRD_PARTY_NOTICES.md                 # Microsoft Qlib (MIT) 及第三方开源许可声明
├── README.md                              # 本说明文档
├── pyproject.toml                         # 包元数据与 `quant-flagship` CLI 入口
├── environment.yml / requirements.txt     # Conda 与 Pip 完整依赖清单
├── data_paths.py                          # 环境变量可配置路径模块
├── configs/flagship_presets.yaml          # 7 套官方旗舰预设配置
├── docs/
│   ├── flagship-architecture.md           # 详细数学公式、防泄漏协议与实盘接口文档
│   ├── data-storage.md / stock_daily.md   # 原始数据存储与口径说明
│   └── figures/                           # 3 张精选高分辨率验证图
├── src/quant_flagship/
│   ├── config.py                          # 特征清单、12折划分、PathConfig 与 StrategyConfig
│   ├── data/                              # 日线融合、Alpha158、Minute108、09:45面板与 PIT 申万行业
│   ├── features/dynamic_selector.py       # 折内 4 步零前视动态分钟因子筛选器
│   ├── models/                            # 零拷贝 FastDEnsembleModel、12折训练与可移植模型包
│   ├── portfolio/                         # Barra 混合风险模型、CVXPY 凸优化、因果控仓与回测引擎
│   ├── live/infer_0945.py                 # 每日 09:45 模拟盘/实盘推理与 100 股整手调仓单生成器
│   └── cli.py                             # 统一命令行入口
├── scripts/                               # 数据体检与快捷运行入口
├── tests/                                 # 因果性、凸优化约束、模型包与推理端到端单元测试
└── vendor/qlib/                           # 固定版本的 Microsoft Qlib v0.9.7 子模块
```

---

## 局限性与实盘预期声明（客观披露）

1. **终极冻结样本外限制**：由于公开免费数据源缺失 2026-04 之后的历史 1 分钟全市场行情，本项目尚未在 2026-04 之后的全新冻结样本外区间进行验证；虽然整个研发过程严格执行了嵌套折内选因子、跨折标签清空与预登记消融门控，多轮架构迭代本身仍隐含温和的“研究路径选择偏差”。
2. **实盘预期打折**：历史 2016–2026 全样本 `3.82` 的超额 IR 受早期（2016–2018）散户占比高与低交易拥挤度拉高；在当前市场微观结构、真实盘口冲击成本与策略衰减背景下，更合理的实盘/模拟盘超额 IR 预期应为 **`1.2 ~ 2.2`**，且建议先以零自由度的 **`stage4_prior_indsoft8`**（或 **`stage5_voltarget22`**）进行至少 3–6 个月实盘模拟跟踪。
3. **非投资建议**：本仓库仅供量化研究、教学与工程复现参考，不构成任何证券投资建议。

---

## 单元测试

```bash
pytest -v
```

---

## 许可证与开源致谢 (License & Acknowledgements)

- **项目许可证**：本项目源代码采用 **[MIT License](LICENSE)** 开源发布。
- **上游框架与衍生声明**：本项目基于 **[Microsoft Qlib](https://github.com/microsoft/qlib)**（MIT License，`Copyright (c) Microsoft Corporation`）构建；其中 `src/quant_flagship/models/double_ensemble.py` 继承并零拷贝加速了 Qlib 的 `DEnsembleModel`，完整第三方许可与版权声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **核心算法参考**：
  - Chuheng Zhang, Yuanqi Li, Xi Chen, Yifei Jin, Pingzhong Tang, Jian Li. *"DoubleEnsemble: A New Ensemble Method Based on Sample Reweighting and Feature Selection for Financial Data Analysis"*, **IEEE ICDM 2020**.
- **感谢以下优秀开源项目**：[Microsoft Qlib](https://github.com/microsoft/qlib)、[LightGBM](https://github.com/microsoft/LightGBM)、[CVXPY](https://github.com/cvxpy/cvxpy)、[Clarabel](https://github.com/oxfordcontrol/Clarabel.rs)、[AkShare](https://github.com/akfamily/akshare)。
