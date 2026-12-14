# Flagship 技术架构与防泄漏规范 (`MorningB_0945`)

本文档记录 `quant-flagship` v1.0 的核心特征定义、防泄漏校验机制、多周期模型结构、Barra 风格混合凸优化公式与每日 `09:45` 推理接口规范。

---

## 1. 决策时钟与 72 维因果特征结构 (`Dynamic72`)

- **决策时点**：交易日 `T` 上午 **`09:45:00`**
- **执行窗口**：交易日 `T` 上午 **`09:46:00 – 10:00:00` 成交量加权均价 (VWAP)**
- **估值对齐**：每日 **`15:00:00` 收盘价** 计算净值（Close-MTM），与全市场沪深等权指数严格同钟对齐
- **股票池 (`INST_CLEAN`)**：严格使用 `≤ T 09:45` 信息过滤：
  1. `T-1` 过去 20 日均成交额位于全市场后 20% 以上（剔除底部 20% 流动性尾部）
  2. `T-1` 流通市值位于全市场后 10% 以上（剔除尾部微盘）
  3. `T` 日 `09:45` 实时未复权价 `≥ 2.00 元`（剔除低价仙股风险）
  4. `T` 日开盘前状态为非 ST / 非 5% 涨跌停板限制

| 特征模块 | 列数 | 时间戳归属 | 因果保障 |
| --- | ---: | --- | --- |
| `Alpha42` 日线价量形态 | 42 | `T-1` 收盘 (`shift(1)`) | 6 项单日 K 线/VWAP + 12 类滚动概念 × `{5, 20, 60}` |
| `Style2` 市值与换手 | 2 | `T-1` 收盘 (`shift(1)`) | `log_circ_mv_lag1`, `turnover_rate_f_lag1`（连续交易日对齐） |
| `Snap8_0945` 早盘快照 | 8 | `T` 日 `09:30–09:45` | 100× 截点后扰动断言：`max_abs_diff == 0.0` |
| `Dynamic Minute20` | 20 | `T-1` 全天分钟 (`shift(1)`) | 每折仅在折内 `Train + Valid` 从 108 项分钟因子中动态筛选 |

---

## 2. 折内 4 步零前视动态选因子 (`features/dynamic_selector.py`)

为彻底消除“用全样本表现回看筛选固定特征名单”的偏置，12 个年度滚动折（每折 4 年 `Train` + 1 年 `Valid` → 1 年 `Test`）均在折内独立执行：

1. **覆盖率与离散度门控（仅 `Train`）**：保留覆盖率 `≥ 60%` 且每日截面标准差中位数 `≥ 1e-8` 的候选因子；
2. **单因子可买 Rank IC 方向稳定性门控（`Train` vs `Valid`）**：剔除在验证集发生明显符号翻转（`sign(IC_tr) != sign(IC_va)` 且 `|IC_va| ≥ 0.005`）的因子；
3. **3 种子 LightGBM 联合增益排序**：在 `Base52 + 存活分钟因子` 上以 3 个随机种子预训练并取归一化 Gain 均值；
4. **贪心正交去重（仅 `Train` 60 日均匀抽样截面 Spearman 相关）**：按 Gain 降序贪心选取，跳过与已选因子平均绝对相关性 `≥ 0.70` 的冗余列，直至选满 `K = 20` 列。

---

## 3. 多周期标签 (`1d / 3d / 5d`) 与严格跨折清空 (`models/walkforward.py`)

对每个预测周期 $h \in \{1, 3, 5\}$，使用**精确交易日历前向收益**：

$$y_{i,t}^{(h)} = \frac{\text{VWAP}_{09:46\text{–}10:00}^{\text{adj}}(i, t+h)}{\text{VWAP}_{09:46\text{–}10:00}^{\text{adj}}(i, t)} - 1$$

- 停牌导致 $t+h$ 无成交时直接记为 `NaN`（不跨周跳跃借价）；
- 训练与验证集严格执行 **跨边界清空（Horizon Purging）**：剔除所有标签可得日期 $\text{avail}_h(t) > \text{split\_end}$ 的样本，防止验证集或测试集收益渗漏回训练窗口；
- 特征缺失值严格仅使用 `Train` 窗口中位数填补，标签按日做截面 Z-Score 标准化并屏蔽当日买不进的涨停/停牌样本；
- 融合模式：
  - `prior`：固定先验权重 `0.50 * z_1d + 0.30 * z_3d + 0.20 * z_5d`（零自由度，推荐实盘模拟盘）；
  - `causal_cv`：测试年 $Y$ 从 5 组权重单纯形中选取在 **$Y-1$ 年 100% 样本外 +10bp 滑点回测** 下超额 IR 最高的一组。

---

## 4. PIT 申万一级行业与 Barra 风格混合凸优化 (`portfolio/`)

### 4.1 零前视 Point-in-Time 申万一级行业 (`data/pit_industry.py`)
- 基于申万宏源研究官方历史分类变更流水（`akshare.stock_industry_clf_hist_sw`）及 38 个经实证 1-to-1 映射的申万 2 位前缀（覆盖 SW2021 31 行业 + 历史 SW2014/SW2011 旧口径及退市股）；
- 回测与实盘均通过 `pd.merge_asof(..., direction="backward")` 严格匹配 `start_date ≤ T` 的生效行业，在 2015–2026 `INST_CLEAN` 池达到 `99.9993%` 严格 PIT 覆盖率。

### 4.2 混合风险分解与单日凸规划 (`risk_model.py`, `optimizer.py`)
仅使用截至 `T-1` 收盘的过去 60 个交易日主动收益 $R$ 与行业等权主动收益 $F_{\text{ind}}$，构造正交风险分解：

$$\Sigma_{\text{hybrid}} = H \Sigma_{\text{ind}}^{\text{shrunk}} H^\top + F_{\text{resid}}^\top F_{\text{resid}} + \operatorname{diag}(d^2)$$

其中残差 $E = R - F_{\text{ind}} H^\top$ 提取 $K=8$ 个统计残差因子，并进行 20% 压缩估计。每日求解凸二次规划（`CLARABEL` 主求解器，`OSQP` 兜底）：

$$\max_{w,b,s \ge 0}\; \alpha^\top w - \frac{\lambda}{2}\left(\|L_{\text{ind}}(H^\top w - w_{\text{bench,ind}})\|_2^2 + \|F_{\text{resid}} w\|_2^2 + \|d \odot w\|_2^2\right) - c_{\text{buy}}\mathbf{1}^\top b - c_{\text{sell}}\mathbf{1}^\top s - 5\mathbf{1}^\top(\xi^+ + \xi^-)$$

受约束于：
- 仓位守恒与可交易边界：$w = w_{\text{prev}} + b - s$，涨停/池外禁买 ($b_i = 0$)，跌停/停牌/A 股 `T+1` 禁卖 ($s_i = 0$)；
- 单股上限 $w_i \le 2.0\%$（1 亿容量版 $1.5\%$）、双边日换手 $\mathbf{1}^\top(b + s) \le 21\%$；
- 创业板/科创板 20cm 合计权重 $\le 45\%$；
- 行业主动偏离硬箱体（带精确罚松弛保证极端跌停锁仓下 100% 可行）：$-\delta \le (H^\top w - w_{\text{bench,ind}}) \le +\delta$（默认 $\delta = 8\%$，严中性 $\delta = 3\%$）；
- 可选 1 亿资金容量流动性约束：$b_i, s_i \le 5\% \times \text{Median}_{20\text{d}}(\text{Amt}_{09:46\text{–}10:00, T-1}) / \text{AUM}$。

---

## 5. Stage 5 因果目标波动率控仓 (`portfolio/overlay.py`)

仅使用截至 `T-1` 收盘的基准实现波动率 $\sigma_{\text{eff}} = \max(\sigma_{20,T-1}, \sigma_{60,T-1}, 8\%)$：

$$\text{risk\_degree}_T = \operatorname{clip}\left(0.95 \times \min\left(1.0, \frac{\sigma_{\text{target}}}{\sigma_{\text{eff}}}\right),\, 0.35,\, 0.95\right)$$

- `stage5_voltarget18`：$\sigma_{\text{target}} = 18\%$（绝对最大回撤由 `-48.20%` 降至 `-27.25%`，Calmar `1.07`）；
- `stage5_voltarget22`：$\sigma_{\text{target}} = 22\%$（绝对最大回撤 `-29.85%`，年化 `32.74%`，Calmar `1.10`）；
- 现金仓位严格计 `0.0%` 收益，降仓过程完全服从 `T+1` 与跌停不可卖约束。
