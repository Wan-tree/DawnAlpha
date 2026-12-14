"""Central configuration, feature definitions, Walk-Forward schedule, and preset loader."""
from dataclasses import dataclass, replace
import os
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
DEFAULT_PRESETS_FILE = PROJECT_ROOT / "configs" / "flagship_presets.yaml"

# 42 structurally orthogonal daily features from Alpha158 (6 single-day + 12 concepts x {5, 20, 60})
ALPHA42_COLS: list[str] = [
    "OPEN0", "HIGH0", "LOW0", "VWAP0", "KMID", "KLEN",
    "ROC5", "ROC20", "ROC60",
    "BETA5", "BETA20", "BETA60",
    "RESI5", "RESI20", "RESI60",
    "STD5", "STD20", "STD60",
    "MAX5", "MAX20", "MAX60",
    "MIN5", "MIN20", "MIN60",
    "IMAX5", "IMAX20", "IMAX60",
    "IMIN5", "IMIN20", "IMIN60",
    "SUMD5", "SUMD20", "SUMD60",
    "CORR5", "CORR20", "CORR60",
    "VMA5", "VMA20", "VMA60",
    "VSUMN5", "VSUMN20", "VSUMN60",
]

# 2 causal T-1 liquidity & size style features
STYLE_LAG1_COLS: list[str] = [
    "log_circ_mv_lag1",
    "turnover_rate_f_lag1",
]

# 8 strictly causal <= 09:45 same-day morning snapshot features
SNAP_0945_COLS: list[str] = [
    "open_gap",
    "ret_0930_0945",
    "ret_to_0945",
    "klen_0945",
    "vwap0_0945",
    "vol_ratio20_0945",
    "am_trend_eff_0945",
    "am_up_vol_share_0945",
]

BASE_52_COLS: list[str] = [*ALPHA42_COLS, *STYLE_LAG1_COLS, *SNAP_0945_COLS]

# 12 annual rolling Walk-Forward folds covering 2015-01 ~ 2026-04 (5-year rolling Train+Valid)
# Tuple: (test_year, train_start, train_end, valid_start, valid_end, test_start, test_end)
FOLDS: list[tuple[int, str, str, str, str, str, str]] = [
    (2015, "2010-03-01", "2013-12-31", "2014-01-01", "2014-12-31", "2015-01-01", "2015-12-31"),
    (2016, "2011-01-01", "2014-12-31", "2015-01-01", "2015-12-31", "2016-01-01", "2016-12-31"),
    (2017, "2012-01-01", "2015-12-31", "2016-01-01", "2016-12-31", "2017-01-01", "2017-12-31"),
    (2018, "2013-01-01", "2016-12-31", "2017-01-01", "2017-12-31", "2018-01-01", "2018-12-31"),
    (2019, "2014-01-01", "2017-12-31", "2018-01-01", "2018-12-31", "2019-01-01", "2019-12-31"),
    (2020, "2015-01-01", "2018-12-31", "2019-01-01", "2019-12-31", "2020-01-01", "2020-12-31"),
    (2021, "2016-01-01", "2019-12-31", "2020-01-01", "2020-12-31", "2021-01-01", "2021-12-31"),
    (2022, "2017-01-01", "2020-12-31", "2021-01-01", "2021-12-31", "2022-01-01", "2022-12-31"),
    (2023, "2018-01-01", "2021-12-31", "2022-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    (2024, "2019-01-01", "2022-12-31", "2023-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    (2025, "2020-01-01", "2023-12-31", "2024-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    (2026, "2021-01-01", "2024-12-31", "2025-01-01", "2025-12-31", "2026-01-01", "2026-04-09"),
]

REGIME_TAGS: dict[int, str] = {
    2015: "杠杆牛 + 股灾千股跌停",
    2016: "熔断 + 震荡修复",
    2017: "漂亮50白马牛 / 小盘熊",
    2018: "去杠杆单边大熊市",
    2019: "熊转牛 + 科创板开板",
    2020: "核心资产牛 + 创业板20%",
    2021: "新能源/中小盘高换手",
    2022: "俄乌加息熊市",
    2023: "AI主题 + 微盘行情",
    2024: "年初微盘踩踏 + 924暴涨",
    2025: "科技成长结构牛",
    2026: "2026初实盘期 (至4/9)",
}

# Multi-horizon candidate weight simplex (1d, 3d, 5d)
CV_WEIGHT_GRID: list[tuple[float, float, float]] = [
    (1.00, 0.00, 0.00),
    (0.70, 0.20, 0.10),
    (0.50, 0.30, 0.20),
    (0.40, 0.30, 0.30),
    (0.34, 0.33, 0.33),
]
PRIOR_WEIGHTS: tuple[float, float, float] = (0.50, 0.30, 0.20)

# Board-20% (ChiNext / STAR) prefixes
BOARD20_PREFIXES: tuple[str, ...] = ("SH688", "SH689", "SZ300", "SZ301", "SZ302")


@dataclass(frozen=True)
class PathConfig:
    """Fully configurable filesystem layout with env-var defaults and zero hardcoded personal paths."""

    raw_dir: Path
    data_dir: Path
    artifacts_dir: Path
    alpha158_path: Path | None = None
    minute_features_path: Path | None = None
    intraday_panel_path: Path | None = None
    pit_industry_path: Path | None = None
    fused_daily_path: Path | None = None
    qlib_data_dir: Path | None = None

    @classmethod
    def from_env(
        cls,
        raw_dir: str | Path | None = None,
        data_dir: str | Path | None = None,
        artifacts_dir: str | Path | None = None,
        **overrides: Any,
    ) -> "PathConfig":
        raw = Path(raw_dir or os.environ.get("QUANT_RAW_DIR", str(PROJECT_ROOT / "data" / "raw"))).expanduser()
        interim = Path(data_dir or os.environ.get("QUANT_DATA_DIR", str(PROJECT_ROOT / "data" / "interim"))).expanduser()
        artifacts = Path(
            artifacts_dir or os.environ.get("QUANT_ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts"))
        ).expanduser()
        resolved = {}
        for k, v in overrides.items():
            if v is not None:
                resolved[k] = Path(v).expanduser()
        return cls(raw_dir=raw, data_dir=interim, artifacts_dir=artifacts, **resolved)

    @property
    def fused_daily(self) -> Path:
        return self.fused_daily_path or (self.data_dir / "fused_daily_2010_2026.parquet")

    @property
    def qlib_dir(self) -> Path:
        return self.qlib_data_dir or (self.data_dir / "qlib_data_2010_2026")

    @property
    def alpha158(self) -> Path:
        return self.alpha158_path or (self.data_dir / "alpha158_cn_hs_2010_2026.parquet")

    @property
    def minute_features(self) -> Path:
        return self.minute_features_path or (
            self.data_dir / "features" / "minute_factors_v2_2010_2026" / "minute_features_1500_2010_2026.parquet"
        )

    @property
    def intraday_panel(self) -> Path:
        return self.intraday_panel_path or (
            self.data_dir / "aligned_2010_2026" / "intraday_exec_panel_2010_2026.parquet"
        )

    @property
    def alignment_table(self) -> Path:
        return self.data_dir / "aligned_2010_2026" / "minute_daily_alignment_2010_2026.parquet"

    @property
    def pit_industry(self) -> Path:
        return self.pit_industry_path or (self.data_dir / "industry_sw_l1_pit_history.parquet")

    @property
    def pit_industry_latest(self) -> Path:
        return self.data_dir / "industry_sw_l1_latest.parquet"

    @property
    def pit_industry_cache(self) -> Path:
        return self.data_dir / "industry_raw_cache"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "flagship_models"

    @property
    def backtest_dir(self) -> Path:
        return self.artifacts_dir / "flagship_backtests"

    @property
    def live_dir(self) -> Path:
        return self.artifacts_dir / "flagship_live"


@dataclass(frozen=True)
class StrategyConfig:
    """Single source of truth for Flagship signal blending, Hybrid QP optimization, and overlay."""

    name: str = "stage4_indsoft8"
    description: str = ""
    blend_mode: str = "causal_cv"  # "causal_cv" | "prior" | "1d" | "3d" | "5d"
    prior_weights: tuple[float, float, float] = (0.50, 0.30, 0.20)
    use_industry_risk: bool = True
    ind_dev_cap: float | None = 0.08
    alpha_ind_neutral: bool = False
    overlay_mode: str = "none"  # "none" | "vol15" | "vol18" | "vol22" | "panic" | "dual18"
    cand_top_m: int = 240
    w_max: float = 0.020
    lambda_risk: float = 45.0
    turnover_cap: float = 0.21
    board20_cap: float | None = 0.45
    liq_aum_yuan: float | None = None
    liq_part_rate: float = 0.05
    alpha_scale_bp: float = 20.0
    open_cost: float = 0.0005
    close_cost: float = 0.0015
    base_risk_degree: float = 0.95
    risk_window: int = 60
    account: float = 100_000_000.0
    start_date: str = "2015-01-06"
    end_date: str = "2026-04-09"

    def with_overrides(self, **kwargs: Any) -> "StrategyConfig":
        clean = {k: v for k, v in kwargs.items() if v is not None}
        if "prior_weights" in clean:
            clean["prior_weights"] = tuple(float(x) for x in clean["prior_weights"])
        return replace(self, **clean)


def _load_presets_yaml(presets_file: Path = DEFAULT_PRESETS_FILE) -> dict[str, Any]:
    with Path(presets_file).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def list_presets(presets_file: Path = DEFAULT_PRESETS_FILE) -> dict[str, str]:
    raw = _load_presets_yaml(presets_file)
    return {k: str(v.get("description", "")) for k, v in raw["presets"].items()}


def load_preset(
    preset_name: str | None = None,
    presets_file: Path = DEFAULT_PRESETS_FILE,
    **overrides: Any,
) -> StrategyConfig:
    raw = _load_presets_yaml(presets_file)
    name = preset_name or raw.get("default_preset", "stage4_indsoft8")
    presets = raw["presets"]
    if name not in presets:
        raise KeyError(f"Unknown preset '{name}'. Available presets: {', '.join(presets.keys())}")
    cfg_dict = dict(presets[name])
    if "prior_weights" in cfg_dict:
        cfg_dict["prior_weights"] = tuple(float(x) for x in cfg_dict["prior_weights"])
    cfg = StrategyConfig(name=name, **cfg_dict)
    return cfg.with_overrides(**overrides) if overrides else cfg
