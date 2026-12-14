"""Unit tests for presets, PathConfig, PIT industry zero-lookahead, horizon purging, and dynamic selection."""
from pathlib import Path

import numpy as np
import pandas as pd

from quant_flagship.config import PathConfig, list_presets, load_preset
from quant_flagship.data.pit_industry import SW_PREFIX2_MAP, lookup_pit_industry_asof, symbol6_to_instrument
from quant_flagship.features.dynamic_selector import select_fold_minute_factors
from quant_flagship.models.double_ensemble import build_qlib_dataset
from quant_flagship.models.walkforward import build_exact_multi_horizon_labels


def test_presets_and_overrides():
    presets = list_presets()
    expected = {
        "stage4_indsoft8",
        "stage4_prior_indsoft8",
        "stage4_indtight3",
        "stage4_cap100m",
        "stage5_voltarget18",
        "stage5_voltarget22",
        "stage3_stat_qp",
    }
    assert expected.issubset(presets.keys())

    default_cfg = load_preset()
    assert default_cfg.name == "stage4_indsoft8"
    assert default_cfg.use_industry_risk is True
    assert default_cfg.ind_dev_cap == 0.08
    assert default_cfg.overlay_mode == "none"

    v18 = load_preset("stage5_voltarget18")
    assert v18.overlay_mode == "vol18"
    assert v18.ind_dev_cap == 0.08

    cap = load_preset("stage4_cap100m")
    assert cap.liq_aum_yuan == 100_000_000.0
    assert cap.w_max == 0.015

    custom = default_cfg.with_overrides(ind_dev_cap=0.03, overlay_mode="vol22")
    assert custom.ind_dev_cap == 0.03
    assert custom.overlay_mode == "vol22"


def test_path_config_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("QUANT_RAW_DIR", str(tmp_path / "raw_x"))
    monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path / "data_x"))
    monkeypatch.setenv("QUANT_ARTIFACTS_DIR", str(tmp_path / "art_x"))
    paths = PathConfig.from_env()
    assert paths.raw_dir == tmp_path / "raw_x"
    assert paths.data_dir == tmp_path / "data_x"
    assert paths.artifacts_dir == tmp_path / "art_x"
    assert paths.pit_industry == tmp_path / "data_x" / "industry_sw_l1_pit_history.parquet"


def test_pit_industry_zero_lookahead():
    assert len(SW_PREFIX2_MAP) == 38
    assert symbol6_to_instrument("600519") == "SH600519"
    assert symbol6_to_instrument("000001") == "SZ000001"
    assert symbol6_to_instrument("300750") == "SZ300750"
    assert symbol6_to_instrument("830799") is None

    pit = pd.DataFrame({
        "instrument": ["SH601857", "SH601857", "SZ000001"],
        "start_date": pd.to_datetime(["2014-02-21", "2021-07-30", "2010-01-01"]),
        "sw_l1_name": ["采掘(旧)", "石油石化", "银行"],
    })
    before = lookup_pit_industry_asof(pit, pd.Timestamp("2021-07-29"), ["SH601857", "SZ000001", "SH688999"])
    on_day = lookup_pit_industry_asof(pit, pd.Timestamp("2021-07-30"), ["SH601857", "SZ000001", "SH688999"])
    assert before["SH601857"] == "采掘(旧)"
    assert on_day["SH601857"] == "石油石化"
    assert before["SH688999"] == "SW_UNKNOWN"


def test_multi_horizon_labels_and_horizon_purging():
    dates = pd.bdate_range("2022-01-03", periods=25)
    insts = [f"SH{600000 + i}" for i in range(10)]
    idx = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    rng = np.random.default_rng(7)
    prices = np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(len(dates), len(insts))), axis=0)) * 10.0
    # Simulate suspension on day 8 for stock 0
    prices[8, 0] = np.nan
    panel = pd.DataFrame({"vwap_0946_1000_adj": prices.reshape(-1)}, index=idx)

    y3, y5, avail_3, avail_5 = build_exact_multi_horizon_labels(panel)
    # Day 5's 3-day forward target is day 8 -> suspended -> must be NaN!
    assert np.isnan(y3.loc[(dates[5], insts[0])])
    # Day 5's 3-day forward target for stock 1 matches exact ratio
    expected_r3 = prices[8, 1] / prices[5, 1] - 1.0
    assert np.isclose(y3.loc[(dates[5], insts[1])], expected_r3, atol=1e-6)
    # Horizon purging: with train_end = dates[14], dates[12..14] have avail_3 > dates[14] and MUST be purged!
    feat_df = pd.DataFrame({"f0": rng.normal(size=len(idx)).astype(np.float32)}, index=idx)
    unbuy = pd.Series(0, index=idx, dtype=np.int8)
    unbuy.loc[(dates[2], insts[0])] = 1  # unbuyable limit-up row

    ds, meds = build_qlib_dataset(
        feat_df, y3, unbuy, avail_3,
        train_seg=(str(dates[0].date()), str(dates[14].date())),
        valid_seg=(str(dates[15].date()), str(dates[19].date())),
        test_seg=(str(dates[20].date()), str(dates[24].date())),
    )
    learn_idx = ds.handler._learn.index
    learn_dates = learn_idx.get_level_values(0)
    assert not learn_dates.isin(dates[12:15]).any(), "Cross-boundary 3d labels leaked into Train!"
    assert not learn_dates.isin(dates[17:20]).any(), "Cross-boundary 3d labels leaked into Valid!"
    assert (dates[2], insts[0]) not in learn_idx, "Unbuyable row leaked into learn set!"
    assert np.isfinite(meds["f0"])


def test_dynamic_selector_filters_and_deduplicates():
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2022-01-03", periods=80)
    insts = [f"SZ{i:06d}" for i in range(60)]
    idx = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    n = len(idx)

    base_df = pd.DataFrame({f"B{i}": rng.normal(size=n).astype(np.float32) for i in range(4)}, index=idx)
    signal_true = rng.normal(size=n).astype(np.float32)
    signal_indep = rng.normal(size=n).astype(np.float32)
    y_vals = (0.35 * signal_true + 0.25 * signal_indep + rng.normal(scale=0.5, size=n)).astype(np.float32)
    # Create an IC-reversing factor (positive in train, strongly negative in valid)
    dts = idx.get_level_values(0)
    rev_factor = np.where(dts <= dates[59], y_vals + rng.normal(scale=0.3, size=n), -y_vals + rng.normal(scale=0.3, size=n)).astype(np.float32)
    low_cov = np.where(rng.random(n) < 0.70, np.nan, rng.normal(size=n)).astype(np.float32)

    min_df = pd.DataFrame({
        "true_sig": signal_true,
        "clone_sig": (signal_true + rng.normal(scale=0.05, size=n)).astype(np.float32),  # corr > 0.95 with true_sig
        "indep_sig": signal_indep,
        "rev_bad": rev_factor,
        "low_cov_bad": low_cov,
        "const_bad": np.ones(n, dtype=np.float32),
        "noise_1": rng.normal(size=n).astype(np.float32),
        "noise_2": rng.normal(size=n).astype(np.float32),
    }, index=idx)

    y_ser = pd.Series(y_vals, index=idx)
    unbuy = pd.Series(0, index=idx, dtype=np.int8)
    avail_1 = pd.Series(pd.Series(dates).shift(-1).to_numpy(), index=dates)

    selected, meta, _ = select_fold_minute_factors(
        base_df, min_df, y_ser, unbuy, avail_1,
        tr_seg=(str(dates[0].date()), str(dates[59].date())),
        va_seg=(str(dates[60].date()), str(dates[79].date())),
        k_select=4,
        corr_thresh=0.70,
        threads=2,
        min_ic_stocks=30,
        min_ic_days=5,
        min_corr_stocks=30,
    )
    assert "low_cov_bad" not in selected
    assert "const_bad" not in selected
    assert "rev_bad" not in selected
    # true_sig and clone_sig must NOT both be selected due to |Spearman| >= 0.70 dedup
    assert not ("true_sig" in selected and "clone_sig" in selected)
    assert ("true_sig" in selected or "clone_sig" in selected)
    assert "indep_sig" in selected
    assert meta["n_selected"] == len(selected) <= 4
