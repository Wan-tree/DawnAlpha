"""End-to-end tests for FastDEnsembleModel parity, bundle serialization, and live 09:45 inference CLI."""
import json

import numpy as np
import pandas as pd

from quant_flagship.cli import main as cli_main
from quant_flagship.config import load_preset
from quant_flagship.live.infer_0945 import generate_0945_rebalance
from quant_flagship.models.double_ensemble import (
    FastDEnsembleModel,
    build_qlib_dataset,
    load_fold_bundle,
    save_fold_bundle,
)


def _make_synthetic_panel(seed: int = 77, n_feats: int = 16, n_insts: int = 80):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=45)
    insts = [f"SH{600000 + i}" if i % 2 == 0 else f"SZ{i:06d}" for i in range(n_insts)]
    idx = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    n = len(idx)
    X = rng.normal(size=(n, n_feats)).astype(np.float32)
    y1 = (0.3 * X[:, 0] - 0.25 * X[:, 1] + rng.normal(scale=0.6, size=n)).astype(np.float32)
    y3 = (0.25 * X[:, 0] + 0.2 * X[:, 2] + rng.normal(scale=0.6, size=n)).astype(np.float32)
    y5 = (0.2 * X[:, 1] + 0.25 * X[:, 3] + rng.normal(scale=0.6, size=n)).astype(np.float32)
    cols = [f"F{i:02d}" for i in range(n_feats)]
    feat_df = pd.DataFrame(X, index=idx, columns=cols)
    unbuy = pd.Series(0, index=idx, dtype=np.int8)
    avail = pd.Series(pd.Series(dates).shift(-1).to_numpy(), index=dates)
    return dates, insts, feat_df, pd.Series(y1, index=idx), pd.Series(y3, index=idx), pd.Series(y5, index=idx), unbuy, avail


def test_fast_de_parity_bundle_and_live_0945_inference(tmp_path):
    from qlib.contrib.model.double_ensemble import DEnsembleModel

    dates, insts, feat_df, y1, y3, y5, unbuy, avail = _make_synthetic_panel()
    tr_seg = (str(dates[0].date()), str(dates[24].date()))
    va_seg = (str(dates[25].date()), str(dates[34].date()))
    te_seg = (str(dates[35].date()), str(dates[44].date()))

    ds1, meds = build_qlib_dataset(feat_df, y1, unbuy, avail, tr_seg, va_seg, te_seg)
    ds3, _ = build_qlib_dataset(feat_df, y3, unbuy, avail, tr_seg, va_seg, te_seg)
    ds5, _ = build_qlib_dataset(feat_df, y5, unbuy, avail, tr_seg, va_seg, te_seg)

    kw = dict(
        base_model="gbm",
        loss="mse",
        num_models=2,
        enable_sr=True,
        enable_fs=True,
        alpha1=1,
        alpha2=1,
        bins_sr=5,
        bins_fs=5,
        decay=0.5,
        sample_ratios=[0.8, 0.7, 0.6, 0.5, 0.4],
        sub_weights=[1, 1],
        epochs=6,
        learning_rate=0.2,
        max_depth=4,
        num_leaves=15,
        lambda_l1=1.0,
        lambda_l2=2.0,
        num_threads=2,
        verbosity=-1,
        seed=42,
    )

    np.random.seed(42)
    m_orig = DEnsembleModel(**kw)
    m_orig.fit(ds1)
    p_orig = m_orig.predict(ds1, segment="test")

    np.random.seed(42)
    m1 = FastDEnsembleModel(**kw)
    m1.fit(ds1)
    p_fast = m1.predict(ds1, segment="test")
    assert float(np.max(np.abs(p_orig.to_numpy() - p_fast.to_numpy()))) < 1e-6

    np.random.seed(42)
    m3 = FastDEnsembleModel(**kw)
    m3.fit(ds3)
    np.random.seed(42)
    m5 = FastDEnsembleModel(**kw)
    m5.fit(ds5)

    # Save & reload portable bundle and verify exact prediction match
    bundle_dir = save_fold_bundle(
        bundle_dir=tmp_path / "bundle_test",
        fold_year=2026,
        feature_cols=list(feat_df.columns),
        selected_minute_cols=list(feat_df.columns[-4:]),
        train_medians=meds,
        models_by_horizon={"1d": m1, "3d": m3, "5d": m5},
        blend_weights=(0.50, 0.30, 0.20),
    )
    bundle = load_fold_bundle(bundle_dir)

    test_day = dates[40]
    day_feats = feat_df.loc[test_day].copy()
    p1_bundle = bundle.predict_horizon(day_feats, "1d", num_threads=2)
    p1_ref = p_fast.loc[test_day].iloc[:, 0] if isinstance(p_fast, pd.DataFrame) else p_fast.loc[test_day]
    assert float(np.max(np.abs(p1_bundle.to_numpy() - p1_ref.to_numpy()))) < 1e-5

    # Build synthetic 09:45 live snapshot + current holdings (with one T+1 locked stock!)
    rng = np.random.default_rng(5)
    snap = day_feats.copy()
    snap["price_0945"] = rng.uniform(8.0, 50.0, size=len(snap))
    snap["can_buy"] = True
    snap["can_sell"] = True
    snap["is_inst_clean"] = True
    snap["sw_l1_name"] = [f"SW_{i % 8}" for i in range(len(snap))]
    snap_csv = tmp_path / "snap_0945.csv"
    snap.reset_index().to_csv(snap_csv, index=False)

    locked_stock = insts[0]
    sellable_stock = insts[1]
    holdings_csv = tmp_path / "holdings.csv"
    pd.DataFrame([
        {"instrument": locked_stock, "shares": 5000, "hold_days": 0},   # T+1 locked!
        {"instrument": sellable_stock, "shares": 4000, "hold_days": 3},
    ]).to_csv(holdings_csv, index=False)

    out_dir = tmp_path / "live_out"
    rc = cli_main([
        "infer-0945",
        "--trade-date", str(test_day.date()),
        "--preset", "stage4_prior_indsoft8",
        "--bundle-dir", str(bundle_dir),
        "--snapshot-file", str(snap_csv),
        "--holdings-csv", str(holdings_csv),
        "--total-nav", "10000000",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0

    tw = pd.read_csv(out_dir / "target_weights.csv")
    orders = pd.read_csv(out_dir / "rebalance_orders.csv")
    summary = json.loads((out_dir / "rebalance_summary.json").read_text(encoding="utf-8"))

    assert not tw.empty
    assert not orders.empty
    # Locked T+1 stock must NEVER appear as a SELL order
    sold_stocks = set(orders.loc[orders["side"] == "SELL", "instrument"])
    assert locked_stock not in sold_stocks
    # All BUY orders must be exact multiples of 100 shares (A-share board lot)
    buy_shares = orders.loc[orders["side"] == "BUY", "order_shares"]
    assert (buy_shares % 100 == 0).all()
    # SELL orders must come before BUY orders
    sides = orders["side"].tolist()
    if "SELL" in sides and "BUY" in sides:
        assert sides.index("BUY") > max(i for i, s in enumerate(sides) if s == "SELL")
    assert summary["target_exposure_pct"] > 80.0
    assert summary["max_ind_active_dev_pct"] <= 8.5
