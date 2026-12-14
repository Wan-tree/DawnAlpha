"""12-Fold Nested Walk-Forward Multi-Horizon (1d + 3d + 5d) Trainer & Causal Signal Blender.

Implements the exact verified Stage 3/4/5 signal pipeline:
  1) Strictly causal inside-fold 4-step selection of K=20 Lag-1 minute factors (Dynamic72)
  2) Multi-horizon FastDEnsembleModel training on 1d, 3d, 5d forward 09:46-10:00 VWAP returns
     with exact cross-boundary horizon purging (avail_1, avail_3, avail_5)
  3) Portable model-bundle persistence for live 09:45 inference
  4) Prior (50/30/20) and strictly causal CausalCV (Y-1 OOS +10bp IR winner) signal blending
"""
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..config import ALPHA42_COLS, CV_WEIGHT_GRID, FOLDS, PRIOR_WEIGHTS, SNAP_0945_COLS, STYLE_LAG1_COLS, PathConfig
from ..features.dynamic_selector import select_fold_minute_factors
from .double_ensemble import build_qlib_dataset, fit_flagship_de, save_fold_bundle


def cs_zscore_series(s: pd.Series) -> pd.Series:
    """Cross-sectional daily Z-score on a (datetime, instrument) MultiIndex Series."""
    g = s.groupby(level=0)
    return ((s - g.transform("mean")) / (g.transform("std") + 1e-12)).astype(np.float32)


def load_panel_master(intraday_panel_path: Path) -> tuple[pd.DataFrame, dict[str, pd.Series], pd.Series, pd.Series]:
    """Load the aligned 09:45 intraday execution panel and build causal INST_CLEAN masks."""
    cols = [
        "datetime", "instrument", "paused", "close", "close_adj", "vol", "adj_factor",
        "limit_buy", "limit_sell", "circ_mv", "circ_mv_lag1", "turnover_rate_f",
        "amount", "amt20_lag1_yuan", "st_5pct_asof_open", "st_5pct_inferred",
        "close_0945_raw", *SNAP_0945_COLS, "label_0946_1d",
        "vwap_0946_1000_adj", "amt_0946_1000", "limit_buy_0946_1000", "limit_sell_0946_1000",
    ]
    available_cols = set(pq.ParquetFile(intraday_panel_path).schema.names)
    read_cols = [c for c in cols if c in available_cols]
    df = pd.read_parquet(intraday_panel_path, columns=read_cols)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values(["instrument", "datetime"])

    g = df.groupby("instrument", sort=False)
    df["log_circ_mv_lag1"] = np.log1p(df["circ_mv_lag1"].clip(lower=0)).astype(np.float32)
    df["turnover_rate_f"] = df["turnover_rate_f"].astype(np.float32)
    df["turnover_rate_f_lag1"] = g["turnover_rate_f"].shift(1).astype(np.float32)

    cal = pd.DatetimeIndex(sorted(df["datetime"].unique()))
    avail_1 = pd.Series(pd.Series(cal).shift(-1).to_numpy(), index=cal)
    avail_2 = pd.Series(pd.Series(cal).shift(-2).to_numpy(), index=cal)
    previous = df["datetime"].map(pd.Series(pd.Series(cal).shift(1).to_numpy(), index=cal))
    has_lag1 = g["datetime"].shift(1).eq(previous)
    for col in ("log_circ_mv_lag1", "turnover_rate_f_lag1"):
        df[col] = df[col].where(has_lag1)

    df = df.set_index(["datetime", "instrument"]).sort_index()

    # Strictly causal T 09:45 INST_CLEAN entry mask:
    # T-1 amt20 top 80%, T-1 circ_mv top 90%, T 09:45 price >= 2.0, pre-open non-ST
    q20_l1 = df["amt20_lag1_yuan"].groupby(level=0).transform(lambda s: s.quantile(0.20))
    q10_mv_l1 = df["circ_mv_lag1"].groupby(level=0).transform(lambda s: s.quantile(0.10))
    m_inst_0945 = (
        (df["amt20_lag1_yuan"] >= q20_l1).fillna(False)
        & (df["circ_mv_lag1"] >= q10_mv_l1).fillna(False)
        & (df["close_0945_raw"] >= 2.0).fillna(False)
        & (df["st_5pct_asof_open"] == 0).fillna(True)
    )
    return df, {"inst_0945": m_inst_0945}, avail_1, avail_2


def build_exact_multi_horizon_labels(panel_df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute exact trading-calendar 3d and 5d forward 09:46-10:00 VWAP returns and availability maps."""
    vw = panel_df["vwap_0946_1000_adj"].unstack("instrument").sort_index()
    cal = vw.index
    avail_3 = pd.Series(pd.Series(cal).shift(-3).to_numpy(), index=cal)
    avail_5 = pd.Series(pd.Series(cal).shift(-5).to_numpy(), index=cal)

    y3_wide = (vw.shift(-3) / vw - 1.0).where((vw > 0) & (vw.shift(-3) > 0))
    y5_wide = (vw.shift(-5) / vw - 1.0).where((vw > 0) & (vw.shift(-5) > 0))

    y3 = y3_wide.stack(future_stack=True).reindex(panel_df.index).astype(np.float32)
    y5 = y5_wide.stack(future_stack=True).reindex(panel_df.index).astype(np.float32)
    return y3, y5, avail_3, avail_5


def compute_equal_weight_benchmark(panel_df: pd.DataFrame) -> pd.Series:
    """Compute daily active CN_HS equal-weight close-to-close benchmark return directly from panel_df."""
    cl = panel_df["close_adj"].unstack("instrument").sort_index()
    ret_1d = (cl / cl.shift(1) - 1.0).clip(-0.22, 0.22)
    paused = panel_df["paused"].unstack("instrument").reindex(index=cl.index, columns=cl.columns).fillna(1)
    active_ret = ret_1d.where(paused == 0)
    return active_ret.mean(axis=1).fillna(0.0).rename("bench")


def blend_multi_horizon_scores(
    s1: pd.Series,
    s3: pd.Series,
    s5: pd.Series,
    panel_df: pd.DataFrame,
    bench_ret: pd.Series,
    inst_mask: pd.Series,
    *,
    prior_weights: tuple[float, float, float] = PRIOR_WEIGHTS,
    weight_grid: list[tuple[float, float, float]] = CV_WEIGHT_GRID,
) -> tuple[dict[str, pd.Series], dict[str, dict]]:
    """Construct z-scored 1d/3d/5d, Prior (50/30/20), and strictly causal CausalCV blended scores."""
    from ..portfolio.backtest import simulate_topk_close_mtm

    common_idx = s1.index.intersection(s3.index).intersection(s5.index)
    z1 = cs_zscore_series(s1.loc[common_idx]).rename("score")
    z3 = cs_zscore_series(s3.loc[common_idx]).rename("score")
    z5 = cs_zscore_series(s5.loc[common_idx]).rename("score")

    w1, w3, w5 = prior_weights
    s_prior = (w1 * z1 + w3 * z3 + w5 * z5).rename("score").astype(np.float32)

    dts_all = common_idx.get_level_values(0)
    years = sorted(int(y) for y in dts_all.year.unique())

    grid_bt_10bp = {}
    for w_tup in weight_grid:
        sc_g = (w_tup[0] * z1 + w_tup[1] * z3 + w_tup[2] * z5).astype(np.float32)
        bt_g, _ = simulate_topk_close_mtm(
            sc_g,
            panel_df,
            bench_ret,
            inst_mask,
            start_time=str(dts_all.min().date()),
            end_time=str(dts_all.max().date()),
            topk=50,
            n_drop=5,
            open_cost=0.0015,
            close_cost=0.0025,
        )
        grid_bt_10bp[w_tup] = bt_g

    cv_parts = []
    cv_chosen: dict[str, dict] = {}
    first_year = years[0]
    for yr in years:
        if yr == first_year:
            best_w = prior_weights
            best_ir = None
        else:
            prev_yr = yr - 1
            best_w = prior_weights
            best_ir = -1e9
            for w_tup, bt_g in grid_bt_10bp.items():
                sub_prev = bt_g[bt_g.index.year == prev_yr]
                if len(sub_prev) < 20:
                    continue
                er = (sub_prev["net_close"] - sub_prev["bench"]).to_numpy(dtype=np.float64)
                ir_prev = float(er.mean() / (er.std(ddof=1) + 1e-12) * np.sqrt(252.0))
                if ir_prev > best_ir:
                    best_ir = ir_prev
                    best_w = w_tup
        cv_chosen[str(yr)] = {
            "weights": list(best_w),
            "prev_year_oos_ir10": None if best_ir is None else round(best_ir, 3),
        }
        ymask = dts_all.year == yr
        sc_y = (best_w[0] * z1[ymask] + best_w[1] * z3[ymask] + best_w[2] * z5[ymask]).astype(np.float32)
        cv_parts.append(sc_y)

    s_cv = pd.concat(cv_parts).sort_index().rename("score")
    variants = {
        "1d": z1,
        "3d": z3,
        "5d": z5,
        "prior": s_prior,
        "causal_cv": s_cv,
    }
    return variants, cv_chosen


def run_nested_multi_horizon_walkforward(
    paths: PathConfig,
    *,
    folds: list[tuple[int, str, str, str, str, str, str]] = FOLDS,
    threads: int = 8,
    save_bundles: bool = True,
    force_retrain: bool = False,
) -> dict[str, Path]:
    """Execute end-to-end 12-fold Dynamic72 feature selection + 1d/3d/5d FastDEnsembleModel training.

    Saves per-fold predictions, selection audits, optional live-inference model bundles,
    and stitched multi-horizon scores (`stitched_1d.parquet`, `stitched_3d.parquet`,
    `stitched_5d.parquet`, `stitched_prior.parquet`, `stitched_causal_cv.parquet`).
    """
    from ..portfolio.backtest import daily_rank_ic

    out_dir = paths.models_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_df, masks, avail_1, _ = load_panel_master(paths.intraday_panel)
    y3, y5, avail_3, avail_5 = build_exact_multi_horizon_labels(panel_df)

    all_min_cols = [
        c for c in pq.ParquetFile(paths.minute_features).schema.names
        if c not in ("datetime", "instrument")
    ]

    for year, tr_s, tr_e, va_s, va_e, te_s, te_e in folds:
        fdir = out_dir / f"fold_{year}"
        fdir.mkdir(parents=True, exist_ok=True)
        meta_path = fdir / "fold_meta.json"
        p1_path = fdir / "pred_1d.parquet"
        p3_path = fdir / "pred_3d.parquet"
        p5_path = fdir / "pred_5d.parquet"
        bundle_dir = fdir / "bundle"

        cached_ok = (
            not force_retrain
            and meta_path.exists()
            and p1_path.exists()
            and p3_path.exists()
            and p5_path.exists()
            and (not save_bundles or (bundle_dir / "bundle_meta.json").exists())
        )
        if cached_ok:
            m_old = json.loads(meta_path.read_text(encoding="utf-8"))
            print(f"[Fold {year}] Cached (RIC_1d={m_old['ric_1d']:.4f}, RIC_3d={m_old['ric_3d']:.4f}, RIC_5d={m_old['ric_5d']:.4f}) -> skip.", flush=True)
            continue

        t0 = time.time()
        print(f"\n=== [Fold {year}] Train {tr_s}..{tr_e} | Valid {va_s}..{va_e} | Test {te_s}..{te_e} ===", flush=True)
        read_start = pd.Timestamp(tr_s) - pd.Timedelta(days=15)
        filters = [("datetime", ">=", read_start), ("datetime", "<=", pd.Timestamp(te_e))]

        a_df = pd.read_parquet(paths.alpha158, columns=["datetime", "instrument", *ALPHA42_COLS], filters=filters)
        a_df["datetime"] = pd.to_datetime(a_df["datetime"])
        a_df = a_df.set_index(["datetime", "instrument"]).sort_index()
        a_lag1 = a_df.groupby(level="instrument", sort=False).shift(1)
        del a_df

        m_df = pd.read_parquet(paths.minute_features, columns=["datetime", "instrument", *all_min_cols], filters=filters)
        m_df["datetime"] = pd.to_datetime(m_df["datetime"])
        m_df = m_df.set_index(["datetime", "instrument"]).sort_index()
        m_lag1 = m_df.groupby(level="instrument", sort=False).shift(1)
        del m_df
        gc.collect()

        p_sub = panel_df.loc[pd.Timestamp(tr_s):pd.Timestamp(te_e)]
        p_act = p_sub[p_sub["paused"] == 0]
        idx = p_act.index.intersection(a_lag1.index).intersection(m_lag1.index)

        base_feats = pd.concat([
            a_lag1.loc[idx, ALPHA42_COLS].astype(np.float32),
            p_act.loc[idx, [*STYLE_LAG1_COLS, *SNAP_0945_COLS]].astype(np.float32),
        ], axis=1)
        min_feats = m_lag1.loc[idx, all_min_cols].astype(np.float32)
        y1_loc = p_act.loc[idx, "label_0946_1d"]
        y3_loc = y3.reindex(idx)
        y5_loc = y5.reindex(idx)
        unbuy = p_act.loc[idx, "limit_buy_0946_1000"]
        del a_lag1, m_lag1
        gc.collect()

        # Strictly causal inside-fold 4-step minute factor selection
        ts_sel = time.time()
        selected_20, sel_meta, _ = select_fold_minute_factors(
            base_feats, min_feats, y1_loc, unbuy, avail_1, (tr_s, tr_e), (va_s, va_e), threads=threads,
        )
        sel_sec = round(time.time() - ts_sel, 1)
        (fdir / "selection_meta.json").write_text(json.dumps(sel_meta, indent=2, ensure_ascii=False), encoding="utf-8")

        final_feats = pd.concat([base_feats, min_feats[selected_20]], axis=1)
        del base_feats, min_feats
        gc.collect()

        fold_meta: dict = {
            "year": year,
            "n_features": int(final_feats.shape[1]),
            "select_sec": sel_sec,
            "selection": sel_meta,
        }
        trained_models = {}
        train_medians: dict[str, float] = {}

        for hz, y_loc, av_map, p_out in [
            ("1d", y1_loc, avail_1, p1_path),
            ("3d", y3_loc, avail_3, p3_path),
            ("5d", y5_loc, avail_5, p5_path),
        ]:
            ts_fit = time.time()
            ds, tr_meds = build_qlib_dataset(final_feats, y_loc, unbuy, av_map, (tr_s, tr_e), (va_s, va_e), (te_s, te_e))
            if not train_medians:
                train_medians = tr_meds
            model = fit_flagship_de(ds, threads=threads)
            pred = model.predict(ds, segment="test")
            if isinstance(pred, pd.DataFrame):
                pred = pred.iloc[:, 0]
            pred = pred.rename(f"score_{hz}").astype(np.float32)
            pred.to_frame().to_parquet(p_out)

            tr_ok = (unbuy.reindex(pred.index).fillna(1) == 0)
            ric = float(daily_rank_ic(pred[tr_ok], y_loc).mean())
            fold_meta[f"ric_{hz}"] = round(ric, 5)
            fold_meta[f"fit_{hz}_sec"] = round(time.time() - ts_fit, 1)
            print(f"  [Fold {year} {hz}] {fold_meta[f'fit_{hz}_sec']}s | Test Buyable RIC={ric:.4f}", flush=True)
            if save_bundles:
                trained_models[hz] = model
            del ds
            gc.collect()

        if save_bundles:
            save_fold_bundle(
                bundle_dir=bundle_dir,
                fold_year=year,
                feature_cols=list(final_feats.columns),
                selected_minute_cols=selected_20,
                train_medians=train_medians,
                models_by_horizon=trained_models,
            )
            del trained_models

        fold_meta["total_sec"] = round(time.time() - t0, 1)
        meta_path.write_text(json.dumps(fold_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        del final_feats
        gc.collect()

    # Stitch all folds and compute Prior + CausalCV multi-horizon signals
    def _read_stitched(hz: str) -> pd.Series:
        parts = [pd.read_parquet(out_dir / f"fold_{yr}/pred_{hz}.parquet").iloc[:, 0] for yr, *_ in folds]
        ser = pd.concat(parts).sort_index()
        if ser.index.duplicated().any():
            raise ValueError(f"Duplicate keys detected in stitched {hz} predictions!")
        return ser

    s1, s3, s5 = _read_stitched("1d"), _read_stitched("3d"), _read_stitched("5d")
    bench_ret = compute_equal_weight_benchmark(panel_df)
    variants, cv_chosen = blend_multi_horizon_scores(s1, s3, s5, panel_df, bench_ret, masks["inst_0945"])

    saved_paths: dict[str, Path] = {}
    for key, ser in variants.items():
        p = out_dir / f"stitched_{key}.parquet"
        ser.rename("score").to_frame().to_parquet(p)
        saved_paths[key] = p

    # Update latest fold bundle with latest causal CV weight if available
    latest_year = max(yr for yr, *_ in folds)
    latest_bundle_meta = out_dir / f"fold_{latest_year}/bundle/bundle_meta.json"
    if latest_bundle_meta.exists() and str(latest_year) in cv_chosen:
        bm = json.loads(latest_bundle_meta.read_text(encoding="utf-8"))
        bm["causal_cv_weights"] = cv_chosen[str(latest_year)]["weights"]
        latest_bundle_meta.write_text(json.dumps(bm, indent=2, ensure_ascii=False), encoding="utf-8")

    (out_dir / "causal_cv_weights.json").write_text(json.dumps(cv_chosen, indent=2, ensure_ascii=False), encoding="utf-8")
    saved_paths["cv_weights"] = out_dir / "causal_cv_weights.json"
    return saved_paths
