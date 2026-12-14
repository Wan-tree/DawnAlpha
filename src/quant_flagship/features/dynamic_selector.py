"""Strictly causal inside-fold dynamic minute factor selector (Dynamic72).

Eliminates retrospective feature-list lookahead bias by running a 4-step selection
pipeline strictly inside each fold's Train & Valid windows (zero Test peeking):
  Step 1: Train coverage >= 60% and median daily cross-sectional std >= 1e-8
  Step 2: Single-factor buyable Rank IC direction gate (drop if sign(IC_tr) != sign(IC_va) and |IC_va| >= 0.005)
  Step 3: 3-seed LightGBM pre-train on 52 Base + surviving Minute cols (1/3 sampled Train days, full Valid early-stop)
  Step 4: Greedy orthogonal de-duplication (|mean 60-day CS Spearman corr| < 0.70 on Train) -> K=20 cols
"""
import gc
import hashlib

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats


def fast_matrix_daily_spearman_ic(
    X: np.ndarray,
    y: np.ndarray,
    dts: np.ndarray,
    min_n: int = 200,
    min_days: int = 20,
) -> np.ndarray:
    """Vectorized daily cross-sectional Spearman Rank IC for every column of X against y."""
    n_cols = X.shape[1]
    _, inv = np.unique(dts, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    inv_sorted = inv[order]
    splits = np.flatnonzero(np.diff(inv_sorted)) + 1
    groups = np.split(order, splits)

    ic_sum = np.zeros(n_cols, dtype=np.float64)
    ic_cnt = np.zeros(n_cols, dtype=np.int64)

    for g_idx in groups:
        if len(g_idx) < min_n:
            continue
        yg = y[g_idx]
        y_ok = np.isfinite(yg)
        if y_ok.sum() < min_n:
            continue
        g_valid = g_idx[y_ok]
        yg_v = yg[y_ok]
        ry = stats.rankdata(yg_v).astype(np.float64)
        ry -= ry.mean()
        ry_norm = np.sqrt(np.dot(ry, ry))
        if ry_norm <= 1e-12:
            continue

        Xg = X[g_valid]
        fin = np.isfinite(Xg)
        cnts = fin.sum(axis=0)
        for j in range(n_cols):
            if cnts[j] < min_n:
                continue
            fj = fin[:, j]
            if fj.all():
                rx = stats.rankdata(Xg[:, j]).astype(np.float64)
                rx -= rx.mean()
                nx = np.sqrt(np.dot(rx, rx))
                if nx > 1e-12:
                    ic_sum[j] += np.dot(rx, ry) / (nx * ry_norm)
                    ic_cnt[j] += 1
            else:
                rx = stats.rankdata(Xg[fj, j]).astype(np.float64)
                ry_j = stats.rankdata(yg_v[fj]).astype(np.float64)
                rx -= rx.mean()
                ry_j -= ry_j.mean()
                nx = np.sqrt(np.dot(rx, rx))
                ny = np.sqrt(np.dot(ry_j, ry_j))
                if nx > 1e-12 and ny > 1e-12:
                    ic_sum[j] += np.dot(rx, ry_j) / (nx * ny)
                    ic_cnt[j] += 1

    out = np.full(n_cols, np.nan, dtype=np.float64)
    good = ic_cnt >= min_days
    out[good] = ic_sum[good] / ic_cnt[good]
    return out


def compute_median_daily_std(
    X: np.ndarray,
    dts: np.ndarray,
    max_sample_days: int = 120,
    min_stocks: int = 50,
) -> np.ndarray:
    """Median across sampled training days of cross-sectional std for each column."""
    unique_dts, inv = np.unique(dts, return_inverse=True)
    if len(unique_dts) == 0:
        return np.zeros(X.shape[1], dtype=np.float64)
    pick = set(np.linspace(0, len(unique_dts) - 1, min(max_sample_days, len(unique_dts)), dtype=int).tolist())
    order = np.argsort(inv, kind="mergesort")
    inv_sorted = inv[order]
    splits = np.flatnonzero(np.diff(inv_sorted)) + 1
    groups = np.split(order, splits)
    stds = []
    for k, g_idx in enumerate(groups):
        if k not in pick or len(g_idx) < min_stocks:
            continue
        stds.append(np.nanstd(X[g_idx], axis=0))
    if not stds:
        return np.zeros(X.shape[1], dtype=np.float64)
    return np.nanmedian(np.vstack(stds), axis=0)


def compute_mean_cs_spearman_corr(
    X: np.ndarray,
    dts: np.ndarray,
    n_sample_days: int = 60,
    min_stocks: int = 200,
    min_periods: int = 100,
) -> np.ndarray:
    """Mean pairwise cross-sectional Spearman correlation across evenly-spaced Train days."""
    n_cols = X.shape[1]
    unique_dts, inv = np.unique(dts, return_inverse=True)
    if len(unique_dts) == 0:
        return np.eye(n_cols, dtype=np.float64)
    pick_ids = set(np.linspace(0, len(unique_dts) - 1, min(n_sample_days, len(unique_dts)), dtype=int).tolist())
    order = np.argsort(inv, kind="mergesort")
    inv_sorted = inv[order]
    splits = np.flatnonzero(np.diff(inv_sorted)) + 1
    groups = np.split(order, splits)

    corr_sum = np.zeros((n_cols, n_cols), dtype=np.float64)
    corr_cnt = np.zeros((n_cols, n_cols), dtype=np.int64)

    for k, g_idx in enumerate(groups):
        if k not in pick_ids or len(g_idx) < min_stocks:
            continue
        df_day = pd.DataFrame(X[g_idx])
        c_mat = df_day.rank(method="average").corr(method="pearson", min_periods=min_periods).to_numpy(dtype=np.float64)
        fin = np.isfinite(c_mat)
        corr_sum[fin] += c_mat[fin]
        corr_cnt[fin] += 1

    mean_c = np.full((n_cols, n_cols), np.nan, dtype=np.float64)
    good = corr_cnt > 0
    mean_c[good] = corr_sum[good] / corr_cnt[good]
    np.fill_diagonal(mean_c, 1.0)
    return mean_c


def select_fold_minute_factors(
    base_df: pd.DataFrame,
    min_df: pd.DataFrame,
    y_ser: pd.Series,
    unbuy: pd.Series,
    avail_1: pd.Series,
    tr_seg: tuple[str, str],
    va_seg: tuple[str, str],
    *,
    k_select: int = 20,
    corr_thresh: float = 0.70,
    min_coverage: float = 0.60,
    min_std: float = 1e-8,
    ic_rev_thresh: float = 0.005,
    pretrain_seeds: tuple[int, ...] = (42, 1042, 2042),
    threads: int = 8,
    min_ic_stocks: int = 200,
    min_ic_days: int = 20,
    min_corr_stocks: int = 200,
) -> tuple[list[str], dict, pd.DataFrame]:
    """Execute pre-registered Steps 1-4 strictly inside Train & Valid of one fold."""
    idx = base_df.index
    dts = idx.get_level_values(0)
    avail_dt = pd.Series(avail_1.reindex(dts).to_numpy(), index=idx)

    tr_end = pd.Timestamp(tr_seg[1])
    va_end = pd.Timestamp(va_seg[1])
    tr_mask = (dts >= pd.Timestamp(tr_seg[0])) & (dts <= tr_end) & avail_dt.le(tr_end).to_numpy()
    va_mask = (dts >= pd.Timestamp(va_seg[0])) & (dts <= va_end) & avail_dt.le(va_end).to_numpy()

    y_all = y_ser.reindex(idx).to_numpy(dtype=np.float64)
    ub_all = unbuy.reindex(idx).fillna(1).to_numpy(dtype=np.int8)
    buyable = (ub_all == 0) & np.isfinite(y_all)

    tr_buy = tr_mask & buyable
    va_buy = va_mask & buyable

    min_cols = list(min_df.columns)
    X_min_tr = min_df.to_numpy(dtype=np.float32, copy=False)[tr_mask]
    X_min_tr_clean = np.where(np.isfinite(X_min_tr), X_min_tr, np.nan)
    dts_tr_all = dts[tr_mask].to_numpy()

    # Step 1: Coverage >= min_coverage and median daily std >= min_std (Train only)
    cov = np.isfinite(X_min_tr_clean).mean(axis=0)
    med_std = compute_median_daily_std(
        X_min_tr_clean, dts_tr_all, min_stocks=min(50, max(10, min_ic_stocks // 4))
    )
    pass_step1 = (cov >= min_coverage) & np.isfinite(med_std) & (med_std >= min_std)
    step1_cols = [c for c, ok in zip(min_cols, pass_step1) if ok]
    step1_idx = [i for i, ok in enumerate(pass_step1) if ok]

    # Step 2: Single-factor buyable Rank IC direction gate (Train vs Valid)
    X_min_full = min_df.to_numpy(dtype=np.float32, copy=False)
    ic_tr_s1 = fast_matrix_daily_spearman_ic(
        X_min_full[tr_buy][:, step1_idx], y_all[tr_buy], dts[tr_buy].to_numpy(),
        min_n=min_ic_stocks, min_days=min_ic_days,
    )
    ic_va_s1 = fast_matrix_daily_spearman_ic(
        X_min_full[va_buy][:, step1_idx], y_all[va_buy], dts[va_buy].to_numpy(),
        min_n=min_ic_stocks, min_days=min_ic_days,
    )

    step2_cols = []
    step2_records = {}
    for c, itr, iva in zip(step1_cols, ic_tr_s1, ic_va_s1):
        rev_drop = (
            np.isfinite(itr)
            and np.isfinite(iva)
            and (np.sign(itr) != np.sign(iva))
            and (abs(iva) >= ic_rev_thresh)
        )
        step2_records[c] = {
            "coverage_tr": round(float(cov[min_cols.index(c)]), 4),
            "ic_train": None if not np.isfinite(itr) else round(float(itr), 5),
            "ic_valid": None if not np.isfinite(iva) else round(float(iva), 5),
            "dropped_ic_rev": bool(rev_drop),
        }
        if not rev_drop:
            step2_cols.append(c)

    # Step 3: 3-seed LightGBM pre-train on Base52 + Step2 Minute cols (1/3 sampled Train days, full Valid early-stop)
    tr_buy_dts = pd.Index(sorted(dts[tr_buy].unique()))
    tr_sub_dts = set(tr_buy_dts[::3]) if len(tr_buy_dts) >= 30 else set(tr_buy_dts)
    tr_pre_mask = tr_buy & dts.isin(tr_sub_dts)

    pre_cols = list(base_df.columns) + step2_cols
    X_tr_pre = np.column_stack([
        base_df.to_numpy(dtype=np.float32, copy=False)[tr_pre_mask],
        min_df[step2_cols].to_numpy(dtype=np.float32, copy=False)[tr_pre_mask],
    ])
    X_va_pre = np.column_stack([
        base_df.to_numpy(dtype=np.float32, copy=False)[va_buy],
        min_df[step2_cols].to_numpy(dtype=np.float32, copy=False)[va_buy],
    ])
    X_tr_pre[~np.isfinite(X_tr_pre)] = np.nan
    X_va_pre[~np.isfinite(X_va_pre)] = np.nan

    tr_med = np.nanmedian(X_tr_pre, axis=0).astype(np.float32)
    tr_med = np.where(np.isfinite(tr_med), tr_med, 0.0)
    for mat in (X_tr_pre, X_va_pre):
        np_nan = np.isnan(mat)
        if np_nan.any():
            mat[np_nan] = np.take(tr_med, np.where(np_nan)[1])

    def _cs_zscore(vals: np.ndarray, dates_idx: pd.Index) -> np.ndarray:
        s = pd.Series(vals, index=dates_idx)
        return ((s - s.groupby(level=0).transform("mean")) / (s.groupby(level=0).transform("std") + 1e-12)).to_numpy(
            dtype=np.float32
        )

    y_tr_z = _cs_zscore(y_all[tr_pre_mask], dts[tr_pre_mask])
    y_va_z = _cs_zscore(y_all[va_buy], dts[va_buy])

    dtrain = lgb.Dataset(X_tr_pre, label=y_tr_z, feature_name=pre_cols, free_raw_data=False)
    dvalid = lgb.Dataset(X_va_pre, label=y_va_z, reference=dtrain, feature_name=pre_cols, free_raw_data=False)

    gain_accum = np.zeros(len(pre_cols), dtype=np.float64)
    best_iters = []
    for sd in pretrain_seeds:
        params = {
            "objective": "regression",
            "metric": "l2",
            "learning_rate": 0.1,
            "max_depth": 8,
            "num_leaves": 210,
            "colsample_bytree": 0.8879,
            "subsample": 0.8789,
            "subsample_freq": 1,
            "lambda_l1": 205.6999,
            "lambda_l2": 580.9768,
            "num_threads": threads,
            "verbosity": -1,
            "seed": sd,
            "feature_fraction_seed": sd,
            "bagging_seed": sd,
        }
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=300,
            valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_iters.append(int(booster.best_iteration))
        g = booster.feature_importance(importance_type="gain").astype(np.float64)
        gain_accum += g / (g.sum() + 1e-12) / len(pretrain_seeds)

    del dtrain, dvalid, X_tr_pre, X_va_pre
    gc.collect()

    n_base = len(base_df.columns)
    min_gains = {c: float(gain_accum[n_base + i]) for i, c in enumerate(step2_cols)}
    ranked_step2 = sorted(step2_cols, key=lambda c: (-min_gains[c], c))

    # Step 4: Greedy orthogonal de-duplication (|mean 60-day CS Spearman corr| < corr_thresh on Train)
    X_s2_tr = min_df[ranked_step2].to_numpy(dtype=np.float32, copy=False)[tr_mask]
    mean_corr = compute_mean_cs_spearman_corr(
        X_s2_tr,
        dts_tr_all,
        n_sample_days=60,
        min_stocks=min_corr_stocks,
        min_periods=max(10, min_corr_stocks // 2),
    )
    corr_df = pd.DataFrame(mean_corr, index=ranked_step2, columns=ranked_step2)

    selected: list[str] = []
    selected_idx: list[int] = []
    skipped_corr: list[dict] = []
    for pos, c in enumerate(ranked_step2):
        if len(selected) >= k_select:
            break
        if selected_idx:
            corrs_with_sel = np.abs(mean_corr[pos, selected_idx])
            max_c = float(np.nanmax(corrs_with_sel)) if np.isfinite(corrs_with_sel).any() else 0.0
            if max_c >= corr_thresh:
                blocker = selected[int(np.nanargmax(corrs_with_sel))]
                skipped_corr.append({
                    "factor": c,
                    "gain_pct": round(min_gains[c] * 100.0, 4),
                    "max_abs_corr": round(max_c, 4),
                    "blocked_by": blocker,
                })
                continue
        selected.append(c)
        selected_idx.append(pos)

    sel_sha = hashlib.sha256(",".join(selected).encode()).hexdigest()[:16]
    sel_details = [
        {
            "rank": r + 1,
            "factor": c,
            "gain_share_pct": round(min_gains[c] * 100.0, 4),
            **step2_records[c],
        }
        for r, c in enumerate(selected)
    ]
    meta = {
        "n_candidates_raw": len(min_cols),
        "n_pass_step1_cov_std": len(step1_cols),
        "n_pass_step2_ic_gate": len(step2_cols),
        "n_selected": len(selected),
        "pretrain_best_iters": best_iters,
        "pretrain_train_rows": int(tr_pre_mask.sum()),
        "pretrain_valid_rows": int(va_buy.sum()),
        "selected_sha256": sel_sha,
        "selected_factors": selected,
        "selected_details": sel_details,
        "skipped_by_corr_top15": skipped_corr[:15],
    }
    return selected, meta, corr_df
