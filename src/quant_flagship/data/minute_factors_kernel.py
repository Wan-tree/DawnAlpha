"""Build the 108 v2 daily minute-level price-volume factors (supports 15:00 and 14:45 cutoffs)."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import re
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import special, stats

from .minute_factors_spec import FACTOR_SPECS, FEATURES_V2, PRIMITIVE_COLUMNS, export_catalog

warnings.filterwarnings("ignore", category=RuntimeWarning)

SLOTS_FULL = ["09:30:00"] + [
    f"{m // 60:02d}:{m % 60:02d}:00"
    for m in (*range(571, 691), *range(781, 901))
]
READ_COLUMNS = ["code", "trade_time", "open", "high", "low", "close", "vol", "amount", "pre_close"]


def atomic_parquet(frame: pd.DataFrame, path: Path):
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def read_daily(raw: Path) -> pd.DataFrame:
    columns = ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "vol", "amount", "adj_factor"]
    paths = sorted(
        p for p in (raw / "stock_daily").glob("stock_daily_[0-9]*.parquet")
        if not p.name.startswith("._")
    )
    daily = pd.concat((pd.read_parquet(path, columns=columns) for path in paths), ignore_index=True)
    daily = daily[daily.ts_code.str.fullmatch(r"[0-9]{6}\.(?:SH|SZ)")]
    daily["instrument"] = daily.ts_code.str[-2:] + daily.ts_code.str[:6]
    daily["datetime"] = pd.to_datetime(daily.pop("trade_date"))
    known_days = sorted(daily.datetime.unique())
    daily.attrs["smart_money_first_full_day"] = str(pd.Timestamp(known_days[9])) if len(known_days) >= 10 else None
    return daily.drop(columns="ts_code")


read_daily_cn_hs = read_daily


def safe_ratio(num, den, mask=None):
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-15)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    out_shape = np.broadcast_shapes(num.shape, den.shape, valid.shape)
    return np.divide(num, den, out=np.full(out_shape, np.nan, dtype=np.float64), where=valid)


def row_corr(x, y, valid_mask, min_pairs=60):
    good = valid_mask & np.isfinite(x) & np.isfinite(y)
    cnt = good.sum(axis=1)
    div = np.maximum(cnt, 1)
    ax = np.where(good, x, 0.0)
    ay = np.where(good, y, 0.0)
    ax = np.where(good, ax - (ax.sum(axis=1) / div)[:, None], 0.0)
    ay = np.where(good, ay - (ay.sum(axis=1) / div)[:, None], 0.0)
    den = np.sqrt((ax * ax).sum(axis=1) * (ay * ay).sum(axis=1))
    return safe_ratio((ax * ay).sum(axis=1), den, (cnt >= min_pairs) & (den > 1e-15))


def row_cov(x, y, valid_mask, min_pairs=10):
    good = valid_mask & np.isfinite(x) & np.isfinite(y)
    cnt = good.sum(axis=1)
    div = np.maximum(cnt, 1)
    ax = np.where(good, x, 0.0)
    ay = np.where(good, y, 0.0)
    ax = np.where(good, ax - (ax.sum(axis=1) / div)[:, None], 0.0)
    ay = np.where(good, ay - (ay.sum(axis=1) / div)[:, None], 0.0)
    return safe_ratio((ax * ay).sum(axis=1), cnt - 1.0, cnt >= min_pairs)


def row_moments(x, valid_mask, min_n=20):
    """Return sample mean, sample std, sample skewness, and Pearson (non-excess) kurtosis."""
    good = valid_mask & np.isfinite(x)
    n = good.sum(axis=1).astype(np.float64)
    div = np.maximum(n, 1.0)
    xc = np.where(good, x, 0.0)
    mean = xc.sum(axis=1) / div
    d = np.where(good, x - mean[:, None], 0.0)
    m2 = (d * d).sum(axis=1) / div
    m3 = (d * d * d).sum(axis=1) / div
    m4 = (d * d * d * d).sum(axis=1) / div
    std = np.sqrt(np.maximum((d * d).sum(axis=1) / np.maximum(n - 1.0, 1.0), 0.0))
    ok = (n >= min_n) & (m2 > 1e-24)
    g1 = safe_ratio(m3, np.power(np.maximum(m2, 1e-30), 1.5), ok)
    skew = g1 * safe_ratio(np.sqrt(n * (n - 1.0)), n - 2.0, ok & (n > 2))
    kurt_pearson = safe_ratio(m4, m2 * m2, ok)
    mean = np.where(n >= min_n, mean, np.nan)
    std = np.where(n >= min_n, std, np.nan)
    return mean, std, skew, kurt_pearson


def cross_ols_residual(y, controls, active_mask, min_obs=100):
    good = active_mask & np.isfinite(y)
    for c in controls:
        good &= np.isfinite(c)
    res = np.full(len(y), np.nan, dtype=np.float64)
    if good.sum() < min_obs:
        return res
    X = np.column_stack([np.ones(good.sum(), dtype=np.float64), *(c[good] for c in controls)])
    coef, *_ = np.linalg.lstsq(X, y[good], rcond=None)
    res[good] = y[good] - X @ coef
    return res


def compute_single_day_worker(job):
    """Read one 1m parquet file and compute all single-day primitives + compact arrays for cross-day state."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    path, cutoff, daily_pre_map = job[:3]
    t_end = 240 if cutoff == "15:00" else 225
    slots_list = SLOTS_FULL[: t_end + 1]
    n_slots = len(slots_list)  # 241 or 226
    m_bars = t_end  # 240 or 225
    m_5m = m_bars // 5  # 48 or 45

    if len(job) == 4:
        from aligned_minute_loader import read_session

        session = read_session(path, daily_pre_map, n_slots=n_slots)
        day, instruments = session.day, session.instruments
        duplicated = (session.duplicates > 0).any(axis=1)
        present = (session.present & (session.duplicates == 0)).sum(axis=1)
        O, H, L, C, V, A, PC_grid = (session.grids.pop(c) for c in
                                     ["open", "high", "low", "close", "vol", "amount", "pre_close"])
        del session
    else:
        day, instruments, duplicated, present, grids = read_legacy_grids(path, slots_list)
        O, H, L, C, V, A, PC_grid = grids
        del grids
    n_stocks = len(instruments)
    if n_stocks == 0:
        frame = pd.DataFrame(columns=[
            "datetime", "instrument", "minute_close", "minute_volume", "minute_amount",
            "minute_pre_close", "bars", "duplicate", "pv_pairs", *PRIMITIVE_COLUMNS,
        ])
        empty = np.empty((0, m_bars), dtype=np.float32)
        return frame, (day, instruments, empty, empty, empty, empty, np.empty(0, dtype=bool))

    return compute_primitives(
        day, instruments, duplicated, present, O, H, L, C, V, A, PC_grid,
        daily_pre_map, t_end, n_slots, m_bars, m_5m,
    )


def read_legacy_grids(path, slots_list):
    n_slots = len(slots_list)
    table = pq.read_table(path, columns=READ_COLUMNS, use_threads=False)
    codes = pc.dictionary_encode(table["code"].combine_chunks())
    raw_code_names = codes.dictionary.to_pylist()
    times = pc.dictionary_encode(table["trade_time"].combine_chunks())
    slot_map = {t: i for i, t in enumerate(slots_list)}
    day = pd.Timestamp(path.stem)
    prefix = day.strftime("%Y-%m-%d ")
    time_slots = np.array(
        [slot_map.get(s[11:], -1) if s.startswith(prefix) else -1 for s in times.dictionary.to_pylist()],
        dtype=np.int32,
    )

    is_hs = np.array(
        [bool(re.fullmatch(r"[0-9]{6}\.(?:SH|SZ)", c)) and c != "300114.SZ" for c in raw_code_names],
        dtype=bool,
    )
    valid_code_ids = np.flatnonzero(is_hs)
    remap = np.full(len(raw_code_names), -1, dtype=np.int32)
    remap[valid_code_ids] = np.arange(len(valid_code_ids), dtype=np.int32)

    raw_rows = remap[np.asarray(codes.indices)]
    minutes = time_slots[np.asarray(times.indices)]
    selected = (raw_rows >= 0) & (minutes >= 0)
    rows = raw_rows[selected]
    del raw_rows
    minutes = minutes[selected]

    n_stocks = len(valid_code_ids)
    instruments = np.array([raw_code_names[i][-2:] + raw_code_names[i][:6] for i in valid_code_ids])
    shape = (n_stocks, n_slots)
    positions = rows * n_slots + minutes
    counts = np.bincount(positions, minlength=n_stocks * n_slots).reshape(shape)
    del positions
    duplicated = (counts > 1).any(axis=1)
    present = (counts == 1).sum(axis=1)
    del counts

    def grid(col):
        arr = np.full(shape, np.nan, dtype=np.float64)
        vals = table[col].to_numpy()[selected].astype(np.float64, copy=False)
        arr[rows, minutes] = vals
        return arr

    grids = tuple(grid(col) for col in ["open", "high", "low", "close", "vol", "amount", "pre_close"])
    return day, instruments, duplicated, present, grids


def compute_primitives(day, instruments, duplicated, present, O, H, L, C, V, A, PC_grid,
                       daily_pre_map, t_end, n_slots, m_bars, m_5m):
    n_stocks = len(instruments)
    # Sanitize invalid non-positive prices or negative volume/amount per data audit report
    bad_px = ~(np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C)
               & (O > 0) & (H > 0) & (L > 0) & (C > 0))
    O[bad_px] = np.nan
    H[bad_px] = np.nan
    L[bad_px] = np.nan
    C[bad_px] = np.nan
    del bad_px

    vol_ok = np.isfinite(V) & (V >= 0)
    amt_ok = np.isfinite(A) & (A >= 0)
    V[~vol_ok] = np.nan
    A[~amt_ok] = np.nan
    del amt_ok

    total_vol = np.nansum(V, axis=1)
    total_amt = np.nansum(A, axis=1)
    min_bars_req = 120 if t_end == 240 else 110
    valid_intraday = np.isfinite(C[:, 1:]).sum(axis=1)
    active = (total_vol > 0) & (~duplicated) & (valid_intraday >= min_bars_req)
    complete = active & (present == n_slots) & vol_ok.all(axis=1) & np.isfinite(C).all(axis=1)

    # Pre-close: prefer stock_daily pre_close, fallback to slot-0 pre_close from 1m_price (covers 2019 warmup)
    pre_close = PC_grid[:, 0].copy()
    del PC_grid
    if daily_pre_map:
        mapped_pc = np.array([daily_pre_map.get(inst, np.nan) for inst in instruments], dtype=np.float64)
        has_daily_pc = np.isfinite(mapped_pc) & (mapped_pc > 0)
        pre_close = np.where(has_daily_pc, mapped_pc, pre_close)
    pre_close = np.where(np.isfinite(pre_close) & (pre_close > 0), pre_close, np.nan)

    # Board-adaptive price limit (20% for STAR SH68* and ChiNext SZ30* from 2020-08-24, 10% otherwise)
    is_20pct = np.array(
        [inst.startswith("SH68") or (inst.startswith("SZ30") and day >= pd.Timestamp("2020-08-24"))
         for inst in instruments],
        dtype=bool,
    )
    limit_pct = np.where(is_20pct, 0.20, 0.10)

    # --- V1 Exact Anchors (V01, V02, V03) ---
    good_pv = np.isfinite(C[:, 1:]) & (C[:, 1:] > 0) & (V[:, 1:] > 0) & vol_ok[:, 1:]
    del vol_ok
    pv_pairs = good_pv.sum(axis=1)
    min_pv = 120 if t_end == 240 else 110
    p_neg_corr = -row_corr(C[:, 1:], V[:, 1:], good_pv & active[:, None], min_pairs=min_pv)
    del good_pv
    p_pv_corr_pos = -p_neg_corr

    morning_idx = np.arange(5, 121, 5)
    afternoon_idx = np.arange(125, t_end + 1, 5)
    morning_px = np.column_stack((C[:, 0], C[:, morning_idx]))
    afternoon_px = np.column_stack((O[:, 121], C[:, afternoon_idx]))
    ret5_log = np.concatenate((np.diff(np.log(morning_px), axis=1), np.diff(np.log(afternoon_px), axis=1)), axis=1)
    five_min_vol = V[:, 1:].reshape(n_stocks, m_5m, 5).sum(axis=2)
    five_min_amt = A[:, 1:].reshape(n_stocks, m_5m, 5).sum(axis=2)
    rv5 = (ret5_log ** 2).sum(axis=1)
    ok_5m = (
        complete & np.isfinite(ret5_log).all(axis=1) & (rv5 > 1e-20)
        & (five_min_vol > 0).all(axis=1) & (V[:, 0] > 0) & (V[:, 121] > 0)
    )
    p_neg_rsj = safe_ratio(-(np.sign(ret5_log) * (ret5_log ** 2)).sum(axis=1), rv5, ok_5m)
    p_vol_1030_1100 = safe_ratio(np.nansum(V[:, 61:91], axis=1), total_vol, complete)

    # --- 1-Minute Intraday Returns (slots 1..t_end, length m_bars) ---
    p0 = np.where(np.isfinite(C[:, 0]) & (C[:, 0] > 0), C[:, 0], O[:, 1])
    prev_c_full = np.column_stack([p0, C[:, 1:t_end]])
    ret_1m = safe_ratio(C[:, 1:] - prev_c_full, prev_c_full, active[:, None])
    # Non-lunch-crossing 1m return at slot 121 (index 120 in 1..t_end)
    prev_c_nolunch = prev_c_full.copy()
    has_pm_open = np.isfinite(O[:, 121]) & (O[:, 121] > 0)
    prev_c_nolunch[:, 120] = np.where(has_pm_open, O[:, 121], prev_c_full[:, 120])
    del prev_c_full
    ret_nl = safe_ratio(C[:, 1:] - prev_c_nolunch, prev_c_nolunch, active[:, None])
    log_ret_nl = np.where(np.isfinite(ret_nl) & (ret_nl > -0.99), np.log1p(ret_nl), np.nan)
    abs_log_ret = np.abs(log_ret_nl)
    del log_ret_nl
    dC_nl = C[:, 1:] - prev_c_nolunch
    del prev_c_nolunch

    Ci = C[:, 1:]
    Oi = O[:, 1:]
    del O
    Hi = H[:, 1:]
    del H
    Li = L[:, 1:]
    del L
    Vi = V[:, 1:]
    Ai = A[:, 1:]
    del A
    pos_trade = active[:, None] & np.isfinite(Vi) & (Vi > 0) & np.isfinite(Ai) & (Ai > 0) & np.isfinite(Ci)
    vol_intra_sum = np.nansum(Vi, axis=1)
    amt_intra_sum = np.nansum(Ai, axis=1)

    # --- A01: Dimensionless Shortest-Path Illiquidity ---
    short_path_pct = safe_ratio(2.0 * (Hi - Li) - np.abs(Ci - Oi), Ci, pos_trade)
    illiq_bar = safe_ratio(short_path_pct, Ai, pos_trade) * 1e8
    del short_path_pct
    p_illiq_shortcut = np.where(active & (pos_trade.sum(axis=1) >= 60), np.nansum(illiq_bar, axis=1), np.nan)
    del illiq_bar

    # --- A02, A03: Consistent Trade / Buy ---
    consist_mask = active[:, None] & np.isfinite(Ci) & (np.abs(Ci - Oi) <= 0.5 * (Hi - Li))
    p_consist_vol = safe_ratio(np.nansum(np.where(consist_mask, Vi, 0.0), axis=1), vol_intra_sum, active & (vol_intra_sum > 0))
    p_consist_buy = safe_ratio(np.nansum(np.where(consist_mask & (dC_nl > 0), Vi, 0.0), axis=1), vol_intra_sum, active & (vol_intra_sum > 0))
    del consist_mask

    # --- A04, A05, A06 & C21..C27: Lead-Lag & Signed PV Correlations ---
    # Same-half-day adjacent pairs: indices [1..119] and [121..m_bars-1]
    curr_idx = np.array([*range(1, 120), *range(121, m_bars)], dtype=np.int32)
    prev_idx = curr_idx - 1

    p_corr_absret_amt = row_corr(abs_log_ret, Ai, pos_trade, min_pairs=80)
    pair_ok = active[:, None] & (Vi[:, curr_idx] > 0) & (Vi[:, prev_idx] > 0) & (Ai[:, curr_idx] > 0) & (Ai[:, prev_idx] > 0)
    p_corr_absret_lagamt = row_corr(abs_log_ret[:, curr_idx], Ai[:, prev_idx], pair_ok, min_pairs=60)
    p_corr_lagabsret_amt = row_corr(abs_log_ret[:, prev_idx], Ai[:, curr_idx], pair_ok, min_pairs=60)

    p_corr_prv = row_corr(ret_nl, Vi, pos_trade, min_pairs=80)
    vol_chg = safe_ratio(Vi[:, curr_idx] - Vi[:, prev_idx], Vi[:, prev_idx], pair_ok)
    p_corr_prvr = row_corr(ret_nl[:, curr_idx], vol_chg, pair_ok, min_pairs=60)
    p_corr_pvd = row_corr(Ci[:, curr_idx], Vi[:, prev_idx], pair_ok, min_pairs=60)
    p_corr_pvl = row_corr(Ci[:, prev_idx], Vi[:, curr_idx], pair_ok, min_pairs=60)
    p_corr_pvr = row_corr(Ci[:, curr_idx], vol_chg, pair_ok, min_pairs=60)
    del pair_ok, vol_chg

    # --- C50: Minute Amount Autocorrelation (AC1) ---
    amt_pair_ok = active[:, None] & np.isfinite(Ai[:, curr_idx]) & np.isfinite(Ai[:, prev_idx])
    p_amt_ac1 = row_corr(Ai[:, curr_idx], Ai[:, prev_idx], amt_pair_ok, min_pairs=80)
    del amt_pair_ok

    # --- A09: Volume Tide Price Velocity ---
    vi_zero = np.where(np.isfinite(Vi), Vi, 0.0)
    cs_v = np.concatenate([np.zeros((n_stocks, 1)), np.cumsum(vi_zero, axis=1)], axis=1)
    del vi_zero
    nv9 = cs_v[:, 9:] - cs_v[:, :-9]  # length m_bars - 8, centered at t = 4..m_bars-5
    len_nv = nv9.shape[1]
    peak_idx = np.argmax(nv9, axis=1)
    grid_nv = np.arange(len_nv)[None, :]
    nv_pre = np.where(grid_nv < peak_idx[:, None], nv9, np.inf)
    nv_post = np.where(grid_nv > peak_idx[:, None], nv9, np.inf)
    del nv9
    m_idx = np.argmin(nv_pre, axis=1)
    del nv_pre
    n_idx = np.argmin(nv_post, axis=1)
    del nv_post
    tide_ok = active & (peak_idx >= 1) & (peak_idx <= len_nv - 2) & (n_idx > m_idx)
    c_rise = Ci[np.arange(n_stocks), m_idx + 4]
    c_fall = Ci[np.arange(n_stocks), n_idx + 4]
    p_vol_tide_rate = safe_ratio(safe_ratio(c_fall - c_rise, c_rise, tide_ok), (n_idx - m_idx).astype(np.float64), tide_ok)

    # --- A10: Isolated Volume Peak Count ---
    v_mean, v_std, _, _ = row_moments(Vi, active[:, None], min_n=60)
    is_peak = active[:, None] & np.isfinite(Vi) & (Vi > (v_mean + v_std)[:, None])
    # Count isolated clusters (first peak or gap > 1 bar from previous peak)
    prev_peak = np.concatenate([np.zeros((n_stocks, 1), dtype=bool), is_peak[:, :-1]], axis=1)
    has_any_peak = is_peak.any(axis=1)
    # Subtract 1 if matching DolphinDB deltasTime > 60s strictly, or keep cluster count (monotone shift by 1 on active stocks)
    cluster_cnt = (is_peak & (~prev_peak)).sum(axis=1).astype(np.float64)
    del prev_peak
    p_vol_peak_cnt = np.where(active & np.isfinite(v_std), np.maximum(cluster_cnt - has_any_peak.astype(np.float64), 0.0), np.nan)

    # --- A11 & B07: Up/Down Time Gravity Deviation & Enhanced TGD ---
    t_seq = np.arange(1, m_bars + 1, dtype=np.float64)[None, :]
    up_w = np.where(active[:, None] & np.isfinite(ret_1m) & (ret_1m > 0), ret_1m, 0.0)
    dn_w = np.where(active[:, None] & np.isfinite(ret_1m) & (ret_1m < 0), -ret_1m, 0.0)
    up_cnt = (up_w > 0).sum(axis=1)
    dn_cnt = (dn_w > 0).sum(axis=1)
    gu = safe_ratio((up_w * t_seq).sum(axis=1), up_w.sum(axis=1), active & (up_cnt >= 5))
    gd = safe_ratio((dn_w * t_seq).sum(axis=1), dn_w.sum(axis=1), active & (dn_cnt >= 5))
    both_ud = active & np.isfinite(gu) & np.isfinite(gd)
    p_fall_center_dev = cross_ols_residual(gd, [gu], both_ud, min_obs=100)

    mean_ru = safe_ratio(up_w.sum(axis=1), up_cnt.astype(np.float64), both_ud)
    del up_w
    mean_rd = -safe_ratio(dn_w.sum(axis=1), dn_cnt.astype(np.float64), both_ud)
    del dn_w
    r_seg1 = safe_ratio(C[:, 30] - p0, p0, active)
    r_seg2 = safe_ratio(C[:, 60] - C[:, 30], C[:, 30], active)
    r_overnight = safe_ratio(p0 - pre_close, pre_close, active)
    eps_u = cross_ols_residual(gu, [mean_ru, r_seg1, r_seg2, r_overnight], both_ud, min_obs=100)
    eps_d = cross_ols_residual(gd, [mean_rd, r_seg1, r_seg2, r_overnight], both_ud, min_obs=100)
    p_ky_tgd = cross_ols_residual(eps_d, [eps_u], both_ud, min_obs=100)

    # --- A12 & A13: Amount Entropy & Single Volume-Price Entropy ---
    pa_prop = safe_ratio(Ai, amt_intra_sum[:, None], active[:, None] & (Ai > 0))
    p_amt_entropy = np.where(
        active & (amt_intra_sum > 0),
        np.nansum(np.where(pa_prop > 0, -pa_prop * np.log(pa_prop), 0.0), axis=1),
        np.nan,
    )
    del pa_prop
    c_sum = np.nansum(np.where(active[:, None], Ci, 0.0), axis=1)
    q_prop = safe_ratio(Vi, vol_intra_sum[:, None], active[:, None] & (Vi > 0)) * safe_ratio(Ci, c_sum[:, None], active[:, None] & (Ci > 0))
    p_single_amt_entropy = np.where(
        active & (vol_intra_sum > 0) & (c_sum > 0),
        np.nansum(np.where(q_prop > 0, -q_prop * np.log(q_prop), 0.0), axis=1),
        np.nan,
    )
    del q_prop

    # --- A14: Persistent Abnormal Trading Volume (PATV) ---
    mavg10_v = (cs_v[:, 10:] - cs_v[:, :-10]) / 10.0  # shape (N, m_bars - 9)
    del cs_v
    atv = safe_ratio(Vi[:, 9:], mavg10_v, active[:, None] & (mavg10_v > 0))
    del mavg10_v
    valid_atv_col = np.isfinite(atv).sum(axis=0)
    atv_ranks = stats.rankdata(atv, axis=0, nan_policy="omit")
    pct_atv = np.where(np.isfinite(atv) & (valid_atv_col[None, :] >= 50), atv_ranks / np.maximum(valid_atv_col[None, :], 1), np.nan)
    del atv, atv_ranks
    patv_m, patv_s, _, patv_k = row_moments(pct_atv, active[:, None], min_n=60)
    del pct_atv
    p_patv = safe_ratio(patv_m, patv_s, active & (patv_s > 1e-12)) + patv_k

    # --- A15, A16, B20: Volume Surge Flash Return, Flash Volatility, Equal Treatment ---
    dV = np.diff(Vi, axis=1)  # length m_bars - 1, aligned with ret_nl[:, 1:]
    dv_m, dv_s, _, _ = row_moments(dV, active[:, None], min_n=60)
    ret_after_1 = ret_nl[:, 1:]
    surge_mask = active[:, None] & np.isfinite(dV) & (dV > (dv_m + dv_s)[:, None]) & np.isfinite(ret_after_1)
    drop_mask = active[:, None] & np.isfinite(dV) & (dV < (dv_m - dv_s)[:, None]) & np.isfinite(ret_after_1)
    p_flash_ret = safe_ratio(
        np.where(surge_mask, ret_after_1, 0.0).sum(axis=1),
        surge_mask.sum(axis=1).astype(np.float64),
        active & (surge_mask.sum(axis=1) >= 1),
    )

    # Forward 5-bar [t, t+4] std of ret_after_1 (strictly bounded within <= t_end)
    win5_ret = np.lib.stride_tricks.sliding_window_view(ret_after_1, 5, axis=1)  # (N, m_bars - 5, 5)
    fwd5_ok = np.isfinite(win5_ret).all(axis=-1)
    fwd5_std = np.where(fwd5_ok, np.std(np.where(fwd5_ok[..., None], win5_ret, 0.0), axis=-1, ddof=1), np.nan)
    del fwd5_ok, win5_ret
    n_fwd = fwd5_std.shape[1]
    surge_f = surge_mask[:, :n_fwd] & np.isfinite(fwd5_std)
    del surge_mask
    drop_f = drop_mask[:, :n_fwd] & np.isfinite(fwd5_std)
    del drop_mask
    flash_vol_up = safe_ratio(np.where(surge_f, fwd5_std, 0.0).sum(axis=1), surge_f.sum(axis=1).astype(np.float64), active & (surge_f.sum(axis=1) >= 1))
    del surge_f
    flash_vol_dn = safe_ratio(np.where(drop_f, fwd5_std, 0.0).sum(axis=1), drop_f.sum(axis=1).astype(np.float64), active & (drop_f.sum(axis=1) >= 1))
    del drop_f, fwd5_std
    p_flash_vol = flash_vol_up
    r_intraday = safe_ratio(C[:, -1] - p0, p0, active)
    p_equal_treat_vol = np.abs(flash_vol_up - flash_vol_dn) * r_intraday

    # --- A17 & A18: Noon Canopy & Dawn Fog (Batch 6-Lag Incremental Volume OLS) ---
    p_noon_canopy = np.full(n_stocks, np.nan, dtype=np.float64)
    p_dawn_fog = np.full(n_stocks, np.nan, dtype=np.float64)
    ols_ok = active & np.isfinite(dV).all(axis=1) & np.isfinite(ret_after_1).all(axis=1) & (dv_s > 1e-12)
    ols_ids = np.flatnonzero(ols_ok)
    if len(ols_ids) >= 50:
        dv_norm = dV[ols_ids] / dv_s[ols_ids, None]
        y_ols = ret_after_1[ols_ids, 5:]  # length m_bars - 6 (234 for 15:00)
        n_obs = y_ols.shape[1]
        X_ols = np.stack(
            [
                np.ones_like(y_ols),
                dv_norm[:, 5:],
                dv_norm[:, 4:-1],
                dv_norm[:, 3:-2],
                dv_norm[:, 2:-3],
                dv_norm[:, 1:-4],
                dv_norm[:, :-5],
            ],
            axis=-1,
        )  # (N_ok, n_obs, 7)
        XtX = np.einsum("nki,nkj->nij", X_ols, X_ols)
        Xty = np.einsum("nki,nk->ni", X_ols, y_ols)
        # Small diagonal jitter guard for singular limit-locked stocks
        reg_eye = np.eye(7, dtype=np.float64)[None, :, :] * 1e-12
        try:
            inv_XtX = np.linalg.inv(XtX + reg_eye)
            beta = np.einsum("nij,nj->ni", inv_XtX, Xty)
            yhat = np.einsum("nki,ni->nk", X_ols, beta)
            ssr = ((y_ols - yhat) ** 2).sum(axis=1)
            sst = ((y_ols - y_ols.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
            df_res = n_obs - 7.0
            mse = ssr / df_res
            valid_fit = (sst > 1e-20) & (mse > 1e-24)
            f_stat = np.where(valid_fit, ((np.maximum(sst - ssr, 0.0)) / 6.0) / np.maximum(mse, 1e-30), np.nan)
            diag_inv = np.diagonal(inv_XtX, axis1=1, axis2=2)
            se_b = np.sqrt(np.maximum(diag_inv * mse[:, None], 1e-30))
            t_stats = np.where(valid_fit[:, None], beta / se_b, np.nan)
            f_mean = np.nanmean(f_stat)
            p_noon_canopy[ols_ids] = np.where(
                valid_fit & np.isfinite(f_mean),
                np.abs(t_stats[:, 0]) * np.where(f_stat > f_mean, 1.0, -1.0),
                np.nan,
            )
            p_dawn_fog[ols_ids] = np.where(valid_fit, np.std(t_stats[:, 2:7], axis=1, ddof=1), np.nan)
        except np.linalg.LinAlgError:
            pass
    del dV, ret_after_1

    # --- A19 & A20: Better Volatility Resilience & Peak Climbing Covariance ---
    wO = np.lib.stride_tricks.sliding_window_view(Oi, 5, axis=1)
    del Oi
    wH = np.lib.stride_tricks.sliding_window_view(Hi, 5, axis=1)
    wL = np.lib.stride_tricks.sliding_window_view(Li, 5, axis=1)
    wC = np.lib.stride_tricks.sliding_window_view(Ci, 5, axis=1)
    w20 = np.concatenate([wO, wH, wL, wC], axis=-1)  # (N, m_bars - 4, 20)
    del wC, wH, wL, wO
    w20_ok = np.isfinite(w20).all(axis=-1)
    w20_safe = np.where(w20_ok[..., None], w20, 0.0)
    del w20
    bv_mean = w20_safe.mean(axis=-1)
    bv_std = w20_safe.std(axis=-1, ddof=1)
    del w20_safe
    bv = np.where(w20_ok & (bv_mean > 0), (bv_std / np.maximum(bv_mean, 1e-12)) ** 2, np.nan)
    del bv_mean, bv_std, w20_ok
    ret_bv = ret_nl[:, 4:]
    bv_valid = active[:, None] & np.isfinite(bv) & (bv > 1e-12) & np.isfinite(ret_bv)
    rv_ratio = safe_ratio(ret_bv, bv, bv_valid)
    del ret_bv
    p_resilience_cov = row_cov(rv_ratio, bv, bv_valid, min_pairs=30)
    bv_m, bv_s, _, _ = row_moments(bv, bv_valid, min_n=30)
    high_bv = bv_valid & (bv > (bv_m + bv_s)[:, None])
    del bv_valid
    p_peak_climb_cov = row_cov(rv_ratio, bv, high_bv, min_pairs=5)
    del bv, high_bv, rv_ratio

    # --- A21..A24: Active Buy Proportion Proxies (Student-t, Normal, Naive, Uniform/VWAR) ---
    _, ret_s, ret_skew_1m, ret_kurt_1m = row_moments(ret_nl, active[:, None], min_n=60)
    _, dc_s, _, _ = row_moments(dC_nl, active[:, None], min_n=60)
    act_ok = active[:, None] & np.isfinite(ret_nl) & np.isfinite(Ai) & (Ai >= 0)

    z_ret = safe_ratio(ret_nl, ret_s[:, None], act_ok & (ret_s[:, None] > 1e-12))
    cdf_t_ret = np.where(np.isfinite(z_ret), special.stdtr(240, z_ret), np.nan)
    del z_ret
    p_act_prop_t = safe_ratio(np.nansum(Ai * cdf_t_ret, axis=1), amt_intra_sum, active & (amt_intra_sum > 0) & (ret_s > 1e-12))
    del cdf_t_ret

    z_norm = np.where(act_ok, 1.96 * ret_nl / limit_pct[:, None], np.nan)
    cdf_norm = np.where(np.isfinite(z_norm), special.ndtr(z_norm), np.nan)
    del z_norm
    p_act_prop_norm = safe_ratio(np.nansum(Ai * cdf_norm, axis=1), amt_intra_sum, active & (amt_intra_sum > 0))
    del cdf_norm

    z_dc = safe_ratio(dC_nl, dc_s[:, None], act_ok & (dc_s[:, None] > 1e-12))
    del dC_nl
    cdf_t_dc = np.where(np.isfinite(z_dc), special.stdtr(240, z_dc), np.nan)
    del z_dc
    p_act_prop_naive = safe_ratio(np.nansum(Ai * cdf_t_dc, axis=1), amt_intra_sum, active & (amt_intra_sum > 0) & (dc_s > 1e-12))
    del cdf_t_dc

    w_unif = np.where(act_ok, (ret_nl + limit_pct[:, None]) / (2.0 * limit_pct[:, None]), np.nan)
    del act_ok
    p_act_prop_unif = safe_ratio(np.nansum(Ai * w_unif, axis=1), amt_intra_sum, active & (amt_intra_sum > 0))
    del w_unif

    # --- A25..A28: Volatility-of-Volatility Ambiguity / Fuzziness ---
    w5_r = np.lib.stride_tricks.sliding_window_view(ret_nl, 5, axis=1)  # (N, m_bars - 4, 5)
    w5_ok = np.isfinite(w5_r).all(axis=-1)
    vol5 = np.where(w5_ok, np.std(np.where(w5_ok[..., None], w5_r, 0.0), axis=-1, ddof=1), np.nan)
    del w5_ok, w5_r
    w5_v = np.lib.stride_tricks.sliding_window_view(vol5, 5, axis=1)  # (N, m_bars - 8, 5)
    del vol5
    f_ok = np.isfinite(w5_v).all(axis=-1)
    fuzz = np.where(f_ok, np.std(np.where(f_ok[..., None], w5_v, 0.0), axis=-1, ddof=1), np.nan)
    del f_ok, w5_v
    A_f = Ai[:, 8:]
    V_f = Vi[:, 8:]
    fuzz_valid = active[:, None] & np.isfinite(fuzz) & (fuzz >= 0) & np.isfinite(A_f) & np.isfinite(V_f)
    f_mean, f_std, _, _ = row_moments(fuzz, fuzz_valid, min_n=60)
    fog_mask = fuzz_valid & (fuzz > f_mean[:, None])
    fog_cnt = fog_mask.sum(axis=1).astype(np.float64)
    all_a_mean = safe_ratio( amt_intra_sum, np.isfinite(Ai).sum(axis=1).astype(np.float64), active )
    all_v_mean = safe_ratio( vol_intra_sum, np.isfinite(Vi).sum(axis=1).astype(np.float64), active )
    fog_a_mean = safe_ratio(np.where(fog_mask, A_f, 0.0).sum(axis=1), fog_cnt, active & (fog_cnt >= 5))
    fog_v_mean = safe_ratio(np.where(fog_mask, V_f, 0.0).sum(axis=1), fog_cnt, active & (fog_cnt >= 5))
    del V_f, fog_mask
    p_fuzzy_amt_ratio = safe_ratio(fog_a_mean, all_a_mean, active & (all_a_mean > 0))
    p_fuzzy_vol_ratio = safe_ratio(fog_v_mean, all_v_mean, active & (all_v_mean > 0))
    p_fuzzy_spread = p_fuzzy_amt_ratio - p_fuzzy_vol_ratio
    p_fuzzy_amt_corr = row_corr(fuzz, A_f, fuzz_valid & (f_std[:, None] > 1e-15), min_pairs=60)
    del A_f, fuzz, fuzz_valid

    # --- A29..A31 & C33: Dimensionless VSA Support Zone & Top-10 Price Chip Concentration ---
    p_int = np.where(np.isfinite(Ci) & active[:, None], np.rint(Ci * 100.0), 1e12).astype(np.int64)
    v_clean = np.where(np.isfinite(Vi) & (Vi > 0) & np.isfinite(Ci) & active[:, None], Vi, 0.0)
    ord_p = np.argsort(p_int, axis=1, kind="stable")
    p_sorted = np.take_along_axis(p_int, ord_p, axis=1)
    del p_int
    v_sorted = np.take_along_axis(v_clean, ord_p, axis=1)
    del ord_p, v_clean
    is_new_p = np.ones_like(p_sorted, dtype=bool)
    is_new_p[:, 1:] = p_sorted[:, 1:] != p_sorted[:, :-1]
    is_end_p = np.ones_like(p_sorted, dtype=bool)
    is_end_p[:, :-1] = is_new_p[:, 1:]
    cs_vp = np.cumsum(v_sorted, axis=1)
    del v_sorted
    cs_vp_before = np.concatenate([np.zeros((n_stocks, 1)), cs_vp[:, :-1]], axis=1)
    start_p_idx = np.maximum.accumulate(np.where(is_new_p, np.arange(m_bars)[None, :], 0), axis=1)
    del is_new_p
    grp_vol = np.where(is_end_p & (p_sorted < 10**11), cs_vp - np.take_along_axis(cs_vp_before, start_p_idx, axis=1), 0.0)
    del cs_vp, cs_vp_before, is_end_p, start_p_idx

    top10_p_vol = np.partition(grp_vol, -10, axis=1)[:, -10:].sum(axis=1)
    p_doc_vol10_ratio = safe_ratio(top10_p_vol, vol_intra_sum, active & (vol_intra_sum > 0))

    mode_col = np.argmax(grp_vol, axis=1)
    p_mode = p_sorted[np.arange(n_stocks), mode_col].astype(np.float64) / 100.0
    p_vals = p_sorted.astype(np.float64) / 100.0
    del p_sorted
    dist_vsp = np.where(grp_vol > 0, np.abs(p_vals - p_mode[:, None]), np.inf)
    # Sort ascending by distance to support price, tie-breaking by larger volume first
    vsa_ord = np.lexsort((-grp_vol, dist_vsp), axis=1)
    del dist_vsp
    v_vsa = np.take_along_axis(grp_vol, vsa_ord, axis=1)
    del grp_vol
    p_vsa = np.take_along_axis(p_vals, vsa_ord, axis=1)
    del p_vals, vsa_ord
    cum_vsa = safe_ratio(np.cumsum(v_vsa, axis=1), vol_intra_sum[:, None], active[:, None] & (vol_intra_sum[:, None] > 0))
    hit_50 = np.argmax(cum_vsa >= (0.5 - 1e-12), axis=1)
    del cum_vsa
    in_vsa = (np.arange(m_bars)[None, :] <= hit_50[:, None]) & (v_vsa > 0)
    del v_vsa
    vsa_low = np.min(np.where(in_vsa, p_vsa, np.inf), axis=1)
    vsa_high = np.max(np.where(in_vsa, p_vsa, -np.inf), axis=1)
    del in_vsa, p_vsa
    day_high = np.nanmax(Hi, axis=1)
    day_low = np.nanmin(Li, axis=1)
    day_range = day_high - day_low
    day_close = Ci[:, -1]
    vsa_ok = active & np.isfinite(vsa_low) & (vsa_low < 1e10)
    p_vsa_low2max = safe_ratio(vsa_low - day_low, day_range, vsa_ok & (day_range > 1e-8))
    p_vsa_high2min = safe_ratio(vsa_high - day_low, day_range, vsa_ok & (day_range > 1e-8))
    p_vsa_low2close = safe_ratio(vsa_low - day_close, day_close, vsa_ok & (day_close > 0))

    # --- B03..B06: Kaiyuan Extreme Minute Return, Prev-1m, and Post-20m Return ---
    med_r = np.nanmedian(ret_1m, axis=1, keepdims=True)
    extr_score = np.where(np.isfinite(ret_1m) & active[:, None], np.abs(ret_1m - med_r), -1.0)
    t_star = np.argmax(extr_score, axis=1)
    has_extr = active & (extr_score[np.arange(n_stocks), t_star] >= 0) & (present == n_slots)
    del extr_score
    p_extreme_ret_1 = np.where(has_extr, ret_1m[np.arange(n_stocks), t_star], np.nan)
    prev_t = np.maximum(t_star - 1, 0)
    p_extreme_ret_prev1 = np.where(has_extr & (t_star >= 1), ret_1m[np.arange(n_stocks), prev_t], np.nan)
    post_t = np.minimum(t_star + 20, m_bars - 1)
    c_star = Ci[np.arange(n_stocks), t_star]
    c_post = Ci[np.arange(n_stocks), post_t]
    p_extreme_post20m_ret = safe_ratio(c_post - c_star, c_star, has_extr & (t_star < m_bars - 1) & (c_star > 0))

    # --- B08, B09, B10: Zero Return Ratio, OVP, Ret Seg 7 (14:01-14:30) ---
    valid_r_cnt = np.isfinite(ret_1m).sum(axis=1).astype(np.float64)
    zero_cnt = (np.isfinite(ret_1m) & (np.abs(ret_1m) < 1e-12)).sum(axis=1).astype(np.float64)
    p_zero_ret_ratio = safe_ratio(zero_cnt, valid_r_cnt, complete)
    r_pm = safe_ratio(Ci[:, -1] - C[:, 120], C[:, 120], active)
    p_ovp_diff = r_overnight - r_pm
    p_ret_seg7 = safe_ratio(C[:, 210] - C[:, 180], C[:, 180], active)  # 14:30 vs 14:00 (valid for both 15:00 & 14:45!)

    # --- B11..B16: Trend Strength (Day, AM30, PM30), Auction Share, AM30 Skew, 5m Vol Kurt ---
    abs_dc_all = np.abs(np.diff(np.column_stack([p0, Ci]), axis=1))
    p_trend_str_day = np.where(
        active & np.isfinite(Ci[:, -1]) & np.isfinite(p0),
        np.divide(Ci[:, -1] - p0, np.nansum(abs_dc_all, axis=1),
                  out=np.zeros(n_stocks, dtype=np.float64), where=np.nansum(abs_dc_all, axis=1) > 1e-12),
        np.nan,
    )
    path_am30 = np.nansum(abs_dc_all[:, :30], axis=1)
    p_trend_str_am30 = np.where(
        active & np.isfinite(C[:, 30]) & np.isfinite(p0),
        np.divide(C[:, 30] - p0, path_am30, out=np.zeros(n_stocks, dtype=np.float64), where=path_am30 > 1e-12),
        np.nan,
    )
    path_pm30 = np.nansum(abs_dc_all[:, -30:], axis=1)
    del abs_dc_all
    p_trend_str_pm30 = np.where(
        active & np.isfinite(Ci[:, -1]) & np.isfinite(Ci[:, -31]),
        np.divide(Ci[:, -1] - Ci[:, -31], path_pm30, out=np.zeros(n_stocks, dtype=np.float64), where=path_pm30 > 1e-12),
        np.nan,
    )
    p_auction_vol_ratio = safe_ratio(np.where(np.isfinite(V[:, 0]), V[:, 0], 0.0), total_vol, complete)
    _, _, p_real_skew_am30, _ = row_moments(ret_nl[:, :30], active[:, None], min_n=20)
    _, _, _, kurt5v_p = row_moments(five_min_vol, active[:, None], min_n=30)
    p_vol_kurt_5m = kurt5v_p - 3.0

    # --- B17 & B18: Founder Wait-for-Rescue Follow Coefficient ---
    v_after_945 = np.where(active[:, None] & np.isfinite(Vi[:, 15:]), Vi[:, 15:], -1.0)  # 09:46..t_end (225 or 210)
    len_945 = v_after_945.shape[1]
    top10_raw = np.argsort(-v_after_945, axis=1, kind="stable")[:, :10]
    top10_time = np.sort(top10_raw, axis=1)
    indep = np.ones((n_stocks, 10), dtype=bool)
    indep[:, 1:] = (top10_time[:, 1:] - top10_time[:, :-1]) >= 6
    cs_945 = np.concatenate([np.zeros((n_stocks, 1)), np.cumsum(np.maximum(v_after_945, 0.0), axis=1)], axis=1)
    t_adv = top10_time
    in_bounds = indep & (t_adv <= len_945 - 6)
    v_adv = np.take_along_axis(v_after_945, t_adv, axis=1)
    del v_after_945
    valid_adv = in_bounds & (v_adv > 0)
    t_f_end = np.minimum(t_adv + 6, len_945)
    t_f_beg = np.minimum(t_adv + 1, len_945)
    follow5 = np.take_along_axis(cs_945, t_f_end, axis=1) - np.take_along_axis(cs_945, t_f_beg, axis=1)
    del cs_945
    fc_each = safe_ratio(follow5, v_adv, valid_adv)
    adv_cnt = valid_adv.sum(axis=1).astype(np.float64)
    p_wait_rescue = safe_ratio(np.where(valid_adv, fc_each, 0.0).sum(axis=1), adv_cnt, active & (adv_cnt >= 1))

    # --- B19: Founder Drip-Stone Spectral Periodicity (2-5 min FFT Band Power Share) ---
    v_med = np.nanmedian(Vi, axis=1, keepdims=True)
    v_mad = np.nanmedian(np.abs(Vi - v_med), axis=1, keepdims=True)
    v_clean_fft = np.where(np.isfinite(Vi), Vi, 0.0)
    v_cap = np.where(np.isfinite(v_med), v_med + 3.0 * 1.4826 * np.where(np.isfinite(v_mad), v_mad, 0.0), 0.0)
    v_clip = np.minimum(v_clean_fft, np.maximum(v_cap, 0.0))
    del v_clean_fft
    v_dm = v_clip - v_clip.mean(axis=1, keepdims=True)
    del v_clip
    spec = np.fft.rfft(v_dm, axis=1)
    del v_dm
    pwr = np.abs(spec[:, 1:]) ** 2
    del spec
    freqs = np.fft.rfftfreq(m_bars, d=1.0)[1:]
    band_2_5 = (freqs >= 0.2 - 1e-12) & (freqs <= 0.5 + 1e-12)
    p_drip_stone = safe_ratio(pwr[:, band_2_5].sum(axis=1), pwr.sum(axis=1), active & (pwr.sum(axis=1) > 1e-12))
    del pwr

    # --- B21..B24: Academic 5-Minute Realized Skew, Kurt, Bipower Jump Ratio, Signed Jump Asymmetry ---
    r5 = np.where(ok_5m[:, None], ret5_log, 0.0)
    p_rskew_5m = safe_ratio(np.sqrt(m_5m) * (r5 ** 3).sum(axis=1), np.power(np.maximum(rv5, 1e-30), 1.5), ok_5m)
    p_rkurt_5m = safe_ratio(m_5m * (r5 ** 4).sum(axis=1), rv5 * rv5, ok_5m)

    # Bipower variation within AM (0..23) and PM (24..m_5m-1) without crossing lunch
    ar5 = np.abs(r5)
    bp_pairs = ar5[:, 1:24] * ar5[:, :23]
    bp_pm = ar5[:, 25:] * ar5[:, 24:-1]
    n_bp = bp_pairs.shape[1] + bp_pm.shape[1]
    bpv5 = (np.pi / 2.0) * (m_5m / max(n_bp, 1)) * (bp_pairs.sum(axis=1) + bp_pm.sum(axis=1))
    p_jump_ratio_5m = safe_ratio(np.maximum(rv5 - bpv5, 0.0), rv5, ok_5m)

    # Tripower variation within AM and PM
    tp_am = np.power(ar5[:, 2:24] * ar5[:, 1:23] * ar5[:, :22], 2.0 / 3.0)
    tp_pm = np.power(ar5[:, 26:] * ar5[:, 25:-1] * ar5[:, 24:-2], 2.0 / 3.0)
    del ar5
    n_tp = tp_am.shape[1] + tp_pm.shape[1]
    iv5 = 1.935792405 * (m_5m / max(n_tp, 1)) * (tp_am.sum(axis=1) + tp_pm.sum(axis=1))
    rv5_up = np.where(r5 > 0, r5 * r5, 0.0).sum(axis=1)
    rv5_dn = np.where(r5 < 0, r5 * r5, 0.0).sum(axis=1)
    j_up = np.maximum(rv5_up - 0.5 * iv5, 0.0)
    j_dn = np.maximum(rv5_dn - 0.5 * iv5, 0.0)
    p_signed_jump_asym_5m = safe_ratio(j_dn - j_up, rv5, ok_5m)

    # --- C01..C04: CICC Minute QRS (Rolling 50-bar OLS of High on Low) ---
    w_qrs = 50
    qrs_ok_bar = active[:, None] & np.isfinite(Hi) & np.isfinite(Li)
    h_q = np.where(qrs_ok_bar, Hi, 0.0)
    l_q = np.where(qrs_ok_bar, Li, 0.0)
    c_q = qrs_ok_bar.astype(np.float64)
    del qrs_ok_bar

    def roll_sum50(arr):
        cs = np.concatenate([np.zeros((n_stocks, 1)), np.cumsum(arr, axis=1)], axis=1)
        return cs[:, w_qrs:] - cs[:, :-w_qrs]

    cnt50 = roll_sum50(c_q)
    del c_q
    sH = roll_sum50(h_q)
    sL = roll_sum50(l_q)
    sHH = roll_sum50(h_q * h_q)
    sLL = roll_sum50(l_q * l_q)
    sHL = roll_sum50(h_q * l_q)
    del h_q, l_q
    cov_hl = sHL - sH * sL / w_qrs
    del sHL
    var_l = sLL - sL * sL / w_qrs
    del sL, sLL
    var_h = sHH - sH * sH / w_qrs
    del sH, sHH
    w_valid = (cnt50 == w_qrs) & (var_l > 1e-10) & (var_h > 1e-10)
    del cnt50
    q_beta = safe_ratio(cov_hl, var_l, w_valid)
    q_r2 = safe_ratio(cov_hl * cov_hl, var_l * var_h, w_valid)
    del cov_hl, var_h, var_l
    q_score = q_beta * q_r2
    q_n = w_valid.sum(axis=1)
    p_qrs_beta_mean = np.where(q_n >= 30, np.nanmean(q_beta, axis=1), np.nan)
    p_qrs_score = np.where(q_n >= 30, np.nanmean(q_score, axis=1), np.nan)
    del q_score
    p_qrs_r2_mean = np.where(q_n >= 30, np.nanmean(q_r2, axis=1), np.nan)
    del q_r2
    qb_std = np.where(q_n >= 30, np.nanstd(q_beta, axis=1, ddof=1), np.nan)
    p_qrs_beta_zlast = safe_ratio(q_beta[:, -1] - p_qrs_beta_mean, qb_std, (q_n >= 30) & np.isfinite(q_beta[:, -1]) & (qb_std > 1e-12))
    del q_beta

    # --- C05..C11 & C34..C36: Session Momentum & Top/Bottom-20 Volume Return Ratios ---
    p_mmt_between = safe_ratio(C[:, 210] - C[:, 30], C[:, 30], active)  # 14:30 vs 10:00
    p_mmt_pm = r_pm
    p_mmt_last30 = safe_ratio(Ci[:, -1] - Ci[:, -31], Ci[:, -31], active)

    v_for_top = np.where(pos_trade & np.isfinite(ret_nl), Vi, -1.0)
    v_for_bot = np.where(pos_trade & np.isfinite(ret_nl), Vi, np.inf)
    has_40_pos = active & (pos_trade.sum(axis=1) >= 40)
    top20_idx = np.argpartition(-v_for_top, 20, axis=1)[:, :20]
    del v_for_top
    bot20_idx = np.argpartition(v_for_bot, 20, axis=1)[:, :20]
    del v_for_bot
    r_top20 = np.take_along_axis(ret_nl, top20_idx, axis=1)
    v_top20 = np.take_along_axis(Vi, top20_idx, axis=1)
    r_bot20 = np.take_along_axis(ret_nl, bot20_idx, axis=1)
    v_bot20 = np.take_along_axis(Vi, bot20_idx, axis=1)

    p_top20_vol_ret = np.where(has_40_pos, np.nansum(r_top20, axis=1), np.nan)
    p_bot20_vol_ret = np.where(has_40_pos, np.nansum(r_bot20, axis=1), np.nan)
    p_trade_head_ratio = safe_ratio(np.nansum(V[:, 1:31], axis=1), total_vol, complete)
    p_trade_top20_retratio = safe_ratio(np.nanmean(r_top20 * v_top20, axis=1), total_vol, has_40_pos & (total_vol > 0))
    p_trade_bot20_retratio = safe_ratio(np.nansum(r_bot20 * v_bot20, axis=1), total_vol, has_40_pos & (total_vol > 0))

    # --- C12..C20: Range Std, Up-Vol, Shape Skew/Kurt, 1m Amihud, Close-3m Vol, Last Call Share ---
    hl_ratio = safe_ratio(Hi, Li, active[:, None] & (Li > 0))
    del Hi, Li
    _, p_vol_range1min, _, _ = row_moments(hl_ratio, active[:, None], min_n=60)
    del hl_ratio
    p_vol_up_1m = np.where(
        active & (valid_r_cnt >= 60),
        np.sqrt(np.nansum(np.where(ret_nl > 0, ret_nl * ret_nl, 0.0), axis=1)),
        np.nan,
    )
    p_shape_skew_1m = ret_skew_1m
    p_shape_kurt_1m = ret_kurt_1m
    p_shape_skratio_1m = safe_ratio(ret_skew_1m, ret_kurt_1m, active & (np.abs(ret_kurt_1m) > 1e-12))
    vol_share_seq = safe_ratio(Vi, total_vol[:, None], active[:, None] & (total_vol[:, None] > 0))
    _, _, p_shape_skew_vol, _ = row_moments(vol_share_seq, active[:, None], min_n=60)
    del vol_share_seq

    amihud_bar = safe_ratio(np.abs(ret_nl), Ai, pos_trade) * 1e8
    p_liq_amihud_1m = safe_ratio(
        np.nansum(amihud_bar, axis=1),
        pos_trade.sum(axis=1).astype(np.float64),
        active & (pos_trade.sum(axis=1) >= 60),
    )
    del amihud_bar, pos_trade
    p_liq_closevol3m = np.where(complete, np.nansum(Vi[:, -3:], axis=1), np.nan)
    p_liq_last_call_r = (
        safe_ratio(np.where(np.isfinite(V[:, 240]), V[:, 240], 0.0), total_vol, complete)
        if t_end == 240 else np.full(n_stocks, np.nan, dtype=np.float64)
    )

    # --- C28..C32: CICC Return-Binned Chip Distribution (doc_*) ---
    doc_ok = active[:, None] & np.isfinite(C) & (C > 0) & np.isfinite(V) & (V > 0) & np.isfinite(pre_close[:, None])
    u_chip = safe_ratio(C - pre_close[:, None], pre_close[:, None], doc_ok)
    del C
    v_chip = np.where(doc_ok, V, 0.0)
    del V
    v_chip_sum = v_chip.sum(axis=1)
    has_doc = active & (v_chip_sum > 0) & ((doc_ok.sum(axis=1)) >= 30)
    w_chip = safe_ratio(v_chip, v_chip_sum[:, None], has_doc[:, None])
    del v_chip
    w_chip = np.where(np.isfinite(w_chip), w_chip, 0.0)
    u_zero = np.where(doc_ok, u_chip, 0.0)
    u_mean = (w_chip * u_zero).sum(axis=1)
    u_diff = np.where(doc_ok, u_zero - u_mean[:, None], 0.0)
    del u_zero
    u_var = (w_chip * u_diff * u_diff).sum(axis=1)
    p_doc_std = np.where(has_doc, np.sqrt(np.maximum(u_var, 0.0)), np.nan)
    p_doc_skew = safe_ratio((w_chip * (u_diff ** 3)).sum(axis=1), np.power(np.maximum(u_var, 1e-30), 1.5), has_doc & (u_var > 1e-20))
    del u_diff

    u_sort_key = np.where(doc_ok, u_chip, np.inf)
    del doc_ok, u_chip
    ord_u = np.argsort(u_sort_key, axis=1, kind="stable")
    u_ord = np.take_along_axis(u_sort_key, ord_u, axis=1)
    del u_sort_key
    w_ord = np.take_along_axis(w_chip, ord_u, axis=1)
    del ord_u, w_chip
    cw_u = np.cumsum(w_ord, axis=1)
    del w_ord
    q05 = u_ord[np.arange(n_stocks), np.argmax(cw_u >= (0.05 - 1e-12), axis=1)]
    q90 = u_ord[np.arange(n_stocks), np.argmax(cw_u >= (0.90 - 1e-12), axis=1)]
    q95 = u_ord[np.arange(n_stocks), np.argmax(cw_u >= (0.95 - 1e-12), axis=1)]
    del cw_u, u_ord
    p_doc_pdf90 = np.where(has_doc & np.isfinite(q90), q90, np.nan)
    p_doc_pdf90bi = np.where(has_doc & np.isfinite(q95) & np.isfinite(q05), q95 - q05, np.nan)

    # --- C39..C49: Cross-Broker Classics (UID, APB, ARPP, Mild/Extr, StructRev, Cinda, Huaan, VolGame, VCVaR) ---
    ar_m, ar_s, _, _ = row_moments(np.abs(ret_nl), active[:, None], min_n=60)
    p_uid_vol_of_vol = safe_ratio(ar_s, ar_m, active & (ar_m > 1e-12))

    vwap_5m = safe_ratio(five_min_amt, five_min_vol, active[:, None] & (five_min_vol > 0))
    del five_min_amt
    vwap_day = safe_ratio(total_amt, total_vol, active & (total_vol > 0))
    mean_vwap5 = np.where((five_min_vol > 0).sum(axis=1) >= 30, np.nanmean(vwap_5m, axis=1), np.nan)
    del vwap_5m
    apb_ratio = safe_ratio(mean_vwap5, vwap_day, active & (vwap_day > 0) & (mean_vwap5 > 0))
    p_dfzq_apb = np.where(np.isfinite(apb_ratio) & (apb_ratio > 0), np.log(apb_ratio), np.nan)

    twap_day = np.where(active, np.nanmean(Ci, axis=1), np.nan)
    p_dfzq_arpp = safe_ratio(twap_day - day_low, day_range, active & (day_range > 1e-8))

    # Orient Mild vs Extreme 5m returns
    r5_clean = np.where(ok_5m[:, None], ret5_log, np.nan)
    del ret5_log
    med5 = np.nanmedian(r5_clean, axis=1, keepdims=True)
    mad5 = np.nanmedian(np.abs(r5_clean - med5), axis=1, keepdims=True)
    thr5 = 1.96 * 1.4826 * mad5
    is_mild5 = ok_5m[:, None] & (np.abs(r5_clean - med5) <= thr5)
    is_extr5 = ok_5m[:, None] & (np.abs(r5_clean - med5) > thr5)
    p_dfzq_mild_ret = np.where(ok_5m, np.where(is_mild5, r5_clean, 0.0).sum(axis=1), np.nan)
    p_dfzq_extr_ret = np.where(ok_5m, np.where(is_extr5, r5_clean, 0.0).sum(axis=1), np.nan)
    del r5_clean

    # Changjiang Structured Reversal (on 5m positive-volume segments)
    v5_pos = ok_5m[:, None] & (five_min_vol > 0)
    n_mom5 = max(int(np.floor(0.10 * m_5m)), 4)  # 4 lowest-volume 5m bars (~10%)
    ord_v5 = np.argsort(np.where(v5_pos, five_min_vol, np.inf), axis=1, kind="stable")
    r5_by_v = np.take_along_axis(r5, ord_v5, axis=1)
    del r5
    v5_by_v = np.take_along_axis(five_min_vol, ord_v5, axis=1)
    del five_min_vol, ord_v5
    inv_v_mom = safe_ratio(1.0, v5_by_v[:, :n_mom5], ok_5m[:, None])
    rev_mom = safe_ratio(np.nansum(r5_by_v[:, :n_mom5] * inv_v_mom, axis=1), np.nansum(inv_v_mom, axis=1), ok_5m)
    rev_rev = safe_ratio(np.nansum(r5_by_v[:, n_mom5:] * v5_by_v[:, n_mom5:], axis=1), np.nansum(v5_by_v[:, n_mom5:], axis=1), ok_5m)
    del r5_by_v, v5_by_v
    p_cj_rev_struct = rev_rev - rev_mom

    # Cinda High-Volume Positive vs Negative Return Means
    hv_pos = is_peak & np.isfinite(ret_nl) & (ret_nl > 0)
    hv_neg = is_peak & np.isfinite(ret_nl) & (ret_nl < 0)
    del is_peak
    p_xd_arev_pos = safe_ratio(np.where(hv_pos, ret_nl, 0.0).sum(axis=1), hv_pos.sum(axis=1).astype(np.float64), active & (hv_pos.sum(axis=1) >= 1))
    del hv_pos
    p_xd_arev_neg = safe_ratio(np.where(hv_neg, ret_nl, 0.0).sum(axis=1), hv_neg.sum(axis=1).astype(np.float64), active & (hv_neg.sum(axis=1) >= 1))
    del hv_neg

    # Huaan Tail-20m Amount Ratio
    p_ha_tail20_amt = safe_ratio(np.nansum(Ai[:, -20:], axis=1), total_amt, complete & (total_amt > 0))

    # Founder Long-Short Volume Game (past 5-min return rank weighted volume share, mean-distanced)
    c_prev5 = np.column_stack([p0[:, None], Ci[:, :-1]])
    r_past5 = safe_ratio(Ci[:, 4:] - c_prev5[:, :-4], c_prev5[:, :-4], active[:, None])  # length m_bars - 4
    del c_prev5
    v_past5 = np.where(active[:, None] & np.isfinite(Vi[:, 4:]) & np.isfinite(r_past5), Vi[:, 4:], 0.0)
    v5_sum = v_past5.sum(axis=1)
    k_game = r_past5.shape[1]
    ord_g = np.argsort(np.where(np.isfinite(r_past5), r_past5, np.inf), axis=1, kind="stable")
    del r_past5
    vp_ord = safe_ratio(np.take_along_axis(v_past5, ord_g, axis=1), v5_sum[:, None], (v5_sum[:, None] > 0))
    del ord_g, v_past5
    rank_weights = (k_game - 1.0 - 2.0 * np.arange(k_game, dtype=np.float64))[None, :] / max(k_game - 1.0, 1.0)
    game_raw = np.where(complete & (v5_sum > 0), np.nansum(vp_ord * rank_weights, axis=1), np.nan)
    del vp_ord
    game_cross_mean = np.nanmean(game_raw)
    p_fz_vol_game_ret = np.where(np.isfinite(game_raw) & np.isfinite(game_cross_mean), np.abs(game_raw - game_cross_mean), np.nan)

    # DolphinDB Snapshot #37: Volume-Weighted Minute Return 5% Left-Tail CVaR
    vr_bar = safe_ratio(ret_nl * Vi, v_mean[:, None], active[:, None] & np.isfinite(ret_nl) & np.isfinite(Vi) & (v_mean[:, None] > 0))
    del ret_nl
    n_tail = max(int(np.floor(0.05 * m_bars)), 8)  # 12 worst minutes for 240 bars
    vr_filled = np.where(np.isfinite(vr_bar), vr_bar, np.inf)
    del vr_bar
    worst_vr = np.partition(vr_filled, n_tail, axis=1)[:, :n_tail]
    del vr_filled
    p_vcvar = np.where(complete & np.isfinite(worst_vr).all(axis=1), worst_vr.mean(axis=1), np.nan)

    frame = pd.DataFrame({
        "datetime": day,
        "instrument": instruments,
        "minute_close": Ci[:, -1],
        "minute_volume": total_vol,
        "minute_amount": total_amt,
        "minute_pre_close": pre_close,
        "bars": present,
        "duplicate": duplicated,
        "pv_pairs": pv_pairs,
        "p_neg_corr": p_neg_corr,
        "p_pv_corr_pos": p_pv_corr_pos,
        "p_neg_rsj": p_neg_rsj,
        "p_vol_1030_1100": p_vol_1030_1100,
        "p_illiq_shortcut": p_illiq_shortcut,
        "p_consist_buy": p_consist_buy,
        "p_consist_vol": p_consist_vol,
        "p_corr_absret_amt": p_corr_absret_amt,
        "p_corr_absret_lagamt": p_corr_absret_lagamt,
        "p_corr_lagabsret_amt": p_corr_lagabsret_amt,
        "p_vol_tide_rate": p_vol_tide_rate,
        "p_vol_peak_cnt": p_vol_peak_cnt,
        "p_fall_center_dev": p_fall_center_dev,
        "p_amt_entropy": p_amt_entropy,
        "p_single_amt_entropy": p_single_amt_entropy,
        "p_patv": p_patv,
        "p_flash_ret": p_flash_ret,
        "p_flash_vol": p_flash_vol,
        "p_noon_canopy": p_noon_canopy,
        "p_dawn_fog": p_dawn_fog,
        "p_resilience_cov": p_resilience_cov,
        "p_peak_climb_cov": p_peak_climb_cov,
        "p_act_prop_t": p_act_prop_t,
        "p_act_prop_norm": p_act_prop_norm,
        "p_act_prop_naive": p_act_prop_naive,
        "p_act_prop_unif": p_act_prop_unif,
        "p_fuzzy_amt_ratio": p_fuzzy_amt_ratio,
        "p_fuzzy_vol_ratio": p_fuzzy_vol_ratio,
        "p_fuzzy_spread": p_fuzzy_spread,
        "p_fuzzy_amt_corr": p_fuzzy_amt_corr,
        "p_vsa_low2max": p_vsa_low2max,
        "p_vsa_high2min": p_vsa_high2min,
        "p_vsa_low2close": p_vsa_low2close,
        "p_extreme_ret_1": p_extreme_ret_1,
        "p_extreme_ret_prev1": p_extreme_ret_prev1,
        "p_extreme_post20m_ret": p_extreme_post20m_ret,
        "p_ky_tgd": p_ky_tgd,
        "p_zero_ret_ratio": p_zero_ret_ratio,
        "p_ovp_diff": p_ovp_diff,
        "p_ret_seg7": p_ret_seg7,
        "p_trend_str_day": p_trend_str_day,
        "p_trend_str_am30": p_trend_str_am30,
        "p_trend_str_pm30": p_trend_str_pm30,
        "p_auction_vol_ratio": p_auction_vol_ratio,
        "p_real_skew_am30": p_real_skew_am30,
        "p_vol_kurt_5m": p_vol_kurt_5m,
        "p_wait_rescue": p_wait_rescue,
        "p_drip_stone": p_drip_stone,
        "p_equal_treat_vol": p_equal_treat_vol,
        "p_rskew_5m": p_rskew_5m,
        "p_rkurt_5m": p_rkurt_5m,
        "p_jump_ratio_5m": p_jump_ratio_5m,
        "p_signed_jump_asym_5m": p_signed_jump_asym_5m,
        "p_qrs_beta_mean": p_qrs_beta_mean,
        "p_qrs_score": p_qrs_score,
        "p_qrs_r2_mean": p_qrs_r2_mean,
        "p_qrs_beta_zlast": p_qrs_beta_zlast,
        "p_mmt_between": p_mmt_between,
        "p_mmt_pm": p_mmt_pm,
        "p_mmt_last30": p_mmt_last30,
        "p_top20_vol_ret": p_top20_vol_ret,
        "p_bot20_vol_ret": p_bot20_vol_ret,
        "p_vol_range1min": p_vol_range1min,
        "p_vol_up_1m": p_vol_up_1m,
        "p_shape_skew_1m": p_shape_skew_1m,
        "p_shape_kurt_1m": p_shape_kurt_1m,
        "p_shape_skratio_1m": p_shape_skratio_1m,
        "p_shape_skew_vol": p_shape_skew_vol,
        "p_liq_amihud_1m": p_liq_amihud_1m,
        "p_liq_closevol3m": p_liq_closevol3m,
        "p_liq_last_call_r": p_liq_last_call_r,
        "p_corr_prv": p_corr_prv,
        "p_corr_prvr": p_corr_prvr,
        "p_corr_pvd": p_corr_pvd,
        "p_corr_pvl": p_corr_pvl,
        "p_corr_pvr": p_corr_pvr,
        "p_doc_std": p_doc_std,
        "p_doc_skew": p_doc_skew,
        "p_doc_pdf90": p_doc_pdf90,
        "p_doc_pdf90bi": p_doc_pdf90bi,
        "p_doc_vol10_ratio": p_doc_vol10_ratio,
        "p_trade_head_ratio": p_trade_head_ratio,
        "p_trade_top20_retratio": p_trade_top20_retratio,
        "p_trade_bot20_retratio": p_trade_bot20_retratio,
        "p_uid_vol_of_vol": p_uid_vol_of_vol,
        "p_dfzq_apb": p_dfzq_apb,
        "p_dfzq_arpp": p_dfzq_arpp,
        "p_dfzq_mild_ret": p_dfzq_mild_ret,
        "p_dfzq_extr_ret": p_dfzq_extr_ret,
        "p_cj_rev_struct": p_cj_rev_struct,
        "p_xd_arev_pos": p_xd_arev_pos,
        "p_xd_arev_neg": p_xd_arev_neg,
        "p_ha_tail20_amt": p_ha_tail20_amt,
        "p_fz_vol_game_ret": p_fz_vol_game_ret,
        "p_vcvar": p_vcvar,
        "p_amt_ac1": p_amt_ac1,
    })
    del Ci

    # Compact float32 minute matrices returned in memory for cross-day A07/A08 & B01/B02
    state_payload = (
        day,
        instruments,
        np.abs(ret_1m).astype(np.float32),
        abs_log_ret.astype(np.float32),
        Vi.astype(np.float32),
        Ai.astype(np.float32),
        complete,
    )
    return frame, state_payload


def run_primitive_pipeline(daily: pd.DataFrame, jobs, prim_dir: Path, cutoff: str, workers: int,
                           *, aligned=False, calendar_offset=0, smart_money_anchor=None):
    """Stream all sessions once in chronological order, computing single-day + cross-day minute primitives."""
    prim_dir.mkdir(parents=True, exist_ok=True)
    t_end = 240 if cutoff == "15:00" else 225
    m_bars = t_end

    # Master instrument index (union of daily cn_hs + small padding for 2019 delisted stocks)
    instruments = pd.Index(sorted(daily.instrument.unique()))
    n_inst = len(instruments)

    # Pre-build daily pre_close and adj_factor maps by Timestamp
    daily_pre_by_day = {}
    daily_adj_by_day = {}
    for d, g in daily.groupby("datetime", sort=False):
        daily_pre_by_day[d] = dict(zip(g.instrument, g.pre_close))
        idx = instruments.get_indexer(g.instrument)
        ok = idx >= 0
        arr_adj = np.full(n_inst, np.nan, dtype=np.float64)
        arr_adj[idx[ok]] = g.adj_factor.to_numpy()[ok]
        daily_adj_by_day[d] = arr_adj

    # Determine resume point: find first missing primitive parquet
    first_missing_idx = None
    for idx, (src, dst) in enumerate(jobs):
        if not dst.exists():
            first_missing_idx = idx
            break
    if first_missing_idx is None:
        print(f"All {len(jobs)} primitive shards already exist in {prim_dir}", flush=True)
        return

    start_idx = max(0, first_missing_idx - 20)
    active_jobs = jobs[start_idx:]
    print(
        f"Streaming {len(active_jobs)} minute sessions (warmup+compute from index {start_idx}/{len(jobs)}, "
        f"cutoff={cutoff}, workers={workers})",
        flush=True,
    )

    # Ring buffer 1: 20-day same-minute historical amount moments for A07 & A08
    ring_amt20 = np.full((20, n_inst, m_bars), np.nan, dtype=np.float32)
    s1_amt = np.zeros((n_inst, m_bars), dtype=np.float64)
    s2_amt = np.zeros((n_inst, m_bars), dtype=np.float64)
    cnt_amt = np.zeros((n_inst, m_bars), dtype=np.int16)

    # Ring buffer 2: 10-day minute pooling for B01 & B02 (Smart Money Q & S3)
    ring_r10 = np.full((10, n_inst, m_bars), np.nan, dtype=np.float32)
    ring_v10 = np.full((10, n_inst, m_bars), np.nan, dtype=np.float32)
    ring_a10 = np.full((10, n_inst, m_bars), np.nan, dtype=np.float32)
    ring_ok10 = np.zeros((10, n_inst), dtype=bool)

    # Track synthetic split adjustment factor across 2019 warmup days before 2020-01-02
    running_adj = np.ones(n_inst, dtype=np.float64)
    prev_close_unadj = np.full(n_inst, np.nan, dtype=np.float64)

    curr_idx = np.array([*range(1, 120), *range(121, m_bars)], dtype=np.int32)
    prev_idx = curr_idx - 1

    worker_inputs = []
    for src, _ in active_jobs:
        job = (src, cutoff, daily_pre_by_day.get(pd.Timestamp(src.stem), {}))
        worker_inputs.append((*job, True) if aligned else job)

    if smart_money_anchor is not None:
        anchor_day, anchor_index = smart_money_anchor
        # The legacy full-session build had 40 sessions of warm-up before its
        # first official anchor. Preserve the ring-slot order for tied scores.
        legacy_order = (np.arange(10) + anchor_index - 40) % 10

    def _smart_money_chunk(R_c, V_c, A_c, dmask_c, adj_c):
        v_ok = dmask_c & np.isfinite(R_c) & np.isfinite(V_c) & (V_c > 0) & np.isfinite(A_c) & (A_c > 0)
        V_clean = np.where(v_ok, V_c, np.float32(0.0))
        A_clean = np.where(v_ok, A_c, np.float32(0.0))
        V_tot = V_clean.sum(axis=1, dtype=np.float64)
        A_tot = A_clean.sum(axis=1, dtype=np.float64)
        vwap_all = safe_ratio(A_tot, V_tot, V_tot > 0)
        row_ar = np.arange(len(R_c))

        S1 = np.where(v_ok, R_c / np.power(np.maximum(V_c, np.float32(1e-6)), np.float32(0.25)), np.float32(-1.0))
        ord1 = np.argsort(-S1, axis=1)
        cV1 = np.cumsum(np.take_along_axis(V_clean, ord1, axis=1), axis=1, dtype=np.float64)
        cA1 = np.cumsum(np.take_along_axis(A_clean, ord1, axis=1), axis=1, dtype=np.float64)
        cut1 = np.argmax(cV1 >= 0.20 * V_tot[:, None], axis=1)
        vwap_sm1 = safe_ratio(cA1[row_ar, cut1], cV1[row_ar, cut1], cV1[row_ar, cut1] > 0)
        q1 = safe_ratio(vwap_sm1, vwap_all, vwap_all > 0)

        V_raw_est = V_c * adj_c[:, None]
        v_ok3 = v_ok & (V_raw_est > np.float32(1.05))
        S3 = np.where(v_ok3, R_c / np.log(np.maximum(V_raw_est, np.float32(1.05))), np.float32(-1.0))
        ord3 = np.argsort(-S3, axis=1)
        cV3 = np.cumsum(np.take_along_axis(V_clean, ord3, axis=1), axis=1, dtype=np.float64)
        cA3 = np.cumsum(np.take_along_axis(A_clean, ord3, axis=1), axis=1, dtype=np.float64)
        cut3 = np.argmax(cV3 >= 0.20 * V_tot[:, None], axis=1)
        vwap_sm3 = safe_ratio(cA3[row_ar, cut3], cV3[row_ar, cut3], cV3[row_ar, cut3] > 0)
        q3 = safe_ratio(vwap_sm3, vwap_all, vwap_all > 0)
        return q1, q3

    t0 = time.time()
    max_in_flight = max(workers * 2, 2)
    done_count = 0
    sm_threads = min(6, max(2, workers))
    with ProcessPoolExecutor(max_workers=workers) as pool, ThreadPoolExecutor(max_workers=sm_threads) as tpool:
        in_flight = deque()
        next_submit = 0
        while next_submit < min(max_in_flight, len(worker_inputs)):
            in_flight.append((next_submit, pool.submit(compute_single_day_worker, worker_inputs[next_submit])))
            next_submit += 1

        while in_flight:
            rel_idx, fut = in_flight.popleft()
            frame, payload = fut.result()
            if next_submit < len(worker_inputs):
                in_flight.append((next_submit, pool.submit(compute_single_day_worker, worker_inputs[next_submit])))
                next_submit += 1

            global_pos = calendar_offset + start_idx + rel_idx
            _, dst = active_jobs[rel_idx]
            day, inst_arr, abs_ret1m, abs_logr, vi_f32, ai_f32, comp_bool = payload

            idx_map = instruments.get_indexer(inst_arr)
            in_master = idx_map >= 0
            m_ids = idx_map[in_master]

            # Align today's matrices to master instrument grid
            td_abs_logr = np.full((n_inst, m_bars), np.nan, dtype=np.float64)
            td_abs_ret = np.full((n_inst, m_bars), np.nan, dtype=np.float32)
            td_vol = np.full((n_inst, m_bars), np.nan, dtype=np.float32)
            td_amt = np.full((n_inst, m_bars), np.nan, dtype=np.float64)
            td_ok = np.zeros(n_inst, dtype=bool)

            td_abs_logr[m_ids] = abs_logr[in_master]
            td_abs_ret[m_ids] = abs_ret1m[in_master]
            td_vol[m_ids] = vi_f32[in_master]
            td_amt[m_ids] = ai_f32[in_master]
            td_ok[m_ids] = comp_bool[in_master]

            # Update split adjustment factor
            if day in daily_adj_by_day:
                adj_today = daily_adj_by_day[day]
                running_adj = np.where(np.isfinite(adj_today) & (adj_today > 0), adj_today, running_adj)
            else:
                pc_1m = np.full(n_inst, np.nan, dtype=np.float64)
                pc_1m[m_ids] = frame.minute_pre_close.to_numpy()[in_master]
                valid_chain = np.isfinite(prev_close_unadj) & (prev_close_unadj > 0) & np.isfinite(pc_1m) & (pc_1m > 0)
                ratio_split = np.where(valid_chain, prev_close_unadj / pc_1m, 1.0)
                ratio_split = np.where(np.abs(ratio_split - 1.0) > 1e-4, ratio_split, 1.0)
                running_adj = running_adj * ratio_split
            cl_today = np.full(n_inst, np.nan, dtype=np.float64)
            cl_today[m_ids] = frame.minute_close.to_numpy()[in_master]
            prev_close_unadj = np.where(np.isfinite(cl_today) & (cl_today > 0), cl_today, prev_close_unadj)

            # --- 1) Compute A07 & A08 strictly BEFORE inserting today's amount into 20-day baseline ---
            ok_hist = cnt_amt >= 15
            cnt_f = np.maximum(cnt_amt.astype(np.float64), 1.0)
            mu_a = np.where(ok_hist, s1_amt / cnt_f, np.nan)
            var_a = np.where(ok_hist, (s2_amt - (s1_amt * s1_amt) / cnt_f) / np.maximum(cnt_f - 1.0, 1.0), np.nan)
            std_a = np.sqrt(np.maximum(var_a, 0.0))
            adj_a = safe_ratio(td_amt - mu_a, std_a, ok_hist & (std_a > 1e-6) & np.isfinite(td_amt))

            pair_adj_ok1 = np.isfinite(td_abs_logr[:, curr_idx]) & np.isfinite(adj_a[:, prev_idx]) & (td_vol[:, curr_idx] > 0)
            pair_adj_ok2 = np.isfinite(td_abs_logr[:, prev_idx]) & np.isfinite(adj_a[:, curr_idx]) & (td_vol[:, curr_idx] > 0)
            a07_master = row_corr(td_abs_logr[:, curr_idx], adj_a[:, prev_idx], pair_adj_ok1, min_pairs=60)
            a08_master = row_corr(td_abs_logr[:, prev_idx], adj_a[:, curr_idx], pair_adj_ok2, min_pairs=60)

            # Update 20-day same-minute ring buffer
            slot20 = global_pos % 20
            old_a = ring_amt20[slot20].astype(np.float64)
            was_fin = np.isfinite(old_a)
            s1_amt -= np.where(was_fin, old_a, 0.0)
            s2_amt -= np.where(was_fin, old_a * old_a, 0.0)
            cnt_amt -= was_fin.astype(np.int16)

            now_fin = np.isfinite(td_amt)
            ring_amt20[slot20] = td_amt.astype(np.float32)
            s1_amt += np.where(now_fin, td_amt, 0.0)
            s2_amt += np.where(now_fin, td_amt * td_amt, 0.0)
            cnt_amt += now_fin.astype(np.int16)

            # --- 2) Update 10-day Smart Money ring buffer (includes today + prior 9 trading days) ---
            slot10 = global_pos % 10
            ring_r10[slot10] = td_abs_ret
            ring_v10[slot10] = (td_vol / running_adj[:, None]).astype(np.float32)
            ring_a10[slot10] = td_amt.astype(np.float32)
            ring_ok10[slot10] = td_ok

            b01_master = np.full(n_inst, np.nan, dtype=np.float64)
            b02_master = np.full(n_inst, np.nan, dtype=np.float64)
            sm_eligible = td_ok & (ring_ok10.sum(axis=0) >= 8)
            sm_ids = np.flatnonzero(sm_eligible)

            if len(sm_ids) > 0 and not dst.exists():
                order = legacy_order if smart_money_anchor is not None and day >= anchor_day else np.arange(10)
                pooled_rows = np.ix_(order, sm_ids)
                R_p = ring_r10[pooled_rows].transpose(1, 0, 2).reshape(len(sm_ids), -1)
                V_p = ring_v10[pooled_rows].transpose(1, 0, 2).reshape(len(sm_ids), -1)
                A_p = ring_a10[pooled_rows].transpose(1, 0, 2).reshape(len(sm_ids), -1)
                day_mask_p = np.repeat(ring_ok10[pooled_rows].T, m_bars, axis=1)
                adj_f32 = running_adj[sm_ids].astype(np.float32)
                splits = np.array_split(np.arange(len(sm_ids)), sm_threads)
                futs_sm = [
                    tpool.submit(_smart_money_chunk, R_p[s], V_p[s], A_p[s], day_mask_p[s], adj_f32[s])
                    for s in splits if len(s) > 0
                ]
                res_sm = [f.result() for f in futs_sm]
                b01_master[sm_ids] = np.concatenate([r[0] for r in res_sm])
                b02_master[sm_ids] = np.concatenate([r[1] for r in res_sm])

            first_full = daily.attrs.get("smart_money_first_full_day")
            if first_full and day < pd.Timestamp(first_full):
                b01_master[:] = np.nan
                b02_master[:] = np.nan
            if not dst.exists():
                a07_col = np.full(len(frame), np.nan, dtype=np.float64)
                a08_col = np.full(len(frame), np.nan, dtype=np.float64)
                b01_col = np.full(len(frame), np.nan, dtype=np.float64)
                b02_col = np.full(len(frame), np.nan, dtype=np.float64)
                a07_col[in_master] = a07_master[m_ids]
                a08_col[in_master] = a08_master[m_ids]
                b01_col[in_master] = b01_master[m_ids]
                b02_col[in_master] = b02_master[m_ids]
                frame["p_corr_absret_lagadjamt"] = a07_col
                frame["p_corr_lagabsret_adjamt"] = a08_col
                frame["p_smart_money_q"] = b01_col
                frame["p_smart_money_s3"] = b02_col
                atomic_parquet(frame, dst)

            done_count += 1
            if done_count % 50 == 0 or done_count == len(active_jobs):
                elapsed = time.time() - t0
                rate = done_count / max(elapsed, 1e-6)
                rem = (len(active_jobs) - done_count) / max(rate, 1e-6)
                print(
                    f"[{cutoff}] Processed {done_count}/{len(active_jobs)} sessions "
                    f"({elapsed:.1f}s elapsed, {rate:.2f} days/s, ETA {rem:.0f}s)",
                    flush=True,
                )


def roll_features_v2(daily: pd.DataFrame, jobs, prim_dir: Path, out_dir: Path, cutoff: str,
                     *, publish_start=None, ewma_state=None, master_instruments=None):
    """Roll daily primitives across the market trading calendar to produce all 108 low-frequency factors."""
    t0 = time.time()
    dates = pd.DatetimeIndex(pd.to_datetime([p.stem for p, _ in jobs]))
    last = dates[-1]
    daily = daily[daily.datetime <= last]
    start = daily.datetime.min()
    calendar = dates[dates < start].union(pd.DatetimeIndex(daily.datetime.unique())).sort_values()
    instruments = pd.Index(sorted(daily.instrument.unique())) if master_instruments is None else master_instruments
    n_days = len(calendar)
    n_inst = len(instruments)

    daily_groups = {d: g for d, g in daily.groupby("datetime", sort=False)}
    job_paths = {pd.Timestamp(src.stem): dst for src, dst in jobs}

    print(f"Loading {n_days} primitive tables into (T={n_days}, N={n_inst}, P={len(PRIMITIVE_COLUMNS)}) panel...", flush=True)
    prim_idx = {col: i for i, col in enumerate(PRIMITIVE_COLUMNS)}
    phase2 = publish_start is not None
    panel_shape = (len(PRIMITIVE_COLUMNS), n_days, n_inst)
    panel = (
        np.empty(panel_shape, dtype=np.float64) if phase2 else
        np.memmap(out_dir / f"primitive_panel_{cutoff.replace(':', '')}.mmap",
                  mode="w+", dtype=np.float64, shape=panel_shape)
    )
    panel[:] = np.nan
    active_panel = np.zeros((n_days, n_inst), dtype=bool)

    audit_records = []
    for pos, day in enumerate(calendar):
        shard = pd.read_parquet(job_paths[day])
        cur_daily = daily_groups.get(day)
        if cur_daily is not None:
            joined = cur_daily.set_index("instrument").drop(columns="datetime").join(
                shard.set_index("instrument").drop(columns="datetime"), how="left"
            )
            close_mm = ((joined.minute_close - joined.close).abs() > 0.005).sum()
            vol_mm = (~np.isclose(joined.minute_volume, joined.vol * 100.0, rtol=0.001, atol=1.0) & joined.minute_volume.notna()).sum()
            amt_mm = (~np.isclose(joined.minute_amount, joined.amount * 1000.0, rtol=0.001, atol=1.0) & joined.minute_amount.notna()).sum()
            dup_cnt = joined.duplicate.eq(True).sum()
            miss_cnt = joined.minute_volume.isna().sum()
            audit_records.append({
                "datetime": day,
                "rows": len(joined),
                "close_mismatch": int(close_mm),
                "volume_mismatch": int(vol_mm),
                "amount_mismatch": int(amt_mm),
                "duplicate": int(dup_cnt),
                "minute_missing": int(miss_cnt),
            })
            aligned = joined[PRIMITIVE_COLUMNS].reindex(instruments).to_numpy(dtype=np.float64)
            act_v = joined["minute_volume"].reindex(instruments).to_numpy(dtype=np.float64)
        else:
            s_idx = shard.set_index("instrument")
            aligned = s_idx[PRIMITIVE_COLUMNS].reindex(instruments).to_numpy(dtype=np.float64)
            act_v = s_idx["minute_volume"].reindex(instruments).to_numpy(dtype=np.float64)
        panel[:, pos] = aligned.T
        active_panel[pos] = np.isfinite(act_v) & (act_v > 0)

    if not phase2:
        pd.DataFrame(audit_records).to_csv(out_dir / f"data_quality_daily_{cutoff.replace(':', '')}.csv", index=False)

    # Vectorized rolling helpers over axis=0 (time)
    def roll_mean(mat, win, min_p, req_today=True):
        fin = np.isfinite(mat)
        vals = np.where(fin, mat, 0.0)
        cs_v = np.vstack([np.zeros((1, n_inst)), np.cumsum(vals, axis=0)])
        cs_c = np.vstack([np.zeros((1, n_inst)), np.cumsum(fin.astype(np.float64), axis=0)])
        hi = np.arange(1, n_days + 1)
        lo = np.maximum(0, hi - win)
        s = cs_v[hi] - cs_v[lo]
        c = cs_c[hi] - cs_c[lo]
        gate = fin if req_today else active_panel
        return safe_ratio(s, c, (c >= min_p) & gate)

    def roll_sum(mat, win, min_p, req_today=True):
        fin = np.isfinite(mat)
        vals = np.where(fin, mat, 0.0)
        cs_v = np.vstack([np.zeros((1, n_inst)), np.cumsum(vals, axis=0)])
        cs_c = np.vstack([np.zeros((1, n_inst)), np.cumsum(fin.astype(np.float64), axis=0)])
        hi = np.arange(1, n_days + 1)
        lo = np.maximum(0, hi - win)
        s = cs_v[hi] - cs_v[lo]
        c = cs_c[hi] - cs_c[lo]
        gate = fin if req_today else active_panel
        return np.where((c >= min_p) & gate, s, np.nan)

    def roll_std(mat, win, min_p, req_today=True):
        fin = np.isfinite(mat)
        # Center per stock to prevent catastrophic cancellation in float64 sum of squares
        first_valid = np.argmax(fin, axis=0)
        col_med = mat[first_valid, np.arange(n_inst)][None, :]
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
        shifted = np.where(fin, mat - col_med, 0.0)
        cs1 = np.vstack([np.zeros((1, n_inst)), np.cumsum(shifted, axis=0)])
        cs2 = np.vstack([np.zeros((1, n_inst)), np.cumsum(shifted * shifted, axis=0)])
        csc = np.vstack([np.zeros((1, n_inst)), np.cumsum(fin.astype(np.float64), axis=0)])
        hi = np.arange(1, n_days + 1)
        lo = np.maximum(0, hi - win)
        s1 = cs1[hi] - cs1[lo]
        s2 = cs2[hi] - cs2[lo]
        c = csc[hi] - csc[lo]
        gate = fin if req_today else active_panel
        var = safe_ratio(s2 - (s1 * s1) / np.maximum(c, 1.0), c - 1.0, (c >= max(min_p, 2)) & gate)
        return np.where(np.isfinite(var), np.sqrt(np.maximum(var, 0.0)), np.nan)

    def roll_zscore(mat, win, min_p):
        m = roll_mean(mat, win, min_p)
        s = roll_std(mat, win, min_p)
        return safe_ratio(mat - m, s, np.isfinite(mat) & (s > 1e-12))

    def roll_slope(mat, win, min_p):
        out = np.full_like(mat, np.nan)
        t_vec = np.arange(1, win + 1, dtype=np.float64)[:, None]
        for pos in range(n_days):
            lo = max(0, pos - win + 1)
            sub = mat[lo : pos + 1]
            k_len = sub.shape[0]
            tv = t_vec[-k_len:]
            fin = np.isfinite(sub)
            cnt = fin.sum(axis=0).astype(np.float64)
            t_f = np.where(fin, tv, 0.0)
            x_f = np.where(fin, sub, 0.0)
            t_bar = safe_ratio(t_f.sum(axis=0), cnt, cnt >= min_p)
            x_bar = safe_ratio(x_f.sum(axis=0), cnt, cnt >= min_p)
            dt = np.where(fin, tv - t_bar[None, :], 0.0)
            dx = np.where(fin, sub - x_bar[None, :], 0.0)
            out[pos] = safe_ratio((dt * dx).sum(axis=0), (dt * dt).sum(axis=0), (cnt >= min_p) & fin[-1] & ((dt * dt).sum(axis=0) > 1e-12))
        return out

    def roll_ewma(mat, span, min_p):
        alpha = 2.0 / (span + 1.0)
        out = np.full_like(mat, np.nan)
        ewm = np.zeros(n_inst, dtype=np.float64)
        has_init = np.zeros(n_inst, dtype=bool)
        fin = np.isfinite(mat)
        cs_c = np.vstack([np.zeros((1, n_inst)), np.cumsum(fin.astype(np.float64), axis=0)])
        hi = np.arange(1, n_days + 1)
        lo = np.maximum(0, hi - span)
        win_cnt = cs_c[hi] - cs_c[lo]
        first = 0
        if phase2:
            first = calendar.searchsorted(pd.Timestamp(publish_start))
            if ewma_state is not None:
                has_init = np.isfinite(ewma_state)
                ewm = np.where(has_init, ewma_state, 0)
        for pos in range(first, n_days):
            row = mat[pos]
            f = fin[pos]
            first_hit = f & (~has_init)
            cont_hit = f & has_init
            ewm = np.where(first_hit, row, np.where(cont_hit, alpha * row + (1.0 - alpha) * ewm, ewm))
            has_init |= f
            out[pos] = np.where(f & (win_cnt[pos] >= min_p), ewm, np.nan)
        return out, np.where(has_init, ewm, np.nan)

    def compute_adj_fuzzy(mat, win, min_p):
        # DolphinDB #29: scale negative spread by 10-day std, rescale cross-sectional negative sum to s1, then 20d mean
        std10 = roll_std(mat, 10, 7)
        neg = np.isfinite(mat) & (mat < 0)
        s1 = np.where(neg, mat, 0.0).sum(axis=1, keepdims=True)
        scaled_neg = safe_ratio(mat, std10, neg & (std10 > 1e-12))
        adj = np.where(neg, scaled_neg, mat)
        adj_neg = np.isfinite(adj) & (adj < 0)
        s2 = np.where(adj_neg, adj, 0.0).sum(axis=1, keepdims=True)
        factor_s = safe_ratio(s1, s2, np.abs(s2) > 1e-12)
        daily_adj_fuzz = np.where(adj_neg, adj * factor_s, adj)
        return roll_mean(daily_adj_fuzz, win, min_p)

    print("Computing 108 rolled factor matrices...", flush=True)
    rolled_dict = {}
    rolled_shape = (len(FEATURES_V2), n_days, n_inst)
    rolled_store = (
        np.empty(rolled_shape, dtype=np.float64) if phase2 else
        np.memmap(out_dir / f"rolled_panel_{cutoff.replace(':', '')}.mmap",
                  mode="w+", dtype=np.float64, shape=rolled_shape)
    )
    for fid, fname, _mod, _sub, _dim, pcol, op, win, min_p, _lit, avail_1445, req_today in FACTOR_SPECS:
        if cutoff == "14:45" and not avail_1445:
            rolled_dict[fname] = np.full((n_days, n_inst), np.nan, dtype=np.float64)
            continue
        mat = panel[prim_idx[pcol]]
        if op == "direct":
            rolled_dict[fname] = mat.copy()
            first_full = daily.attrs.get("smart_money_first_full_day")
            if fname.startswith("ky_smart_money") and first_full:
                rolled_dict[fname][calendar < pd.Timestamp(first_full)] = np.nan
        elif op == "mean":
            rolled_dict[fname] = roll_mean(mat, win, min_p, req_today=req_today)
        elif op == "sum":
            rolled_dict[fname] = roll_sum(mat, win, min_p, req_today=req_today)
        elif op == "std":
            rolled_dict[fname] = roll_std(mat, win, min_p, req_today=req_today)
        elif op == "zscore":
            rolled_dict[fname] = roll_zscore(mat, win, min_p)
        elif op == "slope":
            rolled_dict[fname] = roll_slope(mat, win, min_p)
        elif op == "ewma":
            rolled_dict[fname], ewma_state = roll_ewma(mat, win, min_p)
        elif op == "adj_fuzzy_mean":
            rolled_dict[fname] = compute_adj_fuzzy(mat, win, min_p)
        elif op == "rank_sum_err":
            # B05 ERR: cross-sectional percentile rank sum of B03 and B04
            b03 = rolled_dict["ky_extreme_ret_1_20"]
            b04 = rolled_dict["ky_extreme_ret_prev1_20"]
            both = np.isfinite(b03) & np.isfinite(b04)
            cnt = both.sum(axis=1, keepdims=True)
            r1 = stats.rankdata(np.where(both, b03, np.nan), axis=1, nan_policy="omit") / np.maximum(cnt, 1)
            r2 = stats.rankdata(np.where(both, b04, np.nan), axis=1, nan_policy="omit") / np.maximum(cnt, 1)
            rolled_dict[fname] = np.where(both & (cnt >= 100), r1 + r2, np.nan)
        else:
            raise ValueError(f"Unknown agg_op {op} for {fname}")
        feature_pos = FEATURES_V2.index(fname)
        rolled_store[feature_pos] = rolled_dict[fname]
        rolled_dict[fname] = rolled_store[feature_pos]
        if not phase2:
            rolled_store.flush()

    # Write output parquet aligned exclusively to active daily stock-days (>= start)
    tag = cutoff.replace(":", "")
    out_file = out_dir / f"minute_features_{tag}.parquet"
    tmp_file = out_dir / f"minute_features_{tag}.tmp"
    schema = pa.schema([
        ("datetime", pa.timestamp("ns")),
        ("instrument", pa.string()),
        *((f, pa.float32() if phase2 else pa.float64()) for f in FEATURES_V2),
    ])

    pub_days = 0
    encoding = dict(use_dictionary=["datetime", "instrument"], use_byte_stream_split=FEATURES_V2) if phase2 else {}
    with pq.ParquetWriter(tmp_file, schema, compression="zstd", **encoding) as writer:
        for pos, day in enumerate(calendar):
            if day < (publish_start if phase2 else start):
                continue
            cur = daily_groups.get(day)
            if cur is None:
                continue
            active_inst = np.sort(cur.instrument.unique())
            c_ids = instruments.get_indexer(active_inst)
            data_cols = {
                "datetime": np.repeat(np.datetime64(day, "ns"), len(active_inst)),
                "instrument": active_inst,
            }
            for fname in FEATURES_V2:
                values = rolled_dict[fname][pos, c_ids]
                data_cols[fname] = values.astype(np.float32) if phase2 else values
            table = pa.Table.from_pydict(data_cols, schema=schema)
            writer.write_table(table)
            pub_days += 1
    tmp_file.replace(out_file)

    # Regression check on SZ000001 2023-02-22 if included and cutoff == 15:00
    target_day = pd.Timestamp("2023-02-22")
    if not phase2 and cutoff == "15:00" and target_day in calendar and "SZ000001" in instruments:
        d_pos = calendar.get_loc(target_day)
        s_pos = instruments.get_loc("SZ000001")
        v1_vals = np.array([
            rolled_dict["neg_pv_corr_20"][d_pos, s_pos],
            rolled_dict["neg_rsj_5"][d_pos, s_pos],
            rolled_dict["volume_1030_1100_20"][d_pos, s_pos],
        ])
        expected = np.array([-0.019057485832812335, -0.06217388411354693, 0.1072563968269989])
        np.testing.assert_allclose(v1_vals, expected, atol=1e-8)
        print(f"Verified SZ000001@2023-02-22 v1 anchor exact match: {v1_vals}", flush=True)

    print(f"Published {len(FEATURES_V2)} features across {pub_days} trading days -> {out_file} ({time.time()-t0:.1f}s)", flush=True)
    return ewma_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cutoff", choices=["15:00", "14:45"], default="15:00")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--start-date", type=str, default=None, help="Optional YYYYMMDD filter for smoke testing")
    parser.add_argument("--end-date", type=str, default=None, help="Optional YYYYMMDD filter for smoke testing")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    export_catalog(Path(__file__).resolve().parents[1] / "configs" / "minute_factors_v2_catalog.json")
    prim_dir = args.out / f"primitives_{args.cutoff.replace(':', '')}"

    daily = read_daily(args.raw)
    if args.start_date:
        daily = daily[daily.datetime >= pd.Timestamp(args.start_date)]
    if args.end_date:
        daily = daily[daily.datetime <= pd.Timestamp(args.end_date)]

    paths = sorted(
        p for p in (args.raw / "1m_price").glob("[0-9]*/[0-9]*.parquet")
        if not p.name.startswith("._") and re.fullmatch(r"\d{8}", p.stem)
    )
    first = daily.datetime.min().strftime("%Y%m%d")
    last_daily = daily.datetime.max().strftime("%Y%m%d")
    warmup = [p for p in paths if p.stem < first][-40:]
    date_set = set(pd.DatetimeIndex(daily.datetime.unique()).strftime("%Y%m%d"))
    requested = sorted(d for d in date_set if first <= d <= min(paths[-1].stem, last_daily))
    by_date = {p.stem: p for p in paths}
    jobs = [(path, prim_dir / path.name) for path in [*warmup, *(by_date[d] for d in requested if d in by_date)]]

    run_primitive_pipeline(daily, jobs, prim_dir, args.cutoff, args.workers)
    roll_features_v2(daily, jobs, prim_dir, args.out, args.cutoff)


if __name__ == "__main__":
    main()
