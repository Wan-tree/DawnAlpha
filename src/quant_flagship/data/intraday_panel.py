"""Build unified 17-year (2010-2026) causal intraday snapshot & execution panel for BOTH:
  - Late-session 14:45 strategy (<=14:45 8-col snapshot + 14:46-15:00 VWAP + official limits)
  - Morning strategies:
      * Morning A: T 15:00 -> T+1 09:31-09:45 (and 09:31-10:00) VWAP with causal pre-open window tradability
      * Morning B: T 09:45 (<=09:45 8-col morning snapshot) -> T 09:46-10:00 VWAP with causal pre-open window tradability

Single pass over <raw_dir>/1m_price/{2010..2026} (3,949 sessions).
Includes automatic 100x tail-perturbation causality assertions for BOTH 09:45 and 14:45 cutoffs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..config import PathConfig
from .minute_loader import FUSED_DAILY, RAW, check_minute_calendar, minute_paths
from .minute_factors_kernel import SLOTS_FULL

warnings.filterwarnings("ignore", category=RuntimeWarning)

READ_COLS = ["code", "trade_time", "open", "high", "low", "close", "vol", "amount"]
OUT_PATH = PathConfig.from_env().intraday_panel

SNAP_1445_COLS = [
    "ret_to_1445", "open0_1445", "kmid_1445", "klen_1445",
    "kup_1445", "klow_1445", "vwap0_1445", "vol_ratio20_1445",
]
SNAP_0945_COLS = [
    "open_gap", "ret_0930_0945", "ret_to_0945", "klen_0945",
    "vwap0_0945", "vol_ratio20_0945", "am_trend_eff_0945", "am_up_vol_share_0945",
]

SLOT_MAP = {t: i for i, t in enumerate(SLOTS_FULL)}  # 0=09:30, 1..15=09:31..09:45, 16..30=09:46..10:00, 226..240=14:46..15:00


def safe_div(num: np.ndarray, den: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(np.broadcast_shapes(num.shape, den.shape, mask.shape), np.nan, dtype=np.float64)
    good = mask & np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-12)
    np.divide(num, den, out=out, where=good)
    return out


def extract_one_day(job) -> tuple[pd.Timestamp, pd.DataFrame]:
    """Extract <=09:45, <=14:45 causal summaries and AM1/AM2/LATE execution windows for one session."""
    day, path, perturb_mode = job
    table = pq.ParquetFile(path).read(columns=READ_COLS, use_threads=False)
    codes = pc.dictionary_encode(table["code"].combine_chunks())
    raw_codes = codes.dictionary.to_pylist()
    times = pc.dictionary_encode(table["trade_time"].combine_chunks())
    prefix = day.strftime("%Y-%m-%d ")

    time_dict = times.dictionary.to_pylist()
    time_to_slot = np.array([
        SLOT_MAP.get(t[11:], -1) if isinstance(t, str) and t.startswith(prefix) else -1
        for t in time_dict
    ] + [-1], dtype=np.int16)

    keep_code_idx = []
    instruments = []
    for idx, c in enumerate(raw_codes):
        if isinstance(c, str) and len(c) == 9 and c[:6].isdigit() and c[6:] in (".SH", ".SZ") and c != "300114.SZ":
            keep_code_idx.append(idx)
            instruments.append(c[7:] + c[:6])
    n_stocks = len(instruments)
    if n_stocks == 0:
        return day, pd.DataFrame()

    code_remap = np.full(len(raw_codes) + 1, -1, dtype=np.int32)
    code_remap[keep_code_idx] = np.arange(n_stocks, dtype=np.int32)

    raw_rows = code_remap[codes.indices.fill_null(-1).to_numpy()]
    raw_slots = time_to_slot[times.indices.fill_null(-1).to_numpy()]
    selected = (raw_rows >= 0) & (raw_slots >= 0)
    rows = raw_rows[selected]
    slots = raw_slots[selected]

    shape = (n_stocks, 241)

    def make_grid(col):
        arr = np.full(shape, np.nan, dtype=np.float64)
        vals = table[col].to_numpy()[selected].astype(np.float64, copy=False)
        arr[rows, slots] = vals
        return arr

    O = make_grid("open")
    H = make_grid("high")
    L = make_grid("low")
    C = make_grid("close")
    V = make_grid("vol")
    A = make_grid("amount")

    if perturb_mode == "post_0945":
        for arr in (O, H, L, C, A):
            arr[:, 16:] *= 100.0
        V[:, 16:] *= 1.5
    elif perturb_mode == "post_1445":
        for arr in (O, H, L, C, A):
            arr[:, 226:] *= 100.0
        V[:, 226:] *= 1.5

    row_arange = np.arange(n_stocks)

    # ===== 1) Strictly causal <= 09:45 (ONLY slots 0..15) =====
    O_am = O[:, :16]
    H_am = H[:, :16]
    L_am = L[:, :16]
    C_am = C[:, :16]
    V_am = np.where(np.isfinite(V[:, :16]) & (V[:, :16] > 0), V[:, :16], 0.0)
    A_am = np.where(np.isfinite(A[:, :16]) & (A[:, :16] > 0), A[:, :16], 0.0)

    vol_0945 = V_am.sum(axis=1)
    amt_0945 = A_am.sum(axis=1)
    act_0945 = vol_0945 > 0

    vo_am = np.isfinite(O_am) & (O_am > 0)
    open_0930 = np.where(vo_am.any(axis=1), O_am[row_arange, np.argmax(vo_am, axis=1)], np.nan)
    vc_am = np.isfinite(C_am) & (C_am > 0)
    close_0945 = np.where(vc_am.any(axis=1), C_am[row_arange, 15 - np.argmax(vc_am[:, ::-1], axis=1)], np.nan)

    high_0945 = np.nanmax(np.where(np.isfinite(H_am) & (H_am > 0), H_am, np.nan), axis=1)
    low_0945 = np.nanmin(np.where(np.isfinite(L_am) & (L_am > 0), L_am, np.nan), axis=1)
    vwap_0945 = safe_div(amt_0945, vol_0945, act_0945)

    # Morning 1m path efficiency & up-bar volume share (strictly slots 1..15 vs prev slot close)
    c_clean = np.where(np.isfinite(C_am) & (C_am > 0), C_am, np.nan)
    dc = np.diff(c_clean, axis=1)  # shape (n_stocks, 15): slot k - slot k-1
    path_len = np.nansum(np.abs(dc), axis=1)
    net_move = close_0945 - open_0930
    am_trend_eff_0945 = safe_div(net_move, path_len, act_0945 & (path_len > 1e-12))

    # Up-bar volume share across slots 1..15 (slot close > slot open or > prev close)
    bar_up = (C_am[:, 1:] > O_am[:, 1:]) | ((C_am[:, 1:] == O_am[:, 1:]) & (dc > 0))
    v_1_15 = V_am[:, 1:]
    vol_up_am = np.where(bar_up, v_1_15, 0.0).sum(axis=1)
    vol_1_15_sum = v_1_15.sum(axis=1)
    am_up_vol_share_0945 = safe_div(vol_up_am, vol_1_15_sum, vol_1_15_sum > 0)

    # ===== 2) Execution Window AM1: 09:31-09:45 (slots 1..15) =====
    V_am1 = V_am[:, 1:]
    A_am1 = A_am[:, 1:]
    vol_am1 = V_am1.sum(axis=1)
    amt_am1 = A_am1.sum(axis=1)
    act_am1 = (vol_am1 > 0) & (amt_am1 > 0)
    vwap_am1 = safe_div(amt_am1, vol_am1, act_am1)
    # Only consider low/high on bars that ACTUALLY traded (vol > 0) to detect limit-lock accurately!
    tr_am1 = (V_am1 > 0) & (A_am1 > 0)
    low_am1 = np.nanmin(np.where(tr_am1 & np.isfinite(L[:, 1:16]) & (L[:, 1:16] > 0), L[:, 1:16], np.nan), axis=1)
    high_am1 = np.nanmax(np.where(tr_am1 & np.isfinite(H[:, 1:16]) & (H[:, 1:16] > 0), H[:, 1:16], np.nan), axis=1)

    # ===== 3) Execution Window AM2: 09:46-10:00 (slots 16..30) =====
    V_am2 = np.where(np.isfinite(V[:, 16:31]) & (V[:, 16:31] > 0), V[:, 16:31], 0.0)
    A_am2 = np.where(np.isfinite(A[:, 16:31]) & (A[:, 16:31] > 0), A[:, 16:31], 0.0)
    vol_am2 = V_am2.sum(axis=1)
    amt_am2 = A_am2.sum(axis=1)
    act_am2 = (vol_am2 > 0) & (amt_am2 > 0)
    vwap_am2 = safe_div(amt_am2, vol_am2, act_am2)
    tr_am2 = (V_am2 > 0) & (A_am2 > 0)
    low_am2 = np.nanmin(np.where(tr_am2 & np.isfinite(L[:, 16:31]) & (L[:, 16:31] > 0), L[:, 16:31], np.nan), axis=1)
    high_am2 = np.nanmax(np.where(tr_am2 & np.isfinite(H[:, 16:31]) & (H[:, 16:31] > 0), H[:, 16:31], np.nan), axis=1)

    # ===== 4) Strictly causal <= 14:45 (ONLY slots 0..225) =====
    O_1445 = O[:, :226]
    H_1445 = H[:, :226]
    L_1445 = L[:, :226]
    C_1445 = C[:, :226]
    V_1445 = np.where(np.isfinite(V[:, :226]) & (V[:, :226] > 0), V[:, :226], 0.0)
    A_1445 = np.where(np.isfinite(A[:, :226]) & (A[:, :226] > 0), A[:, :226], 0.0)

    vol_1445 = V_1445.sum(axis=1)
    amt_1445 = A_1445.sum(axis=1)
    act_1445 = vol_1445 > 0

    vo_1445 = np.isfinite(O_1445) & (O_1445 > 0)
    open_1445 = np.where(vo_1445.any(axis=1), O_1445[row_arange, np.argmax(vo_1445, axis=1)], np.nan)
    vc_1445 = np.isfinite(C_1445) & (C_1445 > 0)
    close_1445 = np.where(vc_1445.any(axis=1), C_1445[row_arange, 225 - np.argmax(vc_1445[:, ::-1], axis=1)], np.nan)
    high_1445 = np.nanmax(np.where(np.isfinite(H_1445) & (H_1445 > 0), H_1445, np.nan), axis=1)
    low_1445 = np.nanmin(np.where(np.isfinite(L_1445) & (L_1445 > 0), L_1445, np.nan), axis=1)
    vwap_1445 = safe_div(amt_1445, vol_1445, act_1445)

    # ===== 5) Execution Window LATE: 14:46-15:00 (slots 226..240) =====
    V_late = np.where(np.isfinite(V[:, 226:]) & (V[:, 226:] > 0), V[:, 226:], 0.0)
    A_late = np.where(np.isfinite(A[:, 226:]) & (A[:, 226:] > 0), A[:, 226:], 0.0)
    vol_late = V_late.sum(axis=1)
    amt_late = A_late.sum(axis=1)
    act_late = (vol_late > 0) & (amt_late > 0)
    vwap_late = safe_div(amt_late, vol_late, act_late)

    df = pd.DataFrame({
        "datetime": day,
        "instrument": instruments,
        # <=09:45 raw ingredients
        "open_0930_raw": open_0930.astype(np.float32),
        "close_0945_raw": close_0945.astype(np.float32),
        "high_0945_raw": high_0945.astype(np.float32),
        "low_0945_raw": low_0945.astype(np.float32),
        "vwap_0945_raw": vwap_0945.astype(np.float32),
        "amt_0945": amt_0945.astype(np.float32),
        "am_trend_eff_0945": am_trend_eff_0945.astype(np.float32),
        "am_up_vol_share_0945": am_up_vol_share_0945.astype(np.float32),
        # AM1: 09:31-09:45
        "vwap_0931_0945_raw": vwap_am1.astype(np.float32),
        "amt_0931_0945": amt_am1.astype(np.float32),
        "vol_0931_0945": vol_am1.astype(np.float32),
        "low_0931_0945_raw": low_am1.astype(np.float32),
        "high_0931_0945_raw": high_am1.astype(np.float32),
        # AM2: 09:46-10:00
        "vwap_0946_1000_raw": vwap_am2.astype(np.float32),
        "amt_0946_1000": amt_am2.astype(np.float32),
        "vol_0946_1000": vol_am2.astype(np.float32),
        "low_0946_1000_raw": low_am2.astype(np.float32),
        "high_0946_1000_raw": high_am2.astype(np.float32),
        # <=14:45 raw ingredients
        "open_1445_raw": open_1445.astype(np.float32),
        "close_1445_raw": close_1445.astype(np.float32),
        "high_1445_raw": high_1445.astype(np.float32),
        "low_1445_raw": low_1445.astype(np.float32),
        "vwap_1445_raw": vwap_1445.astype(np.float32),
        "amt_1445": amt_1445.astype(np.float32),
        # LATE: 14:46-15:00
        "vwap_1446_1500_raw": vwap_late.astype(np.float32),
        "amt_1446_1500": amt_late.astype(np.float32),
        "vol_1446_1500": vol_late.astype(np.float32),
    })
    return day, df


def verify_causality_invariance(sample_day: pd.Timestamp, sample_path: Path):
    """Hard assertion: 100x mutation of post-cutoff bars causes 0.00e+00 change to pre-cutoff features."""
    _, base = extract_one_day((sample_day, sample_path, None))
    _, p0945 = extract_one_day((sample_day, sample_path, "post_0945"))
    _, p1445 = extract_one_day((sample_day, sample_path, "post_1445"))

    am_cols = [
        "open_0930_raw", "close_0945_raw", "high_0945_raw", "low_0945_raw",
        "vwap_0945_raw", "amt_0945", "am_trend_eff_0945", "am_up_vol_share_0945",
        "vwap_0931_0945_raw", "amt_0931_0945", "vol_0931_0945", "low_0931_0945_raw", "high_0931_0945_raw",
    ]
    pd.testing.assert_frame_equal(
        base[["datetime", "instrument", *am_cols]],
        p0945[["datetime", "instrument", *am_cols]],
        check_exact=True,
    )
    # Verify AM2 really DID change (~66.7x)
    am2_ratio = np.nanmedian(p0945["vwap_0946_1000_raw"] / base["vwap_0946_1000_raw"])
    assert am2_ratio > 50.0, f"Perturbation did not affect 09:46-10:00: ratio={am2_ratio}"

    late_pre_cols = ["open_1445_raw", "close_1445_raw", "high_1445_raw", "low_1445_raw", "vwap_1445_raw", "amt_1445"]
    pd.testing.assert_frame_equal(
        base[["datetime", "instrument", *late_pre_cols]],
        p1445[["datetime", "instrument", *late_pre_cols]],
        check_exact=True,
    )
    late_ratio = np.nanmedian(p1445["vwap_1446_1500_raw"] / base["vwap_1446_1500_raw"])
    assert late_ratio > 50.0, f"Perturbation did not affect 14:46-15:00: ratio={late_ratio}"
    print(
        f"PASS causality invariance on {sample_day.date()} ({len(base):,} stocks): "
        f"max_0945_diff=0.0 (am2_ratio={am2_ratio:.1f}x), max_1445_diff=0.0 (late_ratio={late_ratio:.1f}x)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    t0 = time.time()
    paths = minute_paths(RAW)
    fused_cols = [
        "datetime", "instrument", "open", "close", "pre_close", "vol", "amount", "adj_factor",
        "circ_mv", "turnover_rate_f", "paused", "limit_buy", "limit_sell",
        "limit_up_price", "limit_down_price", "limit_up_price_asof_open", "limit_down_price_asof_open",
        "st_5pct_asof_open", "st_5pct_inferred", "board",
    ]
    print("Loading fused_daily_2010_2026...", flush=True)
    daily = pd.read_parquet(FUSED_DAILY, columns=fused_cols)
    daily["datetime"] = pd.to_datetime(daily["datetime"])
    check_minute_calendar(paths, daily["datetime"])

    # Run hard causality assertions before full scan
    sample_day = pd.Timestamp("2025-03-03")
    verify_causality_invariance(sample_day, paths[sample_day])

    # Single-pass parallel scan of all 3,949 trading days
    jobs = [(day, path, None) for day, path in paths.items()]
    print(f"Scanning {len(jobs)} minute sessions with {args.workers} workers...", flush=True)
    parts = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (day, df_day) in enumerate(pool.map(extract_one_day, jobs, chunksize=8), 1):
            if len(df_day) > 0:
                parts.append(df_day)
            if i % 400 == 0 or i == len(jobs):
                print(f"  Extracted {i}/{len(jobs)} days ({time.time() - t0:.1f}s)", flush=True)

    intra = pd.concat(parts, ignore_index=True)
    del parts

    # Restrict fused daily to minute coverage range & join cleanly on (datetime, instrument)
    min_d, max_d = min(paths), max(paths)
    daily = daily[(daily["datetime"] >= min_d) & (daily["datetime"] <= max_d)].copy()
    daily = daily.sort_values(["instrument", "datetime"])

    # Compute strictly causal T-1 20-day daily amount (yuan = amount_k * 1000) & T-1 circ_mv
    g_d = daily.groupby("instrument", sort=False)
    daily["daily_amt_yuan"] = (daily["amount"] * 1000.0).astype(np.float64)
    daily["amt20_lag1_yuan"] = g_d["daily_amt_yuan"].transform(
        lambda s: s.rolling(20, min_periods=5).mean().shift(1)
    ).astype(np.float32)
    daily["circ_mv_lag1"] = g_d["circ_mv"].shift(1).astype(np.float32)

    panel = daily.merge(intra, on=["datetime", "instrument"], how="left", validate="one_to_one")
    del daily, intra

    # --- Compute causal <=09:45 snapshot features (8 cols) ---
    pc_arr = panel["pre_close"].to_numpy(dtype=np.float64)
    o0 = panel["open_0930_raw"].to_numpy(dtype=np.float64)
    c0945 = panel["close_0945_raw"].to_numpy(dtype=np.float64)
    h0945 = panel["high_0945_raw"].to_numpy(dtype=np.float64)
    l0945 = panel["low_0945_raw"].to_numpy(dtype=np.float64)
    v0945 = panel["vwap_0945_raw"].to_numpy(dtype=np.float64)
    a0945 = panel["amt_0945"].to_numpy(dtype=np.float64)
    amt20_l1 = panel["amt20_lag1_yuan"].to_numpy(dtype=np.float64)

    ok_am = (panel["paused"].to_numpy() == 0) & np.isfinite(o0) & (o0 > 0) & np.isfinite(c0945) & (c0945 > 0)
    panel["open_gap"] = safe_div(o0 - pc_arr, pc_arr, ok_am & (pc_arr > 0)).astype(np.float32)
    panel["ret_0930_0945"] = safe_div(c0945 - o0, o0, ok_am).astype(np.float32)
    panel["ret_to_0945"] = safe_div(c0945 - pc_arr, pc_arr, ok_am & (pc_arr > 0)).astype(np.float32)
    panel["klen_0945"] = safe_div(h0945 - l0945, o0, ok_am).astype(np.float32)
    panel["vwap0_0945"] = safe_div(v0945, c0945, ok_am).astype(np.float32)
    panel["vol_ratio20_0945"] = safe_div(a0945, amt20_l1, ok_am & (amt20_l1 > 0)).astype(np.float32)

    # --- Compute causal <=14:45 snapshot features (8 cols, matching Phase 1 Clean exact definitions) ---
    o1445 = panel["open_1445_raw"].to_numpy(dtype=np.float64)
    c1445 = panel["close_1445_raw"].to_numpy(dtype=np.float64)
    h1445 = panel["high_1445_raw"].to_numpy(dtype=np.float64)
    l1445 = panel["low_1445_raw"].to_numpy(dtype=np.float64)
    v1445 = panel["vwap_1445_raw"].to_numpy(dtype=np.float64)
    a1445 = panel["amt_1445"].to_numpy(dtype=np.float64)

    ok_pm = (panel["paused"].to_numpy() == 0) & np.isfinite(o1445) & (o1445 > 0) & np.isfinite(c1445) & (c1445 > 0)
    panel["ret_to_1445"] = safe_div(c1445 - pc_arr, pc_arr, ok_pm & (pc_arr > 0)).astype(np.float32)
    panel["open0_1445"] = safe_div(o1445, c1445, ok_pm).astype(np.float32)
    panel["kmid_1445"] = safe_div(c1445 - o1445, o1445, ok_pm).astype(np.float32)
    panel["klen_1445"] = safe_div(h1445 - l1445, o1445, ok_pm).astype(np.float32)
    panel["kup_1445"] = safe_div(h1445 - np.maximum(o1445, c1445), o1445, ok_pm).astype(np.float32)
    panel["klow_1445"] = safe_div(np.minimum(o1445, c1445) - l1445, o1445, ok_pm).astype(np.float32)
    panel["vwap0_1445"] = safe_div(v1445, c1445, ok_pm).astype(np.float32)
    panel["vol_ratio20_1445"] = safe_div(a1445, amt20_l1, ok_pm & (amt20_l1 > 0)).astype(np.float32)

    # --- Adjusted execution VWAPs & combined AM 09:31-10:00 ---
    adj = panel["adj_factor"].to_numpy(dtype=np.float64)
    paused = panel["paused"].to_numpy() == 1
    panel["open_adj"] = np.where(~paused, panel["open"].to_numpy(dtype=np.float64) * adj, np.nan).astype(np.float64)
    panel["close_adj"] = np.where(~paused, panel["close"].to_numpy(dtype=np.float64) * adj, np.nan).astype(np.float64)

    panel["vwap_0931_0945_adj"] = np.where(~paused, panel["vwap_0931_0945_raw"].to_numpy(dtype=np.float64) * adj, np.nan)
    panel["vwap_0946_1000_adj"] = np.where(~paused, panel["vwap_0946_1000_raw"].to_numpy(dtype=np.float64) * adj, np.nan)
    panel["vwap_1446_1500_adj"] = np.where(~paused, panel["vwap_1446_1500_raw"].to_numpy(dtype=np.float64) * adj, np.nan)

    vol_am30 = panel["vol_0931_0945"].fillna(0).to_numpy(dtype=np.float64) + panel["vol_0946_1000"].fillna(0).to_numpy(dtype=np.float64)
    amt_am30 = panel["amt_0931_0945"].fillna(0).to_numpy(dtype=np.float64) + panel["amt_0946_1000"].fillna(0).to_numpy(dtype=np.float64)
    vwap_am30_raw = safe_div(amt_am30, vol_am30, (~paused) & (vol_am30 > 0) & (amt_am30 > 0))
    low_am30 = np.fmin(panel["low_0931_0945_raw"].to_numpy(dtype=np.float64), panel["low_0946_1000_raw"].to_numpy(dtype=np.float64))
    high_am30 = np.fmax(panel["high_0931_0945_raw"].to_numpy(dtype=np.float64), panel["high_0946_1000_raw"].to_numpy(dtype=np.float64))
    panel["amt_0931_1000"] = amt_am30.astype(np.float32)
    panel["vol_0931_1000"] = vol_am30.astype(np.float32)
    panel["vwap_0931_1000_raw"] = vwap_am30_raw.astype(np.float32)
    panel["vwap_0931_1000_adj"] = (vwap_am30_raw * adj).astype(np.float64)

    # --- Per-window STRICTLY CAUSAL tradability flags ---
    # Morning windows NEVER use 15:00 closing limit_status! They use limit_*_price_asof_open + window traded low/high!
    lu_open = panel["limit_up_price_asof_open"].to_numpy(dtype=np.float64)
    ld_open = panel["limit_down_price_asof_open"].to_numpy(dtype=np.float64)

    def window_limit_flags(vol_w, amt_w, low_w, high_w):
        no_trade = paused | (~np.isfinite(vol_w)) | (vol_w <= 0) | (~np.isfinite(amt_w)) | (amt_w <= 0)
        locked_up = np.isfinite(lu_open) & ((~np.isfinite(low_w)) | (low_w >= lu_open - 0.005))
        locked_dn = np.isfinite(ld_open) & ((~np.isfinite(high_w)) | (high_w <= ld_open + 0.005))
        return (no_trade | locked_up).astype(np.int8), (no_trade | locked_dn).astype(np.int8)

    lb_am1, ls_am1 = window_limit_flags(
        panel["vol_0931_0945"].to_numpy(dtype=np.float64),
        panel["amt_0931_0945"].to_numpy(dtype=np.float64),
        panel["low_0931_0945_raw"].to_numpy(dtype=np.float64),
        panel["high_0931_0945_raw"].to_numpy(dtype=np.float64),
    )
    lb_am2, ls_am2 = window_limit_flags(
        panel["vol_0946_1000"].to_numpy(dtype=np.float64),
        panel["amt_0946_1000"].to_numpy(dtype=np.float64),
        panel["low_0946_1000_raw"].to_numpy(dtype=np.float64),
        panel["high_0946_1000_raw"].to_numpy(dtype=np.float64),
    )
    lb_am30, ls_am30 = window_limit_flags(vol_am30, amt_am30, low_am30, high_am30)

    panel["limit_buy_0931_0945"] = lb_am1
    panel["limit_sell_0931_0945"] = ls_am1
    panel["limit_buy_0946_1000"] = lb_am2
    panel["limit_sell_0946_1000"] = ls_am2
    panel["limit_buy_0931_1000"] = lb_am30
    panel["limit_sell_0931_1000"] = ls_am30

    # Late-session 14:46-15:00 uses exact official closing limit_buy/limit_sell + late window vol > 0
    no_late = paused | (~np.isfinite(panel["vol_1446_1500"])) | (panel["vol_1446_1500"] <= 0) | (~np.isfinite(panel["amt_1446_1500"])) | (panel["amt_1446_1500"] <= 0)
    panel["limit_buy_late_official"] = (no_late | (panel["limit_buy"] >= 1)).astype(np.int8)
    panel["limit_sell_late_official"] = (no_late | (panel["limit_sell"] >= 1)).astype(np.int8)

    # --- Forward 1-day execution labels (strictly consecutive exchange trading days!) ---
    panel = panel.sort_values(["instrument", "datetime"]).reset_index(drop=True)
    cal = pd.DatetimeIndex(sorted(panel["datetime"].unique()))
    next1_map = pd.Series(pd.Series(cal).shift(-1).to_numpy(), index=cal)
    next2_map = pd.Series(pd.Series(cal).shift(-2).to_numpy(), index=cal)

    g = panel.groupby("instrument", sort=False)
    dt_next1 = g["datetime"].shift(-1)
    dt_next2 = g["datetime"].shift(-2)
    exp_next1 = pd.Series(next1_map.reindex(panel["datetime"]).to_numpy(), index=panel.index)
    exp_next2 = pd.Series(next2_map.reindex(panel["datetime"]).to_numpy(), index=panel.index)
    consec1 = dt_next1.eq(exp_next1)
    consec12 = consec1 & dt_next2.eq(exp_next2)

    def fwd_ret(col, shift_start, shift_end, mask_ok):
        p0 = panel[col] if shift_start == 0 else g[col].shift(-shift_start)
        p1 = g[col].shift(-shift_end)
        r = p1 / p0 - 1.0
        return np.where(mask_ok & np.isfinite(p0) & (p0 > 0) & np.isfinite(p1) & (p1 > 0), r, np.nan).astype(np.float32)

    panel["label_1446_1d"] = fwd_ret("vwap_1446_1500_adj", 0, 1, consec1)
    panel["label_0946_1d"] = fwd_ret("vwap_0946_1000_adj", 0, 1, consec1)
    panel["label_am15_next1d"] = fwd_ret("vwap_0931_0945_adj", 1, 2, consec12)
    panel["label_am30_next1d"] = fwd_ret("vwap_0931_1000_adj", 1, 2, consec12)

    p_on1 = g["open_adj"].shift(-1)
    p_l0 = panel["vwap_1446_1500_adj"]
    panel["label_overnight_1446"] = np.where(
        consec1 & np.isfinite(p_l0) & (p_l0 > 0) & np.isfinite(p_on1) & (p_on1 > 0),
        p_on1 / p_l0 - 1.0,
        np.nan,
    ).astype(np.float32)

    # Next-day unbuyable flags for Morning A (signal at T 15:00 -> executes T+1 morning)
    next_lb_am1 = g["limit_buy_0931_0945"].shift(-1).fillna(1).astype(np.int8)
    next_lb_am30 = g["limit_buy_0931_1000"].shift(-1).fillna(1).astype(np.int8)
    panel["unbuyable_next_am15"] = np.where(consec1, next_lb_am1, 1).astype(np.int8)
    panel["unbuyable_next_am30"] = np.where(consec1, next_lb_am30, 1).astype(np.int8)

    # Drop raw intermediate columns we no longer need to keep file super compact
    drop_raw = [
        "open_0930_raw", "high_0945_raw", "low_0945_raw", "vwap_0945_raw",
        "open_1445_raw", "high_1445_raw", "low_1445_raw", "vwap_1445_raw",
        "low_0931_0945_raw", "high_0931_0945_raw", "low_0946_1000_raw", "high_0946_1000_raw",
        "amt_0945", "amt_1445",
    ]
    panel = panel.drop(columns=drop_raw)
    panel = panel.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    if panel.duplicated(["datetime", "instrument"]).any():
        raise ValueError("Duplicate intraday panel keys")
    for col in panel.select_dtypes(include="floating"):
        if np.isinf(panel[col].to_numpy()).any():
            raise ValueError(f"Infinite values in intraday panel column {col}")

    active = panel["paused"].eq(0)
    paired = active.copy()
    for col in ("vwap_0931_0945_adj", "vwap_0946_1000_adj", "vwap_1446_1500_adj"):
        paired &= panel[col].gt(0)
    if not paired.any():
        raise ValueError("No active stock-days traded in all three execution windows")
    paired_rates = panel.loc[paired, ["limit_buy_0931_0945", "limit_buy_0946_1000", "limit_buy"]].mean()
    print(f"  Paired positive-VWAP stock-days: {int(paired.sum()):,}; buy-block rates {paired_rates.to_dict()}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".parquet.tmp")
    panel.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(args.out)

    # Sanity stats
    am1_lock_pct = float(panel.loc[panel["paused"] == 0, "limit_buy_0931_0945"].mean() * 100.0)
    am2_lock_pct = float(panel.loc[panel["paused"] == 0, "limit_buy_0946_1000"].mean() * 100.0)
    late_lock_pct = float(panel.loc[panel["paused"] == 0, "limit_buy_late_official"].mean() * 100.0)
    print(
        f"\nPublished {args.out}: {len(panel):,} rows x {len(panel.columns)} cols ({args.out.stat().st_size/1e9:.2f} GB) "
        f"in {(time.time() - t0)/60:.1f} min\n"
        f"  Active unbuyable rates: 09:31-09:45={am1_lock_pct:.2f}%, 09:46-10:00={am2_lock_pct:.2f}%, 14:46-15:00={late_lock_pct:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
