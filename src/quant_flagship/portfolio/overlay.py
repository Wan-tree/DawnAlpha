"""Strictly causal Volatility-Targeting and Microstructure Liquidity-Crunch Tail-Risk Overlay."""
from pathlib import Path

import numpy as np
import pandas as pd


def build_causal_overlay_signals(
    intraday_panel_path: Path,
    bench_ret: pd.Series | None = None,
    start_load: str = "2013-09-01",
    end_load: str = "2026-04-10",
) -> pd.DataFrame:
    """Construct 100% strictly causal daily market volatility & panic indicators.

    Uses ONLY <= T-1 close cross-sectional statistics and <= T 09:45 morning cross-section.
    """
    cols = [
        "datetime", "instrument", "close_adj", "circ_mv_lag1",
        "limit_sell", "ret_to_0945", "paused",
    ]
    df = pd.read_parquet(
        intraday_panel_path,
        columns=cols,
        filters=[("datetime", ">=", pd.Timestamp(start_load)), ("datetime", "<=", pd.Timestamp(end_load))],
    )
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values(["instrument", "datetime"])
    g = df.groupby("instrument", sort=False)
    df["ret_1d"] = (df["close_adj"] / g["close_adj"].shift(1) - 1.0).clip(-0.22, 0.22)

    act = df[df["paused"] == 0].copy()
    ld_frac = act.groupby("datetime")["limit_sell"].mean()

    q30 = act.groupby("datetime")["circ_mv_lag1"].transform(lambda s: s.quantile(0.30))
    q70 = act.groupby("datetime")["circ_mv_lag1"].transform(lambda s: s.quantile(0.70))
    small_ret = act[act["circ_mv_lag1"] <= q30].groupby("datetime")["ret_1d"].mean()
    large_ret = act[act["circ_mv_lag1"] >= q70].groupby("datetime")["ret_1d"].mean()
    smb_1d = (small_ret - large_ret).fillna(0.0)
    smb_5d = (1.0 + smb_1d).rolling(5, min_periods=5).apply(np.prod, raw=True) - 1.0

    am_down_frac = act.groupby("datetime")["ret_to_0945"].apply(lambda s: float((s < 0).mean()))
    am_med_ret = act.groupby("datetime")["ret_to_0945"].median()

    b_full = act.groupby("datetime")["ret_1d"].mean().sort_index()
    b_comb = b_full.copy()
    if bench_ret is not None and len(bench_ret) > 0:
        common = bench_ret.index.intersection(b_comb.index)
        b_comb.loc[common] = bench_ret.loc[common]
    vol20_l1 = (b_comb.rolling(20, min_periods=10).std() * np.sqrt(252.0)).shift(1)
    vol60_l1 = (b_comb.rolling(60, min_periods=20).std() * np.sqrt(252.0)).shift(1)

    sig = pd.DataFrame({
        "vol20_l1": vol20_l1,
        "vol60_l1": vol60_l1,
        "ld_frac_l1": ld_frac.shift(1),
        "ld_q95_252_l1": ld_frac.rolling(252, min_periods=60).quantile(0.95).shift(1),
        "smb_5d_l1": smb_5d.shift(1),
        "am_down_frac_t": am_down_frac,
        "am_med_ret_t": am_med_ret,
    }).sort_index()

    sig["flag_ld"] = ((sig["ld_frac_l1"] >= 0.03) & (sig["ld_frac_l1"] >= sig["ld_q95_252_l1"])).astype(int)
    sig["flag_smb"] = (sig["smb_5d_l1"] <= -0.06).astype(int)
    sig["flag_am"] = ((sig["am_down_frac_t"] >= 0.85) & (sig["am_med_ret_t"] <= -0.02)).astype(int)
    sig["panic_count"] = sig["flag_ld"] + sig["flag_smb"] + sig["flag_am"]
    return sig


def compute_daily_overlay_exposure(
    overlay_mode: str,
    base_risk_degree: float,
    board20_cap: float | None,
    vol20_l1: float = 0.18,
    vol60_l1: float = 0.18,
    panic_count: int = 0,
) -> tuple[float, float | None]:
    """Compute target invested risk_degree and dynamic 20%-board cap for one trading day."""
    if overlay_mode == "none":
        return float(base_risk_degree), board20_cap

    v20 = float(vol20_l1) if np.isfinite(vol20_l1) else 0.18
    v60 = float(vol60_l1) if np.isfinite(vol60_l1) else 0.18
    v_eff = max(v20, v60, 0.08)

    l_vol = float(base_risk_degree)
    if overlay_mode in ("vol15", "vol18", "vol22", "dual18"):
        vt = 0.15 if overlay_mode == "vol15" else (0.22 if overlay_mode == "vol22" else 0.18)
        l_vol = float(np.clip(base_risk_degree * min(1.0, vt / v_eff), 0.35, base_risk_degree))

    l_panic = float(base_risk_degree)
    eff_b20 = board20_cap
    if overlay_mode in ("panic", "dual18"):
        if panic_count >= 2:
            l_panic = 0.40
            if eff_b20 is not None:
                eff_b20 = min(eff_b20, 0.25)
        elif panic_count == 1:
            l_panic = 0.65

    return min(l_vol, l_panic), eff_b20
