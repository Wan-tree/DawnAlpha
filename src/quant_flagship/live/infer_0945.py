"""Daily 09:45 Live / Paper-Trading Inference & Rebalance Engine (QMT / Ptrade ready).

Workflow on trading day T at 09:45:05:
  1. Load the trained multi-horizon FoldModelBundle (1d, 3d, 5d FastDEnsemble boosters + medians).
  2. Assemble T's 72 causal features (T-1 Alpha42 + T-1 Style2 + T <=09:45 Snap8 + T-1 Dynamic Minute20)
     either from an external live snapshot CSV/Parquet OR directly from the local interim data foundation.
  3. Score 1d/3d/5d, cross-sectionally Z-score, and blend via Prior (50/30/20) or CausalCV weights.
  4. Build strictly causal T-1 60-day Barra-style PIT Shenwan L1 Hybrid Risk Model + optional VolTarget overlay.
  5. Solve the daily Hybrid Convex QP respecting current holdings, A-share T+1 (`hold_days >= 1`),
     limit-up/down tradability, 20%-board cap, PIT Shenwan industry box, and 100-share board-lot rounding.
  6. Export `target_weights.csv`, `rebalance_orders.csv` (SELL first, then BUY), and `rebalance_summary.json`.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ALPHA42_COLS, BOARD20_PREFIXES, SNAP_0945_COLS, STYLE_LAG1_COLS, PathConfig, StrategyConfig
from ..data.pit_industry import build_pit_industry_panel, lookup_pit_industry_asof
from ..models.double_ensemble import FoldModelBundle, load_fold_bundle
from ..portfolio.optimizer import select_candidates_with_industry_coverage, solve_daily_hybrid_qp
from ..portfolio.overlay import build_causal_overlay_signals, compute_daily_overlay_exposure
from ..portfolio.risk_model import build_causal_return_matrix, build_hybrid_risk_factors, build_stat_active_risk_factors


@dataclass
class LiveRebalanceResult:
    trade_date: str
    preset: str
    target_weights: pd.DataFrame
    rebalance_orders: pd.DataFrame
    summary: dict
    output_dir: Path


def load_holdings_csv(holdings_csv: Path | None) -> tuple[dict[str, float], dict[str, int]]:
    """Read current holdings CSV (`instrument, shares[, hold_days]`). Returns (shares_map, hold_days_map)."""
    if holdings_csv is None:
        return {}, {}
    df = pd.read_csv(holdings_csv)
    if df.empty:
        return {}, {}
    req = {"instrument", "shares"}
    if not req.issubset(df.columns):
        raise ValueError(f"Holdings CSV must contain columns {sorted(req)}, got {list(df.columns)}")
    shares_map: dict[str, float] = {}
    hold_days_map: dict[str, int] = {}
    for _, row in df.iterrows():
        inst = str(row["instrument"]).strip().upper()
        sh = float(row["shares"])
        if sh > 0:
            shares_map[inst] = sh
            hold_days_map[inst] = int(row["hold_days"]) if "hold_days" in df.columns and pd.notna(row["hold_days"]) else 1
    return shares_map, hold_days_map


def build_snapshot_from_interim(
    paths: PathConfig,
    bundle: FoldModelBundle,
    trade_date: str,
) -> pd.DataFrame:
    """Assemble one trading day's 72 causal features + execution metadata from local interim parquet tables."""
    dt = pd.Timestamp(trade_date)
    lookback = dt - pd.Timedelta(days=15)
    filters = [("datetime", ">=", lookback), ("datetime", "<=", dt)]

    # 1) Intraday panel (same-day <=09:45 snapshot, prices, limits, INST_CLEAN mask)
    panel_cols = [
        "datetime", "instrument", "paused", "close_0945_raw", "vwap_0946_1000_adj", "close_adj",
        "amt20_lag1_yuan", "circ_mv_lag1", "turnover_rate_f", "st_5pct_asof_open",
        "limit_buy_0946_1000", "limit_sell_0946_1000", "amt_0946_1000",
        *SNAP_0945_COLS,
    ]
    p_df = pd.read_parquet(paths.intraday_panel, columns=panel_cols, filters=filters)
    p_df["datetime"] = pd.to_datetime(p_df["datetime"])
    p_df = p_df.sort_values(["instrument", "datetime"])
    g_p = p_df.groupby("instrument", sort=False)
    p_df["log_circ_mv_lag1"] = np.log1p(p_df["circ_mv_lag1"].clip(lower=0)).astype(np.float32)
    p_df["turnover_rate_f_lag1"] = g_p["turnover_rate_f"].shift(1).astype(np.float32)
    p_df["am2_amt20_lag1"] = g_p["amt_0946_1000"].transform(
        lambda s: s.rolling(20, min_periods=5).median().shift(1)
    ).astype(np.float32)

    p_day = p_df[(p_df["datetime"] == dt) & (p_df["paused"] == 0)].copy()
    if p_day.empty:
        raise ValueError(f"No active stocks found in intraday panel for trade_date={trade_date}")

    q20 = float(p_day["amt20_lag1_yuan"].quantile(0.20))
    q10 = float(p_day["circ_mv_lag1"].quantile(0.10))
    p_day["is_inst_clean"] = (
        (p_day["amt20_lag1_yuan"] >= q20).fillna(False)
        & (p_day["circ_mv_lag1"] >= q10).fillna(False)
        & (p_day["close_0945_raw"] >= 2.0).fillna(False)
        & (p_day["st_5pct_asof_open"] == 0).fillna(True)
    )
    p_day["price_0945"] = p_day["close_0945_raw"].astype(np.float64)
    p_day["can_buy"] = (p_day["price_0945"] > 0) & (p_day["limit_buy_0946_1000"].fillna(1) < 0.5) & p_day["is_inst_clean"]
    p_day["can_sell"] = (p_day["price_0945"] > 0) & (p_day["limit_sell_0946_1000"].fillna(1) < 0.5)
    p_day = p_day.set_index("instrument")

    # 2) Lag-1 Alpha42 daily features (strictly T-1!)
    a_df = pd.read_parquet(paths.alpha158, columns=["datetime", "instrument", *ALPHA42_COLS], filters=filters)
    a_df["datetime"] = pd.to_datetime(a_df["datetime"])
    a_prev = a_df[a_df["datetime"] < dt].sort_values(["instrument", "datetime"]).groupby("instrument").last()

    # 3) Lag-1 selected 20 minute features (strictly T-1!)
    sel_min = bundle.selected_minute_cols
    m_df = pd.read_parquet(paths.minute_features, columns=["datetime", "instrument", *sel_min], filters=filters)
    m_df["datetime"] = pd.to_datetime(m_df["datetime"])
    m_prev = m_df[m_df["datetime"] < dt].sort_values(["instrument", "datetime"]).groupby("instrument").last()

    common = p_day.index.intersection(a_prev.index).intersection(m_prev.index)
    snap = pd.concat([
        a_prev.loc[common, ALPHA42_COLS].astype(np.float32),
        p_day.loc[common, [*STYLE_LAG1_COLS, *SNAP_0945_COLS]].astype(np.float32),
        m_prev.loc[common, sel_min].astype(np.float32),
        p_day.loc[common, ["price_0945", "can_buy", "can_sell", "is_inst_clean", "am2_amt20_lag1"]],
    ], axis=1)
    snap.index.name = "instrument"

    if paths.pit_industry.exists():
        pit_df = pd.read_parquet(paths.pit_industry, columns=["instrument", "start_date", "sw_l1_name"])
        pit_df["start_date"] = pd.to_datetime(pit_df["start_date"])
        ind_map = lookup_pit_industry_asof(pit_df, dt, list(snap.index))
        snap["sw_l1_name"] = [ind_map.get(st, "SW_UNKNOWN") for st in snap.index]
    else:
        snap["sw_l1_name"] = "SW_UNKNOWN"
    return snap


def generate_0945_rebalance(
    bundle: FoldModelBundle | Path,
    snapshot_df: pd.DataFrame,
    cfg: StrategyConfig,
    *,
    trade_date: str,
    holdings_shares: dict[str, float] | None = None,
    hold_days: dict[str, int] | None = None,
    cash_yuan: float | None = None,
    total_nav_yuan: float = 10_000_000.0,
    active_ret_history: pd.DataFrame | None = None,
    ind_ret_history: pd.DataFrame | None = None,
    overlay_vol20_l1: float | None = None,
    overlay_vol60_l1: float | None = None,
    overlay_panic_count: int = 0,
    lot_size: int = 100,
    min_order_yuan: float = 2000.0,
    output_dir: Path | None = None,
    num_threads: int = 4,
) -> LiveRebalanceResult:
    """Execute one-day 09:45 model scoring + Hybrid Convex QP + 100-share board-lot order generation."""
    if not isinstance(bundle, FoldModelBundle):
        bundle = load_fold_bundle(Path(bundle))

    snap = snapshot_df.copy()
    if "instrument" in snap.columns:
        snap = snap.set_index("instrument")
    snap.index = snap.index.astype(str).str.strip().str.upper()

    # 1. Score 1d/3d/5d and blend
    blend_weights = cfg.prior_weights if cfg.blend_mode == "prior" else bundle.blend_weights
    if cfg.blend_mode == "1d":
        blend_weights = (1.0, 0.0, 0.0)
    elif cfg.blend_mode == "3d":
        blend_weights = (0.0, 1.0, 0.0)
    elif cfg.blend_mode == "5d":
        blend_weights = (0.0, 0.0, 1.0)

    scored = bundle.predict_blended(snap, weights=blend_weights, num_threads=num_threads)
    sig = scored["score"].dropna()
    ind_today = snap["sw_l1_name"].fillna("SW_UNKNOWN").to_dict() if "sw_l1_name" in snap.columns else {}

    if cfg.alpha_ind_neutral and ind_today:
        s_df = pd.DataFrame({"s": sig})
        s_df["ind"] = [ind_today.get(st, "SW_UNKNOWN") for st in s_df.index]
        g_i = s_df.groupby("ind")["s"]
        cnt_i = g_i.transform("count")
        mu_i = g_i.transform("mean")
        sd_i = g_i.transform("std").fillna(1.0)
        g_mu, g_sd = float(sig.mean()), float(sig.std()) + 1e-12
        z_raw = np.where(cnt_i >= 5, (s_df["s"] - mu_i) / (sd_i + 1e-12), (s_df["s"] - g_mu) / g_sd)
        z_all = pd.Series(z_raw, index=s_df.index).clip(-3.0, 3.0)
    else:
        z_all = ((sig - float(sig.mean())) / (float(sig.std()) + 1e-12)).clip(-3.0, 3.0)

    # 2. Portfolio NAV & current weights at 09:45 mark price
    holdings = {k.upper(): float(v) for k, v in (holdings_shares or {}).items() if float(v) > 0}
    h_days = {k.upper(): int(v) for k, v in (hold_days or {}).items()}
    px_map = snap["price_0945"].to_dict()
    cb_map = snap["can_buy"].astype(bool).to_dict() if "can_buy" in snap.columns else {st: True for st in snap.index}
    cs_map = snap["can_sell"].astype(bool).to_dict() if "can_sell" in snap.columns else {st: True for st in snap.index}
    inst_map = snap["is_inst_clean"].astype(bool).to_dict() if "is_inst_clean" in snap.columns else {st: True for st in snap.index}
    liq_map = snap["am2_amt20_lag1"].to_dict() if "am2_amt20_lag1" in snap.columns else {}

    held_val = sum(sh * float(px_map.get(st, 0.0)) for st, sh in holdings.items() if np.isfinite(px_map.get(st, np.nan)))
    if cash_yuan is None:
        nav = max(float(total_nav_yuan), held_val)
        cash = max(nav - held_val, 0.0)
    else:
        cash = float(cash_yuan)
        nav = held_val + cash
    if nav <= 0:
        raise ValueError(f"Non-positive portfolio NAV ({nav}). Provide --total-nav or --cash.")

    # 3. Causal Overlay Exposure
    day_risk_deg, day_b20_cap = compute_daily_overlay_exposure(
        cfg.overlay_mode,
        cfg.base_risk_degree,
        cfg.board20_cap,
        vol20_l1=0.18 if overlay_vol20_l1 is None else float(overlay_vol20_l1),
        vol60_l1=0.18 if overlay_vol60_l1 is None else float(overlay_vol60_l1),
        panic_count=int(overlay_panic_count),
    )

    # 4. Candidate Selection + Risk Model + Hybrid Convex QP
    held_list = sorted(holdings.keys())
    held_set = set(held_list)
    use_ind = bool(cfg.use_industry_risk and len(set(ind_today.values()) - {"SW_UNKNOWN"}) > 1)

    def _buyable(st: str) -> bool:
        p = px_map.get(st, np.nan)
        return (p is not None) and np.isfinite(p) and (p > 0) and bool(cb_map.get(st, False)) and bool(inst_map.get(st, True))

    cand_list = select_candidates_with_industry_coverage(
        z_all=z_all,
        held_set=held_set,
        buyable_fn=_buyable,
        ind_today=ind_today,
        cand_top_m=cfg.cand_top_m,
        ensure_industry_coverage=bool(use_ind and cfg.ind_dev_cap is not None),
    )
    univ = held_list + cand_list
    n_u = len(univ)

    w_prev = np.array([holdings.get(st, 0.0) * float(px_map.get(st, 0.0)) / nav for st in univ], dtype=np.float64)
    z_u = np.array([float(z_all.get(st, -1.0)) for st in univ], dtype=np.float64)
    alpha_u = z_u * (cfg.alpha_scale_bp / 10000.0)

    can_buy = np.zeros(n_u, dtype=bool)
    can_sell = np.zeros(n_u, dtype=bool)
    is_b20 = np.zeros(n_u, dtype=bool)
    is_unk = np.zeros(n_u, dtype=bool)
    max_tr_liq = np.full(n_u, 1.0, dtype=np.float64) if cfg.liq_aum_yuan is not None else None

    for k, st in enumerate(univ):
        p = px_map.get(st, np.nan)
        p_ok = (p is not None) and np.isfinite(p) and (p > 0)
        can_buy[k] = p_ok and bool(cb_map.get(st, False)) and bool(inst_map.get(st, True))
        can_sell[k] = p_ok and bool(cs_map.get(st, False)) and (h_days.get(st, 1) >= 1)
        is_b20[k] = st.startswith(BOARD20_PREFIXES)
        is_unk[k] = ind_today.get(st, "SW_UNKNOWN") == "SW_UNKNOWN"
        if cfg.liq_aum_yuan is not None and max_tr_liq is not None:
            am_liq = liq_map.get(st, np.nan)
            if am_liq is not None and np.isfinite(am_liq) and am_liq > 0:
                max_tr_liq[k] = min(cfg.w_max, float(am_liq) * cfg.liq_part_rate / cfg.liq_aum_yuan)
            else:
                max_tr_liq[k] = 0.0

    # Benchmark industry weights across today's INST_CLEAN pool
    ic_inds = [ind_today.get(st, "SW_UNKNOWN") for st in snap.index if inst_map.get(st, False)]
    if ic_inds:
        b_ind_w = pd.Series(ic_inds).value_counts(normalize=True).to_dict()
    else:
        b_ind_w = {}

    # Risk model construction (strictly < trade_date)
    if active_ret_history is not None and len(active_ret_history) >= 10:
        dt_ts = pd.Timestamp(trade_date)
        hist = active_ret_history.loc[active_ret_history.index < dt_ts].tail(cfg.risk_window)
        sub_ret = np.zeros((len(hist), n_u), dtype=np.float32)
        for k, st in enumerate(univ):
            if st in hist.columns:
                sub_ret[:, k] = hist[st].to_numpy(dtype=np.float32)
    else:
        # Lightweight diagonal fallback when no 60d historical return table is passed
        sub_ret = np.zeros((2, n_u), dtype=np.float32)

    if use_ind:
        univ_inds = [ind_today.get(st, "SW_UNKNOWN") for st in univ]
        ind_list = sorted(set(b_ind_w.keys()) | set(univ_inds))
        ind_to_j = {nm: j for j, nm in enumerate(ind_list)}
        m_ind = len(ind_list)
        H_mat = np.zeros((n_u, m_ind), dtype=np.float64)
        for k, nm in enumerate(univ_inds):
            H_mat[k, ind_to_j[nm]] = 1.0
        w_bench_vec = np.array([float(b_ind_w.get(nm, 0.0)) for nm in ind_list], dtype=np.float64)

        if ind_ret_history is not None and len(ind_ret_history) >= 10:
            dt_ts = pd.Timestamp(trade_date)
            ih = ind_ret_history.loc[ind_ret_history.index < dt_ts].tail(cfg.risk_window)
            ind_sub = np.zeros((len(ih), m_ind), dtype=np.float32)
            for j, nm in enumerate(ind_list):
                if nm in ih.columns:
                    ind_sub[:, j] = ih[nm].to_numpy(dtype=np.float32)
            t_min = min(sub_ret.shape[0], ind_sub.shape[0])
            L_ind, F_half, d_half = build_hybrid_risk_factors(
                sub_ret[-t_min:], ind_sub[-t_min:], H_mat, n_resid_factors=8, shrink=0.20,
            )
        else:
            L_ind = 0.015 * np.eye(m_ind, dtype=np.float64)
            F_half = np.zeros((1, n_u), dtype=np.float64)
            d_half = np.full(n_u, 0.02, dtype=np.float64)
    else:
        L_ind, H_mat, w_bench_vec = None, None, None
        if sub_ret.shape[0] >= 10:
            F_half, d_half = build_stat_active_risk_factors(sub_ret, n_factors=10, shrink=0.20)
        else:
            F_half = np.zeros((1, n_u), dtype=np.float64)
            d_half = np.full(n_u, 0.02, dtype=np.float64)

    eff_to_cap = 1.0 if len(holdings) == 0 else cfg.turnover_cap
    w_target = solve_daily_hybrid_qp(
        alpha=alpha_u,
        w_prev=w_prev,
        L_ind=L_ind,
        H_mat=H_mat,
        w_bench_ind=w_bench_vec,
        F_half=F_half,
        d_half=d_half,
        can_buy=can_buy,
        can_sell=can_sell,
        is_board20=is_b20,
        is_unknown_ind=is_unk if use_ind else None,
        max_trade_liq=max_tr_liq,
        w_max=cfg.w_max,
        risk_degree=day_risk_deg,
        lambda_risk=cfg.lambda_risk,
        c_buy=cfg.open_cost,
        c_sell=cfg.close_cost,
        turnover_cap=eff_to_cap,
        board20_cap=day_b20_cap,
        ind_dev_cap=cfg.ind_dev_cap if use_ind else None,
    )

    # 5. Build target_weights DataFrame & 100-share board-lot rebalance_orders DataFrame
    tw_rows = []
    ord_rows = []
    for k, st in enumerate(univ):
        wp = float(w_prev[k])
        wt = float(w_target[k])
        dw = wt - wp
        px = float(px_map.get(st, np.nan))
        if wp <= 1e-6 and wt <= 1e-6:
            continue
        cur_sh = float(holdings.get(st, 0.0))
        tgt_val = wt * nav
        raw_tgt_sh = tgt_val / px if (np.isfinite(px) and px > 0) else cur_sh
        # Round to A-share board lots (100 shares); allow full liquidation of odd lots on full exit
        if wt <= 1e-4:
            tgt_sh = 0.0
        else:
            tgt_sh = float(int(raw_tgt_sh // lot_size) * lot_size)
        ind_nm = ind_today.get(st, "SW_UNKNOWN")
        tw_rows.append({
            "instrument": st,
            "sw_l1_name": ind_nm,
            "score_1d": round(float(scored.loc[st, "score_1d"]), 6) if st in scored.index else np.nan,
            "score_3d": round(float(scored.loc[st, "score_3d"]), 6) if st in scored.index else np.nan,
            "score_5d": round(float(scored.loc[st, "score_5d"]), 6) if st in scored.index else np.nan,
            "alpha_z": round(float(z_u[k]), 4),
            "prev_weight": round(wp, 6),
            "target_weight": round(wt, 6),
            "delta_weight": round(dw, 6),
            "price_0945": round(px, 4) if np.isfinite(px) else np.nan,
            "prev_shares": int(round(cur_sh)),
            "target_shares": int(round(tgt_sh)),
            "target_value_yuan": round(tgt_val, 2),
        })

        d_sh = tgt_sh - cur_sh
        est_notional = abs(d_sh) * px if (np.isfinite(px) and px > 0) else 0.0
        if d_sh < 0 and can_sell[k] and (est_notional >= min_order_yuan or tgt_sh == 0):
            ord_rows.append({
                "instrument": st,
                "side": "SELL",
                "order_shares": int(round(abs(d_sh))),
                "est_price": round(px, 4),
                "est_notional_yuan": round(est_notional, 2),
                "prev_weight": round(wp, 6),
                "target_weight": round(wt, 6),
                "sw_l1_name": ind_nm,
                "reason": "FULL_EXIT" if tgt_sh == 0 else "REBALANCE_TRIM",
            })
        elif d_sh >= lot_size and can_buy[k] and est_notional >= min_order_yuan:
            buy_sh = int(d_sh // lot_size) * lot_size
            ord_rows.append({
                "instrument": st,
                "side": "BUY",
                "order_shares": buy_sh,
                "est_price": round(px, 4),
                "est_notional_yuan": round(buy_sh * px, 2),
                "prev_weight": round(wp, 6),
                "target_weight": round(wt, 6),
                "sw_l1_name": ind_nm,
                "reason": "NEW_ENTRY" if wp <= 1e-6 else "REBALANCE_ADD",
            })

    target_df = pd.DataFrame(tw_rows).sort_values("target_weight", ascending=False).reset_index(drop=True)
    if ord_rows:
        orders_df = pd.DataFrame(ord_rows)
        orders_df["_sort"] = orders_df["side"].map({"SELL": 0, "BUY": 1})
        orders_df = orders_df.sort_values(["_sort", "est_notional_yuan"], ascending=[True, False]).drop(columns="_sort").reset_index(drop=True)
    else:
        orders_df = pd.DataFrame(columns=[
            "instrument", "side", "order_shares", "est_price", "est_notional_yuan",
            "prev_weight", "target_weight", "sw_l1_name", "reason",
        ])

    # Portfolio diagnostics
    port_ind_w: dict[str, float] = {}
    for _, r in target_df[target_df["target_weight"] > 0].iterrows():
        port_ind_w[r["sw_l1_name"]] = port_ind_w.get(r["sw_l1_name"], 0.0) + float(r["target_weight"])
    exp_target = float(target_df["target_weight"].sum()) if len(target_df) else 0.0
    max_ind_dev = max(
        (abs(port_ind_w.get(nm, 0.0) - b_ind_w.get(nm, 0.0) * exp_target) for nm in (set(port_ind_w) | set(b_ind_w))),
        default=0.0,
    )
    b20_w = float(
        target_df.loc[target_df["instrument"].str.startswith(BOARD20_PREFIXES), "target_weight"].sum()
    ) if len(target_df) else 0.0
    sell_notional = float(orders_df.loc[orders_df["side"] == "SELL", "est_notional_yuan"].sum()) if len(orders_df) else 0.0
    buy_notional = float(orders_df.loc[orders_df["side"] == "BUY", "est_notional_yuan"].sum()) if len(orders_df) else 0.0

    summary = {
        "trade_date": str(trade_date),
        "preset": cfg.name,
        "blend_mode": cfg.blend_mode,
        "blend_weights": [round(float(x), 4) for x in blend_weights],
        "overlay_mode": cfg.overlay_mode,
        "total_nav_yuan": round(nav, 2),
        "starting_cash_yuan": round(cash, 2),
        "target_exposure_pct": round(exp_target * 100.0, 2),
        "target_risk_degree_pct": round(day_risk_deg * 100.0, 2),
        "n_target_holdings": int((target_df["target_weight"] > 0).sum()) if len(target_df) else 0,
        "n_sell_orders": int((orders_df["side"] == "SELL").sum()) if len(orders_df) else 0,
        "n_buy_orders": int((orders_df["side"] == "BUY").sum()) if len(orders_df) else 0,
        "sell_notional_yuan": round(sell_notional, 2),
        "buy_notional_yuan": round(buy_notional, 2),
        "est_two_way_turnover_pct": round((sell_notional + buy_notional) / nav * 100.0, 2),
        "est_tx_cost_yuan": round(sell_notional * cfg.close_cost + buy_notional * cfg.open_cost, 2),
        "board20_weight_pct": round(b20_w * 100.0, 2),
        "max_ind_active_dev_pct": round(max_ind_dev * 100.0, 2),
    }

    out_dir = Path(output_dir) if output_dir is not None else (PathConfig.from_env().live_dir / str(trade_date))
    out_dir.mkdir(parents=True, exist_ok=True)
    target_df.to_csv(out_dir / "target_weights.csv", index=False)
    orders_df.to_csv(out_dir / "rebalance_orders.csv", index=False)
    (out_dir / "rebalance_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return LiveRebalanceResult(
        trade_date=str(trade_date),
        preset=cfg.name,
        target_weights=target_df,
        rebalance_orders=orders_df,
        summary=summary,
        output_dir=out_dir,
    )


def run_0945_inference_from_interim(
    paths: PathConfig,
    cfg: StrategyConfig,
    *,
    trade_date: str,
    bundle_dir: Path | None = None,
    holdings_csv: Path | None = None,
    cash_yuan: float | None = None,
    total_nav_yuan: float = 10_000_000.0,
    output_dir: Path | None = None,
) -> LiveRebalanceResult:
    """Convenience runner assembling T's snapshot + past 60d risk history directly from local interim data."""
    if bundle_dir is None:
        # Auto-pick the latest trained fold bundle available
        fold_bundles = sorted(paths.models_dir.glob("fold_*/bundle"))
        if not fold_bundles:
            raise FileNotFoundError(
                f"No trained model bundle found under {paths.models_dir}. Run `quant-flagship train` first or pass --bundle-dir."
            )
        bundle_dir = fold_bundles[-1]
    bundle = load_fold_bundle(bundle_dir)
    snap = build_snapshot_from_interim(paths, bundle, trade_date)

    dt = pd.Timestamp(trade_date)
    hist_start = str((dt - pd.Timedelta(days=150)).date())
    exec_df, inst_mask, active_ret_wide = build_causal_return_matrix(
        paths.intraday_panel, start_load=hist_start, end_load=trade_date,
    )
    ind_ret_wide = None
    if cfg.use_industry_risk and paths.pit_industry.exists():
        _, _, ind_ret_wide = build_pit_industry_panel(
            exec_df, inst_mask, paths.pit_industry, bt_start=hist_start,
        )

    vol20_l1, vol60_l1, panic_cnt = None, None, 0
    if cfg.overlay_mode != "none":
        ov_start = str((dt - pd.Timedelta(days=400)).date())
        ov_df = build_causal_overlay_signals(paths.intraday_panel, start_load=ov_start, end_load=trade_date)
        if dt in ov_df.index:
            ov = ov_df.loc[dt]
            vol20_l1 = float(ov["vol20_l1"])
            vol60_l1 = float(ov["vol60_l1"])
            panic_cnt = int(ov["panic_count"])

    holdings_shares, hold_days = load_holdings_csv(holdings_csv)
    return generate_0945_rebalance(
        bundle=bundle,
        snapshot_df=snap,
        cfg=cfg,
        trade_date=trade_date,
        holdings_shares=holdings_shares,
        hold_days=hold_days,
        cash_yuan=cash_yuan,
        total_nav_yuan=total_nav_yuan,
        active_ret_history=active_ret_wide,
        ind_ret_history=ind_ret_wide,
        overlay_vol20_l1=vol20_l1,
        overlay_vol60_l1=vol60_l1,
        overlay_panic_count=panic_cnt,
        output_dir=output_dir or (paths.live_dir / f"{trade_date}_{cfg.name}"),
    )
