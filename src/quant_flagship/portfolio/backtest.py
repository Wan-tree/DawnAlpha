"""15:00 Close-MTM Hybrid QP & TopK-Dropout Backtest Engine, Yearly Tables, and Block Bootstrap."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..config import BOARD20_PREFIXES, REGIME_TAGS, PathConfig, StrategyConfig
from ..data.pit_industry import build_pit_industry_panel
from .optimizer import select_candidates_with_industry_coverage, solve_daily_hybrid_qp
from .overlay import build_causal_overlay_signals, compute_daily_overlay_exposure
from .risk_model import build_causal_return_matrix, build_hybrid_risk_factors, build_stat_active_risk_factors


def daily_rank_ic(score: pd.Series, label: pd.Series, min_n: int = 200) -> pd.Series:
    """Daily cross-sectional Spearman Rank IC."""
    df = pd.DataFrame({"s": score, "y": label}).dropna()
    return df.groupby(level=0).apply(lambda g: g["s"].corr(g["y"], method="spearman") if len(g) >= min_n else np.nan)


def block_bootstrap_mean(
    values: np.ndarray,
    block: int = 20,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Stationary moving-block bootstrap for mean difference, 95% CI, and two-sided block p-value."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "block_p": np.nan}
    rng = np.random.default_rng(seed)
    obs_mean = float(arr.mean())
    b = max(1, min(block, n))
    n_blocks = int(np.ceil(n / b))
    max_start = max(1, n - b + 1)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(b)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :n]
    boot_means = arr[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided p-value against H0: mean == 0 via recentered bootstrap
    centered = boot_means - obs_mean
    p_val = float(np.mean(np.abs(centered) >= abs(obs_mean)))
    return {
        "mean": obs_mean,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "block_p": p_val,
    }


def summarize_perf(rep: pd.DataFrame) -> dict:
    """Compute standardized close-aligned annualized CAGR, Sharpe, Calmar, Excess IR, MDD, and Turnover."""
    nr = rep["net_close"].to_numpy(dtype=np.float64)
    er = (rep["net_close"] - rep["bench"]).to_numpy(dtype=np.float64)
    n = len(nr)
    if n == 0:
        return {"days": 0}
    nav = np.cumprod(1.0 + nr)
    enav = np.cumprod(1.0 + er)
    cagr = float(nav[-1] ** (252.0 / n) - 1.0)
    sharpe = float(nr.mean() / (nr.std(ddof=1) + 1e-12) * np.sqrt(252.0)) if n > 1 else 0.0
    ex_ir = float(er.mean() / (er.std(ddof=1) + 1e-12) * np.sqrt(252.0)) if n > 1 else 0.0
    ex_cagr = float(enav[-1] ** (252.0 / n) - 1.0)
    abs_mdd = float((nav / np.maximum.accumulate(nav) - 1.0).min())
    ex_mdd = float((enav / np.maximum.accumulate(enav) - 1.0).min())
    calmar = float(cagr / abs(abs_mdd)) if abs_mdd < -1e-6 else 0.0
    return {
        "days": int(n),
        "cagr_pct": round(cagr * 100.0, 2),
        "mult": round(float(nav[-1]), 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "ex_bp": round(float(er.mean() * 1e4), 2),
        "ex_cagr_pct": round(ex_cagr * 100.0, 2),
        "ex_ir": round(ex_ir, 2),
        "abs_mdd_pct": round(abs_mdd * 100.0, 2),
        "ex_mdd_pct": round(ex_mdd * 100.0, 2),
        "turnover_pct": round(float(rep["turnover"].mean() * 100.0), 2),
    }


def yearly_table(rep: pd.DataFrame) -> list[dict]:
    """Produce calendar-year breakdown of net return, benchmark, excess IR, Sharpe, and drawdowns."""
    df = rep.copy()
    df["year"] = df.index.year
    rows = []
    for yr, g in df.groupby("year"):
        nc = g["net_close"]
        bm = g["bench"]
        ex = nc - bm
        rc = float(((1.0 + nc).prod() - 1.0) * 100.0)
        rm = float(((1.0 + bm).prod() - 1.0) * 100.0)
        nav = (1.0 + nc).cumprod()
        ex_nav = (1.0 + ex).cumprod()
        rows.append({
            "year": int(yr),
            "regime": REGIME_TAGS.get(int(yr), ""),
            "days": int(len(g)),
            "net_ret_pct": round(rc, 2),
            "bench_pct": round(rm, 2),
            "excess_pct": round(rc - rm, 2),
            "ex_bp_day": round(float(ex.mean() * 10000.0), 2),
            "sharpe": round(float(nc.mean() / (nc.std() + 1e-12) * np.sqrt(252.0)), 2),
            "true_ex_ir": round(float(ex.mean() / (ex.std() + 1e-12) * np.sqrt(252.0)), 2),
            "mdd_pct": round(float((nav / nav.cummax() - 1.0).min() * 100.0), 2),
            "true_ex_mdd_pct": round(float((ex_nav / ex_nav.cummax() - 1.0).min() * 100.0), 2),
            "win_rate_pct": round(float((ex > 0).mean() * 100.0), 1),
            "turnover_pct": round(float(g["turnover"].mean() * 100.0), 2),
        })
    return rows


def simulate_topk_close_mtm(
    scores: pd.Series,
    exec_df: pd.DataFrame,
    bench_ret: pd.Series,
    entry_mask: pd.Series | None,
    *,
    start_time: str = "2015-01-06",
    end_time: str = "2026-04-09",
    topk: int = 50,
    n_drop: int = 5,
    open_cost: float = 0.0005,
    close_cost: float = 0.0015,
    min_cost: float = 5.0,
    account: float = 100_000_000.0,
    risk_degree: float = 0.95,
) -> tuple[pd.DataFrame, dict]:
    """TopK-Dropout 09:46-10:00 VWAP execution simulator with 15:00 close mark-to-market NAV (used by CausalCV)."""
    all_dates = pd.Index(sorted(exec_df.index.get_level_values(0).unique()))
    bt_dates = all_dates[(all_dates >= pd.Timestamp(start_time)) & (all_dates <= pd.Timestamp(end_time))]

    score_by_date = {dt: grp.droplevel(0) for dt, grp in scores.groupby(level=0)}
    sub = exec_df.loc[
        exec_df.index.get_level_values(0).isin(bt_dates),
        ["vwap_0946_1000_adj", "close_adj", "limit_buy_0946_1000", "limit_sell_0946_1000"],
    ]
    px_by_date, cl_by_date, lb_by_date, ls_by_date = {}, {}, {}, {}
    for dt, grp in sub.groupby(level=0):
        g0 = grp.droplevel(0)
        px_by_date[dt] = g0["vwap_0946_1000_adj"].to_dict()
        cl_by_date[dt] = g0["close_adj"].to_dict()
        lb_by_date[dt] = g0["limit_buy_0946_1000"].to_dict()
        ls_by_date[dt] = g0["limit_sell_0946_1000"].to_dict()

    mask_by_date = (
        {dt: grp.droplevel(0).to_dict() for dt, grp in entry_mask.groupby(level=0)}
        if entry_mask is not None
        else None
    )

    cash = float(account)
    holdings: dict[str, float] = {}
    hold_days: dict[str, int] = {}
    last_exec_px: dict[str, float] = {}
    last_close_px: dict[str, float] = {}
    prev_nav = float(account)
    prev_close_nav = float(account)
    rows = []

    for dt in bt_dates:
        px_today = px_by_date.get(dt, {})
        cl_today = cl_by_date.get(dt, {})
        lb_today = lb_by_date.get(dt, {})
        ls_today = ls_by_date.get(dt, {})

        for st in list(holdings.keys()):
            p = px_today.get(st, np.nan)
            if p is not None and np.isfinite(p) and p > 0:
                last_exec_px[st] = float(p)
            hold_days[st] = hold_days.get(st, 0) + 1

        pre_nav = cash + sum(holdings[st] * last_exec_px[st] for st in holdings)
        raw_sig = score_by_date.get(dt)
        day_cost = 0.0
        day_trade_val = 0.0

        if raw_sig is not None and len(raw_sig) > 0:
            pred_score = raw_sig.dropna()

            def _can_buy(st: str) -> bool:
                p = px_today.get(st, np.nan)
                if p is None or not np.isfinite(p) or p <= 0:
                    return False
                if lb_today.get(st, 1) >= 0.5:
                    return False
                if mask_by_date is not None and not mask_by_date.get(dt, {}).get(st, False):
                    return False
                return True

            def _can_sell(st: str) -> bool:
                p = px_today.get(st, np.nan)
                if p is None or not np.isfinite(p) or p <= 0:
                    return False
                if ls_today.get(st, 1) >= 0.5:
                    return False
                return True

            cur_stocks = list(holdings.keys())
            last = pred_score.reindex(cur_stocks).sort_values(ascending=False).index
            last_set = set(last)
            non_held = pred_score[~pred_score.index.isin(last_set)].sort_values(ascending=False).index
            need_cand = n_drop + topk - len(last)

            today_cands = []
            for si in non_held:
                if _can_buy(si):
                    today_cands.append(si)
                    if len(today_cands) >= need_cand:
                        break

            comb = pred_score.reindex(last.union(pd.Index(today_cands))).sort_values(ascending=False).index
            bottom_n = []
            for si in reversed(comb):
                ok = _can_sell(si) if si in last_set else _can_buy(si)
                if ok:
                    bottom_n.append(si)
                    if len(bottom_n) >= n_drop:
                        break
            bottom_set = set(bottom_n)
            to_sell = [si for si in last if si in bottom_set and _can_sell(si)]

            actually_sold = 0
            for st in to_sell:
                if hold_days.get(st, 0) < 1 or not _can_sell(st):
                    continue
                p = float(px_today[st])
                val = holdings[st] * p
                cost = max(val * close_cost, min_cost) if val > 0 else 0.0
                cash += val - cost
                day_cost += cost
                day_trade_val += val
                del holdings[st]
                del hold_days[st]
                actually_sold += 1

            n_buy = actually_sold + topk - len(cur_stocks)
            if n_buy > 0:
                buy_targets = today_cands[:n_buy]
                buy_val_slot = (cash * risk_degree) / len(buy_targets) if len(buy_targets) > 0 else 0.0
                for st in buy_targets:
                    if not _can_buy(st) or buy_val_slot <= min_cost:
                        continue
                    p = float(px_today[st])
                    gross_buy = buy_val_slot / (1.0 + open_cost)
                    cost = max(gross_buy * open_cost, min_cost)
                    if gross_buy + cost > cash:
                        gross_buy = max(cash - cost, 0.0)
                    if gross_buy <= 0:
                        continue
                    holdings[st] = holdings.get(st, 0.0) + gross_buy / p
                    hold_days[st] = 0
                    last_exec_px[st] = p
                    cash -= gross_buy + cost
                    day_cost += cost
                    day_trade_val += gross_buy

        for st in holdings:
            c = cl_today.get(st, np.nan)
            if c is not None and np.isfinite(c) and c > 0:
                last_close_px[st] = float(c)
            elif st not in last_close_px:
                last_close_px[st] = last_exec_px[st]

        post_nav = cash + sum(holdings[st] * last_exec_px[st] for st in holdings)
        close_nav = cash + sum(holdings[st] * last_close_px[st] for st in holdings)
        net_ret_close = (close_nav / prev_close_nav) - 1.0 if prev_close_nav > 0 else 0.0
        cost_frac = day_cost / prev_nav if prev_nav > 0 else 0.0
        turnover = day_trade_val / prev_nav if prev_nav > 0 else 0.0
        b_ret = float(bench_ret.get(dt, 0.0)) if dt in bench_ret.index else 0.0

        rows.append({
            "datetime": dt,
            "net_close": net_ret_close,
            "cost": cost_frac,
            "bench": b_ret,
            "turnover": turnover,
            "nav_close": close_nav / account,
            "n_holdings": len(holdings),
        })
        prev_nav = post_nav
        prev_close_nav = close_nav

    rep = pd.DataFrame(rows).set_index("datetime")
    return rep, summarize_perf(rep)


def simulate_hybrid_qp(
    scores: pd.Series,
    exec_df: pd.DataFrame,
    inst_mask: pd.Series,
    active_ret_wide: pd.DataFrame,
    bench_ret: pd.Series,
    ind_by_date: dict | None = None,
    bench_ind_w_by_date: dict | None = None,
    ind_ret_wide: pd.DataFrame | None = None,
    overlay_df: pd.DataFrame | None = None,
    *,
    cfg: StrategyConfig,
) -> tuple[pd.DataFrame, dict]:
    """Run daily Flagship Hybrid Convex QP simulation with exact A-share execution, T+1, and 15:00 Close MTM."""
    t0 = time.time()
    all_dates = pd.Index(sorted(exec_df.index.get_level_values(0).unique()))
    bt_dates = all_dates[(all_dates >= pd.Timestamp(cfg.start_date)) & (all_dates <= pd.Timestamp(cfg.end_date))]

    score_by_date = {dt: grp.droplevel(0) for dt, grp in scores.groupby(level=0)}
    sub = exec_df.loc[
        exec_df.index.get_level_values(0).isin(bt_dates),
        ["vwap_0946_1000_adj", "close_adj", "limit_buy_0946_1000", "limit_sell_0946_1000", "am2_amt20_lag1", "amt_0946_1000"],
    ]
    px_d, cl_d, lb_d, ls_d, liq_d, act_amt_d = {}, {}, {}, {}, {}, {}
    for dt, grp in sub.groupby(level=0):
        g0 = grp.droplevel(0)
        px_d[dt] = g0["vwap_0946_1000_adj"].to_dict()
        cl_d[dt] = g0["close_adj"].to_dict()
        lb_d[dt] = g0["limit_buy_0946_1000"].to_dict()
        ls_d[dt] = g0["limit_sell_0946_1000"].to_dict()
        liq_d[dt] = g0["am2_amt20_lag1"].to_dict()
        act_amt_d[dt] = g0["amt_0946_1000"].to_dict()

    mask_d = {
        dt: grp.droplevel(0).to_dict()
        for dt, grp in inst_mask.loc[inst_mask.index.get_level_values(0).isin(bt_dates)].groupby(level=0)
    }

    ret_dates = active_ret_wide.index
    ret_col_map = {c: i for i, c in enumerate(active_ret_wide.columns)}
    ret_arr = active_ret_wide.to_numpy(dtype=np.float32, copy=False)

    use_ind = bool(cfg.use_industry_risk and ind_by_date is not None and bench_ind_w_by_date is not None and ind_ret_wide is not None)
    if use_ind:
        ind_dates = ind_ret_wide.index
        ind_col_map = {c: i for i, c in enumerate(ind_ret_wide.columns)}
        ind_arr = ind_ret_wide.to_numpy(dtype=np.float32, copy=False)

    cash = float(cfg.account)
    holdings: dict[str, float] = {}
    hold_days: dict[str, int] = {}
    last_exec_px: dict[str, float] = {}
    last_close_px: dict[str, float] = {}
    prev_nav = float(cfg.account)
    prev_close_nav = float(cfg.account)

    rows = []
    max_ind_devs = []
    board20_ws = []
    exposures = []
    part_rates_2526 = []

    for i_dt, dt in enumerate(bt_dates):
        px_today = px_d.get(dt, {})
        cl_today = cl_d.get(dt, {})
        lb_today = lb_d.get(dt, {})
        ls_today = ls_d.get(dt, {})
        liq_today = liq_d.get(dt, {})
        act_amt_today = act_amt_d.get(dt, {})
        m_today = mask_d.get(dt, {})
        ind_today = ind_by_date.get(dt, {}) if ind_by_date is not None else {}
        b_ind_w = bench_ind_w_by_date.get(dt, {}) if bench_ind_w_by_date is not None else {}

        if cfg.overlay_mode != "none" and overlay_df is not None and dt in overlay_df.index:
            ov = overlay_df.loc[dt]
            day_risk_deg, day_b20_cap = compute_daily_overlay_exposure(
                cfg.overlay_mode,
                cfg.base_risk_degree,
                cfg.board20_cap,
                vol20_l1=float(ov["vol20_l1"]),
                vol60_l1=float(ov["vol60_l1"]),
                panic_count=int(ov["panic_count"]),
            )
        else:
            day_risk_deg, day_b20_cap = float(cfg.base_risk_degree), cfg.board20_cap

        for st in list(holdings.keys()):
            p = px_today.get(st, np.nan)
            if p is not None and np.isfinite(p) and p > 0:
                last_exec_px[st] = float(p)
            hold_days[st] = hold_days.get(st, 0) + 1

        pre_nav = cash + sum(holdings[st] * last_exec_px[st] for st in holdings)
        raw_sig = score_by_date.get(dt)
        day_cost = 0.0
        day_trade_val = 0.0

        if raw_sig is not None and len(raw_sig) > 0 and pre_nav > 0:
            sig = raw_sig.dropna()
            if cfg.alpha_ind_neutral and use_ind:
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

            held_list = list(holdings.keys())
            held_set = set(held_list)

            def _is_buyable(st: str) -> bool:
                p = px_today.get(st, np.nan)
                return (p is not None) and np.isfinite(p) and (p > 0) and (lb_today.get(st, 1) < 0.5) and bool(m_today.get(st, False))

            cand_list = select_candidates_with_industry_coverage(
                z_all=z_all,
                held_set=held_set,
                buyable_fn=_is_buyable,
                ind_today=ind_today,
                cand_top_m=cfg.cand_top_m,
                ensure_industry_coverage=bool(use_ind and cfg.ind_dev_cap is not None),
            )
            univ = held_list + cand_list
            n_u = len(univ)
            if n_u > 0:
                w_prev = np.array([holdings.get(st, 0.0) * last_exec_px.get(st, 0.0) / pre_nav for st in univ], dtype=np.float64)
                z_u = np.array([float(z_all.get(st, -1.0)) for st in univ], dtype=np.float64)
                alpha_u = z_u * (cfg.alpha_scale_bp / 10000.0)

                can_buy = np.zeros(n_u, dtype=bool)
                can_sell = np.zeros(n_u, dtype=bool)
                is_b20 = np.zeros(n_u, dtype=bool)
                is_unk = np.zeros(n_u, dtype=bool)
                max_tr_liq = np.full(n_u, 1.0, dtype=np.float64) if cfg.liq_aum_yuan is not None else None

                for k, st in enumerate(univ):
                    p = px_today.get(st, np.nan)
                    p_ok = (p is not None) and np.isfinite(p) and (p > 0)
                    can_buy[k] = p_ok and (lb_today.get(st, 1) < 0.5) and bool(m_today.get(st, False))
                    can_sell[k] = p_ok and (ls_today.get(st, 1) < 0.5) and (hold_days.get(st, 0) >= 1)
                    is_b20[k] = st.startswith(BOARD20_PREFIXES)
                    is_unk[k] = ind_today.get(st, "SW_UNKNOWN") == "SW_UNKNOWN"
                    if cfg.liq_aum_yuan is not None and max_tr_liq is not None:
                        am_liq = liq_today.get(st, np.nan)
                        if am_liq is not None and np.isfinite(am_liq) and am_liq > 0:
                            max_tr_liq[k] = min(cfg.w_max, float(am_liq) * cfg.liq_part_rate / cfg.liq_aum_yuan)
                        else:
                            max_tr_liq[k] = 0.0

                pos_dt = int(ret_dates.searchsorted(dt, side="left"))
                lo_dt = max(0, pos_dt - cfg.risk_window)
                sub_ret = np.zeros((pos_dt - lo_dt, n_u), dtype=np.float32)
                for k, st in enumerate(univ):
                    ci = ret_col_map.get(st, -1)
                    if ci >= 0 and pos_dt > lo_dt:
                        sub_ret[:, k] = ret_arr[lo_dt:pos_dt, ci]

                if use_ind:
                    univ_inds = [ind_today.get(st, "SW_UNKNOWN") for st in univ]
                    ind_list = sorted(set(b_ind_w.keys()) | set(univ_inds))
                    ind_to_j = {nm: j for j, nm in enumerate(ind_list)}
                    m_ind = len(ind_list)
                    H_mat = np.zeros((n_u, m_ind), dtype=np.float64)
                    for k, nm in enumerate(univ_inds):
                        H_mat[k, ind_to_j[nm]] = 1.0
                    w_bench_vec = np.array([float(b_ind_w.get(nm, 0.0)) for nm in ind_list], dtype=np.float64)

                    pos_i = int(ind_dates.searchsorted(dt, side="left"))
                    lo_i = max(0, pos_i - cfg.risk_window)
                    ind_sub = np.zeros((pos_i - lo_i, m_ind), dtype=np.float32)
                    for j, nm in enumerate(ind_list):
                        cj = ind_col_map.get(nm, -1)
                        if cj >= 0 and pos_i > lo_i:
                            ind_sub[:, j] = ind_arr[lo_i:pos_i, cj]
                    t_min = min(sub_ret.shape[0], ind_sub.shape[0])
                    L_ind, F_half, d_half = build_hybrid_risk_factors(
                        sub_ret[-t_min:], ind_sub[-t_min:], H_mat, n_resid_factors=8, shrink=0.20,
                    )
                else:
                    L_ind, H_mat, w_bench_vec = None, None, None
                    F_half, d_half = build_stat_active_risk_factors(sub_ret, n_factors=10, shrink=0.20)

                eff_to_cap = 1.0 if i_dt == 0 else cfg.turnover_cap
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

                dw = w_target - w_prev
                for k, st in enumerate(univ):
                    if dw[k] < -1e-4 and can_sell[k] and st in holdings:
                        p = float(px_today[st])
                        cur_val = holdings[st] * p
                        sell_val = min(cur_val, float(-dw[k]) * pre_nav)
                        if w_target[k] <= 1e-4:
                            sell_val = cur_val
                        cost = max(sell_val * cfg.close_cost, 5.0) if sell_val > 0 else 0.0
                        cash += sell_val - cost
                        day_cost += cost
                        day_trade_val += sell_val
                        if dt >= pd.Timestamp("2025-01-01"):
                            aw = act_amt_today.get(st, np.nan)
                            if aw is not None and np.isfinite(aw) and aw > 0:
                                part_rates_2526.append((sell_val / pre_nav) * 100_000_000.0 / float(aw))
                        if sell_val >= cur_val - 1e-6:
                            del holdings[st]
                            del hold_days[st]
                        else:
                            holdings[st] -= sell_val / p

                buy_intents = [(univ[k], float(dw[k]) * pre_nav) for k in range(n_u) if dw[k] > 1e-4 and can_buy[k]]
                tot_buy_gross = sum(v * (1.0 + cfg.open_cost) for _, v in buy_intents)
                scale_buy = min(1.0, (cash * 0.9999) / tot_buy_gross) if tot_buy_gross > 0 else 0.0
                for st, raw_val in buy_intents:
                    gross_buy = raw_val * scale_buy
                    if gross_buy <= 50.0:
                        continue
                    cost = max(gross_buy * cfg.open_cost, 5.0)
                    if gross_buy + cost > cash:
                        gross_buy = max(cash - cost, 0.0)
                    if gross_buy <= 0:
                        continue
                    p = float(px_today[st])
                    holdings[st] = holdings.get(st, 0.0) + gross_buy / p
                    if st not in hold_days:
                        hold_days[st] = 0
                    last_exec_px[st] = p
                    cash -= gross_buy + cost
                    day_cost += cost
                    day_trade_val += gross_buy
                    if dt >= pd.Timestamp("2025-01-01"):
                        aw = act_amt_today.get(st, np.nan)
                        if aw is not None and np.isfinite(aw) and aw > 0:
                            part_rates_2526.append((gross_buy / pre_nav) * 100_000_000.0 / float(aw))

        # 15:00 Close MTM
        for st in holdings:
            c = cl_today.get(st, np.nan)
            if c is not None and np.isfinite(c) and c > 0:
                last_close_px[st] = float(c)
            elif st not in last_close_px:
                last_close_px[st] = last_exec_px[st]

        post_nav = cash + sum(holdings[st] * last_exec_px[st] for st in holdings)
        close_nav = cash + sum(holdings[st] * last_close_px[st] for st in holdings)
        stock_val_close = close_nav - cash
        exp_t = stock_val_close / max(close_nav, 1e-6)
        exposures.append(exp_t)

        b20_w = sum(
            holdings[st] * last_close_px[st]
            for st in holdings
            if st.startswith(BOARD20_PREFIXES)
        ) / max(close_nav, 1e-6)
        board20_ws.append(b20_w)

        port_ind_w: dict[str, float] = {}
        for st, sh in holdings.items():
            nm = ind_today.get(st, "SW_UNKNOWN")
            port_ind_w[nm] = port_ind_w.get(nm, 0.0) + (sh * last_close_px[st]) / max(close_nav, 1e-6)
        all_inds_day = set(port_ind_w.keys()) | set(b_ind_w.keys())
        max_dev = max((abs(port_ind_w.get(nm, 0.0) - b_ind_w.get(nm, 0.0) * exp_t) for nm in all_inds_day), default=0.0)
        max_ind_devs.append(max_dev)

        net_ret_close = (close_nav / prev_close_nav) - 1.0 if prev_close_nav > 0 else 0.0
        cost_frac = day_cost / prev_nav if prev_nav > 0 else 0.0
        turnover = day_trade_val / prev_nav if prev_nav > 0 else 0.0
        b_ret = float(bench_ret.get(dt, 0.0)) if dt in bench_ret.index else 0.0

        rows.append({
            "datetime": dt,
            "net_close": net_ret_close,
            "cost": cost_frac,
            "bench": b_ret,
            "turnover": turnover,
            "nav_close": close_nav / cfg.account,
            "n_holdings": len(holdings),
            "board20_weight": b20_w,
            "exposure": exp_t,
            "target_exposure": day_risk_deg,
            "max_ind_dev": max_dev,
        })
        prev_nav = post_nav
        prev_close_nav = close_nav

    rep = pd.DataFrame(rows).set_index("datetime")
    rep_16 = rep.loc["2016-01-01":]
    part_arr = np.asarray(part_rates_2526, dtype=np.float64) * 100.0 if part_rates_2526 else np.array([np.nan])

    metrics = {
        "name": cfg.name,
        "solve_sec": round(time.time() - t0, 1),
        "full_period": summarize_perf(rep),
        "post2016": summarize_perf(rep_16) if len(rep_16) > 0 else {},
        "avg_holdings": round(float(rep["n_holdings"].mean()), 1),
        "avg_exposure_pct": round(float(np.mean(exposures) * 100.0), 1),
        "min_exposure_pct": round(float(np.min(exposures) * 100.0), 1),
        "avg_board20_pct": round(float(np.mean(board20_ws) * 100.0), 1),
        "mean_max_ind_dev_pct": round(float(np.mean(max_ind_devs) * 100.0), 2),
        "p99_max_ind_dev_pct": round(float(np.percentile(max_ind_devs, 99) * 100.0), 2),
        "part_100M_median_pct": round(float(np.nanmedian(part_arr)), 2),
        "part_100M_p90_pct": round(float(np.nanpercentile(part_arr, 90)), 2) if np.isfinite(part_arr).any() else None,
        "yearly": yearly_table(rep),
    }
    return rep, metrics


def run_backtest_from_preset(
    paths: PathConfig,
    cfg: StrategyConfig,
    *,
    score_path: Path | None = None,
    bench_series: pd.Series | None = None,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """High-level backtest runner loading stitched scores, PIT industry panel, and causal overlay."""
    if score_path is None:
        score_path = paths.models_dir / f"stitched_{cfg.blend_mode}.parquet"
    if score_path.suffix == ".pkl":
        scores = pd.read_pickle(score_path).sort_index()
    else:
        scores = pd.read_parquet(score_path).iloc[:, 0].sort_index()

    exec_df, inst_mask, active_ret_wide = build_causal_return_matrix(paths.intraday_panel)
    if bench_series is None:
        bench_series = exec_df["ret_close_1d"].groupby(level=0).mean().fillna(0.0).rename("bench")

    ind_by_date, bench_ind_w_by_date, ind_ret_wide = (None, None, None)
    if cfg.use_industry_risk:
        ind_by_date, bench_ind_w_by_date, ind_ret_wide = build_pit_industry_panel(
            exec_df, inst_mask, paths.pit_industry
        )

    overlay_df = None
    if cfg.overlay_mode != "none":
        overlay_df = build_causal_overlay_signals(paths.intraday_panel, bench_ret=bench_series)

    rep, metrics = simulate_hybrid_qp(
        scores=scores,
        exec_df=exec_df,
        inst_mask=inst_mask,
        active_ret_wide=active_ret_wide,
        bench_ret=bench_series,
        ind_by_date=ind_by_date,
        bench_ind_w_by_date=bench_ind_w_by_date,
        ind_ret_wide=ind_ret_wide,
        overlay_df=overlay_df,
        cfg=cfg,
    )

    save_dir = out_dir or paths.backtest_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    rep.to_parquet(save_dir / f"{cfg.name}_daily_nav.parquet")
    (save_dir / f"{cfg.name}_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return rep, metrics
