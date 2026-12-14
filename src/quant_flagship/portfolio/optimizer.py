"""CVXPY (CLARABEL / OSQP) Barra-style PIT Shenwan L1 Hybrid Convex QP Optimizer."""
import cvxpy as cp
import numpy as np
import pandas as pd


def select_candidates_with_industry_coverage(
    z_all: pd.Series,
    held_set: set[str],
    buyable_fn,
    ind_today: dict[str, str],
    cand_top_m: int,
    ensure_industry_coverage: bool = True,
    min_per_industry: int = 4,
) -> list[str]:
    """Select daily QP candidate universe ensuring every active industry has buyable representation."""
    sorted_idx = z_all.sort_values(ascending=False).index
    cand_list: list[str] = []

    if ensure_industry_coverage:
        buyable_sorted = [st for st in sorted_idx if (st not in held_set) and buyable_fn(st)]
        per_ind_cnt: dict[str, int] = {}
        picked_set: set[str] = set()
        for st in buyable_sorted:
            ind_s = ind_today.get(st, "SW_UNKNOWN")
            if per_ind_cnt.get(ind_s, 0) < min_per_industry:
                cand_list.append(st)
                picked_set.add(st)
                per_ind_cnt[ind_s] = per_ind_cnt.get(ind_s, 0) + 1
        for st in buyable_sorted:
            if len(cand_list) >= cand_top_m:
                break
            if st not in picked_set:
                cand_list.append(st)
                picked_set.add(st)
    else:
        for st in sorted_idx:
            if st in held_set:
                continue
            if buyable_fn(st):
                cand_list.append(st)
                if len(cand_list) >= cand_top_m:
                    break
    return cand_list


def solve_daily_hybrid_qp(
    alpha: np.ndarray,
    w_prev: np.ndarray,
    L_ind: np.ndarray | None,
    H_mat: np.ndarray | None,
    w_bench_ind: np.ndarray | None,
    F_half: np.ndarray,
    d_half: np.ndarray,
    can_buy: np.ndarray,
    can_sell: np.ndarray,
    is_board20: np.ndarray,
    is_unknown_ind: np.ndarray | None,
    max_trade_liq: np.ndarray | None,
    *,
    w_max: float,
    risk_degree: float,
    lambda_risk: float,
    c_buy: float,
    c_sell: float,
    turnover_cap: float,
    board20_cap: float | None,
    ind_dev_cap: float | None,
) -> np.ndarray:
    """Solve single-day long-only active convex QP with exact A-share trading constraints.

    Objective:
      max_w  alpha^T w
             - 0.5 * lambda_risk * (||L_ind (H^T w - w_bench_ind)||^2 + ||F_half w||^2 + ||d_half * w||^2)
             - c_buy * sum(b) - c_sell * sum(s)
             - 5.0 * sum(sl_hi + sl_lo)
    """
    n = len(alpha)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    w = cp.Variable(n, nonneg=True)
    b = cp.Variable(n, nonneg=True)
    s = cp.Variable(n, nonneg=True)

    active_var = cp.sum_squares(F_half @ w) + cp.sum_squares(cp.multiply(d_half, w))
    penalty_slack = 0.0

    w_ub = np.maximum(w_max, w_prev)
    b_ub = np.where(can_buy, np.maximum(w_max - w_prev, 0.0), 0.0)
    s_ub = np.where(can_sell, w_prev, 0.0)
    if max_trade_liq is not None:
        b_ub = np.minimum(b_ub, np.where(can_buy, max_trade_liq, 0.0))
        s_ub = np.minimum(s_ub, np.where(can_sell, max_trade_liq, 0.0))

    sum_prev = float(w_prev.sum())
    max_possible = min(risk_degree, sum_prev + float(b_ub.sum()))
    min_possible = max(0.0, sum_prev - float(s_ub.sum()))
    target_hi = max(max_possible, min_possible)
    target_lo = min(max(risk_degree - 0.03, min_possible), target_hi)

    # Guarantee turnover_cap never blocks required exposure ramp-up or de-risking
    eff_to_cap = max(turnover_cap, abs(target_hi - sum_prev) + 0.03)

    constraints = [
        w == w_prev + b - s,
        w <= w_ub,
        b <= b_ub,
        s <= s_ub,
        cp.sum(w) <= target_hi + 1e-6,
        cp.sum(w) >= target_lo - 1e-6,
        cp.sum(b) + cp.sum(s) <= eff_to_cap + 1e-6,
    ]

    if board20_cap is not None and is_board20.any():
        locked_b20 = float(w_prev[is_board20 & (~can_sell)].sum())
        min_b20_after_to = max(0.0, float(w_prev[is_board20].sum()) - min(eff_to_cap, float(s_ub[is_board20].sum())))
        eff_b20 = max(board20_cap, locked_b20, min_b20_after_to) + 1e-4
        constraints.append(is_board20.astype(np.float64) @ w <= eff_b20)

    if L_ind is not None and H_mat is not None and w_bench_ind is not None:
        w_bench_scaled = w_bench_ind * target_hi
        ind_active = H_mat.T @ w - w_bench_scaled
        active_var = active_var + cp.sum_squares(L_ind @ ind_active)

        if ind_dev_cap is not None:
            m = H_mat.shape[1]
            # Exact-penalty slack guarantees 100% feasibility under T+1/limit-down locks while enforcing exact hard box otherwise
            sl_hi = cp.Variable(m, nonneg=True)
            sl_lo = cp.Variable(m, nonneg=True)
            constraints.append(ind_active <= ind_dev_cap + sl_hi)
            constraints.append(ind_active >= -ind_dev_cap - sl_lo)
            penalty_slack = penalty_slack + 5.0 * (cp.sum(sl_hi) + cp.sum(sl_lo))

        if is_unknown_ind is not None and is_unknown_ind.any():
            locked_unk = float(w_prev[is_unknown_ind & (~can_sell)].sum())
            constraints.append(is_unknown_ind.astype(np.float64) @ w <= max(0.05, locked_unk) + 1e-4)

    obj = cp.Maximize(alpha @ w - 0.5 * lambda_risk * active_var - c_buy * cp.sum(b) - c_sell * cp.sum(s) - penalty_slack)
    prob = cp.Problem(obj, constraints)

    solved = False
    for solver in (cp.CLARABEL, cp.OSQP):
        try:
            if solver == cp.CLARABEL:
                prob.solve(solver=solver, tol_gap_abs=1e-6, tol_gap_rel=1e-6, tol_feas=1e-6, max_iter=120)
            else:
                prob.solve(solver=solver, eps_abs=1e-5, eps_rel=1e-5, max_iter=4000)
            if w.value is not None and prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                solved = True
                break
        except Exception:
            continue

    if not solved:
        return w_prev.copy()

    w_sol = np.clip(np.asarray(w.value, dtype=np.float64), 0.0, None)
    tiny = (w_sol < 5e-4) & can_sell
    w_sol[tiny] = 0.0
    return w_sol
