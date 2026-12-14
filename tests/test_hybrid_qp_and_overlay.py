"""Unit tests for Barra Hybrid Risk Model, Convex QP Constraints (T+1/Limit/Industry/Board20/Liq), and Overlay."""
import numpy as np
import pandas as pd

from quant_flagship.portfolio.backtest import block_bootstrap_mean, summarize_perf, yearly_table
from quant_flagship.portfolio.optimizer import solve_daily_hybrid_qp
from quant_flagship.portfolio.overlay import compute_daily_overlay_exposure
from quant_flagship.portfolio.risk_model import build_hybrid_risk_factors, build_stat_active_risk_factors


def test_hybrid_and_stat_risk_models():
    rng = np.random.default_rng(42)
    T_win, N, M = 60, 80, 10
    H = np.zeros((N, M), dtype=np.float64)
    for i in range(N):
        H[i, i % M] = 1.0
    ind_ret = rng.normal(0.0, 0.012, size=(T_win, M)).astype(np.float32)
    active_ret = (ind_ret @ H.T + rng.normal(0.0, 0.015, size=(T_win, N))).astype(np.float32)

    L_ind, F_resid, d_half = build_hybrid_risk_factors(active_ret, ind_ret, H, n_resid_factors=8, shrink=0.20)
    assert L_ind.shape == (M, M)
    assert F_resid.shape == (8, N)
    assert d_half.shape == (N,)
    assert np.isfinite(L_ind).all() and np.isfinite(F_resid).all() and (d_half > 0).all()

    F_stat, d_stat = build_stat_active_risk_factors(active_ret, n_factors=10, shrink=0.20)
    assert F_stat.shape == (10, N)
    assert (d_stat > 0).all()


def test_hybrid_qp_enforces_ashare_constraints_and_remains_feasible_under_locks():
    rng = np.random.default_rng(99)
    N, M = 100, 10
    H = np.zeros((N, M), dtype=np.float64)
    for i in range(N):
        H[i, i % M] = 1.0
    w_bench_ind = np.full(M, 1.0 / M, dtype=np.float64)

    ind_ret = rng.normal(0.0, 0.01, size=(60, M)).astype(np.float32)
    active_ret = (ind_ret @ H.T + rng.normal(0.0, 0.015, size=(60, N))).astype(np.float32)
    L_ind, F_resid, d_half = build_hybrid_risk_factors(active_ret, ind_ret, H, n_resid_factors=8, shrink=0.20)

    alpha = rng.normal(0.0, 0.002, size=N)
    # Force strong alpha bias into industry 0 & 20cm stocks to test hard box & board20 caps
    alpha[0::M] += 0.006
    is_board20 = np.zeros(N, dtype=bool)
    is_board20[:60] = True

    w_prev = np.zeros(N, dtype=np.float64)
    w_prev[0] = 0.025  # locked unsellable holding above w_max (T+1 or limit-down)
    w_prev[1] = 0.020

    can_buy = np.ones(N, dtype=bool)
    can_buy[5] = False  # limit-up unbuyable
    can_sell = np.ones(N, dtype=bool)
    can_sell[0] = False  # locked T+1 / limit-down unsellable

    w_sol = solve_daily_hybrid_qp(
        alpha=alpha,
        w_prev=w_prev,
        L_ind=L_ind,
        H_mat=H,
        w_bench_ind=w_bench_ind,
        F_half=F_resid,
        d_half=d_half,
        can_buy=can_buy,
        can_sell=can_sell,
        is_board20=is_board20,
        is_unknown_ind=np.zeros(N, dtype=bool),
        max_trade_liq=None,
        w_max=0.020,
        risk_degree=0.95,
        lambda_risk=45.0,
        c_buy=0.0005,
        c_sell=0.0015,
        turnover_cap=1.0,
        board20_cap=0.45,
        ind_dev_cap=0.03,
    )

    assert np.all(w_sol >= -1e-9)
    # Locked unsellable stock 0 was NOT sold
    assert w_sol[0] >= w_prev[0] - 1e-6
    # Unbuyable limit-up stock 5 was NOT bought
    assert w_sol[5] <= w_prev[5] + 1e-6
    # Total exposure within target band
    assert 0.91 <= w_sol.sum() <= 0.951
    # 20%-board cap respected
    assert w_sol[is_board20].sum() <= 0.451
    # Strict ±3% industry deviation box respected
    ind_dev = np.abs(H.T @ w_sol - w_bench_ind * 0.95)
    assert ind_dev.max() <= 0.031


def test_causal_overlay_exposure_rules():
    # Normal low-vol day -> stays at 95%
    deg, b20 = compute_daily_overlay_exposure("vol18", 0.95, 0.45, vol20_l1=0.14, vol60_l1=0.15)
    assert np.isclose(deg, 0.95)
    assert b20 == 0.45

    # High-vol crash day (36% vol) -> VolTarget18 cuts exposure in half to 0.475
    deg_hi, _ = compute_daily_overlay_exposure("vol18", 0.95, 0.45, vol20_l1=0.36, vol60_l1=0.20)
    assert np.isclose(deg_hi, 0.95 * (0.18 / 0.36), atol=1e-6)

    # Extreme crash (90% vol) -> floored at 0.35
    deg_floor, _ = compute_daily_overlay_exposure("vol18", 0.95, 0.45, vol20_l1=0.90, vol60_l1=0.50)
    assert np.isclose(deg_floor, 0.35)

    # Dual overlay on panic_count >= 2 tightens board20 cap to 0.25
    deg_p, b20_p = compute_daily_overlay_exposure("dual18", 0.95, 0.45, vol20_l1=0.16, vol60_l1=0.16, panic_count=2)
    assert np.isclose(deg_p, 0.40)
    assert b20_p == 0.25


def test_metrics_and_block_bootstrap():
    dts = pd.bdate_range("2024-01-02", periods=60)
    rng = np.random.default_rng(11)
    bench = rng.normal(0.0002, 0.01, size=len(dts))
    net = bench + 0.0015 + rng.normal(0.0, 0.003, size=len(dts))
    rep = pd.DataFrame({"net_close": net, "bench": bench, "turnover": np.full(len(dts), 0.18)}, index=dts)
    perf = summarize_perf(rep)
    assert perf["days"] == 60
    assert perf["ex_ir"] > 0
    yr = yearly_table(rep)
    assert len(yr) == 1 and yr[0]["year"] == 2024
    bs = block_bootstrap_mean(net - bench, block=10, n_boot=500, seed=42)
    assert bs["mean"] > 0 and bs["ci_low"] < bs["ci_high"]
