"""Barra-style PIT Shenwan L1 Hybrid Risk Model, Convex QP Optimizer, Causal Overlay, and Backtest Engine."""
from .backtest import (
    block_bootstrap_mean,
    daily_rank_ic,
    run_backtest_from_preset,
    simulate_hybrid_qp,
    simulate_topk_close_mtm,
    summarize_perf,
    yearly_table,
)
from .optimizer import select_candidates_with_industry_coverage, solve_daily_hybrid_qp
from .overlay import build_causal_overlay_signals, compute_daily_overlay_exposure
from .risk_model import (
    build_causal_return_matrix,
    build_hybrid_risk_factors,
    build_stat_active_risk_factors,
)

__all__ = [
    "build_causal_return_matrix",
    "build_stat_active_risk_factors",
    "build_hybrid_risk_factors",
    "select_candidates_with_industry_coverage",
    "solve_daily_hybrid_qp",
    "build_causal_overlay_signals",
    "compute_daily_overlay_exposure",
    "simulate_hybrid_qp",
    "simulate_topk_close_mtm",
    "run_backtest_from_preset",
    "summarize_perf",
    "yearly_table",
    "block_bootstrap_mean",
    "daily_rank_ic",
]
