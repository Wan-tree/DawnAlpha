"""Strictly causal active risk models (Barra-style PIT Shenwan L1 Hybrid & Statistical PCA)."""
from pathlib import Path

import numpy as np
import pandas as pd


def build_causal_return_matrix(
    intraday_panel_path: Path,
    start_load: str = "2014-09-01",
    end_load: str = "2026-04-10",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load intraday execution panel, compute T-1 close returns, causal 20d morning liquidity, and active return matrix."""
    cols = [
        "datetime", "instrument", "vwap_0946_1000_adj", "close_adj", "close_0945_raw",
        "amt_0946_1000", "amt20_lag1_yuan", "circ_mv_lag1", "st_5pct_asof_open",
        "limit_buy_0946_1000", "limit_sell_0946_1000",
    ]
    df = pd.read_parquet(
        intraday_panel_path,
        columns=cols,
        filters=[("datetime", ">=", pd.Timestamp(start_load)), ("datetime", "<=", pd.Timestamp(end_load))],
    )
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values(["instrument", "datetime"])

    g = df.groupby("instrument", sort=False)
    df["ret_close_1d"] = (df["close_adj"] / g["close_adj"].shift(1) - 1.0).clip(-0.22, 0.22).astype(np.float32)
    df["am2_amt20_lag1"] = g["amt_0946_1000"].transform(
        lambda s: s.rolling(20, min_periods=5).median().shift(1)
    ).astype(np.float32)

    ret_wide = df.pivot(index="datetime", columns="instrument", values="ret_close_1d").sort_index()
    cs_mean = ret_wide.mean(axis=1)
    active_ret_wide = ret_wide.sub(cs_mean, axis=0)

    df = df.set_index(["datetime", "instrument"]).sort_index()
    q20 = df["amt20_lag1_yuan"].groupby(level=0).transform(lambda s: s.quantile(0.20))
    q10 = df["circ_mv_lag1"].groupby(level=0).transform(lambda s: s.quantile(0.10))
    inst_mask = (
        (df["amt20_lag1_yuan"] >= q20).fillna(False)
        & (df["circ_mv_lag1"] >= q10).fillna(False)
        & (df["close_0945_raw"] >= 2.0).fillna(False)
        & (df["st_5pct_asof_open"] == 0).fillna(True)
    )
    return df, inst_mask, active_ret_wide


def build_stat_active_risk_factors(
    active_ret_sub: np.ndarray,
    n_factors: int = 10,
    shrink: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal K-factor statistical active risk model: Sigma_active = F_half.T @ F_half + diag(d_half**2)."""
    T_win, N = active_ret_sub.shape
    X = np.where(np.isfinite(active_ret_sub), active_ret_sub, 0.0).astype(np.float64)
    col_var = np.var(X, axis=0, ddof=1) if T_win > 1 else np.full(N, 0.0004)
    med_var = float(np.nanmedian(col_var[col_var > 1e-8])) if (col_var > 1e-8).any() else 0.0004
    col_var = np.where(col_var > 1e-8, col_var, med_var)

    X_c = X - X.mean(axis=0, keepdims=True)
    k = min(n_factors, max(T_win - 1, 1), N)
    _, S, Vt = np.linalg.svd(X_c, full_matrices=False)
    scale = np.sqrt(max(1.0 - shrink, 0.0)) / np.sqrt(max(T_win - 1, 1))
    F_half = (S[:k] * scale)[:, None] * Vt[:k, :]

    explained_var = np.sum(F_half ** 2, axis=0)
    spec_var = np.maximum(col_var - explained_var, 0.15 * med_var)
    spec_var = (1.0 - shrink) * spec_var + shrink * med_var
    d_half = np.sqrt(np.maximum(spec_var, 1e-7))
    return F_half, d_half


def build_hybrid_risk_factors(
    active_ret_sub: np.ndarray,
    ind_ret_sub: np.ndarray,
    H_mat: np.ndarray,
    n_resid_factors: int = 8,
    shrink: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Barra-style orthogonal risk decomposition:
      Sigma_hybrid = H @ Sigma_ind @ H^T + F_resid^T @ F_resid + diag(d_half^2)

    Returns:
      L_ind   : (M, M) matrix so ||L_ind @ (H^T w - w_bench_ind)||_2^2 = active industry variance
      F_resid : (K, N) residual statistical factor half-matrix
      d_half  : (N,)   shrunk idiosyncratic std vector
    """
    T_win, N = active_ret_sub.shape
    M = H_mat.shape[1]

    R = np.where(np.isfinite(active_ret_sub), active_ret_sub, 0.0).astype(np.float64)
    F_ind = np.where(np.isfinite(ind_ret_sub), ind_ret_sub, 0.0).astype(np.float64)

    # 1. Explicit industry factor covariance (M x M), 20% shrunk toward diagonal mean variance
    F_c = F_ind - F_ind.mean(axis=0, keepdims=True)
    cov_ind = (F_c.T @ F_c) / max(T_win - 1, 1)
    avg_ind_var = float(np.mean(np.diag(cov_ind))) if M > 0 else 1e-4
    avg_ind_var = max(avg_ind_var, 1e-6)
    cov_ind_shrunk = (1.0 - shrink) * cov_ind + shrink * avg_ind_var * np.eye(M)
    eigvals, eigvecs = np.linalg.eigh(cov_ind_shrunk)
    eigvals = np.maximum(eigvals, 1e-8)
    L_ind = (np.sqrt(eigvals)[:, None]) * eigvecs.T

    # 2. Industry-neutralized residual returns E = R - F_ind @ H^T
    E = R - F_ind @ H_mat.T
    col_var = np.var(E, axis=0, ddof=1) if T_win > 1 else np.full(N, 0.0003)
    med_var = float(np.nanmedian(col_var[col_var > 1e-8])) if (col_var > 1e-8).any() else 0.0003
    col_var = np.where(col_var > 1e-8, col_var, med_var)

    E_c = E - E.mean(axis=0, keepdims=True)
    k = min(n_resid_factors, max(T_win - 1, 1), N)
    _, S, Vt = np.linalg.svd(E_c, full_matrices=False)
    scale = np.sqrt(max(1.0 - shrink, 0.0)) / np.sqrt(max(T_win - 1, 1))
    F_resid = (S[:k] * scale)[:, None] * Vt[:k, :]

    explained_var = np.sum(F_resid ** 2, axis=0)
    spec_var = np.maximum(col_var - explained_var, 0.15 * med_var)
    spec_var = (1.0 - shrink) * spec_var + shrink * med_var
    d_half = np.sqrt(np.maximum(spec_var, 1e-7))
    return L_ind, F_resid, d_half
