"""Unified Command-Line Interface for Quant Flagship (`quant-flagship`).

Subcommands:
  list-presets    Show all official Flagship strategy presets and parameters
  fetch-industry  Download & build zero-lookahead Point-in-Time Shenwan L1 industry tables via AkShare
  prepare-data    Build the 2010-2026 daily/Alpha158/Minute108/09:45-intraday data foundation from raw market data
  train           Run 12-fold nested Dynamic72 feature selection + 1d/3d/5d FastDEnsembleModel walk-forward training
  backtest        Run 15:00 Close-MTM Hybrid Convex QP backtest for any preset (with optional slippage/AUM overrides)
  infer-0945      Run daily 09:45 live / paper-trading scoring + QP optimization -> target_weights.csv & rebalance_orders.csv
"""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from .config import PathConfig, list_presets, load_preset


def _add_path_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--raw-dir", type=Path, default=None, help="Raw market data root (or env QUANT_RAW_DIR)")
    p.add_argument("--data-dir", type=Path, default=None, help="Interim processed data root (or env QUANT_DATA_DIR)")
    p.add_argument("--artifacts-dir", type=Path, default=None, help="Artifacts output root (or env QUANT_ARTIFACTS_DIR)")


def _add_preset_override_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", type=str, default="stage4_indsoft8", help="Preset name from configs/flagship_presets.yaml")
    p.add_argument("--blend-mode", choices=["causal_cv", "prior", "1d", "3d", "5d"], default=None)
    p.add_argument("--ind-dev-cap", type=float, default=None, help="Override Shenwan L1 max active deviation (e.g. 0.08 or 0.03)")
    p.add_argument("--overlay", choices=["none", "vol15", "vol18", "vol22", "panic", "dual18"], default=None)
    p.add_argument("--slippage-bp", type=float, default=0.0, help="Extra one-way slippage in bps added to base 5bp/15bp costs")
    p.add_argument("--liq-aum-yuan", type=float, default=None, help="Override AUM liquidity constraint in RMB (e.g. 1e8)")


def _resolve_strategy(args: argparse.Namespace):
    overrides = {}
    if getattr(args, "blend_mode", None) is not None:
        overrides["blend_mode"] = args.blend_mode
    if getattr(args, "ind_dev_cap", None) is not None:
        overrides["ind_dev_cap"] = args.ind_dev_cap
    if getattr(args, "overlay", None) is not None:
        overrides["overlay_mode"] = args.overlay
    if getattr(args, "liq_aum_yuan", None) is not None:
        overrides["liq_aum_yuan"] = args.liq_aum_yuan
    cfg = load_preset(args.preset, **overrides)
    slip = float(getattr(args, "slippage_bp", 0.0) or 0.0)
    if slip > 0:
        ex = slip / 10000.0
        cfg = cfg.with_overrides(
            name=f"{cfg.name}_{int(slip)}bp",
            open_cost=cfg.open_cost + ex,
            close_cost=cfg.close_cost + ex,
        )
    return cfg


def cmd_list_presets(_args: argparse.Namespace) -> int:
    print("Available Quant Flagship presets (configs/flagship_presets.yaml):\n")
    for name, desc in list_presets().items():
        cfg = load_preset(name)
        ind_str = f"SW±{int(cfg.ind_dev_cap * 100)}%" if (cfg.use_industry_risk and cfg.ind_dev_cap) else "StatOnly"
        liq_str = f"Cap={cfg.liq_aum_yuan / 1e8:.1f}亿" if cfg.liq_aum_yuan else "Uncapped"
        print(f"  - {name:22s} | blend={cfg.blend_mode:9s} | risk={ind_str:8s} | overlay={cfg.overlay_mode:6s} | {liq_str}")
        print(f"      {desc}")
    return 0


def cmd_fetch_industry(args: argparse.Namespace) -> int:
    from .data.pit_industry import build_sw_l1_pit_tables, fetch_sw_industry_raw

    paths = PathConfig.from_env(args.raw_dir, args.data_dir, args.artifacts_dir)
    if not args.from_cache:
        print(f"Fetching official Shenwan L1 PIT history via AkShare -> {paths.pit_industry_cache} ...", flush=True)
        fetch_sw_industry_raw(paths.pit_industry_cache, sleep_sec=args.sleep)
    _, _, audit = build_sw_l1_pit_tables(
        cache_dir=paths.pit_industry_cache,
        out_pit_path=paths.pit_industry,
        out_latest_path=paths.pit_industry_latest,
        intraday_panel_path=paths.intraday_panel if paths.intraday_panel.exists() else None,
        out_audit_path=paths.data_dir / "industry_sw_l1_audit.json",
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


def cmd_prepare_data(args: argparse.Namespace) -> int:
    import subprocess

    paths = PathConfig.from_env(args.raw_dir, args.data_dir, args.artifacts_dir)
    env = dict(**__import__("os").environ)
    env["QUANT_RAW_DIR"] = str(paths.raw_dir)
    env["QUANT_DATA_DIR"] = str(paths.data_dir)
    env["QUANT_ARTIFACTS_DIR"] = str(paths.artifacts_dir)

    stages = {
        "fused-daily": [sys.executable, "-m", "quant_flagship.data.daily_fused", "--raw", str(paths.raw_dir), "--out", str(paths.fused_daily), "--workers", str(args.workers)],
        "alpha158": [sys.executable, "-m", "quant_flagship.data.alpha158_builder", "--raw", str(paths.raw_dir), "--workers", str(args.workers)],
        "minute108": [sys.executable, "-m", "quant_flagship.data.minute_factors_builder", "features", "--raw", str(paths.raw_dir), "--fused", str(paths.fused_daily), "--workers", str(args.workers)],
        "intraday-panel": [sys.executable, "-m", "quant_flagship.data.intraday_panel", "--raw", str(paths.raw_dir), "--fused", str(paths.fused_daily), "--out", str(paths.intraday_panel), "--workers", str(args.workers)],
    }
    to_run = list(stages.keys()) if args.stage == "all" else [args.stage]
    for st in to_run:
        print(f"\n>>> [prepare-data] Running stage: {st}", flush=True)
        subprocess.run(stages[st], check=True, env=env)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .models.walkforward import run_nested_multi_horizon_walkforward

    paths = PathConfig.from_env(args.raw_dir, args.data_dir, args.artifacts_dir)
    saved = run_nested_multi_horizon_walkforward(
        paths,
        threads=args.threads,
        save_bundles=not args.no_bundles,
        force_retrain=args.force,
    )
    print("\nTraining complete. Saved artifacts:")
    for k, v in saved.items():
        print(f"  {k:12s}: {v}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from .portfolio.backtest import run_backtest_from_preset

    paths = PathConfig.from_env(args.raw_dir, args.data_dir, args.artifacts_dir)
    cfg = _resolve_strategy(args)
    if args.start_date:
        cfg = cfg.with_overrides(start_date=args.start_date)
    if args.end_date:
        cfg = cfg.with_overrides(end_date=args.end_date)

    _, metrics = run_backtest_from_preset(
        paths,
        cfg,
        score_path=args.score_path,
        out_dir=args.out_dir,
    )
    fp = metrics["full_period"]
    p16 = metrics.get("post2016", {})
    print(f"\n=== Backtest Result: {cfg.name} ({metrics['solve_sec']}s) ===")
    print(
        f"  Full Period : CAGR={fp['cagr_pct']:.2f}% ({fp['mult']:.2f}x) | Sharpe={fp['sharpe']:.2f} | "
        f"Calmar={fp['calmar']:.2f} | AbsMDD={fp['abs_mdd_pct']:.2f}% | ExIR={fp['ex_ir']:.2f} | TO={fp['turnover_pct']:.2f}%"
    )
    if p16:
        print(
            f"  2016+ Period: CAGR={p16['cagr_pct']:.2f}% | ExIR={p16['ex_ir']:.2f} | "
            f"ExMDD={p16['ex_mdd_pct']:.2f}% | AvgHold={metrics['avg_holdings']} | "
            f"AvgExp={metrics['avg_exposure_pct']:.1f}% | MaxIndDev={metrics['mean_max_ind_dev_pct']:.2f}% (p99={metrics['p99_max_ind_dev_pct']:.2f}%)"
        )
    return 0


def cmd_infer_0945(args: argparse.Namespace) -> int:
    from .live.infer_0945 import generate_0945_rebalance, load_holdings_csv, run_0945_inference_from_interim
    from .models.double_ensemble import load_fold_bundle

    paths = PathConfig.from_env(args.raw_dir, args.data_dir, args.artifacts_dir)
    cfg = _resolve_strategy(args)

    if args.snapshot_file is not None:
        if args.bundle_dir is None:
            raise ValueError("--bundle-dir is required when using --snapshot-file.")
        snap = pd.read_parquet(args.snapshot_file) if args.snapshot_file.suffix == ".parquet" else pd.read_csv(args.snapshot_file)
        holdings_shares, hold_days = load_holdings_csv(args.holdings_csv)
        res = generate_0945_rebalance(
            bundle=load_fold_bundle(args.bundle_dir),
            snapshot_df=snap,
            cfg=cfg,
            trade_date=args.trade_date,
            holdings_shares=holdings_shares,
            hold_days=hold_days,
            cash_yuan=args.cash,
            total_nav_yuan=args.total_nav,
            lot_size=args.lot_size,
            min_order_yuan=args.min_order_yuan,
            output_dir=args.out_dir,
        )
    else:
        res = run_0945_inference_from_interim(
            paths=paths,
            cfg=cfg,
            trade_date=args.trade_date,
            bundle_dir=args.bundle_dir,
            holdings_csv=args.holdings_csv,
            cash_yuan=args.cash,
            total_nav_yuan=args.total_nav,
            output_dir=args.out_dir,
        )

    print(json.dumps(res.summary, indent=2, ensure_ascii=False))
    print(f"\nExported:\n  {res.output_dir / 'target_weights.csv'}\n  {res.output_dir / 'rebalance_orders.csv'}\n  {res.output_dir / 'rebalance_summary.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant-flagship",
        description="A-Share MorningB_0945 Flagship Quantitative Equity Release CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ls = sub.add_parser("list-presets", help="List all built-in strategy presets")
    p_ls.set_defaults(func=cmd_list_presets)

    p_ind = sub.add_parser("fetch-industry", help="Fetch and build zero-lookahead PIT Shenwan L1 industry tables")
    _add_path_args(p_ind)
    p_ind.add_argument("--from-cache", action="store_true", help="Rebuild PIT tables from existing cache without network calls")
    p_ind.add_argument("--sleep", type=float, default=0.12, help="Delay between AkShare component queries (seconds)")
    p_ind.set_defaults(func=cmd_fetch_industry)

    p_data = sub.add_parser("prepare-data", help="Build 2010-2026 daily, Alpha158, Minute108, and 09:45 intraday panels")
    _add_path_args(p_data)
    p_data.add_argument("--stage", choices=["all", "fused-daily", "alpha158", "minute108", "intraday-panel"], default="all")
    p_data.add_argument("--workers", type=int, default=4)
    p_data.set_defaults(func=cmd_prepare_data)

    p_tr = sub.add_parser("train", help="Run 12-fold Nested Dynamic72 + Multi-Horizon (1d/3d/5d) Walk-Forward Training")
    _add_path_args(p_tr)
    p_tr.add_argument("--threads", type=int, default=8)
    p_tr.add_argument("--no-bundles", action="store_true", help="Skip saving per-fold LightGBM inference bundles")
    p_tr.add_argument("--force", action="store_true", help="Ignore cached folds and retrain from scratch")
    p_tr.set_defaults(func=cmd_train)

    p_bt = sub.add_parser("backtest", help="Run 15:00 Close-MTM Hybrid Convex QP backtest for any preset")
    _add_path_args(p_bt)
    _add_preset_override_args(p_bt)
    p_bt.add_argument("--score-path", type=Path, default=None, help="Override stitched score parquet/pkl path")
    p_bt.add_argument("--start-date", type=str, default=None)
    p_bt.add_argument("--end-date", type=str, default=None)
    p_bt.add_argument("--out-dir", type=Path, default=None)
    p_bt.set_defaults(func=cmd_backtest)

    p_live = sub.add_parser("infer-0945", help="Daily 09:45 live/paper-trading scoring & rebalance order CSV generator")
    _add_path_args(p_live)
    _add_preset_override_args(p_live)
    p_live.add_argument("--trade-date", type=str, required=True, help="Trading date YYYY-MM-DD")
    p_live.add_argument("--bundle-dir", type=Path, default=None, help="Path to trained fold bundle directory")
    p_live.add_argument("--snapshot-file", type=Path, default=None, help="Optional live 09:45 snapshot CSV/Parquet (if omitted, reads local interim data)")
    p_live.add_argument("--holdings-csv", type=Path, default=None, help="Current holdings CSV (instrument,shares[,hold_days])")
    p_live.add_argument("--cash", type=float, default=None, help="Current available cash in RMB")
    p_live.add_argument("--total-nav", type=float, default=10_000_000.0, help="Total portfolio NAV in RMB if --cash omitted")
    p_live.add_argument("--lot-size", type=int, default=100, help="A-share board lot size (default 100)")
    p_live.add_argument("--min-order-yuan", type=float, default=2000.0, help="Skip tiny rebalance orders below this notional")
    p_live.add_argument("--out-dir", type=Path, default=None)
    p_live.set_defaults(func=cmd_infer_0945)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
