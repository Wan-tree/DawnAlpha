"""Point-in-Time (PIT) Shenwan L1 Industry fetcher, builder (1990-2026, zero lookahead), and panel aligner.

Uses official swhyresearch historical classification records via AkShare (`stock_industry_clf_hist_sw`,
`index_first_info_sw`, `index_component_sw`), covering both active and delisted A-share stocks.
"""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

# Empirically verified 1-to-1 mapping of all 38 official Shenwan 2-digit L1 prefixes:
# 31 active SW2021 L1 + 1 legacy SW2014 L1 ('21' 采掘) + 6 legacy pre-2014 SW2011 L1 codes.
SW_PREFIX2_MAP: dict[str, tuple[str, str, str]] = {
    "11": ("801010.SI", "农林牧渔", "SW2021"),
    "22": ("801030.SI", "基础化工", "SW2021"),
    "23": ("801040.SI", "钢铁", "SW2021"),
    "24": ("801050.SI", "有色金属", "SW2021"),
    "27": ("801080.SI", "电子", "SW2021"),
    "28": ("801880.SI", "汽车", "SW2021"),
    "33": ("801110.SI", "家用电器", "SW2021"),
    "34": ("801120.SI", "食品饮料", "SW2021"),
    "35": ("801130.SI", "纺织服饰", "SW2021"),
    "36": ("801140.SI", "轻工制造", "SW2021"),
    "37": ("801150.SI", "医药生物", "SW2021"),
    "41": ("801160.SI", "公用事业", "SW2021"),
    "42": ("801170.SI", "交通运输", "SW2021"),
    "43": ("801180.SI", "房地产", "SW2021"),
    "45": ("801200.SI", "商贸零售", "SW2021"),
    "46": ("801210.SI", "社会服务", "SW2021"),
    "48": ("801780.SI", "银行", "SW2021"),
    "49": ("801790.SI", "非银金融", "SW2021"),
    "51": ("801230.SI", "综合", "SW2021"),
    "61": ("801710.SI", "建筑材料", "SW2021"),
    "62": ("801720.SI", "建筑装饰", "SW2021"),
    "63": ("801730.SI", "电力设备", "SW2021"),
    "64": ("801890.SI", "机械设备", "SW2021"),
    "65": ("801740.SI", "国防军工", "SW2021"),
    "71": ("801750.SI", "计算机", "SW2021"),
    "72": ("801760.SI", "传媒", "SW2021"),
    "73": ("801770.SI", "通信", "SW2021"),
    "74": ("801950.SI", "煤炭", "SW2021"),
    "75": ("801960.SI", "石油石化", "SW2021"),
    "76": ("801970.SI", "环保", "SW2021"),
    "77": ("801980.SI", "美容护理", "SW2021"),
    # Legacy SW2014 (split on 2021-07-30 into 煤炭 74 & 石油石化 75)
    "21": ("801020.SI", "采掘(旧)", "SW2014"),
    # Legacy SW2011 (replaced on 2014-02-21)
    "25": ("801060.SI", "建筑建材(旧)", "SW2011"),
    "26": ("801070.SI", "机械设备(旧)", "SW2011"),
    "31": ("801090.SI", "交运设备(旧)", "SW2011"),
    "32": ("801100.SI", "信息设备(旧)", "SW2011"),
    "44": ("801190.SI", "金融服务(旧)", "SW2011"),
    "47": ("801220.SI", "信息服务(旧)", "SW2011"),
}


def symbol6_to_instrument(sym6: str) -> str | None:
    """Convert 6-digit A-share code to canonical SH/SZ instrument ID (excludes BJ)."""
    s = str(sym6).strip().zfill(6)
    if len(s) != 6 or not s.isdigit():
        return None
    if s.startswith(("60", "68")):
        return f"SH{s}"
    if s.startswith(("00", "30")):
        return f"SZ{s}"
    return None


def fetch_sw_industry_raw(cache_dir: Path, sleep_sec: float = 0.12) -> dict[str, Path]:
    """Download official Shenwan L1 metadata, current components, and full PIT change history via AkShare."""
    import akshare as ak

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    df_l1 = ak.index_first_info_sw()
    comp_rows = []
    for _, row in df_l1.iterrows():
        sw_code_full = str(row["行业代码"])
        sw_code = sw_code_full.split(".")[0]
        sw_name = str(row["行业名称"])
        df_c = ak.index_component_sw(symbol=sw_code).copy()
        df_c["sw_l1_index_code"] = sw_code_full
        df_c["sw_l1_name"] = sw_name
        comp_rows.append(df_c)
        if sleep_sec > 0:
            time.sleep(sleep_sec)
    df_comp = pd.concat(comp_rows, ignore_index=True)
    df_comp["symbol6"] = df_comp["证券代码"].astype(str).str.zfill(6)

    df_hist = ak.stock_industry_clf_hist_sw()
    df_hist["symbol6"] = df_hist["symbol"].astype(str).str.zfill(6)
    df_hist["prefix2"] = df_hist["industry_code"].astype(str).str[:2]
    df_hist["start_date"] = pd.to_datetime(df_hist["start_date"])
    df_hist["update_time"] = pd.to_datetime(df_hist["update_time"])

    paths = {
        "info": cache_dir / "sw_l1_info.parquet",
        "components": cache_dir / "sw_l1_components_current.parquet",
        "history": cache_dir / "sw_clf_hist_raw.parquet",
    }
    df_l1.to_parquet(paths["info"], index=False)
    df_comp.to_parquet(paths["components"], index=False)
    df_hist.to_parquet(paths["history"], index=False)
    return paths


def build_sw_l1_pit_tables(
    cache_dir: Path,
    out_pit_path: Path,
    out_latest_path: Path,
    intraday_panel_path: Path | None = None,
    out_audit_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Construct verified Point-in-Time Shenwan L1 history table from cached AkShare downloads."""
    cache_dir = Path(cache_dir)
    df_hist = pd.read_parquet(cache_dir / "sw_clf_hist_raw.parquet")
    df_comp = pd.read_parquet(cache_dir / "sw_l1_components_current.parquet")

    df_hist["prefix2"] = df_hist["industry_code"].astype(str).str[:2]
    unknown_p = set(df_hist["prefix2"].unique()) - set(SW_PREFIX2_MAP.keys())
    if unknown_p:
        raise ValueError(f"Unmapped Shenwan L1 prefixes found: {sorted(unknown_p)}")

    df_hist["instrument"] = df_hist["symbol6"].map(symbol6_to_instrument)
    df_hs = df_hist.dropna(subset=["instrument"]).copy()

    mapped = df_hs["prefix2"].map(SW_PREFIX2_MAP)
    df_hs["sw_l1_code"] = [m[0] for m in mapped]
    df_hs["sw_l1_name"] = [m[1] for m in mapped]
    df_hs["sw_version"] = [m[2] for m in mapped]
    df_hs["source"] = "swhyresearch_hist_pit"

    df_hs = df_hs.sort_values(["instrument", "start_date", "update_time"])
    df_hs = df_hs.drop_duplicates(subset=["instrument", "start_date"], keep="last")

    # Supplement any brand-new IPO present in official components but not yet in historical log
    df_comp["instrument"] = df_comp["symbol6"].map(symbol6_to_instrument)
    comp_hs = df_comp.dropna(subset=["instrument"]).copy()
    missing_in_hist = set(comp_hs["instrument"]) - set(df_hs["instrument"])
    keep_cols = [
        "instrument", "symbol6", "start_date", "update_time",
        "industry_code", "prefix2", "sw_l1_code", "sw_l1_name", "sw_version", "source",
    ]
    if missing_in_hist:
        extra = comp_hs[comp_hs["instrument"].isin(missing_in_hist)].copy()
        extra["start_date"] = pd.to_datetime(extra["计入日期"])
        extra["update_time"] = pd.Timestamp.today().normalize()
        extra["industry_code"] = ""
        extra["prefix2"] = ""
        extra["sw_l1_code"] = extra["sw_l1_index_code"]
        extra["sw_version"] = "SW2021"
        extra["source"] = "sw_current_component_supplement"
        df_hs = pd.concat([df_hs[keep_cols], extra[keep_cols]], ignore_index=True)
        df_hs = df_hs.sort_values(["instrument", "start_date", "update_time"]).drop_duplicates(
            subset=["instrument", "start_date"], keep="last"
        )

    pit_df = df_hs[keep_cols].reset_index(drop=True)
    latest_df = pit_df.groupby("instrument", as_index=False).last().reset_index(drop=True)

    chk = latest_df.merge(
        comp_hs[["instrument", "sw_l1_name"]].rename(columns={"sw_l1_name": "comp_name"}),
        on="instrument",
        how="inner",
    )
    mismatches = int((chk["sw_l1_name"] != chk["comp_name"]).sum())

    out_pit_path.parent.mkdir(parents=True, exist_ok=True)
    pit_df.to_parquet(out_pit_path, index=False)
    latest_df.to_parquet(out_latest_path, index=False)

    audit: dict = {
        "pit_rows": int(len(pit_df)),
        "pit_unique_hs_instruments": int(pit_df["instrument"].nunique()),
        "latest_vs_official_current_matched": int(len(chk)),
        "latest_vs_official_current_mismatches": mismatches,
    }

    if intraday_panel_path is not None and Path(intraday_panel_path).exists():
        panel = pd.read_parquet(
            intraday_panel_path,
            columns=["datetime", "instrument", "amt20_lag1_yuan", "circ_mv_lag1", "close_0945_raw", "st_5pct_asof_open"],
        )
        panel["datetime"] = pd.to_datetime(panel["datetime"])
        bt = panel[panel["datetime"] >= "2015-01-06"].copy()
        q20 = bt.groupby("datetime")["amt20_lag1_yuan"].transform(lambda s: s.quantile(0.20))
        q10 = bt.groupby("datetime")["circ_mv_lag1"].transform(lambda s: s.quantile(0.10))
        bt["is_inst_clean"] = (
            (bt["amt20_lag1_yuan"] >= q20).fillna(False)
            & (bt["circ_mv_lag1"] >= q10).fillna(False)
            & (bt["close_0945_raw"] >= 2.0).fillna(False)
            & (bt["st_5pct_asof_open"] == 0).fillna(True)
        )
        bt_sorted = bt.sort_values(["datetime", "instrument"]).reset_index(drop=True)
        pit_sorted = pit_df[["instrument", "start_date", "sw_l1_name"]].sort_values(
            ["start_date", "instrument"]
        ).reset_index(drop=True)
        joined = pd.merge_asof(
            bt_sorted, pit_sorted, left_on="datetime", right_on="start_date",
            by="instrument", direction="backward", allow_exact_matches=True,
        )
        ic = joined[joined["is_inst_clean"]]
        audit["inst_clean_strict_pit_coverage_pct"] = round(float(100.0 * ic["sw_l1_name"].notna().mean()), 4)

    if out_audit_path is not None:
        out_audit_path.parent.mkdir(parents=True, exist_ok=True)
        out_audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    return pit_df, latest_df, audit


def lookup_pit_industry_asof(pit_df: pd.DataFrame, asof_date: pd.Timestamp, instruments: list[str]) -> dict[str, str]:
    """Return strictly causal (start_date <= asof_date) Shenwan L1 industry mapping for one date."""
    asof_ts = pd.Timestamp(asof_date)
    pit_sub = pit_df[pit_df["start_date"] <= asof_ts].sort_values(["instrument", "start_date"])
    latest = pit_sub.groupby("instrument")["sw_l1_name"].last().to_dict()
    return {inst: latest.get(inst, "SW_UNKNOWN") for inst in instruments}


def build_pit_industry_panel(
    exec_df: pd.DataFrame,
    inst_mask: pd.Series,
    pit_ind_path: Path | pd.DataFrame,
    bt_start: str = "2015-01-01",
) -> tuple[dict, dict, pd.DataFrame]:
    """Attach exact PIT Shenwan L1 industry (start_date <= T) to every stock-day in exec_df.

    Returns:
      ind_by_date         : dict[Timestamp, dict[instrument, sw_l1_name]]
      bench_ind_w_by_date : dict[Timestamp, dict[sw_l1_name, float]]  (INST_CLEAN equal-weight shares)
      ind_ret_wide        : DataFrame (dates x sw_l1_name) of daily active industry equal-weight returns
    """
    if isinstance(pit_ind_path, pd.DataFrame):
        pit = pit_ind_path[["instrument", "start_date", "sw_l1_name"]].copy()
    else:
        pit = pd.read_parquet(pit_ind_path, columns=["instrument", "start_date", "sw_l1_name"])
    pit["start_date"] = pd.to_datetime(pit["start_date"])
    pit = pit.sort_values(["start_date", "instrument"]).reset_index(drop=True)

    base = exec_df[["ret_close_1d"]].reset_index()
    base["is_inst"] = inst_mask.reindex(exec_df.index).fillna(False).to_numpy()
    base = base.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    joined = pd.merge_asof(
        base,
        pit,
        left_on="datetime",
        right_on="start_date",
        by="instrument",
        direction="backward",
        allow_exact_matches=True,
    )
    joined["sw_l1_name"] = joined["sw_l1_name"].fillna("SW_UNKNOWN")

    cs_mean = joined.groupby("datetime")["ret_close_1d"].transform("mean")
    joined["active_ret"] = (joined["ret_close_1d"] - cs_mean).astype(np.float32)

    ind_ret_wide = (
        joined.groupby(["datetime", "sw_l1_name"])["active_ret"]
        .mean()
        .unstack("sw_l1_name")
        .sort_index()
        .fillna(0.0)
        .astype(np.float32)
    )

    bt_j = joined[joined["datetime"] >= pd.Timestamp(bt_start)]
    ind_by_date: dict[pd.Timestamp, dict[str, str]] = {}
    bench_ind_w_by_date: dict[pd.Timestamp, dict[str, float]] = {}
    for dt, grp in bt_j.groupby("datetime"):
        ind_by_date[dt] = dict(zip(grp["instrument"].tolist(), grp["sw_l1_name"].tolist()))
        ic = grp[grp["is_inst"]]
        bench_ind_w_by_date[dt] = ic["sw_l1_name"].value_counts(normalize=True).to_dict() if len(ic) > 0 else {}

    return ind_by_date, bench_ind_w_by_date, ind_ret_wide
