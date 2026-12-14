"""Build the isolated 2010–2026 cn_hs daily foundation from the shared raw disk."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .minute_loader import (
    FUSED_DAILY, KEYS, RAW, check_minute_calendar, minute_paths, read_session, session_summary,
)

FIRST = pd.Timestamp("2010-01-04")
LAST = pd.Timestamp("2026-08-31")
ANCHOR = pd.Timestamp("2020-01-02")
REPAIR_DAY = pd.Timestamp("2022-11-01")
REPAIR_SHARES = {
    # 2022-10-31 listing announcements. Values in ten thousand shares.
    "SZ301230": (7687.3333, 1642.8130, 1642.8130),  # cninfo 1214968693
    "SZ301367": (6400.0, 1517.4395, 1517.4395),  # cninfo 1214977050
    "SZ301379": (10134.0, 2403.1867, 2403.1867),  # published listing announcement
}
STOCK_FIELDS = ["open", "high", "low", "close", "pre_close", "vol", "amount", "adj_factor", "pct_chg"]
REPAIRED_FIELDS = ["total_share", "float_share", "free_share", "total_mv", "circ_mv",
                   "turnover_rate", "turnover_rate_f", "limit_status"]


def read_source(path, columns=None):
    if path.name.startswith("._"):
        raise ValueError(f"AppleDouble input: {path}")
    frame = pd.read_parquet(path, columns=columns)
    keep = frame.ts_code.str.fullmatch(r"\d{6}\.(SH|SZ)", na=False) & frame.ts_code.ne("300114.SZ")
    frame = frame[keep].copy()
    frame["instrument"] = frame.ts_code.str[-2:] + frame.ts_code.str[:6]
    frame["datetime"] = pd.to_datetime(frame.pop("trade_date"))
    if "limit_status" in frame:
        frame["limit_status"] = frame.limit_status.astype("float64")
    return frame.drop(columns="ts_code").query("@FIRST <= datetime <= @LAST")


def atomic_write(frame, target):
    path = target.with_suffix(".parquet.tmp")
    frame.to_parquet(path, compression="zstd", index=False)
    pq.ParquetFile(path).close()
    path.replace(target)


def aggregate_ohlc(task):
    raw_path, cache_path = task
    if not cache_path.is_file():
        summary = session_summary(read_session(raw_path))
        atomic_write(summary[KEYS + ["open_1m", "high_1m", "low_1m"]], cache_path)
    return cache_path


def build_overlap(raw, year):
    daily = read_source(raw / f"daily_2010-2026/daily_{year}.parquet")
    stock = read_source(raw / f"stock_daily/stock_daily_{year}.parquet", ["ts_code", "trade_date", *STOCK_FIELDS])
    stock_index = pd.MultiIndex.from_frame(stock[KEYS])
    daily_index = pd.MultiIndex.from_frame(daily[KEYS])
    if not stock_index.is_unique or not daily_index.is_unique or len(stock_index.symmetric_difference(daily_index)):
        raise ValueError(f"cn_hs source keys disagree in {year}")
    return stock.merge(daily.drop(columns=["close", "pre_close", "vol", "amount", "pct_chg"]),
                       on=KEYS, how="left", validate="one_to_one")


def reconstruct_adjustment(daily):
    groups = daily.groupby("instrument", sort=False)
    step = (groups.close.shift() / daily.pre_close).fillna(1.0)
    step = step.mask((step - 1).abs() < 1e-4, 1.0)
    cumulative = step.groupby(daily.instrument, sort=False).cumprod()
    official = daily.datetime >= ANCHOR
    if not (daily.loc[official, "adj_factor"] > 0).all():
        raise ValueError("Missing or nonpositive official adjustment factor")
    scale = (daily.adj_factor / cumulative).where(official)
    anchor = scale.groupby(daily.instrument, sort=False).transform("first")
    reconstructed = cumulative * anchor.fillna(1.0)
    error = (reconstructed[official] / daily.loc[official, "adj_factor"] - 1).abs()
    if not error.max() < 1e-4:
        raise ValueError(f"Official adjustment reconciliation failed: {error.max()}")
    daily.loc[~official, "adj_factor"] = reconstructed[~official]
    bridge = official & (groups.datetime.shift() < ANCHOR)
    relative_jump = abs(daily.adj_factor / (groups.adj_factor.shift() * step) - 1)
    if not (relative_jump[bridge] < 1e-12).all():
        raise ValueError("The historical adjustment chain breaks at the official anchor")
    print(f"Adjustment reconciliation: {len(error):,} official rows, max={error.max():.9g}, bridges={bridge.sum():,}",
          flush=True)


def _tick(price):
    return np.floor(np.asarray(price) * 100.0 + 0.500000001)


def _boundary(pre_close, percent, up):
    pre_close = np.asarray(pre_close, dtype=np.float64)
    b = _tick(pre_close * (1 + percent / 100))
    prev = _tick(pre_close)
    b = np.maximum(b, prev + 1) if up else np.maximum(np.minimum(b, prev - 1), 1)
    return b / 100


def mark_trade_status(daily):
    day = daily.datetime
    code = daily.instrument
    star = code.str.startswith(("SH688", "SH689"))
    chinext = code.str.startswith(("SZ300", "SZ301", "SZ302"))
    registered = chinext & day.ge("2020-08-24")
    normal = np.where(star | registered, 20, 10)
    daily["board"] = pd.Categorical(np.select(
        [star, registered, chinext], ["star", "chinext_registered", "chinext_legacy"], default="main"))
    daily["paused"] = (~(daily.vol.gt(0) & daily.amount.gt(0))).astype("int8")

    calendar = pd.Index(day.unique()).sort_values()
    day_pos = calendar.get_indexer(day)
    group = daily.groupby("instrument", sort=False)
    first = group.datetime.transform("first")
    listed_ago = day_pos - calendar.get_indexer(first)
    # First observed session is used as a listing proxy, with left-censoring on
    # the first market session and the known backfilled code exception.
    observed_ipo = (first > FIRST) & code.ne("SZ302132")
    reform_ipo = star | (chinext & first.ge("2020-08-24")) | (~star & ~chinext & first.ge("2023-04-10"))
    no_band = observed_ipo & ((reform_ipo & (listed_ago < 5)) |
                             (~reform_ipo & first.lt("2014-01-01") & (listed_ago == 0)))
    legacy_ipo = observed_ipo & ~reform_ipo & first.ge("2014-01-01") & (listed_ago == 0)

    up_5 = _boundary(daily.pre_close, 5, True)
    dn_5 = _boundary(daily.pre_close, -5, False)
    up_close = daily.limit_status.isin([2, 3])
    down_close = daily.limit_status.isin([5, 6])
    eligible = (normal == 10) & day.lt("2026-07-06") & ~no_band & ~legacy_ipo
    tick_up_5 = _tick(daily.close) == _tick(up_5)
    tick_dn_5 = _tick(daily.close) == _tick(dn_5)
    st_event = eligible & ((up_close & tick_up_5) | (down_close & tick_dn_5))
    # OHLC violation or official ordinary-limit event ends ST evidence. Use
    # prior sessions only for the as-of-open view.
    outside_5 = (_tick(daily.high) > _tick(up_5)) | (_tick(daily.low) < _tick(dn_5))
    reset = ~eligible | ((outside_5 | up_close | down_close) & ~st_event)
    evidence = pd.Series(np.where(st_event, day_pos, np.where(reset, -10000, np.nan)), index=daily.index)
    last = evidence.groupby(code, sort=False).ffill()
    prior = last.groupby(code, sort=False).shift(1)
    asof = eligible & ((day_pos - prior) <= 245)
    # The retrospective view includes the observed evidence day. A current
    # contradictory range can invalidate a carried-forward 5% estimate.
    inferred = st_event | (asof & ~reset)
    daily["st_5pct_event"] = st_event.astype("int8")
    daily["st_5pct_inferred"] = inferred.astype("int8")
    daily["st_5pct_asof_open"] = asof.astype("int8")
    daily["limit_no_regular_band"] = no_band.astype("int8")

    def limits(st):
        up = np.where(legacy_ipo, 44, np.where(st, 5, normal))
        down = np.where(legacy_ipo, -36, np.where(st, -5, -normal))
        return (np.where(no_band, np.nan, _boundary(daily.pre_close, up, True)),
                np.where(no_band, np.nan, _boundary(daily.pre_close, down, False)))

    daily["limit_up_price"], daily["limit_down_price"] = limits(inferred)
    daily["limit_up_price_asof_open"], daily["limit_down_price_asof_open"] = limits(asof)


def repair_single_day(daily):
    target = daily.datetime.eq(REPAIR_DAY)
    missing = target & daily.limit_status.isna()
    if int(missing.sum()) != 4848 or daily.loc[~target, "limit_status"].isna().any():
        raise ValueError("Unexpected limit_status gaps in source")
    daily["share_repair_source"] = np.zeros(len(daily), dtype=np.int8)
    daily.loc[missing, "share_repair_source"] = 1
    group = daily.groupby("instrument", sort=False)
    shares = REPAIRED_FIELDS[:3]
    for col in shares:
        absent = target & daily[col].isna()
        daily.loc[absent, col] = group[col].shift()[absent]
    no_previous = target & daily[shares].isna().any(axis=1)
    if set(daily.loc[no_previous, "instrument"]) != set(REPAIR_SHARES):
        raise ValueError("The no-previous-record repair set differs from the listing announcements")
    for code, values in REPAIR_SHARES.items():
        row = no_previous & daily.instrument.eq(code)
        daily.loc[row, shares] = values
        daily.loc[row, "share_repair_source"] = 2
    day = daily.loc[missing]
    daily.loc[missing, "total_mv"] = day.total_share * day.close
    daily.loc[missing, "circ_mv"] = day.float_share * day.close
    daily.loc[missing, "turnover_rate"] = day.vol / day.float_share
    daily.loc[missing, "turnover_rate_f"] = day.vol / day.free_share
    close = _tick(day.close)
    up = close == _tick(day.limit_up_price)
    down = close == _tick(day.limit_down_price)
    one_price = (_tick(day.high) == close) & (_tick(day.low) == close)
    daily.loc[missing, "limit_status"] = np.select(
        [up & one_price, up, down & one_price, down, day.close > day.pre_close, day.close < day.pre_close],
        [3, 2, 6, 5, 1, 4], default=0)
    daily["limit_status_imputed"] = missing.astype("int8")
    daily["limit_buy"] = daily.limit_status.isin([2, 3]).astype("int8")
    daily["limit_sell"] = daily.limit_status.isin([5, 6]).astype("int8")
    if daily.loc[target, REPAIRED_FIELDS].isna().any().any():
        raise ValueError("Incomplete 2022-11-01 repair")


def build_fused_daily(raw, target, cache, workers):
    minute = minute_paths(raw)
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(path, cache / path.name) for day, path in minute.items() if day < ANCHOR]
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(aggregate_ohlc, jobs, chunksize=4), 1):
            if i % 200 == 0 or i == len(jobs):
                print(f"Early OHLC {i}/{len(jobs)}", flush=True)

    frames = []
    for year in range(2010, 2027):
        if year >= 2020:
            frame = build_overlap(raw, year)
            frame["ohlc_from_close_fallback"] = np.int8(0)
        else:
            frame = read_source(raw / f"daily_2010-2026/daily_{year}.parquet")
            summaries = [pd.read_parquet(cache / path.name) for day, path in minute.items() if day.year == year]
            frame = frame.merge(pd.concat(summaries, ignore_index=True), on=KEYS, how="left", validate="one_to_one")
            frame["ohlc_from_close_fallback"] = frame.open_1m.isna().astype("int8")
            frame["open"] = frame.pop("open_1m").fillna(frame.close)
            frame["high"] = np.fmax(np.fmax(frame.pop("high_1m"), frame.open), frame.close)
            frame["low"] = np.fmin(np.fmin(frame.pop("low_1m"), frame.open), frame.close)
        frames.append(frame)
        print(f"Fused {year}: {len(frame):,} rows", flush=True)
    daily = pd.concat(frames, ignore_index=True)
    del frames
    daily.sort_values(["instrument", "datetime"], inplace=True, ignore_index=True)
    check_minute_calendar(minute, daily.datetime)
    if daily.duplicated(KEYS).any():
        raise ValueError("Duplicate daily primary keys")
    if not ((daily.low <= daily[["open", "close"]].min(axis=1))
            & (daily.high >= daily[["open", "close"]].max(axis=1))).all():
        raise ValueError("Invalid daily OHLC geometry")
    reconstruct_adjustment(daily)
    mark_trade_status(daily)
    repair_single_day(daily)
    for col in daily.select_dtypes(include=["floating"]):
        if np.isinf(daily[col]).any():
            raise ValueError(f"Infinite value: {col}")
        daily[col] = daily[col].astype("float32")
    daily["limit_status"] = daily.limit_status.astype("int8")
    daily.sort_values(KEYS, inplace=True, ignore_index=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".parquet.tmp")
    schema = pa.Schema.from_pandas(daily, preserve_index=False)
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for _, year in daily.groupby(daily.datetime.dt.year, sort=False):
            writer.write_table(pa.Table.from_pandas(year, schema=schema, preserve_index=False), row_group_size=32_768)
    if pq.ParquetFile(tmp).metadata.num_rows != len(daily):
        raise ValueError("Fused output has the wrong number of rows")
    tmp.replace(target)
    print(f"Published {target}: {len(daily):,} rows", flush=True)
    for _, checkpoint in jobs:
        checkpoint.unlink(missing_ok=True)
    cache.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=FUSED_DAILY)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.out.resolve().name != "fused_daily_2010_2026.parquet":
        parser.error("Use a dedicated fused_daily_2010_2026.parquet path")
    if args.out.exists() and not args.rebuild:
        print(f"Already published: {args.out}", flush=True)
        return
    build_fused_daily(args.raw, args.out,
                      args.checkpoint_dir or args.out.parent / "early_ohlc_2010_2026", args.workers)


if __name__ == "__main__":
    main()
