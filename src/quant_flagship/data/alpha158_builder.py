"""Publish isolated Qlib binaries and the raw Alpha158/LABEL0 feature cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .daily_fused import ANCHOR, FIRST, FUSED_DAILY, KEYS, LAST, RAW, STOCK_FIELDS, read_source


def is_main_board(qlib_code: str) -> bool:
    return qlib_code.startswith(("SH600", "SH601", "SH603", "SH605", "SZ000", "SZ001", "SZ002", "SZ003"))


def dump_one_instrument(args):
    qlib_code, grp_idx, field_arrays, features_dir = args
    inst_dir = features_dir / qlib_code.lower()
    inst_dir.mkdir(parents=True, exist_ok=True)
    start_idx = int(grp_idx[0])
    end_idx = int(grp_idx[-1])
    span = end_idx - start_idx + 1
    rel_idx = grp_idx - start_idx
    for fname, vals in field_arrays.items():
        buf = np.full(span + 1, np.nan, dtype="<f4")
        buf[0] = np.float32(start_idx)
        buf[1 + rel_idx] = vals.astype("<f4", copy=False)
        buf.tofile(inst_dir / f"{fname}.day.bin")
    return qlib_code

QLIB_DIR = FUSED_DAILY.parent / "qlib_data_2010_2026"
ALPHA = FUSED_DAILY.parent / "alpha158_cn_hs_2010_2026.parquet"
FIELDS = ("open", "high", "low", "close", "volume", "amount", "vwap", "factor", "change",
          "paused", "limit_buy", "limit_sell", "circ_mv", "total_mv", "turnover_rate", "turnover_rate_f")
LABEL_EXPR = "Ref($close, -2)/Ref($close, -1) - 1"


def _fingerprint(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def _dump(args):
    code, dates, fields, path = args
    dump_one_instrument(args)
    # Qlib's float32 binary includes a start-index header. Interior dates
    # without stock observations are gaps in OHLC, and paused=1.
    paused = np.ones(int(dates[-1] - dates[0]) + 2, dtype="<f4")
    paused[0] = dates[0]
    paused[1 + dates - dates[0]] = fields["paused"]
    paused.tofile(path / code.lower() / "paused.day.bin")


def _precision_daily(path, raw):
    cols = list(dict.fromkeys(KEYS + STOCK_FIELDS + list(FIELDS[9:])))
    annual = []
    for year in range(FIRST.year, LAST.year + 1):
        part = pd.read_parquet(path, columns=cols, filters=[
            ("datetime", ">=", pd.Timestamp(f"{year}-01-01")),
            ("datetime", "<", pd.Timestamp(f"{year+1}-01-01")),
        ])
        if year >= ANCHOR.year:
            # The interchange Parquet is float32. Use the exact same official
            # double inputs as the legacy Qlib conversion before its final f4 cast.
            exact = read_source(raw / f"stock_daily/stock_daily_{year}.parquet",
                                ["ts_code", "trade_date", *STOCK_FIELDS]).set_index(KEYS)
            exact = exact.reindex(pd.MultiIndex.from_frame(part[KEYS]))
            for field in STOCK_FIELDS:
                if not np.array_equal(part[field], exact[field].astype(np.float32), equal_nan=True):
                    raise ValueError(f"Fused/official numerical mismatch: {year} {field}")
                part[field] = exact[field].to_numpy()
        annual.append(part)
    return pd.concat(annual, ignore_index=True)


def build_qlib(fused, raw, workers):
    signature = json.dumps(_fingerprint(fused))
    if QLIB_DIR.exists():
        if (QLIB_DIR / "_SUCCESS").read_text() != signature:
            raise ValueError(f"Qlib directory already holds a different fused release: {QLIB_DIR}")
        return
    stage = QLIB_DIR.with_name(".build_qlib_data_2010_2026")
    for folder in ("features", "instruments", "calendars"):
        (stage / folder).mkdir(parents=True, exist_ok=True)
    daily = _precision_daily(fused, raw)
    calendar = pd.DatetimeIndex(daily.datetime.unique()).sort_values()
    (stage / "calendars/day.txt").write_text("\n".join(calendar.strftime("%Y-%m-%d")) + "\n")
    daily.sort_values(["instrument", "datetime"], inplace=True, ignore_index=True)
    daily["date_index"] = calendar.get_indexer(daily.datetime).astype(np.int32)
    daily["change"] = daily.pct_chg.astype(np.float64) / 100
    daily["yuan"] = daily.amount.astype(np.float64) * 1000
    tasks, pool_lines, main_lines = [], [], []
    for code, group in daily.groupby("instrument", sort=False):
        dates = group.date_index.to_numpy()
        date_lo, date_hi = group.datetime.iloc[[0, -1]]
        line = f"{code}\t{date_lo:%Y-%m-%d}\t{date_hi:%Y-%m-%d}\n"
        pool_lines.append(line)
        if is_main_board(code):
            main_lines.append(line)
        factor = group.adj_factor.to_numpy(dtype=np.float64)
        vol = group.vol.to_numpy(dtype=np.float64)
        amount = group.amount.to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            vwap = np.where(vol > 0, amount * 10.0 / vol, np.nan) * factor
        fields = {key: group[key].to_numpy(dtype=np.float64) * factor for key in FIELDS[:4]}
        fields.update(volume=vol * 100.0 / factor, amount=amount * 1000.0, factor=factor, vwap=vwap)
        fields.update({key: group[key].to_numpy() for key in FIELDS[8:]})
        tasks.append((code, dates, fields, stage / "features"))

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(_dump, tasks), 1):
            if i % 1000 == 0:
                print(f"Qlib bins {i}/{len(tasks)}", flush=True)

    active = daily[daily.paused.eq(0)]
    # Keep the equal-weight return convention used by the established SH000000.
    normal_ret = active.change.where(active.change.abs() <= 0.30)
    bm = normal_ret.groupby(active.date_index).mean().reindex(range(len(calendar))).fillna(0.).to_numpy()
    bm_amount = active.yuan.groupby(active.date_index).sum().reindex(range(len(calendar)), fill_value=0.).to_numpy()
    bm_close = 1000 * np.cumprod(1 + bm)
    bm_open = np.r_[1000., bm_close[:-1]]
    zeros, ones, nan = np.zeros(len(calendar)), np.ones(len(calendar)), np.full(len(calendar), np.nan)
    fields = dict(open=bm_open, high=np.maximum(bm_open, bm_close), low=np.minimum(bm_open, bm_close),
                  close=bm_close, vwap=bm_close, volume=bm_amount, amount=bm_amount, factor=ones,
                  change=bm, paused=zeros, limit_buy=zeros, limit_sell=zeros, circ_mv=nan, total_mv=nan,
                  turnover_rate=nan, turnover_rate_f=nan)
    dump_one_instrument(("SH000000", np.arange(len(calendar), dtype=np.int32), fields, stage / "features"))
    for pool, lines in [("all", pool_lines), ("cn_hs", pool_lines), ("cn_main", main_lines)]:
        (stage / f"instruments/{pool}.txt").write_text("".join(lines))
    (stage / "_SUCCESS").write_text(signature)
    stage.rename(QLIB_DIR)
    print(f"Published {QLIB_DIR}: {len(tasks):,} instruments, {len(calendar)} sessions", flush=True)


def _alpha_writer(path, schema):
    numeric = [field.name for field in schema if pa.types.is_float32(field.type)]
    return pq.ParquetWriter(path, schema, compression="zstd", use_dictionary=KEYS,
                            use_byte_stream_split=numeric)


def build_alpha(batch_size):
    import qlib
    from qlib.contrib.data.loader import Alpha158DL
    from qlib.data import D
    from qlib.data.dataset.loader import QlibDataLoader

    if ALPHA.exists():
        with pq.ParquetFile(ALPHA) as file:
            if file.schema_arrow.metadata[b"fused_source"].decode() != (QLIB_DIR / "_SUCCESS").read_text():
                raise ValueError("Alpha158 cache belongs to a different fused release")
        return
    stage = ALPHA.with_name(".alpha158_batches_2010_2026")
    stage.mkdir(exist_ok=True)
    signature = (QLIB_DIR / "_SUCCESS").read_text()
    manifest = json.dumps({"source": signature, "batch_size": batch_size, "label": LABEL_EXPR})
    manifest_path = stage / "manifest.json"
    if manifest_path.exists() and manifest_path.read_text() != manifest:
        raise ValueError(f"Alpha158 checkpoint signature differs: {stage}")
    manifest_path.write_text(manifest)
    qlib.init(provider_uri=str(QLIB_DIR), region="cn", kernels=1, expression_cache=None, dataset_cache=None)
    config = D.list_instruments(D.instruments("cn_hs"), as_list=False)
    symbols = sorted(config)
    feature_config = Alpha158DL.get_feature_config()
    loader = QlibDataLoader(config={"feature": feature_config, "label": ([LABEL_EXPR], ["LABEL0"])},
                            freq="day")
    names = [*feature_config[1], "LABEL0"]
    schema = pa.schema([("datetime", pa.timestamp("ns")), ("instrument", pa.string()),
                        *((c, pa.float32()) for c in names)], metadata={b"fused_source": signature.encode()})
    batches = []
    for pos in range(0, len(symbols), batch_size):
        batch = symbols[pos:pos+batch_size]
        target = stage / f"{pos:05d}.parquet"
        batches.append(target)
        if not target.exists():
            temp = target.with_suffix(".tmp")
            data = loader.load({symbol: config[symbol] for symbol in batch}, str(FIRST.date()), str(LAST.date()))
            data.columns = data.columns.get_level_values(-1)
            data = data.replace([np.inf, -np.inf], np.nan).reset_index().sort_values(KEYS)
            with _alpha_writer(temp, schema) as writer:
                for _, year in data.groupby(data.datetime.dt.year, sort=True):
                    writer.write_table(pa.Table.from_pandas(year, schema=schema, preserve_index=False),
                                       row_group_size=32_768)
            temp.replace(target)
        print(f"Alpha158 {pos+len(batch)}/{len(symbols)} instruments", flush=True)
    tmp = ALPHA.with_suffix(".parquet.tmp")
    rows = 0
    with _alpha_writer(tmp, schema) as writer:
        for source in batches:
            with pq.ParquetFile(source) as file:
                for group in range(file.num_row_groups):
                    table = file.read_row_group(group)
                    writer.write_table(table)
                    rows += len(table)
    with pq.ParquetFile(tmp) as file:
        if file.metadata.num_rows != rows or file.metadata.num_columns != len(schema):
            raise ValueError("Merged Alpha158 cache has incompatible dimensions")
    tmp.replace(ALPHA)
    for source in batches:
        source.unlink()
    manifest_path.unlink()
    stage.rmdir()
    print(f"Published {ALPHA}: {rows:,} rows, {len(schema)} columns", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bins-only", action="store_true")
    args = parser.parse_args()
    build_qlib(FUSED_DAILY, args.raw, args.workers)
    if not args.bins_only:
        build_alpha(args.batch_size)


if __name__ == "__main__":
    main()
