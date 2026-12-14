"""Audit every minute session and build the isolated full-session Minute108 cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .minute_loader import ALIGNMENT, FUSED_DAILY, KEYS, RAW, ROOT, alignment_rows, check_minute_calendar, minute_paths, read_session
from .minute_factors_kernel import roll_features_v2, run_primitive_pipeline
from .minute_factors_spec import FACTOR_SPECS, FEATURES_V2

from ..config import PathConfig
FEATURES_DIR = PathConfig.from_env().minute_features.parent
FEATURE_FILE = "minute_features_1500_2010_2026.parquet"
ALIGNMENT_FILE = ALIGNMENT.name
BLOCK_DAYS = 120
PRIMITIVE_HISTORY = 20
ROLL_HISTORY = max(max(spec[7] for spec in FACTOR_SPECS) - 1, 20 + 10 - 2)
OFFICIAL_ANCHOR = pd.Timestamp("2020-01-02")


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def fingerprint(fused, paths, names, official_sources=()):
    digest = hashlib.sha256()
    for path in [fused, *paths.values(), *official_sources]:
        stat = path.stat()
        digest.update(f"{path.resolve()}\t{stat.st_size}\t{stat.st_mtime_ns}\n".encode())
    for name in names:
        digest.update((Path(__file__).parent / name).read_bytes())
    return digest.hexdigest()


def manifest(directory, signature, days):
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "manifest.json"
    wanted = json.dumps({"signature": signature, "dates": [day.strftime("%Y%m%d") for day in days]})
    if path.exists() and path.read_text() != wanted:
        raise ValueError(f"Checkpoint inputs changed: {directory}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(wanted)
    tmp.replace(path)


def merge_parquets(sources, target, signature, row_count):
    tmp = target.with_suffix(".parquet.tmp")
    rows = 0
    with pq.ParquetFile(sources[0]) as first:
        schema = first.schema_arrow.with_metadata({b"input_signature": signature.encode()})
    numeric = [field.name for field in schema if pa.types.is_float32(field.type)]
    with pq.ParquetWriter(tmp, schema, compression="zstd", use_dictionary=["datetime", "instrument"],
                          use_byte_stream_split=numeric) as writer:
        for source in sources:
            with pq.ParquetFile(source) as file:
                for index in range(file.num_row_groups):
                    table = file.read_row_group(index)
                    writer.write_table(table)
                    rows += len(table)
    with pq.ParquetFile(tmp) as file:
        if file.metadata.num_rows != rows or (row_count is not None and rows != row_count):
            raise ValueError(f"Wrong row count for {target}: {rows}, expected {row_count}")
    tmp.replace(target)
    print(f"Published {target}: {rows:,} rows, {len(schema)} columns", flush=True)


def is_published(target, signature):
    if not target.exists():
        return False
    with pq.ParquetFile(target) as file:
        if file.schema_arrow.metadata.get(b"input_signature") != signature.encode():
            raise ValueError(f"Published release input signature differs: {target}")
    return True


def audit_job(job):
    path, dest, daily = job
    if dest.is_file():
        return
    session = read_session(path)
    frame = alignment_rows(session, daily)
    frame = frame.astype({col: "float32" for col in frame.select_dtypes("floating")})
    tmp = dest.with_suffix(".tmp")
    frame.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(dest)


def build_alignment(daily, paths, out, signature, workers):
    target = out / ALIGNMENT_FILE
    if is_published(target, signature):
        return
    stage = out / ".alignment_shards_2010_2026"
    manifest(stage, signature, paths)
    groups = {day: frame for day, frame in daily.groupby("datetime", sort=False)}
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(path, stage / path.name, groups[day]) for day, path in paths.items()]
        for i, _ in enumerate(pool.map(audit_job, jobs, chunksize=4), 1):
            if i % 100 == 0 or i == len(jobs):
                print(f"Alignment {i}/{len(jobs)} sessions", flush=True)
    merge_parquets([dest for _, dest, _ in jobs], target, signature, None)
    for _, dest, _ in jobs:
        dest.unlink()
    (stage / "manifest.json").unlink()
    stage.rmdir()


def exact_official_factors(scope, raw):
    """Restore official precision before the v2 kernel divides and ranks volumes."""
    post = scope.datetime >= OFFICIAL_ANCHOR
    if not post.any():
        return scope
    years = scope.loc[post, "datetime"].dt.year
    inputs = []
    for year in years.unique():
        inputs.append(pd.read_parquet(
            raw / "stock_daily" / f"stock_daily_{year}.parquet", columns=["trade_date", "ts_code", "adj_factor"],
            filters=[("trade_date", ">=", scope.datetime.min()), ("trade_date", "<=", scope.datetime.max())],
        ))
    exact = pd.concat(inputs, ignore_index=True)
    exact["instrument"] = exact.pop("ts_code").str.replace(r"(\d{6})\.(\w{2})", r"\2\1", regex=True)
    exact.rename(columns={"trade_date": "datetime"}, inplace=True)
    exact = exact.set_index(KEYS, verify_integrity=True).adj_factor
    adjustment = exact.reindex(pd.MultiIndex.from_frame(scope.loc[post, KEYS])).to_numpy()
    if not np.array_equal(scope.loc[post, "adj_factor"], adjustment.astype(np.float32)):
        raise ValueError("Official factors disagree with the fused Phase 2 release")
    scope = scope.copy()
    scope["adj_factor"] = scope.adj_factor.astype("float64")
    scope.loc[post, "adj_factor"] = adjustment
    return scope


def build_features(daily, paths, out, signature, workers, raw, full_calendar):
    target = out / FEATURE_FILE
    if is_published(target, signature):
        return
    stage = out / ".minute108_blocks_2010_2026"
    manifest(stage, signature, paths)
    prim_dir = stage / "primitives"
    jobs = [(path, prim_dir / path.name) for path in paths.values()]
    days = pd.DatetimeIndex(paths)
    absolute_start = full_calendar.get_loc(days[0])
    smart_money_anchor = (OFFICIAL_ANCHOR, full_calendar.get_loc(OFFICIAL_ANCHOR))
    active = daily[daily.paused.eq(0)].drop(columns="paused")
    active.attrs["smart_money_first_full_day"] = days[9] if len(days) >= 10 else None
    # Recover the source tick prior to the interchange float32 conversion.
    active["pre_close"] = np.round(active.pre_close.to_numpy(dtype=np.float64), 2)
    instrument_index = pd.Index(sorted(active.instrument.unique()))
    blocks = []
    state = None
    for lo in range(0, len(days), BLOCK_DAYS):
        hi = min(lo + BLOCK_DAYS, len(days))
        block = stage / f"{days[lo]:%Y%m%d}"
        block.mkdir(exist_ok=True)
        block_file = block / "minute_features_1500.parquet"
        state_path = block / "ewma.npy"
        blocks.append(block_file)
        if not (block_file.is_file() and state_path.is_file()):
            roll_lo = max(0, lo - ROLL_HISTORY)
            primitive_lo = max(0, roll_lo - PRIMITIVE_HISTORY)
            scope = active.loc[active.datetime.between(days[primitive_lo], days[hi-1])]
            run_primitive_pipeline(exact_official_factors(scope, raw), jobs[primitive_lo:hi], prim_dir, "15:00",
                                   workers, aligned=True, calendar_offset=absolute_start + primitive_lo,
                                   smart_money_anchor=smart_money_anchor)
            roll_daily = scope.loc[scope.datetime >= days[roll_lo]]
            state = roll_features_v2(roll_daily, jobs[roll_lo:hi], prim_dir, block, "15:00",
                                     publish_start=days[lo], ewma_state=state, master_instruments=instrument_index)
            tmp = state_path.with_suffix(".tmp")
            with tmp.open("wb") as file:
                np.save(file, state)
            tmp.replace(state_path)
        else:
            state = np.load(state_path)
        for _, shard in jobs[max(0, lo-ROLL_HISTORY-PRIMITIVE_HISTORY):max(0, hi-ROLL_HISTORY-PRIMITIVE_HISTORY)]:
            shard.unlink(missing_ok=True)
        print(f"Finished Minute108 block {days[lo]:%F} to {days[hi-1]:%F} ({hi}/{len(days)} sessions)", flush=True)

    merge_parquets(blocks, target, signature, len(active))
    for block_file in blocks:
        (block_file.parent / "ewma.npy").unlink()
        block_file.unlink()
        block_file.parent.rmdir()
    for _, shard in jobs:
        shard.unlink(missing_ok=True)
    prim_dir.rmdir()
    (stage / "manifest.json").unlink()
    stage.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["alignment", "features"])
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--fused", type=Path, default=FUSED_DAILY)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    out = args.out or (FEATURES_DIR if args.stage == "features" else ALIGNMENT.parent)
    if not out.resolve().name.endswith("2010_2026"):
        parser.error("Output directory must end in 2010_2026")
    if (args.start or args.end) and not args.out:
        parser.error("A partial-window run requires a separate --out directory")
    paths = minute_paths(args.raw)
    full_calendar = pd.DatetimeIndex(paths)
    calendar = pd.read_parquet(args.fused, columns=["datetime"]).datetime
    check_minute_calendar(paths, calendar)
    del calendar
    if args.start:
        paths = {day: path for day, path in paths.items() if day >= pd.Timestamp(args.start)}
    if args.end:
        paths = {day: path for day, path in paths.items() if day <= pd.Timestamp(args.end)}
    if not paths:
        parser.error("No minute sessions in the requested date range")
    with locked(out / ".build_2010_2026.lock"):
        common = ["minute_loader.py", Path(__file__).name]
        fields = ["paused", "close", "vol", "amount"]
        official_sources = []
        if args.stage == "features":
            common += ["minute_factors_kernel.py", "minute_factors_spec.py"]
            fields += ["pre_close", "adj_factor"]
            official_sources = [args.raw / "stock_daily" / f"stock_daily_{year}.parquet"
                                for year in sorted({day.year for day in paths if day >= OFFICIAL_ANCHOR})]
        sig = fingerprint(args.fused, paths, common, official_sources)
        dates = pd.DatetimeIndex(paths)
        daily = pd.read_parquet(args.fused, columns=KEYS + fields,
                                filters=[("datetime", ">=", dates[0]), ("datetime", "<=", dates[-1])])
        if args.stage == "features":
            build_features(daily, paths, out, sig, args.workers, args.raw, full_calendar)
        else:
            build_alignment(daily, paths, out, sig, args.workers)


if __name__ == "__main__":
    main()
