"""Read Shanghai-local minute bars with canonical stock keys and units."""
from dataclasses import dataclass
from datetime import time
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..config import PathConfig

_DEFAULT_PATHS = PathConfig.from_env()
ROOT = _DEFAULT_PATHS.data_dir.parent
RAW = _DEFAULT_PATHS.raw_dir
FUSED_DAILY = _DEFAULT_PATHS.fused_daily
ALIGNMENT = _DEFAULT_PATHS.alignment_table
SLOTS = np.array([*range(570, 691), *range(781, 901)], dtype=np.int16)
N_SLOTS = len(SLOTS)
PRICES = ("open", "high", "low", "close")
VALUES = (*PRICES, "vol", "amount", "pre_close")
LIMIT_FIELDS = ("limit_up_price", "limit_down_price", "limit_up_price_asof_open", "limit_down_price_asof_open")
DAILY_FIELDS = ("adj_factor", "pre_close", *LIMIT_FIELDS, "circ_mv", "float_share")
KEYS = ["datetime", "instrument"]
FIRST_MINUTE_DAY = pd.Timestamp("2010-01-04")
LAST_MINUTE_DAY = pd.Timestamp("2026-04-10")


def minute_paths(raw=RAW):
    paths = {}
    for path in (raw / "1m_price").glob("[0-9]*/[0-9]*.parquet"):
        if not re.fullmatch(r"\d{8}", path.stem):
            continue
        day = pd.Timestamp(path.stem)
        if day in paths or path.parent.name != str(day.year):
            raise ValueError(f"Ambiguous minute source for {day}: {path}")
        paths[day] = path
    return dict(sorted(paths.items()))


def check_minute_calendar(paths, calendar):
    expected = pd.DatetimeIndex(calendar).unique().sort_values()
    expected = expected[(expected >= FIRST_MINUTE_DAY) & (expected <= LAST_MINUTE_DAY)]
    actual = pd.DatetimeIndex(paths)
    missing, extra = expected.difference(actual), actual.difference(expected)
    if len(missing) or len(extra) or len(actual) != 3949:
        raise ValueError(f"Minute calendar {len(actual)} days, missing={list(missing)}, extra={list(extra)}")


@dataclass
class MinuteSession:
    day: pd.Timestamp
    instruments: np.ndarray
    grids: dict
    present: np.ndarray
    duplicates: np.ndarray
    off_session: np.ndarray


def _time_slot(value, day):
    if value is None:
        return -1
    try:
        timestamp = pd.Timestamp(value)
    except (ValueError, TypeError):
        return -1
    if pd.isna(timestamp):
        return -1
    if timestamp.tzinfo:
        timestamp = timestamp.tz_convert("Asia/Shanghai").tz_localize(None)
    if timestamp.normalize() != day or timestamp != timestamp.floor("min"):
        return -1
    minute = timestamp.hour * 60 + timestamp.minute
    if 570 <= minute <= 690:
        return minute - 570
    if 781 <= minute <= 900:
        return minute - 660
    return -1


def read_session(path, active_instruments=None, *, n_slots=N_SLOTS):
    """Decode once and keep the last source record per stock and minute.

    The minute source already uses shares and yuan. Positive source prices on
    zero-trade bars remain marks. Invalid prices, amounts or volumes stay
    missing, and absent bars stay absent.
    """
    day = pd.Timestamp(path.stem)
    table = pq.ParquetFile(path).read(columns=["code", "trade_time", *VALUES], use_threads=False)
    codes = pc.dictionary_encode(table["code"].combine_chunks())
    code_names = codes.dictionary.to_pylist()
    allowed = None if active_instruments is None else set(active_instruments)
    ids = []
    instruments = []
    for idx, code in enumerate(code_names):
        if code is None or not re.fullmatch(r"\d{6}\.(SH|SZ)", code) or code == "300114.SZ":
            continue
        instrument = code[-2:] + code[:6]
        if allowed is None or instrument in allowed:
            ids.append(idx)
            instruments.append(instrument)

    row_map = np.full(len(code_names) + 1, -1, dtype=np.int32)
    row_map[ids] = np.arange(len(ids))
    code_ids = codes.indices.fill_null(-1).to_numpy()
    row = row_map[code_ids]
    times = pc.dictionary_encode(table["trade_time"].combine_chunks())
    slot_lookup = np.array([*(_time_slot(t, day) for t in times.dictionary.to_pylist()), -1])
    slot = slot_lookup[times.indices.fill_null(-1).to_numpy()]
    seen = (row >= 0) & (slot >= 0) & (slot < n_slots)
    outside = np.bincount(row[(row >= 0) & (slot < 0)], minlength=len(ids))
    positions = row[seen] * n_slots + slot[seen]
    shape = (len(ids), n_slots)
    counts = np.bincount(positions, minlength=len(ids) * n_slots).reshape(shape)
    last = np.full(len(ids) * n_slots, -1, dtype=np.int32)
    np.maximum.at(last, positions, np.flatnonzero(seen))
    retained = np.flatnonzero(last >= 0)
    grids = {}
    for col in VALUES:
        flat = np.full(last.shape, np.nan, dtype=np.float64)
        flat[retained] = table[col].to_numpy()[last[retained]]
        grids[col] = flat.reshape(shape)

    valid_prices = np.logical_and.reduce([np.isfinite(grids[c]) & (grids[c] > 0) for c in PRICES])
    for col in PRICES:
        grids[col][~valid_prices] = np.nan
    for col in ("vol", "amount"):
        values = grids[col]
        values[~np.isfinite(values) | (values < 0)] = np.nan
    return MinuteSession(day, np.array(instruments, dtype="U8"), grids, counts > 0,
                         np.maximum(counts - 1, 0), outside)


def session_summary(session):
    """Keep valid, zero-trade, duplicate and anomalous-time counts distinct."""
    grids = session.grids
    valid = np.isfinite(grids["close"]) & np.isfinite(grids["vol"]) & np.isfinite(grids["amount"])
    traded = valid & (grids["vol"] > 0) & (grids["amount"] > 0)
    rows = np.arange(len(session.instruments))
    last = N_SLOTS - 1 - np.argmax(np.isfinite(grids["close"])[:, ::-1], axis=1)
    first_trade = np.argmax(traded, axis=1)
    with np.errstate(invalid="ignore"):
        high = np.max(np.where(traded, grids["high"], -np.inf), axis=1)
        low = np.min(np.where(traded, grids["low"], np.inf), axis=1)
    return pd.DataFrame({
        "datetime": session.day, "instrument": session.instruments,
        "minute_present": session.present.any(axis=1),
        "valid_bars": valid.sum(axis=1).astype("int16"),
        "positive_trade_bars": traded.sum(axis=1).astype("int16"),
        "zero_trade_bars": (valid & (grids["vol"] == 0) & (grids["amount"] == 0)).sum(axis=1).astype("int16"),
        "duplicate_bars": session.duplicates.sum(axis=1).astype("int32"),
        "off_session_bars": session.off_session.astype("int32"),
        "is_complete_session": valid.all(axis=1),
        "minute_vol_shares": np.nansum(grids["vol"], axis=1),
        "minute_amount_yuan": np.nansum(grids["amount"], axis=1),
        "minute_close": grids["close"][rows, last],
        "open_1m": np.where(traded.any(axis=1), grids["open"][rows, first_trade], np.nan),
        "high_1m": np.where(np.isfinite(high), high, np.nan),
        "low_1m": np.where(np.isfinite(low), low, np.nan),
    })


def alignment_rows(session, daily):
    summary = session_summary(session).drop(columns=["open_1m", "high_1m", "low_1m"])
    audit = daily[KEYS + ["paused", "close", "vol", "amount"]].merge(
        summary, how="outer", on=KEYS, validate="one_to_one", indicator=True
    )
    audit["daily_present"] = audit.pop("_merge").ne("right_only")
    audit["daily_active"] = audit.daily_present & audit.paused.eq(0)
    for col in ["minute_present", "is_complete_session"]:
        audit[col] = audit[col].eq(True)
    for col in ["valid_bars", "positive_trade_bars", "zero_trade_bars", "duplicate_bars", "off_session_bars"]:
        audit[col] = audit[col].fillna(0).astype(summary[col].dtype)
    audit["daily_vol_shares"] = audit.pop("vol") * 100.0
    audit["daily_amount_yuan"] = audit.pop("amount") * 1000.0
    audit["volume_ratio"] = audit.minute_vol_shares / audit.daily_vol_shares.where(audit.daily_vol_shares > 0)
    audit["amount_ratio"] = audit.minute_amount_yuan / audit.daily_amount_yuan.where(audit.daily_amount_yuan > 0)
    audit["close_relative_error"] = audit.minute_close / audit.close - 1
    audit["close_aligned"] = (audit.minute_close - audit.pop("close")).abs() <= 0.005
    audit["vol_amt_aligned"] = (
        audit.daily_active & audit.minute_present
        & np.isclose(audit.minute_vol_shares, audit.daily_vol_shares, rtol=0.001, atol=1.0)
        & np.isclose(audit.minute_amount_yuan, audit.daily_amount_yuan, rtol=0.001, atol=1.0)
    )
    return audit.drop(columns="paused").sort_values(KEYS, ignore_index=True)


def _clock_minute(clock):
    value = time.fromisoformat(clock)
    return value.hour * 60 + value.minute + (value.second + value.microsecond / 1e6) / 60


def load_aligned_minutes(day, instruments=None, start_time="09:30", end_time="15:00",
                         *, raw=RAW, fused_daily=FUSED_DAILY, attach_daily=True):
    """Read one session, inclusive clock bounds, with a unique sorted stock/time index.

    Adjusted price = raw price × adj_factor. Adjusted share volume is divided
    by the same factor and amount stays in yuan. Daily market cap and share
    metadata retain the source's ten-thousand units and end-of-day availability.
    """
    day = pd.Timestamp(day)
    if day.tzinfo:
        day = day.tz_convert("Asia/Shanghai").tz_localize(None)
    day = day.normalize()
    begin, end = _clock_minute(start_time), _clock_minute(end_time)
    if begin > end:
        raise ValueError("start_time must be <= end_time")
    if isinstance(instruments, str):
        instruments = [instruments]
    columns = ["instrument", "paused", *DAILY_FIELDS] if attach_daily else ["instrument", "paused"]
    filters = [("datetime", "=", day), ("paused", "=", 0)]
    if instruments is not None:
        filters.append(("instrument", "in", list(instruments)))
    daily = pd.read_parquet(fused_daily, columns=columns, filters=filters).set_index("instrument")
    path = raw / "1m_price" / str(day.year) / f"{day:%Y%m%d}.parquet"
    session = read_session(path, daily.index)
    row, slot = np.nonzero(session.present & (SLOTS >= begin) & (SLOTS <= end))
    frame = pd.DataFrame({
        "instrument": session.instruments[row],
        "timestamp": day + pd.to_timedelta(SLOTS[slot], unit="min"),
        **{col: session.grids[col][row, slot] for col in (*PRICES, "vol", "amount")},
    }).rename(columns={"vol": "volume_shares", "amount": "amount_yuan"})
    frame.insert(0, "datetime", day)
    if attach_daily:
        frame = frame.join(daily[list(DAILY_FIELDS)], on="instrument", validate="many_to_one")
        for col in (*PRICES, "pre_close", *LIMIT_FIELDS):
            frame[f"{col}_adj"] = frame[col] * frame.adj_factor
        frame["volume_adj"] = frame.volume_shares / frame.adj_factor
    return frame.set_index(["datetime", "instrument", "timestamp"]).sort_index()
