"""Read a sample from each raw dataset through the project's logical paths."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_paths import INTERIM, RAW
import pyarrow.parquet as pq


def main():
    for directory, pattern, columns in (
        ("stock_daily", "stock_daily_[0-9]*.parquet", ["ts_code", "close"]),
        ("1m_price", "[0-9]*/[0-9]*.parquet", ["code", "trade_time", "close"]),
    ):
        path = next(iter(sorted((RAW / directory).glob(pattern))), None)
        if path is None:
            raise SystemExit(f"No matching files under {RAW / directory}. Check the mount and setup.")
        with pq.ParquetFile(path) as source:
            batch = next(source.iter_batches(batch_size=1, columns=columns))
            print(path.relative_to(RAW), batch.to_pylist()[0])
    print("Intermediate data:", INTERIM.resolve(strict=True))


if __name__ == "__main__":
    main()
