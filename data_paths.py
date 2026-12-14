"""Shared configurable project paths.

Supports environment variable overrides so the same codebase works across local SSDs,
external drives, or cloud servers without editing code:
  - QUANT_RAW_DIR       : raw market data root (default: <repo>/data/raw)
  - QUANT_DATA_DIR      : interim/processed data root (default: <repo>/data/interim)
  - QUANT_ARTIFACTS_DIR : model/backtest/live output root (default: <repo>/artifacts)
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW = Path(os.environ.get("QUANT_RAW_DIR", str(PROJECT_ROOT / "data" / "raw"))).expanduser()
INTERIM = Path(os.environ.get("QUANT_DATA_DIR", str(PROJECT_ROOT / "data" / "interim"))).expanduser()
QLIB_DATA = INTERIM / "qlib_data_2010_2026"
FEATURES = INTERIM / "features"
CACHE = INTERIM / "cache"
ARTIFACTS = Path(os.environ.get("QUANT_ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts"))).expanduser()
