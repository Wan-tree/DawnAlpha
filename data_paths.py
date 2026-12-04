"""Shared project paths. Import from project code or a root-level notebook."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW = PROJECT_ROOT / "data" / "raw"
INTERIM = PROJECT_ROOT / "data" / "interim"
QLIB_DATA = INTERIM / "qlib_data"
FEATURES = INTERIM / "features"
CACHE = INTERIM / "cache"
ARTIFACTS = PROJECT_ROOT / "artifacts"
