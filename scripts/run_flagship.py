"""Thin convenience entrypoint for running Quant Flagship without installing console scripts."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_flagship.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
