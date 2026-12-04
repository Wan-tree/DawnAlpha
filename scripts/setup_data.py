"""Configure this checkout once, using only the Python standard library."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_paths import ARTIFACTS, CACHE, FEATURES, INTERIM, QLIB_DATA, RAW


def overlap(a, b):
    return a == b or a in b.parents or b in a.parents


def link_directory(link, target):
    if os.path.lexists(link):
        if link.is_dir() and link.samefile(target):
            return
        raise ValueError(f"{link} already exists. Move it aside before changing its target.")
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def configure(raw, interim):
    raw = raw.expanduser().resolve(strict=True)
    for dataset in ("stock_daily", "1m_price"):
        if not (raw / dataset).is_dir():
            raise ValueError(f"Missing raw dataset directory: {raw / dataset}")
    target = interim.expanduser().resolve(strict=True) if interim else INTERIM.resolve()
    if interim and not target.is_dir():
        raise ValueError(f"Expected an existing directory: {target}")
    if overlap(raw, target) or overlap(raw, ARTIFACTS.resolve()) or overlap(target, ARTIFACTS.resolve()):
        raise ValueError("Raw data, intermediate data and artifacts require separate directories.")
    if overlap(raw, RAW.parent.resolve()) or (interim and target in INTERIM.parents):
        raise ValueError("Choose data directories outside their own link paths.")
    if not interim and os.path.lexists(INTERIM) and not INTERIM.is_dir():
        raise ValueError(f"Intermediate directory unavailable: {INTERIM}")
    RAW.parent.mkdir(exist_ok=True)
    link_directory(RAW, raw)
    if interim:
        link_directory(INTERIM, target)
    else:
        INTERIM.mkdir(exist_ok=True)
    for folder in (QLIB_DATA, FEATURES, CACHE, ARTIFACTS / "models", ARTIFACTS / "outputs"):
        folder.mkdir(parents=True, exist_ok=True)
    for folder in (RAW, INTERIM, ARTIFACTS):
        print(f"{folder} -> {folder.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path, help="Existing raw dataset root")
    parser.add_argument("--interim", type=Path, help="Existing destination for derived data")
    args = parser.parse_args()
    try:
        configure(args.raw, args.interim)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Setup failed: {error}\n")
