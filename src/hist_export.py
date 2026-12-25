"""
hist_export.py - export the numbers behind the match-distance histogram.

Read-only: it searches data\\interim and data\\processed for saved tables
that contain a crash-to-intersection distance column, and writes the
histogram counts (2.5 m bins, 0-200 m) to
outputs\\summaries\\hist_export.txt so the figure can be redrawn exactly.
It does not change or overwrite any of your data files.

    python src\\hist_export.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "summaries" / "hist_export.txt"
EDGES = np.arange(0, 202.5, 2.5)


def columns_of(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_schema(path).names
    return list(pd.read_csv(path, nrows=0).columns)


def load(path, cols):
    if path.suffix == ".parquet":
        return pd.read_parquet(path, columns=cols)
    return pd.read_csv(path, usecols=cols)


def main():
    lines = [f"Project folder: {ROOT}", ""]
    found = 0
    for folder in ("interim", "processed"):
        base = ROOT / "data" / folder
        if not base.exists():
            continue
        for path in sorted(list(base.rglob("*.parquet")) + list(base.rglob("*.csv"))):
            try:
                cols = [c for c in columns_of(path) if "dist" in c.lower()]
            except Exception:
                continue
            if not cols:
                continue
            for col in cols:
                try:
                    d = pd.to_numeric(load(path, [col])[col], errors="coerce")
                except Exception as e:
                    lines.append(f"{path.relative_to(ROOT)} [{col}]: could not read ({e})")
                    continue
                found += 1
                v = d.dropna().to_numpy()
                counts, _ = np.histogram(v, bins=EDGES)
                lines.append(f"FILE {path.relative_to(ROOT)}  COLUMN {col}")
                lines.append(f"  rows {len(d):,}  non-missing {len(v):,}  "
                             f"min {v.min():.2f}  median {np.median(v):.2f}  max {v.max():.2f}"
                             if len(v) else f"  rows {len(d):,}  no numeric values")
                if len(v):
                    lines.append(f"  over 200 m: {(v > 200).sum():,}   under 2 m: {(v < 2).sum():,}")
                    lines.append("  bin_start_m,count")
                    lines += [f"  {lo:g},{c}" for lo, c in zip(EDGES[:-1], counts)]
                lines.append("")
    if not found:
        lines.append("No saved table with a distance column was found in data\\interim or data\\processed.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\n... full output saved to {OUT}")


if __name__ == "__main__":
    main()
