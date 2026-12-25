"""
01_check_setup.py — confirms your environment is ready before you start.

Run this FIRST. If anything is missing it tells you exactly what to
install, so you find out now rather than three scripts later.

    python src/01_check_setup.py
"""

import sys
import importlib

REQUIRED = [
    ("pandas",      "tables and joins"),
    ("numpy",       "numeric operations"),
    ("geopandas",   "spatial tables"),
    ("shapely",     "geometry"),
    ("pyproj",      "coordinate projection"),
    ("osmnx",       "OpenStreetMap road network"),
    ("networkx",    "network structure"),
    ("sklearn",     "nearest-neighbour matching"),
    ("scipy",       "spatial index"),
    ("statsmodels", "conditional logistic regression"),
    ("xgboost",     "gradient-boosted trees"),
    ("pyarrow",     "parquet files"),
    ("inflate64",   "some SCATS archives"),
    ("matplotlib",  "figures"),
]

OPTIONAL = [
    ("seaborn",     "nicer plots"),
    ("folium",      "interactive maps"),
    ("tqdm",        "progress bars"),
]


def check(name):
    try:
        m = importlib.import_module(name)
        return True, getattr(m, "__version__", "?")
    except Exception as e:
        return False, str(e)[:60]


def main():
    print("=" * 62)
    print("ENVIRONMENT CHECK")
    print("=" * 62)
    print(f"Python {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        print("  WARNING: Python 3.10 or newer is recommended.")
    print()

    missing = []
    print("Required packages")
    for name, why in REQUIRED:
        ok, info = check(name)
        mark = "OK  " if ok else "MISS"
        print(f"  [{mark}] {name:<12} {info if ok else ''}   ({why})")
        if not ok:
            missing.append(name)

    print()
    print("Optional packages")
    for name, why in OPTIONAL:
        ok, info = check(name)
        print(f"  [{'OK  ' if ok else '--  '}] {name:<12} {info if ok else 'not installed'}   ({why})")

    print()
    if missing:
        print("MISSING:", ", ".join(missing))
        print()
        print("Install them with:")
        pip_names = {"sklearn": "scikit-learn"}
        print("   conda install -c conda-forge " +
              " ".join(pip_names.get(m, m) for m in missing))
        print()
        print("Environment is NOT ready.")
        sys.exit(1)

    # config import test
    try:
        import config
        print("config.py loaded. Active settings:")
        config.describe()
    except Exception as e:
        print("config.py could not be loaded:", e)
        sys.exit(1)

    print()
    print("Environment is ready.")


if __name__ == "__main__":
    main()
