"""
config.py — every decision for the project lives here, in one place.

Why this file exists: the dataset has to be
reproducible from the raw downloads. That only holds if the choices
(study area, dates, thresholds) are written down in code rather than
typed differently each time you run something. Change a value here and
every script picks it up.
"""

from pathlib import Path

# ---------------------------------------------------------------
# 1. WHERE THINGS LIVE
# ---------------------------------------------------------------
ROOT      = Path(__file__).resolve().parent.parent
RAW       = ROOT / "data" / "raw"          # never written to after download
INTERIM   = ROOT / "data" / "interim"      # working files
PROCESSED = ROOT / "data" / "processed"    # final analysis tables
FIGURES   = ROOT / "outputs" / "figures"
SUMMARIES = ROOT / "outputs" / "summaries"  # text summaries written by each step

for d in (RAW, INTERIM, PROCESSED, FIGURES, SUMMARIES):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------
# 2. STUDY AREA
# ---------------------------------------------------------------
# Bounding box in WGS84 degrees. This is the "wider" box, roughly
# 35 x 22 km across metropolitan Melbourne. Sized empirically against
# the crash data: it holds enough signal-controlled
# intersection crashes to train on while keeping the SCATS download
# and the road-network drift within manageable limits.
BBOX_WEST, BBOX_EAST = 144.80, 145.20
BBOX_SOUTH, BBOX_NORTH = -37.92, -37.72

# ---------------------------------------------------------------
# 3. STUDY PERIOD
# ---------------------------------------------------------------
# Crash data runs 2012-01-01 to 2026-01-31 (2026 partial).
# SCATS volume runs from 2014.
# 2020 and 2021 are excluded by default: Melbourne's lockdowns made
# traffic volumes and crash patterns unrepresentative.
PERIOD_START = "2018-01-01"
PERIOD_END   = "2025-12-31"

EXCLUDE_COVID = True
COVID_START, COVID_END = "2020-03-01", "2021-12-31"

# ---------------------------------------------------------------
# 4. THRESHOLDS AND PARAMETERS
# ---------------------------------------------------------------
CRS_GEOGRAPHIC = "EPSG:4326"   # WGS84 - degrees, as published
CRS_PROJECTED  = "EPSG:7855"   # GDA2020 / MGA Zone 55 - metres, for Victoria

NODE_CONSOLIDATION_M = 15      # merge OSM nodes closer than this
CRASH_MATCH_MAX_M    = 50      # starting threshold; tuned from the histogram
SCATS_MATCH_MAX_M    = 30      # tighter: signal sites sit on the intersection

MATCHING_RATIOS = [1, 2, 3, 4]  # controls per case
CONTROL_EXCLUDE_HOURS = 1       # skip hours either side of a real crash

RANDOM_SEED = 42

# ---------------------------------------------------------------
# 5. DECODING TABLES  (verified against the real data)
# ---------------------------------------------------------------
# Sentinel codes in SPEED_ZONE that are NOT speeds.
SPEED_ZONE_SENTINELS = [777, 888, 999]

SEVERITY_LABELS = {
    1: "Fatal",
    2: "Serious injury",
    3: "Other injury",
    4: "Non-injury",        # only 4 records exist; excluded
}
SEVERITY_KEEP = [1, 2, 3]

# Traffic control codes that mean "signalised".
SIGNAL_CONTROL_CODES = [1, 2, 3]

TIMEZONE_LOCAL = "Australia/Melbourne"


def describe():
    """Print the active configuration. Run this if you forget what's set."""
    print(f"Study area : {BBOX_WEST}..{BBOX_EAST} E, {BBOX_SOUTH}..{BBOX_NORTH} N")
    print(f"Period     : {PERIOD_START} to {PERIOD_END}")
    print(f"COVID excl : {EXCLUDE_COVID} ({COVID_START} to {COVID_END})")
    print(f"Match max  : {CRASH_MATCH_MAX_M} m   Consolidation: {NODE_CONSOLIDATION_M} m")
    print(f"Seed       : {RANDOM_SEED}")


if __name__ == "__main__":
    describe()
