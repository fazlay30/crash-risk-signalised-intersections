"""
05_match_crashes.py — matches each crash to its nearest intersection
and produces the match-distance histogram.

This is the step that produces the distribution of match distances, from which the threshold is chosen
empirically rather than assumed.

It also runs the validation the crash data makes possible: comparing
the OSM-derived intersection set against NODE_TYPE and TRAFFIC_CONTROL
recorded in the crash file.

    python src/05_match_crashes.py
"""

import warnings
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

warnings.filterwarnings("ignore")
log = []
def say(m=""):
    print(m); log.append(m)


def load(stem):
    p = C.INTERIM / f"{stem}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.read_csv(C.INTERIM / f"{stem}.csv")


def main():
    say("=" * 70)
    say("STEP 5 — MATCHING CRASHES TO INTERSECTIONS")
    say("=" * 70)

    crashes = load("crashes_study_area")
    inters = load("intersections")
    say(f"crashes     : {len(crashes):,}")
    say(f"intersections: {len(inters):,}  (signalised: {int(inters.is_signalised.sum()):,})")
    say("")

    # ---------- project both to metres ----------
    say("1. PROJECTING TO METRES  (EPSG:7855)")
    tr = Transformer.from_crs(C.CRS_GEOGRAPHIC, C.CRS_PROJECTED, always_xy=True)
    cx, cy = tr.transform(crashes.LONGITUDE.values, crashes.LATITUDE.values)
    if {"x", "y"}.issubset(inters.columns):
        ix, iy = inters.x.values, inters.y.values
    else:
        ix, iy = tr.transform(inters.longitude.values, inters.latitude.values)
    say("    done — distances below are in metres, not degrees")
    say("")

    # ---------- nearest neighbour ----------
    say("2. NEAREST-NEIGHBOUR MATCH")
    tree = cKDTree(np.c_[ix, iy])
    dist, idx = tree.query(np.c_[cx, cy], k=1)
    crashes = crashes.copy()
    crashes["match_distance_m"] = dist
    crashes["intersection_id"] = inters.intersection_id.values[idx]
    crashes["matched_is_signalised"] = inters.is_signalised.values[idx]
    say(f"    median distance : {np.median(dist):7.1f} m")
    say(f"    mean distance   : {dist.mean():7.1f} m")
    for q in [50, 75, 90, 95, 99]:
        say(f"    {q}th percentile : {np.percentile(dist, q):7.1f} m")
    say("")

    # ---------- threshold sweep ----------
    say("3. THRESHOLD SWEEP  (choose empirically, do not assume)")
    say("    threshold   crashes kept    % kept")
    for t in [10, 20, 25, 30, 40, 50, 75, 100, 150]:
        k = int((dist <= t).sum())
        mark = "  <-- configured" if t == C.CRASH_MATCH_MAX_M else ""
        say(f"    {t:>6} m    {k:>10,}    {k/len(dist)*100:5.1f}%{mark}")
    say("")

    # ---------- histogram ----------
    say("4. MATCH-DISTANCE HISTOGRAM")
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.hist(dist[dist <= 200], bins=80, color="#3E5866", edgecolor="white", linewidth=0.4)
    ax.axvline(C.CRASH_MATCH_MAX_M, color="#E8943A", lw=2,
               label=f"threshold = {C.CRASH_MATCH_MAX_M} m")
    ax.set_xlabel("Distance from crash to nearest intersection (metres)")
    ax.set_ylabel("Number of crashes")
    ax.set_title("Crash-to-intersection match distances", fontweight="bold", color="#1C2A35")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fp = C.FIGURES / "match_distance_histogram.png"
    fig.savefig(fp, dpi=150)
    say(f"    saved: {fp.name}")
    say("")

    # ---------- validation against the crash data's own flags ----------
    say("5. VALIDATION AGAINST THE CRASH DATA'S OWN CLASSIFICATION")
    within = crashes[crashes.match_distance_m <= C.CRASH_MATCH_MAX_M]
    say(f"    crashes within threshold: {len(within):,}")
    if "is_intersection" in within.columns:
        agree = (within.is_intersection).mean() * 100
        say(f"    of those, share the crash file flags as NODE_TYPE=I : {agree:5.1f}%")
    if "is_signal_controlled" in within.columns:
        both = int((within.is_signal_controlled & within.matched_is_signalised).sum())
        crash_says = int(within.is_signal_controlled.sum())
        osm_says = int(within.matched_is_signalised.sum())
        say(f"    crash file says signal-controlled : {crash_says:,}")
        say(f"    OSM says matched node signalised  : {osm_says:,}")
        say(f"    both agree                        : {both:,}")
        if crash_says:
            say(f"    agreement rate                    : {both/crash_says*100:5.1f}%")
    say("")

    # ---------- save ----------
    kept = crashes[crashes.match_distance_m <= C.CRASH_MATCH_MAX_M].copy()
    dropped = len(crashes) - len(kept)
    say("6. RESULT")
    say(f"    matched and kept : {len(kept):,}")
    say(f"    beyond threshold : {dropped:,} ({dropped/len(crashes)*100:.1f}%) — logged, not discarded")
    sig = kept[kept.matched_is_signalised]
    say(f"    at signalised intersections: {len(sig):,}")

    out = C.INTERIM / "crashes_matched.parquet"
    try:
        kept.to_parquet(out, index=False)
        crashes[crashes.match_distance_m > C.CRASH_MATCH_MAX_M].to_parquet(
            C.INTERIM / "crashes_unmatched.parquet", index=False)
    except Exception:
        out = C.INTERIM / "crashes_matched.csv"
        kept.to_csv(out, index=False)
    say(f"    saved: {out.name}")

    s = C.SUMMARIES / "step05_matching.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
