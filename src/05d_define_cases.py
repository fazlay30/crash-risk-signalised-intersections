"""
05d_define_cases.py — produces the final case set for the study.

Design decision this implements:

    A CASE is a crash that the crash file records as BOTH at an
    intersection (NODE_TYPE = I) AND signal-controlled
    (TRAFFIC_CONTROL in 1/2/3), AND which can be located at an
    OpenStreetMap signalised intersection within the match threshold.

Why this rather than the F1-optimal rule from 05c: selecting cases by
the crash file's own classification makes precision 100 per cent by
construction, because every case is one the authoritative source has
already classified. The spatial match is then doing only one job -
assigning each case to a specific intersection so that matched controls
can be generated there - and the threshold should therefore be chosen to
maximise how many true cases can be located, not to balance precision
against recall.

Neither NODE_TYPE nor TRAFFIC_CONTROL becomes a model feature. Both are
on the restricted list of crash-only fields. They define the study
population here, in the same way the bounding box and date range do.

    python src/05d_define_cases.py
"""

import warnings
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from pyproj import Transformer
import config as C

warnings.filterwarnings("ignore")
log = []
def say(m=""):
    print(m); log.append(m)


def load(stem):
    p = C.INTERIM / f"{stem}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.read_csv(C.INTERIM / f"{stem}.csv")


# Threshold for LOCATING cases. Generous by design: precision is already
# guaranteed by the classification filter, so this only controls coverage.
LOCATE_MAX_M = 50


def main():
    say("=" * 70)
    say("STEP 5d — FINAL CASE SET")
    say("=" * 70)

    crashes = load("crashes_study_area")
    inters = load("intersections")
    if "is_real_junction" not in inters.columns:
        inters["is_real_junction"] = inters.approach_count >= 3

    # Prefer the VicRoads Traffic Lights register over the OpenStreetMap
    # signal tag where it is available. The register types each site, so
    # pedestrian-operated signals (SITE_TYPE = POS) are excluded, whereas
    # OpenStreetMap tags them identically to intersection signals. Using
    # the register also guarantees every case intersection has a SCATS
    # site and therefore volume data.
    reg_path = C.INTERIM / "scats_sites.parquet"
    reg_csv = C.INTERIM / "scats_sites.csv"
    if reg_path.exists() or reg_csv.exists():
        reg = load("scats_sites")
        keep_ids = set(reg.intersection_id)
        ref = inters[inters.intersection_id.isin(keep_ids)].copy()
        osm_ids = set(inters.loc[inters.is_real_junction & inters.is_signalised, "intersection_id"])
        say("POPULATION SOURCE: VicRoads Traffic Lights register (SITE_TYPE = INT)")
        say(f"    register-confirmed signalised intersections : {len(ref):,}")
        say(f"    OpenStreetMap signalised junctions          : {len(osm_ids):,}")
        say(f"    confirmed by both sources                   : {len(osm_ids & keep_ids):,}")
        say(f"    OSM flags the register does not confirm     : {len(osm_ids - keep_ids):,}")
        say("    The unconfirmed nodes are predominantly pedestrian-operated signals,")
        say("    which OpenStreetMap tags identically to intersection signals.")
        say("")
    else:
        ref = inters[inters.is_real_junction & inters.is_signalised].copy()
        say("POPULATION SOURCE: OpenStreetMap signal tag (register not found)")
        say("    Run 08a_scats_sites.py first for the authoritative register.")
        say("")

    say(f"study-area crashes                 : {len(crashes):,}")
    say(f"signalised intersections (3+ arms) : {len(ref):,}")
    say("")

    # ---------- 1. population filter ----------
    say("1. POPULATION FILTER  (crash file classification)")
    eligible = crashes[crashes.is_intersection & crashes.is_signal_controlled].copy()
    say(f"    at an intersection (NODE_TYPE=I)        : {int(crashes.is_intersection.sum()):>7,}")
    say(f"    signal-controlled (TRAFFIC_CONTROL 1-3) : {int(crashes.is_signal_controlled.sum()):>7,}")
    say(f"    BOTH  -> eligible cases                 : {len(eligible):>7,}")
    say("")

    # ---------- 2. locate ----------
    say(f"2. LOCATING CASES  (threshold {LOCATE_MAX_M} m)")
    tr = Transformer.from_crs(C.CRS_GEOGRAPHIC, C.CRS_PROJECTED, always_xy=True)
    ex, ey = tr.transform(eligible.LONGITUDE.values, eligible.LATITUDE.values)
    tree = cKDTree(np.c_[ref.x.values, ref.y.values])
    dist, idx = tree.query(np.c_[ex, ey], k=1)

    say("    coverage by threshold:")
    for t in [10, 15, 20, 25, 30, 40, 50, 75, 100]:
        n = int((dist <= t).sum())
        mark = "  <-- selected" if t == LOCATE_MAX_M else ""
        say(f"      {t:>4} m   {n:>6,}  ({n/len(eligible)*100:5.1f}% of eligible){mark}")
    say("")

    keep = dist <= LOCATE_MAX_M
    cases = eligible[keep].copy()
    cases["match_distance_m"] = dist[keep]
    cases["intersection_id"] = ref.intersection_id.values[idx[keep]]
    cases["is_case"] = 1

    lost = int((~keep).sum())
    say(f"    located   : {len(cases):,}")
    say(f"    unlocated : {lost:,} ({lost/len(eligible)*100:.1f}%) — logged, not discarded")
    say("    Unlocated cases are signal-controlled intersection crashes with no OSM")
    say("    signalised node within the threshold, most likely signals absent from")
    say("    OpenStreetMap or geocoded to a nearby non-signalised node.")
    say("")

    # ---------- 3. mis-assignment risk ----------
    say("3. MIS-ASSIGNMENT RISK")
    if len(ref) > 1:
        d2, _ = cKDTree(np.c_[ref.x.values, ref.y.values]).query(
            np.c_[ref.x.values, ref.y.values], k=2)
        spacing = d2[:, 1]
        say(f"    nearest-neighbour spacing between signalised intersections:")
        say(f"      median {np.median(spacing):6.0f} m | 10th pct {np.percentile(spacing,10):6.0f} m")
        risky = int((spacing < LOCATE_MAX_M * 2).sum())
        say(f"    intersections closer than {LOCATE_MAX_M*2} m to a neighbour: {risky:,} "
            f"({risky/len(ref)*100:.1f}%)")
        say("    A crash is only ambiguous where two signalised intersections sit closer")
        say("    together than the threshold. That share is the mis-assignment exposure.")
    say("")

    # ---------- 4. final description ----------
    say("4. FINAL CASE SET")
    say(f"    cases                                  : {len(cases):,}")
    say(f"    distinct intersections with >=1 case   : {cases.intersection_id.nunique():,}")
    say(f"    share of signalised intersections used : "
        f"{cases.intersection_id.nunique()/len(ref)*100:.1f}%")
    counts = cases.groupby("intersection_id").size()
    say(f"    cases per intersection: median {int(np.median(counts))}, "
        f"90th pct {int(np.percentile(counts,90))}, max {int(counts.max())}")
    say("")
    say("    by severity:")
    for code in C.SEVERITY_KEEP:
        n = int((cases.SEVERITY == code).sum())
        say(f"      {C.SEVERITY_LABELS[code]:<16} {n:>6,}  ({n/len(cases)*100:4.1f}%)")
    say("")
    say("    by year:")
    for y, n in cases.datetime_local.dt.year.value_counts().sort_index().items():
        say(f"      {y}  {n:>6,}")
    say("")
    say("    match distance of located cases:")
    for q in [50, 90, 99]:
        say(f"      {q}th percentile : {np.percentile(cases.match_distance_m, q):5.1f} m")
    say("")

    # ---------- 5. save ----------
    out = C.INTERIM / "cases_final.parquet"
    ref_out = C.INTERIM / "intersections_signalised.parquet"
    try:
        cases.to_parquet(out, index=False)
        ref.to_parquet(ref_out, index=False)
        eligible[~keep].to_parquet(C.INTERIM / "cases_unlocated.parquet", index=False)
    except Exception:
        out = C.INTERIM / "cases_final.csv"
        cases.to_csv(out, index=False)
        ref.to_csv(C.INTERIM / "intersections_signalised.csv", index=False)
    say(f"Saved: {out.name}  ({len(cases):,} cases)")
    say(f"Saved: intersections_signalised  ({len(ref):,} intersections)")
    say("")
    say("These two files are the input to Step 6 (weather) and Step 7 (controls).")

    s = C.SUMMARIES / "step05d_final_cases.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
