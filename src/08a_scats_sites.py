"""
08a_scats_sites.py — builds the authoritative signalised-intersection
register from the VicRoads Traffic Lights layer and matches it to the
OpenStreetMap intersection table.

Why this matters beyond volume: the Traffic Lights layer types every
site. SITE_TYPE = INT is a signalised road intersection; POS is a
pedestrian-operated signal at mid-block. OpenStreetMap tags both as
highway=traffic_signals, which is why the OSM signalised count was
inflated. This register resolves the ambiguity and, being published by
the road authority, is authoritative rather than inferred.

It also supplies the join key to the volume data: SITE_NO in this layer
is NB_SCATS_SITE in the volume files.

    python src/08a_scats_sites.py
"""

import json
import warnings
import urllib.request
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer
import config as C

warnings.filterwarnings("ignore")
log = []
def say(m=""):
    print(m); log.append(m)

TL_URL = "https://opendata.arcgis.com/datasets/1f3cb954526b471596dbffa30e56bb32_0.geojson"


def load(stem):
    p = C.INTERIM / f"{stem}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.read_csv(C.INTERIM / f"{stem}.csv")


def main():
    say("=" * 70)
    say("STEP 8a — SCATS SITE REGISTER")
    say("=" * 70)

    # ---------- 1. download the traffic lights layer ----------
    raw = C.RAW / "traffic_lights.geojson"
    if raw.exists():
        say(f"1. TRAFFIC LIGHTS LAYER already present ({raw.stat().st_size:,} bytes)")
    else:
        say("1. DOWNLOADING VICROADS TRAFFIC LIGHTS LAYER")
        urllib.request.urlretrieve(TL_URL, raw)
        say(f"    downloaded {raw.stat().st_size:,} bytes")

    j = json.loads(raw.read_text(encoding="utf-8"))
    rows = []
    for f in j["features"]:
        p = f["properties"]
        g = f.get("geometry") or {}
        c = g.get("coordinates") or [None, None]
        rows.append({"site_no": p.get("SITE_NO"), "site_name": p.get("SITE_NAME"),
                     "site_type": p.get("SITE_TYPE"), "status": p.get("STATUS"),
                     "lon": c[0], "lat": c[1]})
    tl = pd.DataFrame(rows).dropna(subset=["site_no", "lat", "lon"])
    tl["site_no"] = tl.site_no.astype(int)
    say(f"    sites statewide: {len(tl):,}")
    say("")

    # ---------- 2. site types ----------
    say("2. SITE TYPES  (this is what OpenStreetMap could not distinguish)")
    for k, v in tl.site_type.value_counts().head(10).items():
        note = ""
        if k == "INT":      note = "  <-- signalised road intersections"
        elif k == "POS":    note = "  <-- pedestrian-operated signals, mid-block"
        say(f"    {str(k):<12} {v:>6,}{note}")
    say("")

    # ---------- 3. restrict to study area ----------
    say("3. RESTRICTING TO THE STUDY AREA")
    box = tl[(tl.lon.between(C.BBOX_WEST, C.BBOX_EAST)) &
             (tl.lat.between(C.BBOX_SOUTH, C.BBOX_NORTH))]
    say(f"    all signal sites in bounding box : {len(box):,}")
    ints = box[box.site_type == "INT"].copy()
    say(f"    of type INT (intersections)      : {len(ints):,}")
    say(f"    of type POS (pedestrian)         : {int((box.site_type == 'POS').sum()):,}")
    say("")

    # ---------- 4. match to OSM intersections ----------
    say("4. MATCHING SCATS SITES TO OSM INTERSECTIONS")
    inters = load("intersections")
    if "is_real_junction" not in inters.columns:
        inters["is_real_junction"] = inters.approach_count >= 3

    tr = Transformer.from_crs(C.CRS_GEOGRAPHIC, C.CRS_PROJECTED, always_xy=True)
    sx, sy = tr.transform(ints.lon.values, ints.lat.values)
    if {"x", "y"}.issubset(inters.columns):
        ix, iy = inters.x.values, inters.y.values
    else:
        ix, iy = tr.transform(inters.longitude.values, inters.latitude.values)

    tree = cKDTree(np.c_[ix, iy])
    dist, idx = tree.query(np.c_[sx, sy], k=1)
    ints["match_distance_m"] = dist
    ints["intersection_id"] = inters.intersection_id.values[idx]
    ints["osm_approach_count"] = inters.approach_count.values[idx]

    say("    distance from SCATS site to nearest OSM intersection:")
    for q in [50, 75, 90, 95, 99]:
        say(f"      {q}th percentile : {np.percentile(dist, q):6.1f} m")
    say("")
    say("    threshold sweep:")
    for t in [10, 20, 30, 40, 50, 75, 100]:
        n = int((dist <= t).sum())
        mark = "  <-- configured" if t == C.SCATS_MATCH_MAX_M else ""
        say(f"      {t:>4} m   {n:>5,} matched  ({n/len(ints)*100:5.1f}%){mark}")
    say("")

    matched = ints[ints.match_distance_m <= C.SCATS_MATCH_MAX_M].copy()
    say(f"    matched at {C.SCATS_MATCH_MAX_M} m: {len(matched):,} of {len(ints):,}")

    # collisions: two SCATS sites landing on one OSM intersection
    dupe = matched.intersection_id.duplicated(keep=False).sum()
    say(f"    SCATS sites that share an OSM intersection with another site: {int(dupe):,}")
    if dupe:
        say("      These are resolved by keeping the closest site per intersection.")
        matched = matched.sort_values("match_distance_m").drop_duplicates("intersection_id", keep="first")
        say(f"      after resolution: {len(matched):,}")
    say("")

    # ---------- 5. compare against the OSM signal flag ----------
    say("5. VALIDATING THE OSM SIGNAL FLAG AGAINST THE REGISTER")
    osm_sig = set(inters.loc[inters.is_signalised & inters.is_real_junction, "intersection_id"])
    reg_sig = set(matched.intersection_id)
    say(f"    OSM says signalised junction : {len(osm_sig):,}")
    say(f"    register says INT site       : {len(reg_sig):,}")
    say(f"    both agree                   : {len(osm_sig & reg_sig):,}")
    if osm_sig:
        say(f"    register sites OSM missed    : {len(reg_sig - osm_sig):,}")
        say(f"    OSM flags register lacks     : {len(osm_sig - reg_sig):,}")
        say("      The latter are most likely pedestrian-operated signals, which")
        say("      OpenStreetMap tags identically to intersection signals.")
    say("")

    # ---------- 6. save ----------
    keep = ["site_no", "site_name", "site_type", "lat", "lon",
            "intersection_id", "match_distance_m", "osm_approach_count"]
    out = C.INTERIM / "scats_sites.parquet"
    try:
        matched[keep].to_parquet(out, index=False)
    except Exception:
        out = C.INTERIM / "scats_sites.csv"
        matched[keep].to_csv(out, index=False)
    say(f"Saved: {out.name}  ({len(matched):,} sites with an intersection match)")
    say("")
    say("    sample:")
    for _, r in matched.head(5).iterrows():
        say(f"      {int(r.site_no):>6}  {str(r.site_name)[:38]:<38} -> {r.intersection_id} ({r.match_distance_m:4.1f} m)")

    s = C.SUMMARIES / "step08a_scats_sites.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
