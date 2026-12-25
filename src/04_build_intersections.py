"""
04_build_intersections.py — builds the intersection reference table,
the spatial spine that everything else attaches to.

  1. Downloads the drivable road network for the study bounding box
  2. Projects it to metres (EPSG:7855)
  3. Consolidates OSM nodes closer than ~15 m into one logical intersection
  4. Keeps signalised intersections
  5. Derives approach count, junction form, speed limit, lane count
  6. Saves the reference table and writes a summary

The first run downloads from the Overpass API and may take a few
minutes. The result is cached, so later runs are fast.

    python src/04_build_intersections.py
"""

import warnings
import pandas as pd
import numpy as np
import osmnx as ox
import config as C

warnings.filterwarnings("ignore")
ox.settings.use_cache = True
ox.settings.cache_folder = str(C.INTERIM / "osm_cache")


# --- OSMnx API compatibility -------------------------------------------
# OSMnx v2 moved functions into submodules. This finds them either way,
# so the script runs on both v1.x and v2.x.
def _fn(*candidates):
    for path in candidates:
        obj = ox
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError(
        f"Could not find any of {candidates} in osmnx {ox.__version__}. "
    )


graph_from_bbox = _fn("graph.graph_from_bbox", "graph_from_bbox")
project_graph   = _fn("projection.project_graph", "project_graph")
graph_to_gdfs   = _fn("convert.graph_to_gdfs", "graph_to_gdfs")
consolidate     = _fn("simplification.consolidate_intersections",
                      "consolidate_intersections")
features_from_bbox = _fn("features.features_from_bbox", "features_from_bbox")

log = []
def say(m=""):
    print(m); log.append(m)


def parse_maxspeed(v):
    """maxspeed is free text: '60', '60 km/h', ['50','60'], 'AU:urban'."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, list):
        vals = [parse_maxspeed(x) for x in v]
        vals = [x for x in vals if not pd.isna(x)]
        return max(vals) if vals else np.nan
    s = str(v).lower().replace("km/h", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_lanes(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, list):
        vals = [parse_lanes(x) for x in v]
        vals = [x for x in vals if not pd.isna(x)]
        return max(vals) if vals else np.nan
    try:
        return int(float(str(v)))
    except ValueError:
        return np.nan


def main():
    say("=" * 70)
    say("STEP 4 — INTERSECTION REFERENCE TABLE")
    say("=" * 70)
    say(f"Bounding box: {C.BBOX_WEST}..{C.BBOX_EAST} E, {C.BBOX_SOUTH}..{C.BBOX_NORTH} N")
    say("")

    # ---------- 1. download ----------
    say("1. DOWNLOADING ROAD NETWORK FROM OPENSTREETMAP")
    say("    (first run may take several minutes)")
    bbox = (C.BBOX_WEST, C.BBOX_SOUTH, C.BBOX_EAST, C.BBOX_NORTH)
    G = graph_from_bbox(bbox=bbox, network_type="drive", simplify=True)
    say(f"    raw graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

    signals_in_graph = [n for n, d in G.nodes(data=True)
                        if d.get("highway") == "traffic_signals"]
    say(f"    signal nodes surviving graph simplification: {len(signals_in_graph):,}")

    # Simplification discards nodes that are not topological junctions, and in
    # OSM the traffic_signals tag often sits just before the junction rather
    # than on it. Query the raw features instead so none are lost.
    say("    querying raw traffic_signals features (unsimplified) ...")
    sig_gdf = features_from_bbox(bbox=bbox, tags={"highway": "traffic_signals"})
    sig_gdf = sig_gdf[sig_gdf.geometry.type == "Point"].to_crs(C.CRS_PROJECTED)
    say(f"    raw traffic_signals nodes in the study area: {len(sig_gdf):,}")
    say("")

    # ---------- 2. tag coverage ----------
    say("2. TAG COVERAGE")
    edges = graph_to_gdfs(G, nodes=False)
    for tag in ["maxspeed", "lanes", "highway", "name"]:
        if tag in edges.columns:
            pct = edges[tag].notna().mean() * 100
            say(f"    {tag:<10} present on {pct:5.1f}% of edges")
        else:
            say(f"    {tag:<10} not present at all")
    say("")

    # ---------- 3. consolidate ----------
    say("3. CONSOLIDATING CLOSELY SPACED NODES")
    Gp = project_graph(G, to_crs=C.CRS_PROJECTED)
    say(f"    projected to {C.CRS_PROJECTED}")
    for tol in [10, C.NODE_CONSOLIDATION_M, 20, 25]:
        g = consolidate(Gp, tolerance=tol, rebuild_graph=True, dead_ends=False)
        mark = "  <-- configured" if tol == C.NODE_CONSOLIDATION_M else ""
        say(f"    tolerance {tol:>3} m -> {g.number_of_nodes():,} nodes{mark}")
        if tol == C.NODE_CONSOLIDATION_M:
            Gc = g
    say("")

    # ---------- 4. build the table ----------
    say("4. BUILDING THE REFERENCE TABLE")
    nodes = graph_to_gdfs(Gc, edges=False)
    node_ids = list(nodes.index)
    nodes = nodes.reset_index()
    # the id column is called osmid, osmid_original or index depending on version
    id_col = next((c for c in ("osmid", "osmid_original", "index")
                   if c in nodes.columns), nodes.columns[0])
    say(f"    node id column: {id_col}")
    nodes["intersection_id"] = ["INT" + str(i).zfill(6) for i in range(len(nodes))]
    # Count DISTINCT NEIGHBOURS, not graph degree. Gc is a directed multigraph,
    # so a two-way street contributes two edges and a 4-arm crossroads would
    # otherwise register as degree 8.
    nodes["approach_count"] = [
        len((set(Gc.predecessors(n)) | set(Gc.successors(n))) - {n})
        for n in node_ids
    ]

    def junction_form(k):
        if k <= 1:  return "Dead end"
        if k == 2:  return "Through/curve"
        if k == 3:  return "T-junction"
        if k == 4:  return "Crossroads"
        return "Multiple (5+ arms)"
    nodes["junction_form"] = nodes.approach_count.map(junction_form)

    # A consolidated node is signalised if a raw traffic_signals node lies
    # within the consolidation radius of it.
    from scipy.spatial import cKDTree as _KD
    if len(sig_gdf):
        tree = _KD(np.c_[sig_gdf.geometry.x.values, sig_gdf.geometry.y.values])
        d, _ = tree.query(np.c_[nodes.x.values, nodes.y.values], k=1)
        radius = C.NODE_CONSOLIDATION_M * 2
        nodes["is_signalised"] = d <= radius
        nodes["signal_distance_m"] = d
        say(f"    signal match radius: {radius} m")
    else:
        nodes["is_signalised"] = False
        nodes["signal_distance_m"] = np.nan
        say("    WARNING: no raw traffic_signals features returned.")

    nodes["is_real_junction"] = nodes.approach_count >= 3

    say(f"    consolidated intersections : {len(nodes):,}")
    say(f"    junctions with 3+ arms     : {int(nodes.is_real_junction.sum()):,}")
    say(f"    signalised (OSM tag)       : {int(nodes.is_signalised.sum()):,}")
    say(f"    approach-count range       : {int(nodes.approach_count.min())} to {int(nodes.approach_count.max())}")
    say("    junction form distribution:")
    for k, v in nodes.junction_form.value_counts().items():
        say(f"      {k:<20} {v:>6,}")
    say("")

    # --- signal density plausibility check ---
    area_km2 = ((C.BBOX_EAST - C.BBOX_WEST) * 88.0) * ((C.BBOX_NORTH - C.BBOX_SOUTH) * 111.0)
    dens = int(nodes.is_signalised.sum()) / area_km2 if area_km2 else 0
    say("    SIGNAL COVERAGE CHECK")
    say(f"      study area          : {area_km2:,.0f} km2")
    say(f"      OSM signal density  : {dens:.2f} signalised intersections per km2")
    say("      Victoria operates over 4,000 SCATS signal sites statewide. A density")
    say("      below roughly 1 per km2 in metropolitan Melbourne indicates incomplete")
    say("      OpenStreetMap tagging rather than an absence of signals. SCATS site")
    say("      locations are the authoritative register.")
    say("")

    # ---------- 5. attach edge attributes ----------
    say("5. ATTACHING ROAD ATTRIBUTES TO EACH INTERSECTION")
    ge = graph_to_gdfs(Gc, nodes=False).reset_index()
    ge["speed_parsed"] = ge["maxspeed"].map(parse_maxspeed) if "maxspeed" in ge.columns else np.nan
    ge["lanes_parsed"] = ge["lanes"].map(parse_lanes) if "lanes" in ge.columns else np.nan
    HIER = {"motorway":7,"trunk":6,"primary":5,"secondary":4,"tertiary":3,
            "unclassified":2,"residential":1,"living_street":0}
    def rank(h):
        if isinstance(h, list):
            return max((HIER.get(str(x).replace("_link",""), 0) for x in h), default=0)
        return HIER.get(str(h).replace("_link", ""), 0)
    ge["class_rank"] = ge["highway"].map(rank)

    agg = ge.groupby("u").agg(
        speed_limit=("speed_parsed", "max"),
        lane_count=("lanes_parsed", "max"),
        class_rank=("class_rank", "max"),
    ).reset_index()
    nodes = nodes.merge(agg, left_on=id_col, right_on="u", how="left")

    say(f"    speed_limit known : {nodes.speed_limit.notna().mean()*100:5.1f}% of intersections")
    say(f"    lane_count known  : {nodes.lane_count.notna().mean()*100:5.1f}%")
    say("")

    # ---------- 6. save ----------
    keep = ["intersection_id", "x", "y", "approach_count", "junction_form",
            "is_signalised", "is_real_junction", "signal_distance_m",
            "speed_limit", "lane_count", "class_rank"]
    out_tbl = nodes[[c for c in keep if c in nodes.columns]].copy()
    # add geographic coordinates alongside the projected ones
    g_geo = nodes.to_crs(C.CRS_GEOGRAPHIC)
    out_tbl["longitude"] = g_geo.geometry.x.values
    out_tbl["latitude"] = g_geo.geometry.y.values

    out = C.INTERIM / "intersections.parquet"
    try:
        out_tbl.to_parquet(out, index=False)
    except Exception:
        out = C.INTERIM / "intersections.csv"
        out_tbl.to_csv(out, index=False)
    say(f"Saved: {out.name}  ({len(out_tbl):,} intersections)")

    s = C.SUMMARIES / "step04_intersections.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
