"""
03_prepare_crash_data.py — cleans the raw crash tables and filters them
to the study area and period defined in config.py.

What it actually does, in order:
  1. Loads accident and node
  2. De-duplicates node  (405,918 rows -> ~200,267)
  3. Joins them, checking the row count does not multiply
  4. Parses date + time into one timezone-aware datetime
  5. Decodes severity; drops the 4 non-injury records
  6. Decodes SPEED_ZONE sentinels 777/888/999 to Unknown
  7. Aggregates person and vehicle to one row per crash
  8. Flags signal-controlled crashes from TRAFFIC_CONTROL
  9. Filters to the study bounding box and period
 10. Saves the result and writes a text summary

    python src/03_prepare_crash_data.py
"""

import warnings
import pandas as pd
import numpy as np
import config as C

warnings.filterwarnings("ignore")

log = []


def say(msg=""):
    print(msg)
    log.append(msg)


def check_rows(name, before, after, expect_same=True):
    """The row-count integrity check."""
    change = after - before
    status = "OK" if (change == 0 or not expect_same) else "!! ROW COUNT CHANGED"
    say(f"    {name:<38} {before:>8,} -> {after:>8,}  ({change:+,})  {status}")
    return after


def main():
    say("=" * 70)
    say("STEP 3 — CRASH DATA PREPARATION")
    say("=" * 70)
    say(f"Study area : {C.BBOX_WEST}..{C.BBOX_EAST} E, {C.BBOX_SOUTH}..{C.BBOX_NORTH} N")
    say(f"Period     : {C.PERIOD_START} to {C.PERIOD_END}")
    say("")

    # ---------- 1. load ----------
    say("1. LOADING RAW TABLES")
    acc = pd.read_csv(C.RAW / "accident.csv", low_memory=False)
    nod = pd.read_csv(C.RAW / "node.csv", low_memory=False)
    per = pd.read_csv(C.RAW / "person.csv", low_memory=False)
    veh = pd.read_csv(C.RAW / "vehicle.csv", low_memory=False)
    say(f"    accident {len(acc):>8,} rows | node {len(nod):>8,} | person {len(per):>8,} | vehicle {len(veh):>8,}")
    say("")

    # ---------- 2. de-duplicate node ----------
    say("2. DE-DUPLICATING THE NODE TABLE")
    dup_ratio = len(nod) / nod.ACCIDENT_NO.nunique()
    say(f"    node rows per unique accident: {dup_ratio:.2f}")
    coord_disagree = int(
        (nod.groupby("ACCIDENT_NO")[["LATITUDE", "LONGITUDE"]].nunique() > 1).any(axis=1).sum()
    )
    say(f"    accidents whose duplicate rows disagree on coordinates: {coord_disagree}")
    if coord_disagree:
        say("    !! Duplicates are NOT identical — investigate before continuing.")
    nod = nod.drop_duplicates(subset=["ACCIDENT_NO"], keep="first")
    say(f"    after de-duplication: {len(nod):,} rows")
    say("")

    # ---------- 3. join ----------
    say("3. JOINING ACCIDENT TO NODE  (row-count integrity check)")
    before = len(acc)
    df = acc.merge(
        nod[["ACCIDENT_NO", "NODE_ID", "NODE_TYPE", "LATITUDE", "LONGITUDE", "LGA_NAME"]],
        on="ACCIDENT_NO", how="left",
    )
    check_rows("accident + node", before, len(df))
    no_coords = int(df.LATITUDE.isna().sum())
    say(f"    crashes with no coordinates: {no_coords:,} ({no_coords/len(df)*100:.2f}%) — excluded")
    df = df[df.LATITUDE.notna()].copy()
    say("")

    # ---------- 4. datetime ----------
    say("4. PARSING DATE AND TIME")
    df["datetime_local"] = pd.to_datetime(
        df.ACCIDENT_DATE.astype(str) + " " + df.ACCIDENT_TIME.astype(str), errors="coerce"
    )
    bad = int(df.datetime_local.isna().sum())
    say(f"    parse failures: {bad:,}")
    df = df[df.datetime_local.notna()].copy()
    # localise, then convert to UTC for the weather join
    df["datetime_local"] = df.datetime_local.dt.tz_localize(
        C.TIMEZONE_LOCAL, ambiguous="NaT", nonexistent="shift_forward"
    )
    amb = int(df.datetime_local.isna().sum())
    if amb:
        say(f"    ambiguous times at a daylight-saving transition: {amb:,} — excluded")
        df = df[df.datetime_local.notna()].copy()
    df["datetime_utc"] = df.datetime_local.dt.tz_convert("UTC")
    df["hour_utc"] = df.datetime_utc.dt.floor("h")
    say(f"    range: {df.datetime_local.min()}  ->  {df.datetime_local.max()}")
    say("")

    # ---------- 5. severity ----------
    say("5. DECODING SEVERITY")
    df["severity_label"] = df.SEVERITY.map(C.SEVERITY_LABELS)
    for code, label in C.SEVERITY_LABELS.items():
        say(f"    {code} {label:<16} {int((df.SEVERITY == code).sum()):>8,}")
    before = len(df)
    df = df[df.SEVERITY.isin(C.SEVERITY_KEEP)].copy()
    say(f"    dropped non-injury records: {before - len(df)}")
    say("")

    # ---------- 6. speed zone sentinels ----------
    say("6. DECODING SPEED_ZONE SENTINELS")
    for s in C.SPEED_ZONE_SENTINELS:
        say(f"    sentinel {s}: {int((df.SPEED_ZONE == s).sum()):>7,} records")
    df["speed_zone_clean"] = df.SPEED_ZONE.where(~df.SPEED_ZONE.isin(C.SPEED_ZONE_SENTINELS))
    df["speed_zone_known"] = df.speed_zone_clean.notna()
    pct = (~df.speed_zone_known).mean() * 100
    say(f"    set to Unknown: {int((~df.speed_zone_known).sum()):,} ({pct:.1f}%)")
    say("")

    # ---------- 7. aggregate person and vehicle ----------
    say("7. AGGREGATING PERSON AND VEHICLE")
    say(f"    person rows per crash : {len(per)/per.ACCIDENT_NO.nunique():.2f}")
    say(f"    vehicle rows per crash: {len(veh)/veh.ACCIDENT_NO.nunique():.2f}")
    per_agg = per.groupby("ACCIDENT_NO").agg(
        n_people=("PERSON_ID", "count"),
        worst_injury=("INJ_LEVEL", "min"),
    ).reset_index()
    veh_agg = veh.groupby("ACCIDENT_NO").agg(
        n_vehicles=("VEHICLE_ID", "count"),
        traffic_control=("TRAFFIC_CONTROL", "min"),
    ).reset_index()
    before = len(df)
    df = df.merge(per_agg, on="ACCIDENT_NO", how="left").merge(veh_agg, on="ACCIDENT_NO", how="left")
    check_rows("after person + vehicle aggregates", before, len(df))
    say("")

    # ---------- 8. signal flag ----------
    say("8. FLAGGING SIGNAL-CONTROLLED CRASHES")
    df["is_signal_controlled"] = df.traffic_control.isin(C.SIGNAL_CONTROL_CODES)
    say(f"    signal-controlled: {int(df.is_signal_controlled.sum()):,} of {len(df):,}")
    df["is_intersection"] = df.NODE_TYPE == "I"
    say(f"    at an intersection (NODE_TYPE=I): {int(df.is_intersection.sum()):,}")
    say("")

    # ---------- 9. filter ----------
    say("9. FILTERING TO STUDY AREA AND PERIOD")
    n0 = len(df)
    in_box = (df.LONGITUDE.between(C.BBOX_WEST, C.BBOX_EAST) &
              df.LATITUDE.between(C.BBOX_SOUTH, C.BBOX_NORTH))
    df = df[in_box].copy()
    say(f"    within bounding box      : {len(df):>8,}  (from {n0:,})")

    start = pd.Timestamp(C.PERIOD_START, tz=C.TIMEZONE_LOCAL)
    end = pd.Timestamp(C.PERIOD_END + " 23:59:59", tz=C.TIMEZONE_LOCAL)
    df = df[(df.datetime_local >= start) & (df.datetime_local <= end)].copy()
    say(f"    within study period      : {len(df):>8,}")

    if C.EXCLUDE_COVID:
        cs = pd.Timestamp(C.COVID_START, tz=C.TIMEZONE_LOCAL)
        ce = pd.Timestamp(C.COVID_END + " 23:59:59", tz=C.TIMEZONE_LOCAL)
        n_cov = int(((df.datetime_local >= cs) & (df.datetime_local <= ce)).sum())
        df = df[~((df.datetime_local >= cs) & (df.datetime_local <= ce))].copy()
        say(f"    after excluding COVID    : {len(df):>8,}  (removed {n_cov:,})")

    say("")
    say("10. FINAL STUDY SET")
    say(f"    all crashes                      : {len(df):>7,}")
    say(f"    at intersections                 : {int(df.is_intersection.sum()):>7,}")
    say(f"    signal-controlled                : {int(df.is_signal_controlled.sum()):>7,}")
    say(f"    signal-controlled + intersection : {int((df.is_intersection & df.is_signal_controlled).sum()):>7,}")
    say("")
    say("    by severity:")
    for code in C.SEVERITY_KEEP:
        say(f"      {C.SEVERITY_LABELS[code]:<16} {int((df.SEVERITY == code).sum()):>6,}")
    say("")
    say("    by year:")
    for y, n in df.datetime_local.dt.year.value_counts().sort_index().items():
        say(f"      {y}  {n:>6,}")

    out = C.INTERIM / "crashes_study_area.parquet"
    try:
        df.to_parquet(out, index=False)
    except Exception:
        out = C.INTERIM / "crashes_study_area.csv"
        df.to_csv(out, index=False)
    say("")
    say(f"Saved: {out.name}  ({len(df):,} rows, {len(df.columns)} columns)")

    s = C.SUMMARIES / "step03_crash_preparation.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
