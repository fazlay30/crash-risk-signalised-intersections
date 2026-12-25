"""
07_build_analysis_table.py — generates matched control records and
assembles the labelled analysis table.

The design, restated:

    A CASE is an intersection-hour in which a crash occurred.
    A CONTROL is an intersection-hour at the SAME intersection, at a
    different date and time, in which no crash was recorded.

Matching on intersection is what makes this work. Because case and
control share a location, everything fixed about that location is held
constant, and the model is forced to discriminate on what varies: time,
weather, road surface state and light.

Ratios 1:1 through 1:4 are built and compared, which is the empirical
question of how many controls to use.

    python src/07_build_analysis_table.py
"""

import warnings
import numpy as np
import pandas as pd
import config as C

warnings.filterwarnings("ignore")
log = []
def say(m=""):
    print(m); log.append(m)


def load(stem):
    p = C.INTERIM / f"{stem}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.read_csv(C.INTERIM / f"{stem}.csv")


def add_time_features(df, local_col="datetime_local"):
    t = df[local_col]
    df["hour"] = t.dt.hour
    df["month"] = t.dt.month
    df["day_of_week"] = t.dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * df.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.month / 12)
    df["is_weekend"] = df.day_of_week >= 5
    df["time_regime"] = np.select(
        [df.hour.between(7, 9) | df.hour.between(16, 18),
         df.hour.between(22, 23) | df.hour.between(0, 5)],
        ["Peak", "Night"], default="Off-peak")
    return df


def main():
    rng = np.random.default_rng(C.RANDOM_SEED)
    say("=" * 70)
    say("STEP 7 — CONTROL GENERATION AND ANALYSIS TABLE")
    say("=" * 70)
    say(f"random seed: {C.RANDOM_SEED}  (fixed, so this is reproducible)")
    say("")

    cases = load("cases_final")
    inters = load("intersections_signalised")
    wx = load("weather_hourly")
    cellmap = load("intersection_cells")

    cases["datetime_local"] = pd.to_datetime(cases.datetime_local, utc=True).dt.tz_convert(C.TIMEZONE_LOCAL)
    cases["hour_utc"] = pd.to_datetime(cases.hour_utc, utc=True)
    wx["time"] = pd.to_datetime(wx["time"], utc=True)

    say(f"cases                : {len(cases):,}")
    say(f"intersections in use : {cases.intersection_id.nunique():,}")
    say("")

    # ---------- 1. eligible control hours ----------
    say("1. BUILDING THE ELIGIBLE CONTROL POOL")
    start = pd.Timestamp(C.PERIOD_START, tz=C.TIMEZONE_LOCAL).tz_convert("UTC")
    end = pd.Timestamp(C.PERIOD_END + " 23:00:00", tz=C.TIMEZONE_LOCAL).tz_convert("UTC")
    all_hours = pd.date_range(start.floor("h"), end.floor("h"), freq="h", tz="UTC")
    say(f"    hours in study period          : {len(all_hours):,}")

    if C.EXCLUDE_COVID:
        cs = pd.Timestamp(C.COVID_START, tz=C.TIMEZONE_LOCAL).tz_convert("UTC")
        ce = pd.Timestamp(C.COVID_END + " 23:00:00", tz=C.TIMEZONE_LOCAL).tz_convert("UTC")
        before = len(all_hours)
        all_hours = all_hours[(all_hours < cs) | (all_hours > ce)]
        say(f"    after excluding COVID          : {len(all_hours):,}  (removed {before-len(all_hours):,})")
    say(f"    exclusion buffer around a crash: +/- {C.CONTROL_EXCLUDE_HOURS} hour(s)")
    say("")

    hour_index = pd.Series(np.arange(len(all_hours)), index=all_hours)

    # blocked hours per intersection: crash hours plus buffer
    say("2. BLOCKING CRASH HOURS AT EACH INTERSECTION")
    blocked = {}
    for iid, grp in cases.groupby("intersection_id"):
        idxs = set()
        for h in grp.hour_utc:
            pos = hour_index.get(h, None)
            if pos is None:
                continue
            for off in range(-C.CONTROL_EXCLUDE_HOURS, C.CONTROL_EXCLUDE_HOURS + 1):
                p = pos + off
                if 0 <= p < len(all_hours):
                    idxs.add(int(p))
        blocked[iid] = idxs
    tot_blocked = sum(len(v) for v in blocked.values())
    say(f"    intersection-hours blocked: {tot_blocked:,}")
    say(f"    mean per intersection     : {tot_blocked/len(blocked):.1f}")
    say("")

    # ---------- 3. sample controls at each ratio ----------
    say("3. SAMPLING CONTROLS")
    max_k = max(C.MATCHING_RATIOS)
    rows = []
    n_hours = len(all_hours)
    for iid, grp in cases.groupby("intersection_id"):
        need = len(grp) * max_k
        bad = blocked[iid]
        pool_size = n_hours - len(bad)
        if pool_size <= need:
            say(f"    WARNING: intersection {iid} has too few eligible hours")
            continue
        picked, seen = [], set()
        while len(picked) < need:
            cand = rng.integers(0, n_hours, size=need * 2)
            for c in cand:
                c = int(c)
                if c in bad or c in seen:
                    continue
                seen.add(c)
                picked.append(c)
                if len(picked) == need:
                    break
        # assign ratio band: first n go to k=1, next n to k=2, etc.
        for j, pos in enumerate(picked):
            rows.append((iid, all_hours[pos], j // len(grp) + 1))
    controls = pd.DataFrame(rows, columns=["intersection_id", "hour_utc", "ratio_band"])
    say(f"    control records generated: {len(controls):,}  (up to 1:{max_k})")
    say("")

    # ---------- 4. assemble ----------
    say("4. ASSEMBLING THE LABELLED TABLE")
    case_rows = cases[["intersection_id", "hour_utc", "SEVERITY", "severity_label"]].copy()
    case_rows["is_case"] = 1
    case_rows["ratio_band"] = 0

    ctrl_rows = controls.copy()
    ctrl_rows["is_case"] = 0
    ctrl_rows["SEVERITY"] = np.nan
    ctrl_rows["severity_label"] = None

    tbl = pd.concat([case_rows, ctrl_rows], ignore_index=True)
    tbl["datetime_local"] = tbl.hour_utc.dt.tz_convert(C.TIMEZONE_LOCAL)
    tbl = add_time_features(tbl)
    say(f"    combined rows: {len(tbl):,}")

    # attach intersection attributes
    icols = ["intersection_id", "approach_count", "junction_form", "is_signalised",
             "speed_limit", "lane_count", "class_rank", "latitude", "longitude"]
    icols = [c for c in icols if c in inters.columns]
    before = len(tbl)
    tbl = tbl.merge(inters[icols], on="intersection_id", how="left")
    say(f"    after intersection join: {len(tbl):,}  ({'OK' if len(tbl)==before else 'ROW COUNT CHANGED'})")

    # attach weather via grid cell
    tbl = tbl.merge(cellmap, on="intersection_id", how="left")
    before = len(tbl)
    tbl = tbl.merge(wx, left_on=["cell_lat", "cell_lon", "hour_utc"],
                    right_on=["cell_lat", "cell_lon", "time"], how="left")
    say(f"    after weather join     : {len(tbl):,}  ({'OK' if len(tbl)==before else 'ROW COUNT CHANGED'})")
    miss = tbl.temperature_2m.isna().mean() * 100
    say(f"    weather coverage       : {100-miss:.2f}%")
    say("")

    # ---------- 5. class balance by ratio ----------
    say("5. CLASS BALANCE BY MATCHING RATIO")
    say("    ratio   cases   controls     rows   positive class")
    for k in C.MATCHING_RATIOS:
        sub = tbl[(tbl.is_case == 1) | (tbl.ratio_band <= k)]
        nc = int((sub.is_case == 1).sum())
        nk = int((sub.is_case == 0).sum())
        say(f"     1:{k}    {nc:>6,}   {nk:>8,}  {len(sub):>7,}      {nc/len(sub)*100:5.1f}%")
    say("")

    # ---------- 6. does the signal exist? ----------
    say("6. CASE VERSUS CONTROL COMPARISON  (is there signal to learn?)")
    k = max(C.MATCHING_RATIOS)
    cmp_tbl = tbl[(tbl.is_case == 1) | (tbl.ratio_band <= k)]
    a = cmp_tbl[cmp_tbl.is_case == 1]
    b = cmp_tbl[cmp_tbl.is_case == 0]
    say(f"    comparing {len(a):,} cases against {len(b):,} controls at 1:{k}")
    say("")
    for col, label in [("road_surface_derived", "Road surface"),
                       ("light_condition_derived", "Light condition"),
                       ("time_regime", "Time regime")]:
        say(f"    {label}:")
        say(f"      {'value':<14} {'cases':>8} {'controls':>10}   ratio")
        pa = a[col].value_counts(normalize=True)
        pb = b[col].value_counts(normalize=True)
        for v in sorted(set(pa.index) | set(pb.index)):
            fa, fb = pa.get(v, 0) * 100, pb.get(v, 0) * 100
            r = (fa / fb) if fb else np.nan
            say(f"      {str(v):<14} {fa:7.1f}% {fb:9.1f}%   {r:5.2f}x")
        say("")
    say("    weekend share  — cases {:.1f}%, controls {:.1f}%".format(
        a.is_weekend.mean() * 100, b.is_weekend.mean() * 100))
    say("    heavy rain     — cases {:.2f}%, controls {:.2f}%".format(
        a.heavy_rain.mean() * 100, b.heavy_rain.mean() * 100))
    say("    mean temp      — cases {:.1f}C, controls {:.1f}C".format(
        a.temperature_2m.mean(), b.temperature_2m.mean()))
    say("")
    say("    A ratio far from 1.00 means cases and controls differ on that variable,")
    say("    which is the predictive signal the model will learn from. Ratios near")
    say("    1.00 indicate a variable that carries little information here.")
    say("")

    # ---------- 7. save ----------
    out = C.PROCESSED / "analysis_table.parquet"
    try:
        tbl.to_parquet(out, index=False)
    except Exception:
        out = C.PROCESSED / "analysis_table.csv"
        tbl.to_csv(out, index=False)
    say(f"Saved: {out.name}  ({len(tbl):,} rows, {len(tbl.columns)} columns)")
    say("")
    say("This is the labelled analysis table.")
    say("Filter on ratio_band <= k to obtain the 1:k dataset.")

    s = C.SUMMARIES / "step07_analysis_table.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
