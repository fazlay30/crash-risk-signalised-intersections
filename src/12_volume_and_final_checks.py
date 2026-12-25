"""
12_volume_and_final_checks.py - follow-up to 11_revision_analysis.py.

Step 11 showed 87 rows where a signalised intersection counted no vehicles at
all in an hour, most of them in the daytime. A zero at an intersection that
normally carries traffic in that hour is a counter fault, not an empty road.

Rule, fixed before looking at any result: a zero is treated as missing when the
same intersection normally carries 20 vehicles or more in that hour of the week
(median of its non-zero counts over the study years). Everything that uses
traffic volume is then repeated.

Dates: the traffic archive writes dates in more than one way (2024-01-15, with or
without a time, and 30/04/2020). Step 8c matched only the first kind, so this
script reads every kind and fills in any counts that were missed.

Also here: tests of the differences within peak, off-peak and night hours; the
effect of the incomplete crash records for late 2025; and the light
categories in full.

Changes none of your files. Needs 11_revision_analysis.py in the same folder.

    python src/12_volume_and_final_checks.py
"""
import importlib.util
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

spec = importlib.util.spec_from_file_location("step11", Path(__file__).with_name("11_revision_analysis.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
say, head, f3, ci, RES = m.say, m.head, m.f3, m.ci, m.RES
USUAL_MIN = 20


def save():
    a, b = C.SUMMARIES / "step11_revision_analysis.txt", C.SUMMARIES / "step11_revision_results.json"
    keep = {p: p.read_bytes() for p in (a, b) if p.exists()}
    m.save()                                         # writes under the step 11 names ...
    for p, new in ((a, "step12_final_checks.txt"), (b, "step12_final_results.json")):
        C.SUMMARIES.joinpath(new).write_bytes(p.read_bytes())
        if p in keep:                                # ... so put the step 11 files back
            p.write_bytes(keep[p])
        else:
            p.unlink()


ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
SLASH = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})")
PLAIN = re.compile(r"^(\d{4})(\d{2})(\d{2})(\D|$)")


def one_date(t):
    """One date string to (kind, yyyy-mm-dd); unknown kinds are counted, never fatal."""
    t = str(t).strip()
    for kind, rx, o in (("yyyy-mm-dd", ISO, (1, 2, 3)), ("dd/mm/yyyy", SLASH, (3, 2, 1)), ("yyyymmdd", PLAIN, (1, 2, 3))):
        g = rx.match(t)
        if g:
            y, mo, d = (int(g.group(k)) for k in o)
            if 1 <= mo <= 12 and 1 <= d <= 31:
                return kind, f"{y:04d}-{mo:02d}-{d:02d}"
    return "not understood", ""


def traffic_files(sites):
    """Every year of hourly counts for these sites, with dates put into one form."""
    out, kinds = [], []
    for f in sorted(C.INTERIM.glob("scats_hourly_*.parquet")):
        v = pd.read_parquet(f, columns=["site_no", "date", "hour", "volume"])
        code, uniq = pd.factorize(v["date"].astype(str))
        k = [one_date(u) for u in uniq]
        n = np.bincount(code, minlength=len(uniq))
        for (kind, iso), u, c in zip(k, uniq, n):
            kinds.append((f.stem[-4:], kind, iso, str(u), int(c)))
        v["date"] = np.array([iso for _, iso in k], dtype=object)[code]
        v = v[v.site_no.isin(sites) & (v["date"] != "")]
        v = pd.DataFrame({"site_no": v.site_no.astype(int).values, "date": v["date"].values,
                          "hour": v["hour"].astype(int).values, "volume": v["volume"].astype(float).values})
        out.append(v.drop_duplicates(["site_no", "date", "hour"]))
    return pd.concat(out, ignore_index=True), pd.DataFrame(kinds, columns=["file", "kind", "iso", "raw", "rows"])


TRAFFIC = {}


def recover(df):
    head("A. TRAFFIC DATES: WERE ANY COUNTS MISSED?")
    df = df.copy()
    site = pd.to_numeric(df.site_no, errors="coerce")
    v, k = traffic_files(set(site.dropna().astype(int)))
    TRAFFIC["v"] = v
    k["study"] = [bool(i) and "2018-01-01" <= i <= "2025-12-31" and not ("2020-03-01" <= i <= "2021-12-31") for i in k.iso]
    for (f, kind), g in k.groupby(["file", "kind"]):
        d = sorted(x for x in g.iso if x)
        inside = g[g.study]
        say(f"  {f}  {kind:<15}{g.rows.sum():>12,} rows, {len(set(g.iso) - {''}):>3} days"
            + (f", {d[0]} to {d[-1]}" if d else f", for example {g.raw.iloc[0]!r}")
            + f"; days inside the study period: {inside.iso.nunique()}")
    sl = k[k.kind == "dd/mm/yyyy"]
    if len(sl):
        a = sl.raw.str.extract(r"^(\d{1,2})/(\d{1,2})/").astype(int)
        say(f"  slash dates: largest first number {a[0].max()}, largest second number {a[1].max()} "
            f"({'day first, as assumed' if a[1].max() <= 12 and a[0].max() > 12 else '<-- CHECK the order'})")
    per_day = v[v.volume >= 0].groupby("date").site_no.nunique()
    days = pd.date_range("2018-01-01", "2025-12-31").strftime("%Y-%m-%d")
    days = [d for d in days if not "2020-03-01" <= d <= "2021-12-31"]
    none = [d for d in days if per_day.get(d, 0) == 0]
    say(f"  study days with no counts at any site: {len(none)}" + (f" ({', '.join(none[:12])})" if none else ""))
    look = v.set_index(["site_no", "date", "hour"]).volume
    RES["dates"] = {"kinds": k.groupby(["file", "kind"]).rows.sum().reset_index().values.tolist(), "empty_days": none}

    def get(t):
        q = pd.DataFrame({"site_no": site.fillna(-1).astype(int).values, "date": t.dt.strftime("%Y-%m-%d").values,
                          "hour": t.dt.hour.values})
        x = pd.Series(look.reindex(pd.MultiIndex.from_frame(q)).values, index=df.index)
        return x.where(x >= 0)
    now, prev = get(df.t_local), get(df.t_local - pd.Timedelta(hours=1))
    both = df.volume_clean.notna() & now.notna()
    diff = int((np.abs(df.volume_clean[both] - now[both]) > .5).sum())
    say(f"  check: {int(both.sum()):,} counts already in the table, {diff} differ from this reading "
        f"{'OK' if diff == 0 else '<-- CHECK'}")
    add, addp = df.volume_clean.isna() & now.notna(), df.log_volume_prev.isna() & prev.notna()
    df.loc[add, "volume_clean"], df.loc[addp, "log_volume_prev"] = now[add], np.log1p(prev[addp])
    df["log_volume"] = np.log1p(df.volume_clean)
    say(f"  counts filled in: {int(add.sum())} rows ({int(df.y[add].sum())} crash hours); previous hour {int(addp.sum())}")
    c = [df[df.y == a].volume_clean.notna().mean() * 100 for a in (1, 0)]
    say(f"  volume now present for {df.volume_clean.notna().mean() * 100:.1f}% of rows "
        f"(crash hours {c[0]:.1f}%, controls {c[1]:.1f}%)")
    RES["dates"].update(filled=int(add.sum()), filled_crash=int(df.y[add].sum()), differ=diff, coverage=c)
    return df


def usual_counts(df):
    """Median non-zero count for the same site and hour of the week, for rows with a zero."""
    zero = df.index[(df.log_volume == 0) | (df.log_volume_prev == 0)]
    t = df.t_local[zero]
    want = pd.DataFrame({"row": zero, "site_no": pd.to_numeric(df.site_no[zero]).astype(int).values,
                         "dow": t.dt.dayofweek.values, "hour": t.dt.hour.values})
    p = t - pd.Timedelta(hours=1)
    prev = want.assign(dow=p.dt.dayofweek.values, hour=p.dt.hour.values)
    v = TRAFFIC["v"]
    v = v[v.site_no.isin(set(want.site_no)) & (v.volume > 0)].copy()
    v["dow"] = pd.to_datetime(v["date"], format="%Y-%m-%d").dt.dayofweek
    k = ["site_no", "dow", "hour"]
    g = v.groupby(k).volume.median().rename("usual").reset_index()
    return tuple(w.merge(g, on=k, how="left").set_index("row").usual for w in (want, prev))


def zeros(df):
    head("B. HOURS WITH A COUNT OF ZERO")
    now, prev = usual_counts(df)
    z = df.index[df.log_volume == 0]
    s = df.loc[z]
    u = now.reindex(z)
    say(f"  zero in the crash or control hour: {len(z)} rows, {int(s.y.sum())} crash hours, "
        f"{s.intersection_id.nunique()} intersections")
    say("       by period: " + "  ".join(f"{k} {v}" for k, v in s.time_regime.value_counts().items()))
    say("       by year:   " + "  ".join(f"{k} {v}" for k, v in s.year.value_counts().sort_index().items()))
    if len(z):
        q = u.dropna().quantile([0, .25, .5, .75, 1]).round(0).tolist()
        say(f"       usual count for that hour (lowest, quartiles, highest): {q}")
    bad = u.index[u >= USUAL_MIN]
    zp = df.index[df.log_volume_prev == 0]
    badp = prev.reindex(zp).index[prev.reindex(zp) >= USUAL_MIN]
    say(f"  treated as missing because the usual count is {USUAL_MIN} or more: {len(bad)} rows "
        f"({int(df.y[bad].sum())} crash hours); previous hour: {len(badp)} of {len(zp)}")
    RES["zeros"] = {"rows": len(z), "crash": int(s.y.sum()), "faults": len(bad), "fault_crash": int(df.y[bad].sum()),
                    "prev_zero": len(zp), "prev_faults": len(badp), "period": s.time_regime.value_counts().to_dict()}
    say("")
    fixed = df.copy()
    fixed.loc[bad, ["volume_clean", "log_volume"]] = np.nan
    fixed.loc[badp, "log_volume_prev"] = np.nan
    allz = df.copy()
    allz.loc[z, ["volume_clean", "log_volume"]] = np.nan
    for nm, d in (("zeros kept (step 11)", df), ("faulty zeros missing (used below)", fixed), ("every zero missing", allz)):
        _, r = m.or_table(d, m.A2, f"A2 {nm}", "", False)
        say(f"  {nm:<36}" + "  ".join(f"{x} {f3(v[0], v[1:3])}" for x, v in r["or"].items()))
    return fixed


def paired(df, only=False):
    head("D. THE SAME, USING ONLY ROWS WITH A TRAFFIC COUNT" if only else
         "C. WHAT EACH FEATURE SET ADDS (XGBoost, 2024-2025)")
    if only:
        say("  Counts are missing more often in crash hours, and a model can learn from the gap itself.")
        say("  Here models are trained and tested without those rows, so only real counts can help.")
        df = df[df.log_volume.notna()]
    X, sets = m.features(df)
    tr, va, te = df.year <= 2022, df.year == 2023, df.year >= 2024
    y, W = df.y[te].values, m.cluster_weights(df.intersection_id[te], m.N_BOOT, m.SEED)
    P = {s: m.xgb_fit(X.loc[tr, f], df.y[tr], X.loc[va, f], df.y[va]).predict_proba(X.loc[te, f])[:, 1]
         for s, f in sets.items() if "prev" not in s}
    reg, hr = df.time_regime[te].values, df.t_local[te].dt.hour.values
    one, key = np.ones((1, len(y))), "observed" if only else "all"
    RES.setdefault("paired", {})[key] = R = {}

    def by_hour(p, w):
        num = den = 0.0
        for h in range(24):
            i = hr == h
            a = (w[:, i] * y[i]).sum(1) * (w[:, i] * (1 - y[i])).sum(1)
            num, den = num + a * np.nan_to_num(m.auc_ap(y[i], p[i], w[:, i])[:, 0]), den + a
        return num / den

    def score(p, z, w):
        if z == "same clock hour":
            return by_hour(p, w)
        i = np.ones(len(y), bool) if z == "all hours" else reg == z
        return m.auc_ap(y[i], p[i], w[:, i])[:, 0]
    Z = ("all hours", "Peak", "Off-peak", "Night", "same clock hour")
    S = {(s, z): (score(p, z, one)[0], score(p, z, W)) for s, p in P.items() for z in Z}
    say(f"  test rows {len(y):,}, crash hours {int(y.sum()):,}")
    for s in P:
        R[s] = {z: [S[s, z][0]] + ci(S[s, z][1]) for z in Z}
        say(f"  {s:<14}" + "   ".join(f"{z} {f3(S[s, z][0], ci(S[s, z][1]))}" for z in Z))
    for a, b in (("TV", "T"), ("TW", "T"), ("TWV", "TV"), ("TWV", "T")):
        out = []
        for z in Z:
            e, c = S[a, z][0] - S[b, z][0], ci(S[a, z][1] - S[b, z][1])
            R[f"{a}-{b}|{z}"] = [e] + c
            out.append(f"{z} {e:+.3f} ({c[0]:+.3f} to {c[1]:+.3f})")
        say(f"  {a:<4} minus {b:<4}" + "   ".join(out))


def late_2025(df):
    head("E. LEAVING OUT OCTOBER TO DECEMBER 2025 (CRASH RECORDS INCOMPLETE)")
    late = (df.year == 2025) & (df.t_local.dt.month >= 10)
    say("  crash hours per quarter of 2024 and 2025: " + "  ".join(
        f"{k} {v}" for k, v in (df[(df.y == 1) & (df.year >= 2024)].t_local.dt.year.astype(str) + "Q" +
                                df[(df.y == 1) & (df.year >= 2024)].t_local.dt.quarter.astype(str)).value_counts().sort_index().items()))
    say(f"  rows left out: {int(late.sum())} ({int(df.y[late].sum())} crash hours)")
    d = df[~late]
    for k, xs in (("A1", m.A1), ("A2", m.A2)):
        _, r = m.or_table(d, xs, f"{k} without late 2025", "", False)
        say(f"  {k}  " + "  ".join(f"{x} {f3(v[0], v[1:3])}" for x, v in r["or"].items()))
    X, sets = m.features(df)
    r = m.simple_run(df, X, sets, df.year <= 2022, df.year == 2023, (df.year >= 2024) & ~late)
    RES["late_2025"] = r
    say(f"  AUC {m.show(r)}")


def light():
    head("F. LIGHT CONDITION IN FULL")
    c = pd.read_parquet(C.INTERIM / "cases_final.parquet")
    cells = pd.read_parquet(C.INTERIM / "intersection_cells.parquet")
    wx = pd.read_parquet(C.INTERIM / "weather_hourly.parquet",
                         columns=["time", "cell_lat", "cell_lon", "light_condition_derived"])
    for d in (cells, wx):
        d["ck"] = d.cell_lat.round(2).astype(str) + "_" + d.cell_lon.round(2).astype(str)
    wx["hour_utc"], c["hour_utc"] = pd.to_datetime(wx.time, utc=True), pd.to_datetime(c.hour_utc, utc=True)
    c = c.merge(cells[["intersection_id", "ck"]], on="intersection_id").merge(
        wx[["ck", "hour_utc", "light_condition_derived"]], on=["ck", "hour_utc"], how="inner")
    c["rec"] = c.LIGHT_CONDITION.map({1: "Day", 2: "Dusk/dawn", 3: "Dark", 4: "Dark", 5: "Dark", 6: "Dark"})
    c = c[c.rec.notna()]
    T = pd.crosstab(c.rec, c.light_condition_derived).reindex(
        index=["Day", "Dusk/dawn", "Dark"], columns=["Day", "Dusk/Dawn", "Twilight", "Night"], fill_value=0)
    say("  recorded (rows) by derived (columns)")
    say("\n".join("     " + l for l in T.to_string().split("\n")))
    a = c.light_condition_derived.map({"Day": "Day", "Dusk/Dawn": "Dusk/dawn", "Twilight": "Dark", "Night": "Dark"})
    L = ["Day", "Dusk/dawn", "Dark"]
    K = pd.crosstab(c.rec, a).reindex(index=L, columns=L, fill_value=0)
    dl = pd.crosstab(c.rec == "Day", a == "Day")
    RES["light"] = {"table": T.values.tolist(), "kappa_civil": m.kappa(K.values), "agree_civil": np.trace(K.values) / K.values.sum(),
                    "kappa_day": m.kappa(dl.values), "agree_day": np.trace(dl.values) / dl.values.sum()}
    say(f"  dusk/dawn = civil twilight only (sun 0 to -6 degrees), lower sun counted as dark: "
        f"agreement {RES['light']['agree_civil'] * 100:.1f}%, kappa {RES['light']['kappa_civil']:.3f}")
    say(f"  daylight or not: agreement {RES['light']['agree_day'] * 100:.1f}%, kappa {RES['light']['kappa_day']:.3f}")


def main():
    say("STEP 12 - VOLUME AND FINAL CHECKS" + ("   *** QUICK TRIAL RUN, NOT FOR THE PAPER ***" if m.QUICK else ""))
    df = m.load()
    failed = []

    def run(name, f, *a):
        try:
            return f(*a)
        except Exception:
            failed.append(name)
            say(f"  !! {name} did not finish. The other sections continue. Details:")
            say(traceback.format_exc())
        finally:
            save()
    for name, f in (("dates", recover), ("zeros", zeros)):
        got = run(name, f, df)
        df = got if got is not None else df
    run("feature sets", paired, df)
    run("feature sets, counted rows", paired, df, True)
    run("late 2025", late_2025, df)
    run("light", light)
    say("")
    say("#" * 78)
    say("  STEP 11 SECTIONS REPEATED WITH THE CORRECTED TRAFFIC COUNTS")
    say("#" * 78)
    run("descriptive", m.descriptive, df)
    run("odds ratios", m.odds, df)
    g = run("models", m.models, df)
    if g:
        X, sets, W = g
        run("ratios", m.ratios, df, X, sets, W)
        run("year by year", m.by_year, df, X, sets)
        run("selection", m.selection, df, X, sets)
        run("tuned models", m.tuned, df, X, sets, W)
        run("distance", m.unmatched, df, X, sets)
    run("traffic", m.traffic, df)
    head("FINISHED")
    say(f"  sections with a problem: {', '.join(failed) if failed else 'none'}")
    save()
    print("\nResults are in outputs\\summaries:")
    print("   step12_final_checks.txt")
    print("   step12_final_results.json")


if __name__ == "__main__":
    main()
