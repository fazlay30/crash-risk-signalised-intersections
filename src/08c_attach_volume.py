"""
08c_attach_volume.py — joins hourly volume to the analysis table,
derives the exposure features, and repeats the case-control comparison
with exposure controlled.

This is the step that tests exposure. Earlier checks showed that
without a volume denominator the occurrence model separates cases from
controls largely on when traffic is present, and that weather effects
were correspondingly invisible. This script tests whether they emerge
once exposure is accounted for.

SCATS 15-minute bins are recorded in local time, so the join is made on
local date and local hour, not on UTC.

    python src/08c_attach_volume.py
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

warnings.filterwarnings("ignore")
log = []
def say(m=""):
    print(m); log.append(m)


def load(stem, folder=None):
    folder = folder or C.INTERIM
    p = folder / f"{stem}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.read_csv(folder / f"{stem}.csv")


def main():
    say("=" * 70)
    say("STEP 8c — EXPOSURE ATTACHMENT AND RE-TEST")
    say("=" * 70)

    tbl = load("analysis_table", C.PROCESSED)
    sites = load("scats_sites")
    files = sorted(C.INTERIM.glob("scats_hourly_*.parquet"))
    if not files:
        say("No scats_hourly_*.parquet files found. Run 08b first.")
        return
    vol = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    say(f"analysis table rows : {len(tbl):,}")
    say(f"SCATS sites matched : {len(sites):,}")
    say(f"hourly volume rows  : {len(vol):,}  (from {len(files)} year files)")
    say("")

    # ---------- 1. join ----------
    say("1. JOINING VOLUME ON LOCAL DATE AND HOUR")
    tbl["datetime_local"] = pd.to_datetime(tbl.datetime_local, utc=True).dt.tz_convert(C.TIMEZONE_LOCAL)
    tbl["local_date"] = tbl.datetime_local.dt.strftime("%Y-%m-%d")
    tbl["local_hour"] = tbl.datetime_local.dt.hour

    # QT_INTERVAL_COUNT is not formatted consistently across months in the
    # published archives: some are plain dates ("2024-12-01"), others carry
    # a time component ("2024-01-15 00:00:00.000"). Parsing as a datetime
    # therefore fails on mixed input. Taking the leading ten characters is
    # both robust to that and far faster over ten million rows.
    raw_sample = vol.date.astype(str)
    fmt_long = int(raw_sample.str.len().gt(10).sum())
    say(f"    date strings with a time component : {fmt_long:,} of {len(vol):,}")
    if fmt_long and fmt_long < len(vol):
        say("    (the source mixes two date formats; both are handled)")
    vol["date"] = raw_sample.str.slice(0, 10)
    vol = vol.rename(columns={"hour": "local_hour", "date": "local_date"})

    tbl = tbl.merge(sites[["intersection_id", "site_no", "site_name"]],
                    on="intersection_id", how="left")
    key = ["site_no", "local_date", "local_hour"]
    dupes = int(vol.duplicated(key).sum())
    if dupes:
        dup_days = vol.loc[vol.duplicated(key, keep=False), "local_date"].unique()
        say(f"    duplicate site-date-hour rows in volume: {dupes:,}")
        say(f"      affecting {len(dup_days)} date(s): {', '.join(sorted(dup_days)[:5])}")
        say("      The same day appears in more than one source file. These are")
        say("      repeated copies of one measurement, so the first is kept rather")
        say("      than summing, which would double that day's volume.")
        vol = vol.drop_duplicates(key, keep="first")
    before = len(tbl)
    tbl = tbl.merge(vol[["site_no", "local_date", "local_hour", "volume", "n_detectors"]],
                    on=["site_no", "local_date", "local_hour"], how="left")
    say(f"    rows before {before:,} -> after {len(tbl):,}  "
        f"({'OK' if len(tbl) == before else 'ROW COUNT CHANGED — investigate'})")
    say("")

    # ---------- 2. coverage ----------
    say("2. EXPOSURE COVERAGE")
    has_site = tbl.site_no.notna()
    has_vol = tbl.volume.notna()
    say(f"    rows with a matched SCATS site : {int(has_site.sum()):>7,}  ({has_site.mean()*100:5.1f}%)")
    say(f"    rows with volume for that hour : {int(has_vol.sum()):>7,}  ({has_vol.mean()*100:5.1f}%)")
    for lbl, m in [("cases", tbl.is_case == 1), ("controls", tbl.is_case == 0)]:
        say(f"      {lbl:<9} volume present: {tbl.loc[m,'volume'].notna().mean()*100:5.1f}%")
    tbl["volume_coverage"] = np.where(has_vol, "Observed",
                               np.where(has_site, "Site matched, hour missing", "No SCATS site"))
    say("")
    say("    coverage categories:")
    for k, v in tbl.volume_coverage.value_counts().items():
        say(f"      {k:<28} {v:>7,}  ({v/len(tbl)*100:5.1f}%)")
    say("")

    # ---------- 3. derived exposure features ----------
    say("3. DERIVING EXPOSURE FEATURES")
    tbl["hour_of_week"] = tbl.datetime_local.dt.dayofweek * 24 + tbl.local_hour
    prof = (tbl[tbl.volume.notna()]
            .groupby(["site_no", "hour_of_week"])["volume"].median()
            .rename("volume_typical").reset_index())
    tbl = tbl.merge(prof, on=["site_no", "hour_of_week"], how="left")
    tbl["volume_rel_typical"] = tbl.volume / tbl.volume_typical
    site_med = (tbl[tbl.volume.notna()].groupby("site_no")["volume"].median()
                .rename("volume_site_median").reset_index())
    tbl = tbl.merge(site_med, on="site_no", how="left")
    tbl["volume_rel_site"] = tbl.volume / tbl.volume_site_median
    say("    volume_typical      : median volume for this site at this hour of week")
    say("    volume_rel_typical  : observed volume relative to that typical value")
    say("    volume_rel_site     : observed volume relative to the site's own median")
    say("")

    # ---------- 4. the confound, quantified ----------
    say("4. THE EXPOSURE CONFOUND, QUANTIFIED")
    a = tbl[(tbl.is_case == 1) & tbl.volume.notna()]
    b = tbl[(tbl.is_case == 0) & tbl.volume.notna()]
    say(f"    comparing {len(a):,} cases against {len(b):,} controls with observed volume")
    say(f"      mean hourly volume  — cases {a.volume.mean():8.0f}   controls {b.volume.mean():8.0f}"
        f"   ratio {a.volume.mean()/b.volume.mean():.2f}x")
    say(f"      median              — cases {a.volume.median():8.0f}   controls {b.volume.median():8.0f}")
    say("")
    say("    This is the confound stated numerically: crashes occur when vehicles")
    say("    are present, and uniformly sampled controls include many hours when")
    say("    they are not.")
    say("")

    # ---------- 5. does weather emerge once exposure is controlled? ----------
    say("5. WEATHER SIGNAL WITHIN VOLUME STRATA")
    say("    Cases and controls are grouped into volume quintiles computed across")
    say("    all rows, so that within a quintile both are exposed to comparable")
    say("    traffic. Weather is then compared inside each stratum.")
    say("")
    both = tbl[tbl.volume.notna()].copy()
    both["vol_q"] = pd.qcut(both.volume, 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
    say("    quintile    cases  controls   wet(case)  wet(ctrl)   ratio")
    for q in both.vol_q.cat.categories:
        s = both[both.vol_q == q]
        ca, co = s[s.is_case == 1], s[s.is_case == 0]
        if len(ca) < 30 or len(co) < 30:
            continue
        wa = (ca.road_surface_derived != "Dry").mean() * 100
        wo = (co.road_surface_derived != "Dry").mean() * 100
        r = wa / wo if wo else np.nan
        say(f"    {str(q):<11} {len(ca):>6,}  {len(co):>8,}   {wa:8.1f}%  {wo:8.1f}%   {r:5.2f}x")
    say("")
    wa_all = (a.road_surface_derived != "Dry").mean() * 100
    wo_all = (b.road_surface_derived != "Dry").mean() * 100
    say(f"    unstratified: wet cases {wa_all:.1f}% vs controls {wo_all:.1f}%  "
        f"({wa_all/wo_all:.2f}x)")
    say("")
    say("    If the within-quintile ratios exceed the unstratified ratio, the weather")
    say("    effect was being masked by exposure and becomes visible once traffic")
    say("    volume is held comparable.")
    say("")

    # ---------- 6. figure ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    ax = axes[0]
    ax.hist([np.log10(a.volume.clip(lower=1)), np.log10(b.volume.clip(lower=1))],
            bins=40, label=["Cases", "Controls"], color=["#E8943A", "#7A8691"])
    ax.set_xlabel("log10 hourly volume"); ax.set_ylabel("Records")
    ax.set_title("Exposure differs sharply between cases and controls",
                 fontsize=10, fontweight="bold", color="#1C2A35")
    ax.legend(frameon=False)
    ax2 = axes[1]
    qs, ratios = [], []
    for q in both.vol_q.cat.categories:
        s = both[both.vol_q == q]
        ca, co = s[s.is_case == 1], s[s.is_case == 0]
        if len(ca) < 30 or len(co) < 30:
            continue
        wo = (co.road_surface_derived != "Dry").mean()
        if wo:
            qs.append(str(q)); ratios.append((ca.road_surface_derived != "Dry").mean() / wo)
    ax2.bar(qs, ratios, color="#3E5866")
    ax2.axhline(1.0, color="#C0392B", ls="--", lw=1.2)
    ax2.axhline(wa_all / wo_all, color="#E8943A", ls=":", lw=1.6, label="unstratified")
    ax2.set_ylabel("Wet-surface ratio, case / control")
    ax2.set_title("Weather effect within volume strata",
                  fontsize=10, fontweight="bold", color="#1C2A35")
    ax2.legend(frameon=False, fontsize=8)
    for axx in axes:
        for sp in ("top", "right"):
            axx.spines[sp].set_visible(False)
    fig.tight_layout()
    fp = C.FIGURES / "exposure_effect.png"
    fig.savefig(fp, dpi=150)
    say(f"Figure saved: {fp.name}")

    # ---------- 7. save ----------
    out = C.PROCESSED / "analysis_table_with_volume.parquet"
    try:
        tbl.to_parquet(out, index=False)
    except Exception:
        out = C.PROCESSED / "analysis_table_with_volume.csv"
        tbl.to_csv(out, index=False)
    say(f"Saved: {out.name}  ({len(tbl):,} rows, {len(tbl.columns)} columns)")
    say("")
    say("The analysis table now has exposure attached.")

    s = C.SUMMARIES / "step08c_exposure.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
