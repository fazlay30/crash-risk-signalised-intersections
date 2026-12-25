"""
05c_final_matching.py — fixes the ground truth and produces the final
matched case set.

Why this replaces 05b's verdict: 05b scored every candidate set against
"was this crash at any intersection" (NODE_TYPE=I). That is the wrong
yardstick for a signalised-intersection study, because a crash at an
unsignalised intersection can never match a signalised-only reference
table. Its recall is capped by construction, not by any defect.

This script scores the signalised set against the right ground truth:
crashes the crash file records as BOTH at an intersection AND
signal-controlled. Neither field ever enters the model.

    python src/05c_final_matching.py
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
    return pd.read_parquet(p) if p.exists() else pd.read_csv(C.INTERIM / f"{stem}.csv")


def main():
    say("=" * 70)
    say("STEP 5c — FINAL MATCHING: SIGNALISED INTERSECTION POPULATION")
    say("=" * 70)

    crashes = load("crashes_study_area")
    inters = load("intersections")
    if "is_real_junction" not in inters.columns:
        inters["is_real_junction"] = inters.approach_count >= 3

    ref = inters[inters.is_real_junction & inters.is_signalised].copy()
    say(f"crashes in study area          : {len(crashes):,}")
    say(f"signalised intersections (3+ arms): {len(ref):,}")
    say("")

    # ---------- correct ground truth ----------
    truth = (crashes.is_intersection & crashes.is_signal_controlled).values
    say("GROUND TRUTH")
    say("  A crash counts as a true positive only if the crash file records it")
    say("  as BOTH at an intersection (NODE_TYPE=I) AND signal-controlled")
    say("  (TRAFFIC_CONTROL 1/2/3). Neither field is ever used as a model input.")
    say(f"  true signal-controlled intersection crashes: {truth.sum():,}")
    say("")

    tr = Transformer.from_crs(C.CRS_GEOGRAPHIC, C.CRS_PROJECTED, always_xy=True)
    cx, cy = tr.transform(crashes.LONGITUDE.values, crashes.LATITUDE.values)
    tree = cKDTree(np.c_[ref.x.values, ref.y.values])
    dist, idx = tree.query(np.c_[cx, cy], k=1)

    say("THRESHOLD SWEEP AGAINST THE CORRECT GROUND TRUTH")
    say("  thresh   matched   precision   recall      F1")
    rows = []
    for t in [10, 15, 20, 25, 30, 40, 50, 75, 100]:
        keep = dist <= t
        if keep.sum() == 0:
            continue
        tp = int((keep & truth).sum())
        prec = tp / keep.sum()
        rec = tp / truth.sum()
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        rows.append((t, int(keep.sum()), prec, rec, f1))
        say(f"  {t:>5} m  {keep.sum():>8,}     {prec*100:5.1f}%    {rec*100:5.1f}%   {f1*100:5.1f}%")
    say("")

    best_t, best_n, best_p, best_r, best_f = max(rows, key=lambda r: r[4])
    say("=" * 70)
    say(f"SELECTED THRESHOLD: {best_t} m")
    say(f"  matched {best_n:,} crashes | precision {best_p*100:.1f}% | "
        f"recall {best_r*100:.1f}% | F1 {best_f*100:.1f}%")
    say("=" * 70)
    say("")

    # ---------- build the final case set ----------
    keep = dist <= best_t
    cases = crashes[keep].copy()
    cases["match_distance_m"] = dist[keep]
    cases["intersection_id"] = ref.intersection_id.values[idx[keep]]

    say("FINAL CASE SET")
    say(f"  crashes matched to a signalised intersection : {len(cases):,}")
    say(f"  distinct intersections carrying >=1 crash    : {cases.intersection_id.nunique():,}")
    say(f"  of {len(ref):,} signalised intersections     : "
        f"{cases.intersection_id.nunique()/len(ref)*100:.1f}%")
    say("")
    say("  crashes per intersection:")
    counts = cases.groupby("intersection_id").size()
    for q in [50, 75, 90, 99]:
        say(f"    {q}th percentile : {np.percentile(counts, q):.0f}")
    say(f"    maximum         : {counts.max()}")
    say("")
    say("  by severity:")
    for code in C.SEVERITY_KEEP:
        say(f"    {C.SEVERITY_LABELS[code]:<16} {int((cases.SEVERITY == code).sum()):>6,}")
    say("")
    say("  by year:")
    for y, n in cases.datetime_local.dt.year.value_counts().sort_index().items():
        say(f"    {y}  {n:>6,}")
    say("")

    excluded = int((~keep).sum())
    say(f"  beyond threshold, logged not discarded: {excluded:,} "
        f"({excluded/len(crashes)*100:.1f}% of study-area crashes)")
    say("  These are mid-block crashes and crashes at unsignalised intersections,")
    say("  which fall outside the study population by design, not by error.")
    say("")

    # ---------- figure ----------
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ts = [r[0] for r in rows]
    ax.plot(ts, [r[2]*100 for r in rows], marker="o", ms=4, lw=2,
            color="#E8943A", label="Precision")
    ax.plot(ts, [r[3]*100 for r in rows], marker="o", ms=4, lw=2,
            color="#7A8691", label="Recall")
    ax.plot(ts, [r[4]*100 for r in rows], marker="o", ms=5, lw=2.4,
            color="#1C2A35", label="F1")
    ax.axvline(best_t, color="#C0392B", ls="--", lw=1.4, alpha=0.85)
    ax.annotate(f"selected: {best_t} m", xy=(best_t, best_f*100),
                xytext=(best_t + 8, best_f*100 + 6), color="#C0392B", fontsize=9)
    ax.set_xlabel("Match threshold (metres)")
    ax.set_ylabel("Agreement with crash-file classification (%)")
    ax.set_title("Threshold selection for signalised intersection matching",
                 fontweight="bold", color="#1C2A35")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fp = C.FIGURES / "threshold_selection_signalised.png"
    fig.savefig(fp, dpi=150)
    say(f"Figure saved: {fp.name}")

    # ---------- save ----------
    out = C.INTERIM / "cases_signalised.parquet"
    try:
        cases.to_parquet(out, index=False)
        ref.to_parquet(C.INTERIM / "intersections_signalised.parquet", index=False)
    except Exception:
        out = C.INTERIM / "cases_signalised.csv"
        cases.to_csv(out, index=False)
        ref.to_csv(C.INTERIM / "intersections_signalised.csv", index=False)
    say(f"Saved: {out.name} and intersections_signalised")

    s = C.SUMMARIES / "step05c_final_matching.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
