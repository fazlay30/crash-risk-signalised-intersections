"""
05b_refine_matching.py — chooses the matching strategy and threshold
empirically, using the crash file's own classification as ground truth.

Why this exists: the match-distance histogram showed smooth decay with no
natural break, so the threshold cannot be read off the distribution. But
the crash file independently records whether each crash was at an
intersection (NODE_TYPE) and whether it was signal-controlled
(TRAFFIC_CONTROL). Neither ever enters the model, so both are free to use
as ground truth for choosing the matching rule.

It compares four candidate intersection sets across nine thresholds and
reports, for each, how well the matching agrees with that ground truth.

    python src/05b_refine_matching.py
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


def match(cx, cy, sub):
    """Nearest-neighbour match crashes to a subset of intersections."""
    if len(sub) == 0:
        return np.full(len(cx), np.inf), np.array([])
    tree = cKDTree(np.c_[sub.x.values, sub.y.values])
    d, i = tree.query(np.c_[cx, cy], k=1)
    return d, i


def main():
    say("=" * 70)
    say("STEP 5b — CHOOSING THE MATCHING RULE EMPIRICALLY")
    say("=" * 70)

    crashes = load("crashes_study_area")
    inters = load("intersections")
    say(f"crashes: {len(crashes):,}   intersections: {len(inters):,}")

    if "is_real_junction" not in inters.columns:
        inters["is_real_junction"] = inters.approach_count >= 3

    tr = Transformer.from_crs(C.CRS_GEOGRAPHIC, C.CRS_PROJECTED, always_xy=True)
    cx, cy = tr.transform(crashes.LONGITUDE.values, crashes.LATITUDE.values)

    truth_inter = crashes.is_intersection.values
    truth_signal = crashes.is_signal_controlled.values
    say(f"ground truth: {truth_inter.sum():,} crashes flagged NODE_TYPE=I, "
        f"{truth_signal.sum():,} flagged signal-controlled")
    say("")

    # ---------- candidate intersection sets ----------
    sets = {
        "A  all nodes":                inters,
        "B  3+ arms":                  inters[inters.is_real_junction],
        "C  3+ arms & signalised":     inters[inters.is_real_junction & inters.is_signalised],
        "D  signalised (any arms)":    inters[inters.is_signalised],
    }
    say("CANDIDATE INTERSECTION SETS")
    for name, s in sets.items():
        say(f"    {name:<26} {len(s):>7,} intersections")
    say("")

    # ---------- strategy x threshold grid ----------
    say("AGREEMENT WITH NODE_TYPE=I, BY SET AND THRESHOLD")
    say("  'precision' = of crashes matched, share the crash file calls intersection")
    say("  'recall'    = of true intersection crashes, share that got matched")
    say("  F1          = harmonic mean of the two")
    say("")
    thresholds = [10, 15, 20, 25, 30, 40, 50, 75, 100]
    results = []
    for name, sub in sets.items():
        d, _ = match(cx, cy, sub)
        say(f"  {name}")
        say(f"    thresh   matched   precision   recall      F1")
        for t in thresholds:
            keep = d <= t
            if keep.sum() == 0:
                continue
            tp = int((keep & truth_inter).sum())
            prec = tp / keep.sum()
            rec = tp / truth_inter.sum()
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
            results.append((name, t, int(keep.sum()), prec, rec, f1))
            say(f"    {t:>5} m  {keep.sum():>8,}     {prec*100:5.1f}%    {rec*100:5.1f}%   {f1*100:5.1f}%")
        say("")

    best = max(results, key=lambda r: r[5])
    say("=" * 70)
    say(f"BEST BY F1: {best[0]} at {best[1]} m")
    say(f"    matched {best[2]:,} crashes | precision {best[3]*100:.1f}% | "
        f"recall {best[4]*100:.1f}% | F1 {best[5]*100:.1f}%")
    say("=" * 70)
    say("")

    # ---------- signal validation for the best set ----------
    name, thr = best[0], best[1]
    sub = sets[name]
    d, idx = match(cx, cy, sub)
    keep = d <= thr
    say(f"SIGNAL VALIDATION FOR {name} AT {thr} m")
    if len(sub):
        matched_sig = sub.is_signalised.values[idx]
        agree = int((keep & truth_signal & matched_sig).sum())
        crash_says = int((keep & truth_signal).sum())
        osm_says = int((keep & matched_sig).sum())
        say(f"    crash file says signal-controlled : {crash_says:,}")
        say(f"    OSM says matched node signalised  : {osm_says:,}")
        say(f"    both agree                        : {agree:,}")
        if crash_says:
            say(f"    recall (OSM finds real signals)   : {agree/crash_says*100:5.1f}%")
        if osm_says:
            say(f"    precision                         : {agree/osm_says*100:5.1f}%")
    say("")

    # ---------- figure: F1 vs threshold ----------
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    colours = {"A  all nodes": "#B8C4CC", "B  3+ arms": "#7A8691",
               "C  3+ arms & signalised": "#E8943A", "D  signalised (any arms)": "#3E5866"}
    for nm in sets:
        rs = [r for r in results if r[0] == nm]
        ax.plot([r[1] for r in rs], [r[5] * 100 for r in rs],
                marker="o", ms=4, label=nm, color=colours.get(nm), lw=2)
    ax.axvline(best[1], color="#C0392B", ls="--", lw=1.4, alpha=0.8)
    ax.set_xlabel("Match threshold (metres)")
    ax.set_ylabel("Agreement with crash-file intersection flag (F1, %)")
    ax.set_title("Choosing the matching rule against independent ground truth",
                 fontweight="bold", color="#1C2A35")
    ax.legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fp = C.FIGURES / "matching_rule_selection.png"
    fig.savefig(fp, dpi=150)
    say(f"Figure saved: {fp.name}")

    s = C.SUMMARIES / "step05b_matching_rule.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
