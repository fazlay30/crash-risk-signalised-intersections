"""
13_make_figures.py - draws Figs. 2 to 5 of the paper from the saved results.

Needs only two files in outputs/summaries, so it runs without any raw data:
    hist_export.txt              histogram counts for Fig. 2
    step12_final_results.json    results for Figs. 3 to 5

    python src/13_make_figures.py
"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

DARK, GREY, LIGHT = "#1a1a1a", "#6B6B6B", "#d9d9d9"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(C.FIGURES / name)
    plt.close(fig)
    print("saved", C.FIGURES / name)


def fig2():
    text = (C.SUMMARIES / "hist_export.txt").read_text(encoding="utf-8")
    counts = {}
    for block in re.split(r"\nFILE ", text):
        if re.match(r"data[\\/]interim[\\/]crashes_(un)?matched\.parquet", block):
            for left, n in re.findall(r"^\s*([\d.]+),(\d+)\s*$", block, re.M):
                counts[float(left)] = counts.get(float(left), 0) + int(n)
    x = sorted(counts)
    fig, ax = plt.subplots(figsize=(3.3, 1.75), layout="constrained")
    ax.bar(x, [counts[k] for k in x], width=2.5, align="edge", color="#5a5a5a", lw=0)
    ax.axvline(C.CRASH_MATCH_MAX_M, color=DARK, lw=1, ls=(0, (4, 2)))
    ax.annotate(f"{C.CRASH_MATCH_MAX_M} m threshold", (C.CRASH_MATCH_MAX_M, 5200), xytext=(5, 0),
                textcoords="offset points", va="center", fontsize=8.5)
    ax.set_xlim(-2, 202)
    ax.set_ylim(0, 6600)
    ax.set_yticks([0, 2000, 4000, 6000], ["0", "2,000", "4,000", "6,000"])
    ax.set_xlabel("Distance to nearest intersection node (m)")
    ax.set_ylabel("Crashes")
    save(fig, "fig2_distance.png")


def fig3(res):
    rows = [("Time of day", None), ("Peak", "time_regime|Peak"), ("Off-peak", "time_regime|Off-peak"),
            ("Night", "time_regime|Night"), ("Light", None), ("Daylight", "light_condition_derived|Day"),
            ("Dusk or dawn", "light_condition_derived|Dusk/Dawn"),
            ("Twilight", "light_condition_derived|Twilight"), ("Dark", "light_condition_derived|Night"),
            ("Surface", None), ("Wet", "road_surface_derived|Wet"), ("Damp", "road_surface_derived|Damp"),
            ("Dry", "road_surface_derived|Dry"), ("Rain", None), ("Heavy rain", "heavy_rain|True")]
    fig, ax = plt.subplots(figsize=(3.25, 2.55), layout="constrained")
    y, ticks, names, heads = 0, [], [], []
    for name, key in rows:
        if key is None:
            y += .1
            heads.append((y, name))
        else:
            v = res["fig3"][key][2]
            up = v >= 1
            ax.plot([1, v], [y, y], color=GREY, lw=1.6, zorder=2)
            ax.plot(v, y, "o", ms=5, color=DARK if up else "white", mec=DARK, mew=1.1, zorder=3)
            ax.annotate(f"{v:.2f}", (v, y), xytext=(6 if up else -6, 0), textcoords="offset points",
                        ha="left" if up else "right", va="center", fontsize=8.5)
            ticks.append(y)
            names.append(name)
        y += 1
    ax.axvline(1, color=DARK, lw=.9, ls=(0, (4, 2)), zorder=1)
    ax.set_yticks(ticks, names)
    ax.set_ylim(y - .4, -.4)
    ax.set_xscale("log")
    ax.set_xlim(.31, 2.05)
    ax.set_xticks([.4, .6, .8, 1, 1.5, 2], ["0.4", "0.6", "0.8", "1.0", "1.5", "2.0"])
    ax.minorticks_off()
    ax.tick_params(axis="y", length=0)
    for yy, name in heads:
        ax.annotate(name, (0, yy), xycoords=("axes fraction", "data"), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="center", style="italic")
    ax.set_xlabel("Share of crash hours ÷ share of controls (log scale)")
    save(fig, "fig3_contrast.png")


def fig4(res):
    q = res["fig4"]
    rows = [(f"{k}  {int(q[k][5]):,}–{int(q[k][6]):,}", q[k][:3], "s") for k in ("Q1", "Q2", "Q3", "Q4", "Q5")]
    rows += [("Unadjusted", q["unadjusted"][:3], "d"), ("Mantel–Haenszel", q["mh"][:3], "D")]
    ys = [0, 1, 2, 3, 4, 5.4, 6.4]
    fig, ax = plt.subplots(figsize=(3.3, 1.95), layout="constrained")
    for y, (_, (est, lo, hi), mark) in zip(ys, rows):
        ax.plot([lo, hi], [y, y], color=DARK, lw=1.3)
        ax.plot(est, y, mark, ms=5.5, color="white" if mark == "d" else DARK, mec=DARK, mew=1.1)
        ax.annotate(f"{est:.2f} ({lo:.2f}–{hi:.2f})", (1.03, y), xycoords=("axes fraction", "data"),
                    va="center", fontsize=8.5, annotation_clip=False)
    ax.axvline(1, color=DARK, lw=.9, ls=(0, (4, 2)), zorder=1)
    ax.axhline(4.7, color=LIGHT, lw=.8)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_ylim(7.1, -.7)
    ax.set_xscale("log")
    ax.set_xlim(.72, 1.62)
    ax.set_xticks([.8, 1, 1.25, 1.5], ["0.8", "1.0", "1.25", "1.5"])
    ax.minorticks_off()
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Odds ratio, wet or damp vs. dry")
    save(fig, "fig4_quintiles.png")


def fig5(res):
    group = {"Hour of day": "Time", "Month": "Time", "Day of week, weekend": "Time",
             "Traffic volume": "Traffic volume", "Solar elevation": "Solar elevation"}
    style = {"Time": (DARK, ""), "Traffic volume": ("#8a8a8a", ""), "Solar elevation": ("white", "////"),
             "Weather, other\nconditions": ("#e6e6e6", "")}
    items = sorted(res["shap"].items(), key=lambda t: -t[1])
    fig, ax = plt.subplots(figsize=(3.3, 2.3), layout="constrained")
    seen = {}
    for i, (name, v) in enumerate(items):
        g = group.get(name, "Weather, other\nconditions")
        bar = ax.barh(i, v, .68, color=style[g][0], hatch=style[g][1], edgecolor=DARK, lw=.8)
        seen.setdefault(g, bar[0])
        ax.annotate(f"{v:.3f}", (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8.5)
    ax.set_yticks(range(len(items)), [k for k, _ in items])
    ax.set_ylim(len(items) - .4, -.6)
    ax.set_xlim(0, .215)
    ax.tick_params(axis="y", length=0)
    ax.legend([seen[g] for g in style], list(style), loc="lower right", fontsize=8.5, handlelength=1.5,
              labelspacing=.3)
    ax.set_xlabel("Mean absolute SHAP value (log-odds)")
    save(fig, "fig5_shap.png")


def main():
    res = json.loads((C.SUMMARIES / "step12_final_results.json").read_text(encoding="utf-8"))
    fig2()
    fig3(res)
    fig4(res)
    fig5(res)


if __name__ == "__main__":
    main()
