"""
11_revision_analysis.py - every re-run needed for the ICETE 2027 revision.

Reads the project's existing files and changes none of them. It writes:
    outputs/summaries/step11_revision_analysis.txt    results to read
    outputs/summaries/step11_revision_results.json    same results, full precision

    python src/11_revision_analysis.py            full run
    python src/11_revision_analysis.py --quick    short trial run (rough intervals)

Analysis table: crash hours are unique intersection-hours; controls belonging
to a crash hour that was counted twice are removed, so each ratio 1:k has
exactly k controls per crash hour. The weather download began on 1 January 2018
in UTC, so the first 11 hours of the study period (Melbourne time) had none; the
few rows affected are filled from the same source, or left out if offline.

Rules kept throughout: models are trained on earlier years only, every choice
(early stopping, tuning, cut-offs) is made on the validation year, and the
2024-2025 test years are used once, for reporting.
"""
import json
import math
import platform
import sys
import time
import traceback
import urllib.request
import warnings

import numpy as np
import pandas as pd

import config as C

warnings.filterwarnings("ignore")
SEED = C.RANDOM_SEED
QUICK = "--quick" in sys.argv
N_BOOT = 100 if QUICK else 1000        # resamples for AUC and related measures
N_BOOT_OR = 20 if QUICK else 200       # resamples for odds ratios (slower)
T0 = time.time()
LOG, RES = [], {}


def say(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def head(title):
    say("")
    say("=" * 78)
    say(f"{title}    [{(time.time() - T0) / 60:.1f} min]")
    say("=" * 78)


def save():
    C.SUMMARIES.joinpath("step11_revision_analysis.txt").write_text("\n".join(LOG), encoding="utf-8")

    def plain(o):
        if isinstance(o, dict):
            return {str(k): plain(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)):
            return [plain(v) for v in o]
        if isinstance(o, np.generic):
            return plain(o.item())
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o
    C.SUMMARIES.joinpath("step11_revision_results.json").write_text(
        json.dumps(plain(RES), indent=1), encoding="utf-8")


# ------------------------------------------------------------------ measures
def _ranked(y, p):
    """Sort once by falling score; return order and the end of each tie block."""
    o = np.argsort(-p, kind="mergesort")
    s = p[o]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    return o, ends, y[o].astype(float)


def auc_ap(y, p, W=None):
    """ROC-AUC and average precision, optionally for each row of weights W."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    o, ends, ys = _ranked(y, p)
    W = np.ones((1, len(y))) if W is None else W
    out = np.empty((len(W), 2))
    for i in range(0, len(W), 50):
        w = W[i:i + 50][:, o].astype(float)
        tp = np.cumsum(w * ys, 1)[:, ends]
        fp = np.cumsum(w * (1 - ys), 1)[:, ends]
        P, N = tp[:, -1:], fp[:, -1:]
        z = np.zeros((len(w), 1))
        dtp, dfp = np.diff(np.hstack([z, tp]), axis=1), np.diff(np.hstack([z, fp]), axis=1)
        out[i:i + 50, 0] = (dfp * (np.hstack([z, tp[:, :-1]]) + dtp / 2)).sum(1) / (P * N)[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(tp + fp > 0, tp / (tp + fp), 0)
        out[i:i + 50, 1] = (dtp * prec).sum(1) / P[:, 0]
    return out


def cluster_weights(groups, n, seed):
    """Times each row is drawn when whole clusters are resampled."""
    codes, uniq = pd.factorize(np.asarray(groups))
    r = np.random.default_rng(seed)
    k = len(uniq)
    W = np.empty((n, len(codes)), dtype=np.int16)
    for i in range(n):
        W[i] = np.bincount(r.integers(0, k, k), minlength=k)[codes]
    return W


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(a) for a in np.percentile(v, [2.5, 97.5])] if len(v) else [np.nan, np.nan]


def f3(est, c):
    return f"{est:.3f} ({c[0]:.3f}-{c[1]:.3f})"


def kappa(tab):
    tab = np.asarray(tab, float)
    n = tab.sum()
    po, pe = np.trace(tab) / n, (tab.sum(0) * tab.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


# ------------------------------------------------- conditional logistic regression
class CondLogit:
    """Exact conditional likelihood, strata = intersection, solved by Newton steps.

    Written so that hundreds of bootstrap refits are practical. Section 0 of the
    output checks it against statsmodels before any result is reported.
    """

    def __init__(self, y, X, g):
        o = np.argsort(np.asarray(g), kind="mergesort")
        y, X, g = np.asarray(y)[o].astype(int), np.asarray(X, float)[o], np.asarray(g)[o]
        self.p = X.shape[1]
        _, start, cnt = np.unique(g, return_index=True, return_counts=True)
        rows = []
        for s, c in zip(start, cnt):
            m = y[s:s + c].sum()
            if 0 < m < c:
                rows.append((c, m, s))
        rows.sort()
        self.buckets = []
        for part in np.array_split(np.array(rows), min(8, len(rows))):
            n, M = part[:, 0].max(), part[:, 1].max()
            XX, mask, yy = np.zeros((len(part), n, self.p)), np.zeros((len(part), n)), np.zeros((len(part), n))
            for i, (c, _, s) in enumerate(part):
                XX[i, :c] = X[s:s + c] - X[s:s + c].mean(0)
                mask[i, :c], yy[i, :c] = 1, y[s:s + c]
            self.buckets.append((XX, mask, yy, part[:, 1], M))

    def step(self, b):
        ll, U, H = 0.0, np.zeros(self.p), np.zeros((self.p, self.p))
        for XX, mask, yy, m, M in self.buckets:
            G, n, p = XX.shape
            eta = XX @ b
            eta -= (eta * mask).sum(1, keepdims=True) / mask.sum(1, keepdims=True)
            e = np.exp(np.clip(eta, -30, 30)) * mask
            B0, B1, B2 = np.zeros((G, M + 1)), np.zeros((G, M + 1, p)), np.zeros((G, M + 1, p, p))
            B0[:, 0] = 1
            for j in range(n):
                ej, x = e[:, j, None], XX[:, j]
                a0, a1, a2 = B0[:, :-1], B1[:, :-1], B2[:, :-1]
                xx = x[:, None, :, None] * a1[:, :, None, :]
                n2 = a2 + xx + np.swapaxes(xx, 2, 3) + (x[:, None, :, None] * x[:, None, None, :]) * a0[..., None, None]
                n1 = a1 + x[:, None, :] * a0[..., None]
                n0 = a0 * ej
                B2[:, 1:] += ej[..., None, None] * n2
                B1[:, 1:] += ej[..., None] * n1
                B0[:, 1:] += n0
            i = np.arange(G)
            b0, b1, b2 = B0[i, m], B1[i, m], B2[i, m]
            mu = b1 / b0[:, None]
            ll += ((eta * yy).sum(1) - np.log(b0)).sum()
            U += (np.einsum("gn,gnp->gp", yy, XX) - mu).sum(0)
            H += (b2 / b0[:, None, None] - mu[:, :, None] * mu[:, None, :]).sum(0)
        return ll, U, H

    def fit(self, start=None, it=25):
        b = np.zeros(self.p) if start is None else np.array(start, float)
        for _ in range(it):
            ll, U, H = self.step(b)
            d = np.linalg.solve(H, U)
            b = b + np.clip(d, -2, 2)
            if np.abs(d).max() < 1e-7:
                break
        self.b, self.V, self.ll = b, np.linalg.inv(H), ll
        return self


def or_table(d, xs, key, title, note=True):
    d = d.dropna(subset=xs)
    m = CondLogit(d.y, d[xs].astype(float), d.intersection_id).fit()
    se = np.sqrt(np.diag(m.V))
    r = {"n": len(d), "cases": int(d.y.sum()), "intersections": int(d.intersection_id.nunique()), "or": {}}
    if note:
        say(f"  {title}: {len(d):,} rows, {int(d.y.sum()):,} crash hours, {r['intersections']:,} intersections")
    for j, x in enumerate(xs):
        z = m.b[j] / se[j]
        v = [math.exp(m.b[j]), math.exp(m.b[j] - 1.96 * se[j]), math.exp(m.b[j] + 1.96 * se[j]),
             math.erfc(abs(z) / math.sqrt(2))]
        r["or"][x] = v
        if note:
            extra = f"   per doubling {2 ** m.b[j]:.3f}" if x.startswith("log_") else ""
            say(f"      {x:<16} {v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})  p = {v[3]:.2g}{extra}")
    RES.setdefault("clr", {})[key] = r
    return m, r


# ------------------------------------------------------------------------ data
BASE = ["temperature_2m", "precipitation", "relative_humidity_2m", "wind_speed_10m", "wind_gusts_10m", "cloud_cover",
        "weather_code", "is_day"]


def derive(w, lat, lon):
    """The step 6 rules, applied to one cell's consecutive hours (index = UTC time)."""
    w = w.copy()
    for k in (1, 3, 6):
        w[f"precip_lag_{k}h"] = w.precipitation.rolling(k, min_periods=1).sum()
    w["heavy_rain"], w["strong_wind"] = w.precipitation >= 2.5, w.wind_gusts_10m >= 40.0
    w["road_surface_derived"] = np.select([w.precipitation >= .2, w.precip_lag_3h >= .5], ["Wet", "Damp"], "Dry")
    sets = {"Clear": (0,), "Cloudy": (1, 2, 3), "Fog": (45, 48), "Drizzle": (51, 53, 55, 56, 57),
            "Rain": (61, 63, 65, 66, 67, 80, 81, 82), "Snow": (71, 73, 75, 77, 85, 86), "Thunderstorm": (95, 96, 99)}
    look = {c: k for k, v in sets.items() for c in v}
    w["atmospheric_derived"] = [look.get(int(c), "Other") for c in w.weather_code]
    g = np.radians((360 / 365.25) * (w.index.dayofyear.values.astype(float) - 81))
    decl = np.radians(23.44) * np.sin(g)
    eot = 9.87 * np.sin(2 * g) - 7.53 * np.cos(g) - 1.5 * np.sin(g)
    ha = np.radians(15.0 * (w.index.hour.values + lon / 15.0 + eot / 60.0 - 12.0))
    la = np.radians(lat)
    el = np.degrees(np.arcsin(np.clip(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha), -1, 1)))
    w["solar_elevation"] = el
    w["light_condition_derived"] = np.select([el > 0, el > -6, el > -12], ["Day", "Dusk/Dawn", "Twilight"], "Night")
    return w


def fetch_day(lat, lon, day):
    u = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat:.1f}&longitude={lon:.1f}&start_date={day}"
         f"&end_date={day}&hourly={','.join(BASE)}&timezone=UTC")
    with urllib.request.urlopen(u, timeout=60) as r:
        h = pd.DataFrame(json.load(r)["hourly"])
    h.index = pd.to_datetime(h.pop("time"), utc=True)
    return h


def fill_weather(df):
    """Fill rows whose hour falls before the weather download started."""
    gap = df.index[df.precipitation.isna()]
    if not len(gap):
        return df
    wx = pd.read_parquet(C.INTERIM / "weather_hourly.parquet")
    wx["time"] = pd.to_datetime(wx.time, utc=True)
    lat, lon = df.cell_lat[gap[0]], df.cell_lon[gap[0]]
    t = wx[np.isclose(wx.cell_lat, lat) & np.isclose(wx.cell_lon, lon)].set_index("time").sort_index().iloc[:240]
    chk, cols = derive(t[BASE], lat, lon), [c for c in derive(t[BASE], lat, lon) if c not in BASE]
    same = all((chk[c] == t[c]).all() if chk[c].dtype.kind not in "f" else np.allclose(chk[c], t[c], atol=1e-6)
               for c in cols)
    say(f"  rows without weather: {len(gap)} ({int(df.y[gap].sum())} crash hours); the fill-in rules reproduce "
        f"step 6 on 240 stored hours: {'OK' if same else 'NO - rows left out instead'}")
    if not same:
        return df
    try:
        for (la, lo), idx in df.loc[gap].groupby(["cell_lat", "cell_lon"]).groups.items():
            for day, i2 in df.loc[idx].groupby(df.hour_key[idx].dt.strftime("%Y-%m-%d")).groups.items():
                w = derive(fetch_day(la, lo, day), la, lo)
                for i in i2:
                    for c in BASE + cols:
                        df.at[i, c] = w.at[df.hour_key[i], c]
            time.sleep(1)
        say(f"  filled from Open-Meteo: {len(gap) - int(df.precipitation.isna().sum())} rows")
    except Exception as e:
        say(f"  could not reach Open-Meteo ({str(e)[:60]}); the remaining rows are left out")
    return df


def load():
    path = C.PROCESSED / "analysis_table_with_volume.parquet"
    if not path.exists():
        sys.exit(f"Not found: {path}")
    df = pd.read_parquet(path).reset_index(drop=True)
    df["y"] = df.is_case.astype(int)
    df["hour_key"] = pd.to_datetime(df.hour_utc, utc=True)
    df["t_local"] = pd.to_datetime(df.datetime_local, utc=True).dt.tz_convert(C.TIMEZONE_LOCAL)
    df["year"] = df.t_local.dt.year
    df["day"] = df.t_local.dt.strftime("%Y-%m-%d")

    head("0. ANALYSIS TABLE")
    say(f"  source rows {len(df):,}   (crash records {int(df.y.sum()):,}, controls {int((df.y == 0).sum()):,})")
    key = ["intersection_id", "hour_key"]
    case = df[df.y == 1]
    dup = case[case.duplicated(key)]
    r = np.random.default_rng(SEED)
    drop = list(dup.index)
    surplus = 0
    for iid in dup.intersection_id:
        for band in C.MATCHING_RATIOS:
            pool = df.index[(df.intersection_id == iid) & (df.y == 0) & (df.ratio_band == band)].difference(drop)
            drop.append(int(r.choice(pool)))
            surplus += 1
    df = df.drop(index=drop)
    say(f"  crash hours holding two crashes: {len(dup)}; surplus controls removed: {surplus}")
    df = fill_weather(df)
    nowx = df.precipitation.isna()
    if nowx.any():
        t = df.loc[nowx, "t_local"]
        say(f"  rows without weather left out: {int(nowx.sum())} ({int(df.y[nowx].sum())} crash hours), "
            f"local time {t.min():%Y-%m-%d %H:%M} to {t.max():%Y-%m-%d %H:%M}")
    df = df[~nowx].reset_index(drop=True)
    say(f"  table used below: {len(df):,} rows = {int(df.y.sum()):,} crash hours + {int((df.y == 0).sum()):,} "
        f"controls, {df.intersection_id.nunique():,} intersections")

    vol = pd.to_numeric(df.volume, errors="coerce").astype(float)
    say(f"  volume: present {int(vol.notna().sum()):,}, negative {int((vol < 0).sum())}, zero {int((vol == 0).sum())}")
    df["volume_clean"] = vol.where(vol >= 0)
    df["log_volume"] = np.log1p(df.volume_clean)
    df["peak"] = (df.time_regime == "Peak").astype(int)
    df["night"] = (df.time_regime == "Night").astype(int)
    df["wet"] = (df.road_surface_derived != "Dry").astype(int)

    # traffic volume in the hour before, from the hourly SCATS files
    df["log_volume_prev"] = np.nan
    files = sorted(C.INTERIM.glob("scats_hourly_*.parquet"))
    prev = df.t_local - pd.Timedelta(hours=1)
    need = pd.DataFrame({"row": df.index, "site_no": pd.to_numeric(df.site_no, errors="coerce"),
                         "local_date": prev.dt.strftime("%Y-%m-%d"), "local_hour": prev.dt.hour}).dropna()
    need["site_no"] = need.site_no.astype(int)
    found = []
    for f in files:
        v = pd.read_parquet(f, columns=["site_no", "date", "hour", "volume"])
        v = v[v.site_no.isin(set(need.site_no))]
        v = pd.DataFrame({"site_no": v.site_no.astype(int), "local_date": v["date"].astype(str).str[:10],
                          "local_hour": v["hour"].astype(int), "v": v["volume"]})
        v = v.drop_duplicates(["site_no", "local_date", "local_hour"])
        found.append(need.merge(v, on=["site_no", "local_date", "local_hour"], how="inner")[["row", "v"]])
        del v
    if found:
        fv = pd.concat(found).drop_duplicates("row").set_index("row").v.astype(float)
        df.loc[fv.index, "log_volume_prev"] = np.log1p(fv.where(fv >= 0))
    say(f"  previous-hour volume found for {int(df.log_volume_prev.notna().sum()):,} rows")

    say("")
    say("  Rows by ratio (Table VI)")
    RES["table_vi"] = {}
    for k in C.MATCHING_RATIOS:
        s = df[(df.y == 1) | (df.ratio_band <= k)]
        RES["table_vi"][k] = [int(s.y.sum()), int((s.y == 0).sum()), len(s), float(s.y.mean() * 100)]
        say(f"      1:{k}   crash hours {int(s.y.sum()):,}   controls {int((s.y == 0).sum()):,}   "
            f"rows {len(s):,}   {s.y.mean() * 100:.1f}% crash")
    RES["table"] = {"rows": len(df), "cases": int(df.y.sum()), "controls": int((df.y == 0).sum()),
                    "intersections": int(df.intersection_id.nunique()), "no_weather": int(nowx.sum())}

    say("")
    say("  Solver check against statsmodels (odds ratios must agree to 3 decimals)")
    try:
        from statsmodels.discrete.conditional_models import ConditionalLogit
        d = df.sort_values("intersection_id")
        xs = ["peak", "night", "wet"]
        sm = ConditionalLogit(d.y.values, d[xs].astype(float).values, groups=d.intersection_id.values).fit(disp=False)
        mine = CondLogit(d.y, d[xs], d.intersection_id).fit()
        gap = np.abs(np.exp(sm.params) - np.exp(mine.b)).max()
        gse = np.abs(sm.bse - np.sqrt(np.diag(mine.V))).max()
        say(f"      largest difference: odds ratio {gap:.6f}, standard error {gse:.6f}  "
            f"{'OK' if gap < 5e-4 and gse < 5e-4 else '<-- CHECK'}")
        RES["solver_gap"] = [float(gap), float(gse)]
    except Exception as e:
        say(f"      not possible here: {e}")
    return df


# -------------------------------------------------------------- 1. descriptive
def descriptive(df):
    head("1. CASE-CONTROL CONTRAST (Fig. 3) AND VOLUME")
    RES["fig3"] = {}
    for col in ["time_regime", "light_condition_derived", "road_surface_derived", "heavy_rain"]:
        a = df[df.y == 1][col].astype(str).value_counts(normalize=True) * 100
        b = df[df.y == 0][col].astype(str).value_counts(normalize=True) * 100
        for k in sorted(set(a.index) | set(b.index)):
            x, z = a.get(k, 0.0), b.get(k, 0.0)
            RES["fig3"][f"{col}|{k}"] = [x, z, x / z if z else np.nan]
            say(f"  {col:<24}{k:<11}{x:6.2f}% {z:6.2f}%   ratio {x / z if z else float('nan'):.3f}")
    v = df[df.volume_clean.notna()]
    a, b = v[v.y == 1].volume_clean, v[v.y == 0].volume_clean
    RES["volume"] = {"mean": [a.mean(), b.mean()], "median": [a.median(), b.median()]}
    say(f"  Volume mean {a.mean():.0f} / {b.mean():.0f} (ratio {a.mean() / b.mean():.2f}), "
        f"median {a.median():.0f} / {b.median():.0f}")

    head("2. WET SURFACE BY VOLUME QUINTILE (Fig. 4)")
    v = v.copy()
    v["q"] = pd.qcut(v.volume_clean, 5, labels=False)
    R = S = PR = PSQR = QS = num = var = 0.0
    RES["fig4"] = {}

    def two(s):
        ca, co = s[s.y == 1].wet, s[s.y == 0].wet
        return int(ca.sum()), int(len(ca) - ca.sum()), int(co.sum()), int(len(co) - co.sum())

    def orci(a, b, c, d):
        o, se = a * d / (b * c), math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        return [o, math.exp(math.log(o) - 1.96 * se), math.exp(math.log(o) + 1.96 * se)]
    for q in range(5):
        s = v[v.q == q]
        a, b, c, d = two(s)
        n = a + b + c + d
        r, t, P, Q = a * d / n, b * c / n, (a + d) / n, (b + c) / n
        R += r; S += t; PR += P * r; PSQR += P * t + Q * r; QS += Q * t
        num += a - (a + b) * (a + c) / n
        var += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
        o = orci(a, b, c, d)
        RES["fig4"][f"Q{q + 1}"] = o + [a + b, c + d, float(s.volume_clean.min()), float(s.volume_clean.max())]
        say(f"  Q{q + 1}  volume {s.volume_clean.min():5.0f}-{s.volume_clean.max():5.0f}   cases {a + b:>5,}  "
            f"controls {c + d:>6,}   OR {f3(o[0], o[1:])}   interval includes 1: {'yes' if o[1] <= 1 <= o[2] else 'NO'}")
    o = orci(*two(v))
    m = R / S
    se = math.sqrt(PR / (2 * R * R) + PSQR / (2 * R * S) + QS / (2 * S * S))
    p = math.erfc(math.sqrt((abs(num) - .5) ** 2 / var) / math.sqrt(2))
    mh = [m, math.exp(math.log(m) - 1.96 * se), math.exp(math.log(m) + 1.96 * se), p]
    RES["fig4"]["unadjusted"], RES["fig4"]["mh"] = o, mh
    say(f"  Unadjusted OR {f3(o[0], o[1:])}")
    say(f"  Mantel-Haenszel OR {f3(mh[0], mh[1:3])}, p = {p:.4f}")


# ----------------------------------------------------------- 3. odds ratios
A1, A2 = ["peak", "night", "wet"], ["peak", "night", "wet", "log_volume"]


def odds(df):
    head("3. CONDITIONAL LOGISTIC REGRESSION (Table VII)")
    m1, _ = or_table(df, A1, "A1", "A1 all rows")
    m2, _ = or_table(df, A2, "A2", "A2 with same-hour volume")
    or_table(df, ["peak", "night", "wet", "log_volume_prev"], "A3", "A3 with previous-hour volume")
    d = df.copy()
    h = 2 * np.pi * d.t_local.dt.hour / 24
    d["h1s"], d["h1c"], d["h2s"], d["h2c"] = np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)
    d["weekend"] = d.is_weekend.astype(int)
    d["m_sin"], d["m_cos"] = d.month_sin.astype(float), d.month_cos.astype(float)
    or_table(d, ["wet", "log_volume", "weekend", "h1s", "h1c", "h2s", "h2c", "m_sin", "m_cos"], "A4",
             "A4 smooth hour, month and weekend in place of peak and night")

    say("")
    say(f"  Do shared days (and so shared weather) or intersections widen the intervals? ({N_BOOT_OR} resamples)")
    RES["clr_boot"] = {}
    df = df.copy()
    for nm, xs, m in (("A1", A1, m1), ("A2", A2, m2)):
        d = df.dropna(subset=xs).reset_index(drop=True)
        for unit in ("day", "intersection_id"):
            codes, uniq = pd.factorize(d[unit])
            members = np.split(np.argsort(codes, kind="mergesort"), np.cumsum(np.bincount(codes))[:-1])
            r = np.random.default_rng(SEED)
            X, y, g = d[xs].astype(float).values, d.y.values, pd.factorize(d.intersection_id)[0]
            B = []
            for _ in range(N_BOOT_OR):
                pick = r.integers(0, len(uniq), len(uniq))
                ix = np.concatenate([members[k] for k in pick])
                gg = g[ix]
                if unit == "intersection_id":      # a repeated intersection is a new stratum
                    gg = np.repeat(np.arange(len(pick)), [len(members[k]) for k in pick])
                try:
                    B.append(CondLogit(y[ix], X[ix], gg).fit(m.b, it=4).b)
                except np.linalg.LinAlgError:
                    pass
            B = np.exp(np.array(B))
            RES["clr_boot"][f"{nm}|{unit}"] = {x: ci(B[:, j]) for j, x in enumerate(xs)}
            say(f"      {nm} resampling {unit:<16} ({len(uniq):>6,})  " + "  ".join(
                f"{x} {ci(B[:, j])[0]:.3f}-{ci(B[:, j])[1]:.3f}" for j, x in enumerate(xs)))


# -------------------------------------------------------------------- models
TIME = ["hour_sin", "hour_cos", "month_sin", "month_cos", "day_of_week", "is_weekend"]
WX = ["temperature_2m", "precipitation", "relative_humidity_2m", "wind_speed_10m", "wind_gusts_10m", "cloud_cover",
      "precip_lag_3h", "precip_lag_6h", "heavy_rain", "strong_wind", "solar_elevation"]
CATS = ["road_surface_derived", "light_condition_derived", "atmospheric_derived"]


def features(df):
    X = df[TIME + WX].astype(float)
    D = pd.get_dummies(df[CATS].astype(str), prefix=CATS, dtype=float)
    X = pd.concat([X, D], axis=1)
    X["log_volume"], X["log_volume_prev"] = df.log_volume, df.log_volume_prev
    w = WX + list(D.columns)
    return X, {"T": TIME, "TV": TIME + ["log_volume"], "TW": TIME + w, "TWV": TIME + w + ["log_volume"],
               "TVprev": TIME + ["log_volume_prev"], "TWVprev": TIME + w + ["log_volume_prev"]}


def xgb_fit(Xt, yt, Xv, yv, **kw):
    import xgboost as xgb
    a = dict(n_estimators=2000, learning_rate=.03, max_depth=4, subsample=.8, colsample_bytree=.8, min_child_weight=5,
             scale_pos_weight=float((yt == 0).sum() / max(1, (yt == 1).sum())), eval_metric="auc",
             early_stopping_rounds=100, random_state=SEED, n_jobs=4)
    a.update(kw)
    m = xgb.XGBClassifier(**a)
    m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    return m


class Scaled:
    """Median imputation and scaling learned on the training rows only."""

    def __init__(self, est):
        self.est = est

    def prep(self, X):
        return self.sc.transform(X.fillna(self.med))

    def fit(self, X, y):
        from sklearn.preprocessing import StandardScaler
        self.med = X.median()
        self.sc = StandardScaler().fit(X.fillna(self.med))
        self.est.fit(self.prep(X), y)
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(self.prep(X))


def lr_fit(Xt, yt, C_=1.0):
    from sklearn.linear_model import LogisticRegression
    return Scaled(LogisticRegression(max_iter=3000, class_weight="balanced", C=C_)).fit(Xt, yt)


def shap_groups(m, X):
    """Mean |SHAP| of the early-stopped model, i.e. the one that is evaluated."""
    import xgboost as xgb
    n = m.best_iteration + 1
    S = m.get_booster().predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=(0, n))
    ok = np.allclose(S.sum(1), m.predict(X, output_margin=True), atol=1e-2)
    s = pd.Series(np.abs(S[:, :-1]).mean(0), index=X.columns)
    names = {"Hour of day": ["hour_sin", "hour_cos"], "Month": ["month_sin", "month_cos"],
             "Day of week, weekend": ["day_of_week", "is_weekend"], "Traffic volume": ["log_volume"],
             "Solar elevation": ["solar_elevation"], "Wind": ["wind_speed_10m", "wind_gusts_10m", "strong_wind"],
             "Humidity": ["relative_humidity_2m"], "Temperature": ["temperature_2m"], "Cloud cover": ["cloud_cover"],
             "Precipitation and lags": ["precipitation", "precip_lag_3h", "precip_lag_6h", "heavy_rain"],
             "Light condition": [c for c in X if c.startswith("light_")],
             "Atmospheric condition": [c for c in X if c.startswith("atmospheric_")],
             "Road surface": [c for c in X if c.startswith("road_surface")]}
    return {k: float(s.reindex(v).sum()) for k, v in names.items()}, ok


def models(df):
    X, sets = features(df)
    tr, va, te = df.year <= 2022, df.year == 2023, df.year >= 2024
    y = df.y
    yte, g = y[te].values, df.intersection_id[te].values
    W = cluster_weights(g, N_BOOT, SEED)

    head("4. STAGE 1 MODELS, 2024-2025 TEST YEARS (Table VIII)")
    RES["split"] = {}
    for nm, m in (("train 2018-2022", tr), ("validate 2023", va), ("test 2024-2025", te)):
        RES["split"][nm] = [int(m.sum()), int(y[m].sum()), int(df.intersection_id[m].nunique())]
        say(f"  {nm:<16} rows {int(m.sum()):>6,}   crash hours {int(y[m].sum()):>5,}   "
            f"intersections {df.intersection_id[m].nunique():,}")
    say(f"  Intervals: whole intersections resampled, {N_BOOT} times. AP = average precision (precision-recall AUC);")
    say(f"  a model with no skill would score AUC 0.500 and AP {yte.mean():.3f} on this test set.")
    say("  T time, V same-hour volume, W weather and derived conditions, prev = previous-hour volume")
    P, B, best = {}, {}, {}
    RES["models"] = {}
    for s, f in sets.items():
        a = lr_fit(X.loc[tr, f], y[tr])
        b = xgb_fit(X.loc[tr, f], y[tr], X.loc[va, f], y[va])
        best[s] = b
        for nm, m in (("LogReg", a), ("XGBoost", b)):
            k = f"{nm}|{s}"
            P[k] = m.predict_proba(X.loc[te, f])[:, 1]
            P[k + "|val"] = m.predict_proba(X.loc[va, f])[:, 1]
            e, B[k] = auc_ap(yte, P[k])[0], auc_ap(yte, P[k], W)
            r = RES["models"][k] = {"auc": e[0], "auc_ci": ci(B[k][:, 0]), "ap": e[1], "ap_ci": ci(B[k][:, 1]),
                                    "val_auc": auc_ap(y[va], P[k + "|val"])[0, 0]}
            say(f"      {nm:<8} {s:<8} AUC {f3(r['auc'], r['auc_ci'])}   AP {f3(r['ap'], r['ap_ci'])}   "
                f"validation AUC {r['val_auc']:.3f}" + (f"   trees {b.best_iteration + 1}" if m is b else ""))
    say("")
    say("  Differences in test AUC (first minus second)")
    RES["diff"] = {}
    for a, b in [("XGBoost|TV", "XGBoost|T"), ("XGBoost|TW", "XGBoost|T"), ("XGBoost|TWV", "XGBoost|T"),
                 ("XGBoost|TWV", "XGBoost|TV"), ("XGBoost|TWV", "XGBoost|TW"), ("XGBoost|TVprev", "XGBoost|T"),
                 ("XGBoost|TVprev", "XGBoost|TV"), ("XGBoost|TWVprev", "XGBoost|TWV"), ("LogReg|TV", "LogReg|T"),
                 ("XGBoost|T", "LogReg|T"), ("XGBoost|TWV", "LogReg|TWV")]:
        d = RES["models"][a]["auc"] - RES["models"][b]["auc"]
        c = ci(B[a][:, 0] - B[b][:, 0])
        RES["diff"][f"{a} - {b}"] = [d] + c
        say(f"      {a:<16} minus {b:<14} {d:+.3f} ({c[0]:+.3f} to {c[1]:+.3f})")
    say("  Every weather value is known by the start of the hour, so TWVprev uses only information from")
    say("  before the hour (although reanalysis or archived model data is published later).")

    head("5. AUC WITHIN TIME PERIODS: IS IT MORE THAN WHEN TRAFFIC IS PRESENT?")
    RES["within"] = {}
    reg, hr = df.time_regime[te].values, df.t_local[te].dt.hour.values
    for k in ("LogReg|T", "XGBoost|T", "XGBoost|TV", "XGBoost|TW", "XGBoost|TWV"):
        out = []
        for z in ("Peak", "Off-peak", "Night"):
            i = reg == z
            e = auc_ap(yte[i], P[k][i])[0, 0]
            c = ci(auc_ap(yte[i], P[k][i], W[:, i])[:, 0])
            RES["within"][f"{k}|{z}"] = [e] + c + [int(i.sum()), int(yte[i].sum())]
            out.append(f"{z} {f3(e, c)}")
        # same clock hour only: hours weighted by their number of case-control pairs
        num = den = 0.0
        nb = db = np.zeros(N_BOOT)
        for h in range(24):
            i = hr == h
            pr = yte[i].sum() * (1 - yte[i]).sum()
            if pr == 0:
                continue
            num += pr * auc_ap(yte[i], P[k][i])[0, 0]
            den += pr
            w1, w0 = (W[:, i] * yte[i]).sum(1), (W[:, i] * (1 - yte[i])).sum(1)
            v = np.nan_to_num(auc_ap(yte[i], P[k][i], W[:, i])[:, 0])
            nb, db = nb + w1 * w0 * v, db + w1 * w0
        c = ci(nb / db)
        RES["within"][f"{k}|same hour"] = [num / den] + c
        say(f"      {k:<13} " + "   ".join(out) + f"   same clock hour {f3(num / den, c)}")
    for z in ("Peak", "Off-peak", "Night"):
        r = RES["within"][f"XGBoost|T|{z}"]
        say(f"      {z}: {r[3]:,} test rows, {r[4]:,} crash hours")
    say(f"      Volume alone as the score: AUC "
        f"{auc_ap(yte[df.log_volume[te].notna()], df.log_volume[te].dropna())[0, 0]:.3f} (rows with volume)")

    head("6. PERFORMANCE AT CUT-OFFS CHOSEN ON 2023")
    say("  'youden' = best sensitivity plus specificity on 2023; 'top x%' = the score that flags x% of 2023 rows.")
    say("  Precision depends on the 1:4 sample. Lift = sensitivity / share flagged.")
    prev = df.y.sum() / (df.intersection_id.nunique() * 54024)
    say(f"  Real frequency of a crash hour at these intersections: about 1 in {1 / prev:,.0f} intersection-hours.")
    RES["cutoffs"], RES["prevalence"] = {}, float(prev)
    for k in ("LogReg|T", "XGBoost|T", "XGBoost|TV", "XGBoost|TWV"):
        pv, yv = P[k + "|val"], y[va].values
        o = np.argsort(-pv)
        j = np.argmax(np.cumsum(yv[o]) / yv.sum() - np.cumsum(1 - yv[o]) / (1 - yv).sum())
        cuts = {"youden": pv[o][j], "top 5%": np.quantile(pv, .95), "top 10%": np.quantile(pv, .90),
                "top 20%": np.quantile(pv, .80)}
        for nm, c0 in cuts.items():
            f = P[k] >= c0

            def m4(w):
                tp, fp = (w * (f & (yte == 1))).sum(-1), (w * (f & (yte == 0))).sum(-1)
                pos, neg = (w * (yte == 1)).sum(-1), (w * (yte == 0)).sum(-1)
                se, sp, pr = tp / pos, 1 - fp / neg, tp / np.maximum(tp + fp, 1e-9)
                return np.array([se, sp, pr, 2 * pr * se / np.maximum(pr + se, 1e-9)])
            e, c = m4(np.ones(len(yte))), m4(W)
            lift = e[0] / (e[0] * prev + (1 - e[1]) * (1 - prev))
            RES["cutoffs"][f"{k}|{nm}"] = {"sens": [e[0]] + ci(c[0]), "spec": [e[1]] + ci(c[1]),
                                           "prec": [e[2]] + ci(c[2]), "f1": [e[3]] + ci(c[3]),
                                           "flagged": float(f.mean()), "lift_population": float(lift),
                                           "precision_population": float(lift * prev)}
            say(f"      {k:<13} {nm:<8} flags {f.mean() * 100:5.1f}%   sensitivity/recall {f3(e[0], ci(c[0]))}   "
                f"specificity {e[1]:.3f}   precision {f3(e[2], ci(c[2]))}   F1 {e[3]:.3f}   lift {lift:.2f}")

    head("7. SHAP ON THE EVALUATED MODEL (Fig. 5)")
    RES["shap"], ok = shap_groups(best["TWV"], X.loc[te, sets["TWV"]])
    say(f"  XGBoost TWV, {best['TWV'].best_iteration + 1} trees; values add up to the model's own scores: "
        f"{'OK' if ok else '<-- CHECK'}")
    for k, v in sorted(RES["shap"].items(), key=lambda t: -t[1]):
        say(f"      {k:<26}{v:.4f}")
    return X, sets, W


# ------------------------------------------------------------ 8. other checks
def simple_run(df, X, sets, tr, va, te, W=None, names=("XGBoost|T", "XGBoost|TV", "XGBoost|TWV", "LogReg|T")):
    out = {}
    yt = df.y[te].values
    if W is None:
        W = cluster_weights(df.intersection_id[te], N_BOOT, SEED)
    for k in names:
        nm, s = k.split("|")
        f = sets[s]
        m = (xgb_fit(X.loc[tr, f], df.y[tr], X.loc[va, f], df.y[va]) if nm == "XGBoost" else lr_fit(X.loc[tr, f], df.y[tr]))
        p = m.predict_proba(X.loc[te, f])[:, 1]
        out[k] = [auc_ap(yt, p)[0, 0]] + ci(auc_ap(yt, p, W)[:, 0])
        if k == "XGBoost|TWV":
            out["_shap"] = shap_groups(m, X.loc[te, f])[0]
    return out


def show(r):
    return "   ".join(f"{k.replace('|', ' ')} {f3(v[0], v[1:])}" for k, v in r.items() if not k.startswith("_"))


def ratios(df, X, sets, W):
    head("8. MATCHING RATIO 1:1 TO 1:4")
    say("  Models are trained and stopped at each ratio but always tested on the same 1:4 test rows.")
    te = df.year >= 2024
    RES["ratio"] = {}
    for k in C.MATCHING_RATIOS:
        i = (df.y == 1) | (df.ratio_band <= k)
        _, a = or_table(df[i], A1, f"A1 1:{k}", "", False)
        _, b = or_table(df[i], A2, f"A2 1:{k}", "", False)
        r = simple_run(df, X, sets, i & (df.year <= 2022), i & (df.year == 2023), te, W)
        top = [x for x, _ in sorted(r["_shap"].items(), key=lambda t: -t[1])][:5]
        RES["ratio"][k] = r
        say(f"  1:{k}  A1  " + "  ".join(f"{x} {f3(v[0], v[1:3])}" for x, v in a["or"].items()))
        say(f"       A2  " + "  ".join(f"{x} {f3(v[0], v[1:3])}" for x, v in b["or"].items()))
        say(f"       AUC {show(r)}")
        say(f"       SHAP top five: {', '.join(top)}")


def by_year(df, X, sets):
    head("9. YEAR-BY-YEAR TESTS, TRAINING ONLY ON EARLIER YEARS")
    RES["rolling"] = {}
    for t, trn, val in ((2022, [2018], [2019, 2020]), (2023, [2018, 2019, 2020], [2022]),
                        (2024, [2018, 2019, 2020, 2022], [2023]), (2025, [2018, 2019, 2020, 2022, 2023], [2024])):
        te = df.year == t
        r = simple_run(df, X, sets, df.year.isin(trn), df.year.isin(val), te)
        RES["rolling"][t] = r
        say(f"  test {t} ({int(df.y[te].sum()):,} crash hours; trained {trn[0]}-{trn[-1]}, stopped on "
            f"{'-'.join(map(str, val))})")
        say(f"       {show(r)}")


def selection(df, X, sets):
    head("10. INTERSECTIONS CHOSEN WITHOUT USING THE TEST YEARS")
    tr, va, te = df.year <= 2022, df.year == 2023, df.year >= 2024
    known = set(df.intersection_id[(df.y == 1) & tr])
    k = df.intersection_id.isin(known)
    say(f"  intersections with a crash hour in 2018-2022: {len(known):,} of {df.intersection_id.nunique():,}")
    a = simple_run(df, X, sets, tr & k, va & k, te & k)
    say(f"  trained and tested only on those: {int((te & k).sum()):,} test rows, {int(df.y[te & k].sum()):,} crash hours")
    say(f"       {show(a)}")
    b = simple_run(df, X, sets, tr & k, va & k, te & ~k)
    say(f"  same models on the remaining intersections: {int((te & ~k).sum()):,} test rows, "
        f"{int(df.y[te & ~k].sum()):,} crash hours")
    say(f"       {show(b)}")
    RES["selection"] = {"n_known": len(known), "known": a, "other": b}

    head("11. INTERSECTIONS AND AREAS THE MODEL HAS NEVER SEEN")
    cell = df.cell_lat.round(2).astype(str) + "_" + df.cell_lon.round(2).astype(str)
    r = np.random.default_rng(SEED)
    ids = np.array(sorted(df.intersection_id.unique()))
    fold = pd.Series(r.permutation(len(ids)) % 5, index=ids)
    size = cell.value_counts()
    load5, area = np.zeros(5), {}
    for c, n in size.items():                      # five areas of similar size, built from weather cells
        j = int(load5.argmin())
        area[c] = j
        load5[j] += n
    RES["unseen"] = {}
    for nm, F in (("five random groups of intersections", df.intersection_id.map(fold)),
                  ("five separate areas (weather cells)", cell.map(area))):
        P = {m: pd.Series(np.nan, index=df.index[te]) for m in ("XGBoost|T", "XGBoost|TV", "XGBoost|TWV", "LogReg|T")}
        each = {m: [] for m in P}
        for j in range(5):
            i = te & (F == j)
            for m in P:
                kind, s = m.split("|")
                f = sets[s]
                q = tr & (F != j)
                u = (xgb_fit(X.loc[q, f], df.y[q], X.loc[va & (F != j), f], df.y[va & (F != j)]) if kind == "XGBoost"
                     else lr_fit(X.loc[q, f], df.y[q]))
                p = u.predict_proba(X.loc[i, f])[:, 1]
                each[m].append(auc_ap(df.y[i].values, p)[0, 0])
                P[m][df.index[i]] = p
        RES["unseen"][nm] = each
        say(f"  {nm}: AUC on held-out group, mean (lowest to highest)")
        say("       " + "   ".join(f"{m.replace('|', ' ')} {np.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})"
                                   for m, v in each.items()))


def tuned(df, X, sets, W):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    head("12. OTHER MODELS, TUNED ON 2023")
    tr, va, te = df.year <= 2022, df.year == 2023, df.year >= 2024
    yt, yv, ys = df.y[tr], df.y[va], df.y[te].values
    grid = {
        "LogReg": [dict(C_=c) for c in (.01, .1, 1, 10)],
        "Random forest": [dict(max_depth=d, min_samples_leaf=l, max_features=f) for d in (4, 6, 10, 16)
                          for l in (10, 30) for f in ("sqrt", .5)],
        "Neural network": [dict(hidden_layer_sizes=h, alpha=a) for h in ((8,), (32,), (32, 16)) for a in (.001, .1, 1.)],
        "XGBoost": [dict(max_depth=d, min_child_weight=w, reg_lambda=l) for d in (2, 3, 4, 6) for w in (5, 30)
                    for l in (1, 10)]}
    if QUICK:
        grid = {k: v[:2] for k, v in grid.items()}
    RES["tuned"], base = {}, {}
    for s in ("T", "TV", "TWV"):
        f = sets[s]
        for nm, G in grid.items():
            best = None
            for g in G:
                if nm == "LogReg":
                    m = lr_fit(X.loc[tr, f], yt, **g)
                elif nm == "XGBoost":
                    m = xgb_fit(X.loc[tr, f], yt, X.loc[va, f], yv, **g)
                elif nm == "Random forest":
                    m = Scaled(RandomForestClassifier(300, class_weight="balanced_subsample", random_state=SEED,
                                                      n_jobs=4, **g)).fit(X.loc[tr, f], yt)
                else:
                    m = Scaled(MLPClassifier(max_iter=150, random_state=SEED, batch_size=256, **g)).fit(X.loc[tr, f], yt)
                v = auc_ap(yv, m.predict_proba(X.loc[va, f])[:, 1])[0, 0]
                if best is None or v > best[0]:
                    best = (v, g, m.predict_proba(X.loc[te, f])[:, 1])
            v, g, p = best
            e, b = auc_ap(ys, p)[0], auc_ap(ys, p, W)
            base[(s, nm)] = b[:, 0]
            RES["tuned"][f"{nm}|{s}"] = {"val": v, "params": str(g), "auc": e[0], "auc_ci": ci(b[:, 0]), "ap": e[1],
                                         "ap_ci": ci(b[:, 1]), "tried": len(G)}
            say(f"      {s:<4} {nm:<15} test AUC {f3(e[0], ci(b[:, 0]))}   AP {f3(e[1], ci(b[:, 1]))}   "
                f"2023 AUC {v:.3f}   best of {len(G)}: {g}")


# ------------------------------------------------- 13. derived vs recorded
def agreement():
    head("13. DO THE DERIVED CONDITIONS AGREE WITH THE CRASH RECORDS?")
    c = pd.read_parquet(C.INTERIM / "cases_final.parquet")
    cells = pd.read_parquet(C.INTERIM / "intersection_cells.parquet")
    wx = pd.read_parquet(C.INTERIM / "weather_hourly.parquet")
    wx["time"] = pd.to_datetime(wx.time, utc=True)
    for d in (cells, wx):
        d["ck"] = d.cell_lat.round(2).astype(str) + "_" + d.cell_lon.round(2).astype(str)
    wx = wx[["ck", "time", "precipitation", "precip_lag_3h", "road_surface_derived", "light_condition_derived",
             "atmospheric_derived"]].sort_values(["ck", "time"])
    wx["p_next"] = wx.groupby("ck").precipitation.shift(-1)
    c["hour_utc"] = pd.to_datetime(c.hour_utc, utc=True)
    n0 = len(c)
    c = c.merge(cells[["intersection_id", "ck"]], on="intersection_id", how="left").merge(
        wx, left_on=["ck", "hour_utc"], right_on=["ck", "time"], how="left")
    surf = pd.read_csv(C.RAW / "road_surface_cond.csv", low_memory=False)
    atm = pd.read_csv(C.RAW / "atmospheric_cond.csv", low_memory=False)
    sq = "SURFACE_COND_SEQ"
    s1 = (surf.sort_values(["ACCIDENT_NO", sq]) if sq in surf else surf).drop_duplicates("ACCIDENT_NO")
    c = c.merge(s1[["ACCIDENT_NO", "SURFACE_COND"]], on="ACCIDENT_NO", how="left")
    g = atm.groupby("ACCIDENT_NO").ATMOSPH_COND
    c = c.merge(pd.DataFrame({"raining": g.apply(lambda v: (v == 2).any()), "known": g.apply(lambda v: (v != 9).any())})
                .reset_index(), on="ACCIDENT_NO", how="left")
    say(f"  crashes {n0:,} (each crash compared once; rows after joins {len(c):,}); unknown codes left out")
    say("  Recorded surface codes: " + str(c.SURFACE_COND.value_counts(dropna=False).to_dict()))
    say("  Recorded light codes:   " + str(c.LIGHT_CONDITION.value_counts(dropna=False).to_dict()))
    RES["agreement"] = {}
    r = np.random.default_rng(SEED)

    def compare(name, rec, der, labels):
        ok = rec.notna() & der.notna()
        a, b = rec[ok].values, der[ok].values
        T = np.array([[int(((a == i) & (b == j)).sum()) for j in labels] for i in labels])
        ia, ib = pd.Categorical(a, labels).codes, pd.Categorical(b, labels).codes
        k = len(labels)
        bo = [kappa(np.bincount(ia[q] * k + ib[q], minlength=k * k).reshape(k, k))
              for q in (r.integers(0, len(ia), len(ia)) for _ in range(N_BOOT))]
        po = np.trace(T) / T.sum()
        RES["agreement"][name] = {"labels": labels, "table_rows_recorded": T.tolist(), "n": int(T.sum()),
                                  "agree": po, "kappa": kappa(T), "kappa_ci": ci(bo)}
        say(f"  {name}: n = {T.sum():,}   agreement {po * 100:.1f}%   kappa {f3(kappa(T), ci(bo))}")
        say("       recorded (rows) by derived (columns): " + " | ".join(labels))
        for i, l in enumerate(labels):
            say(f"         {l:<12}" + "".join(f"{v:>8,}" for v in T[i]) +
                (f"   found {T[i, i] / T[i].sum() * 100:.1f}%" if T[i].sum() else ""))
    srec = c.SURFACE_COND.map({1: "Dry", 2: "Wet"})
    der = pd.Series(np.where(c.road_surface_derived.isna(), None, np.where(c.road_surface_derived == "Dry", "Dry", "Wet")))
    compare("Road surface (derived wet = wet or damp)", srec, der, ["Dry", "Wet"])
    d2 = pd.Series(np.where(c.precipitation.isna(), None, np.where(
        (c.precipitation >= .2) | (c.precip_lag_3h >= .5) | (c.p_next >= .2), "Wet", "Dry")))
    compare("Road surface if rain during the crash hour also counted", srec, d2, ["Dry", "Wet"])
    lrec = c.LIGHT_CONDITION.map({1: "Day", 2: "Dusk/dawn", 3: "Dark", 4: "Dark", 5: "Dark", 6: "Dark"})
    lder = c.light_condition_derived.map({"Day": "Day", "Dusk/Dawn": "Dusk/dawn", "Twilight": "Dusk/dawn", "Night": "Dark"})
    compare("Light (dusk/dawn = sun 0 to -12 degrees)", lrec, lder, ["Day", "Dusk/dawn", "Dark"])
    arec = pd.Series(np.where(c.known.fillna(False).astype(bool), np.where(c.raining.fillna(False).astype(bool), "Rain", "No rain"), None))
    ader = c.atmospheric_derived.map(lambda v: None if pd.isna(v) or v == "Unknown"
                                     else ("Rain" if v in ("Rain", "Drizzle", "Thunderstorm") else "No rain"))
    compare("Atmosphere (raining or not)", arec, ader, ["No rain", "Rain"])


# -------------------------------------------- 14. unmatched crashes, distance
def chi2_p(tab):
    from scipy.stats import chi2_contingency
    t = np.asarray(tab)
    t = t[:, t.sum(0) > 0]
    r = chi2_contingency(t)
    return float(r[1]), float(math.sqrt(r[0] / (t.sum() * (min(t.shape) - 1))))


def unmatched(df, X, sets):
    head("14. THE CRASHES THAT COULD NOT BE MATCHED")
    a = pd.read_parquet(C.INTERIM / "cases_final.parquet")
    b = pd.read_parquet(C.INTERIM / "cases_unlocated.parquet")
    say(f"  matched {len(a):,}   unmatched {len(b):,}")
    RES["unmatched"] = {"n": [len(a), len(b)]}
    for d in (a, b):
        d["year"] = pd.to_datetime(d.datetime_local, utc=True).dt.tz_convert(C.TIMEZONE_LOCAL).dt.year
        d["zone"] = pd.to_numeric(d.speed_zone_clean, errors="coerce").map(
            lambda v: "Unknown" if pd.isna(v) else ("50 or less" if v <= 50 else "60" if v == 60 else "70 or more"))
        ew = np.where(d.LONGITUDE < 144.93, "West", np.where(d.LONGITUDE < 145.03, "Centre", "East"))
        d["area"] = np.where(d.LATITUDE > -37.82, "North ", "South ").astype(object) + ew.astype(object)
        if "LGA_NAME" not in d:
            d["LGA_NAME"] = "?"
    for nm, col in (("year", "year"), ("severity", "severity_label"), ("speed zone", "zone"), ("part of study area", "area"),
                    ("council area", "LGA_NAME")):
        k = sorted(set(a[col].astype(str)) | set(b[col].astype(str)))
        ca, cb = (d[col].astype(str).value_counts().reindex(k, fill_value=0) for d in (a, b))
        p, v = chi2_p([ca.values, cb.values])
        RES["unmatched"][nm] = {"levels": k, "matched": ca.tolist(), "unmatched": cb.tolist(), "p": p, "cramers_v": v}
        say(f"  {nm}: p = {p:.2g}, Cramer's V {v:.3f}")
        rate = (cb / (ca + cb) * 100).sort_values(ascending=False)
        items = [f"{i} {rate[i]:.1f}% of {ca[i] + cb[i]:,}" for i in (k if len(k) < 9 else rate.index[:8])]
        say("       share unmatched: " + "; ".join(items))

    head("15. STRICTER MATCHING DISTANCES")
    a["hour_key"] = pd.to_datetime(a.hour_utc, utc=True)
    dist = a.groupby(["intersection_id", "hour_key"]).match_distance_m.min()
    d = df.copy()
    d["dist"] = [dist.get(k, np.nan) for k in zip(d.intersection_id, d.hour_key)]
    d.loc[d.y == 0, "dist"] = np.nan
    d["rank"] = d.groupby(["intersection_id", "y", "ratio_band"]).cumcount()
    RES["distance"] = {}
    for lim in (10, 20, 30, 50):
        keepc = (d.y == 1) & (d.dist <= lim)
        n = d[keepc].groupby("intersection_id").size()
        i = keepc | ((d.y == 0) & (d["rank"] < d.intersection_id.map(n).fillna(0)))
        _, r1 = or_table(d[i], A1, f"A1 {lim} m", "", False)
        _, r2 = or_table(d[i], A2, f"A2 {lim} m", "", False)
        s = simple_run(df, X, sets, i & (df.year <= 2022), i & (df.year == 2023), i & (df.year >= 2024),
                       names=("XGBoost|T", "XGBoost|TWV"))
        RES["distance"][lim] = {"cases": int(keepc.sum()), "rows": int(i.sum()), "auc": s}
        say(f"  within {lim} m: {int(keepc.sum()):,} crash hours, {int(i.sum()):,} rows")
        say("       A1  " + "  ".join(f"{x} {f3(v[0], v[1:3])}" for x, v in r1["or"].items()))
        say("       A2  " + "  ".join(f"{x} {f3(v[0], v[1:3])}" for x, v in r2["or"].items()))
        say(f"       AUC {show(s)}")


# --------------------------------------------------------- 16. traffic volume
def traffic(df):
    head("16. TRAFFIC COUNTS: COVERAGE AND MISSING HOURS")
    RES["traffic"] = {}
    for yr, s in df.groupby("year"):
        c, k = s[s.y == 1].volume_clean.notna().mean() * 100, s[s.y == 0].volume_clean.notna().mean() * 100
        nd = pd.to_numeric(s.n_detectors, errors="coerce")
        RES["traffic"][int(yr)] = [c, k, float(nd.median()), float((nd >= 24).mean() * 100)]
        say(f"  {yr}   volume present: crash hours {c:5.1f}%  controls {k:5.1f}%   working detectors, median {nd.median():.0f}")
    miss = df.assign(missing=df.volume_clean.isna().astype(int))
    or_table(miss, ["missing", "peak", "night"], "missing", "Is volume missing more often in crash hours?")
    same = df[df.log_volume.notna()]
    or_table(same, A1, "A1 volume rows", "A1 on the rows that have volume")
    d = df.copy()
    typ = np.log1p(pd.to_numeric(d.volume_typical, errors="coerce"))
    d["log_volume"] = d.log_volume.fillna(typ)
    d["vol_missing"] = df.log_volume.isna().astype(int)
    or_table(d, A2 + ["vol_missing"], "A2 filled",
             "A2 with missing volume filled by the site's usual volume for that hour of the week")
    z = df[df.volume_clean == 0]
    say(f"  zero-volume rows: {len(z)}, of which at night {int((z.time_regime == 'Night').sum())}")


# ----------------------------------------------------- 17. source-data checks
def sources():
    head("17. SOURCE CHECKS")
    acc = pd.read_csv(C.RAW / "accident.csv", low_memory=False, usecols=["ACCIDENT_NO", "ACCIDENT_DATE"])
    nod = pd.read_csv(C.RAW / "node.csv", low_memory=False, usecols=["ACCIDENT_NO"])
    dt = pd.to_datetime(acc.ACCIDENT_DATE, errors="coerce")
    m = ~acc.ACCIDENT_NO.isin(set(nod.ACCIDENT_NO))
    say(f"  crash file: {len(acc):,} crashes, {dt.min():%Y-%m-%d} to {dt.max():%Y-%m-%d}; "
        f"{int(m.sum())} without a node, dated {dt[m].min():%Y-%m-%d} to {dt[m].max():%Y-%m-%d}")
    say("       without a node, by month: " + str(dt[m].dt.strftime("%Y-%m").value_counts().head(4).to_dict()))
    q = dt[dt.dt.year >= 2024].dt.to_period("Q").value_counts().sort_index()
    say("       crashes in Victoria by quarter: " + "  ".join(f"{k} {v:,}" for k, v in q.items()))
    veh = pd.read_csv(C.RAW / "vehicle.csv", low_memory=False, usecols=["ACCIDENT_NO", "TRAFFIC_CONTROL"])
    anyv = set(veh.ACCIDENT_NO[veh.TRAFFIC_CONTROL.isin(C.SIGNAL_CONTROL_CODES)])
    s = pd.read_parquet(C.INTERIM / "crashes_study_area.parquet",
                        columns=["ACCIDENT_NO", "is_intersection", "is_signal_controlled", "traffic_control"])
    s = s[s.is_intersection]
    e = s[s.is_signal_controlled]
    n_any = int(s.ACCIDENT_NO.isin(anyv).sum())
    say(f"  eligible crashes by our rule {len(e):,}, if any vehicle records signals {n_any:,} (+{n_any - len(e)}); "
        f"codes {e.traffic_control.value_counts().to_dict()}")
    RES["sources"] = {"no_node": int(m.sum()), "eligible": len(e), "eligible_any": n_any,
                      "codes": {str(k): int(v) for k, v in e.traffic_control.value_counts().items()},
                      "quarters": {str(k): int(v) for k, v in q.items()}}

    say("")
    say("  Which weather model did Open-Meteo's default give us? (needs internet; share of hours that match)")
    wx = pd.read_parquet(C.INTERIM / "weather_hourly.parquet")
    wx["time"] = pd.to_datetime(wx.time, utc=True)
    wx = wx[np.isclose(wx.cell_lat, -37.8) & np.isclose(wx.cell_lon, 145.0)].set_index("time")
    vs = ["temperature_2m", "precipitation", "relative_humidity_2m", "wind_speed_10m", "wind_gusts_10m", "cloud_cover"]
    RES["weather_source"] = {}
    for d0, d1 in (("2018-06-04", "2018-06-10"), ("2023-06-05", "2023-06-11"), ("2025-06-02", "2025-06-08")):
        for mod in ("best_match", "ecmwf_ifs", "era5_seamless", "era5_land", "era5"):
            u = ("https://archive-api.open-meteo.com/v1/archive?latitude=-37.8&longitude=145.0"
                 f"&start_date={d0}&end_date={d1}&hourly={','.join(vs)}&timezone=UTC&models={mod}")
            try:
                with urllib.request.urlopen(u, timeout=60) as r:
                    h = pd.DataFrame(json.load(r)["hourly"])
                h.index = pd.to_datetime(h.time, utc=True)
                w = wx.reindex(h.index)
                z = {v: (float(np.isclose(pd.to_numeric(h[v], errors="coerce"), w[v], atol=.051).mean() * 100)
                         if v in h and h[v].notna().any() else None) for v in vs}
                RES["weather_source"][f"{d0}|{mod}"] = z
                say(f"      {d0[:4]} {mod:<14}" + "  ".join(
                    f"{v.split('_')[0] if v != 'wind_gusts_10m' else 'gusts'} {'n/a' if z[v] is None else format(z[v], '.0f') + '%'}"
                    for v in vs))
            except Exception as ex:
                say(f"      {d0[:4]} {mod:<14}not available ({str(ex)[:60]})")
            time.sleep(1)


def main():
    import sklearn, statsmodels, xgboost
    say("STEP 11 - REVISION ANALYSIS" + ("   *** QUICK TRIAL RUN, NOT FOR THE PAPER ***" if QUICK else ""))
    RES["versions"] = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                       "scikit-learn": sklearn.__version__, "statsmodels": statsmodels.__version__,
                       "xgboost": xgboost.__version__, "seed": SEED, "resamples": [N_BOOT, N_BOOT_OR]}
    say("  " + "   ".join(f"{k} {v}" for k, v in RES["versions"].items()))
    df = load()
    save()
    X, sets, W = None, None, None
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
    run("descriptive", descriptive, df)
    run("odds ratios", odds, df)
    got = run("models", models, df)
    if got:
        X, sets, W = got
        run("ratios", ratios, df, X, sets, W)
        run("year by year", by_year, df, X, sets)
        run("selection", selection, df, X, sets)
        run("tuned models", tuned, df, X, sets, W)
    run("agreement", agreement)
    if got:
        run("unmatched and distance", unmatched, df, X, sets)
    run("traffic", traffic, df)
    run("sources", sources)
    head("FINISHED")
    say(f"  sections with a problem: {', '.join(failed) if failed else 'none'}")
    save()
    print("\nResults are in outputs\\summaries:")
    print("   step11_revision_analysis.txt")
    print("   step11_revision_results.json")


if __name__ == "__main__":
    main()
