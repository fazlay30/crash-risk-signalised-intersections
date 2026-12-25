"""
06_attach_weather.py — fetches hourly weather and derives the
environmental features.

Three things verified earlier shape how this works:

  1. Open-Meteo returns a FIXED UTC+10 offset even when asked for
     Australia/Melbourne, so it does not apply daylight saving. All
     requests are therefore made in UTC and joined on UTC.
  2. Visibility is accepted but returns null on the archive endpoint,
     so it is not requested and the low-visibility flag is not built.
  3. The weather grid (ECMWF IFS, about 9 km) is coarse, so intersections a few
     kilometres apart share a cell. Weather is fetched once per grid
     cell, not once per intersection.

Light condition and road surface state are DERIVED here rather than read
from the crash record, because the crash record only has them where a
crash occurred.

    python src/06_attach_weather.py
"""

import json
import time
import warnings
import urllib.request
import urllib.error
import numpy as np
import pandas as pd
import config as C

warnings.filterwarnings("ignore")
log = []
def say(m=""):
    print(m); log.append(m)


ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "precipitation", "relative_humidity_2m",
          "wind_speed_10m", "wind_gusts_10m", "cloud_cover",
          "weather_code", "is_day"]

CACHE = C.INTERIM / "weather_cache"
CACHE.mkdir(parents=True, exist_ok=True)


def load(stem):
    p = C.INTERIM / f"{stem}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.read_csv(C.INTERIM / f"{stem}.csv")


def fetch(lat, lon, d0, d1, tries=4):
    """One request, cached to disk. Always UTC."""
    key = CACHE / f"{lat:.3f}_{lon:.3f}_{d0}_{d1}.json"
    if key.exists():
        return json.loads(key.read_text())
    url = (f"{ARCHIVE}?latitude={lat}&longitude={lon}"
           f"&start_date={d0}&end_date={d1}"
           f"&hourly={','.join(HOURLY)}&timezone=UTC")
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = json.load(r)
            key.write_text(json.dumps(data))
            return data
        except Exception as e:
            if a == tries - 1:
                raise
            time.sleep(5 * (a + 1))


def solar_elevation(dt_utc, lat, lon):
    """Solar elevation in degrees (NOAA approximation, vectorised)."""
    d = dt_utc.dt.dayofyear.values.astype(float)
    h = dt_utc.dt.hour.values + dt_utc.dt.minute.values / 60.0
    g = np.radians((360 / 365.25) * (d - 81))
    decl = np.radians(23.44) * np.sin(g)
    eot = 9.87 * np.sin(2 * g) - 7.53 * np.cos(g) - 1.5 * np.sin(g)   # minutes
    solar_time = h + lon / 15.0 + eot / 60.0
    ha = np.radians(15.0 * (solar_time - 12.0))
    la = np.radians(lat)
    sin_el = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(sin_el, -1, 1)))


def main():
    say("=" * 70)
    say("STEP 6 — WEATHER")
    say("=" * 70)

    cases = load("cases_final")
    inters = load("intersections_signalised")

    # only intersections that carry a case need weather: controls are
    # generated at those same intersections
    used = set(cases.intersection_id.unique())
    sites = inters[inters.intersection_id.isin(used)].copy()
    say(f"cases                        : {len(cases):,}")
    say(f"intersections needing weather: {len(sites):,}")
    say("")

    # ---------- 1. group into grid cells ----------
    say("1. GROUPING INTERSECTIONS INTO WEATHER GRID CELLS")
    sites["cell_lat"] = (sites.latitude / 0.1).round() * 0.1
    sites["cell_lon"] = (sites.longitude / 0.1).round() * 0.1
    cells = sites.groupby(["cell_lat", "cell_lon"]).size().reset_index(name="n")
    say(f"    distinct 0.1 degree cells: {len(cells)}")
    for _, r in cells.iterrows():
        say(f"      ({r.cell_lat:+.2f}, {r.cell_lon:.2f})  {int(r.n):>5,} intersections")
    say("")
    say("    Verification showed the archive resolves nearby points to the same")
    say("    underlying grid cell, so this is a small number of requests, not")
    say("    one per intersection.")
    say("")

    # ---------- 2. fetch ----------
    y0 = int(C.PERIOD_START[:4])
    y1 = int(C.PERIOD_END[:4])
    say(f"2. FETCHING HOURLY WEATHER IN UTC, {y0} to {y1}")
    say("    (cached to disk; re-running is free)")
    frames = []
    for _, r in cells.iterrows():
        for yr in range(y0, y1 + 1):
            d0, d1 = f"{yr}-01-01", f"{yr}-12-31"
            data = fetch(round(r.cell_lat, 3), round(r.cell_lon, 3), d0, d1)
            h = data["hourly"]
            f = pd.DataFrame(h)
            f["cell_lat"] = r.cell_lat
            f["cell_lon"] = r.cell_lon
            frames.append(f)
        say(f"    cell ({r.cell_lat:+.2f}, {r.cell_lon:.2f}) done")
    wx = pd.concat(frames, ignore_index=True)
    wx["time"] = pd.to_datetime(wx["time"], utc=True)
    say(f"    hourly rows retrieved: {len(wx):,}")
    say("")

    # ---------- 3. completeness ----------
    say("3. COMPLETENESS CHECK")
    for v in HOURLY:
        miss = wx[v].isna().mean() * 100
        flag = "" if miss < 1 else "   <-- CHECK"
        say(f"    {v:<22} missing {miss:5.2f}%{flag}")
    say("")

    # ---------- 4. derived features ----------
    say("4. DERIVING FEATURES")
    wx = wx.sort_values(["cell_lat", "cell_lon", "time"])
    g = wx.groupby(["cell_lat", "cell_lon"])["precipitation"]
    for k in (1, 3, 6):
        wx[f"precip_lag_{k}h"] = g.rolling(k, min_periods=1).sum().reset_index(level=[0, 1], drop=True)
    say("    lagged precipitation over 1, 3 and 6 hours")

    wx["heavy_rain"] = wx.precipitation >= 2.5
    wx["strong_wind"] = wx.wind_gusts_10m >= 40.0
    say("    heavy rain (>=2.5 mm/h) and strong wind (gusts >=40 km/h) flags")

    # road surface state, derived
    wx["road_surface_derived"] = np.select(
        [wx.precipitation >= 0.2,
         wx.precip_lag_3h >= 0.5],
        ["Wet", "Damp"], default="Dry")
    say("    road surface state from precipitation and 3-hour lag")

    # atmospheric condition from WMO weather code
    def wmo(c):
        if pd.isna(c): return "Unknown"
        c = int(c)
        if c == 0: return "Clear"
        if c in (1, 2, 3): return "Cloudy"
        if c in (45, 48): return "Fog"
        if c in (51, 53, 55, 56, 57): return "Drizzle"
        if c in (61, 63, 65, 66, 67, 80, 81, 82): return "Rain"
        if c in (71, 73, 75, 77, 85, 86): return "Snow"
        if c in (95, 96, 99): return "Thunderstorm"
        return "Other"
    wx["atmospheric_derived"] = wx.weather_code.map(wmo)
    say("    atmospheric condition from WMO weather code")

    # light condition from solar elevation
    el = solar_elevation(wx.time, wx.cell_lat.values, wx.cell_lon.values)
    wx["solar_elevation"] = el
    wx["light_condition_derived"] = np.select(
        [el > 0, el > -6, el > -12],
        ["Day", "Dusk/Dawn", "Twilight"], default="Night")
    say("    light condition from solar elevation")
    say("")

    say("    derived distributions:")
    for col in ["road_surface_derived", "atmospheric_derived", "light_condition_derived"]:
        say(f"      {col}:")
        for k, v in wx[col].value_counts().head(6).items():
            say(f"        {str(k):<14} {v:>8,}  ({v/len(wx)*100:4.1f}%)")
    say("")

    # ---------- 5. save ----------
    keep = (["time", "cell_lat", "cell_lon"] + HOURLY +
            ["precip_lag_1h", "precip_lag_3h", "precip_lag_6h",
             "heavy_rain", "strong_wind", "road_surface_derived",
             "atmospheric_derived", "light_condition_derived", "solar_elevation"])
    out = C.INTERIM / "weather_hourly.parquet"
    try:
        wx[keep].to_parquet(out, index=False)
        sites[["intersection_id", "cell_lat", "cell_lon"]].to_parquet(
            C.INTERIM / "intersection_cells.parquet", index=False)
    except Exception:
        out = C.INTERIM / "weather_hourly.csv"
        wx[keep].to_csv(out, index=False)
        sites[["intersection_id", "cell_lat", "cell_lon"]].to_csv(
            C.INTERIM / "intersection_cells.csv", index=False)
    say(f"Saved: {out.name}  ({len(wx):,} rows)")
    say("Saved: intersection_cells  (maps each intersection to its grid cell)")

    s = C.SUMMARIES / "step06_weather.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
