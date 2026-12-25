"""
15_reproduce_from_table.py - reproduces the paper's main results from the shared table alone.

No downloads are needed. It reads dataset/analysis_table.csv and repeats the
case-control contrast (Fig. 3), the wet-surface odds ratios by traffic volume
(Fig. 4), the conditional logistic regression (Table VIII), the models (Tables IX
to XI) and the feature contributions (Fig. 5).

    python src/15_reproduce_from_table.py            about 5 minutes
    python src/15_reproduce_from_table.py --quick    short trial run (rough intervals)

Prints the results and saves them to outputs/summaries/step15_from_table.txt.
Compare them with outputs/summaries/step12_final_checks.txt. Everything except
the XGBoost results should match exactly. XGBoost can give slightly different
results on different operating systems, even with the same versions and seed.
The paper's values come from Windows. The recorded step15_from_table.txt comes
from Linux, where the AUC values changed by up to 0.006.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

spec = importlib.util.spec_from_file_location("step11", Path(__file__).with_name("11_revision_analysis.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

NAMES = {"time_period": "time_regime", "temperature_c": "temperature_2m", "precipitation_mm": "precipitation",
         "precipitation_3h_mm": "precip_lag_3h", "precipitation_6h_mm": "precip_lag_6h",
         "humidity_pct": "relative_humidity_2m", "wind_speed_kmh": "wind_speed_10m", "wind_gusts_kmh": "wind_gusts_10m",
         "cloud_cover_pct": "cloud_cover", "solar_elevation_deg": "solar_elevation", "road_surface": "road_surface_derived",
         "light_condition": "light_condition_derived", "atmospheric_condition": "atmospheric_derived"}


def load():
    df = pd.read_csv(C.ROOT / "dataset" / "analysis_table.csv").rename(columns=NAMES)
    df["y"], df["ratio_band"] = df.crash, df.control_number
    df["t_local"] = pd.to_datetime(df.datetime_local, utc=True).dt.tz_convert(C.TIMEZONE_LOCAL)
    df["year"], df["day"] = df.t_local.dt.year, df.t_local.dt.strftime("%Y-%m-%d")
    df["is_weekend"] = df.is_weekend.astype(bool)
    for c in ("heavy_rain", "strong_wind"):
        df[c] = df[c].astype(bool)
    for c, period in (("hour", 24), ("month", 12)):
        a = 2 * np.pi * df[c] / period
        df[f"{c}_sin"], df[f"{c}_cos"] = np.sin(a), np.cos(a)
    df["volume_clean"] = df.volume.astype(float)
    df["log_volume"], df["log_volume_prev"] = np.log1p(df.volume_clean), np.log1p(df.volume_previous_hour.astype(float))
    df["peak"], df["night"] = (df.time_regime == "Peak").astype(int), (df.time_regime == "Night").astype(int)
    df["wet"] = (df.road_surface_derived != "Dry").astype(int)
    return df


def main():
    df = load()
    m.say(f"{len(df):,} rows: {int(df.y.sum()):,} crash hours and {int((df.y == 0).sum()):,} controls "
          f"at {df.intersection_id.nunique():,} intersections")
    m.descriptive(df)
    m.odds(df)
    m.models(df)
    out = C.SUMMARIES / "step15_from_table.txt"
    out.write_text("\n".join(m.LOG), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
