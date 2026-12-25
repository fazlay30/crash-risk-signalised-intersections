"""
14_export_analysis_table.py - writes the corrected analysis table as one CSV file.

The table has one row per intersection-hour, 21,095 in all, after every
correction made in steps 11 and 12: crash hours counted once, surplus controls
removed, the four rows without weather filled, and faulty traffic counts blanked.
Only the columns the paper uses are kept. Crash numbers, injury severity,
person and vehicle details, coordinates and road attributes are left out.

    python src/14_export_analysis_table.py

Writes dataset/analysis_table.csv. See dataset/README.md for the columns.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

spec = importlib.util.spec_from_file_location("step12", Path(__file__).with_name("12_volume_and_final_checks.py"))
s12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s12)


def main():
    df = s12.zeros(s12.recover(s12.m.load()))
    whole = lambda x: x.round().astype("Int64")
    out = pd.DataFrame({
        "crash": df.y,
        "control_number": df.ratio_band,
        "intersection_id": df.intersection_id,
        "site_no": df.site_no,
        "weather_cell_lat": df.cell_lat.round(1),
        "weather_cell_lon": df.cell_lon.round(1),
        "datetime_local": df.t_local.map(lambda t: t.isoformat()),
        "split": np.select([df.year <= 2022, df.year == 2023], ["train", "validation"], "test"),
        "month": df.t_local.dt.month,
        "day_of_week": df.day_of_week,
        "is_weekend": df.is_weekend.astype(int),
        "hour": df.t_local.dt.hour,
        "time_period": df.time_regime,
        "temperature_c": df.temperature_2m,
        "precipitation_mm": df.precipitation,
        "precipitation_3h_mm": df.precip_lag_3h.round(4),
        "precipitation_6h_mm": df.precip_lag_6h.round(4),
        "humidity_pct": df.relative_humidity_2m,
        "wind_speed_kmh": df.wind_speed_10m,
        "wind_gusts_kmh": df.wind_gusts_10m,
        "cloud_cover_pct": df.cloud_cover,
        "heavy_rain": df.heavy_rain.astype(int),
        "strong_wind": df.strong_wind.astype(int),
        "solar_elevation_deg": df.solar_elevation.round(5),
        "road_surface": df.road_surface_derived,
        "light_condition": df.light_condition_derived,
        "atmospheric_condition": df.atmospheric_derived,
        "volume": whole(df.volume_clean),
        "volume_previous_hour": whole(np.expm1(df.log_volume_prev)),
    })
    assert not out.duplicated(["intersection_id", "datetime_local"]).any()
    assert out.drop(columns=["volume", "volume_previous_hour"]).notna().all().all()
    folder = C.ROOT / "dataset"
    folder.mkdir(exist_ok=True)
    out.to_csv(folder / "analysis_table.csv", index=False, encoding="utf-8")
    print(f"\nsaved {folder / 'analysis_table.csv'}: {len(out):,} rows, {len(out.columns)} columns")


if __name__ == "__main__":
    main()
