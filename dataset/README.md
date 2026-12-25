# Derived analysis table

`analysis_table.csv` is the table behind the main results of the paper. It combines the open crash, traffic signal, weather and map data into one row per intersection-hour, after all corrections.

- **21,095 rows:** 4,219 crash hours and 16,876 control hours at 1,014 signalised intersections in metropolitan Melbourne
- **29 columns**, comma-separated, UTF-8, about 3.2 MB
- **Period:** January 2018 to December 2025, without March 2020 to December 2021

To repeat the main results from this table alone, run `python src/15_reproduce_from_table.py`.

## Columns

| Column | Meaning |
|---|---|
| `crash` | 1 = a crash was recorded at the intersection in this hour, 0 = control hour |
| `control_number` | 0 for a crash hour, 1 to 4 for its controls. Keep crash hours and values up to k to get the 1:k dataset |
| `intersection_id` | This study's own number for the intersection. It is the matching stratum, not a model feature |
| `site_no` | VicRoads and SCATS signal site number |
| `weather_cell_lat`, `weather_cell_lon` | Centre of the 0.1 degree weather cell, not the location of the intersection |
| `datetime_local` | Start of the hour, Melbourne time with its UTC offset |
| `split` | `train` (2018 to 2022), `validation` (2023) or `test` (2024 to 2025) |
| `month` | 1 to 12 |
| `day_of_week` | 0 = Monday to 6 = Sunday |
| `is_weekend` | 1 = Saturday or Sunday |
| `hour` | 0 to 23, local time |
| `time_period` | `Peak` (07:00–09:59 and 16:00–18:59), `Night` (22:00–05:59) or `Off-peak`, on every day of the week |
| `temperature_c` | Air temperature, °C |
| `precipitation_mm` | Precipitation in the hour before the start time, mm |
| `precipitation_3h_mm`, `precipitation_6h_mm` | Precipitation in the 3 and 6 hours before the start time, mm |
| `humidity_pct` | Relative humidity, % |
| `wind_speed_kmh`, `wind_gusts_kmh` | Wind speed and gusts at 10 m, km/h |
| `cloud_cover_pct` | Cloud cover, % |
| `heavy_rain` | 1 = `precipitation_mm` of 2.5 or more |
| `strong_wind` | 1 = `wind_gusts_kmh` of 40 or more |
| `solar_elevation_deg` | Height of the sun above the horizon, degrees. Negative = below the horizon |
| `road_surface` | `Wet` = 0.2 mm or more in the last hour, `Damp` = 0.5 mm or more in the last 3 hours, otherwise `Dry` |
| `light_condition` | From solar elevation: `Day` above 0°, `Dusk/Dawn` 0 to −6°, `Twilight` −6 to −12°, `Night` below −12° |
| `atmospheric_condition` | From the WMO weather code: `Clear`, `Cloudy`, `Drizzle` or `Rain` |
| `volume` | Vehicles counted by the signal detectors in the same hour. Blank in 890 rows without a usable count |
| `volume_previous_hour` | The same for the hour before. Blank in 888 rows |

Road surface, light and atmospheric condition are **derived** from weather and the position of the sun for every row. They are not the conditions recorded by police, which exist only for crashes.

## Before you use it

- One in five rows is a crash hour because of the 1:4 sampling. This is **not** the real crash frequency.
- A blank volume means that no usable count exists, not that there was no traffic. Faulty zero counts are also blank.
- The weather values come from a weather model, not from instruments at the intersection.

## What was left out

Crash numbers, injury severity, person and vehicle details, intersection coordinates and road attributes are not in the table.

## Sources and credit

- Crash data and traffic signal volume data: Department of Transport and Planning, Victoria (CC BY 4.0). Changes were made: the records were filtered, matched, sampled and combined.
- Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), based on the ECMWF IFS. Changes were made: hourly values were matched to intersections and used to derive further columns.
- Intersections were identified with map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) (ODbL) and the VicRoads traffic lights register.

The table is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite the paper and credit the sources above.
