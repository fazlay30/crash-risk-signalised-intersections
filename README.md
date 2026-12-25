# Crash Risk Assessment at Signalised Intersections Using Open Data

Code, derived analysis table and results for the paper *Crash Risk Assessment at Signalised Intersections Using Open Data*, ICETE 2027 (paper 5208), by Md Fazlay Rabbi, Giok Han Anies Hannawati Lo and Mohammad Tahidul Islam, School of IT and Engineering, Melbourne Institute of Technology.

The study asks how well openly published data can separate crash hours from other hours at the same signalised intersection in metropolitan Melbourne. It is a retrospective assessment, not a crash forecasting tool.

## What is here

| Folder | Contents |
|---|---|
| `src/` | The numbered scripts, and `config.py` with every setting (study area, dates, thresholds, random seed) |
| `dataset/` | The derived analysis table (`analysis_table.csv`, 21,095 rows) and a description of every column |
| `outputs/summaries/` | The text and JSON results written when the scripts were run |
| `outputs/figures/` | Figs. 2 to 5 of the paper |

The final results in the paper are in `outputs/summaries/step12_final_checks.txt` and `step12_final_results.json`.

## Set up

The final analysis was run with Python 3.11. In a new environment:

```
pip install -r requirements.txt
python src/01_check_setup.py
```

## Quick start: repeat the main results without any downloads

```
python src/15_reproduce_from_table.py
```

This reads `dataset/analysis_table.csv` and repeats Figs. 3 to 5 (as numbers) and Tables VIII to XI in about 5 minutes. The odds ratios and the logistic regression results match the paper exactly. **The XGBoost results can differ slightly between operating systems**, even with the same versions and random seed. The paper's values come from Windows. On Linux the AUC values changed by up to 0.006 (time only: 0.649 instead of 0.647), and the conclusions stayed the same. The Linux results are in `outputs/summaries/step15_from_table.txt`.

## Run order from the raw data

| Script | What it does |
|---|---|
| `02_download_crash_data.py` | Downloads the seven crash tables |
| `03_prepare_crash_data.py` | Cleans the crash records and keeps the study area and period |
| `04_build_intersections.py` | Builds the intersection table from OpenStreetMap |
| `05_match_crashes.py` | Measures the distance from each crash to its nearest intersection |
| `05b_refine_matching.py`, `05c_final_matching.py` | Compare matching rules and distances (exploratory) |
| `08a_scats_sites.py` | Matches the VicRoads signal register to the intersections. **Run this before 05d** |
| `05d_define_cases.py` | Defines the final cases |
| `06_attach_weather.py` | Downloads hourly weather and derives road surface and light |
| `07_build_analysis_table.py` | Samples the control hours and builds the analysis table |
| `08b_extract_volume.py` | Downloads and extracts the traffic counts (more than 10 GB of downloads) |
| `08c_attach_volume.py` | Adds hourly traffic volume to the analysis table |
| `12_volume_and_final_checks.py` | Runs the full analysis reported in the paper. It uses `11_revision_analysis.py`, which must be in the same folder |
| `14_export_analysis_table.py` | Writes the corrected analysis table to `dataset/analysis_table.csv` |
| `15_reproduce_from_table.py` | Repeats the main results from that table alone |
| `hist_export.py` | Writes the counts behind Fig. 2 |
| `13_make_figures.py` | Draws Figs. 2 to 5. Works without any raw data |

## Data

The derived analysis table is in `dataset/`. The raw data are not copied here. The scripts download them from the publishers:

| Data | Publisher | Licence |
|---|---|---|
| [Victoria road crash data](https://discover.data.vic.gov.au/dataset/victoria-road-crash-data) | Department of Transport and Planning, Victoria | CC BY 4.0 |
| [Traffic signal volume data (SCATS)](https://opendata.transport.vic.gov.au/dataset/traffic-signal-volume-data) | Department of Transport and Planning, Victoria | CC BY 4.0 |
| [Traffic lights register](https://vicroadsopendata-vicroadsmaps.opendata.arcgis.com/datasets/vicroadsmaps::traffic-lights) | Department of Transport and Planning, Victoria | See the publisher's page |
| [Historical weather](https://open-meteo.com/en/docs/historical-weather-api) | Open-Meteo.com, based on the ECMWF IFS | CC BY 4.0 |
| Road network | © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) | ODbL |

**A new download of the raw data will not match the paper exactly.** The table in `dataset/` keeps the version that was used. The data used in the paper were downloaded on 21 September 2026, and the publishers update them. For example, crash records for October to December 2025 were incomplete at that time and have since been extended.

## Notes on the recorded outputs

- The summaries for steps 2 to 8 were written by the original runs. Some use earlier wording. For example, step 6 calls the weather grid "ERA5", but the values follow the ECMWF IFS, as the paper explains.
- Step 7 lists 4,223 crash records and 16,892 controls. Four hours held two crashes each, so the final analysis uses 4,219 unique crash hours and 16,876 controls.
- In step 8a, the "10" refers to ten register sites that shared five intersections. The nearer site was kept for each.

## Use of AI tools

Claude (Anthropic) was used to assist with generating and debugging the code and preparing the figures. The authors reviewed the output and take full responsibility for it.

## Licence

The code is released under the MIT License (see `LICENSE`). The derived analysis table is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with credit to the sources listed in `dataset/README.md`. The raw data remain under their publishers' licences.
