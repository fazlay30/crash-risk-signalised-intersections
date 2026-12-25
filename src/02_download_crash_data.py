"""
02_download_crash_data.py — fetches the seven crash tables.

Downloads into data/raw/ and never touches them again. If a file is
already there it is skipped, so re-running is safe and cheap.

    python src/02_download_crash_data.py
"""

import sys
import urllib.request
from config import RAW, SUMMARIES

BASE = ("https://opendata.transport.vic.gov.au/dataset/"
        "bb77800e-1857-4edc-bf9e-e188437a1c8e/resource")

FILES = {
    "accident.csv":          "20772c1a-8b19-424a-a733-eb84f725f611",
    "node.csv":              "466fd3b5-201b-42b5-b10d-e926324fa215",
    "person.csv":            "60c8fc0c-2806-40f3-bb33-5c52691120e8",
    "vehicle.csv":           "6d0b21f7-583a-4991-a168-f15a70c13ec4",
    "road_surface_cond.csv": "17965f05-2dda-4351-b32c-67038c74b6b3",
    "atmospheric_cond.csv":  "27986d89-f1fd-4f35-880a-d5be0deaa741",
    "accident_location.csv": "e1beb92b-5836-448a-9769-e7aa6a9e7413",
}


def main():
    lines = ["CRASH DATA DOWNLOAD", "=" * 62]
    for fname, rid in FILES.items():
        dest = RAW / fname
        if dest.exists():
            msg = f"  [skip] {fname:<24} already present ({dest.stat().st_size:,} bytes)"
            print(msg); lines.append(msg); continue
        url = f"{BASE}/{rid}/download/{fname}"
        print(f"  [get ] {fname:<24} downloading ...", end=" ", flush=True)
        try:
            urllib.request.urlretrieve(url, dest)
            size = dest.stat().st_size
            print(f"{size:,} bytes")
            lines.append(f"  [ok  ] {fname:<24} {size:,} bytes")
        except Exception as e:
            print("FAILED")
            lines.append(f"  [FAIL] {fname:<24} {e}")

    out = SUMMARIES / "step02_download.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSummary written to {out}")


if __name__ == "__main__":
    main()
