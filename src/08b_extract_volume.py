"""
08b_extract_volume.py — downloads the SCATS archives and extracts hourly
volume for the study-area sites only.

Structure of the source, verified against a real file:
    one CSV per day, named VSDATA_YYYYMMDD.csv
    one row per (site, date, detector)
    columns NB_SCATS_SITE, QT_INTERVAL_COUNT, NB_DETECTOR,
            V00..V95   (96 fifteen-minute counts, V00 = 00:00-00:15)
            NM_REGION, CT_RECORDS, QT_VOLUME_24HOUR, CT_ALARM_24HOUR

Hourly volume is the sum of four consecutive V columns, summed again
across all detectors at the site. CT_ALARM_24HOUR flags detector-days
with recorded faults; those rows are excluded and the exclusion counted.

The script works one year at a time and saves each year separately, so
it can be stopped and resumed. A year already processed is skipped.

    python src/08b_extract_volume.py           # all study years
    python src/08b_extract_volume.py 2024      # one year only
"""

import io
import sys
import time
import warnings

# The published archives use three different internal formats:
#   2018, 2022, 2023, 2024 - twelve nested monthly zips, stored
#   2019                   - daily CSVs directly, DEFLATE64 compressed
#   2025                   - separate monthly files, deflate
# Python's built-in zipfile cannot decompress DEFLATE64. The inflate64
# package can, and ships pre-built for Windows, so DEFLATE64 entries are
# read raw from the archive and inflated with it.
import zipfile
import zlib
try:
    import inflate64
    _DEFLATE64 = True
except ImportError:      # pragma: no cover
    _DEFLATE64 = False
import urllib.request
import numpy as np
import pandas as pd
import config as C

warnings.filterwarnings("ignore")
log = []
def say(m=""):
    print(m, flush=True); log.append(m)

BASE = ("https://opendata.transport.vic.gov.au/dataset/"
        "331b846b-1e18-415f-a3f3-ce4198d86c82/resource")

# annual archives
ANNUAL = {
    2014: "fef12215-683b-4c5e-8210-5c152036a4d2",
    2015: "3901f85e-45c8-4809-84ad-19f9e980a246",
    2016: "60bf2da1-85c6-4cec-9edc-8dac90a516f8",
    2017: "0514134b-6ec4-48eb-b060-feaaad91581e",
    2018: "8f9d60cd-8ecf-440a-a887-404fcc0ac352",
    2019: "1fb21820-61f8-49fb-925c-8e02a2731fd2",
    2020: "d4622f7a-c1bb-473d-a23c-c5de8be0fe8b",
    2021: "43ee4f6d-08c0-4d58-a0d4-0cd854c6f98a",
    2022: "10c99426-3e3d-4023-96e5-c3131978e37d",
    2023: "513169a9-f51d-4f91-be9f-fe286fab6a11",
    2024: "18e81ae5-ace8-47f2-9e29-529d6614a76a",
}
# 2025 is published monthly
MONTHLY_2025 = {
    1: "9ec59255-c4ae-4fe6-a2f9-a82768b23454", 2: "5ef1dc5c-45fe-4203-93b2-776d6fc9638c",
    3: "8879d52c-da38-4b47-bc9f-c3200fc54ef9", 4: "6eaa7221-b62d-4869-b964-f446a70bf2d4",
    5: "1864e3c1-26c5-4364-b818-51d3ed517a21", 6: "49361f68-dfa6-4c4e-a862-288676c703e2",
    7: "1fdba545-bfc1-4eff-99df-82df6f7765be", 8: "d4f42d84-1c13-4dbd-b6c9-6ff6947f7fc7",
    9: "9bb60e01-67c6-4d29-9967-3d2b42017589", 10: "0e07a36b-df09-486c-8181-3560d4244530",
    11: "82a430dd-a9a7-4654-b414-b484fe74ac1d", 12: "ec871509-a14d-4690-b090-4ccda9fc5d2d",
}
MONTH_NAME = {1: "january", 2: "february", 3: "march", 4: "april", 5: "may", 6: "june",
              7: "july", 8: "august", 9: "september", 10: "october", 11: "november", 12: "december"}

SCATS_DIR = C.RAW / "scats"
SCATS_DIR.mkdir(parents=True, exist_ok=True)
VCOLS = [f"V{i:02d}" for i in range(96)]


def _expected_size(url):
    """Content-Length from a HEAD-style request, or None."""
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


def download(url, dest, max_attempts=12):
    """Resumable download. Survives dropped connections on multi-GB files.

    Downloads to a .part file and uses HTTP Range requests to continue
    from wherever a previous attempt stopped, so a failure costs only the
    bytes still outstanding rather than the whole file.
    """
    part = dest.with_suffix(dest.suffix + ".part")
    total = _expected_size(url)

    # a finished file of the right size needs no work
    if dest.exists() and (total is None or dest.stat().st_size == total):
        if dest.stat().st_size > 1_000_000:
            say(f"      {dest.name} already complete ({dest.stat().st_size/1e9:.2f} GB)")
            return dest
    # a previously "finished" file of the wrong size is a failed download
    if dest.exists() and total is not None and dest.stat().st_size != total:
        say(f"      {dest.name} is incomplete ({dest.stat().st_size/1e9:.2f} of "
            f"{total/1e9:.2f} GB) — resuming")
        dest.rename(part)

    say(f"      downloading {dest.name}"
        + (f" ({total/1e9:.2f} GB)" if total else ""))
    t0 = time.time()

    for attempt in range(1, max_attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        if total is not None and have >= total:
            break
        req = urllib.request.Request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if (have and r.status == 206) else "wb"
                if mode == "wb":
                    have = 0
                with open(part, mode) as f:
                    last = time.time()
                    while True:
                        chunk = r.read(1 << 20)          # 1 MB
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - last > 20:
                            pct = f" ({have/total*100:4.1f}%)" if total else ""
                            say(f"        {have/1e9:.2f} GB{pct}")
                            last = time.time()
        except Exception as e:
            wait = min(30, 3 * attempt)
            say(f"        attempt {attempt} interrupted at {have/1e9:.2f} GB "
                f"({type(e).__name__}) — retrying in {wait}s")
            time.sleep(wait)
            continue

        if total is None or part.stat().st_size >= total:
            break
        say(f"        connection closed early at {part.stat().st_size/1e9:.2f} GB — resuming")

    got = part.stat().st_size if part.exists() else 0
    if total is not None and got < total:
        raise RuntimeError(
            f"{dest.name}: only {got:,} of {total:,} bytes after {max_attempts} attempts. "
            "Re-run the script and it will resume from here.")

    part.rename(dest)
    say(f"      {dest.stat().st_size/1e9:.2f} GB in {time.time()-t0:.0f}s")

    # confirm the archive is readable before spending time on it
    try:
        n, kind = count_daily_csvs(dest)
        say(f"      archive OK — {kind}, {n} entries")
        if n == 0:
            raise RuntimeError(f"{dest.name} contains no data files.")
    except zipfile.BadZipFile:
        dest.unlink()
        raise RuntimeError(f"{dest.name} is corrupt and has been deleted. Re-run to download again.")
    return dest


def _read_member(zf, zi):
    """Return the decompressed bytes of one archive member.

    Standard methods go through zipfile. DEFLATE64 (method 9) is read raw
    from the archive and inflated with inflate64, then verified against
    the CRC32 stored in the archive, so a bad decode fails loudly rather
    than producing silently corrupt volume figures.
    """
    if zi.compress_type != 9:
        with zf.open(zi) as fh:
            return fh.read()
    if not _DEFLATE64:
        raise RuntimeError(
            f"{zi.filename} is DEFLATE64-compressed. Install support with:  "
            "pip install inflate64")
    fh = zf.fp
    fh.seek(zi.header_offset)
    hdr = fh.read(30)
    if hdr[:4] != b"PK\x03\x04":
        raise RuntimeError(f"{zi.filename}: unexpected local header")
    fnlen = int.from_bytes(hdr[26:28], "little")
    exlen = int.from_bytes(hdr[28:30], "little")
    fh.seek(zi.header_offset + 30 + fnlen + exlen)
    data = inflate64.Inflater().inflate(fh.read(zi.compress_size))
    if (zlib.crc32(data) & 0xFFFFFFFF) != zi.CRC:
        raise RuntimeError(f"{zi.filename}: CRC check failed after DEFLATE64 decode")
    return data


def _iter_daily_csvs(zf, _depth=0):
    """Yield (name, bytes) for every daily CSV in an archive.

    Monthly archives hold the VSDATA_*.csv files directly. Annual archives
    hold twelve nested monthly zips instead, so this descends one level
    when no CSVs are found at the top.
    """
    infos = zf.infolist()
    csvs = sorted((i for i in infos if i.filename.upper().endswith(".CSV")),
                  key=lambda i: i.filename)
    if csvs:
        for zi in csvs:
            yield zi.filename, _read_member(zf, zi)
        return
    if _depth >= 2:
        return
    for zi in sorted((i for i in infos if i.filename.lower().endswith(".zip")),
                     key=lambda i: i.filename):
        buf = io.BytesIO(_read_member(zf, zi))
        with zipfile.ZipFile(buf) as z2:
            yield from _iter_daily_csvs(z2, _depth + 1)


def count_daily_csvs(path):
    """How many daily files an archive holds, nested or not."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        direct = sum(1 for n in names if n.upper().endswith(".CSV"))
        if direct:
            return direct, "monthly"
        nested = sum(1 for n in names if n.lower().endswith(".zip"))
        return nested, "annual (nested monthly archives)"


def process_zip(path, sites):
    """Return hourly volume for the given sites from one archive."""
    out, stats = [], {"days": 0, "rows_in": 0, "rows_kept": 0, "alarm_dropped": 0}
    with zipfile.ZipFile(path) as z:
        for i, (name, raw) in enumerate(_iter_daily_csvs(z), 1):
            df = pd.read_csv(io.BytesIO(raw),
                             usecols=["NB_SCATS_SITE", "QT_INTERVAL_COUNT",
                                      "NB_DETECTOR", "CT_ALARM_24HOUR"] + VCOLS,
                             low_memory=False)
            stats["rows_in"] += len(df)
            df = df[df.NB_SCATS_SITE.isin(sites)]
            before = len(df)
            df = df[df.CT_ALARM_24HOUR == 0]
            stats["alarm_dropped"] += before - len(df)
            stats["rows_kept"] += len(df)
            stats["days"] += 1
            if i % 30 == 0:
                say(f"      ...{i} days processed")
            if df.empty:
                continue
            v = df[VCOLS].to_numpy(dtype="float32")
            hourly = np.nansum(v.reshape(len(df), 24, 4), axis=2)     # 15-min -> hourly
            h = pd.DataFrame(hourly, columns=[f"h{i2}" for i2 in range(24)])
            h["site_no"] = df.NB_SCATS_SITE.values
            h["date"] = df.QT_INTERVAL_COUNT.values
            agg = h.groupby(["site_no", "date"], as_index=False).sum()
            ndet = (df.groupby(["NB_SCATS_SITE", "QT_INTERVAL_COUNT"]).size()
                    .rename("n_detectors").reset_index()
                    .rename(columns={"NB_SCATS_SITE": "site_no",
                                     "QT_INTERVAL_COUNT": "date"}))
            agg = agg.merge(ndet, on=["site_no", "date"], how="left")
            out.append(agg)
    if not out:
        return pd.DataFrame(), stats
    wide = pd.concat(out, ignore_index=True)
    long = wide.melt(id_vars=["site_no", "date", "n_detectors"],
                     value_vars=[f"h{i}" for i in range(24)],
                     var_name="hour", value_name="volume")
    long["hour"] = long.hour.str[1:].astype(int)
    return long, stats


def main():
    sites_tbl = (pd.read_parquet(C.INTERIM / "scats_sites.parquet")
                 if (C.INTERIM / "scats_sites.parquet").exists()
                 else pd.read_csv(C.INTERIM / "scats_sites.csv"))
    sites = set(sites_tbl.site_no.astype(int))

    say("=" * 70)
    say("STEP 8b — SCATS VOLUME EXTRACTION")
    say("=" * 70)
    say(f"study sites to extract: {len(sites):,}")
    if _DEFLATE64:
        say("DEFLATE64 support: available")
    else:
        say("DEFLATE64 support: NOT available — the 2019 archive will fail.")
        say("  Install it with:  pip install inflate64")

    y0, y1 = int(C.PERIOD_START[:4]), int(C.PERIOD_END[:4])
    years = [y for y in range(y0, y1 + 1)]
    if C.EXCLUDE_COVID:
        cov = set(range(int(C.COVID_START[:4]), int(C.COVID_END[:4]) + 1))
        # keep boundary years, drop fully-excluded ones
        years = [y for y in years if not (y in cov and y not in (int(C.COVID_START[:4]),))]
    if len(sys.argv) > 1:
        years = [int(sys.argv[1])]
    say(f"years to process: {years}")
    say("")

    for yr in years:
        dest_pq = C.INTERIM / f"scats_hourly_{yr}.parquet"
        if dest_pq.exists():
            say(f"{yr}: already processed, skipping ({dest_pq.stat().st_size/1e6:.0f} MB)")
            continue
        say(f"{yr}:")
        frames, allstats = [], {"days": 0, "rows_in": 0, "rows_kept": 0, "alarm_dropped": 0}

        if yr in ANNUAL:
            url = f"{BASE}/{ANNUAL[yr]}/download/traffic_signal_volume_data_{yr}.zip"
            zp = download(url, SCATS_DIR / f"scats_{yr}.zip")
            say(f"      extracting ...")
            df, st = process_zip(zp, sites)
            frames.append(df)
            for k in allstats: allstats[k] += st[k]
        elif yr == 2025:
            for m, rid in MONTHLY_2025.items():
                url = f"{BASE}/{rid}/download/traffic_signal_volume_data_{MONTH_NAME[m]}_2025.zip"
                zp = download(url, SCATS_DIR / f"scats_2025_{m:02d}.zip")
                df, st = process_zip(zp, sites)
                frames.append(df)
                for k in allstats: allstats[k] += st[k]
                say(f"      month {m:02d} done ({st['days']} days)")
        else:
            say(f"      no archive mapped for {yr}, skipping")
            continue

        frames = [f for f in frames if len(f)]
        if not frames:
            say(f"      NO DATA extracted for {yr}. None of the {len(sites):,} study")
            say("      sites appeared in this archive. Check 08a ran correctly.")
            continue
        year_df = pd.concat(frames, ignore_index=True)
        year_df.to_parquet(dest_pq, index=False)
        say(f"      days processed     : {allstats['days']:,}")
        say(f"      source rows read   : {allstats['rows_in']:,}")
        say(f"      rows for our sites : {allstats['rows_kept']:,}")
        say(f"      dropped for alarms : {allstats['alarm_dropped']:,}")
        say(f"      hourly rows saved  : {len(year_df):,}")
        say(f"      saved {dest_pq.name} ({dest_pq.stat().st_size/1e6:.0f} MB)")
        say("")

    say("EXTRACTION COMPLETE")
    done = sorted(C.INTERIM.glob("scats_hourly_*.parquet"))
    for p in done:
        say(f"    {p.name}  {p.stat().st_size/1e6:>7.0f} MB")

    s = C.SUMMARIES / "step08b_volume_extraction.txt"
    s.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSummary written to {s}")


if __name__ == "__main__":
    main()
