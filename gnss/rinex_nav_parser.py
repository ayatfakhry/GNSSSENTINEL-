"""
Minimal, direct RINEX 3 navigation-message parser for the Keplerian
(broadcast-orbit) systems: GPS, Galileo, BeiDou.

Why this exists: georinex (the library used elsewhere in this project for
the observation file and for GLONASS nav, both of which it parses
correctly) silently returns all-NaN ephemeris fields for this dataset's
Galileo and BeiDou navigation files -- confirmed by direct inspection: the
raw text has valid Keplerian elements, georinex's parsed xarray Dataset does
not. Rather than depend on a third-party bug for the core orbital-mechanics
input, this module reads the fixed 80-column RINEX 3 nav record format
directly with a small, tested parser.

Format (RINEX 3.03/3.04 nav message, identical layout for G/E/C -- see
IS-GPS-200 / Galileo OS-SIS-ICD / BDS-SIS-ICD, section on RINEX broadcast
messages): one epoch line (SatID + UTC-ish date + 3 clock terms) followed by
7 continuation lines of 4 fields each (28 fields total), always in
scientific notation. Fields may be directly adjacent with no separating
space when the next field is negative, so we tokenize with a regex on the
number pattern itself rather than splitting on whitespace.
"""
import re
from datetime import datetime

import numpy as np

NUM = re.compile(r"[+-]?\d\.\d+[DE][+-]\d{2}")

# Only the fields actually needed for orbit/clock computation, named by
# their (continuation-line, position-within-line) location -- this is
# robust to lines having fewer real tokens than the nominal 4 (confirmed to
# happen for this dataset's BeiDou file: two of its "spare" slots are left
# fully blank rather than written as 0.0, which would silently misalign a
# flat, whole-record token list). Extracting per-line instead means a short
# line only affects the (unused) trailing spare fields on that same line.
LINE_FIELDS = {
    1: ["IODE", "Crs", "DeltaN", "M0"],
    2: ["Cuc", "Eccentricity", "Cus", "sqrtA"],
    3: ["Toe", "Cic", "Omega0", "Cis"],
    4: ["Io", "Crc", "omega", "OmegaDot"],
    5: ["IDOT"],  # only the first field on this line is needed
}


def parse_nav_file(path: str, system: str):
    """Returns dict {prn (int): list of ephemeris dicts, sorted by Toe},
    for satellites of the given system letter ('G', 'E', or 'C')."""
    with open(path) as f:
        lines = f.readlines()

    # skip header
    i = 0
    while i < len(lines) and "END OF HEADER" not in lines[i]:
        i += 1
    i += 1

    out = {}
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line[0] != system:
            i += 1
            continue

        sat_id = line[0:3].strip()
        prn = int(sat_id[1:3])
        rest = line[3:]
        toks = NUM.findall(rest.replace("D", "E"))
        clock_bias, clock_drift, clock_drift_rate = (float(t.replace("D", "E")) for t in toks[-3:])
        date_str = rest[: rest.find(toks[0])].strip()
        y, mo, d, h, mi, s = date_str.split()
        epoch = datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))

        rec = {
            "SVclockBias": clock_bias,
            "SVclockDrift": clock_drift,
            "SVclockDriftRate": clock_drift_rate,
            "_epoch": np.datetime64(epoch),
        }
        for line_num, names in LINE_FIELDS.items():
            line_toks = NUM.findall(lines[i + line_num].replace("D", "E"))
            for name, tok in zip(names, line_toks):
                rec[name] = float(tok)

        out.setdefault(prn, []).append(rec)
        i += 8

    for prn in out:
        # Sort by actual calendar epoch, not raw Toe -- Toe is seconds-of-
        # week, which wraps to 0 at a week rollover, so sorting by Toe alone
        # would put a week's last broadcast (Toe near 604800) after its
        # first (Toe near 0) even when the calendar dates say otherwise.
        # This dataset crosses exactly one such rollover (Jan 1, 2022).
        out[prn].sort(key=lambda r: r["_epoch"])
    return out


def nearest_ephemeris(records: list, target_sow: float, max_age: float = 7200.0):
    """Pick the record whose Toe is closest to target_sow (seconds of
    week), within max_age seconds. Diffs are computed with week-rollover
    wraparound (e.g. Toe=604700 and target_sow=100 are 400s apart, not
    604600s apart), matching the same wraparound convention used in the
    Keplerian propagator itself."""
    if not records:
        return None

    def wrapped_diff(toe):
        d = toe - target_sow
        if d > 302400:
            d -= 604800
        elif d < -302400:
            d += 604800
        return abs(d)

    diffs = [wrapped_diff(r["Toe"]) for r in records]
    best = int(np.argmin(diffs))
    if diffs[best] > max_age:
        return None
    return records[best]
