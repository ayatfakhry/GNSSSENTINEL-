"""Physical constants and time-system handling for GPS, GLONASS, Galileo, BeiDou.

Each constellation broadcasts its own time system. To combine pseudoranges from
all four into one least-squares solution we need a common time reference — we
use GPS time (GPST) as that reference and apply the known, published constant
offsets for the others. This is standard multi-GNSS practice (see e.g. the
RTKLIB / Teunissen & Montenbruck "Springer Handbook of GNSS" convention).
"""
import numpy as np

OMEGA_EARTH = 7.2921151467e-5  # rad/s, WGS84/IS-GPS-200 Earth rotation rate

# Gravitational constant * Earth mass, per constellation ICD (m^3/s^2)
MU = {
    "G": 3.986005e14,      # GPS (WGS84)
    "E": 3.986004418e14,   # Galileo (GTRF)
    "C": 3.986004418e14,   # BeiDou (CGCS2000) -- same value as Galileo in the ICD
}

# BeiDou time is offset from GPST by a fixed leap-second-like constant (BDT
# started at 2006-01-01, 14s behind GPST as of the current leap-second count).
BDT_TO_GPST_OFFSET = 14.0  # seconds

# GLONASS broadcasts in UTC(SU); GLONASS time = UTC + 3 hours, no leap seconds.
# GPST = UTC + leap_seconds. Both are handled explicitly in time.py.
LEAP_SECONDS_2022 = 18  # valid for GPS epoch used in this dataset (Jan 2022)

# Constellation letter -> full name, used in reporting
SYSTEM_NAMES = {"G": "GPS", "R": "GLONASS", "E": "Galileo", "C": "BeiDou"}

# BeiDou ('C') is intentionally excluded from the active pipeline: the C
# navigation file bundled with this dataset (see data/README in this repo)
# has internally inconsistent broadcast ephemerides -- verified by checking
# that consecutive hourly broadcasts for the same satellite do not predict
# each other (a satellite appears to "jump" thousands of km between
# broadcasts, which is not physically possible). GPS, GLONASS and Galileo
# from the same real station all pass this same consistency check cleanly.
# The BeiDou code path (parser, GEO/IGSO handling in keplerian.py) is left
# in place and still correct -- it's the *data*, not the code, that's the
# problem -- so plugging in a verified-clean BeiDou nav file later needs no
# code changes, just adding "C" back to this tuple.
ACTIVE_SYSTEMS = ("G", "R", "E")

# Primary pseudorange observation code to use per system, matched to what is
# actually present in the OPEC RINEX 3.04 header (see data/*.rnx headers):
#   G: C1C (L1 C/A)   R: C1C (G1)   E: C1X (E1)   C: C2X (B1I on new BDS codes)
PRIMARY_CODE = {"G": "C1C", "R": "C1C", "E": "C1X", "C": "C2X"}

# Matching carrier-to-noise (SNR) observable for the same signal, used as an
# ML feature (a real, physically meaningful indicator of signal quality --
# not derivable from the pseudorange/geometry alone).
SNR_CODE = {"G": "S1C", "R": "S1C", "E": "S1X", "C": "S2X"}
