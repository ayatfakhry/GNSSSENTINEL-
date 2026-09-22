"""Time system conversions needed to combine GPS/Galileo (GPST-aligned),
BeiDou (BDT = GPST - 14s), and GLONASS (broadcast in UTC-based frame)."""
import numpy as np

from gnss.constants import BDT_TO_GPST_OFFSET, LEAP_SECONDS_2022

GPS_EPOCH = np.datetime64("1980-01-06T00:00:00")


def datetime64_to_gps_sow(t: np.datetime64):
    """Return (gps_week, seconds_of_week) for a UTC-labeled datetime64,
    assuming the datetime is already expressed in GPS time (as RINEX3 OPEC
    observation epochs are, per the file's 'TIME OF FIRST OBS ... GPS' tag)."""
    delta = (t - GPS_EPOCH) / np.timedelta64(1, "s")
    week = int(delta // 604800)
    sow = delta - week * 604800
    return week, sow


def gps_time_to_bdt_sow(gps_sow: float) -> float:
    """BeiDou time is 14 seconds behind GPST (no week-numbering difference
    handled here since both datasets share the same week in this project)."""
    return gps_sow - BDT_TO_GPST_OFFSET


def gpst_datetime_to_utc(t: np.datetime64) -> np.datetime64:
    """RINEX obs epochs here are tagged GPS time; GLONASS ephemeris epochs
    are tagged in UTC. GPST = UTC + leap_seconds, so UTC = GPST - leap_seconds."""
    return t - np.timedelta64(LEAP_SECONDS_2022, "s")
