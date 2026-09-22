"""Loads real OPEC station RINEX observation + per-system navigation data
and prepares them for the positioning pipeline: one epoch's pseudoranges,
and a nearest-in-time ephemeris per satellite.

Navigation ephemerides for G/E/C are read with our own parser
(gnss/rinex_nav_parser.py) rather than georinex: georinex silently returns
all-NaN ephemeris fields for this dataset's Galileo and BeiDou nav files
(confirmed by direct inspection -- the raw text has valid data). GLONASS nav
and the observation file both parse correctly through georinex and are left
as-is.
"""
import warnings

import numpy as np
import georinex as gr

from gnss.constants import PRIMARY_CODE, SNR_CODE, ACTIVE_SYSTEMS
from gnss.rinex_nav_parser import parse_nav_file, nearest_ephemeris

warnings.filterwarnings("ignore")  # georinex emits noisy xarray FutureWarnings

DATA_DIR = "data"
OBS_FILE = f"{DATA_DIR}/OPEC00NOR_S_20220010000_01D_30S_MO_3.04.rnx"
NAV_FILES = {
    "G": f"{DATA_DIR}/OPEC00NOR_S_20220010000_01D_GN.rnx",
    "R": f"{DATA_DIR}/OPEC00NOR_S_20220010000_01D_RN.rnx",
    "E": f"{DATA_DIR}/OPEC00NOR_S_20220010000_01D_EN.rnx",
    "C": f"{DATA_DIR}/OPEC00NOR_S_20220010000_01D_CN.rnx",
}

# Real, surveyed ECEF position of the OPEC station (from the RINEX header
# APPROX POSITION XYZ record) -- our ground truth for error evaluation.
OPEC_TRUE_ECEF = np.array([3149785.9652, 598260.8822, 5495348.4927])


def load_observations():
    """Full-day observation dataset (lazy xarray; slicing by time is cheap)."""
    return gr.load(OBS_FILE)


def load_navigation():
    """Per-system navigation data. G/E/C -> {prn: [ephemeris records]} via
    our own parser; R -> the georinex xarray Dataset (parses correctly)."""
    return {
        "G": parse_nav_file(NAV_FILES["G"], "G"),
        "E": parse_nav_file(NAV_FILES["E"], "E"),
        "C": parse_nav_file(NAV_FILES["C"], "C"),
        "R": gr.load(NAV_FILES["R"]),
    }


def _base_prn(sv: str) -> str:
    """georinex sometimes appends _1, _2... for repeated GLONASS broadcasts
    at the same nominal slot; strip that suffix to get the plain PRN."""
    return sv.split("_")[0]


def get_epoch_observations(obs_ds, epoch_index: int):
    """Extract usable pseudoranges for one epoch, one row per tracked
    satellite with a valid code observation on its system's primary code."""
    epoch = obs_ds.isel(time=epoch_index)
    t = obs_ds.time.values[epoch_index]
    out = []
    for sv in obs_ds.sv.values:
        system = sv[0]
        if system not in ACTIVE_SYSTEMS:
            continue
        code = PRIMARY_CODE[system]
        if code not in obs_ds.data_vars:
            continue
        val = epoch[code].sel(sv=sv).values
        if np.isnan(val) or val == 0:
            continue
        prn = int(sv[1:3])
        snr_code = SNR_CODE.get(system)
        snr = float(epoch[snr_code].sel(sv=sv).values) if snr_code in obs_ds.data_vars else np.nan
        snr = snr if not np.isnan(snr) and snr > 0 else 30.0  # neutral default if missing
        out.append({"system": system, "prn": prn, "pseudorange": float(val), "snr": snr})
    return out, t


def build_ephemeris_lookup(nav_data, t_gps_sow_by_system, t_utc):
    """For each (system, prn) present in nav_data, find the ephemeris
    record whose reference time is closest to the current epoch. Returns
    dict {(system, prn): eph_dict}."""
    lookup = {}

    for system in [s for s in ACTIVE_SYSTEMS if s != "R"]:
        for prn, records in nav_data[system].items():
            eph = nearest_ephemeris(records, t_gps_sow_by_system[system], max_age=7200.0)
            if eph is not None:
                lookup[(system, prn)] = eph

    nav_r = nav_data["R"]
    ref_times = nav_r.time.values
    for sv in nav_r.sv.values:
        prn = int(_base_prn(sv)[1:3])
        sub = nav_r.sel(sv=sv)
        x_vals = sub["X"].values
        valid = ~np.isnan(x_vals)
        if not valid.any():
            continue
        diffs = np.where(valid, np.abs((ref_times - t_utc) / np.timedelta64(1, "s")), np.inf)
        best = int(np.argmin(diffs))
        if diffs[best] > 900:
            continue
        rec = sub.isel(time=best)
        eph = {v: float(rec[v].values) for v in nav_r.data_vars}
        eph["_ref_time"] = ref_times[best]
        # keep the most recently-broadcast record if a PRN slot repeats
        if (("R", prn) not in lookup) or (diffs[best] < lookup[("R", prn)].get("_age", np.inf)):
            eph["_age"] = diffs[best]
            lookup[("R", prn)] = eph

    return lookup
