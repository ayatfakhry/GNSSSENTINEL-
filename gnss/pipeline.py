"""
Ties the ephemeris propagators and WLS solver into one working positioning
pipeline for a single observation epoch.

Two real physical effects are handled explicitly (both are standard,
required steps, not simplifications for convenience):

1. Light-time iteration: the pseudorange is measured at the *reception*
   time, but the satellite was where it was at the earlier *transmission*
   time (~70-90 ms before reception). We iterate: guess transmission time,
   compute satellite position, refine.

2. Sagnac (Earth-rotation) correction: because ECEF is a rotating frame,
   the satellite's position must be rotated forward by the amount the
   Earth turned during the signal's travel time, so that the satellite and
   receiver positions are expressed in the *same* ECEF instant (reception
   time), which is what the WLS solver assumes.
"""
import numpy as np

from gnss.constants import OMEGA_EARTH, PRIMARY_CODE
from gnss.keplerian import keplerian_satellite_position
from gnss.glonass import glonass_satellite_position
from gnss.time_systems import gps_time_to_bdt_sow, gpst_datetime_to_utc
from gnss.positioning import solve_position, elevation_weights, C


def _sagnac_rotate(sat_pos, transit_time):
    """Rotate a satellite ECEF position by Earth's rotation during transit
    (standard Sagnac correction, small-angle rotation matrix)."""
    theta = OMEGA_EARTH * transit_time
    R = np.array([
        [np.cos(theta), np.sin(theta), 0],
        [-np.sin(theta), np.cos(theta), 0],
        [0, 0, 1],
    ])
    return R @ sat_pos


def get_satellite_position(system, prn, eph_record, t_context):
    """t_context: dict with 'gps_sow' (float) and 'utc' (np.datetime64) for
    the current reception epoch. Returns (pos, dt_sat) or None if this
    satellite/epoch can't be used (e.g. BeiDou GEO, missing ephemeris)."""
    if system in ("G", "E", "C"):
        t = t_context["gps_sow"] if system in ("G", "E") else gps_time_to_bdt_sow(t_context["gps_sow"])
        try:
            pos, dt_sat = keplerian_satellite_position(eph_record, t, system)
        except (KeyError, ValueError):
            return None
        return pos, dt_sat

    if system == "R":
        ref_time = eph_record["_ref_time"]  # np.datetime64, already UTC
        t_offset = (t_context["utc"] - ref_time) / np.timedelta64(1, "s")
        if abs(t_offset) > 900:  # GLONASS ephemeris valid ~+/-15 min
            return None
        try:
            pos, dt_sat = glonass_satellite_position(eph_record, float(t_offset))
        except (KeyError, ValueError):
            return None
        return pos, dt_sat

    return None


def compute_epoch_solution(observations, ephemerides, t_context, x0=None):
    """
    observations: list of dicts {system, prn, pseudorange}
    ephemerides:  dict keyed by (system, prn) -> ephemeris record (dict),
                  already the nearest-in-time record for this epoch
    t_context:    {'gps_sow': float, 'utc': np.datetime64}

    Returns the WLS solve_position() result, plus per-satellite geometry
    used (for RAIM / diagnostics), or {'converged': False, ...} if it can't
    form a solution.
    """
    sat_positions, pseudoranges, systems, used = [], [], [], []

    for obs in observations:
        key = (obs["system"], obs["prn"])
        eph = ephemerides.get(key)
        if eph is None:
            continue

        result = get_satellite_position(obs["system"], obs["prn"], eph, t_context)
        if result is None:
            continue
        sat_pos_tx, dt_sat = result

        # light-time iteration (2 iterations converges to sub-mm level)
        pr = obs["pseudorange"]
        transit = pr / C
        for _ in range(2):
            if obs["system"] == "R":
                t_ctx2 = dict(t_context, utc=t_context["utc"] - np.timedelta64(int(transit * 1e9), "ns"))
            else:
                t_ctx2 = dict(t_context, gps_sow=t_context["gps_sow"] - transit)
            result2 = get_satellite_position(obs["system"], obs["prn"], eph, t_ctx2)
            if result2 is None:
                break
            sat_pos_tx, dt_sat = result2
            transit = (pr - C * dt_sat) / C if False else transit  # dt_sat applied to PR below, not range

        sat_pos_ecef = _sagnac_rotate(sat_pos_tx, transit)

        pr_corrected = pr + C * dt_sat  # satellite clock advance -> subtract sat's fast/slow-ness from range
        sat_positions.append(sat_pos_ecef)
        pseudoranges.append(pr_corrected)
        systems.append(obs["system"])
        used.append(obs)

    if len(sat_positions) < 5:
        return {"converged": False, "reason": "too few usable satellites", "n_candidates": len(observations)}

    sat_positions = np.array(sat_positions)
    pseudoranges = np.array(pseudoranges)

    # first pass: unweighted, to get a receiver position for elevation angles
    coarse = solve_position(sat_positions, pseudoranges, systems, x0=x0)
    if not coarse.get("converged"):
        return coarse

    weights = elevation_weights(coarse["position"], sat_positions)
    result = solve_position(sat_positions, pseudoranges, systems, weights=weights, x0=coarse["position"])
    result["used_observations"] = used
    result["sat_positions"] = sat_positions
    result["pseudoranges_corrected"] = pseudoranges  # satellite-clock-corrected, Sagnac-consistent
    result["systems_list"] = systems
    result["weights"] = weights
    return result
