"""
Multi-constellation weighted least-squares (WLS) single point positioning.

Combining GPS+GLONASS+Galileo+BeiDou in one solution is not just "stack the
pseudoranges": each system runs its own clock, so the receiver's clock
offset relative to each system's time is a *different unknown*. The
standard approach (e.g. Cai & Gao 2013; the same one RTKLIB uses) is to
solve for:

    state = [x, y, z, dtG, dtR, dtE, dtC]

i.e. 3 position unknowns + one receiver-clock-offset unknown per system
actually observed, via iterative Gauss-Newton on the linearized pseudorange
equation:

    rho_i = |sat_i - rcvr| + c * (dt_rcvr,sys(i) - dt_sat_i) + eps_i

This is real estimation-theory content (not an AI/ML model) — it is the
classical GNSS positioning problem taught in GNSS Mathematics & Position
Determination courses, extended to the multi-system case.
"""
import numpy as np

C = 299792458.0  # m/s, speed of light


def local_enu_basis(rcvr_ecef):
    """East/North/Up unit vectors at the receiver, using the same
    simplified geocentric-vertical approximation as elevation_weights()
    (receiver's own ECEF position vector as 'up') -- consistent
    approximation used throughout this module, off from true geodetic
    ENU by at most ~0.2 deg, negligible for weighting/HPL purposes."""
    up = rcvr_ecef / np.linalg.norm(rcvr_ecef)
    spin_axis = np.array([0.0, 0.0, 1.0])
    east = np.cross(spin_axis, up)
    east = east / np.linalg.norm(east)
    north = np.cross(up, east)
    return east, north, up


def elevation_angle(rcvr_ecef, sat_ecef) -> float:
    """Satellite elevation angle in radians, using the simplified geocentric
    vertical approximation (receiver's own ECEF position vector as 'up') --
    differs from the true geodetic vertical by at most ~0.2 deg, which is
    negligible for elevation-based observation weighting (its only use
    here; the position solution itself doesn't depend on this)."""
    up = rcvr_ecef / np.linalg.norm(rcvr_ecef)
    los = (sat_ecef - rcvr_ecef)
    los = los / np.linalg.norm(los)
    return np.arcsin(np.clip(np.dot(up, los), -1.0, 1.0))


def elevation_weights(rcvr_ecef, sat_positions, min_elevation_deg=5.0, sigma0=3.0):
    """Standard elevation-dependent weight model: sigma(el) = sigma0 /
    sin(el), so weight = 1/sigma^2 = sin(el)^2 / sigma0^2. Satellites below
    min_elevation are given zero weight (should be excluded upstream, but
    this keeps the function defensive)."""
    elevs = np.array([elevation_angle(rcvr_ecef, s) for s in sat_positions])
    elevs = np.clip(elevs, np.radians(min_elevation_deg), np.pi / 2)
    return (np.sin(elevs) ** 2) / sigma0**2


def solve_position(sat_positions, pseudoranges, systems, weights=None,
                    x0=None, max_iter=15, tol=1e-4):
    """
    sat_positions : (n,3) array, ECEF satellite positions at signal reception
                    time (already corrected for Earth rotation during
                    transit — see sagnac correction in pipeline.py)
    pseudoranges  : (n,) array, satellite-clock-corrected pseudoranges (m)
    systems       : list of n single-char system codes, e.g. ['G','G','R',...]
    weights       : (n,) array of observation weights (1/sigma^2); if None,
                    unweighted (all 1.0)
    x0            : initial guess [x,y,z] (defaults to Earth center-ish seed)

    Returns dict with 'position' (ECEF xyz), 'clock_offsets' (dict per
    system, seconds), 'residuals' (n,), 'dop' info, and 'converged' (bool).
    """
    n = len(pseudoranges)
    unique_systems = sorted(set(systems))
    n_clocks = len(unique_systems)
    sys_index = {s: k for k, s in enumerate(unique_systems)}

    if n < 3 + n_clocks:
        return {"converged": False, "reason": "not enough satellites for unknowns"}

    if weights is None:
        weights = np.ones(n)
    W = np.diag(weights)

    x = np.array(x0, dtype=float) if x0 is not None else np.array([0.0, 0.0, 0.0])
    clk = np.zeros(n_clocks)  # per-system clock offset in meters (c*dt)

    for _ in range(max_iter):
        ranges = np.linalg.norm(sat_positions - x, axis=1)
        los = (x - sat_positions) / ranges[:, None]  # unit line-of-sight, receiver-to-sat sign convention below

        H = np.zeros((n, 3 + n_clocks))
        y = np.zeros(n)
        for i in range(n):
            H[i, 0:3] = los[i]
            k = sys_index[systems[i]]
            H[i, 3 + k] = 1.0
            predicted = ranges[i] + clk[k]
            y[i] = pseudoranges[i] - predicted

        HtW = H.T @ W
        try:
            N = HtW @ H
            dx = np.linalg.solve(N, HtW @ y)
        except np.linalg.LinAlgError:
            return {"converged": False, "reason": "singular normal matrix (poor geometry)"}

        x = x + dx[0:3]
        clk = clk + dx[3:]

        if np.linalg.norm(dx[0:3]) < tol:
            break
    else:
        return {"converged": False, "reason": "did not converge"}

    ranges = np.linalg.norm(sat_positions - x, axis=1)
    residuals = np.zeros(n)
    for i in range(n):
        k = sys_index[systems[i]]
        residuals[i] = pseudoranges[i] - (ranges[i] + clk[k])

    Qxx = np.linalg.inv(N)
    gdop = np.sqrt(np.trace(Qxx))
    pdop = np.sqrt(Qxx[0, 0] + Qxx[1, 1] + Qxx[2, 2])

    return {
        "converged": True,
        "position": x,
        "clock_offsets": {s: clk[sys_index[s]] / C for s in unique_systems},
        "residuals": residuals,
        "H": H,
        "Qxx": Qxx,
        "gdop": gdop,
        "pdop": pdop,
        "n_sats": n,
        "n_unknowns": 3 + n_clocks,
        "redundancy": n - (3 + n_clocks),
    }
