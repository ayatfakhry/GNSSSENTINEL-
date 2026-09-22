"""
Satellite position from Keplerian broadcast ephemeris — GPS, Galileo, BeiDou.

Implements the standard algorithm from the IS-GPS-200 interface specification
(table 20-IV), which Galileo (OS-SIS-ICD) and BeiDou (BDS-SIS-ICD, non-GEO
satellites) both follow with the same structure and their own MU/earth-rate
constants. This is the classical algorithm taught in GNSS positioning courses
and used by essentially every SPP/RTK engine (RTKLIB, GPSTk, etc.) — it is
NOT a machine-learning model; it is exact orbital mechanics from the
broadcast Keplerian elements.

BeiDou GEO/IGSO satellites (semi-major axis ~42,164 km, geosynchronous
period) need one genuinely different final step per the BDS-SIS-ICD: rather
than remove Earth's rotation continuously inside the Omega rate term (as
MEO satellites do), you compute position in an intermediate frame that still
rotates with the (fixed, non-Earth-rotating) orbital plane, then apply one
extra rotation -- Rz(omega_e * tk) * Rx(-5 deg) -- to land in standard ECEF.
This was found the hard way: a hardcoded PRN-based GEO exclusion list (an
earlier version of this file) missed a real geosynchronous satellite (PRN 9
in this dataset) whose PRN wasn't on that outdated list, silently computing
it with the MEO formula and producing an ~8,000 km position error. Detecting
geosynchronous orbits from the computed semi-major axis instead is robust to
BeiDou's PRN reassignments across constellation generations.
"""
import numpy as np

from gnss.constants import MU, OMEGA_EARTH

GEO_SEMI_MAJOR_AXIS_THRESHOLD = 35_000_000.0  # m; MEO ~27,000 km, GEO/IGSO ~42,164 km
BEIDOU_GEO_INCLINATION_DEG = 5.0


def keplerian_satellite_position(eph: dict, t: float, system: str):
    """Compute ECEF satellite position (and clock correction) at GPS/Galileo/
    BeiDou system time `t` (seconds of week, or seconds in the same frame as
    Toe) from a single broadcast ephemeris record.

    `eph` must contain: sqrtA, Eccentricity, Io, Omega0, omega, M0, DeltaN,
    OmegaDot, IDOT, Toe, Crs, Cuc, Cus, Cic, Cis, SVclockBias, SVclockDrift,
    SVclockDriftRate.

    Returns (x, y, z) in meters (ECEF at signal transmission time) and
    dt_sv, the satellite clock correction in seconds.
    """
    mu = MU[system]
    a = eph["sqrtA"] ** 2
    n0 = np.sqrt(mu / a**3)
    tk = t - eph["Toe"]
    # handle week rollover (tk should be within +/- half week)
    if tk > 302400:
        tk -= 604800
    elif tk < -302400:
        tk += 604800

    n = n0 + eph["DeltaN"]
    M = eph["M0"] + n * tk

    # solve Kepler's equation for eccentric anomaly E (Newton-Raphson)
    E = M
    for _ in range(10):
        E = E - (E - eph["Eccentricity"] * np.sin(E) - M) / (1 - eph["Eccentricity"] * np.cos(E))

    e = eph["Eccentricity"]
    sinE, cosE = np.sin(E), np.cos(E)
    nu = np.arctan2(np.sqrt(1 - e**2) * sinE, cosE - e)  # true anomaly

    phi = nu + eph["omega"]  # argument of latitude
    sin2phi, cos2phi = np.sin(2 * phi), np.cos(2 * phi)

    du = eph["Cus"] * sin2phi + eph["Cuc"] * cos2phi
    dr = eph["Crs"] * sin2phi + eph["Crc"] * cos2phi
    di = eph["Cis"] * sin2phi + eph["Cic"] * cos2phi

    u = phi + du
    r = a * (1 - e * cosE) + dr
    i = eph["Io"] + eph["IDOT"] * tk + di

    x_orb = r * np.cos(u)
    y_orb = r * np.sin(u)

    omega_e = OMEGA_EARTH
    cosi, sini = np.cos(i), np.sin(i)

    if system == "C" and a > GEO_SEMI_MAJOR_AXIS_THRESHOLD:
        # BeiDou GEO/IGSO special case (BDS-SIS-ICD): Earth rotation is NOT
        # folded into Omega's rate term here -- it's applied as one extra
        # rotation afterward, together with a fixed -5 deg tilt.
        Omega = eph["Omega0"] + eph["OmegaDot"] * tk - omega_e * eph["Toe"]
        cosO, sinO = np.cos(Omega), np.sin(Omega)
        x_gk = x_orb * cosO - y_orb * cosi * sinO
        y_gk = x_orb * sinO + y_orb * cosi * cosO
        z_gk = y_orb * sini

        theta = omega_e * tk
        ct, st = np.cos(theta), np.sin(theta)
        beta = np.radians(BEIDOU_GEO_INCLINATION_DEG)
        cb, sb = np.cos(beta), np.sin(beta)

        # Rz(theta) then Rx(-5 deg), combined (standard BDS ICD form)
        x = ct * x_gk + st * cb * y_gk + st * sb * z_gk
        y = -st * x_gk + ct * cb * y_gk + ct * sb * z_gk
        z = -sb * y_gk + cb * z_gk
    else:
        Omega = eph["Omega0"] + (eph["OmegaDot"] - omega_e) * tk - omega_e * eph["Toe"]
        cosO, sinO = np.cos(Omega), np.sin(Omega)
        x = x_orb * cosO - y_orb * cosi * sinO
        y = x_orb * sinO + y_orb * cosi * cosO
        z = y_orb * sini

    # relativistic correction (F * e * sqrtA * sinE), F = -2*sqrt(mu)/c^2
    F = -4.442807633e-10
    dt_rel = F * e * eph["sqrtA"] * sinE

    dt_sv = (
        eph["SVclockBias"]
        + eph["SVclockDrift"] * (t - eph.get("Toc", eph["Toe"]))
        + eph["SVclockDriftRate"] * (t - eph.get("Toc", eph["Toe"])) ** 2
        + dt_rel
    )

    return np.array([x, y, z]), dt_sv
