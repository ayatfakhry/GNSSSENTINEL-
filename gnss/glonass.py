"""
GLONASS satellite position from broadcast ephemeris — numerical integration.

Unlike GPS/Galileo/BeiDou, GLONASS does NOT broadcast Keplerian orbital
elements. It broadcasts the satellite's position, velocity, and lunisolar
acceleration at one reference instant, in PZ-90 (essentially WGS84 to within
a few cm for this purpose). To get the position at any other time you must
numerically integrate the equations of motion — this is a genuinely
different algorithm from the other three constellations, per the GLONASS
ICD (Appendix J) and as implemented in, e.g., RTKLIB's `glonass_orbit`.

We use 4th-order Runge-Kutta with a fixed step, which is the standard
approach and accurate to sub-meter level over the +/-15 minute propagation
intervals GLONASS ephemerides are valid for.
"""
import numpy as np

MU_GLO = 3.9860044e14       # m^3/s^2, PZ-90 gravitational constant
OMEGA_EARTH_GLO = 7.292115e-5  # rad/s
A_EARTH = 6378136.0         # m, PZ-90 semi-major axis
J2 = 1.0826257e-3           # PZ-90 second zonal harmonic


def _accel(state):
    """State = [x, y, z, vx, vy, vz]; returns d(state)/dt including Earth's
    oblateness (J2) term AND the Coriolis + centrifugal terms required
    because this integration runs in the *rotating* ECEF/PZ-90 frame (the
    broadcast ephemeris gives position/velocity in that rotating frame, not
    an inertial one) -- per GLONASS ICD Appendix J. Omitting these two terms
    was the original bug here: it produced errors of hundreds of km over a
    30-minute propagation instead of the expected meter-level accuracy.
    Lunisolar acceleration is taken from the broadcast ephemeris directly
    (added by the caller) since it's given, not modeled."""
    x, y, z, vx, vy, vz = state
    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    r3 = r2 * r

    common = 1.5 * J2 * MU_GLO * A_EARTH**2 / (r3 * r2)
    zr2 = (z / r) ** 2
    w2 = OMEGA_EARTH_GLO**2

    ax = -MU_GLO * x / r3 - common * x * (1 - 5 * zr2) + w2 * x + 2 * OMEGA_EARTH_GLO * vy
    ay = -MU_GLO * y / r3 - common * y * (1 - 5 * zr2) + w2 * y - 2 * OMEGA_EARTH_GLO * vx
    az = -MU_GLO * z / r3 - common * z * (3 - 5 * zr2)

    return np.array([vx, vy, vz, ax, ay, az])


def _rk4_step(state, accel_lunisolar, h):
    def deriv(s):
        base = _accel(s)
        base[3:] += accel_lunisolar
        return base

    k1 = deriv(state)
    k2 = deriv(state + h / 2 * k1)
    k3 = deriv(state + h / 2 * k2)
    k4 = deriv(state + h * k3)
    return state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def glonass_satellite_position(eph: dict, t_offset: float, step: float = 30.0):
    """Propagate a GLONASS satellite from its reference epoch to `t_offset`
    seconds later (negative = propagate backward) using RK4.

    `eph` must contain X, Y, Z (m), dX, dY, dZ (m/s), dX2, dY2, dZ2 (m/s^2,
    the broadcast lunisolar acceleration), and SVclockBias.
    """
    state = np.array([eph["X"], eph["Y"], eph["Z"], eph["dX"], eph["dY"], eph["dZ"]])
    accel_ls = np.array([eph["dX2"], eph["dY2"], eph["dZ2"]])

    remaining = t_offset
    direction = 1 if remaining >= 0 else -1
    h = direction * step

    while abs(remaining) > 1e-6:
        this_h = h if abs(remaining) >= step else remaining
        state = _rk4_step(state, accel_ls, this_h)
        remaining -= this_h

    dt_sv = eph["SVclockBias"]  # GLONASS also has -TauN sign convention handled at parse time
    return state[:3], dt_sv
