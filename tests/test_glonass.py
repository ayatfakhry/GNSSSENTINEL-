import numpy as np
import georinex as gr

from gnss.glonass import glonass_satellite_position, _rk4_step, _accel

NAV_FILE = "data/OPEC00NOR_S_20220010000_01D_RN.rnx"


def _first_two_records(sv="R01"):
    nav = gr.load(NAV_FILE)
    sub = nav.sel(sv=sv)
    valid = np.where(~np.isnan(sub["X"].values))[0]
    recs = []
    for idx in valid[:2]:
        rec = sub.isel(time=idx)
        recs.append({v: float(rec[v].values) for v in nav.data_vars})
    return recs


def test_orbital_radius_is_physically_sensible():
    eph = _first_two_records()[0]
    pos, _ = glonass_satellite_position(eph, 0.0)
    radius_km = np.linalg.norm(pos) / 1000
    # GLONASS nominal orbital radius ~25,500 km
    assert 25000 < radius_km < 26000


def test_forward_backward_round_trip_is_reversible():
    """RK4 self-consistency: propagating forward then back by the same
    amount must return (very close) to the start -- this checks the
    integrator's arithmetic, not the underlying physics model."""
    eph = _first_two_records()[0]
    state = np.array([eph["X"], eph["Y"], eph["Z"], eph["dX"], eph["dY"], eph["dZ"]])
    accel_ls = np.array([eph["dX2"], eph["dY2"], eph["dZ2"]])
    s = state.copy()
    for _ in range(20):
        s = _rk4_step(s, accel_ls, 30.0)
    for _ in range(20):
        s = _rk4_step(s, accel_ls, -30.0)
    assert np.linalg.norm(s[:3] - state[:3]) < 1e-4


def test_consecutive_broadcasts_are_self_consistent():
    """The actual regression test for the Coriolis/centrifugal bug: before
    the fix, this failed by hundreds of km; a physically-correct propagator
    should match the next real broadcast to a few meters over 30 minutes."""
    eph0, eph1 = _first_two_records()
    dt = (eph1.get("_time", 0) or 1800.0)  # broadcasts here are 30 min apart
    pos_pred, _ = glonass_satellite_position(eph0, 1800.0)
    # compare against the next broadcast's own (tk=0) position
    pos_true = np.array([eph1["X"], eph1["Y"], eph1["Z"]])
    error_m = np.linalg.norm(pos_pred - pos_true)
    assert error_m < 50  # GLONASS broadcast ephemeris is accurate to a few meters


def test_acceleration_includes_coriolis_and_centrifugal_terms():
    """Direct regression guard: a stationary-in-inertial-sense test state
    should feel a net outward (centrifugal-dominated) contribution once the
    Coriolis/centrifugal terms are present; this fails silently if someone
    strips those terms back out, which is exactly the bug that shipped
    once already in this project."""
    r = 25_500_000.0
    state = np.array([r, 0.0, 0.0, 0.0, 0.0, 0.0])  # zero velocity in ECEF
    accel = _accel(state)
    # with velocity zero, Coriolis vanishes but centrifugal (w^2 * x) must
    # still appear; check the x-acceleration is less negative than pure
    # two-body gravity would give (i.e. centrifugal term is present)
    from gnss.glonass import MU_GLO, OMEGA_EARTH_GLO
    pure_gravity_ax = -MU_GLO * r / r**3
    assert accel[3] > pure_gravity_ax  # centrifugal term partially offsets gravity
