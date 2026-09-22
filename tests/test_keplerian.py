import numpy as np

from gnss.keplerian import keplerian_satellite_position
from gnss.rinex_nav_parser import parse_nav_file

DATA = "data"


def _load_first_ephemeris(path, system):
    recs = parse_nav_file(f"{DATA}/{path}", system)
    prn = sorted(recs.keys())[0]
    return prn, recs[prn]


def test_gps_orbital_radius_is_physically_sensible():
    prn, records = _load_first_ephemeris("OPEC00NOR_S_20220010000_01D_GN.rnx", "G")
    eph = records[0]
    pos, _ = keplerian_satellite_position(eph, eph["Toe"], "G")
    radius_km = np.linalg.norm(pos) / 1000
    # GPS MEO nominal orbital radius ~26,560 km
    assert 26000 < radius_km < 27200


def test_galileo_orbital_radius_is_physically_sensible():
    prn, records = _load_first_ephemeris("OPEC00NOR_S_20220010000_01D_EN.rnx", "E")
    eph = records[0]
    pos, _ = keplerian_satellite_position(eph, eph["Toe"], "E")
    radius_km = np.linalg.norm(pos) / 1000
    # Galileo nominal orbital radius ~29,600 km
    assert 29000 < radius_km < 30200


def test_consecutive_gps_broadcasts_are_self_consistent():
    """The regression test that would have caught the GLONASS-style bug
    here too, if one existed: predicting forward from one real broadcast
    should closely match the next real broadcast for the same satellite."""
    prn, records = _load_first_ephemeris("OPEC00NOR_S_20220010000_01D_GN.rnx", "G")
    assert len(records) >= 2
    eph0, eph1 = records[0], records[1]
    pos_pred, _ = keplerian_satellite_position(eph0, eph1["Toe"], "G")
    pos_true, _ = keplerian_satellite_position(eph1, eph1["Toe"], "G")
    error_m = np.linalg.norm(pos_pred - pos_true)
    assert error_m < 50  # GPS broadcast ephemeris is accurate to a few meters


def test_consecutive_galileo_broadcasts_are_self_consistent():
    prn, records = _load_first_ephemeris("OPEC00NOR_S_20220010000_01D_EN.rnx", "E")
    assert len(records) >= 2
    eph0, eph1 = records[0], records[1]
    pos_pred, _ = keplerian_satellite_position(eph0, eph1["Toe"], "E")
    pos_true, _ = keplerian_satellite_position(eph1, eph1["Toe"], "E")
    error_m = np.linalg.norm(pos_pred - pos_true)
    assert error_m < 50
