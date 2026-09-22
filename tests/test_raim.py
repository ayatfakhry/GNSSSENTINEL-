import numpy as np

from gnss.positioning import solve_position, elevation_weights, C
from gnss.raim import run_raim, chi_square_threshold, horizontal_protection_level


def _clean_scenario(true_pos, n=10, seed=1):
    rng = np.random.default_rng(seed)
    sat_positions, pseudoranges, systems, obs = [], [], [], []
    for i in range(n):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        direction[2] = abs(direction[2]) * 0.6 + 0.4
        sat_pos = true_pos + direction * rng.uniform(20_000_000, 26_000_000)
        rng_true = np.linalg.norm(sat_pos - true_pos)
        sat_positions.append(sat_pos)
        pseudoranges.append(rng_true)
        systems.append("G")
        obs.append({"system": "G", "prn": i + 1, "snr": 35.0})
    return np.array(sat_positions), np.array(pseudoranges), systems, obs


def _solved(true_pos, pseudoranges, sat_positions, systems, obs):
    weights = elevation_weights(true_pos, sat_positions)
    result = solve_position(sat_positions, pseudoranges, systems, weights=weights, x0=true_pos)
    result["used_observations"] = obs
    result["sat_positions"] = sat_positions
    result["pseudoranges_corrected"] = pseudoranges
    result["systems_list"] = systems
    result["weights"] = weights
    return result


def test_chi_square_threshold_increases_with_redundancy():
    assert chi_square_threshold(5) < chi_square_threshold(20)


def test_clean_data_does_not_trigger_raim():
    true_pos = np.array([4000000.0, 500000.0, 4800000.0])
    sat_positions, pseudoranges, systems, obs = _clean_scenario(true_pos)
    sol = _solved(true_pos, pseudoranges, sat_positions, systems, obs)
    result = run_raim(sol)
    assert not result.fault_detected


def test_single_large_fault_is_detected_and_correctly_excluded():
    true_pos = np.array([4000000.0, 500000.0, 4800000.0])
    sat_positions, pseudoranges, systems, obs = _clean_scenario(true_pos)

    faulted_idx = 3
    pseudoranges_faulted = pseudoranges.copy()
    pseudoranges_faulted[faulted_idx] += 300.0  # 300 m blunder

    sol = _solved(true_pos, pseudoranges_faulted, sat_positions, systems, obs)
    result = run_raim(sol)

    assert result.fault_detected is True
    assert result.excluded_index == faulted_idx
    # position after exclusion should be much closer to truth than before
    pos_before_error = np.linalg.norm(sol["position"] - true_pos)
    pos_after_error = np.linalg.norm(result.solution_after_exclusion["position"] - true_pos)
    assert pos_after_error < pos_before_error
    assert pos_after_error < 1.0  # noiseless except for the one fault -> near-exact recovery


def test_hpl_is_positive_and_finite():
    true_pos = np.array([4000000.0, 500000.0, 4800000.0])
    sat_positions, pseudoranges, systems, obs = _clean_scenario(true_pos)
    sol = _solved(true_pos, pseudoranges, sat_positions, systems, obs)
    hpl = horizontal_protection_level(sol)
    assert hpl["hpl_m"] > 0
    assert np.isfinite(hpl["hpl_m"])


def test_hpl_grows_with_worse_geometry():
    """Fewer satellites (worse geometry, less redundancy) should generally
    give a larger (less protective) HPL than a well-observed case."""
    true_pos = np.array([4000000.0, 500000.0, 4800000.0])
    sat_positions, pseudoranges, systems, obs = _clean_scenario(true_pos, n=15, seed=3)
    sol_many = _solved(true_pos, pseudoranges, sat_positions, systems, obs)
    hpl_many = horizontal_protection_level(sol_many)["hpl_m"]

    sat_positions6, pseudoranges6, systems6, obs6 = _clean_scenario(true_pos, n=6, seed=3)
    sol_few = _solved(true_pos, pseudoranges6, sat_positions6, systems6, obs6)
    hpl_few = horizontal_protection_level(sol_few)["hpl_m"]

    assert hpl_few > hpl_many
