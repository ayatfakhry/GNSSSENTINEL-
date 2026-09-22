import numpy as np

from gnss.positioning import solve_position, C


def _synthetic_scenario(true_pos, clock_offsets_m, n_per_system=6, seed=0):
    """Places fake satellites at random directions/ranges around a known
    true receiver position, computes EXACT pseudoranges (geometric range +
    that system's clock offset, no noise), so a correct WLS solver must
    recover true_pos and clock_offsets_m to near machine precision."""
    rng = np.random.default_rng(seed)
    sat_positions, pseudoranges, systems = [], [], []
    for system, clk in clock_offsets_m.items():
        for _ in range(n_per_system):
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            # keep satellites above the local horizon-ish (roughly), and at
            # a realistic MEO-like range
            direction[2] = abs(direction[2]) * 0.6 + 0.4
            sat_pos = true_pos + direction * rng.uniform(20_000_000, 26_000_000)
            rng_true = np.linalg.norm(sat_pos - true_pos)
            pseudoranges.append(rng_true + clk)
            sat_positions.append(sat_pos)
            systems.append(system)
    return np.array(sat_positions), np.array(pseudoranges), systems


def test_wls_recovers_exact_position_single_system():
    true_pos = np.array([4000000.0, 500000.0, 4800000.0])
    sat_positions, pseudoranges, systems = _synthetic_scenario(true_pos, {"G": 12345.6})
    result = solve_position(sat_positions, pseudoranges, systems, x0=true_pos + 1000)
    assert result["converged"]
    assert np.linalg.norm(result["position"] - true_pos) < 1e-3


def test_wls_recovers_exact_position_and_clocks_multi_system():
    true_pos = np.array([3149785.9652, 598260.8822, 5495348.4927])  # real OPEC coords
    clocks = {"G": 5000.0, "R": -3200.0, "E": 800.0}
    sat_positions, pseudoranges, systems = _synthetic_scenario(true_pos, clocks, n_per_system=5)
    result = solve_position(sat_positions, pseudoranges, systems, x0=true_pos + 5000)

    assert result["converged"]
    assert np.linalg.norm(result["position"] - true_pos) < 1e-3
    for sys, clk_m in clocks.items():
        recovered_m = result["clock_offsets"][sys] * C
        assert abs(recovered_m - clk_m) < 1e-3


def test_wls_reports_correct_redundancy():
    true_pos = np.array([4000000.0, 500000.0, 4800000.0])
    sat_positions, pseudoranges, systems = _synthetic_scenario(
        true_pos, {"G": 0.0, "R": 0.0}, n_per_system=4
    )
    result = solve_position(sat_positions, pseudoranges, systems, x0=true_pos)
    # 8 observations, 3 position unknowns + 2 clock unknowns = 5 -> redundancy 3
    assert result["n_unknowns"] == 5
    assert result["redundancy"] == 3


def test_wls_fails_gracefully_with_too_few_satellites():
    true_pos = np.array([4000000.0, 500000.0, 4800000.0])
    sat_positions, pseudoranges, systems = _synthetic_scenario(true_pos, {"G": 0.0}, n_per_system=2)
    result = solve_position(sat_positions, pseudoranges, systems, x0=true_pos)
    assert result["converged"] is False
