"""
Classical Receiver Autonomous Integrity Monitoring (RAIM).

Given a converged WLS solution, tests whether the residuals are consistent
with pure measurement noise (chi-square goodness-of-fit test on the
weighted sum of squared residuals) and, if not, tries excluding the single
satellite with the largest normalized residual and re-solving -- the
standard "Fault Detection and Exclusion" (FDE) procedure from GNSS
integrity-monitoring literature (Parkinson & Axelrad 1988; the same
approach used operationally in aviation receivers).

This is real estimation-theory content: a hypothesis test on the
least-squares residual vector, not a machine-learning model. See
gnss/raim_ml.py for the complementary ML layer, which helps specifically
where classical single-fault RAIM is known to struggle: multiple
simultaneous faults.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from gnss.positioning import solve_position, local_enu_basis


def horizontal_protection_level(wls_result: dict, false_alarm_prob: float = 1e-3) -> dict:
    """
    Horizontal Protection Level (HPL): the "slope method" from Brown's
    Weighted RAIM (Brown, 1992 -- the standard reference for this, used in
    essentially every RAIM textbook treatment and the conceptual basis for
    the aviation GPS/WAAS RAIM MOPS). Answers a different question than
    detection alone: not "is there a fault right now", but "if an
    UNDETECTED fault were present, how far could it push my horizontal
    position before the RAIM test would have caught it" -- i.e. the
    position-error bound you can trust *even without* a detected fault.

    Method: for a single-satellite range bias b on satellite i, the WLS
    solution shifts by A(:,i)*b, where A = Qxx H^T W (the horizontal part
    of that shift, per unit b, is satellite i's "gain"). Separately, that
    same bias grows the RAIM test statistic by b^2 * S_i, where S_i =
    1/Qvv_ii is satellite i's redundancy-derived sensitivity -- so the
    largest bias that could still go undetected (test statistic exactly at
    the threshold) is b_i = sqrt(threshold / S_i). HPL is the worst case
    (over all satellites) of gain_i * b_i: the horizontal error you could
    have from the biggest bias RAIM would just barely fail to catch.

    Disclosed simplification: threshold is the same false-alarm threshold
    used for detection, not a separate noncentral-chi-square inversion at a
    target missed-detection probability -- a fuller aviation-grade
    treatment does the latter, which raises HPL somewhat for very small
    P_missed_detection. This function's HPL is correspondingly a bit
    optimistic under that acknowledged simplification. It also captures
    only the fault-detection-limited component of protection level;
    operational (e.g. WAAS MOPS) HPL formulas also fold in a separate
    fault-free nominal-accuracy term and report the larger of the two --
    not implemented here, so on an ordinary noisy-but-fault-free epoch this
    HPL can occasionally sit below the actual position error, since it was
    never meant to bound *that* failure mode.
    """
    H = wls_result["H"]
    Qxx = wls_result["Qxx"]
    weights = wls_result["weights"]
    residuals = wls_result["residuals"]
    threshold = chi_square_threshold(wls_result["redundancy"], false_alarm_prob)

    W = np.diag(weights)
    A = Qxx @ H.T @ W  # m x n

    east, north, _ = local_enu_basis(wls_result["position"])
    A_pos = A[:3, :]  # 3 x n
    A_east = east @ A_pos
    A_north = north @ A_pos
    gain = np.sqrt(A_east**2 + A_north**2)  # horizontal position error per unit range bias (dimensionless)

    # per-satellite sensitivity: how much a bias b_i on satellite i alone
    # grows the test statistic (Δstat = b_i^2 * S_i), so the bias that
    # would *just* reach the detection threshold is b_i = sqrt(threshold/S_i)
    n = len(residuals)
    Qvv_diag = np.array([1 / weights[i] - (H[i] @ Qxx @ H[i]) for i in range(n)])
    Qvv_diag = np.clip(Qvv_diag, 1e-9, None)  # Qvv_i = 1/S_i

    max_undetected_bias = np.sqrt(threshold * Qvv_diag)  # meters, per satellite
    hpl_per_sat = gain * max_undetected_bias

    worst = int(np.argmax(hpl_per_sat))
    hpl = float(hpl_per_sat[worst])

    return {
        "hpl_m": hpl,
        "worst_satellite_index": worst,
        "slopes": gain,
        "hpl_per_satellite": hpl_per_sat,
        "threshold": threshold,
    }


@dataclass
class RaimResult:
    fault_detected: bool
    test_statistic: float
    threshold: float
    excluded_index: int = None          # index into the ORIGINAL observation list, or None
    excluded_system: str = None
    excluded_prn: int = None
    solution_after_exclusion: dict = None


def chi_square_threshold(redundancy: int, false_alarm_prob: float = 1e-3) -> float:
    """Critical value for the RAIM test statistic at the given false-alarm
    probability, for the given degrees of freedom (redundancy = n_obs -
    n_unknowns). A stricter (smaller) false-alarm probability -> higher
    threshold -> less sensitive to small faults but fewer nuisance alarms;
    1e-3 is a common aviation-RAIM-literature choice."""
    if redundancy <= 0:
        return np.inf
    return chi2.ppf(1 - false_alarm_prob, df=redundancy)


def run_raim(wls_result: dict, false_alarm_prob: float = 1e-3) -> RaimResult:
    """Classical snapshot RAIM: chi-square detection, then single-fault
    exclusion of the worst satellite (by normalized residual) if the test
    fails and there's enough redundancy left to still form a solution.

    Takes the full dict returned by pipeline.compute_epoch_solution
    directly (not separate arrays) so the pseudoranges/weights/positions
    used in re-solving are guaranteed to be exactly the ones the original
    solve used -- passing mismatched arrays here silently produces a
    nonsense "solution after exclusion"."""
    sat_positions = wls_result["sat_positions"]
    pseudoranges = wls_result["pseudoranges_corrected"]
    systems = wls_result["systems_list"]
    weights = wls_result["weights"]
    residuals = wls_result["residuals"]
    redundancy = wls_result["redundancy"]
    W = np.diag(weights)

    test_stat = float(residuals @ W @ residuals)
    threshold = chi_square_threshold(redundancy, false_alarm_prob)

    if test_stat <= threshold or redundancy <= 1:
        return RaimResult(fault_detected=test_stat > threshold, test_statistic=test_stat, threshold=threshold)

    # normalize residuals by their own standard error (diagonal of the
    # residual covariance, Qvv = W^-1 - H Qxx H^T) to find the most
    # suspicious single observation
    H = wls_result["H"]
    Qxx = wls_result["Qxx"]
    Qvv_diag = np.array([1 / weights[i] - (H[i] @ Qxx @ H[i]) for i in range(len(residuals))])
    Qvv_diag = np.clip(Qvv_diag, 1e-6, None)
    normalized = np.abs(residuals) / np.sqrt(Qvv_diag)
    worst = int(np.argmax(normalized))

    keep = [i for i in range(len(residuals)) if i != worst]
    if len(keep) < 3 + len(set(systems[i] for i in keep)):
        # not enough left to re-solve with per-system clocks
        return RaimResult(fault_detected=True, test_statistic=test_stat, threshold=threshold)

    retry = solve_position(
        sat_positions[keep], pseudoranges[keep], [systems[i] for i in keep],
        weights=weights[keep], x0=wls_result["position"],
    )

    return RaimResult(
        fault_detected=True,
        test_statistic=test_stat,
        threshold=threshold,
        excluded_index=worst,
        excluded_system=systems[worst],
        excluded_prn=wls_result["used_observations"][worst]["prn"],
        solution_after_exclusion=retry,
    )
