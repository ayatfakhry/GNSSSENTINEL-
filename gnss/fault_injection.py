"""
Synthetic pseudorange fault injection, used only for evaluation.

Real GNSS faults (multipath, RF interference, receiver glitches, spoofing)
do happen in this real dataset, but they aren't labeled -- there's no
ground truth telling us which epochs/satellites were faulted. So, exactly
as with the NASA anomaly benchmark in the SentinelOps project, we inject
KNOWN synthetic faults on top of otherwise-real observations, so we have
ground truth to measure detection precision/recall against. The
geometry, orbits, and receiver clock behavior are all real; only the fault
itself is synthetic and its presence is clearly disclosed everywhere it's
used (README, dashboard, reports).
"""
import random

FAULT_TYPES = ("step", "ramp", "multipath_like")


def inject_faults(observations: list, n_faults: int = 1, rng: random.Random = None):
    """Returns (faulted_observations, fault_labels) where fault_labels is a
    dict {(system, prn): magnitude_m} for every satellite that was faulted."""
    rng = rng or random.Random()
    faulted = [dict(o) for o in observations]
    if not faulted or n_faults <= 0:
        return faulted, {}

    n_faults = min(n_faults, len(faulted))
    targets = rng.sample(range(len(faulted)), n_faults)
    labels = {}

    for idx in targets:
        fault_type = rng.choice(FAULT_TYPES)
        if fault_type == "step":
            magnitude = rng.uniform(15, 150) * rng.choice([-1, 1])
        elif fault_type == "ramp":
            magnitude = rng.uniform(30, 300) * rng.choice([-1, 1])
        else:  # multipath_like: smaller, more plausible everyday fault
            magnitude = rng.uniform(5, 40) * rng.choice([-1, 1])

        faulted[idx]["pseudorange"] += magnitude
        key = (faulted[idx]["system"], faulted[idx]["prn"])
        labels[key] = magnitude

    return faulted, labels
