import warnings
warnings.filterwarnings("ignore")
import random

import numpy as np
import georinex as gr

from gnss.data_loader import OBS_FILE, load_navigation, get_epoch_observations, build_ephemeris_lookup
from gnss.time_systems import datetime64_to_gps_sow, gpst_datetime_to_utc
from gnss.pipeline import compute_epoch_solution
from gnss.fault_injection import inject_faults
from gnss.raim import run_raim
from gnss.ml_raim import extract_features, MLFaultDetector

rng = random.Random(7)  # different seed from training, for a clean held-out comparison

WINDOWS = [
    ("2022-01-01T01:00:00", "2022-01-01T01:05:00"),
    ("2022-01-01T07:00:00", "2022-01-01T07:05:00"),
    ("2022-01-01T13:00:00", "2022-01-01T13:05:00"),
    ("2022-01-01T19:00:00", "2022-01-01T19:05:00"),
]

detector = MLFaultDetector.load("gnss/models/ml_fault_detector.joblib")
nav = load_navigation()

results = {1: {"classical": [], "ml": []}, 2: {"classical": [], "ml": []}}

for start, end in WINDOWS:
    obs = gr.load(OBS_FILE, tlim=[start, end])
    for i in range(obs.time.shape[0]):
        epoch_obs, t = get_epoch_observations(obs, i)
        if len(epoch_obs) < 10:
            continue
        week, gps_sow = datetime64_to_gps_sow(t)
        utc = gpst_datetime_to_utc(t)
        t_context = {"gps_sow": gps_sow, "utc": utc}
        ephs = build_ephemeris_lookup(nav, {"G": gps_sow, "E": gps_sow, "C": gps_sow}, utc)

        for n_faults in (1, 2):
            faulted_obs, labels = inject_faults(epoch_obs, n_faults=n_faults, rng=rng)
            sol = compute_epoch_solution(faulted_obs, ephs, t_context)
            if not sol.get("converged"):
                continue

            true_faulted_keys = set(labels.keys())
            sat_keys = [(o["system"], o["prn"]) for o in sol["used_observations"]]

            # classical: single-exclusion RAIM -> at most 1 satellite flagged
            raim = run_raim(sol)
            classical_flagged = {sat_keys[raim.excluded_index]} if raim.excluded_index is not None else set()

            # ML: flag every satellite with fault probability >= 0.5
            feats = extract_features(sol)
            probs = detector.predict_proba(feats)
            ml_flagged = {sat_keys[j] for j in range(len(sat_keys)) if probs[j] >= 0.5}

            def prf(flagged, truth, universe):
                tp = len(flagged & truth)
                fp = len(flagged - truth)
                fn = len(truth - flagged)
                precision = tp / (tp + fp) if (tp + fp) else (1.0 if not truth else 0.0)
                recall = tp / (tp + fn) if (tp + fn) else 1.0
                return precision, recall

            universe = set(sat_keys)
            results[n_faults]["classical"].append(prf(classical_flagged, true_faulted_keys, universe))
            results[n_faults]["ml"].append(prf(ml_flagged, true_faulted_keys, universe))

print(f"{'faults':>7} {'method':>10} {'precision':>10} {'recall':>8} {'n_epochs':>9}")
for n_faults in (1, 2):
    for method in ("classical", "ml"):
        vals = results[n_faults][method]
        if not vals:
            continue
        p = np.mean([v[0] for v in vals])
        r = np.mean([v[1] for v in vals])
        print(f"{n_faults:7d} {method:>10} {p:10.3f} {r:8.3f} {len(vals):9d}")
