import warnings
warnings.filterwarnings("ignore")
import random

import numpy as np
import georinex as gr
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

from gnss.data_loader import OBS_FILE, load_navigation, get_epoch_observations, build_ephemeris_lookup
from gnss.time_systems import datetime64_to_gps_sow, gpst_datetime_to_utc
from gnss.pipeline import compute_epoch_solution
from gnss.fault_injection import inject_faults
from gnss.ml_raim import extract_features, MLFaultDetector

rng = random.Random(42)

# spread sample windows across the day for varied satellite geometry
WINDOWS = [
    ("2022-01-01T00:00:00", "2022-01-01T00:06:00"),
    ("2022-01-01T03:00:00", "2022-01-01T03:06:00"),
    ("2022-01-01T06:00:00", "2022-01-01T06:06:00"),
    ("2022-01-01T09:00:00", "2022-01-01T09:06:00"),
    ("2022-01-01T12:00:00", "2022-01-01T12:06:00"),
    ("2022-01-01T15:00:00", "2022-01-01T15:06:00"),
    ("2022-01-01T18:00:00", "2022-01-01T18:06:00"),
    ("2022-01-01T21:00:00", "2022-01-01T21:06:00"),
]

print("Loading navigation data...")
nav = load_navigation()

X_all, y_all = [], []
n_epochs_used = 0

for start, end in WINDOWS:
    print(f"Window {start} - {end}")
    obs = gr.load(OBS_FILE, tlim=[start, end])
    for i in range(obs.time.shape[0]):
        epoch_obs, t = get_epoch_observations(obs, i)
        if len(epoch_obs) < 8:
            continue
        week, gps_sow = datetime64_to_gps_sow(t)
        utc = gpst_datetime_to_utc(t)
        t_context = {"gps_sow": gps_sow, "utc": utc}
        ephs = build_ephemeris_lookup(nav, {"G": gps_sow, "E": gps_sow, "C": gps_sow}, utc)

        # half of epochs clean, half with 1-2 injected faults
        n_faults = rng.choice([0, 0, 1, 1, 2])
        faulted_obs, labels = inject_faults(epoch_obs, n_faults=n_faults, rng=rng)

        sol = compute_epoch_solution(faulted_obs, ephs, t_context)
        if not sol.get("converged"):
            continue

        feats = extract_features(sol)
        y = np.array([
            1 if (o["system"], o["prn"]) in labels else 0
            for o in sol["used_observations"]
        ])
        X_all.append(feats)
        y_all.append(y)
        n_epochs_used += 1

X = np.vstack(X_all)
y = np.concatenate(y_all)
print(f"\nTotal epochs used: {n_epochs_used}, total satellite-observations: {len(y)}, faulted: {y.sum()}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

detector = MLFaultDetector()
detector.fit(X_train, y_train)

probs = detector.predict_proba(X_test)
preds = (probs >= 0.5).astype(int)

print("\n=== ML fault detector evaluation (held-out test set) ===")
print(classification_report(y_test, preds, target_names=["clean", "faulted"]))
print("ROC AUC:", roc_auc_score(y_test, probs))

detector.save("gnss/models/ml_fault_detector.joblib")
print("\nSaved model to gnss/models/ml_fault_detector.joblib")
