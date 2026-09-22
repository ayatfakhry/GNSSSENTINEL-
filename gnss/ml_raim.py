"""
ML layer on top of classical RAIM.

Classical snapshot RAIM (gnss/raim.py) is a chi-square test plus single-
satellite Fault Detection and Exclusion -- a well-known limitation is that
it's built around a *single*-fault assumption: with two or more faulty
satellites at once, excluding only the single worst residual often isn't
enough to pass the test, and can even exclude the wrong (innocent)
satellite if a second fault distorts the position estimate.

This module trains a small, fully transparent classifier (logistic
regression) per satellite-observation, using the same normalized residual
RAIM already computes plus two independent signal-quality indicators
(elevation angle, C/N0) that a chi-square test on the residual vector alone
doesn't use. It's deliberately simple -- the point is a well-evaluated,
honestly-reported complement to the classical method, not a large model.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = ["abs_normalized_residual", "elevation_deg", "snr_dbhz", "redundancy"]


def extract_features(wls_result: dict) -> np.ndarray:
    """One feature row per satellite used in the solution. Requires the
    dict returned by pipeline.compute_epoch_solution (after a WLS solve)."""
    H = wls_result["H"]
    Qxx = wls_result["Qxx"]
    weights = wls_result["weights"]
    residuals = wls_result["residuals"]
    sat_positions = wls_result["sat_positions"]
    rcvr = wls_result["position"]
    redundancy = wls_result["redundancy"]

    n = len(residuals)
    Qvv_diag = np.array([1 / weights[i] - (H[i] @ Qxx @ H[i]) for i in range(n)])
    Qvv_diag = np.clip(Qvv_diag, 1e-6, None)
    normalized = np.abs(residuals) / np.sqrt(Qvv_diag)

    up = rcvr / np.linalg.norm(rcvr)
    rows = []
    for i in range(n):
        los = (sat_positions[i] - rcvr)
        los = los / np.linalg.norm(los)
        elev_deg = np.degrees(np.arcsin(np.clip(np.dot(up, los), -1, 1)))
        snr = wls_result["used_observations"][i].get("snr", 30.0)
        rows.append([normalized[i], elev_deg, snr, redundancy])
    return np.array(rows)


class MLFaultDetector:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(class_weight="balanced", max_iter=1000)
        self.fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        self.fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("MLFaultDetector.fit() must be called before predict_proba()")
        Xs = self.scaler.transform(X)
        return self.model.predict_proba(Xs)[:, 1]

    def save(self, path: str):
        import joblib
        joblib.dump({"scaler": self.scaler, "model": self.model, "fitted": self.fitted}, path)

    @classmethod
    def load(cls, path: str):
        import joblib
        state = joblib.load(path)
        obj = cls()
        obj.scaler, obj.model, obj.fitted = state["scaler"], state["model"], state["fitted"]
        return obj
