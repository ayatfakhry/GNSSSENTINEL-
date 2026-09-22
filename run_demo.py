"""GNSSentinel CLI demo.

Usage:
    python run_demo.py                              # 5 min, no injected fault
    python run_demo.py --start 06:00:00 --minutes 5 --inject
"""
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import georinex as gr

from gnss.data_loader import OBS_FILE, load_navigation, get_epoch_observations, build_ephemeris_lookup, OPEC_TRUE_ECEF
from gnss.time_systems import datetime64_to_gps_sow, gpst_datetime_to_utc
from gnss.pipeline import compute_epoch_solution
from gnss.raim import run_raim, horizontal_protection_level
from gnss.fault_injection import inject_faults
from gnss.ml_raim import extract_features, MLFaultDetector

import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="06:00:00", help="HH:MM:SS on 2022-01-01")
    ap.add_argument("--minutes", type=int, default=5)
    ap.add_argument("--inject", action="store_true", help="inject 1-2 synthetic faults per epoch")
    args = ap.parse_args()

    start = f"2022-01-01T{args.start}"
    end_h, end_m, end_s = args.start.split(":")
    end_dt = f"2022-01-01T{int(end_h):02d}:{int(end_m)+args.minutes:02d}:{end_s}"

    print(f"Loading navigation data...")
    nav = load_navigation()
    print(f"Loading observations {start} to {end_dt}...")
    obs = gr.load(OBS_FILE, tlim=[start, end_dt])
    print(f"  {obs.time.shape[0]} epochs loaded\n")

    ml = None
    try:
        ml = MLFaultDetector.load("gnss/models/ml_fault_detector.joblib")
    except Exception:
        print("(no trained ML model found -- run train_ml_raim.py first for the ML column)\n")

    rng = random.Random(123)
    x0 = None
    errors, raim_flags, ml_flags = [], [], []

    header = f"{'time':20} {'sats':>4} {'err_m':>8} {'HPL_m':>7} {'RAIM':>6} {'inject':>8} {'ML_flag':>8}"
    print(header)
    print("-" * len(header))

    for i in range(obs.time.shape[0]):
        epoch_obs, t = get_epoch_observations(obs, i)
        if len(epoch_obs) < 8:
            continue

        injected_label = ""
        if args.inject:
            n_faults = rng.choice([1, 2])
            epoch_obs, labels = inject_faults(epoch_obs, n_faults=n_faults, rng=rng)
            injected_label = "+".join(f"{s}{p}" for s, p in labels.keys())

        week, gps_sow = datetime64_to_gps_sow(t)
        utc = gpst_datetime_to_utc(t)
        t_context = {"gps_sow": gps_sow, "utc": utc}
        ephs = build_ephemeris_lookup(nav, {"G": gps_sow, "E": gps_sow, "C": gps_sow}, utc)

        sol = compute_epoch_solution(epoch_obs, ephs, t_context, x0=x0)
        if not sol.get("converged"):
            print(f"{str(t):20} {'--':>4} {'--':>8} {'--':>7} {'--':>6} {injected_label:>8} {'--':>8}")
            continue
        x0 = sol["position"]
        err = np.linalg.norm(sol["position"] - OPEC_TRUE_ECEF)
        errors.append(err)
        hpl = horizontal_protection_level(sol)["hpl_m"]

        raim = run_raim(sol)
        raim_flags.append(raim.fault_detected)
        raim_str = "FAULT" if raim.fault_detected else "ok"

        ml_str = "--"
        if ml is not None:
            feats = extract_features(sol)
            probs = ml.predict_proba(feats)
            n_flagged = int((probs >= 0.5).sum())
            ml_flags.append(n_flagged)
            ml_str = str(n_flagged)

        print(f"{str(t):20} {sol['n_sats']:4d} {err:8.2f} {hpl:7.1f} {raim_str:>6} {injected_label:>8} {ml_str:>8}")

    print("\n=== Summary ===")
    print(f"Mean position error: {np.mean(errors):.2f} m  (median {np.median(errors):.2f} m, n={len(errors)})")
    print(f"RAIM flagged {sum(raim_flags)}/{len(raim_flags)} epochs")


if __name__ == "__main__":
    main()
