import warnings
warnings.filterwarnings("ignore")

import numpy as np
import georinex as gr

from gnss.data_loader import OBS_FILE, load_navigation, get_epoch_observations, build_ephemeris_lookup, OPEC_TRUE_ECEF
from gnss.time_systems import datetime64_to_gps_sow, gpst_datetime_to_utc
from gnss.pipeline import compute_epoch_solution
from gnss.raim import horizontal_protection_level

WINDOWS = [
    ("2022-01-01T02:00:00", "2022-01-01T02:03:00"),
    ("2022-01-01T08:00:00", "2022-01-01T08:03:00"),
    ("2022-01-01T14:00:00", "2022-01-01T14:03:00"),
    ("2022-01-01T20:00:00", "2022-01-01T20:03:00"),
]

nav = load_navigation()

gps_only_errs, gps_only_hpl, gps_only_sats = [], [], []
combined_errs, combined_hpl, combined_sats = [], [], []

for start, end in WINDOWS:
    obs = gr.load(OBS_FILE, tlim=[start, end])
    x0_gps, x0_combined = None, None
    for i in range(obs.time.shape[0]):
        epoch_obs, t = get_epoch_observations(obs, i)
        week, gps_sow = datetime64_to_gps_sow(t)
        utc = gpst_datetime_to_utc(t)
        t_context = {"gps_sow": gps_sow, "utc": utc}
        ephs = build_ephemeris_lookup(nav, {"G": gps_sow, "E": gps_sow, "C": gps_sow}, utc)

        gps_obs = [o for o in epoch_obs if o["system"] == "G"]
        sol_gps = compute_epoch_solution(gps_obs, ephs, t_context, x0=x0_gps)
        if sol_gps.get("converged"):
            x0_gps = sol_gps["position"]
            gps_only_errs.append(np.linalg.norm(sol_gps["position"] - OPEC_TRUE_ECEF))
            gps_only_hpl.append(horizontal_protection_level(sol_gps)["hpl_m"])
            gps_only_sats.append(sol_gps["n_sats"])

        sol_combined = compute_epoch_solution(epoch_obs, ephs, t_context, x0=x0_combined)
        if sol_combined.get("converged"):
            x0_combined = sol_combined["position"]
            combined_errs.append(np.linalg.norm(sol_combined["position"] - OPEC_TRUE_ECEF))
            combined_hpl.append(horizontal_protection_level(sol_combined)["hpl_m"])
            combined_sats.append(sol_combined["n_sats"])

print(f"{'':20} {'mean_err_m':>12} {'median_err_m':>14} {'mean_HPL_m':>12} {'mean_sats':>10} {'n_epochs':>9}")
for label, errs, hpls, sats in [
    ("GPS only", gps_only_errs, gps_only_hpl, gps_only_sats),
    ("GPS+GLONASS+Galileo", combined_errs, combined_hpl, combined_sats),
]:
    print(f"{label:20} {np.mean(errs):12.2f} {np.median(errs):14.2f} "
          f"{np.mean(hpls):12.2f} {np.mean(sats):10.1f} {len(errs):9d}")

improvement = (1 - np.mean(combined_errs) / np.mean(gps_only_errs)) * 100
print(f"\nMean position error improvement from adding GLONASS+Galileo: {improvement:.1f}%")
hpl_improvement = (1 - np.mean(combined_hpl) / np.mean(gps_only_hpl)) * 100
print(f"Mean HPL (protection level) improvement: {hpl_improvement:.1f}%")
