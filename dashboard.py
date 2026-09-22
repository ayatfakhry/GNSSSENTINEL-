"""GNSSentinel — Streamlit dashboard. Run with: streamlit run dashboard.py"""
import warnings
warnings.filterwarnings("ignore")
import random

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import georinex as gr

from gnss.data_loader import OBS_FILE, load_navigation, get_epoch_observations, build_ephemeris_lookup, OPEC_TRUE_ECEF
from gnss.time_systems import datetime64_to_gps_sow, gpst_datetime_to_utc
from gnss.pipeline import compute_epoch_solution
from gnss.raim import run_raim, horizontal_protection_level
from gnss.fault_injection import inject_faults
from gnss.ml_raim import extract_features, MLFaultDetector

st.set_page_config(page_title="GNSSentinel — Multi-GNSS Integrity Monitoring", layout="wide")

st.title("🛰️ GNSSentinel")
st.caption(
    "Multi-constellation (GPS + GLONASS + Galileo) GNSS positioning with classical RAIM "
    "and an ML-augmented fault-detection layer — real IGS station data (OPEC, Norway), "
    "real ground-truth coordinates. BeiDou is excluded (see README: this dataset's BeiDou "
    "navigation file is internally inconsistent). Injected faults are synthetic and clearly labeled."
)


@st.cache_resource
def get_nav():
    return load_navigation()


@st.cache_resource
def get_ml():
    try:
        return MLFaultDetector.load("gnss/models/ml_fault_detector.joblib")
    except Exception:
        return None


nav = get_nav()
ml = get_ml()

col_side, col_main = st.columns([1, 3])

with col_side:
    st.markdown("**Window**")
    hour = st.slider("Hour of day (2022-01-01)", 0, 23, 6)
    minutes = st.slider("Duration (minutes)", 1, 10, 5)
    inject = st.checkbox("Inject synthetic faults (1-2 per epoch)", value=False)
    run_btn = st.button("▶ Run GNSSentinel", type="primary", width="stretch")

    st.divider()
    st.markdown("**Pipeline**")
    st.markdown(
        "1. 🛰️ Multi-GNSS WLS position solve (GPS+GLONASS+Galileo)\n"
        "2. 📡 Elevation-weighted least squares\n"
        "3. 🧮 Classical RAIM (chi-square + single-fault exclusion)\n"
        "4. 🤖 ML fault-probability layer (multi-fault cases)\n"
        "5. 📝 Per-epoch report"
    )

start = f"2022-01-01T{hour:02d}:00:00"
end = f"2022-01-01T{hour:02d}:{minutes:02d}:00"

if run_btn:
    with st.spinner("Loading real RINEX data and solving..."):
        obs = gr.load(OBS_FILE, tlim=[start, end])
        rng = random.Random(hour * 100)
        x0 = None
        rows = []
        for i in range(obs.time.shape[0]):
            epoch_obs, t = get_epoch_observations(obs, i)
            if len(epoch_obs) < 8:
                continue
            injected_label = ""
            if inject:
                epoch_obs, labels = inject_faults(epoch_obs, n_faults=rng.choice([1, 2]), rng=rng)
                injected_label = ", ".join(f"{s}{p}" for s, p in labels.keys())

            week, gps_sow = datetime64_to_gps_sow(t)
            utc = gpst_datetime_to_utc(t)
            t_context = {"gps_sow": gps_sow, "utc": utc}
            ephs = build_ephemeris_lookup(nav, {"G": gps_sow, "E": gps_sow, "C": gps_sow}, utc)
            sol = compute_epoch_solution(epoch_obs, ephs, t_context, x0=x0)
            if not sol.get("converged"):
                continue
            x0 = sol["position"]
            err = np.linalg.norm(sol["position"] - OPEC_TRUE_ECEF)
            hpl = horizontal_protection_level(sol)["hpl_m"]
            raim = run_raim(sol)
            ml_n = None
            if ml is not None:
                probs = ml.predict_proba(extract_features(sol))
                ml_n = int((probs >= 0.5).sum())
            rows.append({
                "time": t, "error_m": err, "hpl_m": hpl, "n_sats": sol["n_sats"],
                "raim_fault": raim.fault_detected, "injected": injected_label, "ml_flagged": ml_n,
            })
    st.session_state["rows"] = rows

rows = st.session_state.get("rows")

with col_main:
    if rows:
        times = [r["time"] for r in rows]
        errs = [r["error_m"] for r in rows]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=times, y=errs, mode="lines+markers", name="position error (m)"))
        hpls = [r["hpl_m"] for r in rows]
        fig.add_trace(go.Scatter(x=times, y=hpls, mode="lines", name="HPL (protection level, m)",
                                  line=dict(dash="dot", color="orange")))
        for r in rows:
            if r["raim_fault"]:
                fig.add_vline(x=r["time"], line_color="red", opacity=0.2)
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=30, b=10),
                           title="Position error vs real ground truth, with Horizontal Protection Level "
                                 "(red = RAIM flagged epoch)",
                           yaxis_title="meters")
        st.plotly_chart(fig, width="stretch")

        mean_err = np.mean(errs)
        mean_hpl = np.mean(hpls)
        n_flagged = sum(r["raim_fault"] for r in rows)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean position error", f"{mean_err:.1f} m")
        c2.metric("Mean HPL", f"{mean_hpl:.1f} m")
        c3.metric("Epochs", len(rows))
        c4.metric("RAIM-flagged epochs", f"{n_flagged}/{len(rows)}")

        st.subheader("Per-epoch detail")
        st.dataframe(
            [{"time": str(r["time"]), "error_m": round(r["error_m"], 2), "HPL_m": round(r["hpl_m"], 1),
              "sats": r["n_sats"], "RAIM": "FAULT" if r["raim_fault"] else "ok",
              "injected": r["injected"] or "-", "ML_flagged_count": r["ml_flagged"]} for r in rows],
            width="stretch",
        )
    else:
        st.info("Pick a window and press **Run GNSSentinel**.")

st.divider()
with st.expander("Why BeiDou is missing, and what's real vs synthetic here"):
    st.markdown(
        "- **Real:** all satellite geometry, orbits (GPS/GLONASS/Galileo), the receiver's true "
        "surveyed position, and (when fault injection is off) all pseudoranges.\n"
        "- **Synthetic, clearly labeled:** injected faults, used only to have ground truth for "
        "measuring RAIM/ML detection performance — real GNSS data has no labeled fault dataset.\n"
        "- **Excluded:** BeiDou. This dataset's BeiDou navigation file was found (by checking that "
        "consecutive broadcasts predict each other, which they must physically) to be internally "
        "inconsistent — a data-quality problem in the source file, not in this project's code. "
        "GPS, GLONASS and Galileo from the same station all pass that same check cleanly."
    )
