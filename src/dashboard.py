"""
SolarShield AI - Dashboard
=============================
AI-powered Space Weather Early Warning System using SOLEXS soft X-ray
observations from Aditya-L1.

Run with:
    streamlit run src/dashboard.py
"""

from __future__ import annotations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nowcasting_model as ncm
import forecasting_model as fcm
import explainability as xai
import alert_engine as ae
import upload_handler as uh

st.set_page_config(
    page_title="SolarShield AI",
    page_icon="\u2600",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Theming - dark space-weather console aesthetic
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp { background-color: #0a0e17; }
    h1, h2, h3 { color: #e8edf5; font-family: 'IBM Plex Mono', monospace; letter-spacing: 0.5px; }
    p, span, label, div { color: #c3cad8; }
    .metric-card {
        background: linear-gradient(135deg, #131a2b 0%, #0f1420 100%);
        border: 1px solid #232d42;
        border-radius: 10px;
        padding: 18px 20px;
    }
    .alert-banner {
        background: linear-gradient(135deg, #3a1414 0%, #2a0d0d 100%);
        border: 1px solid #ff4d4d;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
        color: #ffb3b3;
        font-family: 'IBM Plex Mono', monospace;
    }
    .ok-banner {
        background: linear-gradient(135deg, #0f2a1a 0%, #0d2014 100%);
        border: 1px solid #2ecc71;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
        color: #9ee8b8;
        font-family: 'IBM Plex Mono', monospace;
    }
    [data-testid="stMetricValue"] { color: #ffae42; font-family: 'IBM Plex Mono', monospace; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(path_str: str):
    return pd.read_parquet(path_str)


@st.cache_resource
def load_nowcast_model():
    return ncm.load_model()


@st.cache_resource
def load_forecast_model():
    return fcm.load_model()


def main():
    st.title("\u2600 SolarShield AI")
    st.caption(
        "AI-powered Space Weather Early Warning System \u2014 multi-modal X-ray observations from Aditya-L1 "
        "(SOLEXS soft X-ray + HEL1OS hard X-ray fusion, when both are uploaded for the same day)"
    )

    ae.init_db()

    # =======================================================================
    # Upload new day's PRADAN ZIP
    # =======================================================================
    with st.expander("\U0001F4E5 Upload a new day's SOLEXS data (from ISRO PRADAN portal)", expanded=False):
        st.markdown(
            "Download a day's ZIP from [pradan1.issdc.gov.in/al1](https://pradan1.issdc.gov.in/al1) "
            "(same format as `AL1_SLX_L1_<date>_v1.0.zip`) and upload it here. "
            "It's processed locally through the same pipeline as the existing data \u2014 nothing is sent anywhere."
        )
        uploaded_file = st.file_uploader("SOLEXS ZIP file", type=["zip"], key="pradan_upload")
        if uploaded_file is not None:
            if st.button("Process this file"):
                with st.spinner("Unzipping, cleaning, and extracting features\u2026"):
                    try:
                        results = uh.process_uploaded_zip(uploaded_file)
                        st.cache_data.clear()  # so the new day shows up in the selector immediately
                        for r in results:
                            s = r["summary"]
                            st.success(
                                f"Processed {uh.format_date_label(r['date'])} ({r['detector']}): "
                                f"{s['coverage_pct']}% valid coverage, "
                                f"counts range {s['counts_min']:.0f}\u2013{s['counts_max']:.0f}."
                            )
                    except ValueError as e:
                        st.error(str(e))

    # =======================================================================
    # Upload new day's HEL1OS hard X-ray ZIP (fuses with matching SOLEXS day)
    # =======================================================================
    with st.expander("\U0001F4E5 Upload HEL1OS hard X-ray data (from ISRO PRADAN portal)", expanded=False):
        st.markdown(
            "Download a day's HEL1OS ZIP from PRADAN (folder name like "
            "`HLS_<date>_<time>_<duration>sec_lev1_V###`) and upload it here. "
            "If a SOLEXS day with the **same date** has already been processed, "
            "this automatically fuses the two into multi-modal soft+hard X-ray features "
            "(ratio, cross-correlation) \u2014 otherwise it's cached on its own until a "
            "matching SOLEXS day is uploaded. Uses the CZT1 detector's full-energy band "
            "(18\u2013160 keV) as the hard X-ray signal."
        )
        hel1os_file = st.file_uploader("HEL1OS ZIP file", type=["zip"], key="hel1os_upload")
        if hel1os_file is not None:
            if st.button("Process this HEL1OS file"):
                with st.spinner("Unzipping, cleaning, and fusing with matching SOLEXS day\u2026"):
                    try:
                        result = uh.process_uploaded_hel1os_zip(hel1os_file)
                        st.cache_data.clear()
                        hs = result["hard_summary"]
                        st.success(
                            f"Processed HEL1OS {uh.format_date_label(result['date'])} "
                            f"({result['detector']}, band {hs['band']}): "
                            f"{hs['coverage_pct']}% valid coverage, "
                            f"counts range {hs['counts_min']:.0f}\u2013{hs['counts_max']:.0f}."
                        )
                        if result["fused"]:
                            st.success(
                                f"\u2713 Fused with SOLEXS {uh.format_date_label(result['fused_with'])} \u2014 "
                                f"{result['fusion_rows_with_both']:,} seconds now have both soft and hard "
                                f"X-ray data. Fusion features (ratio, cross-correlation) are now active for "
                                f"that day's nowcasting model."
                            )
                        else:
                            st.info(
                                "No matching SOLEXS day found yet for this date \u2014 the HEL1OS data is "
                                "cached and will automatically fuse in once a SOLEXS ZIP for the same date "
                                "is uploaded above."
                            )
                    except ValueError as e:
                        st.error(str(e))

    # =======================================================================
    # Pick which processed day to view
    # =======================================================================
    available_days = uh.list_available_days()
    if not available_days:
        st.warning(
            "No processed SOLEXS data found. Upload a day's ZIP above to get started."
        )
        return

    day_labels = []
    for d in available_days:
        # peek at the parquet's columns cheaply via load_data (cached) to see if fusion is active
        df_peek = load_data(str(d["path"]))
        has_fusion = "hard_counts" in df_peek.columns and df_peek["hard_counts"].notna().any()
        tag = " \U0001F525 soft+hard" if has_fusion else " (soft only)"
        day_labels.append(f"{uh.format_date_label(d['date'])} \u2014 {d['detector']}{tag}")
    default_idx = len(day_labels) - 1  # most recently processed day by default
    selected_label = st.selectbox("Viewing day", day_labels, index=default_idx)
    selected_day = available_days[day_labels.index(selected_label)]

    feats = load_data(str(selected_day["path"]))
    nowcast_model, le = load_nowcast_model()

    # ---- time-cursor control: simulate "live" by scrubbing through the day's data ----
    max_idx = len(feats) - 1
    default_idx = max_idx - 100
    idx = st.slider(
        f"Time cursor (scrub through {uh.format_date_label(selected_day['date'])} "
        f"SOLEXS {selected_day['detector']} light curve)",
        min_value=600, max_value=max_idx, value=int(default_idx), step=1,
    )
    row = feats.iloc[idx]
    window = feats.iloc[max(0, idx - 900):idx + 1]   # last 15 min for plotting

    st.markdown(f"**Cursor time:** `{row['time']}` UTC &nbsp;|&nbsp; **Detector:** {selected_day['detector']} (SOLEXS)")

    # ---- Nowcasting inference ----
    nowcast_result = ncm.predict_current_state(nowcast_model, le, row.reindex(ncm.FEATURE_COLS))

    # ---- Forecasting inference (best-effort; needs a full 60min lookback) ----
    forecast_result = None
    forecast_error = None
    try:
        fmodel, fmean, fstd = load_forecast_model()
        seq_start = idx - fcm.SEQ_LEN * fcm.RESAMPLE_S
        if seq_start >= 0:
            hist = feats.iloc[seq_start:idx][fcm.SEQUENCE_FEATURES]
            hist_resampled = hist.iloc[::fcm.RESAMPLE_S].tail(fcm.SEQ_LEN)
            if len(hist_resampled) == fcm.SEQ_LEN and not hist_resampled.isna().any().any():
                forecast_result = fcm.predict_forecast(fmodel, fmean, fstd, hist_resampled.values)
            else:
                forecast_error = "Insufficient continuous history at this point for a forecast."
        else:
            forecast_error = "Not enough lookback history yet \u2014 move the cursor further right."
    except Exception as e:
        forecast_error = f"Forecast unavailable: {e}"

    # ---- Alerts ----
    fired_alerts = ae.evaluate_alerts(str(row["time"]), nowcast_result, forecast_result or {})

    # =======================================================================
    # Top row: status + forecast + alerts
    # =======================================================================
    col1, col2, col3 = st.columns([1, 1.3, 1])

    with col1:
        st.subheader("Current Status")
        cls = nowcast_result["flare_class"]
        conf = nowcast_result["confidence"]
        if cls == "NoFlare":
            st.markdown(f'<div class="ok-banner">No flare detected<br><small>confidence {conf:.0%}</small></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="alert-banner">{cls}-class flare<br><small>confidence {conf:.0%}</small></div>',
                        unsafe_allow_html=True)
        st.metric("Soft X-ray count rate", f"{row['counts']:.1f}")
        st.metric("60s rolling mean", f"{row['soft_roll_mean_60s']:.1f}" if pd.notna(row['soft_roll_mean_60s']) else "—")

    with col2:
        st.subheader("Forecast Panel")
        if forecast_result:
            for horizon, prob in forecast_result.items():
                st.progress(min(max(prob, 0.0), 1.0), text=f"{horizon}: {prob:.0%} chance of flare")
        else:
            st.info(forecast_error or "Forecast not available.")

    with col3:
        st.subheader("Alerts")
        if fired_alerts:
            for a in fired_alerts:
                st.markdown(f'<div class="alert-banner">{a["message"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="ok-banner">No active alerts</div>', unsafe_allow_html=True)

    st.divider()

    # =======================================================================
    # Light curve plot
    # =======================================================================
    st.subheader(f"Live Soft X-ray Light Curve (SOLEXS {selected_day['detector']})")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=window["time"], y=window["counts"], mode="lines",
        name="Counts", line=dict(color="#ffae42", width=1.2),
    ))
    fig.add_trace(go.Scatter(
        x=window["time"], y=window["soft_roll_mean_60s"], mode="lines",
        name="60s rolling mean", line=dict(color="#4dd2ff", width=1.5, dash="dot"),
    ))
    flagged = window[window["is_candidate_flare"]]
    if len(flagged):
        fig.add_trace(go.Scatter(
            x=flagged["time"], y=flagged["counts"], mode="markers",
            name="Candidate flare", marker=dict(color="#ff4d4d", size=7, symbol="x"),
        ))
    fig.update_layout(
        template="plotly_dark", height=380,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#0a0e17", plot_bgcolor="#0a0e17",
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig, width='stretch')

    # =======================================================================
    # Explainability
    # =======================================================================
    st.subheader("Why this prediction? (SHAP explainability)")
    try:
        explainer = xai.build_explainer(nowcast_model)
        explanation = xai.explain_prediction(explainer, row.reindex(ncm.FEATURE_COLS))
        exp_col1, exp_col2 = st.columns([1, 1])
        with exp_col1:
            for item in explanation["top_features"][:5]:
                st.write(f"**{item['feature']}** \u2014 {item['pct_contribution']:.0f}% contribution")
        with exp_col2:
            shap_df = pd.DataFrame(explanation["top_features"][:8])
            fig2 = go.Figure(go.Bar(
                x=shap_df["pct_contribution"], y=shap_df["feature"], orientation="h",
                marker_color="#4dd2ff",
            ))
            fig2.update_layout(
                template="plotly_dark", height=280,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="#0a0e17", plot_bgcolor="#0a0e17",
                xaxis_title="% contribution",
            )
            st.plotly_chart(fig2, width='stretch')
    except Exception as e:
        st.warning(f"Explainability unavailable: {e}")

    st.divider()

    # =======================================================================
    # Automated Flare Database
    # =======================================================================
    st.subheader("Automated Flare Database")
    if nowcast_result["flare_class"] != "NoFlare" and st.button("Log this event to database"):
        ae.log_flare_event(
            timestamp=row["time"], detector=selected_day["detector"], peak_flux=row["counts"],
            flare_class=nowcast_result["flare_class"], duration_s=60,
            forecast_probs=forecast_result,
        )
        st.success("Event logged.")

    recent = ae.get_recent_flares(10)
    if recent:
        st.dataframe(pd.DataFrame(recent), width='stretch', hide_index=True)
    else:
        st.caption("No events logged yet.")

    st.divider()
    with st.expander("About this system / data caveats"):
        st.markdown(f"""
- **Data source:** Real Aditya-L1 SOLEXS Level-1 data. Currently viewing
  {uh.format_date_label(selected_day['date'])}, detector {selected_day['detector']} (1 Hz, 1 day).
  Upload more days via the panel at the top to build a multi-day archive \u2014 each is processed
  locally and stored in `data/processed/`, and stays available across sessions.
- **Hard X-ray (HEL1OS) fusion:** Now supported \u2014 upload a HEL1OS ZIP via the panel above for any
  date that has a matching SOLEXS day already processed, and the soft/hard fusion features (ratio,
  cross-correlation) activate automatically using the CZT1 detector's 18\u2013160 keV total band. Days
  without a HEL1OS upload still work fine on soft X-ray alone (fusion features stay NaN for those).
- **Flare class labels:** Derived from a rolling-baseline sigma-excess rule engine, not an official
  GOES flux catalog. Treat class boundaries as a proxy, not calibrated physical units.
- **Forecasting model:** LSTM currently trained on a single day of real data. Accuracy and lead-time
  reliability will improve as more days (especially ones containing real M/X-class events) are uploaded
  and the model is retrained on the combined archive.
- **"Live" tracking:** This is not a live satellite feed \u2014 no public real-time SOLEXS stream exists.
  This dashboard replays real historical data day-by-day as ISRO releases it via PRADAN, which is also
  how ISRO's own science team works with this data.
        """)


if __name__ == "__main__":
    main()
