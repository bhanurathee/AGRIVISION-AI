"""
AgriVision AI - Module 10: Analytical & Epidemiological Dashboard (Enhanced UI)
==============================================================================
Live real-time telemetry from SQLite repository:
- High-impact KPI stat cards (Total Scans, Healthy %, Diseased %, Mean Confidence)
- Interactive Plotly Donut Chart (Healthy vs. Diseased Foliage)
- Interactive Plotly Crop Distribution Breakdown
- Horizontal Pathogen Frequency Ranking
- Farmer Feedback Sentiment Distribution
- Live Model Benchmark Summary Table
"""

import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Setup Root Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.database import get_db_manager
from services.translation_service import get_translation_service

db = get_db_manager()
ts = get_translation_service()
lang = st.session_state.get("language", "en")

st.title("📈 " + ts.t("nav_dashboard", lang))
st.caption("A summary of scans saved by this app.")

# Retrieve Live Database Statistics
stats = db.get_dashboard_statistics()

total_preds = stats["total_predictions"]
healthy_count = stats["healthy_count"]
diseased_count = stats["diseased_count"]
avg_conf = stats["average_confidence"]

# Top KPI Metric Cards
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.metric("Total Scans Logged", f"{total_preds:,}")
with kpi2:
    h_pct = f"{((healthy_count/total_preds)*100):.1f}%" if total_preds > 0 else "0%"
    st.metric("Healthy Foliage Identified", f"{healthy_count:,}", f"{h_pct} of total")
with kpi3:
    d_pct = f"{((diseased_count/total_preds)*100):.1f}%" if total_preds > 0 else "0%"
    st.metric("Pathologies Detected", f"{diseased_count:,}", f"{d_pct} of total")
with kpi4:
    st.metric("Mean Model Score", f"{avg_conf:.1f}%")
    st.caption("Scores are uncalibrated and are not measured accuracy.")

st.markdown("---")

if total_preds == 0:
    st.info("ℹ️ No predictions have been recorded yet. Analyze some crop leaves in the 'Disease Detection' page to view real-time charts!")
else:
    # Charts Row 1: Health Ratio & Crop Distribution
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### 🥧 Foliar Health vs. Pathology Ratio")
        health_df = pd.DataFrame([
            {"Status": "Healthy Leaves", "Count": healthy_count},
            {"Status": "Diseased Leaves", "Count": diseased_count}
        ])
        fig_donut = px.pie(
            health_df,
            names="Status",
            values="Count",
            hole=0.48,
            color="Status",
            color_discrete_map={"Healthy Leaves": "#2e7d32", "Diseased Leaves": "#d32f2f"}
        )
        fig_donut.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=340)
        st.plotly_chart(fig_donut, width="stretch")

    with c2:
        st.markdown("#### 🌾 Crop-wise Scan Distribution")
        crop_dist = stats.get("crop_distribution", {})
        if crop_dist:
            crop_df = pd.DataFrame(list(crop_dist.items()), columns=["Crop", "Scans"])
            fig_crop = px.bar(
                crop_df,
                x="Crop",
                y="Scans",
                color="Crop",
                text="Scans",
                color_discrete_sequence=px.colors.qualitative.Dark24
            )
            fig_crop.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=340, showlegend=False)
            st.plotly_chart(fig_crop, width="stretch")
        else:
            st.caption("No crop distribution data available.")

    # Charts Row 2: Top Detected Pathogens & Farmer Feedback
    c3, c4 = st.columns(2)

    with c3:
        st.markdown("#### 🦠 Most Frequently Flagged Pathologies")
        top_diseases = stats.get("top_diseases", [])
        if top_diseases:
            d_df = pd.DataFrame(top_diseases)
            fig_top_d = px.bar(
                d_df,
                x="count",
                y="disease",
                orientation="h",
                color="count",
                text="count",
                color_continuous_scale="Reds"
            )
            fig_top_d.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                xaxis_title="Detection Count",
                yaxis_title="",
                margin=dict(t=20, b=20, l=20, r=20),
                height=350,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_top_d, width="stretch")
        else:
            st.caption("No diseased foliage records available yet.")

    with c4:
        st.markdown("#### 🧑‍🌾 Farmer Feedback Sentiment Distribution")
        fb_dist = stats.get("feedback_distribution", {})
        fb_df = pd.DataFrame([
            {"Rating": k, "Responses": v} for k, v in fb_dist.items()
        ])
        fig_fb = px.bar(
            fb_df,
            x="Rating",
            y="Responses",
            color="Rating",
            text="Responses",
            color_discrete_map={"Correct": "#388e3c", "Incorrect": "#d32f2f", "Not sure": "#fbc02d"}
        )
        fig_fb.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=350, showlegend=False)
        st.plotly_chart(fig_fb, width="stretch")

st.markdown("---")

# ML Benchmark Summary Card
st.markdown("#### 🧪 Machine Learning Benchmark Leaderboard")
csv_path = ROOT_DIR / "reports" / "model_comparison.csv"
if csv_path.exists():
    comp_df = pd.read_csv(csv_path)
    test_comp = comp_df[comp_df["Split"] == "test"][["Model", "Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)", "Samples Evaluated", "Inference Latency (ms)"]].copy()

    if test_comp["Samples Evaluated"].nunique() > 1:
        st.warning("Saved models were evaluated on different test-set sizes; this table is not a fair model ranking.")
    test_comp["Accuracy"] = test_comp["Accuracy"].apply(lambda x: f"{x*100:.2f}%")
    test_comp["Precision"] = test_comp["Precision (Macro)"].apply(lambda x: f"{x*100:.2f}%")
    test_comp["Recall"] = test_comp["Recall (Macro)"].apply(lambda x: f"{x*100:.2f}%")
    test_comp["F1-Score"] = test_comp["F1-Score (Macro)"].apply(lambda x: f"{x*100:.2f}%")
    test_comp["Samples"] = test_comp["Samples Evaluated"].astype(int)
    test_comp["Latency"] = test_comp["Inference Latency (ms)"].apply(lambda x: f"{x:.2f} ms")

    st.dataframe(test_comp[["Model", "Samples", "Accuracy", "Precision", "Recall", "F1-Score", "Latency"]], width="stretch", hide_index=True)
else:
    st.caption("Model benchmark data not available.")
