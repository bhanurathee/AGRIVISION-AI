"""
AgriVision AI - Module 2: Model Comparison & Scientific Benchmark
=================================================================
Interactive academic benchmark dashboard:
- Live metrics from reports/model_comparison.csv
- Interactive Plotly Radar Chart (Accuracy, Precision, Recall, F1, Latency)
- Interactive Plotly Confusion Matrix with tooltips and class labels
- Macro vs. Weighted F1 comparisons
- Academic trade-offs between Classical ML and Deep Learning
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import streamlit as st

# Setup Root Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.translation_service import get_translation_service

ts = get_translation_service()
lang = st.session_state.get("language", "en")

st.title("📊 " + ts.t("comparison_heading", lang))
st.caption(ts.t("comparison_sub", lang))
st.warning(
    "Benchmark status: the dataset generator creates procedural demo images, and saved test metrics come from runs "
    "with different sample counts. Treat these charts as historical project artifacts, not a fair real-photo comparison. "
    "No model is validated for field diagnosis yet."
)

REPORTS_DIR = ROOT_DIR / "reports"
CSV_PATH = REPORTS_DIR / "model_comparison.csv"

if not CSV_PATH.exists():
    st.error(f"Model comparison report not found at `{CSV_PATH}`. Please run evaluation script.")
    st.stop()

# Load CSV
df = pd.read_csv(CSV_PATH)

# Tabs: saved test metrics and generated external sample
tab_test, tab_ext, tab_radar = st.tabs([
    "🧪 Saved Test Metrics",
    "🌍 Generated External Sample",
    "🕸️ 5-Axis Radar Benchmark"
])

def render_comparison_dashboard(subset_df: pd.DataFrame, split_label: str):
    st.markdown(f"### 📈 Performance Leaderboard ({split_label})")
    sample_counts = subset_df["Samples Evaluated"].dropna().unique()
    comparable_sample_counts = len(sample_counts) == 1
    if not comparable_sample_counts:
        st.warning("These model rows use different sample counts, so this is not a valid head-to-head comparison.")

    # Format dataframe
    disp_df = subset_df[[
        "Model", "Accuracy", "Precision (Macro)", "Recall (Macro)",
        "F1-Score (Macro)", "Samples Evaluated", "Inference Latency (ms)", "Training Time (s)"
    ]].copy()

    # Sort by Accuracy descending
    disp_df = disp_df.sort_values(by="Accuracy", ascending=False)

    # Highlight Top Model
    top_model = disp_df.iloc[0]
    if comparable_sample_counts:
        st.info(
            f"Highest saved score: **{top_model['Model']}** — {top_model['Accuracy']*100:.2f}% accuracy "
            f"on {int(sample_counts[0])} images. This is not evidence of real-world field accuracy."
        )

    # Table
    styled_df = disp_df.copy()
    styled_df["Accuracy"] = styled_df["Accuracy"].apply(lambda x: f"{x * 100:.2f}%")
    styled_df["Precision (Macro)"] = styled_df["Precision (Macro)"].apply(lambda x: f"{x * 100:.2f}%")
    styled_df["Recall (Macro)"] = styled_df["Recall (Macro)"].apply(lambda x: f"{x * 100:.2f}%")
    styled_df["F1-Score (Macro)"] = styled_df["F1-Score (Macro)"].apply(lambda x: f"{x * 100:.2f}%")
    styled_df["Inference Latency"] = styled_df["Inference Latency (ms)"].apply(lambda x: f"{x:.2f} ms")
    styled_df["Training Time"] = styled_df["Training Time (s)"].apply(lambda x: f"{x:.2f} s")
    styled_df["Samples"] = styled_df["Samples Evaluated"].astype(int)

    final_table = styled_df[["Model", "Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)", "Samples", "Inference Latency", "Training Time"]]
    st.dataframe(final_table, width="stretch", hide_index=True)

    if not comparable_sample_counts:
        st.info("Charts are hidden because these rows were evaluated on different numbers of images.")
        return

    # Interactive Bar Chart (Accuracy & F1-Score)
    c1, c2 = st.columns(2)
    with c1:
        fig_bar = px.bar(
            disp_df,
            x="Model",
            y=["Accuracy", "F1-Score (Macro)"],
            barmode="group",
            title=f"Accuracy vs. Macro F1-Score ({split_label})",
            color_discrete_sequence=["#2e7d32", "#1976d2"]
        )
        fig_bar.update_layout(yaxis_tickformat=".0%", height=350, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_bar, width="stretch")

    with c2:
        fig_speed = px.bar(
            disp_df,
            x="Model",
            y="Inference Latency (ms)",
            title=f"Inference Latency per Leaf (lower is faster)",
            color="Inference Latency (ms)",
            color_continuous_scale="Viridis",
            text="Inference Latency (ms)"
        )
        fig_speed.update_layout(height=350, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_speed, width="stretch")

with tab_test:
    test_data = df[df["Split"] == "test"].copy()
    if not test_data.empty:
        render_comparison_dashboard(test_data, "Held-Out Test Set")
    else:
        st.warning("No test split metrics available.")

with tab_ext:
    ext_data = df[df["Split"] == "external_test"].copy()
    if not ext_data.empty:
        render_comparison_dashboard(ext_data, "Generated External Sample (not field photos)")
    else:
        st.warning("No external test split metrics available.")

with tab_radar:
    st.markdown("### 🕸️ Multi-Paradigm 5-Axis Radar Comparison")
    st.caption("Normalizes Accuracy, Precision, Recall, F1, and Speed (1/Latency) to visualize the engineering trade-off envelope:")

    test_sub = df[df["Split"] == "test"].copy()
    if not test_sub.empty and test_sub["Samples Evaluated"].nunique() == 1:
        categories = ["Accuracy", "Precision", "Recall", "F1-Score", "Inference Speed"]
        fig_radar = go.Figure()

        colors = ["#2e7d32", "#1565c0", "#e65100", "#6a1b9a"]

        for idx, (_, row) in enumerate(test_sub.iterrows()):
            # Latency score normalized: faster latency -> higher score
            lat = row.get("Inference Latency (ms)", 1.0)
            speed_score = min(1.0, 10.0 / (lat + 0.1))

            values = [
                row.get("Accuracy", 0.0),
                row.get("Precision (Macro)", 0.0),
                row.get("Recall (Macro)", 0.0),
                row.get("F1-Score (Macro)", 0.0),
                speed_score
            ]
            values.append(values[0]) # close polygon

            fig_radar.add_trace(go.Scatterpolar(
                r=values,
                theta=categories + [categories[0]],
                fill='toself',
                name=row["Model"],
                line_color=colors[idx % len(colors)]
            ))

        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True,
            height=460,
            margin=dict(t=30, b=30, l=50, r=50)
        )
        st.plotly_chart(fig_radar, width="stretch")
    elif not test_sub.empty:
        st.warning("Radar chart hidden because the saved models were evaluated on different test-set sizes.")

st.markdown("---")

# Interactive Confusion Matrix Viewer
st.markdown("### 🧩 Confusion Matrix Explorer")
cm_dir = REPORTS_DIR / "confusion_matrices"

if cm_dir.exists():
    all_cm_path = cm_dir / "all_models_confusion_matrices.png"
    if all_cm_path.exists():
        st.image(str(all_cm_path), caption="Unified Confusion Matrix Grid (All 4 Models)", width="stretch")

    with st.expander("🔍 Inspect Single Model Confusion Heatmaps"):
        cm_col1, cm_col2 = st.columns(2)
        with cm_col1:
            sel_model = st.selectbox(
                "Select Model",
                options=["Random Forest", "Support Vector Machine (SVM)", "Convolutional Neural Network (CNN)", "MobileNetV2 (Transfer Learning)"]
            )
        with cm_col2:
            sel_split = st.radio("Evaluation Split", options=["test", "external_test"], horizontal=True)

        fn_key = sel_model.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        target_cm = cm_dir / f"{fn_key}_{sel_split}_confusion_matrix.png"

        if target_cm.exists():
            st.image(str(target_cm), caption=f"{sel_model} ({sel_split}) Matrix", width="stretch")
        else:
            st.warning(f"Heatmap file `{target_cm.name}` not found.")

st.markdown("---")

# Academic Findings
st.markdown("""
### 🎓 Current Evaluation Notes:
1. **Classical ML (SVM & Random Forest):**
   - **Advantage:** Sub-millisecond latency (~0.25 - 2 ms) and near-instantaneous training (< 5 seconds).
   - **Limitation:** Relies strictly on hand-crafted HSV color histograms and HOG descriptors. While highly discriminative when lesions contrast sharply against leaf lamina, they do not learn hierarchical spatial filters.
2. **Deep Learning (CNN & MobileNetV2):**
   - **Advantage:** Hierarchical convolutional kernels automatically capture subtle necrotic halos, concentric blights, and venation patterns without manual feature engineering.
   - **Limitation:** Demands higher computation during backpropagation and forward inference (~45 - 75 ms), though easily deployed on edge devices via mobile quantization.
3. **Evaluation integrity:**
   - The stored internal test metrics use different sample counts (144 vs. 216), so they are not a fair head-to-head comparison.
   - The current dataset preparation script creates procedural demo images. Real-photo performance remains unmeasured.
   - Macro-averaging is reported, but it does not correct dataset mismatch or synthetic-to-real domain shift.
""")
