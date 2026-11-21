"""
AgriVision AI - Module 3: Disease Severity Estimation Laboratory (Enhanced UI)
==============================================================================
Interactive computer vision segmentation laboratory:
- Configurable Otsu & HSV segmentation parameters
- Interactive Plotly Donut Chart (Healthy Leaf Tissue vs. Necrotic Lesion Tissue)
- 4-Panel Diagnostic Imagery (Original, Leaf Canopy, Isolated Lesion, Contour Overlay)
- Real-time quantitative morphometry and severity tier categorization
- Strict academic disclaimers
"""

import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Setup Root Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from image_processing.severity_estimation import DiseaseSeverityEstimator
from services.translation_service import get_translation_service

ts = get_translation_service()
lang = st.session_state.get("language", "en")

st.title("🔎 " + ts.t("nav_severity", lang))
st.caption("Estimate the visible area marked as damaged. Photo quality and background affect this image-based estimate.")

low_thresh, mod_thresh = 10.0, 25.0
with st.expander("Adjust estimate categories"):
    low_thresh = st.slider("Low damage up to (%)", 5.0, 20.0, 10.0, 1.0)
    mod_thresh = st.slider("Moderate damage up to (%)", 15.0, 40.0, 25.0, 1.0)
    if mod_thresh <= low_thresh:
        st.warning("Moderate threshold must be above the low threshold.")
        mod_thresh = low_thresh + 5.0

sample_images_dir = ROOT_DIR / "data" / "external_test"
sample_options = {"Choose a demo photo": None}
if sample_images_dir.exists():
    for crop_dir in sorted(sample_images_dir.iterdir()):
        if crop_dir.is_dir() and not crop_dir.name.startswith("."):
            samples = list(crop_dir.glob("*.jpg"))
            if samples:
                lbl = crop_dir.name.replace("___", " — ").replace("_", " ")
                sample_options[lbl] = samples[0]

# Main Layout
col_input, col_output = st.columns([1, 1.25])

image_input = None

with col_input:
    st.markdown("### Add a leaf photo")
    uploaded = st.file_uploader("Choose a photo or drag it here", type=["jpg", "jpeg", "png"])
    with st.expander("Try a demo photo instead"):
        chosen_sample = st.selectbox("Example leaf", options=list(sample_options.keys()))
    sample_file_path = sample_options[chosen_sample]

    if uploaded is not None:
        try:
            image_input = Image.open(uploaded).convert("RGB")
            st.image(image_input, caption="Uploaded photo", width="stretch")
        except Exception as e:
            st.error(f"Error loading image: {e}")
    elif sample_file_path is not None:
        try:
            image_input = Image.open(sample_file_path).convert("RGB")
            st.image(image_input, caption=f"Demo photo · {chosen_sample}", width="stretch")
        except Exception as e:
            st.error(f"Error loading sample: {e}")

with col_output:
    st.markdown("### Damage estimate")

    if image_input is not None:
        estimator = DiseaseSeverityEstimator(low_threshold=low_thresh, moderate_threshold=mod_thresh)
        sev_result = estimator.estimate_severity(image_input)

        if sev_result.get("is_reliable"):
            affected_pct = sev_result["affected_percentage"]
            leaf_area_px = sev_result["total_leaf_pixels"]
            lesion_area_px = sev_result["diseased_pixels"]
            healthy_area_px = max(0, leaf_area_px - lesion_area_px)
            category_info = {
                "category": sev_result["severity_category"],
                "risk_level": sev_result["risk_level"],
                "recommendation": sev_result["recommendation"],
            }

            # Top KPI metrics
            k1, k2 = st.columns(2)
            k1.metric("Affected Area", f"{affected_pct:.1f}%")
            k2.metric("Severity Tier", category_info["category"])

            st.info(f"**Possible next step:** {category_info['recommendation']}")
            st.caption("This estimates visible discoloration; it does not confirm that disease caused it.")

            # Interactive Plotly Donut Chart
            sev_df = [
                {"Tissue": "Healthy Green Tissue", "Pixels": healthy_area_px},
                {"Tissue": "Necrotic / Diseased Lesions", "Pixels": lesion_area_px}
            ]
            fig_sev_donut = px.pie(
                sev_df,
                names="Tissue",
                values="Pixels",
                hole=0.45,
                color="Tissue",
                color_discrete_map={"Healthy Green Tissue": "#2e7d32", "Necrotic / Diseased Lesions": "#e53935"}
            )
            fig_sev_donut.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=220)
            st.plotly_chart(fig_sev_donut, width="stretch")

            if sev_result.get("overlay_rgb") is not None:
                with st.expander("View marked leaf"):
                    st.image(sev_result["overlay_rgb"], caption="Visible damage highlighted", width="stretch")
                    st.caption(sev_result["disclaimer"])

            # Mathematical Formulation Expander
            with st.expander("📐 Morphometric Pixel Calculation"):
                st.latex(r"\text{Affected Leaf Area \%} = \left(\frac{\text{Diseased Pixels}}{\text{Total Leaf Canopy Pixels}}\right) \times 100")
                st.write(f"- Total Canopy Pixels: **{leaf_area_px:,} px**")
                st.write(f"- Diseased Lesion Pixels: **{lesion_area_px:,} px**")
                st.write(f"- Healthy Leaf Pixels: **{healthy_area_px:,} px**")
                st.write(f"- Exact Computed Ratio: **{affected_pct:.3f}%**")
        else:
            st.warning(sev_result.get("warning_message", "Could not estimate visible damage from this image."))
            st.caption("Try a clear, well-lit photo with the leaf separated from the background.")
    else:
        st.info("👈 Please upload an image or select a sample leaf to calculate disease severity.")
