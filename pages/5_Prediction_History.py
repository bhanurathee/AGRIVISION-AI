"""
AgriVision AI - Module 7 & 8: Historical Prediction Audit & Field Feedback (Enhanced UI)
========================================================================================
Interactive audit trail connected to SQLite persistence:
- Complete historical record of all leaf scans
- Filter by crop, search by diagnosis, or filter by severity
- Side-by-side inspection of original leaf photograph, Grad-CAM overlay, and Top-3 probabilities
- Interactive farmer feedback management (Correct, Incorrect, Not sure)
- Certified Agronomist verification & extension notes
- Clean record deletion and CSV export
"""

import sys
from pathlib import Path
import pandas as pd
from PIL import Image
import streamlit as st

# Setup Root Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.database import get_db_manager
from database.models import FeedbackRecord
from services.translation_service import get_translation_service


db = get_db_manager()
ts = get_translation_service()
lang = st.session_state.get("language", "en")

st.title("🗂️ " + ts.t("history_heading", lang))
st.caption("Your saved leaf checks and feedback.")

# Filtering & Search Bar
f_col1, f_col2, f_col3 = st.columns([1.2, 1, 1])

with f_col1:
    crop_options = ["All", "Tomato", "Potato", "Corn", "Apple", "Rice", "Wheat"]
    selected_crop_filter = st.selectbox("Filter by Crop", options=crop_options, index=0)

with f_col2:
    limit_count = st.selectbox("Show", options=[25, 50, 100, 200], index=0, format_func=lambda n: f"Last {n} scans")

with f_col3:
    if st.button("Refresh", width="stretch"):
        st.rerun()

# Retrieve records from SQLite
filter_val = None if selected_crop_filter == "All" else selected_crop_filter
records = db.get_all_predictions(crop_filter=filter_val, limit=limit_count)

if not records:
    st.info(f"ℹ️ {ts.t('no_records', lang)}")
else:
    st.caption(f"Showing {len(records)} saved scans")

    # Summary table
    table_data = []
    for r in records:
        fb_status = r["feedback_rating"] if r["feedback_rating"] else "No Feedback"
        table_data.append({
            "Scan": f"#{r['id']} · {r['timestamp']}",
            "Crop": r["crop_name"],
            "Possible issue": r["display_name"],
            "Model score": f"{r['confidence_score'] * 100:.1f}%",
            "Your feedback": fb_status
        })

    hist_df = pd.DataFrame(table_data)
    st.dataframe(hist_df, width="stretch", hide_index=True)

    # Export CSV Button
    csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download scan history (CSV)",
        data=csv_bytes,
        file_name="agrivision_audit_history.csv",
        mime="text/csv"
    )

    st.markdown("---")
    st.markdown("### Review a scan")

    record_ids = [r["id"] for r in records]
    selected_id = st.selectbox("Choose a scan", options=record_ids, format_func=lambda x: f"Scan #{x}")

    if selected_id:
        record_detail = db.get_prediction(selected_id)

        if record_detail:
            d_col1, d_col2 = st.columns([1, 1.25])

            with d_col1:
                st.markdown("#### 📷 Uploaded Photograph")
                img_path = Path(record_detail.get("image_filename", ""))
                if img_path.exists():
                    st.image(str(img_path), caption=f"Scan #{record_detail['id']} — {record_detail['display_name']}", width="stretch")
                else:
                    st.caption("Leaf image file not available on disk.")

                cam_path = Path(record_detail.get("gradcam_filename", "")) if record_detail.get("gradcam_filename") else None
                if cam_path and cam_path.exists():
                    st.image(str(cam_path), caption="Grad-CAM Attention Heatmap", width="stretch")

            with d_col2:
                st.markdown("#### Result details")
                st.markdown(f"- **Date:** {record_detail['timestamp']}")
                st.markdown(f"- **Crop:** **{record_detail['crop_name']}**")
                st.markdown(f"- **Possible issue:** **{record_detail['display_name']}**")
                st.markdown(f"- **Model score:** **{record_detail['confidence_score'] * 100:.1f}%**")
                calibration_method = record_detail.get("calibration_method")
                if calibration_method:
                    st.caption("This score reflects how strongly the model favored this result. It does not confirm the diagnosis.")
                else:
                    st.caption("This score is not the probability that the diagnosis is correct.")
                if record_detail.get("severity_percentage") is not None:
                    st.markdown(f"- **Estimated leaf damage:** **{record_detail['severity_percentage']:.1f}%** ({record_detail.get('severity_category', '')})")

                # Farmer Feedback Form
                st.markdown("---")
                st.markdown("#### Your feedback and expert review")

                current_rating = record_detail.get("rating") or "Not sure"
                current_notes = record_detail.get("farmer_notes") or ""
                current_expert = record_detail.get("expert_verified_disease") or ""
                current_exp_notes = record_detail.get("expert_notes") or ""
                is_exp_ver = bool(record_detail.get("is_expert_verified", 0))

                with st.form(f"form_feedback_{selected_id}"):
                    new_rating = st.radio(
                        "Farmer Feedback Rating",
                        options=["Correct", "Incorrect", "Not sure"],
                        index=["Correct", "Incorrect", "Not sure"].index(current_rating) if current_rating in ["Correct", "Incorrect", "Not sure"] else 2,
                        horizontal=True
                    )
                    new_notes = st.text_input("Farmer Observation Notes", value=current_notes)

                    st.markdown("**🔬 Expert Agronomist Verification (KVK / Extension):**")
                    exp_ver_toggle = st.checkbox("Mark as Expert Verified", value=is_exp_ver)
                    new_expert_disease = st.text_input("Verified Disease Diagnosis", value=current_expert, placeholder="e.g. Confirmed Early Blight")
                    new_expert_notes = st.text_area("Expert Field Notes", value=current_exp_notes, placeholder="Microscopic lab notes or corrective recommendations")

                    save_fb_btn = st.form_submit_button("💾 Save Feedback & Verification")

                    if save_fb_btn:
                        fb_obj = FeedbackRecord(
                            prediction_id=selected_id,
                            rating=new_rating,
                            farmer_notes=new_notes,
                            expert_verified_disease=new_expert_disease if exp_ver_toggle else None,
                            expert_notes=new_expert_notes if exp_ver_toggle else None,
                            is_expert_verified=exp_ver_toggle
                        )
                        s_ok, s_err = db.save_feedback(fb_obj)
                        if s_ok:
                            st.success("✅ Feedback successfully updated in SQLite!")
                            st.rerun()
                        else:
                            st.error(f"Error saving feedback: {s_err}")

                # Delete Record Button
                st.markdown("---")
                del_col1, del_col2 = st.columns([1, 2])
                with del_col1:
                    if st.button("🗑️ Delete This Record", type="secondary", key=f"del_btn_{selected_id}"):
                        d_ok, d_err = db.delete_prediction(selected_id)
                        if d_ok:
                            st.success(f"Record #{selected_id} deleted successfully.")
                            st.rerun()
                        else:
                            st.error(f"Failed to delete record: {d_err}")
