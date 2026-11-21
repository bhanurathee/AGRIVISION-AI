"""AgriVision AI leaf screening page."""

import sys
import uuid
import json
import hashlib
from pathlib import Path
from PIL import Image, ImageOps
import streamlit as st

# Setup Project Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.predict import get_predictor
from image_processing.severity_estimation import get_severity_estimator
from services.recommendation_service import get_knowledge_service
from services.translation_service import get_translation_service
from database.database import get_db_manager
from database.models import PredictionRecord, FeedbackRecord

# Configuration
predictor = get_predictor()
severity_estimator = get_severity_estimator()
knowledge_svc = get_knowledge_service()
translation_svc = get_translation_service()
db_manager = get_db_manager()

lang = st.session_state.get("language", "en")

# Initialize Session State
if "current_analysis" not in st.session_state:
    st.session_state["current_analysis"] = None
if "current_image" not in st.session_state:
    st.session_state["current_image"] = None
if "current_pred_id" not in st.session_state:
    st.session_state["current_pred_id"] = None
if "feedback_status" not in st.session_state:
    st.session_state["feedback_status"] = None
if "current_image_key" not in st.session_state:
    st.session_state["current_image_key"] = None
if "current_analysis_crop" not in st.session_state:
    st.session_state["current_analysis_crop"] = None

# Page styling
st.markdown("""
<style>
  .block-container {padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1360px;}
  [data-testid="stSidebar"] {border-right: 1px solid #e6eee8;}
  div[data-testid="stFileUploader"] {border: 1px dashed #8db99a; border-radius: 14px;
    padding: .35rem;}
  div[data-testid="stMetric"] {border: 1px solid rgba(128,150,135,.25);
    padding: .65rem .9rem; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)
st.title("🌿 " + translation_svc.t("nav_detection", lang))
st.caption(translation_svc.t("upload_help", lang))
st.caption("Whole plants, cobs, fruit, deep shadows, or busy backgrounds can make the result less useful. This is a screening estimate; confirm concerns with a local agricultural expert.")

selected_model_key = "random_forest"
sample_images_dir = ROOT_DIR / "data" / "external_test"
sample_options = {"Choose a demo photo": None}
if sample_images_dir.exists():
    for crop_dir in sorted(sample_images_dir.iterdir()):
        if crop_dir.is_dir() and not crop_dir.name.startswith("."):
            samples = list(crop_dir.glob("*.jpg"))
            if samples:
                display_name = crop_dir.name.replace("___", " — ").replace("_", " ")
                sample_options[display_name] = samples[0]

# Layout Columns
col_upload, col_result = st.columns([1, 1.25])

with col_upload:
    st.markdown("### 1 · " + translation_svc.t("upload_heading", lang))
    uploaded_file = st.file_uploader(
        "Choose a photo or drag it here",
        type=["jpg", "jpeg", "png"],
        help="Use a close, well-lit photo of one leaf."
    )
    with st.expander("Try a demo photo instead"):
        selected_sample_label = st.selectbox("Example leaf", options=list(sample_options.keys()))
    selected_sample_path = sample_options[selected_sample_label]

    if uploaded_file is not None:
        try:
            new_image_loaded = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
            if min(new_image_loaded.size) < 256:
                st.warning("This image is small. A higher-resolution close-up of one leaf may give the model more useful detail.")
            gray_range = new_image_loaded.convert("L").getextrema()
            if gray_range[1] - gray_range[0] < 5:
                st.warning("This image appears to have almost no visual detail. Check that the uploaded photo is correct.")
            image_key = "upload:" + hashlib.sha256(uploaded_file.getvalue()).hexdigest()
            if image_key != st.session_state.get("current_image_key"):
                st.session_state["current_analysis"] = None
                st.session_state["current_pred_id"] = None
                st.session_state["feedback_status"] = None
            st.session_state["current_image_key"] = image_key
            st.session_state["current_image"] = new_image_loaded
            st.image(new_image_loaded, caption="Uploaded Leaf Photograph", width="stretch")
        except Exception as e:
            st.error(f"Failed to read image: {e}")
    elif selected_sample_path is not None:
        try:
            new_image_loaded = Image.open(selected_sample_path).convert("RGB")
            image_key = f"sample:{selected_sample_path.resolve()}"
            if image_key != st.session_state.get("current_image_key"):
                st.session_state["current_analysis"] = None
                st.session_state["current_pred_id"] = None
                st.session_state["feedback_status"] = None
            st.session_state["current_image_key"] = image_key
            st.session_state["current_image"] = new_image_loaded
            st.image(new_image_loaded, caption=f"Demo photo · {selected_sample_label}", width="stretch")
        except Exception as e:
            st.error(f"Failed to open sample: {e}")
    elif st.session_state["current_image"] is not None:
        st.image(st.session_state["current_image"], caption="Active Leaf Photograph", width="stretch")

    if st.session_state.get("current_image") is not None:
        active_image = st.session_state["current_image"]
        st.caption(f"Image ready · {active_image.width} × {active_image.height} px · RGB")

    st.markdown("### 2 · Choose the crop")
    crop_filter = st.selectbox(
        "What crop is in the photo?",
        options=["Apple", "Corn", "Potato", "Rice", "Tomato", "Wheat"],
        index=None,
        placeholder="Choose the crop in your photo",
        help="The model will compare disease classes for this crop only."
    )
    if st.session_state.get("current_analysis_crop") is not None and st.session_state["current_analysis_crop"] != crop_filter:
        st.session_state["current_analysis"] = None
        st.session_state["current_pred_id"] = None
        st.session_state["feedback_status"] = None
    if crop_filter:
        st.caption(f"Diagnosis will check {crop_filter} disease classes only.")
    else:
        st.info("Choose the crop shown in your photo, then check it.")

    run_btn = st.button("🌱 " + translation_svc.t("btn_detect", lang), type="primary", width="stretch")

    if run_btn:
        active_img = st.session_state.get("current_image")
        if active_img is not None and crop_filter:
            with st.spinner("Checking the photo…" if lang == "en" else "तस्वीर की जाँच हो रही है…"):
                # Keep inference failures visible and actionable in the page.
                try:
                    pred_res = predictor.predict(
                        active_img,
                        model_name=selected_model_key,
                        crop_filter=crop_filter
                    )
                except Exception as exc:
                    st.error(f"Prediction could not be completed: {type(exc).__name__}: {exc}")
                    pred_res = {"success": False, "error": str(exc)}

                if pred_res.get("success"):
                    pred_class = pred_res["predicted_class"]
                    crop = pred_res["crop"]
                    disease = pred_res["disease"]
                    is_healthy = pred_res["is_healthy"]
                    confidence = pred_res["confidence"]
                    conf_pct = pred_res["confidence_pct"]
                    top_3 = pred_res["top_3"]

                    # 2. Get Structured Knowledge
                    info = knowledge_svc.get_disease_info(pred_class, language=lang)
                    display_disease_name = info["disease_name"] if info else disease

                    # 3. Severity Estimation
                    sev_res = severity_estimator.estimate_severity(active_img, predicted_disease=pred_class)
                    sev_pct = sev_res.get("affected_percentage") if sev_res.get("is_reliable") else None
                    sev_cat = sev_res.get("severity_category", "Unavailable")

                    # 5. Save Record to SQLite
                    saved_img_fn = f"leaf_{uuid.uuid4().hex[:8]}.jpg"
                    saved_img_path = db_manager.uploads_dir / saved_img_fn
                    active_img.save(saved_img_path)

                    rec = PredictionRecord(
                        prediction_uuid=str(uuid.uuid4()),
                        crop_name=crop,
                        predicted_class=pred_class,
                        display_name=display_disease_name,
                        confidence_score=float(confidence),
                        severity_percentage=float(sev_pct) if sev_pct is not None else None,
                        severity_category=sev_cat,
                        model_name=pred_res["model_name"],
                        image_filename=str(saved_img_path),
                        gradcam_filename=None,
                        top3_json=json.dumps(top_3)
                    )
                    # Keep working across Streamlit hot reloads where an older
                    # dataclass definition may still be cached in the process.
                    rec.calibration_method = pred_res.get("calibration_method")
                    db_ok, pred_db_id, _ = db_manager.insert_prediction(rec)

                    # Cache in session state
                    st.session_state["current_analysis"] = {
                        "pred_res": pred_res,
                        "info": info,
                        "display_disease_name": display_disease_name,
                        "sev_res": sev_res,
                        "sev_pct": sev_pct,
                        "sev_cat": sev_cat,
                        "sample_expected_crop": selected_sample_label.split(" — ", 1)[0] if selected_sample_path else None
                    }
                    st.session_state["current_pred_id"] = pred_db_id
                    st.session_state["feedback_status"] = None
                    st.session_state["current_analysis_crop"] = crop_filter
                    st.rerun()
                else:
                    st.error(f"Prediction failed: {pred_res.get('error')}")
        elif not crop_filter:
            st.warning("Choose the crop shown in your photo, then check it.")
        else:
            st.warning("Please upload a leaf photograph or select a sample leaf first!")

with col_result:
    st.markdown("### 3 · " + translation_svc.t("diagnosis_result", lang))

    analysis = st.session_state.get("current_analysis")

    if analysis is not None:
        pred_res = analysis["pred_res"]
        info = analysis["info"]
        display_disease_name = analysis["display_disease_name"]
        sev_res = analysis["sev_res"]
        sev_pct = analysis["sev_pct"]
        sev_cat = analysis["sev_cat"]
        sample_expected_crop = analysis.get("sample_expected_crop")

        crop = pred_res["crop"]
        is_healthy = pred_res["is_healthy"]
        conf_pct = pred_res["confidence_pct"]

        # Status Banner
        if is_healthy:
            st.success(f"### 🌿 No disease pattern detected\nThe model did not find a supported disease pattern on this {crop} image.")
        else:
            st.warning(f"### Possible {display_disease_name}\nThis is a screening result, not a confirmed diagnosis.")
        if sample_expected_crop and crop.lower() != sample_expected_crop.lower():
            st.warning(f"The demo photo is labeled {sample_expected_crop}, but the crop selected for screening is {crop}.")

        # Keep the two percentages together and name what each one measures.
        score_col, damage_col = st.columns(2, gap="medium")
        with score_col:
            st.metric("Disease prediction score", conf_pct)
            st.caption("How strongly the model favored this result among supported diseases. Not a probability of correctness.")

        with damage_col:
            if sev_res.get("is_reliable"):
                st.metric("Crop damage estimate", f"{sev_pct:.1f}%", sev_cat)
                st.caption("Image-based estimate of visibly flagged area; photo quality and background can affect it.")
            else:
                st.metric("Crop damage estimate", "Unavailable")
                st.caption(sev_res.get("warning_message", "Could not estimate visible damage from this photo."))

        # Optional visual detail for the damage estimate.
        if sev_res.get("is_reliable"):
            if sev_res.get("overlay_rgb") is not None:
                with st.expander("See the areas marked in the photo"):
                    st.image(sev_res["overlay_rgb"], caption="Areas marked by image processing", width="stretch")
                    st.caption(translation_svc.t("severity_disclaimer", lang))

        # Practical disease information and care suggestions
        if info and not is_healthy:
            with st.expander("What to look for and what to do"):
                if info.get("description"):
                    st.markdown(info["description"])
                symptoms = info.get("symptoms", [])
                if symptoms:
                    st.markdown("**Common signs**")
                    for symptom in symptoms[:4]:
                        st.markdown(f"- {symptom}")
                actions = info.get("general_management", []) or info.get("preventive_measures", [])
                if actions:
                    st.markdown("**Practical next steps**")
                    for action in actions[:4]:
                        st.markdown(f"- {action}")
                st.caption(info.get("disclaimer", "Confirm the issue before applying treatment."))

        with st.expander("How to read this result"):
            st.markdown(f"- **Crop checked:** {pred_res.get('crop_filter') or crop}")
            st.caption("The disease prediction score is normalized across supported diseases for the selected crop. It is not the probability that the result is correct.")
            st.caption("A clear close-up leaf photo and the correct crop selection help. Ask a local agricultural expert to confirm before treating plants.")

        # 1-Click Farmer Feedback
        cur_id = st.session_state.get("current_pred_id")
        fb_status = st.session_state.get("feedback_status")
        with st.expander("Was this result helpful?"):
            st.caption(translation_svc.t("feedback_prompt", lang))
            if fb_status:
                st.success(f"Feedback saved: **{fb_status}**")
            fb_col1, fb_col2, fb_col3 = st.columns(3)
            feedback_options = [
                (fb_col1, "Correct", translation_svc.t("feedback_correct", lang), "btn_fb_correct_state", "Correct diagnosis"),
                (fb_col2, "Incorrect", translation_svc.t("feedback_incorrect", lang), "btn_fb_incorrect_state", "Incorrect diagnosis"),
                (fb_col3, "Not sure", translation_svc.t("feedback_notsure", lang), "btn_fb_unsure_state", "Not sure")
            ]
            for column, rating, label, key, status in feedback_options:
                if column.button(label, key=key, width="stretch") and cur_id:
                    db_manager.save_feedback(FeedbackRecord(prediction_id=cur_id, rating=rating))
                    st.session_state["feedback_status"] = status
                    st.rerun()

    else:
        if st.session_state.get("current_image") is not None:
            if not crop_filter:
                st.info("Photo received. Choose its crop above and tap **Check this leaf** to continue.")
            else:
                st.info(f"Photo ready for {crop_filter}. Tap **Check this leaf** to see the result.")
        else:
            st.info("Your result will appear here after you add a photo and choose the crop.")
