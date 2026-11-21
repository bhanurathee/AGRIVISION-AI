"""
AgriVision AI - Module 11: Academic Documentation & Architecture (Enhanced UI)
==============================================================================
Academic documentation portal:
- Objectives and curriculum context
- Visual pipeline architecture & component map
- Crop & pathogen directory (18 classes across 6 target crops)
- Engineering safeguards & ethical principles
- Research citations (PlantVillage, PlantDoc, Open-Meteo)
"""

import sys
from pathlib import Path
import streamlit as st

# Setup Root Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.translation_service import get_translation_service
from services.recommendation_service import get_knowledge_service

ts = get_translation_service()
ks = get_knowledge_service()
lang = st.session_state.get("language", "en")

st.title("ℹ️ " + ts.t("nav_about", lang))
st.caption("How AgriVision works, what it can do, and where its limits are.")

tab_overview, tab_arch, tab_crops, tab_ethics, tab_cite = st.tabs([
    "🎯 Project Overview",
    "🏗️ System Architecture",
    "🌾 Supported Crops & Pathologies",
    "🛡️ Ethical Principles & Safeguards",
    "📚 Citations & Research References"
])

with tab_overview:
    st.markdown("""
    ### 🎯 Project Background & Mission
    **AgriVision AI** was developed as an academically thorough, fully functional machine learning system
    for agricultural decision support. Rather than presenting a mere superficial prototype, every single subsystem
    is backed by genuine algorithms:
    - **Multi-Paradigm ML:** Support Vector Machines (SVM), Random Forests (RF), Custom Deep CNN, and MobileNetV2 Transfer Learning.
    - **Explainable AI (XAI):** Gradient-weighted Class Activation Mapping (Grad-CAM) providing spatial attention transparency.
    - **Computer Vision Morphometry:** OpenCV HSV & Otsu color-space segmentation calculating visible foliar severity percentages.
    - **Real-Time Meteorological Modeling:** Open-Meteo live API integration evaluating microclimate epidemiological risks.
    - **Bilingual Agronomic Guidance:** Verified English & Hindi integrated pest management recommendations.
    """)

with tab_arch:
    st.markdown("""
    ### 🏗️ Modular Component Pipeline
    
    ```
    AgriVision-AI/
    ├── app.py                         # Streamlit Portal & Navigation Gateway
    ├── pages/                         # Multi-page User Interface
    │   ├── 1_🔬_Disease_Detection.py  # Image upload, diagnosis, Grad-CAM, & feedback
    │   ├── 2_📊_Model_Comparison.py   # Empirical benchmark dashboard & confusion matrices
    │   ├── 3_🔍_Severity_Analysis.py  # Interactive OpenCV severity estimation lab
    │   ├── 4_🌦️_Weather_Assessment.py # Open-Meteo live microclimate risk calculator
    │   ├── 5_📜_Prediction_History.py # SQLite database audit trail & record management
    │   ├── 6_📈_Dashboard.py          # Real-time epidemiological KPIs & Plotly charts
    │   └── 7_ℹ️_About.py              # Academic report & phytopathological documentation
    ├── ml/                            # Machine Learning Core
    │   ├── preprocessing.py           # Image normalization, augmentation, tensor prep
    │   ├── feature_extraction.py      # HSV Color Histograms + HOG feature extraction
    │   ├── train_svm.py               # RBF-Kernel Support Vector Machine
    │   ├── train_random_forest.py     # 150-Tree Random Forest Classifier
    │   ├── train_cnn.py               # Custom 4-Block Deep Convolutional Network
    │   ├── train_mobilenet.py         # MobileNetV2 Transfer Learning Architecture
    │   ├── predict.py                 # Unified inference engine with calibrated softmax
    │   ├── evaluation.py              # Macro-averaged metrics, precision, recall, F1
    │   └── gradcam.py                 # Final conv-layer gradient activation heatmaps
    ├── image_processing/              # Computer Vision Modules
    │   ├── segmentation.py            # Otsu + HSV leaf canopy & lesion isolation
    │   └── severity_estimation.py     # Affected Area % = (Lesion Area / Leaf Area) * 100
    ├── services/                      # Agronomic & External APIs
    │   ├── weather_service.py         # Open-Meteo Geocoding & Atmospheric API
    │   ├── recommendation_service.py  # 18-Class Bilingual Phytopathological Repository
    │   └── translation_service.py     # English & Hindi agricultural localization
    └── database/                      # Persistence Layer
        ├── models.py                  # Dataclass schemas for predictions & farmer feedback
        └── database.py                # Thread-safe SQLite repository manager
    ```
    """)

with tab_crops:
    st.markdown("### 🌾 Target Crops & Diagnostic Categories")
    st.caption("18 supported demo classes across 6 target crops; the current dataset does not validate field performance:")

    classes = ks.get_all_classes()
    crop_groups = {}
    for c in classes:
        crop_name = c.split("___")[0]
        crop_groups.setdefault(crop_name, []).append(c)

    for crop, cls_list in sorted(crop_groups.items()):
        with st.expander(f"🌿 {crop} ({len(cls_list)} diagnostic categories)"):
            for cls_name in cls_list:
                info = ks.get_disease_info(cls_name, language="en")
                st.markdown(f"- **{info['disease_name']}** (`{cls_name}`) — *{info['scientific_name']}*")

with tab_ethics:
    st.markdown("""
    ### 🛡️ Academic Integrity & Operational Principles
    1. **Support Tool, Not Replacement:** AgriVision AI serves as an advisory decision support tool. It does not replace field agronomists or Krishi Vigyan Kendra (KVK) extension officers.
    2. **Zero Fabricated Diagnoses:** When model checkpoints are unavailable, the system explicitly reports unavailability rather than fabricating synthetic inferences.
    3. **Hazardous Chemical Restraint:** The system emphasizes biological and cultural integrated pest management (IPM). It strictly warns against applying synthetic chemical fungicides without certified agronomist dosage prescriptions.
    4. **Scientific Distinction:** Weather risk assesses atmospheric favorability; it never claims to confirm physical plant disease.
    """)

with tab_cite:
    st.markdown("""
    ### 📚 Academic Citations & Datasets
    - **PlantVillage Dataset:** Hughes, D., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv preprint arXiv:1511.08060*.
    - **PlantDoc Dataset:** Singh, D. et al. (2020). PlantDoc: A Dataset for Visual Plant Disease Detection. *CoDS-COMAD 2020*. Class coverage differs from this prototype; verify source labels and license before reuse.
    - **PlantDoc Dataset:** Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). PlantDoc: a dataset for visual plant disease detection in the wild. *Proceedings of the 7th ACM IKDD CoDS and 25th COMAD*.
    - **Open-Meteo API:** Zippenfenig, P. (2023). Open-Meteo.com Free Weather API.
    - **Grad-CAM:** Selvaraju, R. R., Cogswell, M., Das, A., Vedaldi, A., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *IEEE ICCV*.
    """)
