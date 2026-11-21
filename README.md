# AgriVision AI 🌾
### AI-Based Crop Disease Detection & Intelligent Agricultural Decision Support System

An educational crop-health screening prototype with crop-specific disease classification, visible severity estimation, weather-risk guidance, scan history, and a Grad-CAM utility for supported deep models. Its current model benchmark uses procedurally generated demo images; real-field performance has not been established.

> **Disclaimer**: AgriVision AI is an educational decision-support tool. It does not replace field agricultural experts, agronomists, or certified extension officers.

---

## 🎯 Target Crops & Diagnostic Categories

AgriVision AI supports 18 verified diagnostic classes across 6 essential agricultural crops:

| Target Crop | Supported Health & Disease Categories |
| :--- | :--- |
| **Tomato** | Early Blight, Late Blight, Healthy |
| **Potato** | Early Blight, Late Blight, Healthy |
| **Corn (Maize)** | Common Rust, Northern Leaf Blight, Healthy |
| **Apple** | Apple Scab, Black Rot, Healthy |
| **Rice** | Brown Spot, Leaf Blast, Healthy |
| **Wheat** | Brown Rust, Yellow Rust, Healthy |

---

## 🏗️ Project Architecture

```
AGRIVISION-AI/
├── app.py                      # Main Streamlit Multi-Page Entrypoint
├── pages/                      # Application Page Modules
│   ├── 1_Dashboard.py          # Real-time System Metrics & Telemetry
│   ├── 2_Disease_Detection.py  # Image Uploader, Inference & Grad-CAM
│   ├── 3_Model_Comparison.py   # Multi-Model Benchmark (SVM vs RF vs CNN vs MobileNet)
│   ├── 4_Severity_Analysis.py  # OpenCV Leaf Segmentation & Area Analysis
│   ├── 5_Weather_Assessment.py # Open-Meteo API Real-Time Risk Engine
│   ├── 6_Prediction_History.py # SQLite Prediction Audit Log & Feedback
│   └── 7_About.py              # Academic Documentation & Methodology
├── ml/                         # Machine Learning Pipeline
│   ├── dataset_loader.py       # PyTorch & Classical Feature Loaders
│   ├── preprocessing.py        # 224x224 Standardizer, Augmentation & HOG/Color
│   ├── feature_extraction.py   # HSV Color Histograms & HOG Extraction
│   ├── train_svm.py            # Support Vector Classifier
│   ├── train_random_forest.py  # Random Forest Ensemble Classifier
│   ├── train_cnn.py            # Custom Deep CNN Architecture
│   ├── train_mobilenet.py      # MobileNetV2 Transfer Learning & Fine-Tuning
│   ├── predict.py              # Unified Model Inference Engine
│   ├── evaluation.py           # Metrics, Confusion Matrices, ROC Curves
│   └── gradcam.py              # Explainable AI (Grad-CAM) Visualizer
├── image_processing/           # Computer Vision & Segmentation
│   ├── segmentation.py         # HSV Masking & Morphological Operators
│   └── severity_estimation.py  # Visible Lesion Percentage Estimator
├── services/                   # External Services & Business Logic
│   ├── weather_service.py      # Open-Meteo REST Client & Risk Matrix
│   ├── recommendation_service.py # Agronomic Disease Knowledge Base
│   └── translation_service.py  # English / Hindi Bilingual Localization
├── database/                   # Persistence Layer
│   ├── database.py             # SQLite Connection Manager & Schema
│   └── models.py               # ORM & History Models
├── data/                       # Dataset Storage
│   ├── raw/                    # Raw Ingested Images
│   ├── processed/              # Stratified (Train / Val / Test) 224x224
│   └── external_test/          # Optional external images (or generated demo images)
├── models/                     # Saved Model Weights (.pth, .joblib)
├── reports/                    # Generated Metrics, Plots & Logs
│   ├── confusion_matrices/
│   ├── training_history/
│   └── eda/                    # Exploratory Data Analysis Plots
├── notebooks/                  # Interactive Academic Notebooks
├── scripts/                    # CLI Utilities & Automation
│   ├── prepare_dataset.py      # Dataset Ingestion, Validation & Splitting
│   └── run_eda.py              # Automated EDA Engine
└── requirements.txt            # Python Dependencies
```

---

## 🚀 Environment Setup

### 1. Requirements & System Compatibility
- **Tested Environment**: Python 3.12 (macOS Apple Silicon / Linux / Windows)
- **Memory Footprint**: Designed to run smoothly on standard student laptops with 8 GB RAM and CPU inference.

### 2. Installation
```bash
# Clone the project repository
cd AGRIVISION-AI

# Install verified dependencies
pip install -r requirements.txt
```

---

## 📊 Phase 1: Dataset Pipeline & EDA

### 1. Import real labeled leaf photos
Prepare an input folder with one directory per supported class, using the exact class names listed above. Then run:
```bash
python3 scripts/import_real_dataset.py --source /path/to/labeled-photos
```

Optionally pass an independently sourced, class-folder dataset with `--external-source /path/to/field-photos`. The importer checks decodability, removes exact duplicates within each class, makes a deterministic per-class 70/15/15 image-level split, checks exact hash overlap across splits, and writes `data/processed/dataset_import_summary.json`. It does not download data, verify labels, prevent same-plant leakage, or grant dataset usage rights. Record the source, license, and how labels were verified before training; group splits by plant or collection session when that information exists.

Possible sources to review include [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), which provides controlled-background leaf images, and [PlantDoc](https://github.com/ai-agriculture-circuits-and-systems/plant_doc_detection), which describes real RGB images across 13 species and 29 disease classes. Their labels do not exactly match all 18 classes in this project; map only labels you can verify, and do not treat a dataset split as independent field validation unless its collection sources are independent.

The old procedural generator remains available only for UI demos. It is not real plant imagery and is not evidence of field accuracy. It now requires explicit flags and refuses to overwrite existing data without `--replace`:
```bash
python3 scripts/prepare_dataset.py --synthetic --replace
```

### 2. Run Exploratory Data Analysis (EDA)
```bash
python3 scripts/run_eda.py
```
Outputs generated in `reports/eda/`:
- `class_distribution.png`: Sample count per crop disease class
- `crop_distribution.png`: Species-level distribution across splits
- `channel_statistics.png`: RGB intensity shifts (Healthy vs. Diseased foliage)
- `sample_montage.png`: High-resolution representative leaf matrix
- `eda_summary.json`: Quantitative summary metrics


---

## 🧠 Phase 2: Machine Learning Model Training & Evaluation

All 4 machine learning paradigms have been trained and evaluated under identical train/val/test splits:

```bash
# Train all models sequentially
python3 scripts/train_all_models.py

# Generate comparison reports, metrics table, and confusion matrices
python3 scripts/generate_model_comparison.py
```

### Evaluation status

The checked-in metrics are historical artifacts and are **not a valid single head-to-head benchmark**: the Random Forest and SVM internal-test files contain 216 examples, while CNN and MobileNetV2 contain 144. The dataset-generation code creates procedural images, including the generated external set. The app labels the benchmark accordingly and does not claim validated field accuracy. Import and document real images, train every model on the same split, then regenerate all reports before presenting comparative accuracy.

---

## 💻 Running the Streamlit Web Application

To launch the full interactive web application:

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

### Modules Included in the Web Application:
1. **🔬 Disease Detection (`pages/1_Disease_Detection.py`)**: Upload a leaf photo, select its crop, view one crop-specific Random Forest prediction and its model score, estimate visible severity, review care guidance, and submit feedback. Current saved weights have not been calibrated; after retraining, score calibration is fit on the validation split. A model score is not the probability that the diagnosis is correct.
2. **📊 Model Comparison (`pages/2_📊_Model_Comparison.py`)**: Academic benchmark dashboard with accuracy, F1-scores, latency trade-offs, and interactive confusion matrices.
3. **🔍 Severity Analysis (`pages/3_🔍_Severity_Analysis.py`)**: Dedicated OpenCV morphometric laboratory with interactive sliders for severity thresholds and visual lesion contours.
4. **🌦️ Weather Assessment (`pages/4_🌦️_Weather_Assessment.py`)**: Live Open-Meteo API integration evaluating ambient atmospheric risk (Temperature, Humidity, Rain probability) for crop-specific fungal outbreaks.
5. **📜 Prediction History (`pages/5_📜_Prediction_History.py`)**: SQLite audit trail for inspecting past scans, reviewing farmer feedback, expert agronomist validation, and exporting CSV reports.
6. **📈 Analytics Dashboard (`pages/6_📈_Dashboard.py`)**: Interactive Plotly charts displaying total scans, health ratios, crop distributions, top pathogens, and feedback statistics.
7. **ℹ️ About & Academic Documentation (`pages/7_ℹ️_About.py`)**: System architecture, citations, phytopathological references, and academic integrity policies.

---

## 🌐 Multilingual Support (English & Hindi)
Switch seamlessly between English and Hindi using the language toggle in the sidebar. All UI labels, disease descriptions, visible symptoms, preventive measures, and safety disclaimers are accurately translated.
