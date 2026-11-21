"""
AgriVision AI - Random Forest Training Pipeline
===============================================
Trains an ensemble Random Forest Classifier using combined Color Histogram + HOG features:
- Configurable ensemble size (n_estimators), depth, and bootstrap sampling
- Multi-core parallel execution (n_jobs=-1)
- Feature importance breakdown: Color Histograms vs. HOG Structural Gradients
- Measures training duration and per-sample inference latency
- Evaluates on validation and unseen test sets
- Saves model artifact to models/random_forest_model.joblib
"""

import sys
import time
import json
from pathlib import Path
from typing import Dict
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.dataset_loader import load_classical_dataset
from ml.evaluation import evaluate_predictions
from ml.calibration import fit_temperature


def train_random_forest(
    n_estimators: int = 150,
    max_depth: int = 20,
    min_samples_split: int = 2,
    random_seed: int = 42
) -> Dict:
    """
    Trains, benchmarks, and analyzes feature importances of the Random Forest model.
    """
    print("=" * 65)
    print("AgriVision AI - Training Random Forest Classifier")
    print(f"Trees (n_estimators): {n_estimators} | Max Depth: {max_depth} | Seed: {random_seed}")
    print("=" * 65)

    # 1. Load data
    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_classical_dataset()
    print(f"Dataset Loaded: Train={X_train.shape[0]}, Val={X_val.shape[0]}, Test={X_test.shape[0]}")
    print(f"Feature Dimension: {X_train.shape[1]} (HSV Color Histogram + HOG)")

    # 2. Instantiate Random Forest
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=random_seed,
        n_jobs=-1,
        class_weight="balanced"
    )

    # 3. Train and measure training duration
    print("\nTraining Random Forest Ensemble...")
    start_time = time.perf_counter()
    rf.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time
    print(f"Training completed in: {training_time:.2f} seconds.")

    # 4. Validation evaluation
    y_val_pred = rf.predict(X_val)
    y_val_probs = rf.predict_proba(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    print(f"Validation Accuracy: {val_acc:.2%}")
    crop_temperatures = {}
    crop_calibration_samples = {}
    class_crops = [name.split("___", 1)[0].casefold() for name in class_names]
    for crop_name in sorted(set(class_crops)):
        crop_class_indices = [idx for idx, name in enumerate(class_crops) if name == crop_name]
        validation_mask = np.isin(y_val, crop_class_indices)
        crop_calibration_samples[crop_name] = int(validation_mask.sum())
        if validation_mask.sum() < 30:
            print(f"Skipping {crop_name} calibration: only {validation_mask.sum()} validation images (need at least 30).")
            continue
        local_class_index = {original: local for local, original in enumerate(crop_class_indices)}
        local_labels = np.array([local_class_index[int(label)] for label in y_val[validation_mask]], dtype=np.int64)
        local_probs = y_val_probs[validation_mask][:, crop_class_indices]
        local_probs = local_probs / np.clip(local_probs.sum(axis=1, keepdims=True), 1e-12, None)
        crop_temperatures[crop_name] = fit_temperature(local_probs, local_labels)
    print("Validation-fitted crop-wise score temperatures: " + str(crop_temperatures))

    # 5. Test set benchmark and inference latency
    print("\nEvaluating on Test Set...")
    inference_start = time.perf_counter()
    y_test_pred = rf.predict(X_test)
    y_test_probs = rf.predict_proba(X_test)
    total_inf_time = time.perf_counter() - inference_start
    inf_latency_ms = (total_inf_time / len(X_test)) * 1000.0

    test_metrics = evaluate_predictions(
        y_true=y_test,
        y_pred=y_test_pred,
        y_prob=y_test_probs,
        class_names=class_names,
        model_name="Random Forest",
        training_time_sec=training_time,
        inference_time_ms=inf_latency_ms,
        split_name="test"
    )

    print(f"Test Accuracy:  {test_metrics['accuracy']:.2%}")
    print(f"Test F1-Score:  {test_metrics['f1_macro']:.4f} (Macro) | {test_metrics['f1_weighted']:.4f} (Weighted)")
    print(f"Inference Time: {inf_latency_ms:.2f} ms / image")

    # 6. Feature Importance Analysis (Color vs HOG)
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    importances = rf.feature_importances_

    color_dim = 64  # 32 (H) + 16 (S) + 16 (V)
    color_importance = float(np.sum(importances[:color_dim]))
    hog_importance = float(np.sum(importances[color_dim:]))

    print(f"\nFeature Importance Breakdown:")
    print(f"  HSV Color Histograms ({color_dim} features): {color_importance:.2%}")
    print(f"  HOG Gradients/Textures ({len(importances) - color_dim} features): {hog_importance:.2%}")

    # Plot Feature Group Importance
    plt.figure(figsize=(8, 5))
    categories = ["HSV Color Histograms\n(Chlorosis/Necrosis)", "HOG Descriptors\n(Lesions & Venation)"]
    vals = [color_importance * 100, hog_importance * 100]
    colors = ["#2ca02c", "#1f77b4"]

    bars = plt.bar(categories, vals, color=colors, edgecolor="black", width=0.5)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., h + 1, f"{h:.1f}%", ha="center", va="bottom", weight="bold")

    plt.title("Random Forest Feature Group Importance Distribution", fontsize=13, weight="bold")
    plt.ylabel("Relative Importance (%)", fontsize=11)
    plt.ylim(0, max(vals) + 15)
    plt.tight_layout()

    fi_plot_path = reports_dir / "random_forest_feature_importance.png"
    plt.savefig(fi_plot_path, dpi=200)
    plt.close()
    print(f"Saved feature importance plot to {fi_plot_path.name}")

    # 7. Save model artifact
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = models_dir / "random_forest_model.joblib"

    model_artifact = {
        "model": rf,
        "class_names": class_names,
        "class_to_idx": {cls: i for i, cls in enumerate(class_names)},
        "metrics": test_metrics,
        "crop_temperatures": crop_temperatures,
        "crop_calibration_samples": crop_calibration_samples,
        "calibration_method": "crop-wise temperature scaling fitted on validation split",
        "feature_importances": {
            "color_importance": color_importance,
            "hog_importance": hog_importance
        },
        "hyperparameters": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split
        }
    }
    joblib.dump(model_artifact, model_save_path)
    print(f"Saved Random Forest model artifact to {model_save_path} ({model_save_path.stat().st_size / 1024:.1f} KB)")
    print("=" * 65)

    return test_metrics


if __name__ == "__main__":
    train_random_forest()

