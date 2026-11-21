"""
AgriVision AI - Support Vector Machine (SVM) Training Pipeline
==============================================================
Trains a Support Vector Classifier (SVC) using combined Color Histogram + HOG features.
- Pipeline with StandardScaler to ensure proper feature scaling
- RBF (Radial Basis Function) Kernel
- Platt Scaling (probability=True) for calibrated posterior class probabilities
- Measured training time, validation evaluation, and final test benchmark
- Saves model pipeline to models/svm_model.joblib
"""

import sys
import time
from pathlib import Path
from typing import Dict
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.dataset_loader import load_classical_dataset
from ml.evaluation import evaluate_predictions


def train_svm(
    c_param: float = 10.0,
    gamma: str = "scale",
    kernel: str = "rbf",
    random_seed: int = 42
) -> Dict:
    """
    Trains and benchmarks the SVM model on extracted agricultural leaf features.
    """
    print("=" * 65)
    print("AgriVision AI - Training Support Vector Machine (SVM)")
    print(f"Kernel: {kernel} | C: {c_param} | Gamma: {gamma}")
    print("=" * 65)

    # 1. Load data
    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_classical_dataset()
    print(f"Dataset Loaded: Train={X_train.shape[0]}, Val={X_val.shape[0]}, Test={X_test.shape[0]}")
    print(f"Feature Dimension: {X_train.shape[1]} (HSV Color Histogram + HOG)")

    # 2. Build Pipeline: StandardScaler + SVC
    # probability=True activates Platt scaling for valid confidence scores
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            C=c_param,
            kernel=kernel,
            gamma=gamma,
            probability=True,
            random_state=random_seed
        ))
    ])

    # 3. Train and measure training latency
    print("\nTraining SVM Classifier...")
    start_time = time.perf_counter()
    pipeline.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time
    print(f"Training completed in: {training_time:.2f} seconds.")

    # 4. Validation evaluation
    y_val_pred = pipeline.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    print(f"Validation Accuracy: {val_acc:.2%}")

    # 5. Test set benchmark with inference latency calculation
    print("\nEvaluating on Test Set...")
    inference_start = time.perf_counter()
    y_test_pred = pipeline.predict(X_test)
    y_test_probs = pipeline.predict_proba(X_test)
    total_inf_time = time.perf_counter() - inference_start
    inf_latency_ms = (total_inf_time / len(X_test)) * 1000.0

    test_metrics = evaluate_predictions(
        y_true=y_test,
        y_pred=y_test_pred,
        y_prob=y_test_probs,
        class_names=class_names,
        model_name="Support Vector Machine (SVM)",
        training_time_sec=training_time,
        inference_time_ms=inf_latency_ms,
        split_name="test"
    )

    print(f"Test Accuracy:  {test_metrics['accuracy']:.2%}")
    print(f"Test F1-Score:  {test_metrics['f1_macro']:.4f} (Macro) | {test_metrics['f1_weighted']:.4f} (Weighted)")
    print(f"Inference Time: {inf_latency_ms:.2f} ms / image")

    # 6. Save trained model pipeline
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = models_dir / "svm_model.joblib"

    model_artifact = {
        "pipeline": pipeline,
        "class_names": class_names,
        "class_to_idx": {cls: i for i, cls in enumerate(class_names)},
        "metrics": test_metrics,
        "hyperparameters": {
            "C": c_param,
            "gamma": gamma,
            "kernel": kernel,
            "probability": True
        }
    }
    joblib.dump(model_artifact, model_save_path)
    print(f"Saved SVM model artifact to {model_save_path} ({model_save_path.stat().st_size / 1024:.1f} KB)")
    print("=" * 65)

    return test_metrics


if __name__ == "__main__":
    train_svm()

