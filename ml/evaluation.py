"""
AgriVision AI - Unified Model Evaluation and Metrics Engine
===========================================================
Calculates, formats, and exports evaluation metrics across all ML approaches:
1. Support Vector Machine (SVM)
2. Random Forest
3. Convolutional Neural Network (CNN)
4. MobileNetV2 (Transfer Learning)

Ensures fair, identical evaluation on the same test sets with zero data leakage.
Outputs:
- Accuracy, Precision (macro & weighted), Recall (macro & weighted), F1-Score (macro & weighted)
- Confusion Matrix Heatmaps (PNG)
- Per-class Classification Reports (JSON & Text)
- Updates reports/model_comparison.csv
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def evaluate_predictions(
    y_true: Union[np.ndarray, List[int]],
    y_pred: Union[np.ndarray, List[int]],
    class_names: List[str],
    model_name: str,
    training_time_sec: float = 0.0,
    inference_time_ms: float = 0.0,
    y_prob: Optional[Union[np.ndarray, List[List[float]]]] = None,
    output_dir: Path = PROJECT_ROOT / "reports",
    split_name: str = "test"
) -> Dict:
    """
    Evaluates predictions, generates confusion matrix plot,
    and updates model comparison records.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cm_dir = output_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Core Academic Metrics
    acc = float(accuracy_score(y_true, y_pred))
    p_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    p_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    r_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    r_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report_dict = classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    # Confusion Matrix Visualization
    plt.figure(figsize=(14, 12))
    # Format labels for clean display
    display_labels = [c.replace("___", " ").replace("_", " ") for c in class_names]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_labels,
        yticklabels=display_labels,
        cbar=True,
        square=True
    )
    plt.title(f"{model_name} - Confusion Matrix ({split_name.capitalize()} Set)\nAccuracy: {acc:.2%}", fontsize=14, weight="bold", pad=12)
    plt.xlabel("Predicted Class", fontsize=12, labelpad=10)
    plt.ylabel("True Ground Truth Class", fontsize=12, labelpad=10)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()

    safe_model_slug = model_name.lower().replace(" ", "_").replace("/", "_")
    cm_plot_path = cm_dir / f"{safe_model_slug}_{split_name}_confusion_matrix.png"
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()

    metrics = {
        "model_name": model_name,
        "split": split_name,
        "accuracy": round(acc, 4),
        "precision_macro": round(p_macro, 4),
        "precision_weighted": round(p_weighted, 4),
        "recall_macro": round(r_macro, 4),
        "recall_weighted": round(r_weighted, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "training_time_seconds": round(training_time_sec, 2),
        "inference_latency_ms": round(inference_time_ms, 2),
        "total_test_samples": len(y_true),
        "confusion_matrix_plot": str(cm_plot_path),
        "per_class_report": report_dict
    }

    # These diagnostics assess probability scores; they do not calibrate a model.
    if y_prob is not None:
        probabilities = np.asarray(y_prob, dtype=float)
        if probabilities.ndim != 2 or probabilities.shape != (len(y_true), len(class_names)):
            raise ValueError("y_prob must have shape (number of samples, number of classes).")
        if not np.isfinite(probabilities).all():
            raise ValueError("y_prob contains non-finite values.")
        probabilities = np.clip(probabilities, 0.0, 1.0)
        row_sums = probabilities.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0):
            raise ValueError("Each y_prob row must have a positive sum.")
        probabilities = probabilities / row_sums
        top_confidence = probabilities.max(axis=1)
        top_correct = (probabilities.argmax(axis=1) == y_true).astype(float)
        ece = 0.0
        bin_edges = np.linspace(0.0, 1.0, 11)
        for bin_idx in range(len(bin_edges) - 1):
            lower, upper = bin_edges[bin_idx], bin_edges[bin_idx + 1]
            in_bin = (top_confidence >= lower) & (
                top_confidence <= upper if bin_idx == len(bin_edges) - 2 else top_confidence < upper
            )
            if in_bin.any():
                ece += float(in_bin.mean()) * abs(float(top_correct[in_bin].mean()) - float(top_confidence[in_bin].mean()))
        one_hot = label_binarize(y_true, classes=list(range(len(class_names))))
        metrics["top_label_ece_10_bins"] = round(ece, 4)
        metrics["multiclass_brier_score"] = round(float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))), 4)
        metrics["calibration_note"] = "Evaluation diagnostics only; probabilities have not been calibrated."

    # Save metrics JSON
    metrics_path = output_dir / f"{safe_model_slug}_{split_name}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Append or update model_comparison.csv
    update_comparison_csv(metrics, output_dir / "model_comparison.csv")

    return metrics


def update_comparison_csv(metrics: Dict, csv_path: Path):
    """
    Appends or updates the model entry in model_comparison.csv.
    """
    row = {
        "Model": metrics["model_name"],
        "Split": metrics["split"],
        "Accuracy": metrics["accuracy"],
        "Precision (Macro)": metrics["precision_macro"],
        "Recall (Macro)": metrics["recall_macro"],
        "F1-Score (Macro)": metrics["f1_macro"],
        "Precision (Weighted)": metrics["precision_weighted"],
        "Recall (Weighted)": metrics["recall_weighted"],
        "F1-Score (Weighted)": metrics["f1_weighted"],
        "Training Time (s)": metrics["training_time_seconds"],
        "Inference Latency (ms)": metrics["inference_latency_ms"],
        "Samples Evaluated": metrics["total_test_samples"],
        "Top-label ECE (10 bins)": metrics.get("top_label_ece_10_bins"),
        "Multiclass Brier Score": metrics.get("multiclass_brier_score")
    }

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        # Update if model and split already exist, otherwise append
        mask = (df["Model"] == metrics["model_name"]) & (df["Split"] == metrics["split"])
        if mask.any():
            for k, v in row.items():
                df.loc[mask, k] = v
        else:
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df.to_csv(csv_path, index=False)
    print(f"Updated benchmark record in {csv_path.name}")

