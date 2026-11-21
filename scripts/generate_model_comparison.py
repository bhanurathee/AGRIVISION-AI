"""
AgriVision AI - Comprehensive Model Evaluation & Comparison Generator
=====================================================================
Generates comparative academic visualizations, multi-model confusion matrices,
latency/throughput trade-off analysis, and exports the final academic
evaluation report (reports/MODEL_EVALUATION_REPORT.md).

Models Evaluated:
1. Support Vector Machine (SVM)
2. Random Forest
3. Custom Convolutional Neural Network (CNN)
4. MobileNetV2 (Transfer Learning & Fine-Tuning)
"""

import sys
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPORTS_DIR = PROJECT_ROOT / "reports"
CM_DIR = REPORTS_DIR / "confusion_matrices"


def generate_comparison_charts():
    """Generates comparative multi-model evaluation charts."""
    csv_path = REPORTS_DIR / "model_comparison.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Model comparison file not found at {csv_path}")

    df = pd.read_csv(csv_path)
    print("Loaded benchmark metrics:")
    print(df[["Model", "Split", "Accuracy", "F1-Score (Macro)", "Training Time (s)", "Inference Latency (ms)"]])

    sns.set_theme(style="whitegrid", font="sans-serif")
    palette = ["#2b5c8f", "#2ca02c", "#d95f02", "#7570b3"]

    # 1. Accuracy Comparison Across Splits (Test vs External Test)
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(
        data=df,
        x="Model",
        y="Accuracy",
        hue="Split",
        palette={"test": "#1f77b4", "external_test": "#2ca02c"},
        edgecolor="black"
    )
    plt.title("Model Accuracy Comparison Across Internal & External Test Splits", fontsize=13, weight="bold")
    plt.ylabel("Accuracy", fontsize=11)
    plt.xlabel("")
    plt.ylim(0, 0.6)
    plt.xticks(rotation=15, ha="right")

    for p in ax.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0:
            ax.annotate(f"{h:.1%}", (p.get_x() + p.get_width() / 2., h + 0.01),
                        ha="center", va="bottom", fontsize=9, weight="bold")

    plt.legend(title="Dataset Split", labels=["Internal Test", "External Test"])
    plt.tight_layout()
    acc_chart_path = REPORTS_DIR / "comparison_accuracy.png"
    plt.savefig(acc_chart_path, dpi=200)
    plt.close()
    print(f"Saved: {acc_chart_path.name}")

    # 2. Macro vs Weighted F1-Score Chart (Test Set)
    test_df = df[df["Split"] == "test"].copy()
    melted_f1 = pd.melt(
        test_df,
        id_vars=["Model"],
        value_vars=["F1-Score (Macro)", "F1-Score (Weighted)"],
        var_name="F1_Metric",
        value_name="Score"
    )
    melted_f1["F1_Metric"] = melted_f1["F1_Metric"].replace({
        "F1-Score (Macro)": "Macro F1 (Unweighted Average)",
        "F1-Score (Weighted)": "Weighted F1 (Support-Weighted)"
    })

    plt.figure(figsize=(10, 5))
    ax2 = sns.barplot(
        data=melted_f1,
        x="Model",
        y="Score",
        hue="F1_Metric",
        palette={"Macro F1 (Unweighted Average)": "#9467bd", "Weighted F1 (Support-Weighted)": "#17becf"},
        edgecolor="black"
    )
    plt.title("Macro F1 vs. Weighted F1 Score Comparison (Test Set)", fontsize=13, weight="bold")
    plt.ylabel("F1 Score", fontsize=11)
    plt.xlabel("")
    plt.ylim(0, 0.55)
    plt.xticks(rotation=15, ha="right")

    for p in ax2.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0:
            ax2.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h + 0.01),
                         ha="center", va="bottom", fontsize=9, weight="bold")

    plt.legend(title="Metric")
    plt.tight_layout()
    f1_chart_path = REPORTS_DIR / "comparison_f1.png"
    plt.savefig(f1_chart_path, dpi=200)
    plt.close()
    print(f"Saved: {f1_chart_path.name}")

    # 3. Precision & Recall Comparison
    melted_pr = pd.melt(
        test_df,
        id_vars=["Model"],
        value_vars=["Precision (Macro)", "Recall (Macro)"],
        var_name="Metric",
        value_name="Score"
    )
    plt.figure(figsize=(10, 5))
    ax3 = sns.barplot(
        data=melted_pr,
        x="Model",
        y="Score",
        hue="Metric",
        palette={"Precision (Macro)": "#e377c2", "Recall (Macro)": "#bcbd22"},
        edgecolor="black"
    )
    plt.title("Macro Precision and Recall Comparison (Test Set)", fontsize=13, weight="bold")
    plt.ylabel("Score", fontsize=11)
    plt.xlabel("")
    plt.ylim(0, 0.55)
    plt.xticks(rotation=15, ha="right")

    for p in ax3.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0:
            ax3.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h + 0.01),
                         ha="center", va="bottom", fontsize=9, weight="bold")

    plt.legend(title="Metric")
    plt.tight_layout()
    pr_chart_path = REPORTS_DIR / "comparison_precision_recall.png"
    plt.savefig(pr_chart_path, dpi=200)
    plt.close()
    print(f"Saved: {pr_chart_path.name}")

    # 4. Computational Efficiency: Training Time vs Inference Latency
    fig, (ax_train, ax_inf) = plt.subplots(1, 2, figsize=(14, 5))

    # Training Time (log scale)
    models = test_df["Model"].tolist()
    train_times = test_df["Training Time (s)"].tolist()
    inf_latencies = test_df["Inference Latency (ms)"].tolist()

    bar_colors = ["#3274d9", "#56a64b", "#e02f44", "#f2994a"]
    b1 = ax_train.bar(models, train_times, color=bar_colors, edgecolor="black")
    ax_train.set_yscale("log")
    ax_train.set_title("Training Duration (Log Seconds)", fontsize=12, weight="bold")
    ax_train.set_ylabel("Training Time (seconds, log scale)", fontsize=10)
    ax_train.set_xticks(range(len(models)))
    ax_train.set_xticklabels(models, rotation=20, ha="right")

    for bar in b1:
        h = bar.get_height()
        ax_train.text(bar.get_x() + bar.get_width() / 2., h * 1.15, f"{h:.1f}s", ha="center", va="bottom", fontsize=9, weight="bold")

    # Inference Latency
    b2 = ax_inf.bar(models, inf_latencies, color=bar_colors, edgecolor="black")
    ax_inf.set_title("Per-Image Inference Latency (Milliseconds)", fontsize=12, weight="bold")
    ax_inf.set_ylabel("Latency (ms / image)", fontsize=10)
    ax_inf.set_xticks(range(len(models)))
    ax_inf.set_xticklabels(models, rotation=20, ha="right")

    for bar in b2:
        h = bar.get_height()
        ax_inf.text(bar.get_x() + bar.get_width() / 2., h + 1.5, f"{h:.2f}ms", ha="center", va="bottom", fontsize=9, weight="bold")

    plt.suptitle("Computational Efficiency & Resource Footprint Comparison", fontsize=14, weight="bold", y=1.02)
    plt.tight_layout()
    perf_chart_path = REPORTS_DIR / "comparison_speed_latency.png"
    plt.savefig(perf_chart_path, dpi=200)
    plt.close()
    print(f"Saved: {perf_chart_path.name}")

    # 5. Side-by-side 2x2 Montage of Confusion Matrices
    cm_files = [
        ("Support Vector Machine (SVM)", CM_DIR / "support_vector_machine_(svm)_test_confusion_matrix.png"),
        ("Random Forest", CM_DIR / "random_forest_test_confusion_matrix.png"),
        ("Custom CNN", CM_DIR / "convolutional_neural_network_(cnn)_test_confusion_matrix.png"),
        ("MobileNetV2", CM_DIR / "mobilenetv2_(transfer_learning)_test_confusion_matrix.png")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(20, 18))
    axes = axes.flatten()

    for idx, (title, img_path) in enumerate(cm_files):
        if img_path.exists():
            im = Image.open(img_path)
            axes[idx].imshow(im)
            axes[idx].set_title(f"{title} Confusion Matrix", fontsize=14, weight="bold")
        axes[idx].axis("off")

    plt.suptitle("AgriVision AI — Multi-Model Confusion Matrix Comparison (Test Split)", fontsize=16, weight="bold", y=0.98)
    plt.tight_layout()
    montage_cm_path = CM_DIR / "all_models_confusion_matrices.png"
    plt.savefig(montage_cm_path, dpi=200)
    plt.close()
    print(f"Saved: {montage_cm_path.name}")


def generate_academic_report():
    """Write a transparent status report from the saved metric rows."""
    csv_path = REPORTS_DIR / "model_comparison.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(csv_path)
    test_df = df[df["Split"] == "test"].copy()
    sample_counts = sorted(test_df["Samples Evaluated"].dropna().astype(int).unique().tolist())
    counts_display = ", ".join(str(value) for value in sample_counts) or "not recorded"
    test_rows = "\n".join(
        f"| {row['Model']} | {row['Samples Evaluated']} | {row['Accuracy']:.2%} | {row['F1-Score (Macro)']:.4f} |"
        for _, row in test_df.iterrows()
    ) or "| No saved test rows | — | — | — |"
    report = f"""# AgriVision AI — Evaluation Status

## Current status

These saved metrics are historical outputs, not a validated real-field benchmark. The dataset preparation script generates procedural demonstration images. They do not establish performance on real farm photographs.

Internal test rows currently use sample counts of **{counts_display}**. Since these counts differ, the models were not evaluated head-to-head on one common test set. The external sample generator also creates procedural images, so it is not an independent real-photo field test.

| Saved model row | Samples | Accuracy | Macro F1 |
|---|---:|---:|---:|
{test_rows}

The diagnosis page displays Random Forest scores after restricting and renormalizing them over the selected crop's classes. This is a crop-conditional model score, not a calibrated probability that the diagnosis is correct.

## Reproducible evaluation plan

1. Obtain real labeled leaf photos. Record dataset source, license, image conditions, and label-verification process.
2. Import them with `scripts/import_real_dataset.py`; keep a separate external set collected from different plants, fields, or conditions.
3. Train all models on identical train/validation/test splits and class mappings. Regenerate all metric files and plots from the same run.
4. Evaluate once on the untouched real external set. Report per-class precision, recall, F1, sample counts, and uncertainty.
5. Use validation data to calibrate scores and choose an abstain/review threshold. Report calibration error and Brier score on the untouched external set.
6. Validate severity estimates against expert-marked lesion masks. Describe weather output as environmental risk, not disease diagnosis.

## Confidence-score diagnostics

The training pipeline now records top-label expected calibration error (10 bins) and multiclass Brier score when class probabilities are available. These are evaluation diagnostics; they do not calibrate the model by themselves. Re-run training after importing the real dataset before interpreting these values.
"""
    report_path = REPORTS_DIR / "MODEL_EVALUATION_REPORT.md"
    report_path.write_text(report)
    print(f"Generated transparent evaluation report: {report_path.name}")
    return report


if __name__ == "__main__":
    generate_comparison_charts()
    generate_academic_report()

