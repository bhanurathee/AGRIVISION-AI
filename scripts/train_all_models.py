"""
AgriVision AI - Train All Models Automation Script
==================================================
Runs end-to-end training and evaluation for all 4 model paradigms:
1. Support Vector Machine (SVM)
2. Random Forest Classifier
3. Custom Convolutional Neural Network (CNN)
4. MobileNetV2 (Transfer Learning & Fine-Tuning)

Produces the full comparative benchmark table in reports/model_comparison.csv
and saves confusion matrix heatmaps to reports/confusion_matrices/.
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.train_svm import train_svm
from ml.train_random_forest import train_random_forest
from ml.train_cnn import train_cnn
from ml.train_mobilenet import train_mobilenet


def run_full_training_pipeline(skip_classical: bool = False, skip_deep: bool = False):
    """Executes training sequence across all models."""
    print("=" * 70)
    print("AgriVision AI - Executing Full Model Suite Training & Benchmarking")
    print("=" * 70)

    if not skip_classical:
        print("\n[1/4] Training Support Vector Machine (SVM)...")
        train_svm()

        print("\n[2/4] Training Random Forest Classifier...")
        train_random_forest()

    if not skip_deep:
        print("\n[3/4] Training Custom Convolutional Neural Network (CNN)...")
        train_cnn(epochs=12, batch_size=16)

        print("\n[4/4] Training MobileNetV2 (Transfer Learning & Fine-Tuning)...")
        train_mobilenet(stage1_epochs=5, stage2_epochs=5, batch_size=16)

    print("\n" + "=" * 70)
    print("All models successfully trained and evaluated!")
    print(f"Benchmark results recorded in: {PROJECT_ROOT / 'reports' / 'model_comparison.csv'}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgriVision AI Full Training Suite")
    parser.add_argument("--skip-classical", action="store_true", help="Skip SVM and Random Forest")
    parser.add_argument("--skip-deep", action="store_true", help="Skip CNN and MobileNetV2")
    args = parser.parse_args()

    run_full_training_pipeline(skip_classical=args.skip_classical, skip_deep=args.skip_deep)

