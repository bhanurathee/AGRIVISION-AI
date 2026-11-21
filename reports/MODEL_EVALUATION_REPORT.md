# AgriVision AI — Evaluation Status

## Current status

The checked-in metrics and model artifacts are historical outputs from different runs. They are not a valid head-to-head evaluation and must not be presented as evidence of real farm performance.

- The saved internal-test rows in `model_comparison.csv` use 216 samples for Random Forest and SVM, and 144 for CNN and MobileNetV2.
- The external-test rows use 90 samples (5 per class). The checked-in data-preparation code generated procedural images for this set; it is not an independent real-field photo test.
- The procedural image generator is useful for interface demonstrations and pipeline smoke checks. It cannot establish how the classifier performs on photographs of actual leaves.
- The classifier's `predict_proba` output is displayed after restricting and renormalizing scores to the selected crop's classes. This is a **crop-conditional model score**, not a calibrated probability of correctness.

The app therefore describes benchmark values as historical, avoids claiming a best validated field model, and labels the disease-page score as a model score.

## How to produce a defensible benchmark

1. Obtain real labeled leaf photos and record their dataset source, license, collection conditions, and label-verification process.
2. Use `scripts/import_real_dataset.py` to validate image readability, deduplicate exact images, and create class-stratified train/validation/test splits. Keep a separate real-photo external set from different plants, fields, or collection conditions.
3. Train every model against the same splits and class mapping. Recompute all metrics and confusion matrices; do not combine metric files from separate runs.
4. Evaluate once on the untouched real external set. Report sample counts and per-class precision, recall, F1, and confidence intervals alongside accuracy.
5. Calibrate scores with validation data only (for example, temperature scaling for neural models or a held-out calibration method for classical models). Measure calibration on the external set and define an abstain/review threshold from validation results.
6. Compare severity estimates against expert-marked lesion masks. Describe weather output as environmental risk, not disease diagnosis.

## Reproducibility note

After a consistent real-image training run, regenerate `model_comparison.csv`, the metric JSON files, confusion matrices, and this report from that same run. Until then, do not quote the historical percentages as expected field accuracy.
