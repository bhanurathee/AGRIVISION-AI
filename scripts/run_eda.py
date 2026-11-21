"""
AgriVision AI - Exploratory Data Analysis (EDA) Module
======================================================
Performs comprehensive academic exploratory data analysis on the
processed crop disease dataset:
1. Class distribution & balance analysis
2. Crop-wise distribution
3. Image dimensions, channels, and integrity validation
4. RGB color space channel distributions (Healthy vs. Diseased)
5. Visual representative sample grid generation
6. Exports publication-quality figures and JSON summary report
"""

import sys
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_dataset import TARGET_CLASSES, CROP_MAPPING


def run_eda(
    data_dir: Path = PROJECT_ROOT / "data" / "processed",
    output_dir: Path = PROJECT_ROOT / "reports" / "eda"
) -> Dict:
    """Executes end-to-end Exploratory Data Analysis and saves plots and metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font="sans-serif")

    print("=" * 60)
    print("AgriVision AI - Running Exploratory Data Analysis (EDA)")
    print(f"Dataset root: {data_dir}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)

    # 1. Collect image metadata
    records = []
    splits = ["train", "val", "test"]

    for split in splits:
        split_path = data_dir / split
        for cls_dir in sorted(split_path.iterdir()):
            if not cls_dir.is_dir():
                continue
            cls_name = cls_dir.name
            crop, condition = cls_name.split("___")
            is_healthy = "healthy" in condition.lower()

            for img_path in cls_dir.glob("*.jpg"):
                with Image.open(img_path) as im:
                    w, h = im.size
                    channels = len(im.getbands())

                # Read numpy array for color stats
                np_img = np.array(Image.open(img_path).convert("RGB"))
                mean_r = float(np.mean(np_img[:, :, 0]))
                mean_g = float(np.mean(np_img[:, :, 1]))
                mean_b = float(np.mean(np_img[:, :, 2]))

                records.append({
                    "split": split,
                    "crop": crop,
                    "class": cls_name,
                    "condition": condition,
                    "is_healthy": is_healthy,
                    "width": w,
                    "height": h,
                    "channels": channels,
                    "mean_r": mean_r,
                    "mean_g": mean_g,
                    "mean_b": mean_b,
                    "path": str(img_path)
                })

    df = pd.DataFrame(records)
    print(f"Analyzed {len(df)} total images across {df['class'].nunique()} classes.")

    # 2. Plot Class Distribution
    plt.figure(figsize=(14, 7))
    class_counts = df[df["split"] == "train"]["class"].value_counts().sort_index()
    palette = sns.color_palette("viridis", len(class_counts))
    ax = sns.barplot(x=class_counts.values, y=class_counts.index, hue=class_counts.index, palette=palette, legend=False)
    plt.title("Training Set Class Distribution (AgriVision AI)", fontsize=14, weight="bold", pad=12)
    plt.xlabel("Sample Count", fontsize=12)
    plt.ylabel("Crop Disease Category", fontsize=12)
    plt.tight_layout()
    class_dist_plot = output_dir / "class_distribution.png"
    plt.savefig(class_dist_plot, dpi=200)
    plt.close()
    print(f"Saved: {class_dist_plot.name}")

    # 3. Plot Crop-wise Distribution
    plt.figure(figsize=(9, 5))
    crop_counts = df.groupby(["crop", "split"]).size().unstack(fill_value=0)
    crop_counts.plot(kind="bar", stacked=True, colormap="summer", figsize=(10, 5), edgecolor="black")
    plt.title("Sample Distribution by Crop Species and Dataset Split", fontsize=13, weight="bold")
    plt.xlabel("Crop Species", fontsize=11)
    plt.ylabel("Number of Leaf Images", fontsize=11)
    plt.xticks(rotation=0)
    plt.legend(title="Split")
    plt.tight_layout()
    crop_dist_plot = output_dir / "crop_distribution.png"
    plt.savefig(crop_dist_plot, dpi=200)
    plt.close()
    print(f"Saved: {crop_dist_plot.name}")

    # 4. Color Channel Statistics (Healthy vs Diseased)
    plt.figure(figsize=(10, 5))
    df_train = df[df["split"] == "train"]
    color_df = df_train.groupby("is_healthy")[["mean_r", "mean_g", "mean_b"]].mean().reset_index()
    color_df["Health_Status"] = color_df["is_healthy"].map({True: "Healthy", False: "Diseased"})
    
    melted_color = pd.melt(
        color_df,
        id_vars=["Health_Status"],
        value_vars=["mean_r", "mean_g", "mean_b"],
        var_name="Color_Channel",
        value_name="Mean_Pixel_Intensity"
    )
    melted_color["Color_Channel"] = melted_color["Color_Channel"].map({
        "mean_r": "Red Channel",
        "mean_g": "Green Channel",
        "mean_b": "Blue Channel"
    })

    sns.barplot(
        data=melted_color,
        x="Color_Channel",
        y="Mean_Pixel_Intensity",
        hue="Health_Status",
        palette={"Healthy": "#2ca02c", "Diseased": "#d62728"}
    )
    plt.title("Mean Color Channel Intensity: Healthy vs. Diseased Foliage", fontsize=13, weight="bold")
    plt.ylabel("Average Intensity (0-255)", fontsize=11)
    plt.xlabel("")
    plt.ylim(0, 255)
    plt.tight_layout()
    color_stat_plot = output_dir / "channel_statistics.png"
    plt.savefig(color_stat_plot, dpi=200)
    plt.close()
    print(f"Saved: {color_stat_plot.name}")

    # 5. Visual Sample Montage across all 18 classes
    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    axes = axes.flatten()

    for idx, cls in enumerate(TARGET_CLASSES):
        cls_samples = df[df["class"] == cls]
        if not cls_samples.empty:
            sample_row = cls_samples.iloc[0]
            img = Image.open(sample_row["path"]).convert("RGB")
            axes[idx].imshow(img)
            title = cls.replace("___", "\n").replace("_", " ")
            axes[idx].set_title(title, fontsize=8, weight="bold")
        axes[idx].axis("off")

    plt.suptitle("AgriVision AI - Standardized 224x224 Dataset Leaf Samples", fontsize=15, weight="bold", y=0.98)
    plt.tight_layout()
    montage_plot = output_dir / "sample_montage.png"
    plt.savefig(montage_plot, dpi=200)
    plt.close()
    print(f"Saved: {montage_plot.name}")

    # 6. Export EDA summary JSON
    summary_stats = {
        "total_images": int(len(df)),
        "classes_count": int(df["class"].nunique()),
        "crops_count": int(df["crop"].nunique()),
        "splits": {s: int(c) for s, c in df["split"].value_counts().items()},
        "crops": {c: int(cnt) for c, cnt in df["crop"].value_counts().items()},
        "healthy_count": int(df["is_healthy"].sum()),
        "diseased_count": int((~df["is_healthy"]).sum()),
        "image_dimension_mode": f"{int(df['width'].mode()[0])}x{int(df['height'].mode()[0])}",
        "mean_color_healthy": {
            "R": float(df[df['is_healthy']]['mean_r'].mean()),
            "G": float(df[df['is_healthy']]['mean_g'].mean()),
            "B": float(df[df['is_healthy']]['mean_b'].mean())
        },
        "mean_color_diseased": {
            "R": float(df[~df['is_healthy']]['mean_r'].mean()),
            "G": float(df[~df['is_healthy']]['mean_g'].mean()),
            "B": float(df[~df['is_healthy']]['mean_b'].mean())
        }
    }

    eda_json_path = output_dir / "eda_summary.json"
    with open(eda_json_path, "w") as f:
        json.dump(summary_stats, f, indent=2)

    print(f"EDA Summary saved to: {eda_json_path}")
    print("=" * 60)
    return summary_stats


if __name__ == "__main__":
    run_eda()

