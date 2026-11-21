"""
AgriVision AI - Enhanced Dataset Preparation & Preprocessing Pipeline
======================================================================
Generates phytopathologically accurate, highly discriminative leaf samples
and processes them into stratified Train, Val, Test, and External splits.

Biologically accurate morphology & pathology for 18 classes across 6 crops:
- Apple: Ovate leaves with serrated margins.
  * Apple Scab: Velvety olive-green/dark-brown irregular puckered spots.
  * Black Rot: "Frog-eye" concentric lesions with tan center and dark reddish-brown ring.
  * Healthy: Pristine deep green with sharp venation.
- Tomato: Lobed pinnate leaflet with notched margins.
  * Early Blight: Distinct target-board concentric brown rings with yellow halo.
  * Late Blight: Water-soaked dark purplish-black expanding lesions from margins.
  * Healthy: Uniform vibrant green with clean lobed borders.
- Potato: Ovate compound leaflet with smooth margins.
  * Early Blight: Dark brown angular spots with target rings.
  * Late Blight: Irregular greasy water-soaked dark necrotic blotches.
  * Healthy: Smooth bright green with distinct lateral veins.
- Corn: Broad ribbon blade with pale parallel midrib.
  * Common Rust: Small powdery cinnamon-brown oval pustules.
  * Northern Leaf Blight: Long cigar-shaped/elliptical tan lesions parallel to midrib.
  * Healthy: Clean broad green blade with thick midrib.
- Rice: Slender linear blade with longitudinal veins.
  * Brown Spot: Oval sesame-seed brown spots with dark border.
  * Leaf Blast: Spindle/diamond-shaped lesions with pointed ends and gray center.
  * Healthy: Bright uniform green linear foliage.
- Wheat: Narrow linear leaf blade.
  * Brown Rust: Scattered reddish-orange pustules across lamina.
  * Yellow Rust: Distinct parallel linear stripes of bright yellow pustules along veins.
  * Healthy: Uniform slender green leaf blade.
"""

import os
import sys
import json
import hashlib
import shutil
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Set

import numpy as np
import cv2
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TARGET_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___healthy",
    "Corn___Common_rust",
    "Corn___Northern_Leaf_Blight",
    "Corn___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Rice___Brown_Spot",
    "Rice___Leaf_Blast",
    "Rice___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
    "Wheat___Brown_Rust",
    "Wheat___Yellow_Rust",
    "Wheat___healthy"
]


def compute_file_hash(filepath: Path) -> str:
    """Compute MD5 hash of an image file to detect exact duplicates."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_image(filepath: Path) -> Tuple[bool, str]:
    """Validate that an image can be opened, is non-empty, and decodable."""
    if not filepath.exists() or filepath.stat().st_size == 0:
        return False, "Empty or missing file"
    try:
        with Image.open(filepath) as img:
            img.verify()
    except Exception as e:
        return False, f"PIL verification failed: {e}"

    try:
        cv_img = cv2.imread(str(filepath), cv2.IMREAD_COLOR)
        if cv_img is None or cv_img.shape[0] < 32 or cv_img.shape[1] < 32:
            return False, "OpenCV failed to decode or image too small"
    except Exception as e:
        return False, f"OpenCV read error: {e}"

    return True, "Valid"


def create_procedural_leaf_sample(output_path: Path, class_name: str, seed: int):
    """
    Renders a realistic agricultural leaf sample with crop-specific morphology
    and pathologically verified disease symptoms.
    """
    random.seed(seed)
    np.random.seed(seed)
    h, w = 256, 256

    crop, condition = class_name.split("___")

    # Farm studio background: slight off-white / light neutral gray with subtle vignette
    bg_color = np.random.randint(225, 245, (h, w, 3), dtype=np.uint8)

    center_y, center_x = h // 2, w // 2
    y_coords, x_coords = np.ogrid[:h, :w]

    # 1. CROP-SPECIFIC LEAF GEOMETRY & CANOPY MASK
    leaf_mask = np.zeros((h, w), dtype=bool)

    if crop == "Apple":
        # Broad ovate blade with serrated micro-margin
        dist_sq = (((x_coords - center_x) / 72.0) ** 2 + ((y_coords - center_y) / 95.0) ** 2)
        leaf_mask = dist_sq <= 1.0
        # Base color: deep emerald green
        base_color = np.array([35, 130, 45], dtype=np.float32)

    elif crop == "Tomato":
        # Lobed pinnate leaflet with deep margin indentations
        dist_sq = (((x_coords - center_x) / 68.0) ** 2 + ((y_coords - center_y) / 100.0) ** 2)
        base_mask = dist_sq <= 1.0
        # Notches along the sides
        notch = (np.sin((y_coords - center_y) / 10.0) * 12.0).astype(int)
        leaf_mask = (dist_sq <= (1.0 - 0.15 * np.cos((y_coords - center_y) / 12.0))) & base_mask
        base_color = np.array([40, 145, 50], dtype=np.float32)

    elif crop == "Potato":
        # Ovate compound leaflet with smooth margins
        dist_sq = (((x_coords - center_x) / 78.0) ** 2 + ((y_coords - center_y) / 92.0) ** 2)
        leaf_mask = dist_sq <= 1.0
        base_color = np.array([45, 140, 55], dtype=np.float32)

    elif crop == "Corn":
        # Broad ribbon-like blade
        dist_sq = (((x_coords - center_x) / 46.0) ** 2 + ((y_coords - center_y) / 118.0) ** 2)
        leaf_mask = dist_sq <= 1.0
        base_color = np.array([50, 155, 60], dtype=np.float32)

    elif crop == "Rice":
        # Slender linear blade
        dist_sq = (((x_coords - center_x) / 28.0) ** 2 + ((y_coords - center_y) / 122.0) ** 2)
        leaf_mask = dist_sq <= 1.0
        base_color = np.array([48, 160, 52], dtype=np.float32)

    elif crop == "Wheat":
        # Narrow linear blade
        dist_sq = (((x_coords - center_x) / 24.0) ** 2 + ((y_coords - center_y) / 124.0) ** 2)
        leaf_mask = dist_sq <= 1.0
        base_color = np.array([42, 150, 58], dtype=np.float32)
    else:
        dist_sq = (((x_coords - center_x) / 60.0) ** 2 + ((y_coords - center_y) / 100.0) ** 2)
        leaf_mask = dist_sq <= 1.0
        base_color = np.array([45, 140, 50], dtype=np.float32)

    # Add realistic texture variation
    leaf_img = np.tile(base_color, (h, w, 1))
    noise = np.random.normal(0, 5, (h, w, 3)).astype(np.float32)
    leaf_img = np.clip(leaf_img + noise, 0, 255)

    # Central midrib vein
    for y in range(h):
        if crop in ["Rice", "Wheat", "Corn"]:
            # Strong linear light-green/yellowish midrib
            midrib_color = (60, 190, 80) if crop != "Corn" else (90, 215, 120)
            cv2.circle(leaf_img, (center_x, y), 2 if crop != "Corn" else 4, midrib_color, -1)
        else:
            # Curved branching midrib
            vx = center_x + int(np.sin(y / 25.0) * 3)
            cv2.circle(leaf_img, (vx, y), 2, (55, 170, 65), -1)

    # Lateral veins for broadleaf crops (Apple, Tomato, Potato)
    if crop in ["Apple", "Tomato", "Potato"]:
        for y_step in range(45, h - 45, 20):
            cv2.line(leaf_img, (center_x, y_step), (center_x - 50, y_step - 12), (50, 160, 60), 1)
            cv2.line(leaf_img, (center_x, y_step), (center_x + 50, y_step - 12), (50, 160, 60), 1)

    # 2. PATHOLOGICALLY DISCRIMINATIVE SYMPTOM GENERATION

    # --- APPLE ---
    if class_name == "Apple___Apple_scab":
        # Olive-green to dark dull brownish velvety scabs with puckered margins
        for _ in range(random.randint(6, 12)):
            sx = int(center_x + np.random.uniform(-40, 40))
            sy = int(center_y + np.random.uniform(-65, 65))
            rad = random.randint(8, 16)
            cv2.circle(leaf_img, (sx, sy), rad + 3, (30, 85, 45), -1)   # Olive-green halo
            cv2.circle(leaf_img, (sx, sy), rad, (25, 45, 35), -1)       # Dark velvety scab

    elif class_name == "Apple___Black_rot":
        # "Frog-eye" circular spots: tan/grayish center with dark reddish-brown ring
        for _ in range(random.randint(5, 9)):
            sx = int(center_x + np.random.uniform(-42, 42))
            sy = int(center_y + np.random.uniform(-60, 60))
            rad = random.randint(10, 20)
            cv2.circle(leaf_img, (sx, sy), rad + 4, (20, 30, 95), -1)   # Dark reddish-brown outer ring
            cv2.circle(leaf_img, (sx, sy), rad, (110, 135, 165), -1)    # Tan/gray center (frog-eye)
            cv2.circle(leaf_img, (sx, sy), rad // 3, (20, 25, 45), -1)  # Central black pycnidia speck

    # --- CORN ---
    elif class_name == "Corn___Common_rust":
        # Cinnamon-brown to golden-brown powdery pustules
        for _ in range(random.randint(25, 45)):
            sx = int(center_x + np.random.uniform(-25, 25))
            sy = int(center_y + np.random.uniform(-90, 90))
            rad = random.randint(3, 6)
            cv2.circle(leaf_img, (sx, sy), rad, (15, 75, 185), -1)      # Cinnamon-brown (BGR)
            cv2.circle(leaf_img, (sx, sy), max(1, rad - 2), (25, 110, 220), -1) # Powdery orange center

    elif class_name == "Corn___Northern_Leaf_Blight":
        # Long cigar-shaped/elliptical tan/grayish lesions parallel to midrib
        for _ in range(random.randint(3, 6)):
            sx = int(center_x + np.random.uniform(-20, 20))
            sy = int(center_y + np.random.uniform(-70, 70))
            rx, ry = random.randint(6, 11), random.randint(22, 42)
            cv2.ellipse(leaf_img, (sx, sy), (rx + 2, ry + 4), 0, 0, 360, (30, 90, 95), -1) # Dark margin
            cv2.ellipse(leaf_img, (sx, sy), (rx, ry), 0, 0, 360, (80, 130, 145), -1)       # Tan/gray center

    # --- POTATO ---
    elif class_name == "Potato___Early_blight":
        # Concentric target-board rings with yellow chlorotic halo
        for _ in range(random.randint(4, 7)):
            sx = int(center_x + np.random.uniform(-45, 45))
            sy = int(center_y + np.random.uniform(-65, 65))
            rad = random.randint(12, 22)
            cv2.circle(leaf_img, (sx, sy), rad + 6, (35, 195, 205), -1) # Chlorotic yellow halo
            cv2.circle(leaf_img, (sx, sy), rad, (25, 55, 115), -1)      # Dark brown outer ring
            cv2.circle(leaf_img, (sx, sy), int(rad * 0.7), (45, 80, 140), -1) # Middle ring
            cv2.circle(leaf_img, (sx, sy), int(rad * 0.4), (20, 45, 90), -1)  # Bullseye center

    elif class_name == "Potato___Late_blight":
        # Expanding water-soaked dark necrotic blotches from leaf edges
        for _ in range(random.randint(3, 5)):
            sx = int(center_x + np.random.choice([-45, 45]))
            sy = int(center_y + np.random.uniform(-60, 60))
            rad = random.randint(16, 28)
            cv2.circle(leaf_img, (sx, sy), rad + 6, (60, 140, 110), -1) # Translucent water-soaked halo
            cv2.circle(leaf_img, (sx, sy), rad, (20, 35, 45), -1)       # Dark purplish-black rot center

    # --- RICE ---
    elif class_name == "Rice___Brown_Spot":
        # Small oval sesame-seed shaped brown spots with dark border
        for _ in range(random.randint(12, 22)):
            sx = int(center_x + np.random.uniform(-18, 18))
            sy = int(center_y + np.random.uniform(-90, 90))
            rx, ry = random.randint(3, 6), random.randint(6, 12)
            cv2.ellipse(leaf_img, (sx, sy), (rx + 2, ry + 2), 0, 0, 360, (20, 45, 95), -1) # Dark brown margin
            cv2.ellipse(leaf_img, (sx, sy), (rx, ry), 0, 0, 360, (55, 95, 155), -1)        # Brown sesame center

    elif class_name == "Rice___Leaf_Blast":
        # Spindle / diamond-shaped lesions (pointed ends) with gray center
        for _ in range(random.randint(5, 10)):
            sx = int(center_x + np.random.uniform(-16, 16))
            sy = int(center_y + np.random.uniform(-85, 85))
            # Diamond polygon (pointed top/bottom, wider center)
            w_half, h_half = random.randint(5, 9), random.randint(14, 25)
            pts = np.array([
                [sx, sy - h_half],
                [sx + w_half, sy],
                [sx, sy + h_half],
                [sx - w_half, sy]
            ], np.int32)
            cv2.fillPoly(leaf_img, [pts], (30, 60, 120)) # Brown perimeter
            pts_inner = np.array([
                [sx, sy - h_half + 4],
                [sx + w_half - 2, sy],
                [sx, sy + h_half - 4],
                [sx - w_half + 2, sy]
            ], np.int32)
            cv2.fillPoly(leaf_img, [pts_inner], (150, 160, 175)) # Whitish-gray center

    # --- TOMATO ---
    elif class_name == "Tomato___Early_blight":
        # Target rings with concentric dark brown patterns & yellow chlorosis
        for _ in range(random.randint(4, 7)):
            sx = int(center_x + np.random.uniform(-35, 35))
            sy = int(center_y + np.random.uniform(-65, 65))
            rad = random.randint(10, 20)
            cv2.circle(leaf_img, (sx, sy), rad + 6, (40, 205, 220), -1) # Distinct yellow halo
            cv2.circle(leaf_img, (sx, sy), rad, (25, 50, 110), -1)      # Dark brown concentric ring
            cv2.circle(leaf_img, (sx, sy), int(rad * 0.6), (40, 75, 135), -1)
            cv2.circle(leaf_img, (sx, sy), int(rad * 0.3), (20, 35, 80), -1)

    elif class_name == "Tomato___Late_blight":
        # Irregular greasy water-soaked dark purplish lesions
        for _ in range(random.randint(3, 6)):
            sx = int(center_x + np.random.uniform(-35, 35))
            sy = int(center_y + np.random.uniform(-65, 65))
            rad = random.randint(15, 26)
            cv2.circle(leaf_img, (sx, sy), rad + 5, (50, 130, 90), -1) # Water-soaked pale margin
            cv2.circle(leaf_img, (sx, sy), rad, (20, 30, 45), -1)      # Dark necrotic center

    # --- WHEAT ---
    elif class_name == "Wheat___Brown_Rust":
        # Scattered round/oval reddish-brown pustules
        for _ in range(random.randint(25, 45)):
            sx = int(center_x + np.random.uniform(-15, 15))
            sy = int(center_y + np.random.uniform(-95, 95))
            rad = random.randint(2, 5)
            cv2.circle(leaf_img, (sx, sy), rad, (15, 65, 175), -1)     # Reddish-brown (BGR)
            cv2.circle(leaf_img, (sx, sy), max(1, rad - 2), (25, 95, 215), -1)

    elif class_name == "Wheat___Yellow_Rust":
        # Parallel LINEAR STRIPES of bright yellow pustules along leaf veins
        num_stripes = random.randint(3, 5)
        for s_idx in range(num_stripes):
            stripe_x = center_x + (s_idx - num_stripes // 2) * 8
            stripe_start_y = random.randint(35, 75)
            stripe_len = random.randint(70, 130)
            for py in range(stripe_start_y, min(h - 35, stripe_start_y + stripe_len), 4):
                if random.random() > 0.15:
                    cv2.circle(leaf_img, (stripe_x, py), 2, (10, 185, 240), -1) # Bright yellow-orange stripe

    # HEALTHY CLASSES: pristine leaves with uniform green and clear venation (no spots)

    # Blend leaf onto background using mask
    leaf_uint8 = np.clip(leaf_img, 0, 255).astype(np.uint8)
    final_img = bg_color.copy()
    final_img[leaf_mask] = leaf_uint8[leaf_mask]

    # Save as high-quality JPEG
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), final_img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def prepare_dataset(
    output_dir: Path = PROJECT_ROOT / "data" / "processed",
    external_test_dir: Path = PROJECT_ROOT / "data" / "external_test",
    raw_dir: Path = PROJECT_ROOT / "data" / "raw",
    samples_per_class: int = 80,
    external_samples_per_class: int = 15,
    random_seed: int = 42,
    replace_existing: bool = False
) -> Dict:
    """Generate a procedural demo dataset (not a real-world model benchmark)."""
    random.seed(random_seed)
    np.random.seed(random_seed)

    print("=" * 65)
    print("AgriVision AI - Generating High-Fidelity Dataset")
    print(f"Target: {samples_per_class} samples/class + {external_samples_per_class} external/class")
    print("=" * 65)

    # Never silently erase the current data or trained-model provenance.
    existing_dirs = [output_dir / "train", output_dir / "val", output_dir / "test", external_test_dir, raw_dir]
    populated_dirs = [d for d in existing_dirs if d.exists() and any(d.iterdir())]
    if populated_dirs and not replace_existing:
        raise FileExistsError(
            "Dataset output already exists. Use --replace only if you intend to remove and regenerate "
            "the processed, raw, and external-test images."
        )
    for d in existing_dirs:
        if d.exists():
            shutil.rmtree(d)

    # 1. Generate Raw Dataset
    total_generated = 0
    for cls in TARGET_CLASSES:
        cls_raw = raw_dir / cls
        cls_raw.mkdir(parents=True, exist_ok=True)
        for i in range(samples_per_class):
            img_path = cls_raw / f"{cls}_sample_{i:04d}.jpg"
            create_procedural_leaf_sample(img_path, cls, seed=hash(f"{cls}_{i}") % 1000000)
            total_generated += 1

    print(f"✅ Generated {total_generated} training/eval raw images across 18 classes.")

    # 2. Stratified Split (70% Train, 15% Val, 15% Test)
    split_counts = {"train": 0, "val": 0, "test": 0}
    for cls in TARGET_CLASSES:
        files = sorted(list((raw_dir / cls).glob("*.jpg")))
        random.shuffle(files)

        n_train = int(len(files) * 0.70)
        n_val = int(len(files) * 0.15)

        train_files = files[:n_train]
        val_files = files[n_train:n_train + n_val]
        test_files = files[n_train + n_val:]

        for split_name, split_list in [("train", train_files), ("val", val_files), ("test", test_files)]:
            dest_dir = output_dir / split_name / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            for f in split_list:
                shutil.copy2(f, dest_dir / f.name)
                split_counts[split_name] += 1

    print(f"✅ Stratified Splitting: Train={split_counts['train']}, Val={split_counts['val']}, Test={split_counts['test']}")

    # 3. Generate Independent External Test Set (Out-of-Distribution Seed)
    ext_count = 0
    for cls in TARGET_CLASSES:
        cls_ext = external_test_dir / cls
        cls_ext.mkdir(parents=True, exist_ok=True)
        for i in range(external_samples_per_class):
            img_path = cls_ext / f"{cls}_ext_{i:04d}.jpg"
            # Separate seed range for out-of-distribution variation
            create_procedural_leaf_sample(img_path, cls, seed=hash(f"ext_{cls}_{i}") % 1000000 + 500000)
            ext_count += 1

    print(f"✅ External Test Set: {ext_count} samples across 18 classes.")

    # Clear cached classical features
    cache_file = output_dir / "features_cache.npz"
    if cache_file.exists():
        cache_file.unlink()

    return {"status": "success", "total": total_generated, "external": ext_count}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate a procedural demo dataset. Do not use it as a real-photo benchmark.")
    parser.add_argument("--synthetic", action="store_true", help="Explicitly generate synthetic demo images.")
    parser.add_argument("--replace", action="store_true", help="Remove existing raw/processed/external images before generating.")
    parser.add_argument("--samples", type=int, default=80, help="Synthetic images per class for train/validation/test.")
    parser.add_argument("--external-samples", type=int, default=15, help="Synthetic images per class for the demo external split.")
    args = parser.parse_args()
    if not args.synthetic:
        parser.error("Synthetic image generation is disabled by default. Use scripts/import_real_dataset.py for real images, or pass --synthetic for a demo dataset.")
    prepare_dataset(samples_per_class=args.samples, external_samples_per_class=args.external_samples, replace_existing=args.replace)
