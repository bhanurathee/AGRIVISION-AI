"""Import real class-folder leaf photos into a leakage-checked dataset split.

Expected input layout::

    source/Apple___Apple_scab/*.jpg
    source/Apple___Black_rot/*.jpg
    ...

Optional independent images can be supplied in the same layout using
``--external-source``. Each class folder must use one of the project's exact
18 class names. This utility does not download data or infer labels.
"""

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___healthy",
    "Corn___Common_rust", "Corn___Northern_Leaf_Blight", "Corn___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Rice___Brown_Spot", "Rice___Leaf_Blast", "Rice___healthy",
    "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy",
    "Wheat___Brown_Rust", "Wheat___Yellow_Rust", "Wheat___healthy",
]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def discover(source: Path) -> dict[str, list[Path]]:
    if not source.is_dir():
        raise FileNotFoundError(f"Image folder not found: {source}")
    found = {}
    unknown = sorted(p.name for p in source.iterdir() if p.is_dir() and p.name not in CLASSES)
    if unknown:
        raise ValueError("Unknown class folder(s); expected exact project class names: " + ", ".join(unknown))
    for class_name in CLASSES:
        class_dir = source / class_name
        found[class_name] = sorted(
            p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS
        ) if class_dir.is_dir() else []
    missing = [name for name, paths in found.items() if not paths]
    if missing:
        raise ValueError("No images found for class(es): " + ", ".join(missing))
    return found


def valid_images(files: dict[str, list[Path]], minimum_per_class: int = 5) -> dict[str, list[Path]]:
    usable = {}
    for class_name, paths in files.items():
        usable[class_name] = []
        seen = set()
        for path in paths:
            try:
                file_hash = digest(path)
                if file_hash in seen:
                    continue
                with Image.open(path) as image:
                    image.verify()
                seen.add(file_hash)
                usable[class_name].append(path)
            except Exception as exc:
                print(f"Skipping unreadable image {path.name}: {exc}")
        if len(usable[class_name]) < minimum_per_class:
            raise ValueError(f"{class_name} has {len(usable[class_name])} usable unique photos; at least {minimum_per_class} are required.")
    return usable


def copy_split(files: dict[str, list[Path]], output: Path, seed: int) -> dict:
    rng = random.Random(seed)
    counts = Counter()
    hashes_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for class_name, paths in files.items():
        paths = paths.copy()
        rng.shuffle(paths)
        n = len(paths)
        n_test = max(1, round(n * 0.15))
        n_val = max(1, round(n * 0.15))
        if n_test + n_val >= n:
            n_test, n_val = 1, 1
        groups = {
            "train": paths[: n - n_val - n_test],
            "val": paths[n - n_val - n_test : n - n_test],
            "test": paths[n - n_test :],
        }
        for split, group in groups.items():
            for source_path in group:
                image_hash = digest(source_path)
                hashes_by_split[split].add(image_hash)
                target_dir = output / split / class_name
                target_dir.mkdir(parents=True, exist_ok=True)
                safe_name = f"{image_hash[:12]}_{source_path.name}"
                shutil.copy2(source_path, target_dir / safe_name)
                counts[f"{split}:{class_name}"] += 1
    if (hashes_by_split["train"] & hashes_by_split["val"]
            or hashes_by_split["train"] & hashes_by_split["test"]
            or hashes_by_split["val"] & hashes_by_split["test"]):
        raise RuntimeError("Exact duplicate image leakage detected across splits.")
    return {
        split: sum(value for key, value in counts.items() if key.startswith(split + ":"))
        for split in ("train", "val", "test")
    }


def copy_external(source: Path, output: Path, train_hashes: set[str]) -> int:
    external = valid_images(discover(source), minimum_per_class=1)
    count = 0
    for class_name, paths in external.items():
        for path in paths:
            if digest(path) in train_hashes:
                raise ValueError(f"External image duplicates a training/validation/test photo: {path.name}")
            target = output / class_name
            target.mkdir(parents=True, exist_ok=True)
            safe_name = f"{digest(path)[:12]}_{path.name}"
            shutil.copy2(path, target / safe_name)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real, labeled leaf photos for model training.")
    parser.add_argument("--source", type=Path, required=True, help="Root folder containing the 18 labeled class folders.")
    parser.add_argument("--external-source", type=Path, help="Optional separate real-photo dataset for independent evaluation.")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--external-dir", type=Path, default=ROOT / "data" / "external_test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replace", action="store_true", help="Replace existing train/val/test and external image folders.")
    args = parser.parse_args()

    destinations = [args.processed_dir / name for name in ("train", "val", "test")] + [args.external_dir]
    occupied = [path for path in destinations if path.exists() and any(path.iterdir())]
    if occupied and not args.replace:
        parser.error("Output data already exists. Pass --replace only if you intend to replace it.")
    if args.replace:
        for path in destinations:
            if path.exists():
                shutil.rmtree(path)

    files = valid_images(discover(args.source))
    split_counts = copy_split(files, args.processed_dir, args.seed)
    all_split_hashes = {
        digest(path)
        for split in ("train", "val", "test")
        for path in (args.processed_dir / split).rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    }
    external_count = copy_external(args.external_source, args.external_dir, all_split_hashes) if args.external_source else 0

    metadata = {
        "dataset_type": "real_labeled_images",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "class_names": CLASSES,
        "split_counts": split_counts,
        "external_test_images": external_count,
        "external_source_provided": args.external_source is not None,
        "split_seed": args.seed,
        "split_policy": "stratified per-class random split; exact SHA-256 duplicate check",
        "source": "user-provided local folders; verify source dataset license and provenance separately",
    }
    summary_path = args.processed_dir / "dataset_import_summary.json"
    summary_path.write_text(json.dumps(metadata, indent=2) + "\n")
    feature_cache = args.processed_dir / "features_cache.npz"
    if feature_cache.exists():
        feature_cache.unlink()
    print(json.dumps(metadata, indent=2))
    print(f"Saved import summary: {summary_path}")


if __name__ == "__main__":
    main()
