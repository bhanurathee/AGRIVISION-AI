"""
AgriVision AI - Dataset Loader and PyTorch DataLoaders
======================================================
Provides dataloaders for deep learning models (CNN & MobileNetV2)
and feature extraction loaders for classical ML models (SVM & Random Forest).
Includes caching for classical ML feature matrices.
"""

from pathlib import Path
from typing import Tuple, List, Dict, Optional
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from ml.preprocessing import (
    get_train_transforms,
    get_eval_transforms,
    extract_classical_features
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_dataloaders(
    data_dir: Path = PROJECT_ROOT / "data" / "processed",
    batch_size: int = 16,
    num_workers: int = 0,
    image_size: int = 224
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], Dict[str, int]]:
    """
    Creates PyTorch DataLoaders for train, val, and test splits.
    Ensures data augmentation is applied strictly to training,
    while validation and test are evaluated deterministically.
    """
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not (train_dir.exists() and val_dir.exists() and test_dir.exists()):
        raise FileNotFoundError(
            f"Dataset directories not found under {data_dir}. Run scripts/prepare_dataset.py first!"
        )

    # Transforms
    train_transform = get_train_transforms(image_size=image_size)
    eval_transform = get_eval_transforms(image_size=image_size)

    # ImageFolder datasets
    train_dataset = ImageFolder(root=str(train_dir), transform=train_transform)
    val_dataset = ImageFolder(root=str(val_dir), transform=eval_transform)
    test_dataset = ImageFolder(root=str(test_dir), transform=eval_transform)

    class_names = train_dataset.classes
    class_to_idx = train_dataset.class_to_idx

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader, class_names, class_to_idx


def load_classical_dataset(
    data_dir: Path = PROJECT_ROOT / "data" / "processed",
    cache_path: Optional[Path] = PROJECT_ROOT / "data" / "processed" / "features_cache.npz",
    force_reload: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Loads and extracts Color Histogram + HOG feature vectors for SVM and Random Forest.
    Caches the resulting feature arrays to disk for fast repeated experiments.

    Returns:
        (X_train, y_train, X_val, y_val, X_test, y_test, class_names)
    """
    if cache_path and cache_path.exists() and not force_reload:
        print(f"Loading cached classical ML features from {cache_path}...")
        data = np.load(cache_path, allow_pickle=True)
        return (
            data["X_train"],
            data["y_train"],
            data["X_val"],
            data["y_val"],
            data["X_test"],
            data["y_test"],
            data["class_names"].tolist()
        )

    print("Extracting Color Histogram + HOG features for classical ML models...")
    splits = ["train", "val", "test"]
    split_features: Dict[str, Tuple[List[np.ndarray], List[int]]] = {s: ([], []) for s in splits}

    # Discover classes
    train_dir = data_dir / "train"
    class_dirs = sorted([d for d in train_dir.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    for split in splits:
        split_dir = data_dir / split
        image_files = []
        for cls in class_names:
            cls_folder = split_dir / cls
            if cls_folder.exists():
                for f in cls_folder.glob("*.jpg"):
                    image_files.append((f, class_to_idx[cls]))

        print(f"Extracting features for '{split}' split ({len(image_files)} images)...")
        for img_path, label in tqdm(image_files, desc=f"Features ({split})"):
            feats = extract_classical_features(img_path)
            split_features[split][0].append(feats)
            split_features[split][1].append(label)

    X_train = np.array(split_features["train"][0], dtype=np.float32)
    y_train = np.array(split_features["train"][1], dtype=np.int64)
    X_val = np.array(split_features["val"][0], dtype=np.float32)
    y_val = np.array(split_features["val"][1], dtype=np.int64)
    X_test = np.array(split_features["test"][0], dtype=np.float32)
    y_test = np.array(split_features["test"][1], dtype=np.int64)

    # Save cache
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            class_names=np.array(class_names)
        )
        print(f"Saved feature cache to {cache_path} ({cache_path.stat().st_size / 1024:.1f} KB).")

    return X_train, y_train, X_val, y_val, X_test, y_test, class_names
