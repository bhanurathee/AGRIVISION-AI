"""
AgriVision AI - Custom Convolutional Neural Network (CNN) Training Pipeline
=============================================================================
Architecture: AgriVisionCNN
- 4 Convolutional Feature Extraction Blocks with Batch Normalization, ReLU activations,
  Max-Pooling, and progressive spatial Dropout to prevent overfitting.
- Adaptive Average Pooling for spatial dimension invariance.
- Fully-connected classification head with internal Regularization.
- Generates Training & Validation Loss/Accuracy progression curves.
- Evaluates on the disjoint Test Set and generates Confusion Matrix.
- Saves best-performing model checkpoint to models/cnn_model.pth.
"""

import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.dataset_loader import get_dataloaders
from ml.evaluation import evaluate_predictions


class AgriVisionCNN(nn.Module):
    """
    Custom 4-Block Deep Convolutional Neural Network designed for
    multi-class crop leaf disease classification.
    """

    def __init__(self, num_classes: int = 18):
        super().__init__()

        # Block 1: Low-level edge and color gradient extraction (3 -> 32)
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 224 -> 112
            nn.Dropout2d(p=0.15)
        )

        # Block 2: Texture and vein structure patterns (32 -> 64)
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 112 -> 56
            nn.Dropout2d(p=0.20)
        )

        # Block 3: Disease lesion spots and pustule shapes (64 -> 128)
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 56 -> 28
            nn.Dropout2d(p=0.25)
        )

        # Block 4: High-level semantic pathology representations (128 -> 256)
        # Target layer for Grad-CAM
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))  # Global Average Pooling -> (B, 256, 1, 1)
        )

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.40),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.classifier(x)
        return x


def plot_training_history(history: Dict, save_path: Path, model_title: str):
    """
    Plots academic 2x2 training diagnostics:
    - Training Accuracy vs Validation Accuracy
    - Training Loss vs Validation Loss
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss Curves
    ax1.plot(epochs, history["train_loss"], "o-", color="#1f77b4", label="Training Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "s--", color="#d62728", label="Validation Loss", linewidth=2)
    ax1.set_title(f"{model_title} — Loss Curves", fontsize=13, weight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(fontsize=10)

    # Accuracy Curves
    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "o-", color="#2ca02c", label="Training Accuracy", linewidth=2)
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "s--", color="#ff7f0e", label="Validation Accuracy", linewidth=2)
    ax2.set_title(f"{model_title} — Accuracy Progression", fontsize=13, weight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved training history curves to: {save_path.name}")


def train_cnn(
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    random_seed: int = 42
) -> Dict:
    """Trains and benchmarks the custom AgriVision CNN model."""
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print("AgriVision AI - Training Custom Convolutional Neural Network (CNN)")
    print(f"Target Device: {device} | Epochs: {epochs} | Batch Size: {batch_size}")
    print("=" * 65)

    # 1. Load DataLoaders
    train_loader, val_loader, test_loader, class_names, class_to_idx = get_dataloaders(
        batch_size=batch_size,
        num_workers=0
    )
    num_classes = len(class_names)
    print(f"Dataset: Train={len(train_loader.dataset)}, Val={len(val_loader.dataset)}, Test={len(test_loader.dataset)}")
    print(f"Number of Diagnostic Classes: {num_classes}")

    # 2. Instantiate Model, Loss Function, and Optimizer
    model = AgriVisionCNN(num_classes=num_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Parameters: {total_params:,} trainable parameters.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    # 3. Training Loop
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_model_state = None

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / "cnn_model.pth"

    start_train_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train

        # Validation Phase
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                running_val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)

        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = correct_val / total_val

        scheduler.step(epoch_val_loss)

        history["train_loss"].append(round(epoch_train_loss, 4))
        history["train_acc"].append(round(epoch_train_acc, 4))
        history["val_loss"].append(round(epoch_val_loss, 4))
        history["val_acc"].append(round(epoch_val_acc, 4))

        print(f"Epoch [{epoch:02d}/{epochs:02d}] "
              f"Train Loss: {epoch_train_loss:.4f} | Acc: {epoch_train_acc:.2%}  ||  "
              f"Val Loss: {epoch_val_loss:.4f} | Acc: {epoch_val_acc:.2%}")

        # Checkpoint Best Model
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_state = model.state_dict().copy()
            torch.save({
                "model_state_dict": best_model_state,
                "num_classes": num_classes,
                "class_names": class_names,
                "class_to_idx": class_to_idx,
                "epoch": epoch,
                "val_acc": epoch_val_acc,
                "val_loss": epoch_val_loss
            }, best_model_path)

    total_training_time = time.perf_counter() - start_train_time
    print(f"\nTraining completed in {total_training_time:.2f} seconds.")
    print(f"Best Validation Loss: {best_val_loss:.4f} saved to {best_model_path.name}")

    # 4. Save and Plot Training Curves
    reports_history_dir = PROJECT_ROOT / "reports" / "training_history"
    reports_history_dir.mkdir(parents=True, exist_ok=True)

    plot_training_history(
        history,
        reports_history_dir / "cnn_training_history.png",
        model_title="Custom CNN"
    )

    with open(reports_history_dir / "cnn_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # 5. Load Best Model and Benchmark on Disjoint Test Set
    print("\n--- Evaluating Best CNN Checkpoint on Test Set ---")
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true = []
    y_pred = []
    y_prob = []
    total_inf_time = 0.0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            inf_start = time.perf_counter()
            outputs = model(images)
            total_inf_time += (time.perf_counter() - inf_start)

            probabilities = torch.softmax(outputs, dim=1)
            _, preds = torch.max(probabilities, 1)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            y_prob.extend(probabilities.cpu().numpy().tolist())

    inf_latency_ms = (total_inf_time / len(y_true)) * 1000.0

    test_metrics = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=class_names,
        model_name="Convolutional Neural Network (CNN)",
        training_time_sec=total_training_time,
        inference_time_ms=inf_latency_ms,
        split_name="test"
    )

    print(f"CNN Test Accuracy:  {test_metrics['accuracy']:.2%}")
    print(f"CNN Test F1-Score:  {test_metrics['f1_macro']:.4f} (Macro) | {test_metrics['f1_weighted']:.4f} (Weighted)")
    print(f"Inference Latency:  {inf_latency_ms:.2f} ms / image")
    print("=" * 65)

    return test_metrics


if __name__ == "__main__":
    train_cnn()
