"""
AgriVision AI - MobileNetV2 Transfer Learning & Fine-Tuning Pipeline
====================================================================
Architecture: MobileNetV2 (ImageNet Pre-trained)
Two-Stage Training Strategy:
- Stage 1 (Transfer Learning): Frozen backbone, training custom agricultural
  classification head (Linear 1280 -> 256 -> BatchNorm -> ReLU -> Linear 18).
- Stage 2 (Fine-Tuning): Unfreezing top inverted residual bottleneck blocks (14-18)
  with a reduced learning rate (1e-4) for domain-specific visual adaptation.
- Tracks Loss & Accuracy progression curves.
- Evaluates on the disjoint Test Set and exports Confusion Matrix.
- Saves best-performing model checkpoint to models/mobilenet_v2_model.pth.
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
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.dataset_loader import get_dataloaders
from ml.evaluation import evaluate_predictions
from ml.train_cnn import plot_training_history


def build_mobilenet_model(num_classes: int = 18, freeze_backbone: bool = True) -> nn.Module:
    """
    Constructs MobileNetV2 with pre-trained ImageNet weights and
    a custom agricultural disease classification head.
    """
    weights = MobileNet_V2_Weights.DEFAULT
    model = mobilenet_v2(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    # Replace ImageNet 1000-class head with AgriVision custom head
    in_features = model.last_channel  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.4),
        nn.Linear(256, num_classes)
    )

    return model


def train_mobilenet(
    stage1_epochs: int = 5,
    stage2_epochs: int = 5,
    batch_size: int = 16,
    lr_head: float = 0.001,
    lr_finetune: float = 0.0001,
    random_seed: int = 42
) -> Dict:
    """Executes Two-Stage Transfer Learning and Fine-Tuning."""
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print("AgriVision AI - MobileNetV2 Transfer Learning Pipeline")
    print(f"Device: {device} | Stage 1: {stage1_epochs} epochs | Stage 2: {stage2_epochs} epochs")
    print("=" * 65)

    # 1. Load DataLoaders
    train_loader, val_loader, test_loader, class_names, class_to_idx = get_dataloaders(
        batch_size=batch_size,
        num_workers=0
    )
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names[:3]} ... {class_names[-2:]}")

    # 2. Build Model & Stage 1 Initialization
    model = build_mobilenet_model(num_classes=num_classes, freeze_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_head,
        weight_decay=1e-4
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_model_state = None

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / "mobilenet_v2_model.pth"

    start_train_time = time.perf_counter()

    # --- STAGE 1: Train Custom Classification Head ---
    print("\n>>> Stage 1: Training Custom Classification Head (Frozen Features)...")
    for epoch in range(1, stage1_epochs + 1):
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

        # Validation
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

        history["train_loss"].append(round(epoch_train_loss, 4))
        history["train_acc"].append(round(epoch_train_acc, 4))
        history["val_loss"].append(round(epoch_val_loss, 4))
        history["val_acc"].append(round(epoch_val_acc, 4))

        print(f"Stage 1 - Epoch [{epoch:02d}/{stage1_epochs:02d}] "
              f"Train Loss: {epoch_train_loss:.4f} | Acc: {epoch_train_acc:.2%}  ||  "
              f"Val Loss: {epoch_val_loss:.4f} | Acc: {epoch_val_acc:.2%}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_state = model.state_dict().copy()

    # --- STAGE 2: Fine-Tuning Top Feature Layers ---
    print("\n>>> Stage 2: Fine-Tuning Top Residual Bottlenecks (Layers 14-18)...")
    # Unfreeze top feature layers
    for i, layer in enumerate(model.features):
        if i >= 14:
            for param in layer.parameters():
                param.requires_grad = True

    # Re-initialize optimizer with lower learning rate for gentle fine-tuning
    optimizer = optim.Adam([
        {"params": [p for i, layer in enumerate(model.features) if i >= 14 for p in layer.parameters()], "lr": lr_finetune},
        {"params": model.classifier.parameters(), "lr": lr_head * 0.5}
    ], weight_decay=1e-4)

    for epoch in range(1, stage2_epochs + 1):
        current_overall_epoch = stage1_epochs + epoch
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

        # Validation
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

        history["train_loss"].append(round(epoch_train_loss, 4))
        history["train_acc"].append(round(epoch_train_acc, 4))
        history["val_loss"].append(round(epoch_val_loss, 4))
        history["val_acc"].append(round(epoch_val_acc, 4))

        print(f"Stage 2 - Epoch [{epoch:02d}/{stage2_epochs:02d}] "
              f"Train Loss: {epoch_train_loss:.4f} | Acc: {epoch_train_acc:.2%}  ||  "
              f"Val Loss: {epoch_val_loss:.4f} | Acc: {epoch_val_acc:.2%}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_state = model.state_dict().copy()
            torch.save({
                "model_state_dict": best_model_state,
                "num_classes": num_classes,
                "class_names": class_names,
                "class_to_idx": class_to_idx,
                "val_acc": epoch_val_acc,
                "val_loss": epoch_val_loss
            }, best_model_path)

    total_training_time = time.perf_counter() - start_train_time
    print(f"\nMobileNetV2 Training completed in {total_training_time:.2f} seconds.")
    print(f"Best Validation Loss: {best_val_loss:.4f} saved to {best_model_path.name}")

    # 3. Save and Plot Training Curves
    reports_history_dir = PROJECT_ROOT / "reports" / "training_history"
    reports_history_dir.mkdir(parents=True, exist_ok=True)

    plot_training_history(
        history,
        reports_history_dir / "mobilenet_v2_training_history.png",
        model_title="MobileNetV2 (Transfer Learning)"
    )

    with open(reports_history_dir / "mobilenet_v2_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # 4. Load Best Model and Benchmark on Disjoint Test Set
    print("\n--- Evaluating Best MobileNetV2 Checkpoint on Test Set ---")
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
        model_name="MobileNetV2 (Transfer Learning)",
        training_time_sec=total_training_time,
        inference_time_ms=inf_latency_ms,
        split_name="test"
    )

    print(f"MobileNetV2 Test Accuracy:  {test_metrics['accuracy']:.2%}")
    print(f"MobileNetV2 Test F1-Score:  {test_metrics['f1_macro']:.4f} (Macro) | {test_metrics['f1_weighted']:.4f} (Weighted)")
    print(f"Inference Latency:          {inf_latency_ms:.2f} ms / image")
    print("=" * 65)

    return test_metrics


if __name__ == "__main__":
    train_mobilenet()

