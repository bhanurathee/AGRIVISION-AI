"""
AgriVision AI - Unified Model Prediction Engine
================================================
Performs live crop disease diagnosis from single uploaded leaf images.
Supports all 4 model architectures:
1. Support Vector Machine (SVM)
2. Random Forest
3. Convolutional Neural Network (CNN)
4. MobileNetV2 (Transfer Learning)

Strict Academic Safety Rules:
- Never hardcodes fake disease names or artificial confidence scores.
- If a model file is missing/untrained, returns a clear status indicating
  the model is unavailable.
- Returns top-3 ranked predictions with calibrated confidence scores.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional
import numpy as np
import joblib
import cv2
from PIL import Image
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_extraction import extract_classical_features
from ml.preprocessing import preprocess_image_for_inference
from ml.calibration import apply_temperature
from ml.train_cnn import AgriVisionCNN
from ml.train_mobilenet import build_mobilenet_model

MODELS_DIR = PROJECT_ROOT / "models"


class CropDiseasePredictor:
    """
    Unified multi-model predictor for AgriVision AI.
    Loads and caches model weights, routes inference based on selected architecture.
    """

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = models_dir
        self._loaded_models = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def is_model_available(self, model_key: str) -> bool:
        """Checks if the model weights artifact exists on disk."""
        model_paths = {
            "svm": self.models_dir / "svm_model.joblib",
            "random_forest": self.models_dir / "random_forest_model.joblib",
            "cnn": self.models_dir / "cnn_model.pth",
            "mobilenet_v2": self.models_dir / "mobilenet_v2_model.pth"
        }
        path = model_paths.get(model_key.lower())
        return path is not None and path.exists()

    def get_available_models(self) -> Dict[str, bool]:
        """Returns availability dictionary for all 4 supported models."""
        return {
            "svm": self.is_model_available("svm"),
            "random_forest": self.is_model_available("random_forest"),
            "cnn": self.is_model_available("cnn"),
            "mobilenet_v2": self.is_model_available("mobilenet_v2")
        }

    def _load_classical_model(self, model_key: str) -> Dict:
        """Loads and caches classical ML model artifact."""
        if model_key in self._loaded_models:
            return self._loaded_models[model_key]

        model_file = self.models_dir / f"{model_key}_model.joblib"
        if not model_file.exists():
            raise FileNotFoundError(
                f"Model '{model_key}' has not been trained yet. Please train it first!"
            )

        artifact = joblib.load(model_file)
        self._loaded_models[model_key] = artifact
        return artifact

    def _load_deep_learning_model(self, model_key: str) -> Tuple[nn.Module, List[str]]:
        """Loads and caches PyTorch deep learning models (CNN or MobileNetV2)."""
        if model_key in self._loaded_models:
            return self._loaded_models[model_key]

        model_file = self.models_dir / f"{model_key}_model.pth"
        if not model_file.exists():
            raise FileNotFoundError(
                f"Model checkpoint for '{model_key}' not found at {model_file}."
            )

        checkpoint = torch.load(model_file, map_location=self.device, weights_only=False)
        num_classes = checkpoint.get("num_classes", 18)
        class_names = checkpoint.get("class_names", [])

        if model_key == "cnn":
            model = AgriVisionCNN(num_classes=num_classes)
        elif model_key == "mobilenet_v2":
            model = build_mobilenet_model(num_classes=num_classes, freeze_backbone=False)
        else:
            raise ValueError(f"Unknown deep learning model key: {model_key}")

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()

        self._loaded_models[model_key] = (model, class_names)
        return model, class_names

    def predict(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        model_name: str = "random_forest",
        crop_filter: Optional[str] = None
    ) -> Dict:
        """
        Executes prediction on a single crop leaf image.
        Returns top-3 predicted diseases, confidence scores, and crop metadata.
        """
        model_key = model_name.lower().replace(" ", "_").replace("-", "_")

        if not self.is_model_available(model_key):
            return {
                "success": False,
                "error": f"Model '{model_name}' has not been trained yet. Please train this model before running inference.",
                "available_models": self.get_available_models()
            }

        start_time = time.perf_counter()
        tensor, display_rgb = preprocess_image_for_inference(image_input)
        calibration_method = None
        is_calibrated = False

        # 1. Classical ML Models (SVM, Random Forest)
        if model_key in ["svm", "random_forest"]:
            artifact = self._load_classical_model(model_key)
            class_names = artifact["class_names"]

            features = extract_classical_features(image_input)
            features_2d = features.reshape(1, -1)

            if model_key == "svm":
                probs = artifact["pipeline"].predict_proba(features_2d)[0]
            else:
                probs = artifact["model"].predict_proba(features_2d)[0]

        # 2. Deep Learning Models (Custom CNN, MobileNetV2)
        elif model_key in ["cnn", "mobilenet_v2"]:
            model, class_names = self._load_deep_learning_model(model_key)
            input_batch = tensor.to(self.device)

            with torch.no_grad():
                outputs = model(input_batch)
                softmax_probs = torch.softmax(outputs, dim=1)[0]
                probs = softmax_probs.cpu().numpy()

        else:
            return {
                "success": False,
                "error": f"Unsupported model architecture: {model_name}"
            }

        # When the farmer knows the crop, restrict ranking to that crop's
        # supported classes and report a conditional probability distribution.
        if crop_filter:
            crop_mask = np.array([
                str(class_name).split("___", 1)[0].casefold() == crop_filter.casefold()
                for class_name in class_names
            ])
            if not crop_mask.any():
                return {"success": False, "error": f"No supported classes found for crop '{crop_filter}'."}
            probs = np.where(crop_mask, probs, 0.0)
            probability_sum = float(probs.sum())
            if probability_sum <= 0:
                return {"success": False, "error": f"The model returned no usable scores for crop '{crop_filter}'."}
            probs = probs / probability_sum
            if model_key == "random_forest":
                crop_temperature = artifact.get("crop_temperatures", {}).get(crop_filter.casefold())
                if crop_temperature is not None:
                    probs = apply_temperature(probs, crop_temperature)[0]
                    calibration_method = artifact.get("calibration_method")
                    is_calibrated = True

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Rank Top 3 classes
        top_indices = np.argsort(probs)[::-1][:3]
        top_3 = []
        for rank, idx in enumerate(top_indices, 1):
            raw_cls = class_names[idx]
            crop, cond = raw_cls.split("___")
            top_3.append({
                "rank": rank,
                "class_name": raw_cls,
                "crop": crop,
                "condition": cond.replace("_", " "),
                "confidence": float(probs[idx]),
                "confidence_pct": f"{probs[idx] * 100:.2f}%"
            })

        top_prediction = top_3[0]

        model_display_names = {
            "svm": "Support Vector Machine (SVM)",
            "random_forest": "Random Forest",
            "cnn": "Convolutional Neural Network (CNN)",
            "mobilenet_v2": "MobileNetV2 (Transfer Learning)"
        }

        return {
            "success": True,
            "model_name": model_display_names.get(model_key, model_name),
            "model_key": model_key,
            "crop_filter": crop_filter,
            "calibration_method": calibration_method,
            "is_calibrated": is_calibrated,
            "predicted_class": top_prediction["class_name"],
            "crop": top_prediction["crop"],
            "disease": top_prediction["condition"],
            "is_healthy": "healthy" in top_prediction["condition"].lower(),
            "confidence": top_prediction["confidence"],
            "confidence_pct": top_prediction["confidence_pct"],
            "top_3": top_3,
            "inference_time_ms": round(elapsed_ms, 2),
            "display_rgb": display_rgb
        }


# Singleton instance
_GLOBAL_PREDICTOR = None


def get_predictor() -> CropDiseasePredictor:
    """Returns global shared predictor instance."""
    global _GLOBAL_PREDICTOR
    if _GLOBAL_PREDICTOR is None:
        _GLOBAL_PREDICTOR = CropDiseasePredictor()
    return _GLOBAL_PREDICTOR
