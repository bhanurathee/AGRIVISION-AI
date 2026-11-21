"""
AgriVision AI - Disease Severity Estimation Module
==================================================
Estimates visible crop leaf disease severity using computer vision segmentation:
- Computes: Affected Area Percentage = (Diseased Leaf Area / Total Leaf Area) * 100
- Classifies severity: Low, Moderate, High (with configurable thresholds)
- Generates multi-panel visual overlay with highlighted lesions and contour boundaries
- Strictly validates segmentation reliability before reporting percentages
- Includes essential academic and agronomic disclaimers
"""

from pathlib import Path
from typing import Dict, Tuple, Optional, Union
import numpy as np
import cv2
from PIL import Image

from image_processing.segmentation import segment_leaf_and_lesions


class DiseaseSeverityEstimator:
    """
    Estimates visible foliar disease severity with configurable risk thresholds
    and visual overlay rendering.
    """

    def __init__(
        self,
        low_threshold: float = 12.0,
        moderate_threshold: float = 28.0
    ):
        """
        Args:
            low_threshold: percentage below which infection is considered Low.
            moderate_threshold: percentage above which infection is considered High.
        """
        self.low_threshold = low_threshold
        self.moderate_threshold = moderate_threshold

    def categorize_severity(self, percentage: float, is_healthy_disease_class: bool = False) -> Dict:
        """
        Maps numerical percentage to agronomic severity category and badge styling.
        """
        if is_healthy_disease_class and percentage < 3.0:
            return {
                "category": "Healthy / Negligible",
                "color_hex": "#2ca02c",
                "risk_level": "None",
                "recommendation": "No visible pathological lesions detected. Routine monitoring advised."
            }

        if percentage < self.low_threshold:
            return {
                "category": "Low Severity",
                "color_hex": "#e6a100",  # Amber / Yellow
                "risk_level": "Mild",
                "recommendation": "Early localized lesion manifestation. Monitor progression and prevent moisture stagnation."
            }
        elif percentage <= self.moderate_threshold:
            return {
                "category": "Moderate Severity",
                "color_hex": "#e05d06",  # Orange
                "risk_level": "Warning",
                "recommendation": "Multiple expanding lesions across leaf blade. Consider organic fungicides or sanitation."
            }
        else:
            return {
                "category": "High Severity",
                "color_hex": "#d62728",  # Red
                "risk_level": "Critical",
                "recommendation": "Extensive chlorosis and tissue necrosis. Isolate affected plants; consult agricultural officer."
            }

    def generate_visual_overlay(
        self,
        image_bgr: np.ndarray,
        leaf_mask: np.ndarray,
        lesion_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Renders two visual representations:
        1. lesion_overlay: Original image with diseased areas highlighted in transparent red with green boundary contours.
        2. diagnostic_panel: 3-panel visualization (Original, Leaf Mask, Lesions Highlighted).
        """
        h, w = image_bgr.shape[:2]
        overlay = image_bgr.copy()

        # Highlight diseased pixels in bright red: (BGR: 0, 0, 255)
        red_tint = np.zeros_like(image_bgr)
        red_tint[:] = (0, 30, 230)

        # Alpha blend where lesion_mask is active
        lesion_indices = lesion_mask > 0
        overlay[lesion_indices] = cv2.addWeighted(
            image_bgr[lesion_indices], 0.45,
            red_tint[lesion_indices], 0.55,
            0
        )

        # Draw yellow contours around lesion perimeters
        contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), 1)

        # Build 3-panel diagnostic image
        leaf_rgb = cv2.cvtColor(leaf_mask, cv2.COLOR_GRAY2BGR)
        diagnostic_panel = np.hstack([image_bgr, leaf_rgb, overlay])

        return overlay, diagnostic_panel

    def estimate_severity(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        predicted_disease: Optional[str] = None
    ) -> Dict:
        """
        End-to-end visible severity estimation for a leaf image.
        """
        # Convert input to BGR numpy array
        if isinstance(image_input, (str, Path)):
            img_bgr = cv2.imread(str(image_input), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError(f"Unable to read image at {image_input}")
        elif isinstance(image_input, Image.Image):
            rgb = np.array(image_input.convert("RGB"))
            img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            if image_input.shape[2] == 3:
                img_bgr = image_input
            else:
                raise ValueError("Expected 3-channel image array")
        else:
            raise TypeError(f"Unsupported image type: {type(image_input)}")

        # Run leaf & lesion segmentation
        seg_result = segment_leaf_and_lesions(img_bgr)

        disclaimer = (
            "NOTICE: Disease severity percentage represents the estimated visible surface lesion ratio "
            "derived through 2D HSV color segmentation. It is an educational decision-support estimate "
            "and does not constitute a certified phytopathological measurement. Ambient illumination, "
            "specular glare, shadows, and leaf curl can influence segmentation accuracy."
        )

        if not seg_result["is_reliable"]:
            return {
                "is_reliable": False,
                "warning_message": seg_result["warning_message"],
                "affected_percentage": None,
                "severity_category": "Unavailable",
                "severity_details": None,
                "disclaimer": disclaimer,
                "overlay_bgr": img_bgr,
                "overlay_rgb": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                "total_leaf_pixels": seg_result["total_leaf_pixels"],
                "diseased_pixels": 0
            }

        percentage = seg_result["affected_percentage"]
        is_healthy = bool(predicted_disease and "healthy" in predicted_disease.lower())
        severity_info = self.categorize_severity(percentage, is_healthy_disease_class=is_healthy)

        # Generate overlays
        overlay_bgr, diag_panel_bgr = self.generate_visual_overlay(
            img_bgr,
            seg_result["leaf_mask"],
            seg_result["lesion_mask"]
        )

        return {
            "is_reliable": True,
            "warning_message": None,
            "affected_percentage": percentage,
            "severity_category": severity_info["category"],
            "severity_color": severity_info["color_hex"],
            "risk_level": severity_info["risk_level"],
            "recommendation": severity_info["recommendation"],
            "total_leaf_pixels": seg_result["total_leaf_pixels"],
            "diseased_pixels": seg_result["diseased_pixels"],
            "thresholds": {
                "low": self.low_threshold,
                "moderate": self.moderate_threshold
            },
            "disclaimer": disclaimer,
            "overlay_bgr": overlay_bgr,
            "overlay_rgb": cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
            "diagnostic_panel_rgb": cv2.cvtColor(diag_panel_bgr, cv2.COLOR_BGR2RGB)
        }


# Global instance
_GLOBAL_SEVERITY_ESTIMATOR = None


def get_severity_estimator(low_thresh: float = 12.0, mod_thresh: float = 28.0) -> DiseaseSeverityEstimator:
    """Returns singleton severity estimator with configurable thresholds."""
    global _GLOBAL_SEVERITY_ESTIMATOR
    if _GLOBAL_SEVERITY_ESTIMATOR is None:
        _GLOBAL_SEVERITY_ESTIMATOR = DiseaseSeverityEstimator(low_thresh, mod_thresh)
    return _GLOBAL_SEVERITY_ESTIMATOR

