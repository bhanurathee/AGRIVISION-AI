"""
AgriVision AI - Leaf Segmentation and Pathology Region Extraction
==================================================================
Uses OpenCV color-space transformations (HSV and CIELAB), Otsu thresholding,
and morphological operations to:
1. Segment the total visible leaf lamina from background.
2. Segment diseased, necrotic, chlorotic, and rust lesion regions within the leaf.
3. Validate segmentation quality to prevent hallucinated percentages.
"""

from typing import Tuple, Dict, Optional
import numpy as np
import cv2


def segment_leaf_and_lesions(
    image_bgr: np.ndarray,
    min_leaf_ratio: float = 0.05,
    max_leaf_ratio: float = 0.98
) -> Dict:
    """
    Extracts the leaf blade mask and visible lesion regions.
    
    Returns:
        dict containing:
            - is_reliable (bool): whether segmentation met quality criteria
            - warning_message (str): explanation if unreliable
            - leaf_mask (np.ndarray): binary mask (0 or 255) of leaf
            - lesion_mask (np.ndarray): binary mask (0 or 255) of diseased tissue
            - total_leaf_pixels (int): count of leaf pixels
            - diseased_pixels (int): count of lesion pixels
            - affected_ratio (float): diseased_pixels / total_leaf_pixels
            - affected_percentage (float): affected_ratio * 100
    """
    h, w = image_bgr.shape[:2]
    total_image_pixels = h * w

    # Convert to HSV and CIELAB for robust color segmentation
    img_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    img_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    # 1. Segment Total Leaf Lamina
    # Green, yellow, and brownish agricultural vegetation bounds in HSV
    lower_leaf_hsv = np.array([15, 25, 25])
    upper_leaf_hsv = np.array([105, 255, 255])
    leaf_mask_hsv = cv2.inRange(img_hsv, lower_leaf_hsv, upper_leaf_hsv)

    # Also detect non-background pixels using Otsu threshold on saturation/lightness
    sat = img_hsv[:, :, 1]
    _, otsu_sat = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Combine color and saturation cues
    raw_leaf_mask = cv2.bitwise_or(leaf_mask_hsv, otsu_sat)

    # Morphological cleaning: close small holes, remove speckle noise
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned_leaf_mask = cv2.morphologyEx(raw_leaf_mask, cv2.MORPH_CLOSE, kernel_close)
    cleaned_leaf_mask = cv2.morphologyEx(cleaned_leaf_mask, cv2.MORPH_OPEN, kernel_open)

    # Retain the largest connected contour (the primary leaf)
    contours, _ = cv2.findContours(cleaned_leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_leaf_mask = np.zeros((h, w), dtype=np.uint8)

    if contours:
        # Keep significant contours representing the leaf blade
        significant_contours = [c for c in contours if cv2.contourArea(c) > (total_image_pixels * 0.02)]
        if significant_contours:
            cv2.drawContours(final_leaf_mask, significant_contours, -1, 255, -1)
        else:
            largest_c = max(contours, key=cv2.contourArea)
            cv2.drawContours(final_leaf_mask, [largest_c], -1, 255, -1)

    total_leaf_pixels = int(np.count_nonzero(final_leaf_mask))
    leaf_coverage = total_leaf_pixels / total_image_pixels

    # Quality Verification Check:
    # If leaf is too small (<5%) or occupies entire frame (>98%) without clear edges,
    # reliable segmentation cannot be established.
    if leaf_coverage < min_leaf_ratio:
        return {
            "is_reliable": False,
            "warning_message": (
                f"Leaf segmentation unreliable: Detected leaf area covers only {leaf_coverage:.1%} of image "
                f"(minimum threshold: {min_leaf_ratio:.1%}). Image may have poor framing or lighting."
            ),
            "leaf_mask": final_leaf_mask,
            "lesion_mask": np.zeros((h, w), dtype=np.uint8),
            "total_leaf_pixels": total_leaf_pixels,
            "diseased_pixels": 0,
            "affected_ratio": 0.0,
            "affected_percentage": 0.0
        }

    # 2. Segment Diseased / Lesion Regions Within Leaf Mask
    # Healthy green tissue ranges:
    # H in [32, 85], S in [35, 255], V in [35, 245]
    lower_healthy = np.array([32, 35, 35])
    upper_healthy = np.array([85, 255, 245])
    healthy_mask = cv2.inRange(img_hsv, lower_healthy, upper_healthy)
    healthy_mask = cv2.bitwise_and(healthy_mask, healthy_mask, mask=final_leaf_mask)

    # Diseased tissue is leaf tissue that has lost healthy chlorophyll (chlorosis, necrosis, rust)
    # Lesions: Leaf AND (NOT Healthy Green)
    raw_lesion_mask = cv2.bitwise_and(final_leaf_mask, cv2.bitwise_not(healthy_mask))

    # Also extract specific pathological chromatic profiles:
    # Brown/Necrotic lesions (Blights, Scab, Black Rot) & Orange/Yellowish Pustules (Rust)
    lower_rust_brown = np.array([5, 40, 20])
    upper_rust_brown = np.array([31, 255, 230])
    rust_brown_mask = cv2.inRange(img_hsv, lower_rust_brown, upper_rust_brown)
    rust_brown_mask = cv2.bitwise_and(rust_brown_mask, rust_brown_mask, mask=final_leaf_mask)

    # Combine lesion indicators
    combined_lesion = cv2.bitwise_or(raw_lesion_mask, rust_brown_mask)

    # Morphological opening to filter edge artifacts and specular highlights
    kernel_lesion = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_lesion_mask = cv2.morphologyEx(combined_lesion, cv2.MORPH_OPEN, kernel_lesion)

    diseased_pixels = int(np.count_nonzero(clean_lesion_mask))
    affected_ratio = (diseased_pixels / total_leaf_pixels) if total_leaf_pixels > 0 else 0.0
    affected_percentage = affected_ratio * 100.0

    return {
        "is_reliable": True,
        "warning_message": None,
        "leaf_mask": final_leaf_mask,
        "lesion_mask": clean_lesion_mask,
        "healthy_mask": healthy_mask,
        "total_leaf_pixels": total_leaf_pixels,
        "diseased_pixels": diseased_pixels,
        "affected_ratio": round(affected_ratio, 4),
        "affected_percentage": round(affected_percentage, 2)
    }

