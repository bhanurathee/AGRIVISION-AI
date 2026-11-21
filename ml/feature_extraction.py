"""
AgriVision AI - Feature Extraction Module for Classical ML
===========================================================
Extracts domain-informed visual representations from crop leaf images:
1. HSV Color Histograms: captures chlorosis (yellowing), necrosis (browning/blackening),
   and healthy chlorophyll pigment levels.
2. HOG (Histogram of Oriented Gradients): captures edge transitions, lesion boundaries,
   leaf venation, and structural texture patterns.
"""

from pathlib import Path
from typing import Union, Tuple, List, Optional
import numpy as np
import cv2
from PIL import Image


class AgriculturalFeatureExtractor:
    """
    Combined Color Histogram and HOG feature extractor tailored for
    agricultural leaf disease diagnosis.
    """

    def __init__(
        self,
        image_size: int = 128,
        h_bins: int = 32,
        s_bins: int = 16,
        v_bins: int = 16,
        hog_orientations: int = 9,
        hog_pixels_per_cell: Tuple[int, int] = (16, 16),
        hog_cells_per_block: Tuple[int, int] = (2, 2)
    ):
        self.image_size = image_size
        self.h_bins = h_bins
        self.s_bins = s_bins
        self.v_bins = v_bins
        self.hog_orientations = hog_orientations
        self.hog_pixels_per_cell = hog_pixels_per_cell
        self.hog_cells_per_block = hog_cells_per_block

        # Initialize OpenCV HOGDescriptor
        win_size = (image_size, image_size)
        block_size = (
            hog_cells_per_block[0] * hog_pixels_per_cell[0],
            hog_cells_per_block[1] * hog_pixels_per_cell[1]
        )
        block_stride = (hog_pixels_per_cell[0], hog_pixels_per_cell[1])
        cell_size = hog_pixels_per_cell

        self.hog = cv2.HOGDescriptor(
            win_size,
            block_size,
            block_stride,
            cell_size,
            hog_orientations
        )

    def extract_color_histogram(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Computes normalized HSV histograms capturing color distribution.
        """
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        hist_h = cv2.calcHist([img_hsv], [0], None, [self.h_bins], [0, 180])
        hist_s = cv2.calcHist([img_hsv], [1], None, [self.s_bins], [0, 256])
        hist_v = cv2.calcHist([img_hsv], [2], None, [self.v_bins], [0, 256])

        # Normalize histograms to unit sum
        cv2.normalize(hist_h, hist_h, alpha=1.0, norm_type=cv2.NORM_L1)
        cv2.normalize(hist_s, hist_s, alpha=1.0, norm_type=cv2.NORM_L1)
        cv2.normalize(hist_v, hist_v, alpha=1.0, norm_type=cv2.NORM_L1)

        return np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()])

    def extract_hog(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Computes HOG descriptors over grayscale leaf representation.
        """
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        hog_features = self.hog.compute(img_gray).flatten()
        return hog_features

    def extract_features(self, image_input: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Extracts concatenated [Color Histogram + HOG] feature vector.
        """
        if isinstance(image_input, (str, Path)):
            img_bgr = cv2.imread(str(image_input), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError(f"Failed to read image at {image_input}")
        elif isinstance(image_input, Image.Image):
            rgb = np.array(image_input.convert("RGB"))
            img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim == 3 and image_input.shape[2] == 3:
                # Assume BGR if coming from cv2, or test shape
                img_bgr = image_input
            else:
                raise ValueError(f"Invalid image array shape: {image_input.shape}")
        else:
            raise TypeError(f"Unsupported image type: {type(image_input)}")

        # Resize to fixed standard for classical extraction
        img_resized = cv2.resize(
            img_bgr,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA
        )

        color_feats = self.extract_color_histogram(img_resized)
        hog_feats = self.extract_hog(img_resized)

        return np.concatenate([color_feats, hog_feats])

    @property
    def feature_dimension(self) -> int:
        """Total number of features extracted."""
        color_dim = self.h_bins + self.s_bins + self.v_bins
        # HOG dimension calculation
        blocks_x = (self.image_size // self.hog_pixels_per_cell[0]) - 1
        blocks_y = (self.image_size // self.hog_pixels_per_cell[1]) - 1
        hog_dim = blocks_x * blocks_y * (self.hog_cells_per_block[0] * self.hog_cells_per_block[1]) * self.hog_orientations
        return color_dim + hog_dim


# Global default instance
DEFAULT_EXTRACTOR = AgriculturalFeatureExtractor()


def extract_classical_features(image_input: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
    """Convenience function using default feature extractor."""
    return DEFAULT_EXTRACTOR.extract_features(image_input)

