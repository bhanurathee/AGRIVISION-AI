"""
AgriVision AI - Image Preprocessing and Augmentation Module
===========================================================
Defines preprocessing pipelines for:
1. Deep Learning (CNN & MobileNetV2): PyTorch transforms, augmentation for train only,
   standard normalization for val/test/inference.
2. Classical ML (SVM & Random Forest): Color histograms and HOG feature extraction.
"""

from pathlib import Path
from typing import Union, Tuple, Optional
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms

# Standard ImageNet / AgriVision normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Returns data augmentation pipeline for training data ONLY.
    Includes random rotation, horizontal/vertical flips, and color jitter
    to improve generalization and prevent overfitting.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def get_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Returns deterministic preprocessing pipeline for validation, testing,
    and live inference. Strictly NO data augmentation.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def preprocess_image_for_inference(
    image_input: Union[str, Path, np.ndarray, Image.Image],
    image_size: int = 224
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Prepares a single user-uploaded image for model inference.
    Accepts a filepath, OpenCV BGR/RGB numpy array, or PIL Image.
    
    Returns:
        tensor: Normalized PyTorch tensor of shape (1, 3, image_size, image_size)
        original_rgb: Un-normalized uint8 RGB image of shape (image_size, image_size, 3)
                      for visualization and Grad-CAM overlay.
    """
    if isinstance(image_input, (str, Path)):
        pil_img = Image.open(str(image_input)).convert("RGB")
    elif isinstance(image_input, np.ndarray):
        # Check if BGR from cv2
        if image_input.ndim == 3 and image_input.shape[2] == 3:
            pil_img = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))
        else:
            pil_img = Image.fromarray(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    else:
        raise ValueError(f"Unsupported image type: {type(image_input)}")

    # High quality resize
    pil_resized = pil_img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    original_rgb = np.array(pil_resized)

    # Transform for model
    eval_transforms = get_eval_transforms(image_size=image_size)
    tensor = eval_transforms(pil_resized).unsqueeze(0)  # Shape: (1, 3, H, W)

    return tensor, original_rgb


def extract_classical_features(
    image: Union[str, Path, np.ndarray],
    image_size: int = 128
) -> np.ndarray:
    """
    Extracts handcrafted visual features for classical ML models (SVM, Random Forest):
    1. Color Histograms: HSV color histograms (32 bins for H, 16 for S, 16 for V)
       capturing chromatic lesion signatures (chlorosis, necrosis, rust).
    2. HOG (Histogram of Oriented Gradients): captures edge orientation, lesion borders,
       and leaf venation textures.
    
    Returns:
        1D feature vector combining color histogram and HOG descriptors.
    """
    if isinstance(image, (str, Path)):
        img_bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Unable to read image at {image}")
    else:
        img_bgr = image

    # Resize to standardized dimensions for classical ML
    img_resized = cv2.resize(img_bgr, (image_size, image_size), interpolation=cv2.INTER_AREA)

    # 1. Color Histogram in HSV space
    img_hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([img_hsv], [0], None, [32], [0, 180])
    hist_s = cv2.calcHist([img_hsv], [1], None, [16], [0, 256])
    hist_v = cv2.calcHist([img_hsv], [2], None, [16], [0, 256])

    # Normalize histograms
    cv2.normalize(hist_h, hist_h)
    cv2.normalize(hist_s, hist_s)
    cv2.normalize(hist_v, hist_v)
    color_features = np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()])

    # 2. HOG Features
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    win_size = (image_size, image_size)
    block_size = (32, 32)
    block_stride = (16, 16)
    cell_size = (16, 16)
    nbins = 9

    hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    hog_features = hog.compute(img_gray).flatten()

    # Combine into single feature vector
    combined_features = np.concatenate([color_features, hog_features])
    return combined_features

