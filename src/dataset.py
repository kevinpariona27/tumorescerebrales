"""Dataset loading, pre-processing and splitting for brain tumor CT images.

Implements the pre-processing pipeline from Ghasemi et al. (2025):
1. Cropping: eliminates background by finding skull/brain contours.
2. Resizing: standardizes dimensions to 256x256.
3. Grayscale conversion.
4. De-noising: Median filtering (kernel size 3).
5. Contrast enhancement: Histogram equalization (CDF mapping).
"""

from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


DEFAULT_DATASET_DIR = Path(r"C:\Users\kevin\Downloads\Brain Tumor CT scan Images")
CLASS_NAMES = ["Healthy", "Tumor"]
CLASS_TO_IDX = {"Healthy": 0, "Tumor": 1}
IDX_TO_CLASS = {0: "Healthy", 1: "Tumor"}


def crop_brain_contour(image_gray: np.ndarray) -> np.ndarray:
    """Find skull/brain outer contour and crop non-brain background."""
    # Threshold dark background pixels
    _, thresh = cv2.threshold(image_gray, 15, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        # Verify bounding box is large enough to be the brain region
        if w > 30 and h > 30:
            return image_gray[y : y + h, x : x + w]
    return image_gray


def preprocess_ct_image(
    image_input,
    target_size: Tuple[int, int] = (256, 256),
    crop: bool = True,
) -> np.ndarray:
    """Preprocess a single CT image according to Ghasemi et al. (2025).

    Pipeline:
        Image -> Crop background -> Resize (256x256) -> Grayscale
        -> Median filter (3x3) -> Histogram Equalization

    Args:
        image_input: File path (str or Path) or numpy array (H, W) or (H, W, C).
        target_size: Desired output dimensions (width, height), default (256, 256).
        crop: Whether to crop the background brain contour.

    Returns:
        np.ndarray: Preprocessed uint8 grayscale image with shape target_size.
    """
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read image at: {image_input}")
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 3:
            img = cv2.cvtColor(image_input, cv2.COLOR_BGR2GRAY if image_input.shape[2] == 3 else cv2.COLOR_RGB2GRAY)
        else:
            img = image_input.copy()
    else:
        raise TypeError(f"Unsupported image_input type: {type(image_input)}")

    # 1. Cropping to eliminate background
    if crop:
        img = crop_brain_contour(img)

    # 2. Resizing to target size
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

    # 3. Non-linear Median filter for denoising (suppresses salt-and-pepper noise)
    img_denoised = cv2.medianBlur(img, 3)

    # 4. Histogram equalization to enhance contrast across the CT dynamic range
    img_equalized = cv2.equalizeHist(img_denoised)

    return img_equalized


def augment_image(image_gray: np.ndarray) -> np.ndarray:
    """Apply data augmentation pipeline (rotation, zoom, contrast).

    Augmentation specifications from Ghasemi et al. (2025):
    - Rotation: +/- 15 degrees
    - Zoom: +/- 20%
    - Contrast: factor between 0.5 and 1.5
    """
    h, w = image_gray.shape[:2]

    # 1. Random rotation +/- 15 deg
    angle = random.uniform(-15.0, 15.0)
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    img = cv2.warpAffine(image_gray, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    # 2. Random zoom +/- 20%
    scale = random.uniform(0.8, 1.2)
    new_w, new_h = int(w * scale), int(h * scale)
    zoomed = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if scale > 1.0:
        # Crop center
        start_x = (new_w - w) // 2
        start_y = (new_h - h) // 2
        img = zoomed[start_y : start_y + h, start_x : start_x + w]
    else:
        # Pad to original size
        pad_x = (w - new_w) // 2
        pad_y = (h - new_h) // 2
        img = cv2.copyMakeBorder(
            zoomed, pad_y, h - new_h - pad_y, pad_x, w - new_w - pad_x,
            cv2.BORDER_CONSTANT, value=0
        )

    # 3. Contrast adjustment (0.5 to 1.5)
    contrast_factor = random.uniform(0.5, 1.5)
    img_f = img.astype(np.float32) * contrast_factor
    img = np.clip(img_f, 0, 255).astype(np.uint8)

    return img


def load_dataset_filelist(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    max_samples_per_class: Optional[int] = None,
) -> Tuple[List[Path], np.ndarray]:
    """Scan dataset folder and return image paths and numeric labels.

    Args:
        dataset_dir: Root folder containing 'Healthy' and 'Tumor' subdirectories.
        max_samples_per_class: Optional subsampling limit for fast testing.

    Returns:
        paths: List of absolute Path objects.
        labels: 1D numpy array of integer labels (0: Healthy, 1: Tumor).
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    all_paths: List[Path] = []
    all_labels: List[int] = []

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for class_name, label_idx in CLASS_TO_IDX.items():
        class_folder = dataset_dir / class_name
        if not class_folder.is_dir():
            raise FileNotFoundError(f"Class folder not found: {class_folder}")

        files = sorted([
            p for p in class_folder.glob("*.*")
            if p.suffix.lower() in valid_extensions
        ])

        if max_samples_per_class is not None and max_samples_per_class > 0:
            files = files[:max_samples_per_class]

        all_paths.extend(files)
        all_labels.extend([label_idx] * len(files))

    return all_paths, np.array(all_labels, dtype=np.int64)


def get_stratified_split(
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices into train, validation, and test sets following paper ratios (70/15/15)."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5

    indices = np.arange(len(labels))
    train_idx, temp_idx = train_test_split(
        indices,
        train_size=train_ratio,
        stratify=labels,
        random_state=random_state,
    )

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        stratify=labels[temp_idx],
        random_state=random_state,
    )

    return train_idx, val_idx, test_idx
