"""Feature extraction pipeline combining handcrafted descriptors and frozen deep CNNs.

Implements the hybrid feature extraction from Ghasemi et al. (2025):
- Handcrafted features:
  1. Local Binary Pattern (LBP): (P=8, R=1) -> 65,536 features.
  2. Histogram of Oriented Gradients (HOG): (orientations=9, ppc=8x8, cpb=3x3) -> 72,900 features.
  3. Median intensity -> 1 feature.
  Total handcrafted: 138,436 features (LBP + HOG) + 1 (median).
- Deep features:
  1. ResNet50 (pre-trained, frozen, avgpool) -> 2,048 features.
  2. AlexNet (pre-trained, frozen, flattened conv/avgpool) -> 9,216 features.
- Feature selection:
  SelectKBest (k=10,000) applied on the 138,436 handcrafted features.
- Fusion:
  Concatenation: [Selected_Handcrafted (10,000), ResNet50 (2,048), AlexNet (9,216), Median (1)]
  Final Hybrid Dimension: 21,265 features.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.feature_selection import SelectKBest, f_classif
import torch
import torch.nn as nn
from torchvision import models
from tqdm import tqdm

from src.dataset import preprocess_ct_image


class DeepFeatureExtractor:
    """Extracts frozen deep features using ResNet50 and AlexNet on GPU/CPU."""

    def __init__(self, device: Optional[torch.device] = None):
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # 1. ResNet50 feature extractor (2048 dims)
        r50 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        r50.fc = nn.Identity()
        self.resnet50 = r50.to(self.device).eval()

        # 2. AlexNet feature extractor (9216 dims)
        self.alexnet = models.alexnet(weights=models.AlexNet_Weights.DEFAULT).to(self.device).eval()

        for param in self.resnet50.parameters():
            param.requires_grad = False
        for param in self.alexnet.parameters():
            param.requires_grad = False

        # ImageNet normalization parameters
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def prepare_tensor(self, images_gray: List[np.ndarray]) -> torch.Tensor:
        """Convert list of (256, 256) grayscale images to normalized (B, 3, 224, 224) RGB tensor."""
        batch_rgb = []
        for img in images_gray:
            # Resize to 224x224 as required by standard CNN architectures
            resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
            # Duplicate grayscale into 3 channels
            rgb = np.stack([resized, resized, resized], axis=0).astype(np.float32) / 255.0
            batch_rgb.append(rgb)

        tensor = torch.from_numpy(np.array(batch_rgb, dtype=np.float32)).to(self.device)
        tensor = (tensor - self.mean) / self.std
        return tensor

    @torch.inference_mode()
    def extract_deep_batch(self, images_gray: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Extract ResNet50 (2048) and AlexNet (9216) features for a batch."""
        x = self.prepare_tensor(images_gray)

        # ResNet50 avgpool output: (B, 2048)
        feats_r50 = self.resnet50(x).cpu().numpy().astype(np.float32)

        # AlexNet flattened convolutional features after avgpool: (B, 9216)
        alex_conv = self.alexnet.features(x)
        alex_pool = self.alexnet.avgpool(alex_conv)
        feats_alex = torch.flatten(alex_pool, 1).cpu().numpy().astype(np.float32)

        return feats_r50, feats_alex


def extract_single_handcrafted(image_gray: np.ndarray) -> Tuple[np.ndarray, float]:
    """Extract LBP (65,536), HOG (72,900) and median intensity (1) from a 256x256 image."""
    assert image_gray.shape == (256, 256), f"Expected shape (256, 256), got {image_gray.shape}"

    # 1. Local Binary Pattern (P=8, R=1): 256x256 = 65,536 values
    lbp_map = local_binary_pattern(image_gray, P=8, R=1, method="default")
    lbp_feat = lbp_map.ravel().astype(np.float32)

    # 2. Histogram of Oriented Gradients (9 bins, 8x8 cell, 3x3 block) = 72,900 values
    hog_feat = hog(
        image_gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(3, 3),
        feature_vector=True,
    ).astype(np.float32)

    # 3. Median intensity
    median_val = float(np.median(image_gray))

    # Combine LBP + HOG for SelectKBest (138,436 dims)
    handcrafted = np.concatenate([lbp_feat, hog_feat], axis=0)

    return handcrafted, median_val


def extract_dataset_features(
    image_paths: List[Path],
    labels: np.ndarray,
    batch_size: int = 32,
    device: Optional[torch.device] = None,
    show_progress: bool = True,
) -> Dict[str, np.ndarray]:
    """Extract all handcrafted and deep features for a list of images."""
    deep_extractor = DeepFeatureExtractor(device=device)

    n_samples = len(image_paths)
    handcrafted_list: List[np.ndarray] = []
    median_list: List[float] = []
    resnet_list: List[np.ndarray] = []
    alexnet_list: List[np.ndarray] = []

    pbar = tqdm(total=n_samples, desc="Extracting features", disable=not show_progress)

    for i in range(0, n_samples, batch_size):
        batch_paths = image_paths[i : i + batch_size]
        batch_images = [preprocess_ct_image(p) for p in batch_paths]

        # Handcrafted extraction for batch
        for img in batch_images:
            h_feat, med = extract_single_handcrafted(img)
            handcrafted_list.append(h_feat)
            median_list.append(med)

        # Deep extraction for batch on GPU
        f_r50, f_alex = deep_extractor.extract_deep_batch(batch_images)
        resnet_list.append(f_r50)
        alexnet_list.append(f_alex)

        pbar.update(len(batch_paths))

    pbar.close()

    return {
        "handcrafted": np.array(handcrafted_list, dtype=np.float32),
        "median": np.array(median_list, dtype=np.float32)[:, None],
        "resnet50": np.concatenate(resnet_list, axis=0).astype(np.float32),
        "alexnet": np.concatenate(alexnet_list, axis=0).astype(np.float32),
        "labels": labels.astype(np.int64),
        "paths": np.array([str(p) for p in image_paths]),
    }


def save_features_cache(data_dict: Dict[str, np.ndarray], cache_path: Union[str, Path]):
    """Save extracted features dictionary to a compressed .npz archive."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **data_dict)
    print(f"Features saved successfully to: {cache_path}")


def load_features_cache(cache_path: Union[str, Path]) -> Optional[Dict[str, np.ndarray]]:
    """Load cached features from .npz archive if it exists."""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        return None
    print(f"Loading cached features from: {cache_path}")
    data = np.load(cache_path)
    return {k: data[k] for k in data.files}


def fuse_features(
    data_dict: Dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: Optional[np.ndarray] = None,
    k_best: int = 10000,
    model_type: str = "hybrid",
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], SelectKBest]:
    """Perform SelectKBest feature selection and assemble model feature vectors.

    Feature options:
    - 'base': Handcrafted (top-k) + Median -> (k + 1 dims)
    - 'base_resnet': Handcrafted (top-k) + ResNet50 (2048) + Median -> (k + 2049 dims)
    - 'base_alexnet': Handcrafted (top-k) + AlexNet (9216) + Median -> (k + 9217 dims)
    - 'hybrid': Handcrafted (top-k) + ResNet50 (2048) + AlexNet (9216) + Median -> (k + 11265 dims = 21,265)

    Args:
        data_dict: Dictionary with 'handcrafted', 'median', 'resnet50', 'alexnet', 'labels'.
        train_idx: Training indices.
        val_idx: Validation indices.
        test_idx: Optional test indices.
        k_best: Number of handcrafted features to retain (default: 10,000).
        model_type: Ablation configuration type.

    Returns:
        X_train, X_val, X_test, selector
    """
    X_hand = data_dict["handcrafted"]
    y = data_dict["labels"]
    med = data_dict["median"]
    r50 = data_dict["resnet50"]
    alex = data_dict["alexnet"]

    # Fit SelectKBest ONLY on training set to prevent data leakage
    selector = SelectKBest(score_func=f_classif, k=k_best)
    hand_train = selector.fit_transform(X_hand[train_idx], y[train_idx])
    hand_val = selector.transform(X_hand[val_idx])
    hand_test = selector.transform(X_hand[test_idx]) if test_idx is not None else None

    def assemble(h_part, idx):
        parts = [h_part]
        if model_type in ("base_resnet", "hybrid"):
            parts.append(r50[idx])
        if model_type in ("base_alexnet", "hybrid"):
            parts.append(alex[idx])
        parts.append(med[idx])
        return np.concatenate(parts, axis=1).astype(np.float32)

    X_train = assemble(hand_train, train_idx)
    X_val = assemble(hand_val, val_idx)
    X_test = assemble(hand_test, test_idx) if test_idx is not None else None

    return X_train, X_val, X_test, selector
