"""Head-region masking for CT slices.

Burned-in text (scan date/time), rulers and the scanner bed lie outside the
head and were found to act as shortcuts (Phase 5 Grad-CAM). ``mask_background``
keeps only the head: largest bright connected component with holes filled.
"""

import numpy as np
from PIL import Image
from scipy import ndimage


def head_mask(gray: np.ndarray, min_level: int = 20) -> np.ndarray:
    """Largest bright connected component with holes filled (the head)."""
    gray = np.asarray(gray, dtype=np.uint8)
    fg = gray > min_level
    fg = ndimage.binary_opening(fg, iterations=2)
    labels, n = ndimage.label(fg)
    if n == 0:
        return np.ones_like(fg, dtype=bool)
    sizes = ndimage.sum(fg, labels, index=range(1, n + 1))
    largest = labels == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(largest)


def apply_mask(image: Image.Image, mask: np.ndarray) -> Image.Image:
    arr = np.asarray(image).copy()
    arr[~mask] = 0
    return Image.fromarray(arr)


def mask_background(image: Image.Image) -> Image.Image:
    """RGB image with everything outside the head set to black."""
    return apply_mask(image, head_mask(np.asarray(image.convert("L"))))
