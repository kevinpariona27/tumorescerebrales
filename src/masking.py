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


MASK_MODES = ("none", "head", "background")
# The head mask stops short of the faint anti-aliased skull edge; for the
# background-only probe the mask is dilated by this share of the image side
# (3 px at 224) so no head outline leaks into the "outside".
BACKGROUND_MARGIN_FRACTION = 0.015


def apply_mask_mode(image: Image.Image, mode: str) -> Image.Image:
    """``none`` keeps the image, ``head`` keeps only the head, ``background`` keeps only the outside.

    ``background`` is the shortcut probe: a model trained on it can only use
    burned-in text, bed, export artefacts and the head silhouette.
    """
    if mode not in MASK_MODES:
        raise ValueError(f"mask mode must be one of {MASK_MODES}, got {mode!r}")
    if mode == "none":
        return image
    mask = head_mask(np.asarray(image.convert("L")))
    if mode == "head":
        return apply_mask(image, mask)
    margin = max(1, int(round(BACKGROUND_MARGIN_FRACTION * min(mask.shape))))
    return apply_mask(image, ~ndimage.binary_dilation(mask, iterations=margin))
