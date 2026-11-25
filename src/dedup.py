"""Exact and perceptual-hash deduplication for the CT image collection.

The public dataset aggregates several sources and has no patient identifiers,
so adjacent slices of the same scan and re-encoded copies (jpg/png) can land
on both sides of an image-level split. Images are linked when their MD5 is
identical or their 64-bit DCT perceptual hash (pHash) differs by at most
``threshold`` bits; connected components of that graph are similarity groups
used as a patient/series proxy for group-aware splitting.
"""

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

_CHUNK_ROWS = 512


def file_md5(path: Union[str, Path]) -> str:
    """MD5 of the raw file bytes (detects byte-identical copies)."""
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def perceptual_hash(image: Union[str, Path, np.ndarray], hash_size: int = 8, highfreq_factor: int = 4) -> np.uint64:
    """64-bit DCT perceptual hash (same construction as the classic pHash).

    The grayscale image is resized to 32x32, transformed with a 2-D DCT and the
    top-left 8x8 low-frequency block is thresholded at its median.
    """
    if isinstance(image, (str, Path)):
        pil = Image.open(image).convert("L")
    else:
        arr = np.asarray(image)
        pil = Image.fromarray(arr if arr.ndim == 2 else arr[..., 0]).convert("L")
    side = hash_size * highfreq_factor
    pixels = np.asarray(pil.resize((side, side), Image.Resampling.LANCZOS), dtype=np.float64)
    low = dctn(pixels, norm="ortho")[:hash_size, :hash_size]
    bits = (low > np.median(low)).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return np.uint64(value)


def hamming_matrix(hashes: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances (uint8 matrix) between 64-bit hashes."""
    hashes = np.asarray(hashes, dtype=np.uint64)
    n = len(hashes)
    out = np.empty((n, n), dtype=np.uint8)
    for start in range(0, n, _CHUNK_ROWS):
        block = hashes[start:start + _CHUNK_ROWS, None] ^ hashes[None, :]
        out[start:start + _CHUNK_ROWS] = np.bitwise_count(block)
    return out


def find_exact_duplicates(md5s: Sequence[str]) -> np.ndarray:
    """Boolean mask marking every repeated MD5 except its first occurrence."""
    seen = set()
    mask = np.zeros(len(md5s), dtype=bool)
    for i, digest in enumerate(md5s):
        mask[i] = digest in seen
        seen.add(digest)
    return mask


def group_by_similarity(
    hashes: np.ndarray,
    md5s: Sequence[str],
    threshold: int,
    dist: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Connected-component group ids linking identical MD5s and pHash distance <= threshold."""
    n = len(hashes)
    if dist is None:
        dist = hamming_matrix(hashes)
    rows, cols = np.nonzero(np.triu(dist <= threshold, k=1))

    first_index: Dict[str, int] = {}
    md5_rows: List[int] = []
    md5_cols: List[int] = []
    for i, digest in enumerate(md5s):
        if digest in first_index:
            md5_rows.append(first_index[digest])
            md5_cols.append(i)
        else:
            first_index[digest] = i

    all_rows = np.concatenate([rows, np.asarray(md5_rows, dtype=rows.dtype)])
    all_cols = np.concatenate([cols, np.asarray(md5_cols, dtype=cols.dtype)])
    graph = coo_matrix((np.ones(len(all_rows), dtype=np.int8), (all_rows, all_cols)), shape=(n, n))
    _, group_ids = connected_components(graph, directed=False)
    return group_ids.astype(np.int64)


def summarize_groups(group_ids: np.ndarray, labels: np.ndarray) -> Dict[str, int]:
    """Group statistics used to choose and report the threshold."""
    group_ids = np.asarray(group_ids)
    labels = np.asarray(labels)
    _, inverse, sizes = np.unique(group_ids, return_inverse=True, return_counts=True)
    conflicting = sum(
        1 for g in np.flatnonzero(sizes > 1) if len(np.unique(labels[inverse == g])) > 1
    )
    return {
        "n_groups": int(len(sizes)),
        "n_singletons": int(np.sum(sizes == 1)),
        "images_in_multi_groups": int(np.sum(sizes[sizes > 1])),
        "largest_group": int(sizes.max()) if len(sizes) else 0,
        "label_conflicting_groups": int(conflicting),
    }


def threshold_sweep(
    hashes: np.ndarray,
    md5s: Sequence[str],
    labels: np.ndarray,
    thresholds: Iterable[int],
    dist: Optional[np.ndarray] = None,
) -> List[Dict[str, int]]:
    """Group statistics for each candidate Hamming threshold."""
    if dist is None:
        dist = hamming_matrix(hashes)
    nn = dist.astype(np.int16) + np.eye(len(dist), dtype=np.int16) * 1000
    nearest = nn.min(axis=1)
    sweep = []
    for t in thresholds:
        groups = group_by_similarity(hashes, md5s, t, dist=dist)
        row = {"threshold": int(t), "images_with_neighbor": int(np.sum(nearest <= t))}
        row.update(summarize_groups(groups, labels))
        sweep.append(row)
    return sweep
