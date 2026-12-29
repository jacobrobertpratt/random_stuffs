"""Feature-based perceptual image hashing using HOG and random projections."""

from functools import lru_cache
import re

import numpy as np
from PIL import Image


IMAGE_SIZE = 128
CELL_SIZE = 16
ORIENTATION_BINS = 9
HASH_BITS = 128


def _hog_features(image: np.ndarray, color_order: str) -> np.ndarray:
    """Return a locally normalized histogram of oriented gradients."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError("image must be a uint8 NumPy array.")
    if image.size == 0:
        raise ValueError("image must not be empty.")
    if color_order not in ("RGB", "BGR"):
        raise ValueError("color_order must be RGB or BGR.")

    if image.ndim == 2:
        gray = Image.fromarray(image)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = image if color_order == "RGB" else image[:, :, ::-1]
        gray = Image.fromarray(rgb).convert("L")
    else:
        raise ValueError("Expected a grayscale or three-channel color image.")

    gray = gray.resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
    )
    pixels = np.asarray(gray, dtype=np.float32) / 255.0

    # Compute unsigned gradient orientations (0 to 180 degrees).
    gy, gx = np.gradient(pixels)
    magnitude = np.hypot(gx, gy)
    orientation = np.mod(np.arctan2(gy, gx), np.pi)
    position = orientation * (ORIENTATION_BINS / np.pi)

    # Distribute gradient magnitudes between adjacent orientation bins.
    lower = np.floor(position).astype(np.int32)
    fraction = position - lower
    upper = (lower + 1) % ORIENTATION_BINS
    lower %= ORIENTATION_BINS

    cells = IMAGE_SIZE // CELL_SIZE
    y, x = np.indices(pixels.shape)
    cell_index = (y // CELL_SIZE) * cells + x // CELL_SIZE
    base = cell_index * ORIENTATION_BINS
    size = cells * cells * ORIENTATION_BINS

    histogram = np.bincount(
        (base + lower).ravel(),
        weights=(magnitude * (1.0 - fraction)).ravel(),
        minlength=size,
    )
    histogram += np.bincount(
        (base + upper).ravel(),
        weights=(magnitude * fraction).ravel(),
        minlength=size,
    )
    histogram = histogram.reshape(cells, cells, ORIENTATION_BINS)

    # L2-Hys normalization over overlapping 2x2-cell blocks.
    blocks = []
    for row in range(cells - 1):
        for col in range(cells - 1):
            block = histogram[row:row + 2, col:col + 2].ravel()
            block = block / max(np.linalg.norm(block), 1e-8)
            block = np.minimum(block, 0.2)
            block = block / max(np.linalg.norm(block), 1e-8)
            blocks.append(block)

    return np.concatenate(blocks).astype(np.float32)


@lru_cache(maxsize=1)
def _projection_matrix(feature_count: int) -> np.ndarray:
    """Create the same fixed random hyperplanes on every run."""
    rng = np.random.Generator(np.random.PCG64(42))
    return rng.standard_normal((HASH_BITS, feature_count), dtype=np.float32)


def feature_hash(image: np.ndarray, *, color_order: str = "RGB") -> str:
    """Return a 128-bit feature hash as a 32-character hexadecimal string.

    Parameters
    ----------
    image : np.ndarray
        Grayscale (H,W) or color (H,W,3) uint8 image.
    color_order : str
        "RGB" for Pillow images or "BGR" for OpenCV color images.

    The hash is intended for approximate similarity, not cryptography.
    """
    features = _hog_features(image, color_order)
    projections = _projection_matrix(features.size) @ features
    bits = (projections > 0).astype(np.uint8)
    return np.packbits(bits, bitorder="big").tobytes().hex()


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Return the number of differing bits (0 to 128)."""
    pattern = rf"[0-9a-fA-F]{{{HASH_BITS // 4}}}"
    for value in (hash_a, hash_b):
        if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
            raise ValueError("Expected a 32-character hexadecimal hash.")
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def hash_similarity(hash_a: str, hash_b: str) -> float:
    """Return the fraction of matching bits, in the range [0, 1]."""
    return 1.0 - hamming_distance(hash_a, hash_b) / HASH_BITS
