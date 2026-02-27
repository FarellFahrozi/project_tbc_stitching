"""
Preprocessing module: image loading, CLAHE enhancement, exposure normalization,
and auto grid detection from file naming conventions.
"""

import logging
import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .utils import compute_grid_dimensions

logger = logging.getLogger(__name__)


def apply_clahe(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to enhance local contrast — critical for microscopy images.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def normalize_exposure(images: list[np.ndarray]) -> list[np.ndarray]:
    """
    Normalize exposure across all tile images using histogram matching.
    Uses the median-brightness image as reference.
    """
    if not images:
        return images

    # Compute mean brightness for each image
    brightnesses = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightnesses.append(np.mean(gray))

    # Use the image closest to median brightness as reference
    median_brightness = np.median(brightnesses)
    ref_idx = int(np.argmin(np.abs(np.array(brightnesses) - median_brightness)))
    ref_img = images[ref_idx]

    logger.info(f"Reference image for exposure: index {ref_idx} (brightness={brightnesses[ref_idx]:.1f})")

    # Match histograms to reference
    normalized = []
    for i, img in enumerate(images):
        if i == ref_idx:
            normalized.append(img.copy())
            continue

        # Per-channel histogram matching
        result = np.zeros_like(img)
        for c in range(3):
            result[:, :, c] = _match_histogram_channel(
                img[:, :, c], ref_img[:, :, c]
            )
        normalized.append(result)

    return normalized


def _match_histogram_channel(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Match histogram of a single channel to a reference."""
    src_hist, _ = np.histogram(source.flatten(), 256, [0, 256])
    ref_hist, _ = np.histogram(reference.flatten(), 256, [0, 256])

    src_cdf = src_hist.cumsum()
    ref_cdf = ref_hist.cumsum()

    # Normalize CDFs
    src_cdf = src_cdf / src_cdf[-1]
    ref_cdf = ref_cdf / ref_cdf[-1]

    # Create lookup table
    lookup = np.zeros(256, dtype=np.uint8)
    for src_val in range(256):
        # Find the closest matching value in reference CDF
        diff = np.abs(ref_cdf - src_cdf[src_val])
        lookup[src_val] = np.argmin(diff)

    return lookup[source]


def white_balance(img: np.ndarray) -> np.ndarray:
    """
    Simple white balance using gray world assumption.
    """
    result = img.copy().astype(np.float32)
    avg_b = np.mean(result[:, :, 0])
    avg_g = np.mean(result[:, :, 1])
    avg_r = np.mean(result[:, :, 2])
    avg_all = (avg_b + avg_g + avg_r) / 3.0

    result[:, :, 0] *= avg_all / (avg_b + 1e-6)
    result[:, :, 1] *= avg_all / (avg_g + 1e-6)
    result[:, :, 2] *= avg_all / (avg_r + 1e-6)

    return np.clip(result, 0, 255).astype(np.uint8)


def denoise_image(img: np.ndarray, strength: int = 5) -> np.ndarray:
    """Apply non-local means denoising — good for microscopy noise."""
    return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)


def sort_tile_files(folder: Path) -> list[Path]:
    """
    Sort tile image files by their natural numeric order.
    Supports naming like IMG_4732.JPG, tile_001.png, etc.
    """
    extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
    files = [
        f for f in sorted(folder.iterdir())
        if f.is_file() and f.suffix.lower() in extensions
    ]

    # Natural sort by extracting numbers from filename
    def natural_key(path: Path) -> list:
        parts = re.split(r'(\d+)', path.stem)
        return [int(p) if p.isdigit() else p.lower() for p in parts]

    files.sort(key=natural_key)
    return files


def load_tile_set(
    folder: Path,
    apply_enhancement: bool = True,
    apply_denoise: bool = False,
    max_dim: Optional[int] = None,
) -> tuple[list[np.ndarray], list[Path], tuple[int, int]]:
    """
    Load all tile images from a folder, apply preprocessing, and auto-detect grid.

    Args:
        folder: Path to folder containing tile images
        apply_enhancement: Whether to apply CLAHE + white balance
        apply_denoise: Whether to apply denoising
        max_dim: Maximum dimension for resizing (None = full res)

    Returns:
        (images, file_paths, (n_rows, n_cols))
    """
    files = sort_tile_files(folder)
    if not files:
        raise FileNotFoundError(f"No image files found in {folder}")

    # Explicit threshold constraint: if between 300 and 320, enforce exactly 300
    if 300 <= len(files) <= 320:
        logger.info(f"Dataset contains {len(files)} items. Truncating to 300 to enforce standard grid.")
        files = files[:300]

    n_images = len(files)
    n_rows, n_cols = compute_grid_dimensions(n_images)

    logger.info(f"Loading {n_images} tiles from {folder.name}")

    images = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            logger.warning(f"Failed to load: {f.name}, skipping")
            continue

        if max_dim is not None:
            h, w = img.shape[:2]
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        if apply_enhancement:
            img = white_balance(img)
            img = apply_clahe(img)

        if apply_denoise:
            img = denoise_image(img)

        images.append(img)

    # Normalize exposure across all tiles
    if apply_enhancement and len(images) > 1:
        images = normalize_exposure(images)

    logger.info(f"Loaded {len(images)} tiles, grid: {n_rows}×{n_cols}")
    return images, files, (n_rows, n_cols)
