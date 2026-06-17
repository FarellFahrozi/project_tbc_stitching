"""
Preprocessing module: image loading, CLAHE enhancement, exposure normalization,
and auto grid detection from file naming conventions.
"""

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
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

    # Precompute the reference CDF per channel ONCE. The old code recomputed
    # it inside _match_histogram_channel for every (tile × channel) — ~900 full
    # histogram passes for a 300-tile set.
    ref_cdfs = [_channel_cdf(ref_img[:, :, c]) for c in range(3)]

    # Match histograms IN PLACE. Building a second `normalized` list held a
    # full duplicate of the entire dataset in RAM (≈ another 6 GB for 300
    # full-res tiles) at the load→normalize boundary. Overwriting each tile's
    # channels keeps peak memory flat.
    for i, img in enumerate(images):
        if i == ref_idx:
            continue
        for c in range(3):
            img[:, :, c] = _match_histogram_channel(img[:, :, c], ref_cdf=ref_cdfs[c])

    return images


def _channel_cdf(channel: np.ndarray) -> np.ndarray:
    """Normalized cumulative histogram (CDF) of a single uint8 channel."""
    hist, _ = np.histogram(channel.flatten(), 256, [0, 256])
    cdf = hist.cumsum().astype(np.float64)
    total = cdf[-1] if cdf[-1] > 0 else 1.0
    return cdf / total


def _match_histogram_channel(
    source: np.ndarray,
    reference: Optional[np.ndarray] = None,
    ref_cdf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Match histogram of a single channel to a reference.

    Pass either `reference` (the channel to match to) or a precomputed
    `ref_cdf` (normalized reference CDF) — the latter avoids recomputing the
    reference histogram on every call.
    """
    src_hist, _ = np.histogram(source.flatten(), 256, [0, 256])
    src_cdf = src_hist.cumsum().astype(np.float64)
    src_total = src_cdf[-1] if src_cdf[-1] > 0 else 1.0
    src_cdf /= src_total

    if ref_cdf is None:
        ref_cdf = _channel_cdf(reference)

    # Vectorized nearest-CDF lookup. For each src_val we want
    # argmin |ref_cdf[j] - src_cdf[src_val]|. searchsorted gives the
    # insertion index; the nearest value is either at that index or
    # immediately to its left, so we compare both.
    right = np.searchsorted(ref_cdf, src_cdf)
    right = np.clip(right, 0, 255)
    left = np.maximum(right - 1, 0)
    right_diff = np.abs(ref_cdf[right] - src_cdf)
    left_diff = np.abs(ref_cdf[left] - src_cdf)
    lookup = np.where(left_diff < right_diff, left, right).astype(np.uint8)

    return cv2.LUT(source, lookup)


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

    def _load_one(f: Path) -> Optional[np.ndarray]:
        img = cv2.imread(str(f))
        if img is None:
            logger.warning(f"Failed to load: {f.name}, skipping")
            return None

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

        return img

    # Parallel I/O + per-tile preprocessing. cv2 ops release the GIL,
    # so threading gives a real speedup on tile sets >50 images.
    # Order is preserved by ThreadPoolExecutor.map.
    n_workers = min(8, max(1, (os.cpu_count() or 4)))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        loaded = list(ex.map(_load_one, files))

    images = [img for img in loaded if img is not None]

    # Normalize exposure across all tiles
    if apply_enhancement and len(images) > 1:
        images = normalize_exposure(images)

    logger.info(f"Loaded {len(images)} tiles, grid: {n_rows}×{n_cols}")
    return images, files, (n_rows, n_cols)
