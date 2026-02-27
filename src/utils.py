"""
Grid utilities, visualization helpers, and common functions.
"""

import math
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def compute_grid_dimensions(n_images: int) -> tuple[int, int]:
    """
    Auto-detect optimal grid dimensions (rows, cols) for n images.
    Finds factors closest to sqrt(n) for a near-square grid.

    Returns:
        (rows, cols) tuple
    """
    if n_images <= 0:
        raise ValueError(f"Invalid number of images: {n_images}")

    sqrt_n = math.isqrt(n_images)

    # Find the factor pair closest to square
    best_rows, best_cols = 1, n_images
    for r in range(sqrt_n, 0, -1):
        if n_images % r == 0:
            best_rows = r
            best_cols = n_images // r
            break

    # Prefer wider grids (more cols than rows) — typical for microscopy scanning
    if best_rows > best_cols:
        best_rows, best_cols = best_cols, best_rows

    logger.info(f"Auto-detected grid: {best_rows} rows × {best_cols} cols = {n_images} tiles")
    return best_rows, best_cols


def grid_position(index: int, n_cols: int) -> tuple[int, int]:
    """Convert linear index to (row, col) position in grid."""
    return divmod(index, n_cols)


def get_neighbor_pairs(n_rows: int, n_cols: int) -> list[tuple[int, int]]:
    """
    Generate list of adjacent (neighbor) tile pairs in the grid.
    Only horizontal and vertical neighbors — no diagonals.

    Returns:
        List of (idx_a, idx_b) tuples
    """
    pairs = []
    for r in range(n_rows):
        for c in range(n_cols):
            idx = r * n_cols + c
            # Right neighbor
            if c + 1 < n_cols:
                pairs.append((idx, idx + 1))
            # Bottom neighbor
            if r + 1 < n_rows:
                pairs.append((idx, idx + n_cols))
    return pairs


def get_feature_candidate_pairs(
    n_images: int,
    approx_cols: int,
    h_radius: int = 4,
    v_radius: int = 4,
) -> list[tuple[int, int]]:
    """
    Generate candidate neighbor pairs with an expanded radius search.
    Crucial for feature-based matching when physical datasets have missing files / skips.

    Args:
        n_images: Total number of sequential items available
        approx_cols: Expected visual grid width (used to guess row offsets)
        h_radius: Horizontal search radius
        v_radius: Vertical row search radius

    Returns:
        List of (idx_a, idx_b) tuples
    """
    pairs = set()
    for i in range(n_images):
        # Scan horizontal neighbors ahead (e.g., skips physical holes)
        for h in range(1, h_radius + 1):
            if i + h < n_images:
                pairs.add((i, i + h))
                
        # Scan vertical neighbors in the row(s) below (e.g., skips multiple holes)
        for v_offset in range(-v_radius, v_radius + 1):
            j = i + approx_cols + v_offset
            if i < j < n_images:
                pairs.add((i, j))
                
    return sorted(list(pairs))


def load_image(path: Path, max_dim: Optional[int] = None) -> np.ndarray:
    """
    Load an image in BGR, optionally resize if any dimension exceeds max_dim.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Path is not a file: {path}")

    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    if max_dim is not None:
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    return img


def load_image_rgb(path: Path, max_dim: Optional[int] = None) -> np.ndarray:
    """Load an image in RGB format."""
    img = load_image(path, max_dim)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_image(img: np.ndarray, path: Path, quality: int = 95) -> None:
    """Save image to disk (BGR expected)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in ('.jpg', '.jpeg'):
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    elif path.suffix.lower() == '.png':
        cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        cv2.imwrite(str(path), img)
    logger.info(f"Saved: {path} ({img.shape[1]}×{img.shape[0]})")


def create_visualization(
    mosaic: np.ndarray,
    title: str = "Stitched Mosaic",
    max_display: int = 2000,
) -> np.ndarray:
    """Create a visualization-friendly version of the mosaic."""
    h, w = mosaic.shape[:2]
    if max(h, w) > max_display:
        scale = max_display / max(h, w)
        mosaic = cv2.resize(mosaic, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    return mosaic


def overlap_region(
    img_shape: tuple[int, int],
    direction: str,
    overlap_ratio: float = 0.3,
) -> tuple[int, int, int, int]:
    """
    Calculate the overlap region coordinates for feature matching.

    Args:
        img_shape: (height, width) of the image
        direction: 'right' or 'bottom' — which edge to extract
        overlap_ratio: fraction of image dimension to use as overlap

    Returns:
        (y_start, y_end, x_start, x_end) crop coordinates
    """
    h, w = img_shape
    if direction == "right":
        x_start = int(w * (1 - overlap_ratio))
        return 0, h, x_start, w
    elif direction == "left":
        x_end = int(w * overlap_ratio)
        return 0, h, 0, x_end
    elif direction == "bottom":
        y_start = int(h * (1 - overlap_ratio))
        return y_start, h, 0, w
    elif direction == "top":
        y_end = int(h * overlap_ratio)
        return 0, y_end, 0, w
    else:
        raise ValueError(f"Unknown direction: {direction}")
