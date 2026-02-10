"""
Core grid-based stitching engine for microscopy mosaic assembly.

Implements a two-phase stitching strategy optimized for microscope
tile scan datasets:

Phase 1 — Row stitching (horizontal)
    Images sorted by filename are grouped into rows. Each row is
    assembled left-to-right using feature-based alignment or
    direct placement fallback.

Phase 2 — Column stitching (vertical)
    Completed rows are stacked vertically with feature-based
    alignment between adjacent rows.

The grid approach is superior to global pairwise matching for
microscopy because:
1. Microscope stages move in known raster/snake patterns
2. Sequential tiles have significant overlap (typically 10-30%)
3. Grid structure avoids combinatorial explosion of N² pairwise
   comparisons

References
----------
- Preibisch et al., "Globally optimal stitching of tiled 3D
  microscopic image acquisitions", Bioinformatics 2009
- Chalfoun et al., "MIST: Accurate and Scalable Microscopy Image
  Stitching Tool", Scientific Reports 2017
"""

import math
import cv2
import numpy as np

from .feature_engine import create_detector, align_pair, MatchResult
from .blender import blend_images
from .logger import get_logger

log = get_logger("stitcher")


def auto_detect_grid(
    num_images: int,
    image_shape: tuple[int, ...] | None = None,
) -> tuple[int, int]:
    """Auto-detect grid dimensions (rows × cols) from image count.

    Tries to match the aspect ratio of image tiles to create a
    roughly square mosaic. Falls back to ceil(sqrt(N)) × cols.

    Parameters
    ----------
    num_images : int
        Total number of tile images.
    image_shape : tuple or None
        Shape of a single tile (h, w, ...) for aspect ratio hint.

    Returns
    -------
    tuple of (int, int)
        (rows, cols) grid dimensions.
    """
    if num_images <= 0:
        return (0, 0)

    sqrt_n = math.sqrt(num_images)
    cols = math.ceil(sqrt_n)

    if image_shape is not None and len(image_shape) >= 2:
        tile_h, tile_w = image_shape[:2]
        aspect = tile_w / tile_h if tile_h > 0 else 1.0
        cols = max(1, round(sqrt_n * math.sqrt(aspect)))

    rows = math.ceil(num_images / cols)

    log.info(
        "Auto-detected grid: %d×%d (%d tiles, %d cells)",
        rows, cols, num_images, rows * cols,
    )
    return (rows, cols)


def arrange_grid(
    images: list[np.ndarray],
    rows: int,
    cols: int,
    scan_direction: str = "raster",
) -> list[list[np.ndarray]]:
    """Arrange images into a 2D grid based on scan pattern.

    Parameters
    ----------
    images : list of np.ndarray
        Sorted tile images.
    rows : int
        Number of grid rows.
    cols : int
        Number of grid columns.
    scan_direction : str
        'raster' (all rows left-to-right) or
        'snake' (alternating direction per row).

    Returns
    -------
    list of list of np.ndarray
        2D grid[row][col] of images.
    """
    grid = []
    idx = 0

    for r in range(rows):
        row_images = []
        for c in range(cols):
            if idx < len(images):
                row_images.append(images[idx])
                idx += 1
            # else: row may be incomplete (last row)

        # Snake pattern: reverse odd rows
        if scan_direction == "snake" and r % 2 == 1:
            row_images.reverse()

        grid.append(row_images)
        log.debug("Row %d: %d tiles", r, len(row_images))

    log.info(
        "Grid arranged: %d rows × %d cols (%s pattern)",
        rows, cols, scan_direction,
    )
    return grid


def stitch_row(
    row_images: list[np.ndarray],
    detector: cv2.Feature2D,
    method: str = "orb",
    ratio: float = 0.75,
    min_matches: int = 10,
    ransac_thresh: float = 5.0,
    blend_mode: str = "multiband",
    blend_bands: int = 5,
    align_mode: str = "homography",
    overlap_pct: float = 0.15,
) -> tuple[np.ndarray | None, list[float]]:
    """Stitch a single row of tiles left-to-right.

    Uses feature-based alignment when possible, falls back to
    direct placement based on estimated overlap.

    Parameters
    ----------
    row_images : list of np.ndarray
        Tiles for this row, in left-to-right order.
    detector : cv2.Feature2D
        Feature detector instance.
    method : str
        Feature detector method name.
    ratio : float
        Lowe's ratio threshold.
    min_matches : int
        Minimum matches for valid alignment.
    ransac_thresh : float
        RANSAC threshold.
    blend_mode : str
        Blending method.
    blend_bands : int
        Number of Laplacian pyramid bands.

    Returns
    -------
    tuple
        (stitched_row_image, list_of_reproj_errors)
    """
    if not row_images:
        return None, []

    if len(row_images) == 1:
        return row_images[0].copy(), []

    # Start with the first tile
    result = row_images[0].copy()
    errors = []

    for i in range(1, len(row_images)):
        next_tile = row_images[i]
        log.debug("Stitching row tile %d → %d", i - 1, i)

        # Try feature-based alignment
        match_result = align_pair(
            result, next_tile, detector,
            method=method, ratio=ratio,
            min_matches=min_matches, ransac_thresh=ransac_thresh,
            align_mode=align_mode,
        )

        if match_result.success and match_result.homography is not None:
            result = _warp_and_blend(
                result, next_tile, match_result.homography,
                blend_mode=blend_mode, blend_bands=blend_bands,
            )
            errors.append(match_result.avg_reproj_error)
            log.debug(
                "Feature-aligned tile %d (error=%.2fpx, inliers=%d)",
                i, match_result.avg_reproj_error, match_result.num_inliers,
            )
        else:
            # Fallback: direct horizontal placement with estimated 15% overlap
            result = _place_horizontal(result, next_tile, overlap_pct=overlap_pct)
            errors.append(float("inf"))
            log.debug("Fallback placement for tile %d (feature matching failed)", i)

    return result, errors


def stitch_columns(
    row_strips: list[np.ndarray],
    detector: cv2.Feature2D,
    method: str = "orb",
    ratio: float = 0.75,
    min_matches: int = 10,
    ransac_thresh: float = 5.0,
    blend_mode: str = "multiband",
    blend_bands: int = 5,
    align_mode: str = "homography",
    overlap_pct: float = 0.15,
) -> tuple[np.ndarray | None, list[float]]:
    """Stack stitched rows vertically to form the final mosaic.

    Parameters
    ----------
    row_strips : list of np.ndarray
        Completed row strips from stitch_row().
    detector, method, ratio, min_matches, ransac_thresh :
        Feature matching parameters.
    blend_mode, blend_bands :
        Blending parameters.

    Returns
    -------
    tuple
        (final_mosaic, list_of_reproj_errors)
    """
    if not row_strips:
        return None, []

    if len(row_strips) == 1:
        return row_strips[0].copy(), []

    result = row_strips[0].copy()
    errors = []

    for i in range(1, len(row_strips)):
        next_row = row_strips[i]
        log.info("Stacking row %d → %d", i - 1, i)

        # Try feature-based vertical alignment
        match_result = align_pair(
            result, next_row, detector,
            method=method, ratio=ratio,
            min_matches=min_matches, ransac_thresh=ransac_thresh,
            align_mode=align_mode,
        )

        if match_result.success and match_result.homography is not None:
            result = _warp_and_blend(
                result, next_row, match_result.homography,
                blend_mode=blend_mode, blend_bands=blend_bands,
            )
            errors.append(match_result.avg_reproj_error)
            log.info(
                "Feature-aligned row %d (error=%.2fpx, inliers=%d)",
                i, match_result.avg_reproj_error, match_result.num_inliers,
            )
        else:
            # Fallback: direct vertical placement with estimated 15% overlap
            result = _place_vertical(result, next_row, overlap_pct=overlap_pct)
            errors.append(float("inf"))
            log.info("Fallback vertical placement for row %d", i)

    return result, errors


def stitch_mosaic(
    images: list[np.ndarray],
    grid_cols: int | None = None,
    scan_direction: str = "raster",
    feature_method: str = "orb",
    max_features: int = 5000,
    match_ratio: float = 0.75,
    min_matches: int = 10,
    ransac_thresh: float = 5.0,
    blend_mode: str = "multiband",
    blend_bands: int = 5,
    align_mode: str = "homography",
    overlap_pct: float = 0.15,
) -> tuple[np.ndarray | None, list[float]]:
    """Full mosaic stitching pipeline.

    Orchestrates grid arrangement, row stitching, and vertical assembly.

    Parameters
    ----------
    images : list of np.ndarray
        All preprocessed tile images in scan order.
    grid_cols : int or None
        Number of grid columns. Auto-detected if None.
    scan_direction : str
        'raster' or 'snake'.
    feature_method : str
        'orb' or 'sift'.
    max_features : int
        Max features per tile.
    match_ratio : float
        Lowe's ratio threshold.
    min_matches : int
        Minimum matches for valid alignment.
    ransac_thresh : float
        RANSAC threshold.
    blend_mode : str
        'multiband', 'linear', or 'none'.
    blend_bands : int
        Laplacian pyramid levels.

    Returns
    -------
    tuple
        (final_mosaic, all_reproj_errors)
    """
    if not images:
        log.error("No images provided!")
        return None, []

    log.info("=" * 60)
    log.info("MOSAIC STITCHING — %d tiles", len(images))
    log.info("=" * 60)

    # --- Auto-detect grid if needed ---
    if grid_cols is None:
        rows, cols = auto_detect_grid(len(images), images[0].shape)
    else:
        cols = grid_cols
        rows = math.ceil(len(images) / cols)
        log.info("User-specified grid: %d×%d", rows, cols)

    # --- Arrange into grid ---
    grid = arrange_grid(images, rows, cols, scan_direction)

    # --- Create feature detector ---
    detector = create_detector(feature_method, max_features)

    # --- Phase 1: Stitch rows ---
    log.info("--- PHASE 1: Row Stitching (%d rows) ---", len(grid))
    row_strips = []
    all_errors = []

    for r, row_imgs in enumerate(grid):
        if not row_imgs:
            continue
        log.info("Stitching row %d (%d tiles)...", r, len(row_imgs))
        strip, row_errors = stitch_row(
            row_imgs, detector,
            method=feature_method, ratio=match_ratio,
            min_matches=min_matches, ransac_thresh=ransac_thresh,
            blend_mode=blend_mode, blend_bands=blend_bands,
            align_mode=align_mode, overlap_pct=overlap_pct,
        )
        if strip is not None:
            row_strips.append(strip)
            all_errors.extend(row_errors)
            log.info("Row %d complete: %dx%d", r, strip.shape[1], strip.shape[0])

    if not row_strips:
        log.error("No rows were stitched successfully!")
        return None, all_errors

    # --- Phase 2: Stack rows vertically ---
    log.info("--- PHASE 2: Vertical Assembly (%d rows) ---", len(row_strips))
    mosaic, col_errors = stitch_columns(
        row_strips, detector,
        method=feature_method, ratio=match_ratio,
        min_matches=min_matches, ransac_thresh=ransac_thresh,
        blend_mode=blend_mode, blend_bands=blend_bands,
        align_mode=align_mode, overlap_pct=overlap_pct,
    )
    all_errors.extend(col_errors)

    if mosaic is not None:
        log.info(
            "MOSAIC COMPLETE: %d×%d pixels (%.1f MP)",
            mosaic.shape[1], mosaic.shape[0],
            (mosaic.shape[1] * mosaic.shape[0]) / 1e6,
        )

    return mosaic, all_errors


# ── Internal helpers ─────────────────────────────────────────────


def _warp_and_blend(
    base: np.ndarray,
    tile: np.ndarray,
    H: np.ndarray,
    blend_mode: str = "multiband",
    blend_bands: int = 5,
) -> np.ndarray:
    """Warp tile onto base using homography and blend.

    Computes the output canvas size to accommodate both images,
    warps the tile, and blends the overlapping region.
    """
    h_base, w_base = base.shape[:2]
    h_tile, w_tile = tile.shape[:2]

    # Corners of the tile in its own coordinate system
    corners_tile = np.float32([
        [0, 0], [w_tile, 0], [w_tile, h_tile], [0, h_tile],
    ]).reshape(-1, 1, 2)

    # Transform tile corners to base coordinate system
    corners_transformed = cv2.perspectiveTransform(corners_tile, H)

    # Corners of the base
    corners_base = np.float32([
        [0, 0], [w_base, 0], [w_base, h_base], [0, h_base],
    ]).reshape(-1, 1, 2)

    # Combined bounding box
    all_corners = np.concatenate([corners_base, corners_transformed], axis=0)
    x_min, y_min = np.int32(all_corners.min(axis=0).ravel())
    x_max, y_max = np.int32(all_corners.max(axis=0).ravel())

    # Clamp canvas size to prevent memory explosion
    canvas_w = min(x_max - x_min, 65000)
    canvas_h = min(y_max - y_min, 65000)

    if canvas_w <= 0 or canvas_h <= 0:
        log.warning("Invalid canvas dimensions — returning base")
        return base

    # Translation matrix to shift everything into positive coordinates
    translation = np.array([
        [1, 0, -x_min],
        [0, 1, -y_min],
        [0, 0, 1],
    ], dtype=np.float64)

    # Warp tile
    H_translated = translation @ H
    warped_tile = cv2.warpPerspective(tile, H_translated, (canvas_w, canvas_h))

    # Place base on canvas
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    base_x = max(0, -x_min)
    base_y = max(0, -y_min)

    # Ensure we don't exceed canvas bounds
    bh = min(h_base, canvas_h - base_y)
    bw = min(w_base, canvas_w - base_x)
    if bh <= 0 or bw <= 0:
        log.warning("Base doesn't fit on canvas — returning base")
        return base

    canvas[base_y:base_y + bh, base_x:base_x + bw] = base[:bh, :bw]

    # Blend
    result = blend_images(
        canvas, warped_tile,
        mode=blend_mode, num_bands=blend_bands,
    )

    return result


def _place_horizontal(
    base: np.ndarray,
    tile: np.ndarray,
    overlap_pct: float = 0.15,
) -> np.ndarray:
    """Place tile to the right of base with estimated overlap (fallback)."""
    h_base, w_base = base.shape[:2]
    h_tile, w_tile = tile.shape[:2]

    overlap_px = int(w_tile * overlap_pct)
    new_w = w_base + w_tile - overlap_px
    new_h = max(h_base, h_tile)

    canvas = np.zeros((new_h, new_w, 3), dtype=np.uint8)
    canvas[:h_base, :w_base] = base

    # Simple alpha blend in overlap region
    x_start = w_base - overlap_px
    for x in range(overlap_px):
        alpha = x / max(overlap_px, 1)
        col_base = canvas[:h_tile, x_start + x].astype(np.float32)
        col_tile = tile[:, x].astype(np.float32)
        canvas[:h_tile, x_start + x] = (
            col_base * (1 - alpha) + col_tile * alpha
        ).astype(np.uint8)

    # Non-overlapping part
    canvas[:h_tile, w_base:] = tile[:, overlap_px:]

    return canvas


def _place_vertical(
    base: np.ndarray,
    row: np.ndarray,
    overlap_pct: float = 0.15,
) -> np.ndarray:
    """Place row below base with estimated vertical overlap (fallback)."""
    h_base, w_base = base.shape[:2]
    h_row, w_row = row.shape[:2]

    overlap_px = int(h_row * overlap_pct)
    new_h = h_base + h_row - overlap_px
    new_w = max(w_base, w_row)

    canvas = np.zeros((new_h, new_w, 3), dtype=np.uint8)
    canvas[:h_base, :w_base] = base

    # Simple alpha blend in overlap region
    y_start = h_base - overlap_px
    for y in range(overlap_px):
        alpha = y / max(overlap_px, 1)
        row_base = canvas[y_start + y, :w_row].astype(np.float32)
        row_tile = row[y, :].astype(np.float32)
        canvas[y_start + y, :w_row] = (
            row_base * (1 - alpha) + row_tile * alpha
        ).astype(np.uint8)

    # Non-overlapping part
    canvas[h_base:, :w_row] = row[overlap_px:, :]

    return canvas
