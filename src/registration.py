"""
Registration module: Homography estimation with MAGSAC++ and global alignment
via incremental composition for grid-based tile stitching.
"""

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def estimate_homography(
    pts_src: np.ndarray,
    pts_dst: np.ndarray,
    method: int = cv2.USAC_MAGSAC,
    reproj_threshold: float = 5.0,
    max_iters: int = 10000,
    confidence: float = 0.999,
) -> Optional[np.ndarray]:
    """
    Estimate homography from source to destination points using MAGSAC++.

    MAGSAC++ (2020) is superior to RANSAC:
    - No manual threshold needed (self-adapting)
    - Higher inlier ratio
    - Better for noisy correspondences (microscopy)

    Args:
        pts_src: Source points (N, 2)
        pts_dst: Destination points (N, 2)
        method: OpenCV robust estimation method (USAC_MAGSAC recommended)
        reproj_threshold: Maximum reprojection error
        max_iters: Maximum RANSAC iterations
        confidence: Confidence level

    Returns:
        3×3 homography matrix, or None if estimation fails
    """
    if len(pts_src) < 4 or len(pts_dst) < 4:
        logger.warning(f"Insufficient points for homography: {len(pts_src)}")
        return None

    pts_src = np.float64(pts_src).reshape(-1, 1, 2)
    pts_dst = np.float64(pts_dst).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        pts_src, pts_dst,
        method=method,
        ransacReprojThreshold=reproj_threshold,
        maxIters=max_iters,
        confidence=confidence,
    )

    if H is None:
        logger.warning("Homography estimation failed")
        return None

    inlier_count = int(mask.sum()) if mask is not None else 0
    inlier_ratio = inlier_count / len(pts_src) if len(pts_src) > 0 else 0
    logger.info(f"Homography: {inlier_count}/{len(pts_src)} inliers ({inlier_ratio:.1%})")

    # Validate homography — reject degenerate transforms
    if not _is_valid_homography(H):
        logger.warning("Degenerate homography detected, rejecting")
        return None

    return H


def _is_valid_homography(H: np.ndarray, det_range: tuple = (0.1, 10.0)) -> bool:
    """
    Validate that a homography is geometrically reasonable.
    Rejects extreme scaling, flipping, or projective distortion.
    """
    det = np.linalg.det(H[:2, :2])
    if det < det_range[0] or det > det_range[1]:
        return False

    # Check for NaN/Inf
    if not np.isfinite(H).all():
        return False

    return True


def estimate_affine(
    pts_src: np.ndarray,
    pts_dst: np.ndarray,
    method: int = cv2.LMEDS,
) -> Optional[np.ndarray]:
    """
    Estimate a partial 2D affine transformation (translation + rotation + uniform scale).
    Prevents severe perspective distortion in very large grid mosaics.
    """
    if len(pts_src) < 3 or len(pts_dst) < 3:
        logger.warning(f"Insufficient points for affine: {len(pts_src)}")
        return None

    pts_src = np.float64(pts_src).reshape(-1, 1, 2)
    pts_dst = np.float64(pts_dst).reshape(-1, 1, 2)

    M, mask = cv2.estimateAffinePartial2D(
        pts_src, pts_dst, method=method
    )

    if M is None:
        logger.warning("Affine estimation failed")
        return None

    H = np.eye(3, dtype=np.float64)
    H[:2, :] = M

    inlier_count = int(mask.sum()) if mask is not None else 0
    inlier_ratio = inlier_count / len(pts_src) if len(pts_src) > 0 else 0
    logger.info(f"Affine: {inlier_count}/{len(pts_src)} inliers ({inlier_ratio:.1%})")

    return H


def estimate_translation(
    pts_src: np.ndarray,
    pts_dst: np.ndarray,
) -> Optional[np.ndarray]:
    """
    Estimate a pure translation model (no rotation/scale).
    More stable for microscopy grids where tiles are near-perfectly aligned.
    """
    if len(pts_src) < 1:
        return None

    # Median translation (robust to outliers)
    dx = np.median(pts_dst[:, 0] - pts_src[:, 0])
    dy = np.median(pts_dst[:, 1] - pts_src[:, 1])

    H = np.eye(3, dtype=np.float64)
    H[0, 2] = dx
    H[1, 2] = dy

    # Reject absurd translations (e.g., > 10000 pixels) that would blow up the canvas
    if abs(dx) > 5000 or abs(dy) > 5000:
        logger.warning(f"Rejected massive translation jump: dx={dx:.1f}, dy={dy:.1f}")
        return None

    logger.info(f"Translation: dx={dx:.1f}, dy={dy:.1f}")
    return H


def compute_global_transforms(
    pairwise_H: dict[tuple[int, int], np.ndarray],
    n_tiles: int,
    n_rows: int,
    n_cols: int,
    anchor: int = 0,
    expected_grid_H: Optional[list[np.ndarray]] = None,
) -> list[np.ndarray]:
    """
    Compute global transforms for each tile by chaining pairwise homographies
    from the anchor tile (top-left by default).

    Uses a BFS traversal from the anchor to ensure each tile is connected.

    Args:
        pairwise_H: Dict mapping (i, j) → H that warps tile i into tile j's frame
        n_tiles: Total number of tiles
        n_rows: Grid rows
        n_cols: Grid columns
        anchor: Index of the anchor/reference tile
        expected_grid_H: Optional list of fallback transforms for unconnected tiles

    Returns:
        List of 3×3 transforms, one per tile (anchor gets identity)
    """
    from collections import deque

    global_H = [None] * n_tiles
    global_H[anchor] = np.eye(3, dtype=np.float64)

    # Build adjacency
    adjacency: dict[int, list[tuple[int, np.ndarray]]] = {i: [] for i in range(n_tiles)}
    for (i, j), H in pairwise_H.items():
        adjacency[j].append((i, H))       # H: i → j, so to get i's global = j_global @ H
        H_inv = np.linalg.inv(H)
        adjacency[i].append((j, H_inv))   # H_inv: j → i

    # BFS from anchor
    queue = deque([anchor])
    visited = {anchor}

    while queue:
        current = queue.popleft()
        for neighbor, H_to_current in adjacency[current]:
            if neighbor not in visited:
                # global_H[neighbor] = global_H[current] @ H_to_current
                global_H[neighbor] = global_H[current] @ H_to_current
                visited.add(neighbor)
                queue.append(neighbor)

    # Check for unconnected tiles
    unconnected = [i for i in range(n_tiles) if global_H[i] is None]
    if unconnected:
        logger.warning(f"Unconnected tiles: {unconnected}. Using fallback positions.")
        # Fallback: estimate position from grid
        for idx in unconnected:
            if expected_grid_H is not None:
                global_H[idx] = expected_grid_H[idx].copy()
            else:
                r, c = divmod(idx, n_cols)
                global_H[idx] = np.eye(3, dtype=np.float64)
                # This is a rough estimate — actual offset depends on tile size
                global_H[idx][0, 2] = c * 500  # placeholder
                global_H[idx][1, 2] = r * 500

    return global_H


def compute_canvas_size(
    transforms: list[np.ndarray],
    tile_shape: tuple[int, int],
) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Compute the output canvas size and an offset transform to keep everything positive.

    Returns:
        (offset_matrix, (canvas_width, canvas_height))
    """
    h, w = tile_shape
    corners = np.float64([[0, 0], [w, 0], [w, h], [0, h]])

    all_x, all_y = [], []
    for H in transforms:
        if H is None:
            continue
        transformed = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H)
        transformed = transformed.reshape(-1, 2)
        all_x.extend(transformed[:, 0].tolist())
        all_y.extend(transformed[:, 1].tolist())

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)

    # Offset to make all coords positive
    offset = np.eye(3, dtype=np.float64)
    offset[0, 2] = -min_x
    offset[1, 2] = -min_y

    canvas_w = int(np.ceil(max_x - min_x))
    canvas_h = int(np.ceil(max_y - min_y))

    logger.info(f"Canvas size: {canvas_w}×{canvas_h}, offset: ({-min_x:.0f}, {-min_y:.0f})")
    return offset, (canvas_w, canvas_h)
