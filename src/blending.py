"""
Blending module: Multi-band Laplacian pyramid blending + linear feathering.
Produces seamless transitions between overlapping tiles.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def create_weight_map(shape: tuple[int, int], border_width: int = 60) -> np.ndarray:
    """
    Create a distance-based weight map for feathering.
    Weights are 1.0 in the center and fall off smoothly toward the edges.
    """
    h, w = shape
    
    y, x = np.indices((h, w))
    
    # Distance to each edge
    dist_left = x
    dist_right = (w - 1) - x
    dist_top = y
    dist_bottom = (h - 1) - y
    
    # Minimum distance to any edge
    min_dist = np.minimum(np.minimum(dist_left, dist_right), 
                          np.minimum(dist_top, dist_bottom))
    
    # Normalize by border_width
    weight = np.clip(min_dist / border_width, 0, 1).astype(np.float32)
    
    # Optional: apply a smooth step function (3x^2 - 2x^3) for smoother transition
    weight = 3 * weight**2 - 2 * weight**3
    
    return weight


def linear_blend(canvas: np.ndarray, warped: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """
    Blend a warped tile onto the canvas using linear (feathered) blending.

    Args:
        canvas: Current mosaic (float32, BGR)
        warped: Warped tile on canvas-sized image (float32, BGR)
        weight: Weight map for the warped tile (float32, [0,1])

    Returns:
        Updated canvas
    """
    # Mask of non-zero pixels in warped image (dilated to close gaps)
    kernel = np.ones((3, 3), np.uint8)
    warped_mask = (np.sum(warped, axis=2) > 0).astype(np.uint8)
    warped_mask = cv2.dilate(warped_mask, kernel, iterations=1).astype(np.float32)
    
    weight_3d = (weight * warped_mask)[:, :, np.newaxis]

    # Mask of existing canvas content
    canvas_mask = (np.sum(canvas, axis=2) > 0).astype(np.uint8)
    canvas_mask = cv2.dilate(canvas_mask, kernel, iterations=1).astype(np.float32)[:, :, np.newaxis]

    # Where both have content → blend; where only one has content → use that
    overlap = (canvas_mask[:, :, 0] > 0) & (warped_mask > 0)

    result = canvas.copy()

    # Non-overlap: just paste
    new_only = (warped_mask > 0) & (~overlap)
    result[new_only] = warped[new_only]

    # Overlap: weighted blend
    if overlap.any():
        w = weight_3d[overlap]
        # Normalize weights
        canvas_w = 1.0 - w
        total = w + canvas_w
        total[total == 0] = 1.0

        result[overlap] = (
            canvas[overlap] * canvas_w / total +
            warped[overlap] * w / total
        )

    return result


def _build_gaussian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    """Build a Gaussian pyramid."""
    pyramid = [img.copy()]
    for _ in range(levels):
        img = cv2.pyrDown(img)
        pyramid.append(img)
    return pyramid


def _build_laplacian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    """Build a Laplacian pyramid from a Gaussian pyramid."""
    gaussian = _build_gaussian_pyramid(img, levels)
    laplacian = []
    for i in range(levels):
        h, w = gaussian[i].shape[:2]
        expanded = cv2.pyrUp(gaussian[i + 1], dstsize=(w, h))
        lap = cv2.subtract(gaussian[i], expanded)
        laplacian.append(lap)
    laplacian.append(gaussian[-1])  # Top of pyramid (lowest res)
    return laplacian


def _reconstruct_from_laplacian(pyramid: list[np.ndarray]) -> np.ndarray:
    """Reconstruct image from a Laplacian pyramid."""
    img = pyramid[-1].copy()
    for i in range(len(pyramid) - 2, -1, -1):
        h, w = pyramid[i].shape[:2]
        img = cv2.pyrUp(img, dstsize=(w, h))
        img = cv2.add(img, pyramid[i])
    return img


def multiband_blend(
    canvas: np.ndarray,
    warped: np.ndarray,
    weight: np.ndarray,
    levels: int = 5,
) -> np.ndarray:
    """
    Multi-band (Laplacian pyramid) blending for seamless stitching.
    This is the gold standard for image stitching blending.

    The idea: blend low frequencies broadly (smooth transition)
    and high frequencies sharply (preserve detail).

    Args:
        canvas: Current mosaic
        warped: Warped tile (same size as canvas)
        weight: Weight map for the warped tile
        levels: Number of pyramid levels

    Returns:
        Blended result
    """
    # Ensure float32
    canvas_f = canvas.astype(np.float32)
    warped_f = warped.astype(np.float32)

    # Create masks and dilate them slightly to close sub-pixel gaps (black seams)
    kernel = np.ones((3, 3), np.uint8)
    warped_mask = (np.sum(warped_f, axis=2) > 0).astype(np.uint8)
    warped_mask = cv2.dilate(warped_mask, kernel, iterations=1).astype(np.float32)
    
    canvas_mask = (np.sum(canvas_f, axis=2) > 0).astype(np.uint8)
    canvas_mask = cv2.dilate(canvas_mask, kernel, iterations=1).astype(np.float32)
    
    overlap = (warped_mask > 0) & (canvas_mask > 0)

    # If no overlap, just paste
    if not overlap.any():
        result = canvas_f.copy()
        new_pixels = warped_mask > 0
        result[new_pixels] = warped_f[new_pixels]
        return np.clip(result, 0, 255).astype(np.uint8)

    # Create blend mask (float, 3-channel)
    blend_mask = weight.copy()
    blend_mask[~overlap] = 0
    blend_mask_3d = np.stack([blend_mask] * 3, axis=2)

    # Ensure dimensions are compatible with pyramid operations
    h, w = canvas_f.shape[:2]
    divisor = 2 ** levels
    pad_h = ((h + divisor - 1) // divisor) * divisor
    pad_w = ((w + divisor - 1) // divisor) * divisor

    def pad(img):
        if img.ndim == 3:
            padded = np.zeros((pad_h, pad_w, img.shape[2]), dtype=img.dtype)
        else:
            padded = np.zeros((pad_h, pad_w), dtype=img.dtype)
        padded[:h, :w] = img
        return padded

    canvas_pad = pad(canvas_f)
    warped_pad = pad(warped_f)
    mask_pad = pad(blend_mask_3d)

    # Build pyramids
    lap_canvas = _build_laplacian_pyramid(canvas_pad, levels)
    lap_warped = _build_laplacian_pyramid(warped_pad, levels)
    gauss_mask = _build_gaussian_pyramid(mask_pad, levels)

    # Blend each level
    lap_blended = []
    for lc, lw, gm in zip(lap_canvas, lap_warped, gauss_mask):
        blended_level = lc * (1.0 - gm) + lw * gm
        lap_blended.append(blended_level)

    # Reconstruct
    result = _reconstruct_from_laplacian(lap_blended)
    result = result[:h, :w]  # Remove padding

    # For non-overlap regions, use the original pixels
    final = canvas_f.copy()
    new_only = (warped_mask > 0) & (~overlap)
    final[new_only] = warped_f[new_only]
    final[overlap] = result[overlap]

    return np.clip(final, 0, 255).astype(np.uint8)
