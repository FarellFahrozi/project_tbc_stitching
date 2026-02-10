"""
Image blending engine for seamless mosaic assembly.

Implements three blending strategies for merging overlapping tiles:
1. Multi-band (Laplacian pyramid) — highest quality, eliminates seams
2. Linear (feathered alpha) — good quality, fast
3. None (direct overlay) — fastest, for debugging

Theory
------
Multi-band blending (Burt & Adelson, 1983) decomposes images into
frequency bands via a Laplacian pyramid. Low-frequency bands are
blended with wide transition zones (hiding illumination differences),
while high-frequency bands use narrow zones (preserving details).
This is the gold standard for microscopy stitching.
"""

import cv2
import numpy as np

from .logger import get_logger

log = get_logger("blender")


def blend_images(
    base: np.ndarray,
    overlay: np.ndarray,
    mask: np.ndarray | None = None,
    mode: str = "multiband",
    num_bands: int = 5,
) -> np.ndarray:
    """Blend two overlapping images.

    Parameters
    ----------
    base : np.ndarray
        Base canvas image (uint8 BGR).
    overlay : np.ndarray
        Image to blend onto the base (same size, uint8 BGR).
    mask : np.ndarray or None
        Binary mask (0/255, uint8) indicating overlay region.
        If None, uses non-black pixels in overlay as mask.
    mode : str
        'multiband', 'linear', or 'none'.
    num_bands : int
        Number of Laplacian pyramid levels for multiband blending.

    Returns
    -------
    np.ndarray
        Blended result (uint8 BGR).
    """
    if base.shape != overlay.shape:
        log.warning(
            "Shape mismatch: base=%s overlay=%s — resizing overlay",
            base.shape, overlay.shape,
        )
        overlay = cv2.resize(overlay, (base.shape[1], base.shape[0]))

    if mask is None:
        # Create mask from non-black pixels in overlay
        gray_overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
        mask = (gray_overlay > 0).astype(np.uint8) * 255

    if mode == "multiband":
        return _multiband_blend(base, overlay, mask, num_bands)
    elif mode == "linear":
        return _linear_blend(base, overlay, mask)
    else:
        return _direct_blend(base, overlay, mask)


def _multiband_blend(
    base: np.ndarray,
    overlay: np.ndarray,
    mask: np.ndarray,
    num_bands: int = 5,
) -> np.ndarray:
    """Laplacian pyramid multi-band blending.

    Decomposes both images into Laplacian pyramids and blends each
    level with a Gaussian-blurred mask for smooth transitions.
    """
    # Ensure dimensions are compatible with pyramid (must be divisible by 2^num_bands)
    h, w = base.shape[:2]
    divisor = 2 ** num_bands
    pad_h = (divisor - h % divisor) % divisor
    pad_w = (divisor - w % divisor) % divisor

    if pad_h > 0 or pad_w > 0:
        base = cv2.copyMakeBorder(base, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        overlay = cv2.copyMakeBorder(overlay, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)

    # Build Laplacian pyramids
    lap_base = _build_laplacian_pyramid(base, num_bands)
    lap_overlay = _build_laplacian_pyramid(overlay, num_bands)

    # Build Gaussian pyramid for the mask
    mask_f = mask.astype(np.float32) / 255.0
    if len(mask_f.shape) == 2:
        mask_f = cv2.merge([mask_f, mask_f, mask_f])
    gauss_mask = _build_gaussian_pyramid(mask_f, num_bands)

    # Blend each pyramid level
    blended_pyramid = []
    for la, lb, gm in zip(lap_base, lap_overlay, gauss_mask):
        # Resize mask if needed
        if gm.shape[:2] != la.shape[:2]:
            gm = cv2.resize(gm, (la.shape[1], la.shape[0]))

        blended = la.astype(np.float32) * (1 - gm) + lb.astype(np.float32) * gm
        blended_pyramid.append(blended)

    # Reconstruct from blended pyramid
    result = _reconstruct_from_laplacian(blended_pyramid)
    result = np.clip(result, 0, 255).astype(np.uint8)

    # Remove padding
    if pad_h > 0 or pad_w > 0:
        result = result[:h, :w]

    return result


def _linear_blend(
    base: np.ndarray,
    overlay: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Feathered alpha blending with distance-based weight map."""
    # Create distance-based alpha from mask edge
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_dist = dist.max()
    if max_dist > 0:
        alpha = dist / max_dist
    else:
        alpha = mask.astype(np.float32) / 255.0

    alpha = cv2.merge([alpha, alpha, alpha])

    # Check if base also has content in this region
    base_gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    base_mask = (base_gray > 0).astype(np.float32)
    base_mask_3ch = cv2.merge([base_mask, base_mask, base_mask])

    # Only blend where both have content; otherwise just overlay
    overlap = alpha * base_mask_3ch
    result = base.astype(np.float32) * (1 - overlap * alpha) + \
             overlay.astype(np.float32) * overlap * alpha

    # Where only overlay has content
    overlay_only = (alpha > 0) & (base_mask_3ch == 0)
    result = np.where(overlay_only, overlay.astype(np.float32), result)

    # Where only base has content  
    base_only = (alpha == 0) & (base_mask_3ch > 0)
    result = np.where(base_only, base.astype(np.float32), result)

    return np.clip(result, 0, 255).astype(np.uint8)


def _direct_blend(
    base: np.ndarray,
    overlay: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Simple direct placement — overlay replaces base in mask region."""
    mask_3ch = cv2.merge([mask, mask, mask]) > 0
    result = base.copy()
    result[mask_3ch] = overlay[mask_3ch]
    return result


def _build_gaussian_pyramid(
    img: np.ndarray,
    levels: int,
) -> list[np.ndarray]:
    """Build a Gaussian pyramid."""
    pyramid = [img.astype(np.float32)]
    current = img.astype(np.float32)
    for _ in range(levels):
        current = cv2.pyrDown(current)
        pyramid.append(current)
    return pyramid


def _build_laplacian_pyramid(
    img: np.ndarray,
    levels: int,
) -> list[np.ndarray]:
    """Build a Laplacian pyramid."""
    gaussian = _build_gaussian_pyramid(img, levels)
    laplacian = []
    for i in range(levels):
        expanded = cv2.pyrUp(gaussian[i + 1], dstsize=(gaussian[i].shape[1], gaussian[i].shape[0]))
        lap = gaussian[i].astype(np.float32) - expanded.astype(np.float32)
        laplacian.append(lap)
    laplacian.append(gaussian[-1].astype(np.float32))
    return laplacian


def _reconstruct_from_laplacian(pyramid: list[np.ndarray]) -> np.ndarray:
    """Reconstruct image from a Laplacian pyramid."""
    current = pyramid[-1]
    for i in range(len(pyramid) - 2, -1, -1):
        expanded = cv2.pyrUp(current, dstsize=(pyramid[i].shape[1], pyramid[i].shape[0]))
        current = expanded + pyramid[i]
    return current
