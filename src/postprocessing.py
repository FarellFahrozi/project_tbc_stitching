"""
Post-processing module: cropping, contrast enhancement, and export.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def auto_crop_black(img: np.ndarray, threshold: int = 5) -> np.ndarray:
    """
    Remove black/near-black borders from the stitched mosaic.
    Finds the largest non-black rectangle.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    mask = gray > threshold

    # Find rows and cols that contain content
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not rows.any() or not cols.any():
        return img

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    cropped = img[rmin:rmax + 1, cmin:cmax + 1]
    logger.info(
        f"Cropped: {img.shape[1]}×{img.shape[0]} → {cropped.shape[1]}×{cropped.shape[0]}"
    )
    return cropped


def enhance_contrast(
    img: np.ndarray,
    clip_limit: float = 1.5,
    tile_grid: tuple[int, int] = (16, 16),
) -> np.ndarray:
    """
    Final contrast enhancement using CLAHE on the stitched mosaic.
    Uses larger tile grid than preprocessing for more global effect.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    lab[:, :, 0] = clahe.apply(l_channel)

    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sharpen(img: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Apply unsharp masking for subtle sharpening."""
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return sharpened


def postprocess(
    mosaic: np.ndarray,
    crop: bool = True,
    enhance: bool = True,
    sharpen_output: bool = False,
) -> np.ndarray:
    """
    Full postprocessing pipeline.
    """
    result = mosaic.copy()

    if crop:
        result = auto_crop_black(result)

    if enhance:
        result = enhance_contrast(result)

    if sharpen_output:
        result = sharpen(result)

    return result
