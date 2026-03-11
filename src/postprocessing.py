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


def enhance_bacteria_color(img: np.ndarray, saturation_scale: float = 1.3) -> np.ndarray:
    """
    Selectively enhance the saturation of pink/red hues (typical for TB bacteria in
    Ziehl-Neelsen stain) without overly affecting the blue background.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    
    # OpenCV HSV Hue is [0, 179]
    # Pink and Red hues generally fall in [140, 179] and [0, 15]
    mask1 = (h >= 140) & (h <= 179)
    mask2 = (h >= 0) & (h <= 15)
    mask = mask1 | mask2
    
    # Increase saturation where mask is true
    s[mask] = s[mask] * saturation_scale
    
    # Clip and build back hsv
    hsv[:, :, 1] = np.clip(s, 0, 255)
    
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def postprocess(
    mosaic: np.ndarray,
    crop: bool = True,
    enhance: bool = True,
    sharpen_output: bool = True,
    enhance_color: bool = True,
) -> np.ndarray:
    """
    Full postprocessing pipeline.
    """
    result = mosaic.copy()

    if crop:
        result = auto_crop_black(result)

    if enhance_color:
        logger.info("Enhancing bacteria (pink/red) color saturation...")
        result = enhance_bacteria_color(result)

    if enhance:
        logger.info("Applying global contrast enhancement (CLAHE)...")
        result = enhance_contrast(result)

    if sharpen_output:
        logger.info("Applying unsharp masking for detail sharpening...")
        result = sharpen(result)

    return result
