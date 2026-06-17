"""
Post-processing module: cropping, contrast enhancement, and export.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def auto_crop_black(img: np.ndarray, threshold: int = 5) -> tuple[np.ndarray, int, int]:
    """
    Remove black/near-black borders from the stitched mosaic.
    Finds the largest non-black rectangle.
    Returns (cropped_image, cmin, rmin)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    mask = gray > threshold

    # Find rows and cols that contain content
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not rows.any() or not cols.any():
        return img, 0, 0

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    cropped = img[rmin:rmax + 1, cmin:cmax + 1]
    logger.info(
        f"Cropped: {img.shape[1]}×{img.shape[0]} → {cropped.shape[1]}×{cropped.shape[0]}"
    )
    return cropped, int(cmin), int(rmin)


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


def enhance_bacteria_color(img: np.ndarray, saturation_scale: float = 1.3,
                           chunk_rows: int = 512) -> np.ndarray:
    """
    Selectively enhance the saturation of pink/red hues (typical for TB bacteria in
    Ziehl-Neelsen stain) without overly affecting the blue background.

    Processes the image in horizontal strips so that cv2.cvtColor never needs to
    allocate a full-mosaic output buffer (~1.7 GB for 300-tile canvases). Each strip
    allocates only chunk_rows × width × 3 bytes, keeping peak overhead small.
    The result is written back in-place so no second full-size buffer is needed.
    """
    h_total = img.shape[0]
    for y0 in range(0, h_total, chunk_rows):
        y1 = min(y0 + chunk_rows, h_total)
        strip = img[y0:y1]                                  # view — no copy

        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)        # small alloc
        h_ch = hsv[:, :, 0]

        # OpenCV HSV Hue is [0, 179]
        # Pink and Red hues generally fall in [140, 179] and [0, 15]
        mask = (h_ch >= 140) | (h_ch <= 15)

        # float32 only for the S channel; in-place multiply avoids a temporary
        s = hsv[:, :, 1].astype(np.float32)
        np.multiply(s, saturation_scale, out=s, where=mask)
        np.clip(s, 0, 255, out=s)
        hsv[:, :, 1] = s.astype(np.uint8)

        img[y0:y1] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)  # small alloc, written in-place

    return img


def postprocess(
    mosaic: np.ndarray,
    crop: bool = True,
    enhance: bool = True,
    sharpen_output: bool = True,
    enhance_color: bool = True,
    return_offsets: bool = False,
):
    """
    Full postprocessing pipeline.
    """
    result = mosaic.copy()
    cmin, rmin = 0, 0

    if crop:
        result, cmin, rmin = auto_crop_black(result)

    if enhance_color:
        logger.info("Enhancing bacteria (pink/red) color saturation...")
        result = enhance_bacteria_color(result)

    if enhance:
        logger.info("Applying global contrast enhancement (CLAHE)...")
        result = enhance_contrast(result)

    if sharpen_output:
        logger.info("Applying unsharp masking for detail sharpening...")
        result = sharpen(result)

    if return_offsets:
        return result, (cmin, rmin)
    return result
