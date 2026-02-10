"""
Image preprocessing for microscopy tile images.

Implements flat-field correction, CLAHE contrast enhancement, and
white-balance normalization specifically designed for Ziehl-Neelsen
(ZN) stained sputum microscopy images.

Theory
------
- **Flat-field correction** removes vignetting (dark edges) caused by
  microscope optics. We estimate the illumination profile by Gaussian
  blurring a stack-averaged image, then divide each tile by this profile.
  Reference: Preibisch et al., "Globally optimal stitching of tiled 3D
  microscopic image acquisitions", Bioinformatics 2009.

- **CLAHE** (Contrast Limited Adaptive Histogram Equalization) enhances
  local contrast without amplifying noise — critical for improving
  feature detection in low-contrast microscopy regions.

- **White balance** via the gray-world assumption normalizes per-channel
  means, ensuring consistent ZN stain rendering (red AFB on blue bg)
  across all tiles regardless of lamp intensity drift.
"""

import cv2
import numpy as np

from .logger import get_logger

log = get_logger("preprocess")


def load_images(
    image_paths: list,
    resize_factor: float = 1.0,
) -> list[np.ndarray]:
    """Load images from paths, optionally resizing.

    Parameters
    ----------
    image_paths : list of Path
        Sorted list of image file paths.
    resize_factor : float
        Scale factor (0.0–1.0). 1.0 = original size.

    Returns
    -------
    list of np.ndarray
        BGR images loaded in memory.
    """
    images = []
    target_shape = None  # Will be set from the first image

    for i, path in enumerate(image_paths):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            log.warning("Failed to load image: %s — skipping", path.name)
            continue

        # Normalize orientation: rotate portrait images to landscape
        h, w = img.shape[:2]
        if h > w:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            log.debug("Rotated portrait→landscape: %s", path.name)

        if 0 < resize_factor < 1.0:
            h, w = img.shape[:2]
            new_w = int(w * resize_factor)
            new_h = int(h * resize_factor)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Ensure all images are the same size (resize to first image dims)
        if target_shape is None:
            target_shape = img.shape[:2]
        elif img.shape[:2] != target_shape:
            img = cv2.resize(img, (target_shape[1], target_shape[0]),
                             interpolation=cv2.INTER_AREA)
            log.debug("Resized to match target: %s", path.name)

        images.append(img)

        if (i + 1) % 50 == 0 or (i + 1) == len(image_paths):
            log.info(
                "Loaded %d / %d images (%.1f%%)",
                i + 1, len(image_paths), (i + 1) / len(image_paths) * 100,
            )

    log.info("Total images loaded: %d (resize=%.2f)", len(images), resize_factor)
    return images


def estimate_flat_field(images: list[np.ndarray], sigma: int = 0) -> np.ndarray:
    """Estimate illumination profile from an image stack.

    Uses the mean of all tiles followed by heavy Gaussian blur to
    approximate the flat-field (vignetting) pattern. The sigma is
    auto-calculated if 0.

    Parameters
    ----------
    images : list of np.ndarray
        All tile images (same dimensions).
    sigma : int
        Gaussian blur sigma. If 0, auto-set to max(h, w) // 3.

    Returns
    -------
    np.ndarray
        Float32 flat-field profile normalized to [0, 1].
    """
    log.info("Estimating flat-field from %d images...", len(images))

    # Stack-average: use incremental mean to save memory
    h, w = images[0].shape[:2]
    accumulator = np.zeros((h, w, 3), dtype=np.float64)
    count = 0

    for img in images:
        if img.shape[:2] == (h, w):
            accumulator += img.astype(np.float64)
            count += 1

    if count == 0:
        log.warning("No images with matching dimensions — returning uniform field")
        return np.ones((h, w, 3), dtype=np.float32)

    mean_img = (accumulator / count).astype(np.float32)

    # Heavy Gaussian blur to extract low-frequency illumination
    if sigma == 0:
        sigma = max(h, w) // 3
        if sigma % 2 == 0:
            sigma += 1

    ksize = (sigma, sigma)
    flat_field = cv2.GaussianBlur(mean_img, ksize, 0)

    # Normalize to [0, 1] range
    ff_max = flat_field.max()
    if ff_max > 0:
        flat_field /= ff_max

    # Prevent division by zero
    flat_field = np.clip(flat_field, 0.01, 1.0)

    log.info("Flat-field estimated (sigma=%d, shape=%s)", sigma, flat_field.shape)
    return flat_field


def apply_flat_field_correction(
    images: list[np.ndarray],
    flat_field: np.ndarray,
) -> list[np.ndarray]:
    """Apply flat-field correction to each tile.

    Formula: corrected = (raw / flat_field) * mean_flat_field_intensity
    This removes vignetting while preserving global brightness.

    Parameters
    ----------
    images : list of np.ndarray
        Input tile images.
    flat_field : np.ndarray
        Float32 flat-field profile.

    Returns
    -------
    list of np.ndarray
        Corrected images (uint8).
    """
    log.info("Applying flat-field correction to %d tiles...", len(images))
    mean_intensity = flat_field.mean()
    corrected = []

    ff_h, ff_w = flat_field.shape[:2]

    for img in images:
        img_f = img.astype(np.float32)
        ih, iw = img_f.shape[:2]

        # Resize flat field if image dimensions don't match
        if (ih, iw) != (ff_h, ff_w):
            ff_resized = cv2.resize(flat_field, (iw, ih))
        else:
            ff_resized = flat_field

        result = (img_f / ff_resized) * mean_intensity
        result = np.clip(result, 0, 255).astype(np.uint8)
        corrected.append(result)

    log.info("Flat-field correction complete")
    return corrected


def apply_clahe(
    images: list[np.ndarray],
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
) -> list[np.ndarray]:
    """Apply CLAHE to the L-channel in LAB color space.

    Enhances local contrast without distorting the ZN stain colors.

    Parameters
    ----------
    images : list of np.ndarray
        BGR images.
    clip_limit : float
        CLAHE clip limit (higher = more contrast).
    tile_grid_size : int
        CLAHE tile grid size.

    Returns
    -------
    list of np.ndarray
        Enhanced images (uint8, BGR).
    """
    log.info("Applying CLAHE (clip=%.1f, grid=%d)...", clip_limit, tile_grid_size)
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_grid_size, tile_grid_size),
    )

    enhanced = []
    for img in images:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = clahe.apply(l_ch)
        lab = cv2.merge([l_ch, a_ch, b_ch])
        enhanced.append(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))

    log.info("CLAHE complete")
    return enhanced


def apply_white_balance(images: list[np.ndarray]) -> list[np.ndarray]:
    """Apply gray-world white balance normalization.

    Normalizes per-channel means to ensure consistent ZN stain
    color rendering across tiles.

    Parameters
    ----------
    images : list of np.ndarray
        BGR images.

    Returns
    -------
    list of np.ndarray
        White-balanced images (uint8).
    """
    log.info("Applying white balance (gray-world)...")
    balanced = []

    for img in images:
        img_f = img.astype(np.float32)
        avg_b = img_f[:, :, 0].mean()
        avg_g = img_f[:, :, 1].mean()
        avg_r = img_f[:, :, 2].mean()
        avg_gray = (avg_b + avg_g + avg_r) / 3.0

        if avg_b > 0:
            img_f[:, :, 0] *= avg_gray / avg_b
        if avg_g > 0:
            img_f[:, :, 1] *= avg_gray / avg_g
        if avg_r > 0:
            img_f[:, :, 2] *= avg_gray / avg_r

        balanced.append(np.clip(img_f, 0, 255).astype(np.uint8))

    log.info("White balance complete")
    return balanced


def preprocess_pipeline(
    images: list[np.ndarray],
    apply_ff: bool = True,
    apply_clahe_flag: bool = True,
    clahe_clip: float = 2.0,
    clahe_grid: int = 8,
) -> list[np.ndarray]:
    """Run the full preprocessing pipeline.

    Pipeline order:
    1. White balance (gray-world)
    2. Flat-field correction (if enabled)
    3. CLAHE contrast enhancement (if enabled)

    Parameters
    ----------
    images : list of np.ndarray
        Raw loaded images.
    apply_ff : bool
        Whether to apply flat-field correction.
    apply_clahe_flag : bool
        Whether to apply CLAHE.
    clahe_clip : float
        CLAHE clip limit.
    clahe_grid : int
        CLAHE tile grid size.

    Returns
    -------
    list of np.ndarray
        Preprocessed images ready for stitching.
    """
    log.info("=== PREPROCESSING PIPELINE START ===")
    result = images

    # 1. White balance
    result = apply_white_balance(result)

    # 2. Flat-field correction
    if apply_ff and len(result) > 0:
        flat_field = estimate_flat_field(result)
        result = apply_flat_field_correction(result, flat_field)

    # 3. CLAHE
    if apply_clahe_flag:
        result = apply_clahe(result, clip_limit=clahe_clip, tile_grid_size=clahe_grid)

    log.info("=== PREPROCESSING PIPELINE COMPLETE (%d images) ===", len(result))
    return result
