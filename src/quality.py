"""
Quality metrics for mosaic stitching validation.

Provides quantitative assessment of the stitching output including
sharpness, alignment accuracy, and coverage reporting. These metrics
are critical for medical microscopy where image quality directly
impacts diagnostic reliability.

References
----------
- Wang et al., "Image Quality Assessment: From Error Visibility to
  Structural Similarity", IEEE TIP 2004
- Preibisch et al., "Globally optimal stitching of tiled 3D
  microscopic image acquisitions", Bioinformatics 2009
"""

import cv2
import numpy as np
from dataclasses import dataclass

from .logger import get_logger

log = get_logger("quality")


@dataclass
class QualityReport:
    """Summary of mosaic quality metrics."""

    total_tiles: int
    tiles_used: int
    coverage_pct: float
    avg_sharpness: float
    mosaic_sharpness: float
    avg_reproj_error: float
    mosaic_dimensions: tuple[int, int]  # (width, height)
    mosaic_megapixels: float

    def __str__(self) -> str:
        return (
            "\n"
            "╔══════════════════════════════════════════════╗\n"
            "║          MOSAIC QUALITY REPORT               ║\n"
            "╠══════════════════════════════════════════════╣\n"
            f"║  Tiles processed:    {self.tiles_used:>4} / {self.total_tiles:<4}            ║\n"
            f"║  Coverage:           {self.coverage_pct:>6.1f}%               ║\n"
            f"║  Avg tile sharpness: {self.avg_sharpness:>8.1f}              ║\n"
            f"║  Mosaic sharpness:   {self.mosaic_sharpness:>8.1f}              ║\n"
            f"║  Avg reproj error:   {self.avg_reproj_error:>6.2f} px            ║\n"
            f"║  Mosaic size:        {self.mosaic_dimensions[0]}×{self.mosaic_dimensions[1]:<8}       ║\n"
            f"║  Megapixels:         {self.mosaic_megapixels:>6.1f} MP             ║\n"
            "╚══════════════════════════════════════════════╝"
        )


def compute_sharpness(image: np.ndarray) -> float:
    """Compute Laplacian variance as a sharpness indicator.

    Higher values indicate sharper, more in-focus images. Blurry images
    from defocused microscopy will score low.

    Parameters
    ----------
    image : np.ndarray
        BGR or grayscale image.

    Returns
    -------
    float
        Laplacian variance (higher = sharper).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def compute_tile_sharpness(images: list[np.ndarray]) -> list[float]:
    """Compute sharpness for each tile in the dataset.

    Parameters
    ----------
    images : list of np.ndarray
        Tile images.

    Returns
    -------
    list of float
        Sharpness scores per tile.
    """
    scores = [compute_sharpness(img) for img in images]
    log.info(
        "Tile sharpness: min=%.1f, max=%.1f, mean=%.1f",
        min(scores) if scores else 0,
        max(scores) if scores else 0,
        sum(scores) / len(scores) if scores else 0,
    )
    return scores


def generate_quality_report(
    total_tiles: int,
    tiles_used: int,
    tile_sharpness: list[float],
    reproj_errors: list[float],
    mosaic: np.ndarray,
) -> QualityReport:
    """Generate a comprehensive quality report for the mosaic.

    Parameters
    ----------
    total_tiles : int
        Total number of input tiles.
    tiles_used : int
        Number of tiles successfully incorporated.
    tile_sharpness : list of float
        Sharpness scores per tile.
    reproj_errors : list of float
        Reprojection errors from homography estimation (per pair).
    mosaic : np.ndarray
        Final mosaic image.

    Returns
    -------
    QualityReport
        Comprehensive quality metrics.
    """
    h, w = mosaic.shape[:2]
    coverage = (tiles_used / total_tiles * 100) if total_tiles > 0 else 0
    avg_sharpness = sum(tile_sharpness) / len(tile_sharpness) if tile_sharpness else 0
    mosaic_sharp = compute_sharpness(mosaic)

    valid_errors = [e for e in reproj_errors if e < float("inf")]
    avg_error = sum(valid_errors) / len(valid_errors) if valid_errors else 0

    report = QualityReport(
        total_tiles=total_tiles,
        tiles_used=tiles_used,
        coverage_pct=coverage,
        avg_sharpness=avg_sharpness,
        mosaic_sharpness=mosaic_sharp,
        avg_reproj_error=avg_error,
        mosaic_dimensions=(w, h),
        mosaic_megapixels=(w * h) / 1e6,
    )

    log.info(str(report))
    return report
