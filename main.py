"""
Microscopy Image Stitching Pipeline — Main Entry Point

Assembles microscopic tile images (e.g. TBC sputum ZN-stained slides)
into a single high-resolution mosaic with:
- Flat-field correction for illumination normalization
- CLAHE contrast enhancement
- ORB/SIFT feature-based alignment
- Multi-band (Laplacian pyramid) seamless blending
- Quality metrics reporting

Usage
-----
    python main.py --input 25022602A-417
    python main.py --input 25022602A-417 --resize 0.5 --blend multiband
    python main.py --input 25022602A-417 --grid-cols 16 --detector sift

Author : Microscopy Stitching Pipeline
License: MIT
"""

import sys
import time
from pathlib import Path

from src.config import parse_args
from src.logger import setup_logger, get_logger
from src.preprocessing import load_images, preprocess_pipeline
from src.stitcher import stitch_mosaic
from src.quality import compute_tile_sharpness, generate_quality_report

# Supported image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def discover_images(input_dir: Path) -> list[Path]:
    """Discover and sort image files in the input directory.

    Sorts by filename naturally (alphabetically) which matches
    the sequential capture order of most microscope stages.

    Parameters
    ----------
    input_dir : Path
        Directory containing tile images.

    Returns
    -------
    list of Path
        Sorted image file paths.
    """
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    image_paths = sorted(
        p for p in input_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()
    )

    if not image_paths:
        raise FileNotFoundError(
            f"No image files found in {input_dir}. "
            f"Supported formats: {', '.join(IMAGE_EXTENSIONS)}"
        )

    return image_paths


def save_mosaic(mosaic, output_path: Path, log) -> bool:
    """Save the final mosaic image with appropriate quality settings."""
    import cv2

    output_path.parent.mkdir(parents=True, exist_ok=True)

    ext = output_path.suffix.lower()
    params = []

    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    elif ext in (".tif", ".tiff"):
        params = []

    success = cv2.imwrite(str(output_path), mosaic, params)

    if success:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        log.info("Mosaic saved: %s (%.1f MB)", output_path, size_mb)
    else:
        log.error("Failed to save mosaic to: %s", output_path)

    return success


def main(argv: list[str] | None = None) -> int:
    """Main pipeline entry point.

    Returns
    -------
    int
        Exit code: 0 = success, 1 = error.
    """
    # --- Parse configuration ---
    config = parse_args(argv)

    # --- Setup logging ---
    setup_logger(level=config.log_level, log_file=config.log_file)
    log = get_logger("main")

    log.info("=" * 60)
    log.info("MICROSCOPY IMAGE STITCHING PIPELINE")
    log.info("TBC Sputum Sample — Mosaic Generator")
    log.info("=" * 60)

    start_time = time.time()

    try:
        # --- Step 1: Discover images ---
        log.info("Step 1: Discovering images in %s", config.input_dir)
        image_paths = discover_images(config.input_dir)
        log.info("Found %d image files", len(image_paths))

        # --- Step 2: Load images ---
        log.info("Step 2: Loading images (resize=%.2f)...", config.resize_factor)
        images = load_images(image_paths, resize_factor=config.resize_factor)

        if not images:
            log.error("No images were loaded successfully!")
            return 1

        log.info(
            "Loaded %d images, tile size: %d×%d",
            len(images), images[0].shape[1], images[0].shape[0],
        )

        # --- Step 3: Preprocess ---
        log.info("Step 3: Preprocessing pipeline...")
        images = preprocess_pipeline(
            images,
            apply_ff=config.apply_flat_field,
            apply_clahe_flag=config.apply_clahe,
            clahe_clip=config.clahe_clip_limit,
            clahe_grid=config.clahe_tile_grid,
        )

        # --- Step 4: Compute tile sharpness ---
        tile_sharpness = []
        if config.compute_quality:
            log.info("Step 4: Computing tile sharpness...")
            tile_sharpness = compute_tile_sharpness(images)

        # --- Step 5: Stitch mosaic ---
        log.info("Step 5: Stitching mosaic...")
        mosaic, reproj_errors = stitch_mosaic(
            images,
            grid_cols=config.grid_cols,
            scan_direction=config.scan_direction,
            feature_method=config.feature_detector,
            max_features=config.max_features,
            match_ratio=config.match_ratio,
            min_matches=config.min_matches,
            ransac_thresh=config.ransac_reproj_threshold,
            blend_mode=config.blend_mode,
            blend_bands=config.blend_bands,
            align_mode=config.align_mode,
            overlap_pct=config.tile_overlap,
        )

        if mosaic is None:
            log.error("Stitching failed — no mosaic produced!")
            return 1

        # --- Step 6: Save result ---
        log.info("Step 6: Saving mosaic...")
        save_success = save_mosaic(mosaic, config.output_path, log)

        if not save_success:
            return 1

        # --- Step 7: Quality report ---
        if config.compute_quality:
            log.info("Step 7: Generating quality report...")
            report = generate_quality_report(
                total_tiles=len(image_paths),
                tiles_used=len(images),
                tile_sharpness=tile_sharpness,
                reproj_errors=reproj_errors,
                mosaic=mosaic,
            )
            log.info(str(report))

        elapsed = time.time() - start_time
        log.info("=" * 60)
        log.info("PIPELINE COMPLETE in %.1f seconds (%.1f min)", elapsed, elapsed / 60)
        log.info("Output: %s", config.output_path)
        log.info("=" * 60)

        return 0

    except FileNotFoundError as e:
        log.error("File error: %s", e)
        return 1
    except MemoryError:
        log.error(
            "Out of memory! Try reducing image count or use --resize 0.25"
        )
        return 1
    except KeyboardInterrupt:
        log.warning("Pipeline interrupted by user")
        return 1
    except Exception as e:
        log.exception("Unexpected error: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
