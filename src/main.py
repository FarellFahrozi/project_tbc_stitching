"""
CLI Entry Point for the Image Stitching Pipeline.

Usage:
    # Stitch a single folder
    python -m src.main --input "Positif 3+/25006901A3-265" --output output/

    # Stitch all subfolders
    python -m src.main --input "Positif 3+" --output output/ --all

    # Use SIFT fallback (no GPU needed)
    python -m src.main --input "Positif 3+" --output output/ --all --no-gpu

    # Custom grid dimensions
    python -m src.main --input "Positif 3+/25006901A3-265" --output output/ --rows 4 --cols 5
"""

import argparse
import sys
import time
from pathlib import Path

from .pipeline import StitchingPipeline
from .simulation import split_image_to_tiles
from .utils import save_image, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="🧬 Microscopy Image Stitching Pipeline — Tier 2 Hybrid",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.main --input "Positif 3+/25006901A3-265" --output output/
  python -m src.main --input "Positif 3+" --output output/ --all
  python -m src.main --input "Positif 3+" --output output/ --all --no-gpu
        """,
    )
    parser.add_argument(
        "--input", "-i",
        help="Input folder (single tile folder or parent of multiple folders with --all)",
    )
    parser.add_argument(
        "--simulate", "-s",
        help="Path to a single image to split and restitch (simulation mode)",
    )
    parser.add_argument(
        "--output", "-o",
        default="output",
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Process all subfolders in the input directory",
    )
    parser.add_argument(
        "--rows",
        type=int, default=None,
        help="Override grid rows (auto-detected if not specified)",
    )
    parser.add_argument(
        "--cols",
        type=int, default=None,
        help="Override grid columns (auto-detected if not specified)",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU / deep learning — use SIFT fallback only",
    )
    parser.add_argument(
        "--no-enhance",
        action="store_true",
        help="Skip CLAHE / white balance preprocessing",
    )
    parser.add_argument(
        "--denoise",
        action="store_true",
        help="Apply denoising (slower but better for noisy images)",
    )
    parser.add_argument(
        "--blend",
        choices=["multiband", "linear"],
        default="multiband",
        help="Blending mode (default: multiband)",
    )
    parser.add_argument(
        "--mode",
        choices=["grid", "feature"],
        default="grid",
        help="Stitching mode: 'grid' (position + phase correlation, best for microscopy) "
             "or 'feature' (SIFT/LoFTR keypoint matching) (default: grid)",
    )
    parser.add_argument(
        "--transform",
        choices=["auto", "homography", "affine", "translation"],
        default="auto",
        help="Transform estimation method (default: auto, homography for <=50 images, affine for >50)",
    )
    parser.add_argument(
        "--max-dim",
        type=int, default=None,
        help="Resize tiles so max dimension <= this value (for speed)",
    )
    parser.add_argument(
        "--overlap",
        type=float, default=0.3,
        help="Expected overlap ratio between tiles (default: 0.3 = 30%%)",
    )
    parser.add_argument(
        "--quality",
        type=int, default=95,
        help="JPEG output quality (default: 95)",
    )
    parser.add_argument(
        "--export-tiles",
        action="store_true",
        help="Export individual warped tiles before blending",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Setup
    import logging
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)
    logger = logging.getLogger(__name__)

    input_path = Path(args.input) if args.input else None
    output_dir = Path(args.output)

    if not args.simulate and (not input_path or not input_path.exists()):
        logger.error(f"Input path does not exist or not provided: {input_path}")
        sys.exit(1)

    # Print banner
    print()
    print("=" * 56)
    print("  Microscopy Image Stitching Pipeline")
    print("  Tier 3: LoFTR + SIFT + MAGSAC++ + Multi-band Blend")
    print("=" * 56)
    print()

    t_start = time.time()

    # Initialize pipeline
    pipeline = StitchingPipeline(
        use_deep_learning=not args.no_gpu,
        blend_mode=args.blend,
        overlap_ratio=args.overlap,
        mode=args.mode,
        transform_type=args.transform,
    )

    common_kwargs = dict(
        apply_enhancement=not args.no_enhance,
        apply_denoise=args.denoise,
        max_dim=args.max_dim,
        n_rows=args.rows,
        n_cols=args.cols,
    )

    if args.simulate:
        # Simulation Mode
        sim_image = Path(args.simulate)
        if not sim_image.exists():
            logger.error(f"Simulation image not found: {sim_image}")
            sys.exit(1)
        if not sim_image.is_file():
            logger.error(f"Simulation path must be a file, not a directory: {sim_image}")
            sys.exit(1)

        sim_rows = args.rows or 4
        sim_cols = args.cols or 5
        print(f"[*] Simulation Mode: Splitting {sim_image.name} into {sim_rows}x{sim_cols} tiles...")
        
        sim_tiles_dir = output_dir / f"sim_tiles_{sim_image.stem}"
        split_image_to_tiles(
            sim_image, sim_tiles_dir, 
            n_rows=sim_rows, n_cols=sim_cols, 
            overlap_ratio=args.overlap,
            quality=args.quality
        )

        print(f"[*] Simulation Mode: Stitching generated tiles...")
        export_dir = None
        if args.export_tiles:
            export_dir = output_dir / f"tiles_simulated_{sim_image.stem}"

        result = pipeline.stitch_folder(
            sim_tiles_dir,
            export_tiles_dir=export_dir,
            **common_kwargs
        )
        out_path = output_dir / f"{sim_image.stem}_simulated_mosaic.jpg"
        save_image(result, out_path, quality=args.quality)
        print(f"\n[OK] Simulated mosaic saved -> {out_path}")
        if export_dir:
            print(f"[OK] Warped tiles exported -> {export_dir}")

    elif args.all:
        # Process all subfolders
        output_paths = pipeline.stitch_all_folders(
            input_path, output_dir, 
            export_tiles=args.export_tiles,
            **common_kwargs
        )
        print(f"\n[OK] Processed {len(output_paths)} mosaics -> {output_dir}/")

    else:
        # Process single folder
        export_dir = None
        if args.export_tiles:
            export_dir = output_dir / f"tiles_{input_path.name}"
        
        result = pipeline.stitch_folder(
            input_path, 
            export_tiles_dir=export_dir,
            **common_kwargs
        )
        out_path = output_dir / f"{input_path.name}_mosaic.jpg"
        save_image(result, out_path, quality=args.quality)
        print(f"\n[OK] Mosaic saved -> {out_path}")
        if export_dir:
            print(f"[OK] Warped tiles exported -> {export_dir}")

    elapsed = time.time() - t_start
    print(f"Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
