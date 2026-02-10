"""
Configuration management for the Microscopy Image Stitching Pipeline.

Provides CLI argument parsing and a typed StitchConfig dataclass that
centralizes all runtime parameters for the stitching pipeline.
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class StitchConfig:
    """Immutable configuration for the stitching pipeline."""

    # I/O
    input_dir: Path = field(default_factory=lambda: Path("."))
    output_dir: Path = field(default_factory=lambda: Path("output_mosaic"))
    output_filename: str = "mosaic_result.jpg"

    # Grid layout
    grid_cols: Optional[int] = None            # auto-detect if None
    scan_direction: str = "raster"             # raster | snake
    tile_overlap: float = 0.15                 # overlap fraction for fallback

    # Preprocessing
    resize_factor: float = 1.0                 # 1.0 = no resize
    apply_flat_field: bool = True
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8

    # Feature matching
    feature_detector: str = "orb"              # orb | sift
    max_features: int = 5000
    match_ratio: float = 0.75                  # Lowe's ratio threshold
    min_matches: int = 10                      # minimum good matches
    ransac_reproj_threshold: float = 5.0
    align_mode: str = "homography"             # homography | translation | phase

    # Blending
    blend_mode: str = "multiband"              # multiband | linear | none
    blend_bands: int = 5                       # Laplacian pyramid levels

    # Quality
    compute_quality: bool = True

    # Logging
    log_level: str = "INFO"
    log_file: Path = field(default_factory=lambda: Path("logs/stitcher.log"))

    @property
    def output_path(self) -> Path:
        return self.output_dir / self.output_filename


def parse_args(argv: list[str] | None = None) -> StitchConfig:
    """Parse command-line arguments into a StitchConfig."""

    parser = argparse.ArgumentParser(
        prog="mosaic-stitcher",
        description=(
            "Microscopy Image Stitcher — Assembles microscopic tile images "
            "(e.g. TBC sputum ZN-stained slides) into a single high-resolution "
            "mosaic with flat-field correction and multi-band blending."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- I/O ---
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to folder containing tile images.",
    )
    parser.add_argument(
        "--output", "-o", default="output_mosaic",
        help="Output directory (default: output_mosaic).",
    )
    parser.add_argument(
        "--filename", "-f", default="mosaic_result.jpg",
        help="Output filename (default: mosaic_result.jpg).",
    )

    # --- Grid ---
    parser.add_argument(
        "--grid-cols", "-g", type=int, default=None,
        help="Number of columns in the tile grid. Auto-detected if omitted.",
    )
    parser.add_argument(
        "--overlap", type=float, default=0.15,
        help="Tile overlap fraction 0.0–1.0 (default: 0.15). Set to 0.5 for 50%% overlap tiles.",
    )
    parser.add_argument(
        "--scan-direction", choices=["raster", "snake"], default="raster",
        help="Scan pattern of the microscope stage (default: raster).",
    )

    # --- Preprocessing ---
    parser.add_argument(
        "--resize", "-r", type=float, default=1.0,
        help="Resize factor (0.1–1.0). Smaller values use less memory.",
    )
    parser.add_argument(
        "--no-flat-field", action="store_true",
        help="Skip flat-field illumination correction.",
    )
    parser.add_argument(
        "--no-clahe", action="store_true",
        help="Skip CLAHE contrast enhancement.",
    )
    parser.add_argument(
        "--clahe-clip", type=float, default=2.0,
        help="CLAHE clip limit (default: 2.0).",
    )

    # --- Feature matching ---
    parser.add_argument(
        "--detector", choices=["orb", "sift"], default="orb",
        help="Feature detector algorithm (default: orb).",
    )
    parser.add_argument(
        "--max-features", type=int, default=5000,
        help="Max features per image (default: 5000).",
    )
    parser.add_argument(
        "--min-matches", type=int, default=10,
        help="Minimum feature matches for valid alignment (default: 10).",
    )
    parser.add_argument(
        "--align-mode", choices=["homography", "translation", "phase"],
        default="homography",
        help="Alignment mode: homography (perspective), translation (rigid), phase (correlation).",
    )

    # --- Blending ---
    parser.add_argument(
        "--blend", choices=["multiband", "linear", "none"], default="multiband",
        help="Blending mode (default: multiband).",
    )

    # --- Misc ---
    parser.add_argument(
        "--no-quality", action="store_true",
        help="Skip quality metric computation.",
    )
    parser.add_argument(
        "--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO", help="Logging verbosity (default: INFO).",
    )

    args = parser.parse_args(argv)

    return StitchConfig(
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        output_filename=args.filename,
        grid_cols=args.grid_cols,
        scan_direction=args.scan_direction,
        tile_overlap=args.overlap,
        resize_factor=args.resize,
        apply_flat_field=not args.no_flat_field,
        apply_clahe=not args.no_clahe,
        clahe_clip_limit=args.clahe_clip,
        feature_detector=args.detector,
        max_features=args.max_features,
        min_matches=args.min_matches,
        align_mode=args.align_mode,
        blend_mode=args.blend,
        compute_quality=not args.no_quality,
        log_level=args.log_level,
    )
