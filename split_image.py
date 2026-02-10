"""
Image Splitter — Scenario 2

Splits a single image into a grid of sub-images with configurable overlap.
Default: 4 columns × 5 rows = 20 tiles with 50% overlap.

Usage
-----
    python split_image.py --input path/to/image.jpg
    python split_image.py --input path/to/image.jpg --output output_split
    python split_image.py --input path/to/image.jpg --rows 5 --cols 4 --overlap 0.5

Author : Microscopy Stitching Pipeline
License: MIT
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def split_image(
    image: np.ndarray,
    rows: int = 5,
    cols: int = 4,
    overlap: float = 0.5,
) -> list[np.ndarray]:
    """Split an image into a grid of overlapping tiles.

    Parameters
    ----------
    image : np.ndarray
        Source image (BGR, loaded by OpenCV).
    rows : int
        Number of rows in the tile grid.
    cols : int
        Number of columns in the tile grid.
    overlap : float
        Overlap fraction between adjacent tiles (0.0–1.0).
        0.5 = 50% overlap.

    Returns
    -------
    list of np.ndarray
        List of cropped tile images in raster order (left-to-right,
        top-to-bottom).
    """
    H, W = image.shape[:2]

    # Calculate tile dimensions based on overlap
    # With overlap, the total coverage is:
    #   W = tile_w + (cols - 1) * stride_x
    #   stride_x = tile_w * (1 - overlap)
    # So: W = tile_w + (cols - 1) * tile_w * (1 - overlap)
    #     W = tile_w * (1 + (cols - 1) * (1 - overlap))
    tile_w = int(W / (1 + (cols - 1) * (1 - overlap)))
    tile_h = int(H / (1 + (rows - 1) * (1 - overlap)))

    stride_x = int(tile_w * (1 - overlap))
    stride_y = int(tile_h * (1 - overlap))

    print(f"Source image size : {W} × {H}")
    print(f"Grid layout       : {cols} cols × {rows} rows = {cols * rows} tiles")
    print(f"Tile size         : {tile_w} × {tile_h}")
    print(f"Stride            : {stride_x} × {stride_y}")
    print(f"Overlap           : {overlap * 100:.0f}%")
    print()

    tiles = []
    for r in range(rows):
        for c in range(cols):
            x_start = c * stride_x
            y_start = r * stride_y

            # Clamp to image boundaries
            x_end = min(x_start + tile_w, W)
            y_end = min(y_start + tile_h, H)

            # Adjust start if tile would exceed boundary
            if x_end - x_start < tile_w:
                x_start = max(0, x_end - tile_w)
            if y_end - y_start < tile_h:
                y_start = max(0, y_end - tile_h)

            tile = image[y_start:y_end, x_start:x_end].copy()
            tiles.append(tile)

            tile_idx = r * cols + c + 1
            print(
                f"  Tile {tile_idx:03d}: "
                f"x=[{x_start}:{x_end}], y=[{y_start}:{y_end}], "
                f"size={tile.shape[1]}×{tile.shape[0]}"
            )

    return tiles


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="split-image",
        description=(
            "Split a single image into overlapping sub-images in a grid layout. "
            "Default: 4 cols × 5 rows = 20 tiles with 50%% overlap."
        ),
    )

    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to the source image file.",
    )
    parser.add_argument(
        "--output", "-o", default="output_split",
        help="Output directory (default: output_split).",
    )
    parser.add_argument(
        "--rows", "-r", type=int, default=5,
        help="Number of rows in the grid (default: 5).",
    )
    parser.add_argument(
        "--cols", "-c", type=int, default=4,
        help="Number of columns in the grid (default: 4).",
    )
    parser.add_argument(
        "--overlap", type=float, default=0.5,
        help="Overlap fraction between tiles, 0.0–1.0 (default: 0.5 = 50%%).",
    )
    parser.add_argument(
        "--format", "-f", default="jpg",
        choices=["jpg", "png", "tif"],
        help="Output image format (default: jpg).",
    )
    parser.add_argument(
        "--quality", "-q", type=int, default=95,
        help="JPEG quality 1–100 (default: 95). Only used for jpg format.",
    )

    args = parser.parse_args(argv)

    # --- Validate input ---
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        return 1
    if not input_path.is_file():
        print(f"ERROR: Input path is not a file: {input_path}")
        return 1

    if not (0.0 < args.overlap < 1.0):
        print(f"ERROR: Overlap must be between 0.0 and 1.0, got {args.overlap}")
        return 1

    # --- Load image ---
    print(f"Loading image: {input_path}")
    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"ERROR: Failed to load image: {input_path}")
        return 1

    # --- Split ---
    print()
    tiles = split_image(
        image,
        rows=args.rows,
        cols=args.cols,
        overlap=args.overlap,
    )

    # --- Create output directory ---
    source_name = input_path.stem
    output_dir = Path(args.output) / source_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Save tiles ---
    print()
    print(f"Saving {len(tiles)} tiles to: {output_dir}")

    ext = args.format.lower()
    save_params = []
    if ext == "jpg":
        save_params = [cv2.IMWRITE_JPEG_QUALITY, args.quality]
    elif ext == "png":
        save_params = [cv2.IMWRITE_PNG_COMPRESSION, 3]

    for idx, tile in enumerate(tiles, start=1):
        filename = f"tile_{idx:03d}.{ext}"
        filepath = output_dir / filename
        success = cv2.imwrite(str(filepath), tile, save_params)
        if success:
            size_kb = filepath.stat().st_size / 1024
            print(f"  ✓ {filename} ({tile.shape[1]}×{tile.shape[0]}, {size_kb:.0f} KB)")
        else:
            print(f"  ✗ Failed to save: {filename}")

    total = len(tiles)
    print()
    print("=" * 50)
    print(f"COMPLETE: {total} tiles saved to {output_dir}")
    print(f"Grid: {args.cols} cols × {args.rows} rows")
    print(f"Overlap: {args.overlap * 100:.0f}%")
    print("=" * 50)

    return 0


if __name__ == "__main__":
    sys.exit(main())
