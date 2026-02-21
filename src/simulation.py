"""
Simulation module: Handles splitting a single image into a grid of tiles with custom overlap.
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .utils import save_image

logger = logging.getLogger(__name__)

def split_image_to_tiles(
    image_path: Path,
    output_dir: Path,
    n_rows: int,
    n_cols: int,
    overlap_ratio: float = 0.2,
    quality: int = 95
) -> list[Path]:
    """
    Split a single image into a grid of tiles with specified overlap.
    
    Args:
        image_path: Path to the high-resolution source image
        output_dir: Directory where tiles will be saved
        n_rows, n_cols: Grid dimensions
        overlap_ratio: Overlap ratio between adjacent tiles (0.0 to 1.0)
        quality: JPEG output quality
        
    Returns:
        List of paths to the generated tile images
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
        
    img = load_image(image_path)
        
    h, w = img.shape[:2]
    logger.info(f"Splitting image {image_path.name} ({w}x{h}) into {n_rows}x{n_cols} grid")
    
    # Calculate tile size based on overlap
    # Total dimension = n * tile_dim - (n-1) * (overlap * tile_dim)
    # Total dimension = tile_dim * (n - overlap * (n-1))
    # => tile_dim = Total dimension / (n - overlap * (n-1))
    
    tile_w = int(w / (n_cols - overlap_ratio * (n_cols - 1)))
    tile_h = int(h / (n_rows - overlap_ratio * (n_rows - 1)))
    
    overlap_w = int(tile_w * overlap_ratio)
    overlap_h = int(tile_h * overlap_ratio)
    
    step_x = tile_w - overlap_w
    step_y = tile_h - overlap_h
    
    logger.info(f"Target tile size: {tile_w}x{tile_h}, overlap: {overlap_w}px horizontal, {overlap_h}px vertical")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    tile_paths = []
    
    for r in range(n_rows):
        for c in range(n_cols):
            y_start = r * step_y
            x_start = c * step_x
            
            # Ensure we don't go out of bounds (handle remainder pixels in last tiles)
            y_end = min(y_start + tile_h, h)
            x_end = min(x_start + tile_w, w)
            
            # If it's the last tile in a row/col, adjust start to maintain tile size if possible
            if y_end == h:
                y_start = max(0, h - tile_h)
            if x_end == w:
                x_start = max(0, w - tile_w)
                
            tile = img[y_start:y_end, x_start:x_end]
            
            # Save tile
            tile_name = f"tile_r{r:02d}_c{c:02d}.jpg"
            tile_path = output_dir / tile_name
            save_image(tile, tile_path, quality=quality)
            tile_paths.append(tile_path)
            
    logger.info(f"Successfully generated {len(tile_paths)} tiles in {output_dir}")
    return tile_paths
