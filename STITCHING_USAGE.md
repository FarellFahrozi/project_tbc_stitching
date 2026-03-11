# 🧬 Microscopy Image Stitching Pipeline - Tier 3

A high-performance Python CLI tool explicitly engineered to stitch hundreds of microscopic imaging tiles (e.g. TBC Sputum) into seamless, native-resolution gigapixel mosaics.

This pipeline operates automatically without requiring manually crafted templates for grid sizes. It optimizes memory by executing sub-array region-of-interest (ROI) feather blending, allowing infinite scalability without RAM bottlenecks or out-of-memory crashes.

---

## 🎯 Core Features

### 1. **Auto-Grid Dimension Detection**
The tool automatically guesses the most appropriate grid structure (e.g. parsing 300 pictures into a `15 x 20` mapping) maximizing width layout typical for microscopy slides. 

* **Feature: Auto-Truncation Constraints**: If a dataset over-scans intentionally (e.g. outputs 307 images for a 300 grid), the pipeline will aggressively truncate the input strictly to 300 to enforce a flawless square map.

### 2. **Dual Tracking Modes**
* **Grid Tracking (`--mode grid`)**: The default lightning-fast pipeline. Automatically guesses adjacent tiles via index positions and executes **Phase Correlation Optimization** and Global Least Squares tuning to squeeze coordinates tighter together mathematically. *Best for datasets with perfectly sequential unskippable files*.
* **Feature Tracking (`--mode feature`)**: A visually robust AI jigsaw mode using **SIFT / LoFTR**. Scans physical radius bounds independently of the file index to search for overlapped imagery. *Required for datasets missing internal sequence files (e.g., skips from IMG_3202 suddenly to IMG_3204)*.

### 3. **Memory Constrained Warping**
Legacy stitches attempt to hold 300 massive empty canvas layers simultaneously in memory. This tool automatically calculates exact geometric **Bounding Boxes** locally, blending only necessary overlapping sub-arrays. Decreases memory latency exponentially (-95% RAM utilization).

### 4. **Native Output Resolution Clamping**
Regardless of canvas deformations, the output is instantly resized proportionally (`cv2.resize`) back down to the **exact dimensions of an original single input picture** (e.g. `3072x2304`). Assures seamless integration back into standard computer-vision routines like YOLO detection models without scaling issues. 

---

## 🚀 How to Run

Before running, ensure your datasets are contained within a folder (e.g. `datasets/scanty/25001201A-206`).

### ☁️ Google Colab Execution
When running in Google Colab, make sure to mount your Google Drive and set the folder paths correctly so that you don't run out of temporary disk space.

```bash
# Example: Running the stitching process and saving to Google Drive
!python -m src.main --input "/content/drive/MyDrive/datasets/scanty/25001201A-206" --output "/content/drive/MyDrive/projects_output"
```

### Basic Single Folder Execution (Local)
Process one folder with default Auto-Grid settings:
```bash
uv run python -m src.main --input "datasets/scanty/25001201A-206" --output "projects_output"
```

### Advanced Mode: Sequence-Broken Datasets
If your dataset physically misses numbered iterations (causing the grid builder to glitch structurally out of bounds), fall back to exact Feature extraction:
```bash
uv run python -m src.main --input "datasets/scanty/25001201A-206" --output "projects_output" --mode feature
```
*Note: Feature matching is hardware heavy and takes significantly longer, but prevents broken grids*.

### Batch Execution (All Folders)
Stitch every subdirectory inside a parent folder sequentially:
```bash
uv run python -m src.main --input "datasets/tb1+" --output "projects_output" --all
```

---

## ⚙️ Pipeline Parameters & Flags

You can customize exact stitching behavior using the following arguments:

| Flag | Options / Action | Description |
|------|-----------------|-------------|
| `--mode` | `grid`, `feature` | Chooses layout tracking logic. Use `grid` for speed, `feature` to repair missing-image structural gaps. |
| `--blend` | `multiband`, `linear` | Rendering logic. Multi-band Laplacian is cleaner but heavier. Linear feathering is extremely fast. |
| `--overlap` | Decimal (Default: `0.3`) | The estimated overlap percentage of pictures. 30% overlap means images touch horizontally by 30%. |
| `--transform` | `auto`, `homography`, `affine`, `translation` | Geometry enforcement type. Affine is best for microscopy structural preservation.  |
| `--max-dim` | Integer (e.g. `3072`) | Squeezes each individual tile to a maximum width/height prior to processing to conserve CPU cycle speeds. |
| `--no-enhance` | `store_true` | Disables Contrast Limited Adaptive Histogram Equalization (CLAHE). Only use if colors look washed out natively. |
| `--denoise` | `store_true` | Adds a de-noising pass to smooth raw input variables prior to generating tracking pairs. Heavily lowers speeds. |
| `--rows` / `--cols` | Integer | Override the mathematical auto-grid layout (e.g. force `20` cols instead of `15`). |
| `--export-tiles` | `store_true` | Saves intermediate warped array slices separately to disk prior to blending map execution for debugging. |
| `--no-gpu` | `store_true` | Blocks LoFTR PyTorch dependencies entirely and forces SIFT-only mathematical keypoint tracking. |

## 💡 Recommended Settings for Maximum Quality (TB Sputum)
For the most absolute perfect mosaic rendering, use visual matching (`feature`), force purely `affine` matrix transforms, and execute highest quality Multiband Blending with CLAHE natively enabled:

```bash
uv run python -m src.main -i "datasets/scanty/25001201A-206" -o "projects_output" --mode feature --transform affine --blend multiband
```
