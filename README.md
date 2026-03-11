# 🧬 Microscopy Image Stitching & TBC Detection Pipeline

A high-performance Python toolkit explicitly engineered for end-to-end processing of microscopy images, specifically tailored for **Tuberculosis (TBC) Sputum analysis**. This project handles stitching hundreds of microscopic imaging tiles into seamless, native-resolution gigapixel mosaics, and subsequently runs state-of-the-art YOLOv7 detection to classify the severity of the bacteria structure.

---

## 🏗️ Pipeline Architecture Flowchart

```mermaid
graph TD
    A[Raw Microscopy Image Tiles] --> B{Choose Stitching Mode}
    
    subgraph Stitching Pipeline
    B -->|"Grid Mode (Fast, Sequential)"| C[Phase Correlation Optimization]
    B -->|"Feature Mode (Robust, Missing Tiles)"| D[SIFT / LoFTR Matching]
    C --> E[Compute Global Transformations]
    D --> E
    E --> F["Memory Constrained Warping (Bounding Box Calculation)"]
    F --> G[Multiband / Linear Blending]
    G --> H[Native Output Resolution Clamping]
    end
    
    H --> I[Gigapixel Mosaic Result]
    
    I --> J[YOLOv7 TBC Detection Pipeline]
    
    subgraph TBC Detection Pipeline
    J --> K[Object Detection & BBox Generation]
    K --> L[AFB Cropping & Counting]
    L --> M[Field of View Analysis]
    M --> N["Severity Classification (Negatif, Scanty, 1+, 2+, 3+)"]
    end
    
    N --> O[Final Detection Report]

    style A fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style I fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style O fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
```

---

## 🎯 Core Features

### 1. 🔍 Advanced Stitching Engine (Tier 3 Hybrid)
* **Auto-Grid Dimension Detection:** Automatically calculates optimal grid maps (e.g. 300 pictures into 15x20) and enforces constraint structures by aggressively truncating extra input.
* **Dual Tracking Modes:**
    * **Grid Tracking:** Lightning-fast pipeline for sequential datasets utilizing Phase Correlation and Global Least Squares.
    * **Feature Tracking:** Visual jigsaw solver using SIFT / LoFTR to overcome missing sequences.
* **Memory Constrained Warping:** Avoids massive OOM (Out Of Memory) crashes by utilizing sub-array ROI blending, lowering RAM footprints up to -95%.
* **Resolution Clamping:** Ensures the output mosaic fits back into original single-picture scale boundaries, making it ML-prediction ready.

### 2. 🦠 TBC Target Detection (YOLOv7)
* Automatically counts detected AFB (Acid-Fast Bacilli).
* Estimates field of view (FoV) positively tracking microbes.
* Categorizes exact severity ranking (`Negatif`, `Scanty`, `1+`, `2+`, `3+`).

---

## 🚀 Installation & Prerequisites

This project uses `uv` for lightning-fast dependency management and requires Python >= 3.10.

```bash
# Clone the repository
git clone https://github.com/FarellFahrozi/stitching_mosaic_images.git
cd stitching_mosaic_images

# Synchronize dependencies
uv sync
```

Ensure the `src/yolov7` repository module exists for the detection feature. If missing:
```bash
git clone https://github.com/WongKinYiu/yolov7.git src/yolov7
```

### ☁️ Google Colab Setup & Folder Management
To run this project smoothly in Google Colab without path-related errors, follow these steps:

1. **Mount Google Drive & Clone Repository:**
   It is highly recommended to mount Google Drive for handling large datasets and saving results.
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   
   !git clone https://github.com/FarellFahrozi/stitching_mosaic_images.git
   %cd stitching_mosaic_images
   ```

2. **Install the required dependencies:**
   ```python
   !pip install -r requirements.txt
   ```

3. **(Optional) Clone YOLOv7 if detection is needed:**
   ```python
   !git clone https://github.com/WongKinYiu/yolov7.git src/yolov7
   ```

4. **Managing Folders (Datasets, Models, and Outputs):**
   When running on Colab, Colab's local storage is temporary. You should link your Google Drive folders to the project directory or reference them directly.
   
   * **Linking Datasets & Models:**
     ```python
     # Make a symbolic link from your Drive to the project's datasets folder
     !ln -s "/content/drive/MyDrive/Your_Dataset_Folder" ./datasets/colab_dataset
     
     # Make sure your YOLOv7 weights are available (e.g. copying from drive)
     !mkdir -p models
     !cp "/content/drive/MyDrive/Your_Model_Folder/best.pt" ./models/best.pt
     ```
   * **Saving Output to Drive:**
     When running the scripts, point the `--output` or `--source` flags directly to your Google Drive to permanently save your results.
     ```bash
     !python -m src.main -i "./datasets/colab_dataset" -o "/content/drive/MyDrive/Stitch_Output"
     ```

---

## 🕹️ General Usage Guide

### Part A: Image Stitching

Stitch an individual folder utilizing auto-grid settings natively:
```bash
uv run python -m src.main --input "datasets/scanty/25001201A-206" --output "projects_output"
```

**Advanced Configuration Options:**
* `--mode feature`: For unstructured/sequence-missing datasets.
* `--blend multiband` / `--blend linear`: Rendering blending logic.
* `--transform affine`: Better structure preservation for microscopy.
* `--no-gpu`: Disable PyTorch Deep Learning (only relies on mathematical SIFT).
* `--export-tiles`: Useful for exporting intermediate warped arrays.

**Recommended High-Quality Setting:**
```bash
uv run python -m src.main -i "datasets/scanty/25001201A-206" -o "projects_output" --mode feature --transform affine --blend multiband
```

### Part B: TBC Bacteria Detection

Scan an imagery folder or an output mosaic to determine AFB concentration:
```bash
uv run python src/tbc_detection/main_pipeline.py --source "Positif 3+/25006901A4-265" --weights "models/best.pt" --conf 0.25
```

**Understanding the Result Output:**
The pipeline generates localized prediction pictures bounding the bacilli inside `/runs/detect/exp*/` paths, resulting in metrics:
```text
=============================================
               RESULT [Yolov7_opt]
=============================================
Total FoVs(+)                : 16  FoVs
Total FoVs(-)                : 4  FoVs
Av AFB/FoVs(+)               : 3 AFB/FoVs(+)
Classification Result        : TB 1+ 
---------------------------------------------
```

---

## 🛠️ Troubleshooting

- **Memory Errors (`ArrayMemoryError`):** Lower `--max-dim` resizing arguments or reduce `--rows` and `--cols` inputs. Ensure you are running 64-bit Python.
- **YOLOv7 Module Not Found:** Make sure `src/yolov7` is properly cloned natively into the source code structure.
- **Missing Overlaps (Grid Failures):** Use `--mode feature` when your dataset sequence skips indices abruptly to force deep visual parsing instead of array math calculation.

---
_Engineered for modern Python ecosystems running robust CV microscopy tasks._
