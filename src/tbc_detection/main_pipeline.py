import argparse
import sys
from pathlib import Path
import subprocess

try:
    from .config import DATASET_DIR, WEIGHTS_PATH
    from .data_loader import download_dataset
except ImportError:
    from config import DATASET_DIR, WEIGHTS_PATH
    from data_loader import download_dataset

# Path to python executable
PYTHON_EXE = sys.executable
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DETECT_SCRIPT = Path(__file__).resolve().parent / "detect.py"

def run_pipeline(source=None, weights=None, conf=0.25, download_data=False):
    """
    Run the full TB detection pipeline.
    """
    # 1. Data Setup
    if download_data:
        print("--- Step 1: Downloading Dataset ---")
        dataset_path = download_dataset()
        if source is None:
            # Auto-set source to test images in downloaded dataset
            source = dataset_path / "test" / "images"
            print(f"Source auto-set to: {source}")
    
    if source is None:
        print("Error: No source provided. Use --source or --download-data")
        return

    # 2. Detection
    print(f"\n--- Step 2: Running Detection on {source} ---")
    weights = weights or WEIGHTS_PATH
    
    cmd = [
        PYTHON_EXE, str(DETECT_SCRIPT),
        "--source", str(source),
        "--weights", str(weights),
        "--conf", str(conf),
        "--save-txt",
        "--save-conf"
    ]
    
    print(f"Executing: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TB Detection Pipeline Integration")
    parser.add_argument("--source", type=str, help="Path to images or video")
    parser.add_argument("--weights", type=str, default=str(WEIGHTS_PATH), help="Path to model weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--download-data", action="store_true", help="Download dataset from Roboflow before running")
    
    args = parser.parse_args()
    
    try:
        run_pipeline(
            source=args.source,
            weights=args.weights,
            conf=args.conf,
            download_data=args.download_data
        )
    except Exception as e:
        print(f"Pipeline Failed: {e}")
