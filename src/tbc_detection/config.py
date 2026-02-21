import os
import sys
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models"
SRC_DIR = BASE_DIR / "src"

# Add yolo to python path if needed (if cloned separately)
# sys.path.append(str(SRC_DIR / "yolov7"))

# Detection Configuration
WEIGHTS_PATH = MODELS_DIR / "best.pt"
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMG_SIZE = 640

# Post-processing / Classification
TB_THRESHOLDS = {
    'TB3+': {'avg_afb': 10, 'total': 0},      # > 10 avg
    'TB2+': {'avg_afb': 0, 'total': 100},     # 1-10 avg (simplified logic from notebook) -> actually notebook logic is complex
    'TB1+': {'avg_afb': 0, 'total': 29},      # 10-99 total
    'Scanty': {'avg_afb': 0, 'total': 0},     # 1-29 total
}

# Roboflow Configuration (Set these in environment variables for security)
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "zcDIgks11LAMc0lolfUP")
ROBOFLOW_WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE", "citra")
ROBOFLOW_PROJECT = os.getenv("ROBOFLOW_PROJECT", "tes-j15gl")
ROBOFLOW_VERSION = int(os.getenv("ROBOFLOW_VERSION", "11"))

# Paths
DATASET_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "output"

# Ensure directories exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
