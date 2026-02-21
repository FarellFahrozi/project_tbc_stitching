import os
import shutil
from pathlib import Path
from roboflow import Roboflow

try:
    from .config import (
        ROBOFLOW_API_KEY, 
        ROBOFLOW_WORKSPACE, 
        ROBOFLOW_PROJECT, 
        ROBOFLOW_VERSION, 
        DATASET_DIR
    )
except ImportError:
    # Allow running as standalone script or from parent
    from config import (
        ROBOFLOW_API_KEY, 
        ROBOFLOW_WORKSPACE, 
        ROBOFLOW_PROJECT, 
        ROBOFLOW_VERSION, 
        DATASET_DIR
    )

def download_dataset(api_key=None, workspace=None, project_name=None, version=None):
    """
    Download dataset from Roboflow in YOLOv7 format.
    """
    api_key = api_key or ROBOFLOW_API_KEY
    workspace = workspace or ROBOFLOW_WORKSPACE
    project_name = project_name or ROBOFLOW_PROJECT
    version = version or ROBOFLOW_VERSION

    if api_key == "YOUR_API_KEY_HERE":
        raise ValueError("Roboflow API Key not set. Please set ROBOFLOW_API_KEY in environment variables or config.py")

    print(f"Downloading dataset: {project_name} (v{version}) from {workspace}...")
    
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)
    dataset = project.version(version).download("yolov7")
    
    # Roboflow downloads to a folder named {project_name}-{version} in current dir by default
    # We might want to move it to DATASET_DIR
    downloaded_path = Path(dataset.location)
    target_path = DATASET_DIR / f"{project_name}-v{version}"
    
    if downloaded_path.exists() and downloaded_path != target_path:
        if target_path.exists():
            shutil.rmtree(target_path)
        shutil.move(str(downloaded_path), str(target_path))
        print(f"Dataset moved to: {target_path}")
        return target_path
    
    return downloaded_path

if __name__ == "__main__":
    try:
        path = download_dataset()
        print(f"Success! Dataset at: {path}")
    except Exception as e:
        print(f"Error: {e}")
