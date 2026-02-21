import os
import cv2
import numpy as np
import math
from pathlib import Path
from colorama import Fore, Back, Style

try:
    from .config import TB_THRESHOLDS, OUTPUT_DIR
except ImportError:
    from config import TB_THRESHOLDS, OUTPUT_DIR
    
# Placeholder for Keras model interaction if available
# from tensorflow.keras.models import load_model

class PostProcessor:
    def __init__(self, output_dir=None):
        self.output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
        self.crop_dir = self.output_dir / "crop"
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.crop_count = 0
        self.positive_fovs = 0
        self.total_afb = 0
        
        # Initialize counters for second-stage classification
        self.class_counts = {
            'ARTEFACT': 0,
            'BLUEAFB': 0,
            'FUNGI': 0,
            'REDAFB': 0
        }
        
    def save_crop(self, image, xyxy, class_id):
        """
        Save a cropped object from the original image based on bounding box.
        """
        x1, y1, x2, y2 = map(int, xyxy)
        crop_img = image[y1:y2, x1:x2]
        
        if crop_img.size == 0:
            return

        filename = f"{self.crop_count}.jpg"
        filepath = self.crop_dir / filename
        cv2.imwrite(str(filepath), crop_img)
        self.crop_count += 1
        return filepath

    def process_detections(self, image_path, detections, image_shape):
        """
        Process detections for a single image:
        - Count AFBs
        - Determine if FoV is positive
        - (Optional) Run second stage classifier on crops
        """
        # Determine strict positivity (notebook logic: if any detection exists -> positive?)
        # Logic from notebook: `imagepositive = imagepositive + 1` happens if `s` (string of detections) is not empty
        
        num_detections = len(detections)
        if num_detections > 0:
            self.positive_fovs += 1
            self.total_afb += num_detections
            
        return num_detections

    def classify_stage_2(self, crop_folder):
        """
        Mock implementation of the second stage classifier from the notebook (Keras model).
        The notebook uses a .h5 model to classify crops into ARTEFACT, BLUEAFB, FUNGI, REDAFB.
        """
        # TODO: Load actual model if user provides .h5 path
        # model = load_model("DLStage2_50_10.h5")
        
        # For now, we simulate or just count based on filename presence if no model
        # Real implementation would iterate over crops and predict
        pass

    def generate_report(self, total_images):
        """
        Generate final classification report based on collected stats.
        Implements the logic from the notebook's "Clasifikasi Stage-2" section.
        """
        avg_afb_per_image = math.ceil(self.total_afb / total_images) if total_images > 0 else 0
        
        # Logic for AFBav2 (average AFB per positive FoV)
        if self.positive_fovs > 0:
            avg_afb_positive = math.ceil(self.total_afb / self.positive_fovs)
        else:
            avg_afb_positive = 0
            
        negative_fovs = total_images - self.positive_fovs
        
        print("\n" + Fore.BLACK + '='*45)
        print(Fore.BLACK + '               RESULT [Yolov7]               ')
        print(Fore.BLACK + '='*45)
        print(Fore.BLUE + f'Total Field of View          : {total_images} images')
        print(Fore.BLUE + f'Total Boxes (Cropped)        : {self.total_afb} AFB')
        
        print(Fore.BLACK + '='*45)
        print(Fore.BLACK + '               RESULT [Yolov7_opt]           ')
        print(Fore.BLACK + '='*45)
        print(Fore.BLUE + f'Total FoVs(+)                : {self.positive_fovs}  FoVs')
        print(Fore.BLUE + f'Total FoVs(-)                : {negative_fovs}  FoVs')
        print(Fore.BLUE + f'Av AFB/FoVs(+)               : {avg_afb_positive} AFB/FoVs(+)')
        
        # Classification Logic (Stage 2)
        # Note: The notebook logic had some specific thresholds
        result = "Negative"
        
        if avg_afb_positive > 5:
            result = "TB 3+"
        elif (self.total_afb > 101) and (avg_afb_positive < 6):
            result = "TB 2+"
        elif (self.total_afb > 29) and (self.total_afb < 101):
            result = "TB 1+"
        elif (self.total_afb > 0) and (self.total_afb < 30):
            result = f"Scanty, {math.ceil(self.total_afb/3)} AFB"
            
        print(Fore.BLUE + f"Classification Result        :" + Back.WHITE + Fore.RED + f" {result} ")
        print(Fore.BLUE + Back.RESET + '-'*45)
