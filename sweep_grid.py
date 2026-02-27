import cv2
import numpy as np
from pathlib import Path
import sys

def get_below_shift(p1, p2):
    img1 = cv2.imread(p1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
    
    # Check below overlap
    h, w = img1.shape
    overlap_ratio = 0.3
    
    crop1 = img1[int(h*(1-overlap_ratio)):, :]
    crop2 = img2[:int(h*overlap_ratio), :]
        
    min_h = min(crop1.shape[0], crop2.shape[0])
    min_w = min(crop1.shape[1], crop2.shape[1])
    crop1 = crop1[:min_h, :min_w]
    crop2 = crop2[:min_h, :min_w]
        
    window = np.outer(np.hanning(crop1.shape[0]), np.hanning(crop1.shape[1])).astype(np.float32)
    shift, response = cv2.phaseCorrelate(crop1.astype(np.float32)*window, crop2.astype(np.float32)*window)
    return response

# Test on tb1+ 300 images
d = Path('datasets/tb1+/25005001A-220')
files = sorted(list(d.glob('*.JPG')), key=lambda p: int(''.join(filter(str.isdigit, p.stem))))
if not files:
    print('No files')
    sys.exit()

# Possible column counts for 300
candidates = [10, 12, 15, 20, 25, 30]
best_n = None
best_score = -1

for n_cols in candidates:
    # Check if 0 is above n_cols
    score = get_below_shift(str(files[0]), str(files[n_cols]))
    print(f'Testing {n_cols} cols: response = {score}')
    if score > best_score:
        best_score = score
        best_n = n_cols

# Test Right Shift
def get_right_shift(p1, p2):
    img1 = cv2.imread(p1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
    h, w = img1.shape
    overlap_ratio = 0.3
    crop1 = img1[:, int(w*(1-overlap_ratio)):]
    crop2 = img2[:, :int(w*overlap_ratio)]
    min_h = min(crop1.shape[0], crop2.shape[0])
    min_w = min(crop1.shape[1], crop2.shape[1])
    crop1 = crop1[:min_h, :min_w]
    crop2 = crop2[:min_h, :min_w]
    window = np.outer(np.hanning(crop1.shape[0]), np.hanning(crop1.shape[1])).astype(np.float32)
    shift, response = cv2.phaseCorrelate(crop1.astype(np.float32)*window, crop2.astype(np.float32)*window)
    return response

print(f"Right 0->1 response: {get_right_shift(str(files[0]), str(files[1]))}")

