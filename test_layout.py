import cv2
import numpy as np
from pathlib import Path
import sys

def get_shift(p1, p2, dx_expected, dy_expected):
    img1 = cv2.imread(p1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
    
    # Check overlap based on expected direction
    h, w = img1.shape
    overlap_ratio = 0.3
    
    if dx_expected > 0: # Right neighbor
        crop1 = img1[:, int(w*(1-overlap_ratio)):]
        crop2 = img2[:, :int(w*overlap_ratio)]
    else: # Below neighbor
        crop1 = img1[int(h*(1-overlap_ratio)):, :]
        crop2 = img2[:int(h*overlap_ratio), :]
        
    min_h = min(crop1.shape[0], crop2.shape[0])
    min_w = min(crop1.shape[1], crop2.shape[1])
    crop1 = crop1[:min_h, :min_w]
    crop2 = crop2[:min_h, :min_w]
        
    window = np.outer(np.hanning(crop1.shape[0]), np.hanning(crop1.shape[1])).astype(np.float32)
    shift, response = cv2.phaseCorrelate(crop1.astype(np.float32)*window, crop2.astype(np.float32)*window)
    return response

d = Path('datasets/scanty/25001201A-206')
files = sorted(list(d.glob('*.JPG')), key=lambda p: int(''.join(filter(str.isdigit, p.stem))))
files = files[:300]

print('Testing 15 rows x 20 cols (standard wide)...')
# Check row wrapping at col 20 (idx 19 -> 20 should NOT be right neighbor, but 0->20 should be below)
print('Right 14->15 response:', get_shift(str(files[14]), str(files[15]), 1, 0))
print('Right 19->20 response:', get_shift(str(files[19]), str(files[20]), 1, 0))

