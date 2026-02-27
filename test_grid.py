import cv2
import numpy as np
from pathlib import Path
import sys

def get_shift(p1, p2):
    img1 = cv2.imread(p1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
    if img1 is None or img2 is None: return None
    img1 = cv2.resize(img1, (0,0), fx=0.25, fy=0.25)
    img2 = cv2.resize(img2, (0,0), fx=0.25, fy=0.25)
    
    window = np.outer(np.hanning(img1.shape[0]), np.hanning(img1.shape[1])).astype(np.float32)
    shift, response = cv2.phaseCorrelate(img1.astype(np.float32)*window, img2.astype(np.float32)*window)
    return shift, response

d = Path('datasets/tb1+/25005001A-220')
if not d.exists():
    d = Path('datasets/scanty/25001201A-206')

files = sorted(list(d.glob('*.JPG')), key=lambda p: int(''.join(filter(str.isdigit, p.stem))))
if len(files) == 0:
    print('No files found')
    sys.exit(0)

print('File 0:', files[0].name)
print('File 14:', files[14].name)
print('File 15:', files[15].name)
print('File 19:', files[19].name)
print('File 20:', files[20].name)

# 15x20 test
s_0_1, r_0_1 = get_shift(str(files[0]), str(files[1]))
print(f'Shift 0 -> 1 (Right neighbor if 15x20/20x15): {s_0_1}, response: {r_0_1}')

s_19_20, r_19_20 = get_shift(str(files[19]), str(files[20]))
print(f'Shift 19 -> 20 (Snake right neighbor if 15x20, else below): {s_19_20}, response: {r_19_20}')

s_0_20, r_0_20 = get_shift(str(files[0]), str(files[20]))
print(f'Shift 0 -> 20 (Below neighbor if 15x20, typewriter): {s_0_20}, response: {r_0_20}')

s_0_15, r_0_15 = get_shift(str(files[0]), str(files[15]))
print(f'Shift 0 -> 15 (Below neighbor if 20x15, typewriter): {s_0_15}, response: {r_0_15}')

s_14_15, r_14_15 = get_shift(str(files[14]), str(files[15]))
print(f'Shift 14 -> 15 (Snake below neighbor if 20x15): {s_14_15}, response: {r_14_15}')
