import cv2
import glob

files = glob.glob('datasets/tb3+/*/*.jpg')
if files:
    print(files[0], cv2.imread(files[0]).shape)
