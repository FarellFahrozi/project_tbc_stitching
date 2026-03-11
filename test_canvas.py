import numpy as np
import cv2

tile_w = 3072
tile_h = 2304
overlap = 0.5
rows = 4
cols = 5

step_x = int(tile_w * (1 - overlap))
step_y = int(tile_h * (1 - overlap))

transforms = []
for r in range(rows):
    for c in range(cols):
        H = np.eye(3, dtype=np.float64)
        H[0, 2] = c * step_x
        H[1, 2] = r * step_y
        transforms.append(H)

print('transforms len:', len(transforms))

corners = np.float64([[0, 0], [tile_w, 0], [tile_w, tile_h], [0, tile_h]])
all_x, all_y = [], []
for H in transforms:
    t = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H).reshape(-1, 2)
    all_x.extend(t[:, 0].tolist())
    all_y.extend(t[:, 1].tolist())

min_x, max_x = min(all_x), max(all_x)
min_y, max_y = min(all_y), max(all_y)
print('max_x:', max_x, 'max_y:', max_y)
canvas_w = int(np.ceil(max_x - min_x))
canvas_h = int(np.ceil(max_y - min_y))
print('canvas_w:', canvas_w, 'canvas_h:', canvas_h)
