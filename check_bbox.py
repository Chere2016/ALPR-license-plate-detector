import os
import cv2

fname = "025-95_113-143&316_328&403-328&403_170&414_143&316_301&305-0_0_22_27_27_33_16-37-15.jpg"
parts = fname.replace('.jpg', '').split('-')

# bbox
bbox_str = parts[2].split('_')
b_x1, b_y1 = map(int, bbox_str[0].split('&'))
b_x2, b_y2 = map(int, bbox_str[1].split('&'))
print(f"Provided BBox : x=[{min(b_x1, b_x2)}, {max(b_x1, b_x2)}], y=[{min(b_y1, b_y2)}, {max(b_y1, b_y2)}]")

# vertices
verts = parts[3].split('_')
xs = []
ys = []
for v in verts:
    x, y = map(int, v.split('&'))
    xs.append(x)
    ys.append(y)
print(f"Vertices BBox : x=[{min(xs)}, {max(xs)}], y=[{min(ys)}, {max(ys)}]")
