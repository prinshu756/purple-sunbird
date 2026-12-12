import cv2
import os

image_path = r"D:\MachineLearning\purple_sunbird\yolo_export\images\train\03be2c0d-frame_0143.jpg"
label_path = r"D:\MachineLearning\purple_sunbird\yolo_export\labels\train\03be2c0d-frame_0143.txt"

img = cv2.imread(image_path)
if img is None:
    raise ValueError("Image not found!")

img_h, img_w = img.shape[:2]
print(f"Image dimensions: {img_w}x{img_h}")

# Read the label file
with open(label_path, "r") as f:
    lines = f.readlines()

print(f"Label lines: {len(lines)}")

for line in lines:
    line = line.strip()
    if not line:
        continue

    print(f"Processing line: {line}")

    # YOLO format: class_id x_center y_center width height (all 0-1 normalized)
    parts = line.split()
    class_id = int(parts[0])
    x_center = float(parts[1])
    y_center = float(parts[2])
    width = float(parts[3])
    height = float(parts[4])

    # Convert YOLO normalized center format to absolute pixel coordinates
    x_center_px = x_center * img_w
    y_center_px = y_center * img_h
    width_px = width * img_w
    height_px = height * img_h

    xmin = int(x_center_px - width_px / 2)
    ymin = int(y_center_px - height_px / 2)
    xmax = int(x_center_px + width_px / 2)
    ymax = int(y_center_px + height_px / 2)

    # Clamp to image bounds
    xmin = max(0, xmin)
    ymin = max(0, ymin)
    xmax = min(img_w, xmax)
    ymax = min(img_h, ymax)

    print(f"  Pixel box: ({xmin}, {ymin}) to ({xmax}, {ymax})")

    # Draw rectangle
    cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 3)

    # Draw label text
    cv2.putText(img, f"Class {class_id}", (xmin, max(ymin - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

# Save the output
out_path = r"D:\MachineLearning\purple_sunbird\Bird\test_output.jpg"
cv2.imwrite(out_path, img)
print(f"\nBox drawn successfully! Output saved to: {out_path}")
print(f"Output file exists: {os.path.exists(out_path)}")
