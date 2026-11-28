import cv2
import os

image_path = r"D:\MachineLearning\purple_sunbird\Bird\Images\0e1fa5208b10a2ef.jpg"
label_path = r"D:\MachineLearning\purple_sunbird\Bird\Label\0e1fa5208b10a2ef.txt"

img = cv2.imread(image_path)
if img is None:
    raise ValueError("Image not found!")

# Read the label file
with open(label_path, "r") as f:
    line = f.readline().strip()
    
if line:
    # Split the line: ['Bird', '425.897', '303.814', '805.464', '595.155']
    parts = line.split()
    class_name = parts[0]
    xmin, ymin, xmax, ymax = map(float, parts[1:5])
    
    # Draw rectangle
    cv2.rectangle(img, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 255, 0), 2)
    
    # Draw label text
    cv2.putText(img, class_name, (int(xmin), int(ymin) - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

# Save the output instead of showing it
out_path = r"D:\MachineLearning\purple_sunbird\Bird\test_output.jpg"
cv2.imwrite(out_path, img)
print(f"Box drawn successfully! Open this file to check: {out_path}")