"""Detection check script for blind mode object detection."""
import sys
import cv2
import os

# Use .venv312 python path
sys.path.insert(0, r'C:\Users\RAMSHA\Desktop\sensebridge_AI\.venv312\Lib\site-packages')
sys.path.insert(0, r'C:\Users\RAMSHA\Desktop\sensebridge_AI')

from modules.blind_mode import load_yolo_model, run_object_detection

# Load test image from ultralytics assets - use raw string for Windows path
img_path = r'C:\Users\RAMSHA\Desktop\sensebridge_AI\.venv312\Lib\site-packages\ultralytics\assets\bus.jpg'
# Verify path exists
if not os.path.exists(img_path):
    print(f'ERROR: Image not found at: {img_path}')
    sys.exit(1)

img = cv2.imread(img_path)
if img is None:
    print(f'ERROR: Could not load image: {img_path}')
    sys.exit(1)
print(f'Image loaded: {img.shape}')

# Load model
model = load_yolo_model()
print('Model loaded')

# Run detection
annotated, detections, summary = run_object_detection(model, img)
print(f'Summary: {repr(summary)}')
print(f'Detections: {len(detections)}')
if annotated is not None:
    print(f'Annotated shape: {annotated.shape}')
else:
    print('Annotated is None')

print('Detection check completed!')
