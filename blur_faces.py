import cv2
import os
from pathlib import Path
import numpy as np

# Define directories
input_dir = Path(__file__).parent / "images"
output_dir = Path(__file__).parent / "blurred_images"

# Create output directory if it doesn't exist
output_dir.mkdir(exist_ok=True)

# Load multiple Haar Cascade classifiers for better detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
face_cascade_alt = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt.xml"
)

# Supported image extensions
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff"}

def blur_faces(image_path, output_path):
    """
    Detect faces in the image using default cascade and blur them with elliptical mask.
    
    Args:
        image_path: Path to the input image
        output_path: Path to save the blurred image
    """
    # Read the image
    image = cv2.imread(str(image_path))
    
    if image is None:
        print(f"Could not read image: {image_path}")
        return False
    
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect faces using only default cascade with higher threshold to avoid false positives
    detected_boxes = []
    
    # Primary detection - default cascade with very high minNeighbors to reduce false positives
    faces1 = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.06,
        minNeighbors=10,
        minSize=(24, 24)
    )
    detected_boxes.extend(faces1)
    
    # Remove duplicate/overlapping detections
    detected_boxes = remove_overlapping_boxes(detected_boxes)
    
    print(f"Detected {len(detected_boxes)} face(s) in {image_path.name}")
    
    # Blur each detected face with elliptical mask
    for (x, y, w, h) in detected_boxes:
        # Add padding to cover entire face including ears and chin
        padding_x = int(w * 0.25)  # 25% padding on width
        padding_y = int(h * 0.35)  # 35% padding on height
        
        x_start = max(0, x - padding_x)
        y_start = max(0, y - padding_y)
        x_end = min(width, x + w + padding_x)
        y_end = min(height, y + h + padding_y)
        
        # Extract the region
        region_width = x_end - x_start
        region_height = y_end - y_start
        face_region = image[y_start:y_end, x_start:x_end].copy()
        
        # Apply moderate blur (less blurry than before)
        blurred_face = cv2.GaussianBlur(face_region, (121, 121), 40)
        
        # Create elliptical mask
        mask = np.zeros((region_height, region_width), dtype=np.uint8)
        center_x = region_width // 2
        center_y = region_height // 2
        axes_x = region_width // 2
        axes_y = region_height // 2
        
        cv2.ellipse(mask, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, 255, -1)
        
        # Apply mask: blend blurred region with original using elliptical mask
        mask_3channel = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0
        blurred_masked = cv2.convertScaleAbs(blurred_face * mask_3channel + face_region * (1 - mask_3channel))
        
        # Replace the face region with the blurred version
        image[y_start:y_end, x_start:x_end] = blurred_masked
    
    # Save the modified image
    cv2.imwrite(str(output_path), image)
    print(f"Saved blurred image to: {output_path}")
    return True

def remove_overlapping_boxes(boxes, overlap_threshold=0.3):
    """
    Remove overlapping bounding boxes by keeping the larger ones.
    """
    if not boxes:
        return boxes
    
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    filtered_boxes = []
    
    for box in boxes:
        x1, y1, w1, h1 = box
        is_overlapping = False
        
        for fbox in filtered_boxes:
            x2, y2, w2, h2 = fbox
            # Calculate intersection over union
            x_inter = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            y_inter = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
            inter_area = x_inter * y_inter
            
            union_area = w1 * h1 + w2 * h2 - inter_area
            iou = inter_area / union_area if union_area > 0 else 0
            
            if iou > overlap_threshold:
                is_overlapping = True
                break
        
        if not is_overlapping:
            filtered_boxes.append(box)
    
    return filtered_boxes

# Process all images in the input directory
print(f"Processing images from: {input_dir}")
print(f"Output directory: {output_dir}\n")

image_count = 0
processed_count = 0

for file in input_dir.iterdir():
    if file.suffix.lower() in image_extensions:
        image_count += 1
        output_path = output_dir / file.name
        
        if blur_faces(file, output_path):
            processed_count += 1

print(f"\n✓ Processed {processed_count}/{image_count} images successfully")
