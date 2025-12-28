"""
Script 1: 01_prepare_data.py (Preprocessing)
Goal: Convert raw face images into a dataset ready for CNN training.
- Detect eyes using dlib's 68 face landmarks
- Crop and resize eye region to 32x32 pixels
- Normalize pixel values (0-1)
- Apply data augmentation to increase dataset size
- Save processed images to dataset_ready/[class_name]
"""

import os
import cv2
import dlib
import numpy as np
from imutils import face_utils

# Configuration
RAW_DATASET_PATH = "dataset_raw"
READY_DATASET_PATH = "dataset_ready"
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"
EYE_SIZE = (32, 32)  # Strictly required by reference paper architecture

# Data Augmentation Settings
ENABLE_AUGMENTATION = True
AUGMENTATION_MULTIPLIER = 20  # Generate this many augmented versions per image

# Class names (folder names)
CLASSES = ["atas", "bawah", "kanan", "kiri", "tengah"]

def augment_image(image):
    """
    Apply various augmentations to an image.
    Returns a list of augmented images.
    """
    augmented = []
    
    # Original
    augmented.append(image.copy())
    
    # Brightness variations
    for alpha in [0.7, 0.85, 1.15, 1.3]:  # Darker to brighter
        bright = cv2.convertScaleAbs(image, alpha=alpha, beta=0)
        augmented.append(bright)
    
    # Contrast variations
    for alpha in [0.8, 1.2]:
        contrast = cv2.convertScaleAbs(image, alpha=alpha, beta=10)
        augmented.append(contrast)
    
    # Gaussian blur (slight)
    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    augmented.append(blurred)
    
    # Add slight noise
    noise = np.random.normal(0, 10, image.shape).astype(np.uint8)
    noisy = cv2.add(image, noise)
    augmented.append(noisy)
    
    # Rotation variations (small angles)
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    for angle in [-10, -5, 5, 10]:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(rotated)
    
    # Horizontal shift (small)
    for tx in [-3, 3]:
        M = np.float32([[1, 0, tx], [0, 1, 0]])
        shifted = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(shifted)
    
    # Vertical shift (small)
    for ty in [-3, 3]:
        M = np.float32([[1, 0, 0], [0, 1, ty]])
        shifted = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(shifted)
    
    # Scale variations
    for scale in [0.9, 1.1]:
        M = cv2.getRotationMatrix2D(center, 0, scale)
        scaled = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(scaled)
    
    return augmented[:AUGMENTATION_MULTIPLIER]  # Limit to multiplier

def get_eye_region(shape, eye_points):
    """
    Extract eye region coordinates from facial landmarks.
    Left eye: points 36-41
    Right eye: points 42-47
    """
    eye = shape[eye_points[0]:eye_points[1]]
    
    # Get bounding box for the eye
    x_min = np.min(eye[:, 0])
    x_max = np.max(eye[:, 0])
    y_min = np.min(eye[:, 1])
    y_max = np.max(eye[:, 1])
    
    # Add padding around the eye
    padding_x = int((x_max - x_min) * 0.3)
    padding_y = int((y_max - y_min) * 0.5)
    
    x_min = max(0, x_min - padding_x)
    x_max = x_max + padding_x
    y_min = max(0, y_min - padding_y)
    y_max = y_max + padding_y
    
    return int(x_min), int(y_min), int(x_max), int(y_max)

def crop_eyes(image, shape):
    """
    Crop both eyes from the face and combine them.
    Returns a combined eye region resized to 32x32.
    """
    # Left eye: landmarks 36-41
    left_eye_coords = get_eye_region(shape, (36, 42))
    # Right eye: landmarks 42-47
    right_eye_coords = get_eye_region(shape, (42, 48))
    
    # Extract eye regions
    lx1, ly1, lx2, ly2 = left_eye_coords
    rx1, ry1, rx2, ry2 = right_eye_coords
    
    left_eye = image[ly1:ly2, lx1:lx2]
    right_eye = image[ry1:ry2, rx1:rx2]
    
    # Check if eyes were detected properly
    if left_eye.size == 0 or right_eye.size == 0:
        return None
    
    # Combine both eyes horizontally
    # First, resize each eye to have the same height
    target_height = 32
    
    if left_eye.shape[0] > 0 and left_eye.shape[1] > 0:
        left_aspect = left_eye.shape[1] / left_eye.shape[0]
        left_eye = cv2.resize(left_eye, (int(target_height * left_aspect), target_height))
    else:
        return None
        
    if right_eye.shape[0] > 0 and right_eye.shape[1] > 0:
        right_aspect = right_eye.shape[1] / right_eye.shape[0]
        right_eye = cv2.resize(right_eye, (int(target_height * right_aspect), target_height))
    else:
        return None
    
    # Combine eyes
    combined = np.hstack([left_eye, right_eye])
    
    # Resize to 32x32
    combined_resized = cv2.resize(combined, EYE_SIZE)
    
    return combined_resized

def process_single_eye(image, shape, eye_points):
    """
    Process a single eye region.
    Returns eye region resized to 32x32.
    """
    x1, y1, x2, y2 = get_eye_region(shape, eye_points)
    
    # Ensure coordinates are within image bounds
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    eye_region = image[y1:y2, x1:x2]
    
    if eye_region.size == 0:
        return None
    
    # Resize to 32x32
    eye_resized = cv2.resize(eye_region, EYE_SIZE)
    
    return eye_resized

def preprocess_image(image_path, detector, predictor):
    """
    Process a single image:
    1. Detect face
    2. Detect facial landmarks
    3. Extract and crop eye region
    4. Resize to 32x32
    5. Normalize pixel values
    """
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        print(f"  [ERROR] Cannot read image: {image_path}")
        return None
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = detector(gray, 1)
    
    if len(faces) == 0:
        print(f"  [WARNING] No face detected: {image_path}")
        return None
    
    # Use the first detected face
    face = faces[0]
    
    # Get facial landmarks
    shape = predictor(gray, face)
    shape = face_utils.shape_to_np(shape)
    
    # Option 1: Use combined eyes
    eye_image = crop_eyes(image, shape)
    
    # Option 2: Use only left eye (uncomment if preferred)
    # eye_image = process_single_eye(image, shape, (36, 42))
    
    if eye_image is None:
        print(f"  [WARNING] Could not extract eyes: {image_path}")
        return None
    
    # Normalize pixel values to 0-1
    eye_normalized = eye_image.astype(np.float32) / 255.0
    
    # Convert back to 0-255 for saving (will normalize again during training)
    eye_to_save = (eye_normalized * 255).astype(np.uint8)
    
    return eye_to_save

def main():
    print("=" * 60)
    print("Eye Dataset Preprocessing Script")
    print("=" * 60)
    
    # Check if predictor file exists
    if not os.path.exists(PREDICTOR_PATH):
        print(f"[ERROR] Predictor file not found: {PREDICTOR_PATH}")
        print("Please download shape_predictor_68_face_landmarks.dat from:")
        print("http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        return
    
    # Initialize dlib's face detector and landmark predictor
    print("\n[INFO] Loading dlib face detector and landmark predictor...")
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(PREDICTOR_PATH)
    print("[INFO] Models loaded successfully!")
    
    # Create output directory
    if not os.path.exists(READY_DATASET_PATH):
        os.makedirs(READY_DATASET_PATH)
    
    # Statistics
    total_processed = 0
    total_failed = 0
    
    # Process each class
    for class_name in CLASSES:
        input_folder = os.path.join(RAW_DATASET_PATH, class_name)
        output_folder = os.path.join(READY_DATASET_PATH, class_name)
        
        if not os.path.exists(input_folder):
            print(f"\n[WARNING] Folder not found: {input_folder}")
            continue
        
        # Create output class folder
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        
        print(f"\n[PROCESSING] Class: {class_name}")
        print("-" * 40)
        
        # Get all image files
        image_files = [f for f in os.listdir(input_folder) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        class_processed = 0
        class_failed = 0
        class_augmented = 0
        
        for idx, image_file in enumerate(image_files):
            input_path = os.path.join(input_folder, image_file)
            base_name = os.path.splitext(image_file)[0]
            ext = os.path.splitext(image_file)[1]
            
            # Process image
            processed_image = preprocess_image(input_path, detector, predictor)
            
            if processed_image is not None:
                if ENABLE_AUGMENTATION:
                    # Generate augmented versions
                    augmented_images = augment_image(processed_image)
                    for aug_idx, aug_image in enumerate(augmented_images):
                        output_path = os.path.join(output_folder, f"{base_name}_aug{aug_idx:02d}{ext}")
                        cv2.imwrite(output_path, aug_image)
                        class_augmented += 1
                    print(f"  [OK] {image_file} -> {len(augmented_images)} augmented versions")
                else:
                    # Save original processed image only
                    output_path = os.path.join(output_folder, image_file)
                    cv2.imwrite(output_path, processed_image)
                    print(f"  [OK] {image_file} -> {output_path}")
                class_processed += 1
            else:
                class_failed += 1
        
        if ENABLE_AUGMENTATION:
            print(f"\n  Class '{class_name}': {class_processed} processed, {class_augmented} augmented images, {class_failed} failed")
            total_processed += class_augmented
        else:
            print(f"\n  Class '{class_name}': {class_processed} processed, {class_failed} failed")
            total_processed += class_processed
        total_failed += class_failed
    
    # Summary
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"Total images generated: {total_processed}")
    print(f"Total images failed: {total_failed}")
    if ENABLE_AUGMENTATION:
        print(f"Augmentation: ENABLED (x{AUGMENTATION_MULTIPLIER})")
    print(f"Output folder: {READY_DATASET_PATH}")
    print("\nDataset is ready for training with 02_train_model.py")

if __name__ == "__main__":
    main()
