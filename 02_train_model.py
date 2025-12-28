"""
Script 2: 02_train_model.py (CNN Training)
Goal: Train a CNN model to classify the 5 eye directions.

Architecture (Model 5 from reference paper):
- Input: (32, 32, 3) RGB or (32, 32, 1) Grayscale
- Layer 1: Conv2D (32 filters, 3x3 kernel) -> ReLU -> MaxPool2D (2x2)
- Layer 2: Conv2D (64 filters, 3x3 kernel) -> ReLU -> MaxPool2D (2x2)
- Flatten
- Dense Layer: 20 neurons (ReLU)
- Output Layer: 5 neurons (Softmax)

Hyperparameters:
- Optimizer: Adam
- Batch Size: 16
- Epochs: 50 (with EarlyStopping on validation loss)
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import tensorflow as tf

# Configuration
DATASET_PATH = "dataset_ready"
MODEL_PATH = "my_eye_model.h5"
IMG_SIZE = (32, 32)
BATCH_SIZE = 16
EPOCHS = 100
USE_GRAYSCALE = False  # Set to True for (32, 32, 1) input, False for (32, 32, 3)

# Class names (must match folder names)
CLASSES = ["atas", "bawah", "kanan", "kiri", "tengah"]

def load_dataset():
    """
    Load processed images from dataset_ready folder.
    Returns images and labels as numpy arrays.
    """
    images = []
    labels = []
    
    print("\n[INFO] Loading dataset...")
    
    for class_idx, class_name in enumerate(CLASSES):
        class_folder = os.path.join(DATASET_PATH, class_name)
        
        if not os.path.exists(class_folder):
            print(f"  [WARNING] Folder not found: {class_folder}")
            continue
        
        image_files = [f for f in os.listdir(class_folder) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        print(f"  [LOADING] Class '{class_name}': {len(image_files)} images")
        
        for image_file in image_files:
            image_path = os.path.join(class_folder, image_file)
            
            # Read image
            if USE_GRAYSCALE:
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            else:
                image = cv2.imread(image_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            if image is None:
                continue
            
            # Ensure correct size
            image = cv2.resize(image, IMG_SIZE)
            
            # Normalize pixel values to 0-1
            image = image.astype(np.float32) / 255.0
            
            images.append(image)
            labels.append(class_idx)
    
    images = np.array(images)
    labels = np.array(labels)
    
    # Add channel dimension for grayscale
    if USE_GRAYSCALE:
        images = np.expand_dims(images, axis=-1)
    
    print(f"\n[INFO] Dataset loaded: {len(images)} total images")
    print(f"[INFO] Image shape: {images[0].shape}")
    
    return images, labels

def create_model(input_shape, num_classes):
    """
    Create CNN model based on 'Model 5' architecture from reference paper.
    
    Architecture:
    - Input: (32, 32, 3) or (32, 32, 1)
    - Conv2D (32 filters, 3x3) -> ReLU -> MaxPool2D (2x2)
    - Conv2D (64 filters, 3x3) -> ReLU -> MaxPool2D (2x2)
    - Flatten
    - Dense (20 neurons, ReLU)
    - Dense (5 neurons, Softmax)
    """
    model = Sequential([
        # Layer 1: Conv2D + ReLU + MaxPooling
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, name='conv1'),
        MaxPooling2D((2, 2), name='pool1'),
        
        # Layer 2: Conv2D + ReLU + MaxPooling
        Conv2D(64, (3, 3), activation='relu', name='conv2'),
        MaxPooling2D((2, 2), name='pool2'),
        
        # Flatten
        Flatten(name='flatten'),
        
        # Dense Layer: 20 neurons (ReLU)
        Dense(20, activation='relu', name='dense1'),
        
        # Output Layer: 5 neurons (Softmax)
        Dense(num_classes, activation='softmax', name='output')
    ])
    
    return model

def plot_training_history(history):
    """
    Plot training and validation accuracy/loss curves.
    """
    # Get final values
    final_acc = history.history['accuracy'][-1] * 100
    final_val_acc = history.history['val_accuracy'][-1] * 100
    final_loss = history.history['loss'][-1] * 100  # Convert to percentage
    final_val_loss = history.history['val_loss'][-1] * 100  # Convert to percentage
    epochs_run = len(history.history['accuracy'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label=f'Training Accuracy ({final_acc:.2f}%)', marker='o')
    axes[0].plot(history.history['val_accuracy'], label=f'Validation Accuracy ({final_val_acc:.2f}%)', marker='s')
    axes[0].set_title(f'Model Accuracy ({epochs_run} Epochs)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Loss plot
    axes[1].plot(history.history['loss'], label=f'Training Loss ({final_loss:.2f}%)', marker='o')
    axes[1].plot(history.history['val_loss'], label=f'Validation Loss ({final_val_loss:.2f}%)', marker='s')
    axes[1].set_title(f'Model Loss ({epochs_run} Epochs)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.show()
    print("\n[INFO] Training history plot saved as 'training_history.png'")

def main():
    print("=" * 60)
    print("Eye Direction CNN Training Script")
    print("Model 5 Architecture (Reference Paper)")
    print("=" * 60)
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print(f"\n[ERROR] Dataset folder not found: {DATASET_PATH}")
        print("Please run 01_prepare_data.py first to prepare the dataset.")
        return
    
    # Load dataset
    X, y = load_dataset()
    
    if len(X) == 0:
        print("\n[ERROR] No images found in dataset!")
        return
    
    # Check class distribution
    print("\n[INFO] Class distribution:")
    unique, counts = np.unique(y, return_counts=True)
    min_samples = float('inf')
    for class_idx, count in zip(unique, counts):
        print(f"  {CLASSES[class_idx]}: {count} samples")
        min_samples = min(min_samples, count)
    
    # Check if we have enough samples for stratified split
    if min_samples < 2:
        print(f"\n[WARNING] Some classes have less than 2 samples!")
        print("[INFO] Using non-stratified split instead...")
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=None
        )
    elif min_samples < 5:
        print(f"\n[WARNING] Some classes have very few samples ({min_samples})!")
        print("[INFO] Using smaller test size (10%) for stratified split...")
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.1, random_state=42, stratify=y
        )
    else:
        # Split dataset into training and validation sets (80/20)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    
    print(f"\n[INFO] Training set: {len(X_train)} images")
    print(f"[INFO] Validation set: {len(X_val)} images")
    
    # Convert labels to categorical (one-hot encoding)
    y_train_cat = to_categorical(y_train, num_classes=len(CLASSES))
    y_val_cat = to_categorical(y_val, num_classes=len(CLASSES))
    
    # Determine input shape
    if USE_GRAYSCALE:
        input_shape = (32, 32, 1)
    else:
        input_shape = (32, 32, 3)
    
    # Create model
    print("\n[INFO] Creating CNN model (Model 5 architecture)...")
    model = create_model(input_shape, len(CLASSES))
    
    # Compile model
    model.compile(
        optimizer=Adam(),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Print model summary
    print("\n" + "=" * 60)
    print("MODEL ARCHITECTURE")
    print("=" * 60)
    model.summary()
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    model_checkpoint = ModelCheckpoint(
        MODEL_PATH,
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    # Train model
    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Max Epochs: {EPOCHS}")
    print(f"Early Stopping: On validation loss (patience=10)")
    print("=" * 60 + "\n")
    
    history = model.fit(
        X_train, y_train_cat,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val_cat),
        callbacks=[early_stopping, model_checkpoint],
        verbose=1
    )
    
    # Evaluate model on validation set
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)
    
    val_loss, val_accuracy = model.evaluate(X_val, y_val_cat, verbose=0)
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
    
    # Per-class accuracy
    predictions = model.predict(X_val, verbose=0)
    pred_classes = np.argmax(predictions, axis=1)
    
    print("\nPer-Class Accuracy:")
    print("-" * 30)
    for class_idx, class_name in enumerate(CLASSES):
        mask = y_val == class_idx
        if np.sum(mask) > 0:
            class_acc = np.mean(pred_classes[mask] == y_val[mask])
            print(f"  {class_name.capitalize():10s}: {class_acc*100:.2f}%")
    
    # Save final model
    model.save(MODEL_PATH)
    print(f"\n[INFO] Model saved as '{MODEL_PATH}'")
    
    # Plot training history
    try:
        plot_training_history(history)
    except Exception as e:
        print(f"\n[WARNING] Could not display plot: {e}")
        print("[INFO] Training history saved to 'training_history.png'")
    
    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best model saved as: {MODEL_PATH}")
    print(f"Classes: {CLASSES}")
    print(f"Input shape: {input_shape}")
    print("\nYou can now run 03_run_mouse.py to control the mouse!")

if __name__ == "__main__":
    main()
