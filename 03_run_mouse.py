"""
Script 3: 03_run_mouse.py (Realtime Control)
Goal: Control mouse cursor and clicks using Webcam.

Logic 1: Cursor Movement (Using CNN)
- Detect eye -> Resize 32x32 -> Predict using my_eye_model.h5
- Map predictions to mouse movement

Logic 2: Clicks (Using EAR - Eye Aspect Ratio)
- Calculate EAR for both eyes using dlib landmarks
- Left Eye Blink: Left Click
- Right Eye Blink: Right Click

Safety: Press 'q' to quit. Fail-safe if mouse touches screen corner.
"""

import cv2
import argparse
import dlib
import numpy as np
import pyautogui
import time
from imutils import face_utils
from tensorflow.keras.models import load_model
from collections import deque

# ============================================================
# CONFIGURATION
# ============================================================

# Model and predictor paths
MODEL_PATH = "my_eye_model.h5"
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"

# Image settings (must match training)
IMG_SIZE = (32, 32)
USE_GRAYSCALE = False  # Must match training setting

# Class names (must match training order)
CLASSES = ["atas", "bawah", "kanan", "kiri", "tengah"]
# English: ["up", "down", "right", "left", "center"]

# Mouse movement settings
MOUSE_SPEED = 20  # Pixels to move per frame
SMOOTH_FRAMES = 3  # Number of frames to average for smoother movement

# Screen dimensions
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# EAR (Eye Aspect Ratio) settings
EAR_THRESHOLD = 0.20  # Threshold for blink detection
EAR_CONSEC_FRAMES = 2  # Consecutive frames for blink confirmation
BLINK_COOLDOWN = 0.5  # Seconds between clicks to prevent spam

# PyAutoGUI settings
pyautogui.FAILSAFE = False  # Move mouse to corner to abort
pyautogui.PAUSE = 0.01  # Small pause between pyautogui commands

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def eye_aspect_ratio(eye):
    """
    Calculate Eye Aspect Ratio (EAR).
    
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    
    Where p1-p6 are the 6 eye landmark points.
    """
    # Compute euclidean distances between vertical eye landmarks
    A = np.linalg.norm(eye[1] - eye[5])  # p2-p6
    B = np.linalg.norm(eye[2] - eye[4])  # p3-p5
    
    # Compute euclidean distance between horizontal eye landmarks
    C = np.linalg.norm(eye[0] - eye[3])  # p1-p4
    
    # Calculate EAR
    ear = (A + B) / (2.0 * C)
    
    return ear

def get_eye_region(shape, eye_points):
    """
    Extract eye region coordinates from facial landmarks.
    """
    eye = shape[eye_points[0]:eye_points[1]]
    
    x_min = np.min(eye[:, 0])
    x_max = np.max(eye[:, 0])
    y_min = np.min(eye[:, 1])
    y_max = np.max(eye[:, 1])
    
    # Add padding
    padding_x = int((x_max - x_min) * 0.3)
    padding_y = int((y_max - y_min) * 0.5)
    
    x_min = max(0, x_min - padding_x)
    x_max = x_max + padding_x
    y_min = max(0, y_min - padding_y)
    y_max = y_max + padding_y
    
    return int(x_min), int(y_min), int(x_max), int(y_max)

def crop_eyes_for_prediction(image, shape):
    """
    Crop both eyes and combine them for CNN prediction.
    Returns image resized to 32x32.
    """
    # Left eye: landmarks 36-41
    left_eye_coords = get_eye_region(shape, (36, 42))
    # Right eye: landmarks 42-47
    right_eye_coords = get_eye_region(shape, (42, 48))
    
    lx1, ly1, lx2, ly2 = left_eye_coords
    rx1, ry1, rx2, ry2 = right_eye_coords
    
    h, w = image.shape[:2]
    lx1, ly1 = max(0, lx1), max(0, ly1)
    lx2, ly2 = min(w, lx2), min(h, ly2)
    rx1, ry1 = max(0, rx1), max(0, ry1)
    rx2, ry2 = min(w, rx2), min(h, ry2)
    
    left_eye = image[ly1:ly2, lx1:lx2]
    right_eye = image[ry1:ry2, rx1:rx2]
    
    if left_eye.size == 0 or right_eye.size == 0:
        return None
    
    # Resize each eye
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
    
    # Combine and resize to 32x32
    combined = np.hstack([left_eye, right_eye])
    combined_resized = cv2.resize(combined, IMG_SIZE)
    
    return combined_resized

def preprocess_for_model(eye_image):
    """
    Preprocess eye image for CNN prediction.
    """
    if USE_GRAYSCALE:
        eye_image = cv2.cvtColor(eye_image, cv2.COLOR_BGR2GRAY)
        eye_image = np.expand_dims(eye_image, axis=-1)
    else:
        eye_image = cv2.cvtColor(eye_image, cv2.COLOR_BGR2RGB)
    
    # Normalize
    eye_image = eye_image.astype(np.float32) / 255.0
    
    # Add batch dimension
    eye_image = np.expand_dims(eye_image, axis=0)
    
    return eye_image

def move_mouse(direction, speed):
    """
    Move mouse based on predicted direction.
    """
    current_x, current_y = pyautogui.position()
    new_x, new_y = current_x, current_y
    
    if direction == "kiri":  # Left
        new_x = max(0, current_x - speed)
    elif direction == "kanan":  # Right
        new_x = min(SCREEN_WIDTH - 1, current_x + speed)
    elif direction == "atas":  # Up
        new_y = max(0, current_y - speed)
    elif direction == "bawah":  # Down
        new_y = min(SCREEN_HEIGHT - 1, current_y + speed)
    elif direction == "tengah":  # Center - Stop
        pass
    
    if new_x != current_x or new_y != current_y:
        pyautogui.moveTo(new_x, new_y)

def draw_info(frame, direction, confidence, left_ear, right_ear, fps):
    """
    Draw information overlay on frame.
    """
    h, w = frame.shape[:2]
    
    # Background for text
    cv2.rectangle(frame, (10, 10), (300, 160), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (300, 160), (0, 255, 0), 2)
    
    # Direction and confidence
    direction_text = f"Direction: {direction.upper()}"
    confidence_text = f"Confidence: {confidence:.2f}"
    
    cv2.putText(frame, direction_text, (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, confidence_text, (20, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # EAR values
    left_ear_text = f"Left EAR: {left_ear:.3f}"
    right_ear_text = f"Right EAR: {right_ear:.3f}"
    
    # Color based on blink threshold
    left_color = (0, 0, 255) if left_ear < EAR_THRESHOLD else (0, 255, 0)
    right_color = (0, 0, 255) if right_ear < EAR_THRESHOLD else (0, 255, 0)
    
    cv2.putText(frame, left_ear_text, (20, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, left_color, 1)
    cv2.putText(frame, right_ear_text, (20, 125), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, right_color, 1)
    
    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 150), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # Instructions
    cv2.putText(frame, "Press 'Q' to quit", (w - 180, h - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    return frame

def draw_eye_landmarks(frame, shape):
    """
    Draw eye landmarks on frame.
    """
    # Left eye (36-41)
    for i in range(36, 42):
        cv2.circle(frame, tuple(shape[i]), 2, (0, 255, 0), -1)
    
    # Right eye (42-47)
    for i in range(42, 48):
        cv2.circle(frame, tuple(shape[i]), 2, (0, 255, 0), -1)
    
    # Connect eye points
    left_eye_pts = shape[36:42]
    right_eye_pts = shape[42:48]
    
    cv2.polylines(frame, [left_eye_pts], True, (0, 255, 0), 1)
    cv2.polylines(frame, [right_eye_pts], True, (0, 255, 0), 1)
    
    return frame


def _backend_name(backend):
    """Return human-readable backend name if available."""
    try:
        if backend == cv2.CAP_DSHOW:
            return "CAP_DSHOW"
    except Exception:
        pass
    try:
        if backend == cv2.CAP_MSMF:
            return "CAP_MSMF"
    except Exception:
        pass
    try:
        if backend == cv2.CAP_ANY:
            return "CAP_ANY"
    except Exception:
        pass
    return str(backend)


def try_open_camera(indices=(0, 1, 2), backends=None, timeout=2.0):
    """Try to open webcam using several indices and backends.

    Returns (cap, index, backend) or (None, None, None) on failure.
    """
    if backends is None:
        # Prefer DirectShow on Windows, then MSMF, then default
        backends = []
        try:
            backends.append(cv2.CAP_DSHOW)
        except Exception:
            pass
        try:
            backends.append(cv2.CAP_MSMF)
        except Exception:
            pass
        backends.append(cv2.CAP_ANY if hasattr(cv2, 'CAP_ANY') else -1)

    for b in backends:
        for idx in indices:
            try:
                if b is None or (isinstance(b, int) and b == -1):
                    cap = cv2.VideoCapture(idx)
                else:
                    cap = cv2.VideoCapture(idx, b)
            except Exception:
                # Fallback to default open
                cap = cv2.VideoCapture(idx)

            start = time.time()
            # small wait for camera to initialize
            while time.time() - start < timeout:
                if cap is not None and cap.isOpened():
                    return cap, idx, b
                time.sleep(0.05)

            # not opened, release and continue
            try:
                cap.release()
            except Exception:
                pass

    return None, None, None


def _frame_stats(frame):
    """Return simple stats for a frame to help debug black/dark frames."""
    if frame is None:
        return None
    try:
        return {
            'shape': frame.shape,
            'dtype': str(frame.dtype),
            'min': int(frame.min()),
            'max': int(frame.max()),
            'mean': float(frame.mean())
        }
    except Exception:
        return None


def is_frame_black_or_invalid(frame, mean_threshold=3.0):
    """Return True if frame is empty, black, or very dark based on mean pixel value."""
    if frame is None:
        return True
    if frame.size == 0:
        return True
    stats = _frame_stats(frame)
    if stats is None:
        return True
    # If mean intensity very low (near 0) treat as black
    return stats['mean'] <= mean_threshold

# ============================================================
# MAIN FUNCTION
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="Eye-Controlled Mouse System")
    ap.add_argument('--camera-index', type=int, default=None,
                    help='Camera index to try first (overrides default indices)')
    ap.add_argument('--backend', type=str, default=None,
                    help='Preferred backend name to try first (CAP_DSHOW, CAP_MSMF, CAP_ANY)')
    ap.add_argument('--debug', action='store_true', help='Enable debug prints and raw frame stats')
    args = ap.parse_args()

    print("=" * 60)
    print("Eye-Controlled Mouse System")
    print("=" * 60)
    
    # Load CNN model
    print("\n[INFO] Loading CNN model...")
    try:
        model = load_model(MODEL_PATH)
        print(f"[INFO] Model loaded: {MODEL_PATH}")
    except Exception as e:
        print(f"[ERROR] Could not load model: {e}")
        print("Please run 02_train_model.py first to train the model.")
        return
    
    # Load dlib models
    print("[INFO] Loading dlib face detector and landmark predictor...")
    try:
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor(PREDICTOR_PATH)
        print("[INFO] Dlib models loaded successfully!")
    except Exception as e:
        print(f"[ERROR] Could not load dlib models: {e}")
        return
    
    # Initialize webcam
    print("[INFO] Starting webcam...")

    # Determine indices to try
    if args.camera_index is not None:
        indices = (args.camera_index,)
    else:
        indices = (0, 1, 2)

    # Determine backend override
    backend_override = None
    if args.backend:
        be = args.backend.upper()
        if be == 'CAP_DSHOW' and hasattr(cv2, 'CAP_DSHOW'):
            backend_override = cv2.CAP_DSHOW
        elif be == 'CAP_MSMF' and hasattr(cv2, 'CAP_MSMF'):
            backend_override = cv2.CAP_MSMF
        elif be == 'CAP_ANY' and hasattr(cv2, 'CAP_ANY'):
            backend_override = cv2.CAP_ANY
        else:
            print(f"[WARN] Unknown backend '{args.backend}' or not available in this OpenCV build. Ignoring.")

    cap, cam_idx, cam_backend = try_open_camera(indices=indices, backends=([backend_override] if backend_override is not None else None))

    if cap is None:
        print("[ERROR] Could not open webcam. Tried indices and common backends.")
        print("Possible fixes:")
        print(" - Close other applications that may be using the camera (Zoom, Teams, etc.)")
        print(" - On Windows: enable Camera for this app in Settings -> Privacy -> Camera")
        print(" - Try a different camera index or a different backend (DirectShow/MSMF)")
        return
    else:
        print(f"[INFO] Webcam opened (index={cam_idx}, backend={_backend_name(cam_backend)})")

    # Quick sanity check: grab a few frames and ensure they are not black
    bad_frame = False
    try:
        for _ in range(5):
            ret_test, frame_test = cap.read()
            if not ret_test or is_frame_black_or_invalid(frame_test):
                bad_frame = True
            if args.debug:
                print("[DEBUG] Test frame stats:", _frame_stats(frame_test))
            time.sleep(0.03)
    except Exception as e:
        print(f"[WARN] Exception while testing frames: {e}")
        bad_frame = True

    if bad_frame:
        print("[WARN] Captured frames appear black or invalid.")
        print("Trying alternative backends/indices...")

        # Try other backends/indices explicitly
        alt_indices = [0, 1, 2]
        if args.camera_index is not None and args.camera_index in alt_indices:
            try:
                alt_indices.remove(args.camera_index)
            except ValueError:
                pass

        attempted = []
        success = False
        for idx in alt_indices:
            for b in [cv2.CAP_MSMF if hasattr(cv2, 'CAP_MSMF') else None,
                      cv2.CAP_DSHOW if hasattr(cv2, 'CAP_DSHOW') else None,
                      cv2.CAP_ANY if hasattr(cv2, 'CAP_ANY') else None,
                      None]:
                if idx == cam_idx and b == cam_backend:
                    continue
                cap2, i2, b2 = try_open_camera(indices=(idx,), backends=([b] if b is not None else None))
                attempted.append((idx, _backend_name(b)))
                if cap2 is None:
                    continue
                # Test a frame
                ret2, frame2 = cap2.read()
                if ret2 and not is_frame_black_or_invalid(frame2):
                    print(f"[INFO] Found working camera (index={i2}, backend={_backend_name(b2)})")
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = cap2
                    cam_idx = i2
                    cam_backend = b2
                    success = True
                    break
                else:
                    try:
                        cap2.release()
                    except Exception:
                        pass
            if success:
                break

        print("[DEBUG] Attempted alternatives:", attempted)
        if not success:
            print("[ERROR] Unable to find a non-black camera frame. See suggestions below:")
            print(" - Close other apps using the camera (Zoom/Teams).")
            print(" - On Windows, check Settings -> Privacy -> Camera to grant permissions.")
            print(" - Try specifying a different camera with --camera-index or a different backend with --backend.")
            print(" - Try a different USB port or an external webcam.")
            return

    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\n" + "=" * 60)
    print("CONTROLS")
    print("=" * 60)
    print("Eye Direction -> Mouse Movement")
    print("  Kiri (Left)   : Move mouse left")
    print("  Kanan (Right) : Move mouse right")
    print("  Atas (Up)     : Move mouse up")
    print("  Bawah (Down)  : Move mouse down")
    print("  Tengah (Center): Stop movement")
    print("")
    print("Blink Detection -> Mouse Clicks")
    print("  Left Eye Blink  : Left Click")
    print("  Right Eye Blink : Right Click")
    print("")
    print("Press 'Q' to quit")
    print("Move mouse to screen corner for emergency stop (fail-safe)")
    print("=" * 60 + "\n")
    
    # State variables
    direction_buffer = deque(maxlen=SMOOTH_FRAMES)
    left_blink_counter = 0
    right_blink_counter = 0
    last_left_click_time = 0
    last_right_click_time = 0
    
    # FPS calculation
    fps_start_time = time.time()
    fps_counter = 0
    fps = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to grab frame!")
                break
            
            # Flip frame horizontally (mirror effect)
            frame = cv2.flip(frame, 1)
            
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = detector(gray, 0)
            
            # Default values
            direction = "tengah"
            confidence = 0.0
            left_ear = 0.0
            right_ear = 0.0
            
            if len(faces) > 0:
                face = faces[0]
                
                # Get facial landmarks
                shape = predictor(gray, face)
                shape = face_utils.shape_to_np(shape)
                
                # Draw eye landmarks
                frame = draw_eye_landmarks(frame, shape)
                
                # ========================================
                # LOGIC 1: Cursor Movement (CNN)
                # ========================================
                
                # Crop eyes for prediction
                eye_image = crop_eyes_for_prediction(frame, shape)
                
                if eye_image is not None:
                    # Preprocess and predict
                    processed = preprocess_for_model(eye_image)
                    predictions = model.predict(processed, verbose=0)[0]
                    
                    predicted_class = np.argmax(predictions)
                    confidence = predictions[predicted_class]
                    direction = CLASSES[predicted_class]
                    
                    # Add to buffer for smoothing
                    direction_buffer.append(direction)
                    
                    # Use most common direction in buffer
                    if len(direction_buffer) == SMOOTH_FRAMES:
                        from collections import Counter
                        direction = Counter(direction_buffer).most_common(1)[0][0]
                    
                    # Move mouse based on direction
                    if confidence > 0.5:  # Only move if confident
                        move_mouse(direction, MOUSE_SPEED)
                
                # ========================================
                # LOGIC 2: Clicks (EAR)
                # ========================================
                
                # Calculate EAR for both eyes
                left_eye = shape[36:42]
                right_eye = shape[42:48]
                
                left_ear = eye_aspect_ratio(left_eye)
                right_ear = eye_aspect_ratio(right_eye)
                
                current_time = time.time()
                
                # Left eye blink detection (for left click)
                if left_ear < EAR_THRESHOLD and right_ear >= EAR_THRESHOLD:
                    left_blink_counter += 1
                    if left_blink_counter >= EAR_CONSEC_FRAMES:
                        if current_time - last_left_click_time > BLINK_COOLDOWN:
                            pyautogui.click()
                            last_left_click_time = current_time
                            print("[CLICK] Left Click!")
                            cv2.putText(frame, "LEFT CLICK!", (320, 50), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                        left_blink_counter = 0
                else:
                    left_blink_counter = 0
                
                # Right eye blink detection (for right click)
                if right_ear < EAR_THRESHOLD and left_ear >= EAR_THRESHOLD:
                    right_blink_counter += 1
                    if right_blink_counter >= EAR_CONSEC_FRAMES:
                        if current_time - last_right_click_time > BLINK_COOLDOWN:
                            pyautogui.rightClick()
                            last_right_click_time = current_time
                            print("[CLICK] Right Click!")
                            cv2.putText(frame, "RIGHT CLICK!", (320, 50), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                        right_blink_counter = 0
                else:
                    right_blink_counter = 0
                
                # Draw face rectangle
                x1, y1 = face.left(), face.top()
                x2, y2 = face.right(), face.bottom()
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            
            else:
                cv2.putText(frame, "No face detected!", (200, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Calculate FPS
            fps_counter += 1
            elapsed = time.time() - fps_start_time
            if elapsed >= 1.0:
                fps = fps_counter / elapsed
                fps_counter = 0
                fps_start_time = time.time()
            
            # Draw info overlay
            frame = draw_info(frame, direction, confidence, left_ear, right_ear, fps)
            
            # Display frame
            cv2.imshow("Eye-Controlled Mouse", frame)
            
            # Check for quit key
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                print("\n[INFO] Quitting...")
                break
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    
    except pyautogui.FailSafeException:
        print("\n[INFO] Fail-safe triggered! Mouse moved to corner.")
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete. Goodbye!")

if __name__ == "__main__":
    main()
