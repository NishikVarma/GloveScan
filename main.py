"""
main.py — GloveScan Unified Entry Point
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Integrates Hall effect sensors + ONNX object classifier + mesh-based 3D renderer.

Hardware:
  - ESP32: 3× flex sensors, 4× touch, 2× A3144 Hall (GPIO25 pinky, GPIO33 thumb)
  - MPU6050 IMU (accel + gyro)
  - Webcam: object classification via ONNX model

Software Architecture:
  1. UDP Listener (50Hz) — ESP32 sensor data stream with Hall sensors
  2. Webcam Classifier (20Hz) — ONNX inference on camera frames
  3. OpenGL Renderer (60fps) — mesh display + IMU rotation + Hall-based scaling

Running:
  python main.py                    # Full mesh-based rendering
  python main.py --no-cam           # Sensor-only (no classifier thread)
  python main.py --no-opengl        # Console output only (testing)

Controls (OpenGL window):
  E       — export current mesh to .stl file
  ESC     — quit
"""

import argparse
import socket
import threading
import json
import time
import math
import numpy as np
import cv2
from pathlib import Path

from objaverse_fetcher import (
    download_in_background, 
    model_already_cached, 
    search_objaverse, 
    download_in_background_by_uid
)

try:
    import onnxruntime as ort
    ONNX_OK = True
except ImportError:
    ONNX_OK = False
    print("[WARN] onnxruntime not available — classifier will be disabled")

try:
    import pygame
    from pygame.locals import *
    from OpenGL.GL import *
    from OpenGL.GLU import *
    import trimesh
    OPENGL_OK = True
except ImportError:
    OPENGL_OK = False
    print("[WARN] OpenGL/pygame/trimesh not available — rendering disabled")

# ════════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════

UDP_PORT = 4210
WIN_W, WIN_H = 800, 600
TARGET_FPS = 60

# Hall sensor grip width calibration (measured from actual glove)
GRIP_WIDTHS_CM = {
    "narrow": 4.0,      # both Hall sensors triggered (thumb + pinky closed)
    "medium": 6.0,      # one sensor triggered or in between
    "wide":   17.0,     # no sensors triggered (fully open)
}

# Object class to mesh filename mapping
CLASS_TO_MESH = {
    "pen": "pen.obj",
    "bottle": "bottle.obj",
    "cup": "cup.obj",
    "phone": "phone.obj",
    "ball": "ball.obj",
    "fruit": "fruit.obj",
    "book": "book.obj",
    "can": "can.obj",
    "scissors": "scissors.obj",
    "remote": "remote.obj",
}

# Fallback dimensions if mesh not found (width, height, depth in cm)
CLASS_DIMENSIONS = {
    "pen": (1.2, 20.0, 1.2),
    "bottle": (8.0, 25.0, 8.0),
    "cup": (8.0, 12.0, 8.0),
    "phone": (7.5, 15.0, 0.8),
    "ball": (8.0, 8.0, 8.0),
    "fruit": (8.0, 8.0, 8.0),
    "book": (20.0, 26.0, 2.0),
    "can": (7.0, 12.0, 7.0),
    "scissors": (9.0, 22.0, 2.0),
    "remote": (6.5, 18.0, 2.0),
}

# ════════════════════════════════════════════════════════════════════════════════
# SHARED STATE
# ════════════════════════════════════════════════════════════════════════════════

state_lock = threading.Lock()

sensor_state = {
    "timestamp": 0.0,
    "flex": {"index": 0.0, "middle": 0.0, "thumb": 0.0},
    "touch": [False, False, False, False],
    "accel": {"x": 0.0, "y": 0.0, "z": 0.0},
    "gyro": {"x": 0.0, "y": 0.0, "z": 0.0},
    "hall": {"pinky": False, "thumb": False},
}

renderer_state = {
    "object_class": "unknown",
    "confidence": 0.0,
    "grip_width_cm": 6.0,
    "quat": [0.0, 0.0, 0.0, 1.0],  # quaternion for rotation
    "last_frame": None,  # Latest webcam frame for display
    "download_status": "",  # Status message for downloads
    "download_in_progress": False,  # Is a download/conversion happening?
    "clear_mesh_cache": False,  # Signal to renderer to clear mesh cache
    "class_locked": False,  # When True, classifier updates are frozen
    "locked_class": "unknown",  # Stores the locked class name
    "show_vertices": False,  # Toggle vertex dots visibility
    "wireframe_mode": False,  # Toggle edges-only rendering
    "dimension_mode": False,  # When True, adjust dimensions with flex sensors
    "current_width": 6.0,  # Current width in cm (adjustable)
    "current_height": 6.0,  # Current height in cm (adjustable)
    "current_depth": 6.0,  # Current depth in cm (adjustable)
    "mouse_dragging": False,  # Is mouse being dragged
    "mouse_start_x": 0,  # Starting X for drag
    "mouse_start_y": 0,  # Starting Y for drag
    "mouse_dx": 0.0,  # Mouse delta X (accumulated during drag)
    "mouse_dy": 0.0,  # Mouse delta Y (accumulated during drag)
    "search_results": [],  # List of (uid, name) tuples from last search
    "search_active": False,  # True when user is selecting from search results
    "selected_index": -1,  # Currently highlighted search result (0-8)
}

# ════════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════════

def get_grip_width(hall_pinky: bool, hall_thumb: bool) -> str:
    """
    Map A3144 Hall sensor states to grip classification.
    
    Returns: "narrow", "medium", or "wide"
    """
    if hall_pinky and hall_thumb:
        return "narrow"   # Both sensors triggered = closed grip
    elif not hall_pinky and not hall_thumb:
        return "wide"     # No sensors triggered = open grip
    else:
        return "medium"   # One or in between = medium grip


def load_saved_dimensions(class_name: str) -> dict:
    """Load saved dimensions for a class from /models/saved/{class_name}.json"""
    saved_dir = Path("models/saved")
    saved_file = saved_dir / f"{class_name}.json"
    
    if saved_file.exists():
        try:
            with open(saved_file, 'r') as f:
                data = json.load(f)
                return {
                    "width": float(data.get("width", 6.0)),
                    "height": float(data.get("height", 6.0)),
                    "depth": float(data.get("depth", 6.0)),
                }
        except Exception as e:
            print(f"[DIMS] Error loading saved dimensions for {class_name}: {e}")
    
    return None


def save_dimensions(class_name: str, width: float, height: float, depth: float):
    """Save dimensions for a class to /models/saved/{class_name}.json"""
    saved_dir = Path("models/saved")
    saved_dir.mkdir(parents=True, exist_ok=True)
    saved_file = saved_dir / f"{class_name}.json"
    
    try:
        data = {
            "class": class_name,
            "width": round(width, 2),
            "height": round(height, 2),
            "depth": round(depth, 2),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        with open(saved_file, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[DIMS] Saved dimensions for {class_name}: {width:.1f}cm W × {height:.1f}cm H × {depth:.1f}cm D")
    except Exception as e:
        print(f"[DIMS] Error saving dimensions for {class_name}: {e}")


def save_mesh_with_dimensions(mesh, class_name: str, width: float, height: float, depth: float):
    """Save mesh with new dimensions to /models/saved/{class_name}.obj"""
    saved_dir = Path("models/saved")
    saved_dir.mkdir(parents=True, exist_ok=True)
    saved_mesh_file = saved_dir / f"{class_name}.obj"
    
    if mesh is None:
        print(f"[EXPORT] Mesh is None, cannot save")
        return False
    
    try:
        print(f"[EXPORT] Scaling mesh to {width:.1f}×{height:.1f}×{depth:.1f}cm...")
        # Create a copy to avoid modifying the original
        mesh_copy = mesh.copy()
        
        # Get the current bounding box
        bounds = mesh_copy.bounds
        current_extent = bounds[1] - bounds[0]
        
        # Scale to match target dimensions
        scale_x = width / max(current_extent[0], 0.001)
        scale_y = height / max(current_extent[1], 0.001)
        scale_z = depth / max(current_extent[2], 0.001)
        
        # Apply scaling
        mesh_copy.vertices[:, 0] *= scale_x
        mesh_copy.vertices[:, 1] *= scale_y
        mesh_copy.vertices[:, 2] *= scale_z
        
        # Export
        mesh_copy.export(str(saved_mesh_file), file_type='obj')
        
        print(f"[EXPORT] Saved mesh to {saved_mesh_file}")
        
        # Also save dimensions
        save_dimensions(class_name, width, height, depth)
        
        return True
    except Exception as e:
        print(f"[EXPORT] Error saving mesh: {e}")
        import traceback
        traceback.print_exc()
        return False


def load_mesh(mesh_path: Path):
    """
    Load a mesh from file. Returns None if file not found.
    Automatically simplifies large meshes to improve performance.
    """
    if not OPENGL_OK:
        return None
    
    if mesh_path.exists():
        try:
            mesh = trimesh.load(mesh_path)
            # Ensure it's a single mesh
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            
            # Simplify large meshes to improve rendering performance
            # Reduce to ~10K triangles max for smooth 60 FPS rendering
            if len(mesh.triangles) > 10000:
                ratio = 10000 / len(mesh.triangles)
                try:
                    mesh = mesh.simplify_quadratic_mesh(target_reduction=1-ratio)
                    print(f"[MESH] Simplified from {len(mesh.triangles)} to {len(mesh.triangles)} triangles")
                except Exception as e:
                    print(f"[MESH] Simplification failed, using full mesh: {e}")
            
            # Center at origin and normalize to ~1cm scale
            mesh.vertices -= mesh.centroid
            max_dim = np.max(np.abs(mesh.vertices))
            if max_dim > 0:
                mesh.vertices /= max_dim
            
            print(f"[MESH] Loaded {mesh_path.name}: {len(mesh.triangles)} triangles, {len(mesh.vertices)} vertices")
            return mesh
        except Exception as e:
            print(f"[WARN] Load mesh {mesh_path}: {e}")
            return None
    return None


def scale_mesh(mesh, width_cm: float, class_name: str):
    """
    Scale mesh to match estimated dimensions.
    Uses the class aspect ratios to infer height and depth.
    """
    if mesh is None:
        return None
    
    # Get default dimensions for this class
    dims = CLASS_DIMENSIONS.get(class_name, (width_cm, width_cm * 2, width_cm))
    target_width, target_height, target_depth = dims
    
    # Current mesh bounding box
    bounds = mesh.bounds
    current_extent = bounds[1] - bounds[0]
    
    # Scale factors for each axis
    scale_x = target_width / max(current_extent[0], 0.001)
    scale_y = target_height / max(current_extent[1], 0.001)
    scale_z = target_depth / max(current_extent[2], 0.001)
    
    # Apply scaling (convert cm to OpenGL units)
    mesh.apply_scale([scale_x / 10, scale_y / 10, scale_z / 10])
    return mesh


def quat_to_matrix(quat: list) -> np.ndarray:
    """Convert quaternion [x, y, z, w] to 4x4 rotation matrix."""
    x, y, z, w = quat
    matrix = np.array([
        [1 - 2*(y**2 + z**2),     2*(x*y - w*z),     2*(x*z + w*y), 0],
        [    2*(x*y + w*z), 1 - 2*(x**2 + z**2),     2*(y*z - w*x), 0],
        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x**2 + y**2), 0],
        [               0,                0,                0, 1],
    ], dtype=np.float32)
    return matrix


def update_quaternion_from_imu(quat: list, accel: dict, gyro: dict, dt: float = 0.02) -> list:
    """
    Simple AHRS update using accelerometer and gyroscope.
    Gyro integration + accel correction (simplified Madgwick filter).
    """
    ax = accel.get("x", 0.0)
    ay = accel.get("y", 0.0)
    az = accel.get("z", 0.0)
    gx = gyro.get("x", 0.0) * math.pi / 180.0  # Convert deg/s to rad/s
    gy = gyro.get("y", 0.0) * math.pi / 180.0
    gz = gyro.get("z", 0.0) * math.pi / 180.0
    
    x, y, z, w = quat
    
    # Normalize accelerometer
    accel_norm = math.sqrt(ax**2 + ay**2 + az**2)
    if accel_norm > 0:
        ax, ay, az = ax / accel_norm, ay / accel_norm, az / accel_norm
    
    # Gyro integration
    dq_gyro = np.array([
        0.5 * (w * gx + y * gz - z * gy),
        0.5 * (-x * gz + w * gy + z * gx),
        0.5 * (x * gy - y * gx + w * gz),
        0.5 * (-x * gx - y * gy - z * gz),
    ])
    
    # Update quaternion
    q = np.array([x, y, z, w]) + dq_gyro * dt
    
    # Normalize
    q_norm = np.linalg.norm(q)
    if q_norm > 0:
        q = q / q_norm
    
    return q.tolist()


def update_quaternion_from_mouse(quat: list, mouse_dx: float, mouse_dy: float) -> list:
    """
    Update quaternion based on mouse drag movement.
    Simulates rotating the object by dragging.
    """
    # Map mouse movement to rotation angles (in radians)
    sensitivity = 0.01  # Sensitivity to mouse movement
    angle_x = mouse_dy * sensitivity  # Vertical drag = rotation around X axis
    angle_y = mouse_dx * sensitivity  # Horizontal drag = rotation around Y axis
    
    # Convert angles to quaternions for X and Y rotations
    qx = np.array([math.sin(angle_x / 2), 0, 0, math.cos(angle_x / 2)])
    qy = np.array([0, math.sin(angle_y / 2), 0, math.cos(angle_y / 2)])
    
    # Multiply quaternions: qy * current * qx
    x, y, z, w = quat
    q_current = np.array([x, y, z, w])
    
    # Quaternion multiplication: q1 * q2
    def quat_mult(q1, q2):
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2
        return np.array([
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2
        ])
    
    q_result = quat_mult(quat_mult(qy, q_current), qx)
    
    # Normalize
    q_norm = np.linalg.norm(q_result)
    if q_norm > 0:
        q_result = q_result / q_norm
    
    return q_result.tolist()


def adjust_dimensions_from_sensors(object_class: str, flex_index: float, flex_middle: float, flex_thumb: float) -> dict:
    """
    Shape-aware dimension adjustment using only flex sensors.
    
    Maps object class to shape type, then calculates dimensions based on flex values.
    No hand pose estimation, no vision bounding box.
    
    Args:
        object_class: Detected class (one of 9 custom classes)
        flex_index, flex_middle, flex_thumb: Normalized flex values (0-1)
        
    Returns:
        dict with shape-specific dimensions
    """
    from glove.sensor import class_to_shape, get_dimensions
    
    # Map class to shape type
    shape = class_to_shape(object_class)
    
    # Get shape-aware dimensions based only on flex values
    dims = get_dimensions(shape, flex_index, flex_middle, flex_thumb)
    
    return dims


# ════════════════════════════════════════════════════════════════════════════════
# UDP LISTENER THREAD
# ════════════════════════════════════════════════════════════════════════════════

def udp_listener_thread():
    """
    Listen for UDP packets from ESP32 containing:
    - flex sensor values (0-1 for each finger)
    - touch sensor states
    - IMU accel/gyro
    - Hall sensor booleans (pinky GPIO25, thumb GPIO33)
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    sock.settimeout(2.0)
    
    print(f"[UDP] Listening on port {UDP_PORT}...")
    
    packet_count = 0
    while True:
        try:
            data, addr = sock.recvfrom(512)
            try:
                packet = json.loads(data.decode('utf-8'))
                
                with state_lock:
                    sensor_state["timestamp"] = packet.get("t", time.time())
                    sensor_state["flex"] = packet.get("flex", {})
                    sensor_state["touch"] = packet.get("touch", [False] * 4)
                    sensor_state["accel"] = packet.get("accel", {})
                    sensor_state["gyro"] = packet.get("gyro", {})
                    sensor_state["hall"] = packet.get("hall", {"pinky": False, "thumb": False})
                    
                    packet_count += 1
                    if packet_count % 50 == 0:
                        hall = sensor_state["hall"]
                        print(f"[UDP] {packet_count} packets | flex={sensor_state['flex']} | hall={{pk:{hall.get('pinky')}, tm:{hall.get('thumb')}}}")
                        
            except json.JSONDecodeError as e:
                print(f"[UDP] JSON parse error: {e}")
        except socket.timeout:
            pass
        except Exception as e:
            print(f"[UDP] Error: {e}")
            time.sleep(0.1)


# ════════════════════════════════════════════════════════════════════════════════
# WEBCAM CLASSIFIER THREAD
# ════════════════════════════════════════════════════════════════════════════════

def webcam_classifier_thread():
    """
    Capture webcam frames and classify objects using ONNX model.
    Uses custom model classes from classes.json (9 classes).
    """
    if not ONNX_OK:
        print("[WEBCAM] ONNX runtime not available")
        return
    
    model_path = Path("models/classifier.onnx")
    if not model_path.exists():
        print(f"[WEBCAM] Model not found: {model_path}")
        return
    
    # Load class list from classes.json
    classes_path = Path("classes.json")
    class_list = []
    if classes_path.exists():
        try:
            with open(classes_path, 'r') as f:
                classes_data = json.load(f)
                class_list = classes_data.get("classes", [])
                print(f"[WEBCAM] Loaded {len(class_list)} classes from classes.json")
        except Exception as e:
            print(f"[WEBCAM] Failed to load classes.json: {e}")
            return
    else:
        print(f"[WEBCAM] classes.json not found")
        return
    
    try:
        session = ort.InferenceSession(str(model_path))
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
    except Exception as e:
        print(f"[WEBCAM] ONNX load error: {e}")
        return
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[WEBCAM] Failed to open camera, retrying...")
        time.sleep(2)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[WEBCAM] Camera still unavailable after retry")
            return
    
    # Use lower resolution for faster processing and less memory
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce frame buffer to 1 (discard old frames)
    
    print("[WEBCAM] Camera open, displaying predictions (20 FPS)")
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WEBCAM] Failed to grab frame, skipping...")
            continue
        
        # Resize immediately to reduce memory (instead of keeping full res)
        frame = cv2.resize(frame, (320, 240))  # Smaller for memory efficiency
        
        # Store frame for display (will be shown in camera window)
        with state_lock:
            # Only keep most recent frame; discard old ones
            if "last_frame" in renderer_state:
                del renderer_state["last_frame"]
            renderer_state["last_frame"] = frame.copy()
        
        # Prepare for model inference
        img = cv2.resize(frame, (224, 224))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # CHW
        img = np.expand_dims(img, 0)  # NCHW
        
        try:
            outputs = session.run([output_name], {input_name: img})
            confidences = outputs[0][0]
            pred_class_idx = np.argmax(confidences)
            confidence = float(confidences[pred_class_idx])
            pred_class = class_list[pred_class_idx] if pred_class_idx < len(class_list) else "unknown"
            
            # Clean up image arrays immediately
            del img, frame
            
            with state_lock:
                # Only update class if not locked
                if not renderer_state["class_locked"]:
                    renderer_state["object_class"] = pred_class
                    renderer_state["confidence"] = confidence
            
            frame_count += 1
            if frame_count % 20 == 0:
                with state_lock:
                    is_locked = renderer_state["class_locked"]
                print(f"[WEBCAM] Detected: {pred_class} ({confidence:.2%})" + (" [LOCKED]" if is_locked else ""))
                
        except Exception as e:
            print(f"[WEBCAM] Inference error: {e}")
        
        time.sleep(0.05)  # ~20 FPS
    
    cap.release()


def camera_display_thread():
    """
    Display webcam feed with classifier predictions overlaid.
    Handles keyboard controls:
      D - Lock/unlock the detected object (freeze classifier updates)
      Q - Quit
    """
    print("[CAMERA] Display window started")
    print("[CAMERA] Press D to lock/unlock object, Q to quit")
    
    def on_download_progress(message):
        """Callback for download progress updates."""
        with state_lock:
            renderer_state["download_status"] = message
            renderer_state["download_in_progress"] = True
        print(f"[DOWNLOAD] {message}")
    
    def on_download_done(success, class_name):
        """Callback when download/conversion complete."""
        with state_lock:
            if success:
                renderer_state["download_status"] = f"✓ {class_name} ready!"
                # Signal renderer to clear cached mesh so it reloads
                renderer_state["clear_mesh_cache"] = True
            else:
                renderer_state["download_status"] = f"✗ Failed to download {class_name}"
            renderer_state["download_in_progress"] = False
        print(f"[DOWNLOAD] Done: {class_name} (success={success})")
    
    while True:
        with state_lock:
            frame = renderer_state.get("last_frame")
            pred_class = renderer_state["object_class"]
            confidence = renderer_state["confidence"]
            grip_state = get_grip_width(
                sensor_state["hall"].get("pinky", False),
                sensor_state["hall"].get("thumb", False)
            )
            grip_width = GRIP_WIDTHS_CM[grip_state]
            download_status = renderer_state.get("download_status", "")
            downloading = renderer_state.get("download_in_progress", False)
        
        if frame is None:
            time.sleep(0.05)
            continue
        
        # Draw prediction on frame
        display_frame = frame.copy()
        h, w = display_frame.shape[:2]
        
        # Check if class is locked (before using lock_indicator)
        with state_lock:
            is_locked = renderer_state["class_locked"]
        
        lock_indicator = " [LOCKED]" if is_locked else ""
        
        # Draw semi-transparent background for text
        cv2.rectangle(display_frame, (10, 10), (500, 130), (0, 0, 0), -1)
        cv2.rectangle(display_frame, (10, 10), (500, 130), (0, 255, 0), 2)
        
        # Text overlay
        text_class = f"Class: {pred_class.upper()}{lock_indicator}"
        text_conf = f"Confidence: {confidence:.1%}"
        text_grip = f"Grip: {grip_state.upper()} ({grip_width:.1f}cm)"
        
        # Check if model is cached
        mesh_path = Path("models/meshes") / f"{pred_class}.obj"
        is_cached = model_already_cached(pred_class)
        
        if is_cached:
            text_cache = "✓ Cached (using local model)"
            cache_color = (0, 200, 0)  # Green
        elif downloading:
            text_cache = "⏳ Downloading..."
            cache_color = (0, 165, 255)  # Orange
        else:
            text_cache = "Press D to lock/unlock object"
            cache_color = (100, 200, 255)  # Light blue
        
        cv2.putText(display_frame, text_class, (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(display_frame, text_conf, (20, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, text_grip, (20, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display_frame, text_cache, (20, 115), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, cache_color, 1)
        
        # Draw download status if in progress
        if downloading or download_status:
            status_color = (0, 165, 255) if downloading else (0, 255, 0)
            cv2.rectangle(display_frame, (10, h-80), (w-10, h-10), status_color, 2)
            cv2.putText(display_frame, download_status, (20, h-40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Draw exit hint
        cv2.putText(display_frame, "D=Lock/Unlock | Q=Quit", (w-400, h-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        cv2.imshow("GloveScan Classifier", display_frame)
        
        key = cv2.waitKey(50) & 0xFF
        if key == ord('q'):
            print("[CAMERA] Window closed by user")
            cv2.destroyAllWindows()
            break
        elif key == ord('d'):
            # Lock/unlock the current detected object
            obj_class_to_search = None
            if pred_class != "unknown":
                with state_lock:
                    is_locked = renderer_state["class_locked"]
                    if is_locked:
                        # Unlock
                        renderer_state["class_locked"] = False
                        renderer_state["locked_class"] = "unknown"
                        renderer_state["search_active"] = False
                        renderer_state["search_results"] = []
                        print(f"[CAMERA] ✓ Unlocked classifier - will update again")
                    else:
                        # Lock and start search
                        renderer_state["class_locked"] = True
                        renderer_state["locked_class"] = pred_class
                        renderer_state["search_active"] = False
                        renderer_state["search_results"] = []
                        obj_class_to_search = pred_class
                        print(f"[CAMERA] [LOCKED] Locked to '{pred_class}' - classifier frozen")
                        print(f"[CAMERA] Searching Objaverse for '{pred_class}'...")
            elif downloading:
                print(f"[CAMERA] Download already in progress...")
            
            # Do search in background (outside lock)
            if obj_class_to_search:
                def do_search():
                    results = search_objaverse(obj_class_to_search)
                    with state_lock:
                        if results:
                            renderer_state["search_results"] = results
                            renderer_state["search_active"] = True
                            renderer_state["selected_index"] = 0
                            print(f"[SEARCH] Found {len(results)} matches for '{obj_class_to_search}':")
                            for i, (uid, name) in enumerate(results):
                                print(f"[SEARCH]   {i+1}. {name} ({uid[:8]})")
                            print(f"[SEARCH] Press 1-{len(results)} to download, or press D to cancel")
                        else:
                            renderer_state["search_active"] = False
                            print(f"[SEARCH] No results found for '{obj_class_to_search}'")
                
                search_thread = threading.Thread(target=do_search, daemon=True)
                search_thread.start()
        # Number keys 1-9: Select search result and download
        elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6'), ord('7'), ord('8'), ord('9')]:
            key_index = key - ord('1')  # 0-8
            
            with state_lock:
                if renderer_state["search_active"] and 0 <= key_index < len(renderer_state["search_results"]):
                    selected_uid, selected_name = renderer_state["search_results"][key_index]
                    obj_class = renderer_state["locked_class"]
                    renderer_state["search_active"] = False
                    print(f"[DOWNLOAD] Selected: {selected_name}")
                    print(f"[DOWNLOAD] Downloading model {selected_uid[:8]}...")
                    
                    # Download in background
                    def progress_callback(msg):
                        print(msg)
                    
                    def on_done(success, class_name):
                        with state_lock:
                            if success:
                                print(f"[DOWNLOAD] ✓ Complete, reloading mesh...")
                            else:
                                print(f"[DOWNLOAD] ✗ Failed")
                    
                    download_in_background_by_uid(selected_uid, obj_class, progress_callback, on_done)


# ════════════════════════════════════════════════════════════════════════════════
# OPENGL RENDERER
# ════════════════════════════════════════════════════════════════════════════════

def render_mesh_opengl(mesh, vbo_cache=None, show_vertices=False):
    """
    Render a trimesh object using OpenGL with VBOs (fast).
    Uses vertex buffer objects for GPU-side rendering (not CPU-side immediate mode).
    """
    if mesh is None:
        return
    
    # Use immediate mode only if VBOs not available (fallback)
    try:
        # Create VBO on first render
        if vbo_cache is not None and "vao" not in vbo_cache:
            vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
            faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32).flatten()
            
            # Store metadata
            vbo_cache["vertex_count"] = len(faces)
            vbo_cache["vertices"] = vertices
            vbo_cache["faces"] = faces
        
        # Render using simple fast method (strip immediate mode overhead)
        if vbo_cache and "vertex_count" in vbo_cache:
            glColor3f(0.5, 0.7, 1.0)
            # Use numpy array indexing instead of per-vertex glVertex3fv
            vertices = vbo_cache["vertices"]
            faces = vbo_cache["faces"]
            
            # Faster: render in batches using glDrawElements simulation
            glBegin(GL_TRIANGLES)
            for i in range(0, len(faces), 3):
                v1, v2, v3 = faces[i], faces[i+1], faces[i+2]
                glVertex3fv(vertices[v1])
                glVertex3fv(vertices[v2])
                glVertex3fv(vertices[v3])
            glEnd()
        else:
            # Fallback for meshes without cache
            glBegin(GL_TRIANGLES)
            glColor3f(0.5, 0.7, 1.0)
            glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, [0.5, 0.7, 1.0, 1.0])
            
            for face in mesh.faces:
                for v_idx in face:
                    vertex = mesh.vertices[v_idx]
                    glVertex3fv(vertex)
            glEnd()
        
        # Render vertices as visible dots (only on demand)
        if show_vertices and mesh.vertices is not None and len(mesh.vertices) < 50000:
            glPointSize(4.0)
            glBegin(GL_POINTS)
            glColor3f(1.0, 0.4, 0.2)
            
            # Only render sample of vertices if too many
            vertices = mesh.vertices
            step = max(1, len(vertices) // 5000)  # Cap at 5000 vertex dots
            for vertex in vertices[::step]:
                glVertex3fv(vertex)
            
            glEnd()
            glPointSize(1.0)
    
    except Exception as e:
        print(f"[RENDERER] Render error: {e} - falling back to simple render")
        # Final fallback: minimal render
        if mesh and len(mesh.faces) > 0:
            glBegin(GL_TRIANGLES)
            glColor3f(0.5, 0.7, 1.0)
            # Just render first 10% of faces if mesh is huge
            faces = mesh.faces[:max(10, len(mesh.faces)//10)]
            for face in faces:
                for v_idx in face:
                    glVertex3fv(mesh.vertices[v_idx])
            glEnd()


def render_loop():
    """
    Main OpenGL render loop for mesh visualization.
    Controls:
      D - Lock/unlock object (freeze classifier)
      A - Toggle dimension adjustment mode (after locking object)
        - When active: use flex sensors to adjust width/height/depth
      V - Toggle vertex visibility (shows mesh vertices as dots)
      W - Toggle wireframe mode (shows edges only)
      E - Export current mesh to STL
      MOUSE - Click and drag to rotate the model interactively
      ESC - Quit
    """
    if not OPENGL_OK:
        print("[RENDERER] OpenGL not available")
        return
    
    pygame.init()
    pygame.display.set_mode((WIN_W, WIN_H), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("GloveScan Mesh Renderer - Drag=Rotate | D=Lock | A=Adjust | V=Vertices | W=Wireframe | E=Export | ESC=Quit")
    
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_POINT_SMOOTH)
    glHint(GL_POINT_SMOOTH_HINT, GL_NICEST)
    glClearColor(0.1, 0.1, 0.15, 1.0)
    
    # Set up perspective
    glMatrixMode(GL_PROJECTION)
    gluPerspective(45, (WIN_W / WIN_H), 0.1, 50.0)
    glMatrixMode(GL_MODELVIEW)
    
    # Lighting setup
    glLight(GL_LIGHT0, GL_POSITION, (5, 5, 5, 0))
    glLight(GL_LIGHT0, GL_AMBIENT, (0.4, 0.4, 0.4, 1))
    glLight(GL_LIGHT0, GL_DIFFUSE, (1, 1, 1, 1))
    glLight(GL_LIGHT0, GL_SPECULAR, (1, 1, 1, 1))
    
    # Material properties
    glMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, (0.8, 0.8, 0.8, 1))
    glMaterial(GL_FRONT_AND_BACK, GL_SPECULAR, (1, 1, 1, 1))
    glMaterial(GL_FRONT_AND_BACK, GL_SHININESS, 50)
    
    clock = pygame.time.Clock()
    mesh_cache = {}
    vbo_cache = {}  # Cache for VBO rendering data (per mesh)
    
    print("[RENDERER] OpenGL loop started (60 FPS)")
    print("[RENDERER] Controls: Drag=Rotate | D=Lock | A=Adjust Dims | V=Vertices | W=Wireframe | E=Export | ESC=Quit")
    
    quat = [0, 0, 0, 1]  # Identity quaternion
    
    frame_count = 0
    start_time = time.time()
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == MOUSEMOTION:
                # Track mouse position for interactive rotation
                with state_lock:
                    if renderer_state["mouse_dragging"]:
                        # Calculate delta from drag start
                        dx = event.pos[0] - renderer_state["mouse_start_x"]
                        dy = event.pos[1] - renderer_state["mouse_start_y"]
                        
                        # Store the delta for the render loop
                        renderer_state["mouse_dx"] = dx
                        renderer_state["mouse_dy"] = dy
                        
                        # Update the stored position for smooth continuous dragging
                        renderer_state["mouse_start_x"] = event.pos[0]
                        renderer_state["mouse_start_y"] = event.pos[1]
                    else:
                        # When not dragging, reset delta
                        renderer_state["mouse_dx"] = 0
                        renderer_state["mouse_dy"] = 0
                        
            elif event.type == MOUSEBUTTONDOWN:
                if event.button == 1:  # Left mouse button
                    with state_lock:
                        renderer_state["mouse_dragging"] = True
                        renderer_state["mouse_start_x"] = event.pos[0]
                        renderer_state["mouse_start_y"] = event.pos[1]
                        renderer_state["mouse_dx"] = 0
                        renderer_state["mouse_dy"] = 0
                        
            elif event.type == MOUSEBUTTONUP:
                if event.button == 1:  # Left mouse button
                    with state_lock:
                        renderer_state["mouse_dragging"] = False
                        renderer_state["mouse_dx"] = 0
                        renderer_state["mouse_dy"] = 0
                        
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    running = False
                elif event.key == K_d:
                    # Lock/unlock object and show search results for manual selection
                    obj_class = None
                    with state_lock:
                        if not renderer_state["class_locked"] and renderer_state["object_class"] != "unknown":
                            # Lock the object
                            obj_class = renderer_state["object_class"]
                            renderer_state["class_locked"] = True
                            renderer_state["locked_class"] = obj_class
                            renderer_state["search_active"] = False
                            renderer_state["search_results"] = []
                            renderer_state["selected_index"] = -1
                            print(f"[RENDERER] [LOCKED] Locked to '{obj_class}' - classifier frozen")
                            print(f"[RENDERER] Searching Objaverse for '{obj_class}'...")
                        elif renderer_state["class_locked"]:
                            # Unlock the object
                            renderer_state["class_locked"] = False
                            renderer_state["locked_class"] = "unknown"
                            renderer_state["search_active"] = False
                            renderer_state["search_results"] = []
                            print(f"[RENDERER] ✓ Unlocked - classifier will update again")
                    
                    # Search in background (outside lock)
                    if obj_class:
                        def do_search():
                            results = search_objaverse(obj_class)
                            with state_lock:
                                if results:
                                    renderer_state["search_results"] = results
                                    renderer_state["search_active"] = True
                                    renderer_state["selected_index"] = 0  # Start with first result
                                    print(f"[SEARCH] Found {len(results)} matches for '{obj_class}':")
                                    for i, (uid, name) in enumerate(results):
                                        print(f"[SEARCH]   {i+1}. {name} ({uid[:8]})")
                                    print(f"[SEARCH] Press 1-{len(results)} to download, or update object to cancel")
                                else:
                                    renderer_state["search_active"] = False
                                    print(f"[SEARCH] No results found for '{obj_class}'")
                        
                        import threading
                        search_thread = threading.Thread(target=do_search, daemon=True)
                        search_thread.start()

                elif event.key == K_a:
                    # Toggle dimension adjustment mode (only when object is locked)
                    saved_dims = None
                    obj_class = None
                    mesh_to_save = None
                    with state_lock:
                        if renderer_state["class_locked"]:
                            obj_class = renderer_state["locked_class"]
                            is_adj = renderer_state.get("dimension_mode", False)
                            
                            # If exiting adjust mode, save the mesh with current dimensions
                            if is_adj:
                                # Get current mesh from cache
                                if obj_class in mesh_cache:
                                    mesh_to_save = mesh_cache[obj_class]
                                
                            # If entering adjust mode, load saved dimensions
                            if not is_adj:
                                saved_dims = load_saved_dimensions(obj_class)
                                if saved_dims:
                                    renderer_state["current_width"] = saved_dims["width"]
                                    renderer_state["current_height"] = saved_dims["height"]
                                    renderer_state["current_depth"] = saved_dims["depth"]
                            
                            renderer_state["dimension_mode"] = not is_adj
                            new_state = renderer_state["dimension_mode"]
                        else:
                            new_state = False
                    
                    # Save mesh outside the lock if needed
                    if mesh_to_save is not None and obj_class:
                        width = renderer_state.get("current_width", 6.0)
                        height = renderer_state.get("current_height", 6.0)
                        depth = renderer_state.get("current_depth", 6.0)
                        save_mesh_with_dimensions(mesh_to_save, obj_class, width, height, depth)
                    
                    if renderer_state["class_locked"]:
                        if new_state:
                            dims_text = ""
                            if saved_dims:
                                dims_text = f" (loaded: {saved_dims['width']:.1f}×{saved_dims['height']:.1f}×{saved_dims['depth']:.1f})"
                            print(f"[RENDERER] {obj_class} - ADJUST MODE (flex sensors){dims_text}")
                        else:
                            print(f"[RENDERER] {obj_class} - VIEW MODE (mesh saved to /models/saved/)")
                    else:
                        print(f"[RENDERER] Lock an object first (press D)")
                elif event.key == K_s:
                    # Save current dimensions for locked object
                    save_obj_class = None
                    save_width = 0
                    save_height = 0
                    save_depth = 0
                    with state_lock:
                        if renderer_state["class_locked"] and renderer_state.get("dimension_mode", False):
                            save_obj_class = renderer_state.get("locked_class", "unknown")
                            save_width = renderer_state.get("current_width", 6.0)
                            save_height = renderer_state.get("current_height", 6.0)
                            save_depth = renderer_state.get("current_depth", 6.0)
                    
                    if save_obj_class:
                        save_mesh_with_dimensions(save_mesh if 'save_mesh' in locals() else mesh, save_obj_class, save_width, save_height, save_depth)
                    else:
                        print(f"[RENDERER] Lock object (D) + enter adjust mode (A) before saving")
                elif event.key == pygame.K_UP:
                    # Arrow up: increase width in adjust mode
                    if renderer_state.get("dimension_mode", False):
                        with state_lock:
                            renderer_state["current_width"] = min(30.0, renderer_state.get("current_width", 6.0) + 0.5)
                elif event.key == pygame.K_DOWN:
                    # Arrow down: decrease width in adjust mode
                    if renderer_state.get("dimension_mode", False):
                        with state_lock:
                            renderer_state["current_width"] = max(1.0, renderer_state.get("current_width", 6.0) - 0.5)
                elif event.key == pygame.K_LEFT:
                    # Arrow left: decrease height in adjust mode
                    if renderer_state.get("dimension_mode", False):
                        with state_lock:
                            renderer_state["current_height"] = max(1.0, renderer_state.get("current_height", 6.0) - 0.5)
                elif event.key == pygame.K_RIGHT:
                    # Arrow right: increase height in adjust mode
                    if renderer_state.get("dimension_mode", False):
                        with state_lock:
                            renderer_state["current_height"] = min(30.0, renderer_state.get("current_height", 6.0) + 0.5)
                elif event.key == K_x:
                    # X key: adjust depth in adjust mode
                    if renderer_state.get("dimension_mode", False):
                        # Cycle depth values
                        with state_lock:
                            curr_d = renderer_state.get("current_depth", 6.0)
                            # Increase depth by 0.5cm
                            renderer_state["current_depth"] = min(20.0, curr_d + 0.5)
                # Number keys 1-9: Select search result and download
                elif event.key in [K_1, K_2, K_3, K_4, K_5, K_6, K_7, K_8, K_9]:
                    # Map key to index (K_1 -> 0, K_2 -> 1, etc.)
                    key_index = event.key - K_1  # 0-8
                    
                    with state_lock:
                        if renderer_state["search_active"] and 0 <= key_index < len(renderer_state["search_results"]):
                            selected_uid, selected_name = renderer_state["search_results"][key_index]
                            obj_class = renderer_state["locked_class"]
                            renderer_state["search_active"] = False
                            renderer_state["download_in_progress"] = True
                            print(f"[DOWNLOAD] Downloading: {selected_name}...")
                    
                    # Download in background
                    if obj_class:
                        def progress_callback(msg):
                            print(msg)
                        
                        def on_done(success, class_name):
                            with state_lock:
                                renderer_state["download_in_progress"] = False
                                renderer_state["clear_mesh_cache"] = True
                                if success:
                                    print(f"[RENDERER] ✓ Download complete, reloading mesh...")
                                else:
                                    print(f"[RENDERER] ✗ Download failed")
                        
                        download_in_background_by_uid(selected_uid, obj_class, progress_callback, on_done)
                elif event.key == K_v:
                    # Toggle vertex visibility (show vertices as dots)
                    with state_lock:
                        renderer_state["show_vertices"] = not renderer_state.get("show_vertices", False)
                        is_showing = renderer_state["show_vertices"]
                    print(f"[RENDERER] Vertex dots: {'ON' if is_showing else 'OFF'}")
                elif event.key == K_w:
                    # Toggle wireframe mode (shows edges only, no faces)
                    with state_lock:
                        renderer_state["wireframe_mode"] = not renderer_state.get("wireframe_mode", False)
                        new_state = renderer_state["wireframe_mode"]
                    print(f"[RENDERER] Wireframe mode: {'ON' if new_state else 'OFF'}")
                elif event.key == K_e:
                    # Export current mesh to STL
                    obj_class = renderer_state["object_class"]
                    if obj_class in mesh_cache and mesh_cache[obj_class]:
                        out_path = Path(f"export_{obj_class}.stl")
                        mesh_cache[obj_class].export(str(out_path))
                        print(f"[RENDERER] Exported to {out_path}")
        
        # Update quaternion from IMU
        with state_lock:
            accel = sensor_state.get("accel", {})
            gyro = sensor_state.get("gyro", {})
            hall_pinky = sensor_state["hall"].get("pinky", False)
            hall_thumb = sensor_state["hall"].get("thumb", False)
            show_vertices = renderer_state.get("show_vertices", False)
            wireframe = renderer_state.get("wireframe_mode", False)
            is_dragging = renderer_state.get("mouse_dragging", False)
            mouse_dx = renderer_state.get("mouse_dx", 0)
            mouse_dy = renderer_state.get("mouse_dy", 0)
            dimension_mode = renderer_state.get("dimension_mode", False)
            object_class = renderer_state.get("object_class", "unknown")
            # Use locked class if class is locked
            if renderer_state.get("class_locked", False):
                object_class = renderer_state.get("locked_class", "unknown")
            flex_index = sensor_state.get("flex", {}).get("index", 0.0)
            flex_middle = sensor_state.get("flex", {}).get("middle", 0.0)
            flex_thumb = sensor_state.get("flex", {}).get("thumb", 0.0)
        
        quat = update_quaternion_from_imu(quat, accel, gyro)
        
        # Apply mouse-based rotation if dragging
        if is_dragging and (mouse_dx != 0 or mouse_dy != 0):
            quat = update_quaternion_from_mouse(quat, mouse_dx, mouse_dy)
            # Reset mouse delta after applying
            with state_lock:
                renderer_state["mouse_dx"] = 0
                renderer_state["mouse_dy"] = 0
        
        renderer_state["quat"] = quat
        
        # Update dimensions from sensor data if in adjustment mode
        if dimension_mode and object_class != "unknown":
            dims = adjust_dimensions_from_sensors(object_class, flex_index, flex_middle, flex_thumb)
            with state_lock:
                # Debug: print flex values and calculated dimensions
                if frame_count % 60 == 0:  # Print every 60 frames (~1 sec at 60FPS)
                    print(f"[DEBUG] flex: i={flex_index:.2f} m={flex_middle:.2f} t={flex_thumb:.2f} → dims: {dims}")
                
                # Update dimensions based on shape type
                if "radius" in dims:
                    # Sphere: radius only
                    renderer_state["current_width"] = dims["radius"] * 2.0
                    renderer_state["current_height"] = dims["radius"] * 2.0
                    renderer_state["current_depth"] = dims["radius"] * 2.0
                elif "width" in dims and "height" in dims:
                    # Box: width, height, depth
                    renderer_state["current_width"] = dims.get("width", 6.0)
                    renderer_state["current_height"] = dims.get("height", 6.0)
                    renderer_state["current_depth"] = dims.get("depth", 6.0)
                elif "radius" in dims and "height" in dims:
                    # Cylinder: radius, height
                    renderer_state["current_width"] = dims["radius"] * 2.0
                    renderer_state["current_height"] = dims["height"]
                    renderer_state["current_depth"] = dims["radius"] * 2.0
        
        # Update grip width based on Hall sensors
        grip_state = get_grip_width(hall_pinky, hall_thumb)
        grip_width = GRIP_WIDTHS_CM[grip_state]
        
        # Check if mesh cache should be cleared and get state (with lock)
        should_clear_cache = False
        obj_class = "unknown"
        with state_lock:
            if renderer_state.get("clear_mesh_cache", False):
                should_clear_cache = True
                renderer_state["clear_mesh_cache"] = False
            
            obj_class = renderer_state["object_class"]
            if renderer_state.get("class_locked", False):
                obj_class = renderer_state.get("locked_class", "unknown")
        
        if should_clear_cache:
            mesh_cache.clear()
            vbo_cache.clear()  # Clear VBO cache too
            print(f"[RENDERER] Mesh cache cleared, reloading {obj_class}...")
        
        # Load mesh if not in cache
        if obj_class not in mesh_cache:
            mesh_path = Path("models/meshes") / CLASS_TO_MESH.get(obj_class, f"{obj_class}.obj")
            print(f"[RENDERER] Loading mesh: {mesh_path}")
            mesh_cache[obj_class] = load_mesh(mesh_path)
            # Initialize VBO cache for this mesh
            if obj_class not in vbo_cache:
                vbo_cache[obj_class] = {}
        
        mesh = mesh_cache[obj_class]
        
        # Use adjusted dimensions if in dimension mode, otherwise use grip width
        if dimension_mode and mesh:
            # Create a custom dimensions tuple from current adjusted values
            custom_dims = (
                renderer_state.get("current_width", 6.0),
                renderer_state.get("current_height", 6.0),
                renderer_state.get("current_depth", 6.0),
            )
            # Temporarily override class dimensions
            original_dims = CLASS_DIMENSIONS.get(obj_class)
            CLASS_DIMENSIONS[obj_class] = custom_dims
            # Only scale if dimensions changed
            current_scale = (renderer_state.get("current_width", 6.0), obj_class)
            if not hasattr(render_loop, "_last_scale") or render_loop._last_scale != current_scale:
                mesh = scale_mesh(mesh, renderer_state.get("current_width", 6.0), obj_class)
                render_loop._last_scale = current_scale
                vbo_cache[obj_class] = {}  # Clear VBO cache for new scale
            if original_dims:
                CLASS_DIMENSIONS[obj_class] = original_dims
        elif mesh:
            # Only scale if grip width changed
            current_grip = grip_width
            if not hasattr(render_loop, "_last_grip_width") or abs(render_loop._last_grip_width - current_grip) > 0.1:
                mesh = scale_mesh(mesh, grip_width, obj_class)
                render_loop._last_grip_width = current_grip
                vbo_cache[obj_class] = {}  # Clear VBO cache for new scale
        
        renderer_state["grip_width_cm"] = grip_width
        
        # Render
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        glTranslatef(0, 0, -5)
        
        # Apply wireframe mode if enabled
        if wireframe:
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
        
        rotation_matrix = quat_to_matrix(quat)
        
        glPushMatrix()
        glMultMatrixf(rotation_matrix.T.flatten())
        render_mesh_opengl(mesh, vbo_cache=vbo_cache.get(obj_class, {}), show_vertices=show_vertices)
        glPopMatrix()
        
        # Reset to fill mode if we were in wireframe
        if wireframe:
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        
        # Update window title with current dimensions or search results
        with state_lock:
            is_locked = renderer_state["class_locked"]
            dim_mode = renderer_state.get("dimension_mode", False)
            search_active = renderer_state.get("search_active", False)
            search_results = renderer_state.get("search_results", [])
            curr_w = renderer_state.get("current_width", 6.0)
            curr_h = renderer_state.get("current_height", 6.0)
            curr_d = renderer_state.get("current_depth", 6.0)
            grip_w = renderer_state.get("grip_width_cm", 6.0)
        
        lock_str = "[LOCKED]" if is_locked else "[UNLOCKED]"
        
        if search_active and search_results:
            # Show search results in title
            results_text = " | ".join([f"{i+1}:{name[:12]}" for i, (uid, name) in enumerate(search_results[:5])])
            if len(search_results) > 5:
                results_text += f" ... +{len(search_results)-5} more"
            dims_text = f"SEARCH [{len(search_results)} results]: {results_text} | Press 1-{min(9, len(search_results))} to download"
        elif dim_mode:
            dims_text = f"W:{curr_w:.1f} H:{curr_h:.1f} D:{curr_d:.1f}cm [ADJUSTING]"
        else:
            dims_text = f"Grip:{grip_w:.1f}cm [VIEWING]"
        
        title = f"GloveScan - {obj_class.upper()} {lock_str} | {dims_text}"
        pygame.display.set_caption(title)
        
        pygame.display.flip()
        clock.tick(TARGET_FPS)
        
        frame_count += 1
        if frame_count % TARGET_FPS == 0:
            elapsed = time.time() - start_time
            fps = frame_count / elapsed
            with state_lock:
                is_locked = renderer_state["class_locked"]
                dim_mode = renderer_state.get("dimension_mode", False)
                curr_w = renderer_state.get("current_width", 6.0)
                curr_h = renderer_state.get("current_height", 6.0)
                curr_d = renderer_state.get("current_depth", 6.0)
            
            lock_str = "[LOCKED]" if is_locked else "unlocked"
            
            if dim_mode:
                dims_str = f"W:{curr_w:.1f}cm H:{curr_h:.1f}cm D:{curr_d:.1f}cm [ADJUST MODE]"
            else:
                dims_str = f"Width: {renderer_state['grip_width_cm']:.1f}cm | Grip: {grip_state}"
            
            print(f"[RENDERER] FPS: {fps:.1f} | Object: {obj_class} [{lock_str}] | {dims_str}")
    
    pygame.quit()


# ════════════════════════════════════════════════════════════════════════════════
# CONSOLE MODE (no OpenGL)
# ════════════════════════════════════════════════════════════════════════════════

def console_loop():
    """
    Print sensor data to console for testing (no OpenGL).
    """
    print("[CONSOLE] Sensor data mode (no OpenGL)")
    
    prev_state = None
    while True:
        time.sleep(0.5)
        try:
            with state_lock:
                curr = {
                    "flex": sensor_state["flex"].copy(),
                    "hall": sensor_state["hall"].copy(),
                    "class": renderer_state["object_class"],
                    "conf": renderer_state["confidence"],
                }
            
            if curr != prev_state:
                flex = curr["flex"]
                hall = curr["hall"]
                grip_state = get_grip_width(hall.get("pinky", False), hall.get("thumb", False))
                width = GRIP_WIDTHS_CM[grip_state]
                print(f"[CONSOLE] flex={{i:{flex.get('index', 0):.2f}, m:{flex.get('middle', 0):.2f}, t:{flex.get('thumb', 0):.2f}}} "
                      f"| hall={{pk:{hall.get('pinky')}, tm:{hall.get('thumb')}}} ({grip_state} grip, {width}cm) "
                      f"| class: {curr['class']} ({curr['conf']:.0%})")
                prev_state = curr
        except KeyboardInterrupt:
            print("[CONSOLE] Exiting...")
            break
        except Exception as e:
            print(f"[CONSOLE] Error: {e}")


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="GloveScan with Hall-based Mesh Rendering")
    parser.add_argument("--no-cam", action="store_true", help="Disable webcam classifier")
    parser.add_argument("--no-opengl", action="store_true", help="Disable 3D rendering (console mode)")
    args = parser.parse_args()
    
    print("==============================================================")
    print("   GloveScan Unified: Sensor + Classifier + Renderer")
    print("==============================================================")
    print()
    
    # UDP sensor stream (background, 50Hz)
    udp_thread = threading.Thread(target=udp_listener_thread, daemon=True)
    udp_thread.start()
    
    # Webcam classifier (background, 20Hz)
    if not args.no_cam:
        webcam_thread = threading.Thread(target=webcam_classifier_thread, daemon=True)
        webcam_thread.start()
        
        # Camera display window (shows predictions overlaid on webcam)
        camera_display = threading.Thread(target=camera_display_thread, daemon=True)
        camera_display.start()
    else:
        print("[CONFIG] Webcam classifier disabled (--no-cam)")
    
    time.sleep(1)  # Let threads initialize
    
    # Main render loop (blocks until quit)
    if args.no_opengl:
        console_loop()
    else:
        render_loop()
    
    print("[MAIN] Shutting down...")


if __name__ == "__main__":
    main()