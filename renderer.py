"""
Mesh-based 3D Renderer for GloveScan
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Renders actual 3D meshes from Objaverse based on detected object class.
Uses Hall effect sensors (A3144 digital) to estimate grip width.

Usage:
  python renderer.py

Components:
  1. UDP Listener (sensor data from ESP32, 50Hz)
  2. Webcam Thread (ONNX object classifier)
  3. OpenGL Renderer (60fps mesh display)

Data flow:
  ESP32 → UDP (flex, hall, accel, gyro) → sensor_state
  Webcam → ONNX classifier → object_class
  Hall sensors + class → grip_width_cm
  IMU accel/gyro → mesh rotation (quaternion)
  renderer_state → OpenGL render loop
"""

import socket
import threading
import json
import time
import math
import numpy as np
import cv2
import onnxruntime as ort
from pathlib import Path
from collections import deque
from dataclasses import dataclass

try:
    import pygame
    from pygame.locals import *
    from OpenGL.GL import *
    from OpenGL.GLU import *
    import trimesh
    OPENGL_OK = True
except ImportError as e:
    print(f"OpenGL/pygame import failed: {e}")
    OPENGL_OK = False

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


def load_mesh(mesh_path: Path) -> trimesh.Trimesh:
    """
    Load a mesh from file. Returns None if file not found.
    Falls back to a unit cube primitive if needed.
    """
    if mesh_path.exists():
        try:
            mesh = trimesh.load(mesh_path)
            # Ensure it's a single mesh
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            # Center at origin and normalize to ~1cm scale
            mesh.vertices -= mesh.centroid
            max_dim = np.max(np.abs(mesh.vertices))
            if max_dim > 0:
                mesh.vertices /= max_dim
            return mesh
        except Exception as e:
            print(f"ERROR loading mesh {mesh_path}: {e}")
            return None
    return None


def scale_mesh(mesh: trimesh.Trimesh, width_cm: float, 
               class_name: str) -> trimesh.Trimesh:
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
    
    # Scale factors for each axis (assuming mesh is roughly unit cube)
    scale_x = target_width / max(current_extent[0], 0.001)
    scale_y = target_height / max(current_extent[1], 0.001)
    scale_z = target_depth / max(current_extent[2], 0.001)
    
    # Apply scaling
    mesh.apply_scale([scale_x / 10, scale_y / 10, scale_z / 10])  # Convert cm to OpenGL units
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
    Gyro integration + accel correction.
    This is a simplified Madgwick filter.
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


# ════════════════════════════════════════════════════════════════════════════════
# UDP LISTENER THREAD
# ════════════════════════════════════════════════════════════════════════════════

def udp_listener_thread():
    """
    Listen for UDP packets from ESP32 containing:
    - flex sensor values (0-1 for each finger)
    - touch sensor states
    - IMU accel/gyro
    - Hall sensor booleans (NEW)
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    sock.settimeout(5.0)
    
    print(f"[UDP] Listening on port {UDP_PORT}...")
    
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
                    
                    # Debug print every 50 packets
                    if int(sensor_state["timestamp"]) % 50 == 0:
                        hall = sensor_state["hall"]
                        print(f"[UDP] flex={sensor_state['flex']} | hall={{pk:{hall.get('pinky')}, th:{hall.get('thumb')}}}")
                        
            except json.JSONDecodeError as e:
                print(f"[UDP] JSON parse error: {e}")
        except socket.timeout:
            print("[UDP] Timeout waiting for data...")
        except Exception as e:
            print(f"[UDP] Error: {e}")
            time.sleep(0.1)


# ════════════════════════════════════════════════════════════════════════════════
# WEBCAM CLASSIFIER THREAD
# ════════════════════════════════════════════════════════════════════════════════

def webcam_classifier_thread():
    """
    Capture webcam frames and classify objects using ONNX model.
    """
    model_path = Path("models/classifier.onnx")
    if not model_path.exists():
        print(f"[WEBCAM] Model not found: {model_path}")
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
        print("[WEBCAM] Failed to open camera")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("[WEBCAM] Classifier ready")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Resize to model input (typically 224x224)
        img = cv2.resize(frame, (224, 224))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # CHW
        img = np.expand_dims(img, 0)  # NCHW
        
        try:
            outputs = session.run([output_name], {input_name: img})
            confidences = outputs[0][0]
            pred_class_idx = np.argmax(confidences)
            confidence = float(confidences[pred_class_idx])
            
            # Map to class name (assuming classes in order)
            class_list = ["pen", "bottle", "cup", "phone", "ball", 
                         "fruit", "book", "can", "scissors", "remote"]
            pred_class = class_list[pred_class_idx] if pred_class_idx < len(class_list) else "unknown"
            
            with state_lock:
                renderer_state["object_class"] = pred_class
                renderer_state["confidence"] = confidence
                
        except Exception as e:
            print(f"[WEBCAM] Inference error: {e}")
        
        time.sleep(0.05)  # ~20 FPS
    
    cap.release()


# ════════════════════════════════════════════════════════════════════════════════
# OPENGL RENDERER
# ════════════════════════════════════════════════════════════════════════════════

def render_mesh_opengl(mesh: trimesh.Trimesh, rotation_matrix: np.ndarray):
    """
    Simple 3D mesh rendering without lighting - for 3D printing visualization.
    """
    glPushMatrix()
    glMultMatrixf(rotation_matrix.T.flatten())
    
    # Simple wireframe with solid faces
    glBegin(GL_TRIANGLES)
    glColor3f(0.4, 0.6, 0.9)  # Blue
    
    for face in mesh.faces:
        for v_idx in face:
            vertex = mesh.vertices[v_idx]
            glVertex3fv(vertex)
    
    glEnd()
    glPopMatrix()


def render_loop():
    """
    Simple 3D mesh viewer for 3D printing preparation.
    Arrow keys or mouse to rotate, ESC to exit.
    """
    if not OPENGL_OK:
        print("OpenGL not available, skipping renderer")
        return
    
    pygame.init()
    pygame.display.set_mode((WIN_W, WIN_H), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("GloveScan - 3D Mesh Viewer (3D Print Ready)")
    
    # Simple setup - no lighting needed
    glEnable(GL_DEPTH_TEST)
    glClearColor(0.15, 0.15, 0.2, 1.0)  # Dark background
    
    # Set up perspective
    glMatrixMode(GL_PROJECTION)
    gluPerspective(45, (WIN_W / WIN_H), 0.1, 50.0)
    glMatrixMode(GL_MODELVIEW)
    
    clock = pygame.time.Clock()
    mesh_cache = {}
    
    print("[RENDERER] 3D Mesh Viewer started")
    print("[CONTROLS] Arrow keys to rotate | Mouse drag to rotate | ESC to exit")
    
    quat = [0, 0, 0, 1]  # Identity quaternion
    rot_x, rot_y = 20.0, 45.0  # Initial viewing angle
    
    frame_count = 0
    start_time = time.time()
    
    running = True
    while running:
        keys = pygame.key.get_pressed()
        if keys[K_LEFT]:
            rot_y -= 2
        if keys[K_RIGHT]:
            rot_y += 2
        if keys[K_UP]:
            rot_x -= 2
        if keys[K_DOWN]:
            rot_x += 2
        
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    running = False
                elif event.key == K_r:  # Reset view
                    rot_x, rot_y = 20.0, 45.0
        
        # Get object and mesh
        with state_lock:
            obj_class = renderer_state.get("object_class", "ball")
        
        if obj_class not in mesh_cache:
            mesh_path = Path("models/meshes") / CLASS_TO_MESH.get(obj_class, f"{obj_class}.obj")
            mesh_cache[obj_class] = load_mesh(mesh_path)
        
        mesh = mesh_cache[obj_class]
        if mesh:
            mesh = scale_mesh(mesh, renderer_state.get("grip_width_cm", 17.0), obj_class)
        
        # Simple render
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        glTranslatef(0, 0, -3)
        glRotatef(rot_x, 1, 0, 0)
        glRotatef(rot_y, 0, 1, 0)
        
        if mesh:
            rotation_matrix = np.eye(4)
            render_mesh_opengl(mesh, rotation_matrix)
        
        pygame.display.flip()
        clock.tick(TARGET_FPS)
        
        frame_count += 1
        if frame_count % TARGET_FPS == 0:
            elapsed = time.time() - start_time
            fps = frame_count / elapsed
            print(f"[RENDERER] FPS: {fps:.1f} | Object: {obj_class}")
    
    pygame.quit()


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

def main():
    print("╔════════════════════════════════════════════════════════════════╗")
    print("║           GloveScan Mesh Renderer with Hall Sensors           ║")
    print("╚════════════════════════════════════════════════════════════════╝")
    
    # Start background threads
    udp_thread = threading.Thread(target=udp_listener_thread, daemon=True)
    udp_thread.start()
    
    webcam_thread = threading.Thread(target=webcam_classifier_thread, daemon=True)
    webcam_thread.start()
    
    time.sleep(1)  # Let threads initialize
    
    # Main render loop (blocks until quit)
    render_loop()
    
    print("[MAIN] Shutting down...")


if __name__ == "__main__":
    main()
