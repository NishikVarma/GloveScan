"""
main.py — Smart Sensing Glove entry point
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Usage:
  python main.py           # full mode (webcam + 3D)
  python main.py --no-cam  # sensor + 3D only

Modules:
  glove/config.py     — constants, YOLO map, shared state
  glove/sensor.py     — UDP listener, sensor classifier, dimension calculator
  glove/renderer3d.py — OpenGL 3D window
  glove/webcam.py     — MediaPipe + YOLO camera thread
"""

import argparse
import threading

try:
    from glove.renderer3d import run_3d_window
    OPENGL_OK = True
except ImportError:"""
main.py — Smart Sensing Glove entry point
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Usage:
  python main.py           # full mode (webcam + 3D)
  python main.py --no-cam  # sensor + 3D only

Modules:
  glove/config.py          — constants, YOLO map, shared state
  glove/sensor.py          — UDP listener, sensor classifier, dimension calculator
  glove/renderer3d.py      — OpenGL 3D window
  glove/webcam.py          — glove detection + landmark extraction + YOLO camera thread
  glove/glove_geometry.py  — fingertip extraction from glove contour (no skin tone needed)

Controls (camera window must have focus):
  C       — calibrate glove color (hold glove in yellow box first)
  R       — reset calibration
  D       — toggle mask debug window
  ] / [   — raise / lower brightness threshold
  Q       — quit
"""

import argparse
import threading
import time

try:
    from glove.renderer3d import run_3d_window
    OPENGL_OK = True
except ImportError:
    OPENGL_OK = False
    print("[WARN] OpenGL/pygame not available — 3D window disabled")

from glove.sensor import udp_listener, sensor_classify, get_dimensions
from glove.webcam import run_webcam
from glove.config import sensor_state, state_lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Sensing Glove Visualizer")
    parser.add_argument("--no-cam", action="store_true", help="Disable webcam window")
    args = parser.parse_args()

    # UDP sensor stream (background)
    threading.Thread(target=udp_listener, daemon=True).start()

    # Webcam + YOLO + glove detection (background)
    if not args.no_cam:
        threading.Thread(target=run_webcam, kwargs={"no_cam": False}, daemon=True).start()

    # 3D window — must run on main thread (OpenGL requirement)
    if OPENGL_OK:
        run_3d_window()
    else:
        print("[3D] OpenGL unavailable — printing sensor data to console.")
        try:
            while True:
                time.sleep(0.5)
                with state_lock:
                    fi = sensor_state["flex_index"]
                    fm = sensor_state["flex_middle"]
                    ft = sensor_state["flex_thumb"]
                    ls = sensor_state["locked_shape"]
                    bc = sensor_state["yolo_box_cm"]
                shape = ls if ls != "none" else sensor_classify(fi, fm, ft, [False]*4)
                dims  = get_dimensions(shape, fi, fm, ft, bc)
                print(f"I={fi:.2f} M={fm:.2f} T={ft:.2f} → {shape} {dims}")
        except KeyboardInterrupt:
            print("Exiting.")
    OPENGL_OK = False
    print("[WARN] OpenGL/pygame not available — 3D window disabled")

from glove.sensor  import udp_listener
from glove.webcam  import run_webcam
from glove.config  import sensor_state, state_lock
from glove.sensor  import sensor_classify, get_dimensions

import time

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Sensing Glove Visualizer")
    parser.add_argument("--no-cam", action="store_true", help="Disable webcam window")
    args = parser.parse_args()

    # UDP sensor stream (background)
    threading.Thread(target=udp_listener, daemon=True).start()

    # Webcam + YOLO (background)
    if not args.no_cam:
        threading.Thread(target=run_webcam, kwargs={"no_cam": False}, daemon=True).start()

    # 3D window — must run on main thread (OpenGL requirement)
    if OPENGL_OK:
        run_3d_window()
    else:
        print("[3D] OpenGL unavailable — printing sensor data to console.")
        try:
            while True:
                time.sleep(0.5)
                with state_lock:
                    fi = sensor_state["flex_index"]
                    fm = sensor_state["flex_middle"]
                    ft = sensor_state["flex_thumb"]
                    ls = sensor_state["locked_shape"]
                    bc = sensor_state["yolo_box_cm"]
                shape = ls if ls != "none" else sensor_classify(fi, fm, ft, [False]*4)
                dims  = get_dimensions(shape, fi, fm, ft, bc)
                print(f"I={fi:.2f} M={fm:.2f} T={ft:.2f} → {shape} {dims}")
        except KeyboardInterrupt:
            print("Exiting.")