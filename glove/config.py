"""
config.py — all constants, YOLO map, and shared state
"""
import threading

# ── Window / stream settings ──────────────────────────────────────────────────
UDP_PORT         = 4210
WIN_W, WIN_H     = 800, 600
CAM_W, CAM_H     = 960, 540
TARGET_FPS       = 50
YOLO_INTERVAL    = 0.4    # seconds between YOLO inference calls
SHAPE_LOCK_SECS  = 2.5    # seconds to hold a detection before allowing switch
LOCK_CONF_THRESH = 0.45   # minimum YOLO confidence to lock a shape
HAND_LENGTH_CM   = 19.0   # average adult male hand: wrist → middle fingertip
HAND_BOX_PAD     = 20     # px padding around hand landmarks for YOLO crop

# ── YOLO class → shape primitive ─────────────────────────────────────────────
# Only objects that can realistically be held in one hand
YOLO_SHAPE_MAP = {
    # narrow cylinders (pen/pencil → toothbrush in COCO)
    "toothbrush":  "cylinder_narrow",
    "knife":       "cylinder_narrow",
    "fork":        "cylinder_narrow",
    "spoon":       "cylinder_narrow",
    "scissors":    "cylinder_narrow",
    # wide cylinders
    "bottle":      "cylinder_wide",
    "cup":         "cylinder_wide",
    "wine glass":  "cylinder_wide",
    "bowl":        "cylinder_wide",
    # spheres
    "apple":       "sphere",
    "orange":      "sphere",
    "sports ball": "sphere",
    "banana":      "sphere",
    "donut":       "sphere",
    # flat boxes
    "cell phone":  "box",
    "remote":      "box",
    "mouse":       "box",
    "book":        "box",
    "sandwich":    "box",
    "wallet":      "box",
}

# ── Shape display colours (BGR for OpenCV) ───────────────────────────────────
SHAPE_2D_COLOR = {
    "sphere":          (80,  180, 255),
    "cylinder_narrow": (80,  230, 180),
    "cylinder_wide":   (100, 160, 255),
    "box":             (120, 255, 160),
    "none":            (100, 100, 120),
}

LABEL_DISPLAY = {
    "sphere":          "Apple / Ball",
    "cylinder_narrow": "Pencil / Pen",
    "cylinder_wide":   "Cup / Bottle",
    "box":             "Phone / Book",
    "none":            "???",
}

# ── Shared state (written by UDP + webcam threads, read by 3D thread) ────────
state_lock   = threading.Lock()
sensor_state = {
    "flex_index":     0.0,
    "flex_middle":    0.0,
    "flex_thumb":     0.0,
    "touch":          [False, False, False, False],
    "accel":          {"x": 0.0, "y": 0.0, "z": 0.0},
    "gyro":           {"x": 0.0, "y": 0.0, "z": 0.0},
    "last_rx":        0.0,
    "grip_angle_deg": 0.0,
    "grip_span_px":   100,
    # YOLO
    "yolo_shape":     "none",
    "yolo_label":     "",
    "yolo_conf":      0.0,
    "yolo_box_cm":    (0.0, 0.0),
    # shape lock
    "locked_shape":   "none",
    "locked_label":   "",
    "lock_until":     0.0,
    # camera scale
    "px_per_cm":      30.0,
}