import threading

# ── Window / stream settings ──────────────────────────────────────────────────
UDP_PORT         = 4210
WIN_W, WIN_H     = 800, 600
CAM_W, CAM_H     = 960, 540
TARGET_FPS       = 50
YOLO_INTERVAL    = 0.4    
SHAPE_LOCK_SECS  = 2.5    
LOCK_CONF_THRESH = 0.30   
HAND_LENGTH_CM   = 19.0   
HAND_BOX_PAD     = 20     

# ── YOLOWorld class list → shape primitive ────────────────────────────────────
YOLO_SHAPE_MAP = {
    "pen":               "cylinder_narrow",
    "pencil":            "cylinder_narrow",
    "marker":            "cylinder_narrow",
    "stylus":            "cylinder_narrow",
    "chopstick":         "cylinder_narrow",
    "toothbrush":        "cylinder_narrow",
    "knife":             "cylinder_narrow",
    "fork":              "cylinder_narrow",
    "spoon":             "cylinder_narrow",

    "bottle":            "cylinder_wide",
    "cup":               "cylinder_wide",
    "mug":               "cylinder_wide",
    "can":               "cylinder_wide",
    "glass":             "cylinder_wide",
    "thermos":           "cylinder_wide",
    "flask":             "cylinder_wide",
    "wine glass":        "cylinder_wide",
    "bowl":              "cylinder_wide",

    "apple":             "sphere",
    "orange":            "sphere",
    "orange fruit":      "sphere",
    "ball":              "sphere",
    "tennis ball":       "sphere",
    "golf ball":         "sphere",
    "baseball":          "sphere",
    "basketball":        "sphere",
    "sports ball":       "sphere",
    "donut":             "sphere",

    "phone":             "box",
    "smartphone":        "box",
    "book":              "box",
    "wallet":            "box",
    "remote":            "box",
    "mouse":             "box",
    "tablet":            "box",
    "box":               "box",
    "card":              "box",
    "cell phone":        "box",
    "sandwich":          "box",
}

# ── Shape display colours (BGR for OpenCV) ────────────────────────────────────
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

# ── Shared state ──────────────────────────────────────────────────────────────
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
    "yolo_shape":     "none",
    "yolo_label":     "",
    "yolo_conf":      0.0,
    "yolo_box_cm":    (0.0, 0.0),
    "locked_shape":   "none",
    "locked_label":   "",
    "lock_until":     0.0,
    "px_per_cm":      30.0,
}