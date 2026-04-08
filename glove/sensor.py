import socket, json, time, threading
from .config import state_lock, sensor_state, UDP_PORT

def udp_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.settimeout(1.0)
    sock.bind(("", UDP_PORT))
    print(f"[UDP] Listening on port {UDP_PORT} ...")
    while True:
        try:
            data, _ = sock.recvfrom(1024)
            pkt = json.loads(data.decode())
            with state_lock:
                sensor_state["flex_index"]  = float(pkt.get("flex", {}).get("index",  0))
                sensor_state["flex_middle"] = float(pkt.get("flex", {}).get("middle", 0))
                sensor_state["flex_thumb"]  = float(pkt.get("flex", {}).get("thumb",  0))
                sensor_state["touch"]       = pkt.get("touch", [False]*4)
                sensor_state["accel"]       = pkt.get("accel", {"x":0,"y":0,"z":0})
                sensor_state["gyro"]        = pkt.get("gyro",  {"x":0,"y":0,"z":0})
                sensor_state["last_rx"]     = time.time()
        except socket.timeout:
            continue
        except Exception as e:
            print(f"[UDP] parse error: {e}")


# ════════════════════════════════════════════════════════════════════════════════
# CLASS TO SHAPE MAPPING (Custom Model Classes → Hitbox Types)
# ════════════════════════════════════════════════════════════════════════════════

def class_to_shape(class_name: str) -> str:
    """
    Map custom model class to hitbox shape type.
    
    Custom classes from classes.json:
    - ball → sphere (adjustable by radius)
    - pen → cylinder_narrow (thin, long)
    - bottle, can, cup → cylinder_wide (fat, variable height)
    - book, phone, remote, scissors → box (cuboid, variable dimensions)
    
    Args:
        class_name: One of {ball, book, bottle, can, cup, pen, phone, remote, scissors}
        
    Returns:
        Shape type: "sphere", "cylinder_narrow", "cylinder_wide", "box"
    """
    shape_map = {
        "ball": "sphere",
        "pen": "cylinder_narrow",
        "bottle": "cylinder_wide",
        "can": "cylinder_wide",
        "cup": "cylinder_wide",
        "book": "box",
        "phone": "box",
        "remote": "box",
        "scissors": "box",
    }
    return shape_map.get(class_name, "box")


# ════════════════════════════════════════════════════════════════════════════════
# FLEX-BASED DIMENSION CALCULATION (No Pose Estimation)
# ════════════════════════════════════════════════════════════════════════════════

def get_dimensions(shape: str, fi: float, fm: float, ft: float) -> dict:
    """
    Calculate hitbox dimensions based on shape type and flex sensor values.
    
    Pure flex-based logic: higher flex = larger dimensions
    No vision bounding box, no hand pose estimation.
    
    Args:
        shape: One of {"sphere", "cylinder_narrow", "cylinder_wide", "box"}
        fi, fm, ft: Flex sensor values (0-1 normalized)
                    0 = relaxed (open), 1 = fully flexed (closed)
    
    Returns:
        dict with dimensions:
        - Sphere: {"radius": X}
        - Cylinder: {"radius": X, "height": Y}
        - Box: {"width": X, "height": Y, "depth": Z}
    """
    
    if shape == "sphere":
        return _sphere_dims(fi, fm, ft)
    elif shape == "cylinder_narrow":
        return _cylinder_narrow_dims(fi, fm, ft)
    elif shape == "cylinder_wide":
        return _cylinder_wide_dims(fi, fm, ft)
    elif shape == "box":
        return _box_dims(fi, fm, ft)
    
    return {}


def _sphere_dims(fi: float, fm: float, ft: float) -> dict:
    """
    Sphere: radius scales with max flex value.
    
    The larger the flex, the bigger the sphere.
    Range: 0.5cm (tiny marble) to 8cm (grapefruit)
    """
    max_flex = max(fi, fm, ft)
    min_radius = 0.5
    max_radius = 8.0
    radius = min_radius + max_flex * (max_radius - min_radius)
    
    return {"radius": round(radius, 2)}


def _cylinder_narrow_dims(fi: float, fm: float, ft: float) -> dict:
    """
    Narrow Cylinder (pen, toothbrush): thin and long.
    
    Height: scales with average of index and middle flex (hand spread)
    Radius: fixed small value (pen is always thin)
    Range: 5-20cm height, ~1mm radius
    """
    avg_flex = (fi + fm) / 2.0
    min_height = 5.0
    max_height = 20.0
    height = min_height + avg_flex * (max_height - min_height)
    
    # Pen radius is always small (just varies slightly)
    radius = 0.08 + ft * 0.02  # 0.8mm to 1.0mm
    
    return {
        "radius": round(radius, 3),
        "height": round(height, 2)
    }


def _cylinder_wide_dims(fi: float, fm: float, ft: float) -> dict:
    """
    Wide Cylinder (cup, bottle, can): fat and variable height.
    
    Radius: scales with max flex (how much you squeeze)
    Height: scales with average flex
    Range: 2-6cm radius, 8-25cm height
    """
    max_flex = max(fi, fm, ft)
    avg_flex = (fi + fm) / 2.0
    
    # Radius: bigger squeeze = wider opening
    min_radius = 2.0
    max_radius = 6.0
    radius = min_radius + max_flex * (max_radius - min_radius)
    
    # Height: depends on average finger flex
    min_height = 8.0
    max_height = 25.0
    height = min_height + avg_flex * (max_height - min_height)
    
    return {
        "radius": round(radius, 2),
        "height": round(height, 2)
    }


def _box_dims(fi: float, fm: float, ft: float) -> dict:
    """
    Box/Cuboid (book, phone, remote, scissors): three independent dimensions.
    
    Width: scales with index finger flex
    Height: scales with middle finger flex
    Depth: scales with thumb flex
    
    Range: 4-20cm (width), 6-25cm (height), 1-15cm (depth)
    """
    # Index flex controls width
    width = 4.0 + fi * 16.0  # 4-20cm
    
    # Middle flex controls height
    height = 6.0 + fm * 19.0  # 6-25cm
    
    # Thumb flex controls depth
    depth = 1.0 + ft * 14.0  # 1-15cm
    
    return {
        "width": round(width, 2),
        "height": round(height, 2),
        "depth": round(depth, 2)
    }