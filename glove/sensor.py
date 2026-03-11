"""
sensor.py — UDP listener, sensor classifier, dimension calculator
"""
import socket, json, time, threading
from .config import state_lock, sensor_state, UDP_PORT


# ── UDP listener ──────────────────────────────────────────────────────────────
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


# ── Shape classifier (sensor fallback when YOLO has no detection) ─────────────
def sensor_classify(fi, fm, ft, touch):
    """
    fi/fm/ft: normalised flex values (1=flat, 0=fully curled)
    Returns shape string: sphere | cylinder_narrow | cylinder_wide | box | none
    """
    ci  = 1.0 - fi   # index curl  (0=flat, 1=curled)
    cm_ = 1.0 - fm   # middle curl
    ct  = 1.0 - ft   # thumb curl

    # Sphere: all three curled, cupping gesture
    if ci > 0.5 and cm_ > 0.5 and ct > 0.35 and abs(ci - ct) < 0.35:
        return "sphere"

    # Narrow cylinder (pen): index+middle curled, thumb flatter than fingers
    if ci > 0.30 and cm_ > 0.20 and ct < 0.65 and ci > ct:
        return "cylinder_narrow"

    # Wide cylinder (cup): index+middle curled, thumb moderately curled
    if ci > 0.45 and cm_ > 0.45 and 0.15 < ct < 0.75:
        return "cylinder_wide"

    # Box: all fingers relatively flat
    if ci < 0.35 and cm_ < 0.35 and ct < 0.35:
        return "box"

    # Ambiguous pinch → default to narrow cylinder (most common held object)
    if ci > 0.3 and cm_ > 0.2:
        return "cylinder_narrow"

    return "none"


# ── Dimension calculator ──────────────────────────────────────────────────────
def get_dimensions(shape, fi, fm, ft, box_cm=(0.0, 0.0)):
    """
    Combines YOLO bounding box (length/width) with flex sensor data (radius/thickness).
    fi/fm/ft: 1=flat, 0=curled
    box_cm: (width_cm, height_cm) of YOLO box, or (0,0) if unavailable
    Returns dict of dimensions in metres.
    """
    ci  = 1.0 - fi
    cm_ = 1.0 - fm
    ct  = 1.0 - ft
    avg = (ci + cm_) / 2.0
    bw, bh    = box_cm
    box_valid = (bw > 3.0 and bh > 3.0)

    if shape == "sphere":
        r = round(((bw + bh) / 4.0) / 100.0, 3) if box_valid else 0.025 + avg * 0.055
        return {"radius": max(0.020, min(r, 0.120))}

    elif shape == "cylinder_narrow":
        length = round(max(bw, bh) / 100.0, 3) if box_valid \
                 else 0.08 + (1.0 - ci) * 0.07 + (1.0 - cm_) * 0.07
        radius = 0.003 + ct * 0.008
        return {
            "radius": round(max(0.003, min(radius, 0.015)), 3),
            "height": round(max(0.06,  min(length, 0.32)),  3),
        }

    elif shape == "cylinder_wide":
        if box_valid:
            height = round(max(bw, bh) / 100.0, 3)
            radius = round(min(bw, bh) / 200.0, 3)
        else:
            height = 0.07 + avg * 0.08
            radius = 0.025 + ct * 0.04
        return {
            "radius": round(max(0.020, min(radius, 0.080)), 3),
            "height": round(max(0.05,  min(height, 0.30)),  3),
        }

    elif shape == "box":
        if box_valid:
            depth = round(max(bw, bh) / 100.0, 3)
            width = round(min(bw, bh) / 100.0, 3)
        else:
            width = 0.05 + ci * 0.08
            depth = 0.08 + cm_ * 0.08
        thick = 0.005 + ct * 0.015
        return {
            "width":  round(max(0.03, min(width, 0.20)), 3),
            "height": round(max(0.004, min(thick, 0.04)), 3),
            "depth":  round(max(0.04, min(depth, 0.35)), 3),
        }

    return {}