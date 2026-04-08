"""
webcam.py — camera thread

Pipeline:
1. YOLO detects the glove → glove bbox (replaces color thresholding)
2. YOLO detects held object inside/around glove bbox
3. If object bbox exceeds glove bbox, expand search region dynamically
4. Sensor data refines dimensions
5. 2D overlay drawn on camera feed, 3D object in separate window
"""
import time
import math
import threading
import numpy as np
import cv2

try:
    from ultralytics import YOLO, YOLOWorld
    YOLO_OK = True
except ImportError:
    YOLO_OK = False
    print("[WARN] ultralytics not installed — object detection disabled")

from .config import (
    CAM_W, CAM_H, YOLO_INTERVAL, SHAPE_LOCK_SECS, LOCK_CONF_THRESH,
    HAND_BOX_PAD, YOLO_SHAPE_MAP, SHAPE_2D_COLOR, LABEL_DISPLAY,
    state_lock, sensor_state,
)
from .sensor import sensor_classify, get_dimensions


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

class Smoother:
    """EMA smoother for camera-derived px/cm scale."""
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.val = None

    def update(self, v):
        self.val = v if self.val is None else self.alpha * v + (1 - self.alpha) * self.val
        return self.val


class BBoxTracker:
    """
    Smooth + persist a bounding box across frames.
    When YOLO misses a frame the last known box is held for up to
    `hold_frames` frames before being discarded.
    """
    def __init__(self, alpha=0.25, hold_frames=8):
        self.alpha = alpha
        self.hold_frames = hold_frames
        self.box = None
        self._miss = 0

    def update(self, new_box):
        if new_box is None:
            self._miss += 1
            if self._miss > self.hold_frames:
                self.box = None
            return self.box
        self._miss = 0
        if self.box is None:
            self.box = new_box
        else:
            self.box = tuple(
                int(self.alpha * n + (1 - self.alpha) * o)
                for n, o in zip(new_box, self.box)
            )
        return self.box


class DimSmoother:
    """
    Smooths object physical dimensions (box_cm) across YOLO ticks.
    Uses a slow EMA (alpha=0.08) so rendered size changes gradually
    rather than jumping on every inference update.
    Resets when the detected shape class changes.
    """
    def __init__(self, alpha=0.08):
        self.alpha = alpha
        self.w = None # smoothed width cm
        self.h = None # smoothed height cm
        self._shape = None

    def update(self, shape, box_cm):
        w, h = box_cm
        if w <= 0 or h <= 0:
            return (self.w or 0.0, self.h or 0.0)
        # Reset on shape change
        if shape != self._shape:
            self.w = w
            self.h = h
            self._shape = shape
        else:
            self.w = self.alpha * w + (1 - self.alpha) * self.w
            self.h = self.alpha * h + (1 - self.alpha) * self.h
        return (self.w, self.h)


# ─────────────────────────────────────────────────────────────────────────────
# YOLO DETECTION LOGIC
# ─────────────────────────────────────────────────────────────────────────────

def _find_glove_bbox(results):
    """
    Find the glove/hand region from pose keypoints.

    Four tiers in priority order:
    1. Wrist + elbow both visible → shift bbox from wrist toward fingertips
    2. Wrist visible, elbow missing → use wrist + fixed upward bias (hand is above wrist)
    3. Elbow visible, wrist missing → extrapolate wrist from shoulder→elbow vector
    4. Nothing → return None (BBoxTracker holds last known)

    Thresholds are intentionally low (0.10) — a partial/occluded detection is
    better than no detection. BBoxTracker smoothing prevents jitter.

    Among all candidates, pick the one highest in the frame (smallest cy)
    since the active hand is almost always the raised one.
    """
    WRIST_IDX = [9, 10]
    ELBOW_IDX = [7, 8]
    SHOULDER_IDX = [5, 6]

    candidates = []

    for result in results:
        if result.keypoints is None:
            continue
        kps_xy = result.keypoints.xy
        kps_conf = result.keypoints.conf

        for person_idx in range(len(kps_xy)):
            kp = kps_xy[person_idx]
            conf = kps_conf[person_idx]

            for wrist_i, elbow_i, shoulder_i in zip(WRIST_IDX, ELBOW_IDX, SHOULDER_IDX):
                wc = float(conf[wrist_i])
                ec = float(conf[elbow_i])
                sc = float(conf[shoulder_i])

                wx = int(kp[wrist_i][0]); wy = int(kp[wrist_i][1])
                ex = int(kp[elbow_i][0]); ey = int(kp[elbow_i][1])
                sx = int(kp[shoulder_i][0]); sy = int(kp[shoulder_i][1])

                wrist_valid = wc >= 0.10 and not (wx == 0 and wy == 0)
                elbow_valid = ec >= 0.10 and not (ex == 0 and ey == 0)
                shoulder_valid = sc >= 0.10 and not (sx == 0 and sy == 0)

                if not wrist_valid and not elbow_valid:
                    continue

                # ── Tier 1: wrist + elbow both visible ────────────────────────
                if wrist_valid and elbow_valid:
                    forearm = math.hypot(wx - ex, wy - ey)
                    hand_r = min(150, max(60, int(forearm * 0.45)))
                    if forearm > 5:
                        dx = (wx - ex) / forearm
                        dy = (wy - ey) / forearm
                    else:
                        dx, dy = 0.0, -1.0
                    cx = int(wx + dx * hand_r)
                    cy = int(wy + dy * hand_r)
                    weight = wc + ec

                # ── Tier 2: wrist only — bias upward by hand_r ────────────────
                elif wrist_valid:
                    hand_r = 80 # fixed size — no forearm reference
                    cx = wx
                    cy = wy - hand_r # hands are above the wrist
                    weight = wc * 0.7

                # ── Tier 3: elbow only — extrapolate from shoulder→elbow ───────
                else:
                    if shoulder_valid:
                        upper = math.hypot(ex - sx, ey - sy)
                        hand_r = min(120, max(55, int(upper * 0.42)))
                        if upper > 5:
                            dx = (ex - sx) / upper
                            dy = (ey - sy) / upper
                        else:
                            dx, dy = 0.0, -1.0
                        est_wx = int(ex + dx * upper)
                        est_wy = int(ey + dy * upper)
                        cx = int(est_wx + dx * hand_r)
                        cy = int(est_wy + dy * hand_r)
                        weight = ec * 0.5
                    else:
                        continue # elbow only, no shoulder — not reliable enough

                # Clamp to frame
                cx = max(hand_r, min(CAM_W - hand_r, cx))
                cy = max(hand_r, min(CAM_H - hand_r, cy))
                candidates.append((weight, cx, cy, hand_r))

    if not candidates:
        return None

    # Highest in frame first (smallest cy), break ties by weight
    candidates.sort(key=lambda c: (c[2], -c[0]))
    weight, cx, cy, hand_r = candidates[0]

    return (
        max(0, cx - hand_r),
        max(0, cy - hand_r),
        min(CAM_W, cx + hand_r),
        min(CAM_H, cy + hand_r),
    )


def _map_label_to_shape(label):
    """
    Maps a detected label to a shape primitive.
    Handles both standard COCO labels and YOLO-World open-vocab labels.
    """
    NARROW_CYLINDER = {"pen", "pencil", "marker", "stylus", "chopstick",
                        "toothbrush", "knife", "fork", "spoon", "scissors"}
    WIDE_CYLINDER = {"bottle", "cup", "mug", "can", "glass",
                    "thermos", "flask", "wine glass", "bowl"}
    SPHERE = {"apple", "orange", "ball", "tennis ball", "golf ball",
                "baseball", "basketball", "orange fruit",
                "sports ball", "donut", "banana"}
    BOX = {"phone", "smartphone", "book", "wallet", "remote",
            "mouse", "tablet", "box", "card",
            "cell phone", "sandwich"}

    if label in NARROW_CYLINDER: return "cylinder_narrow"
    if label in WIDE_CYLINDER: return "cylinder_wide"
    if label in SPHERE: return "sphere"
    if label in BOX: return "box"
    return None


def _find_object_and_expand(results, obj_names, glove_box, frame_w, frame_h, px_per_cm):
    """
    Find the held object using three expanding search zones.
    If the object bbox extends beyond the glove bbox, the returned
    expanded_box grows to contain both — this is drawn on screen so
    the user sees the full hand+object region.

    Returns:
    shape, label, conf, box_cm, obj_box, expanded_box
    """
    if glove_box is None:
        zones = [(0, 0, frame_w, frame_h)]
        anchor = (0, 0, frame_w, frame_h)
    else:
        gx1, gy1, gx2, gy2 = glove_box
        gw = gx2 - gx1
        gh = gy2 - gy1
        gcx = (gx1 + gx2) // 2
        gcy = (gy1 + gy2) // 2
        anchor = glove_box

        z1 = (max(0, gx1 - HAND_BOX_PAD),
              max(0, gy1 - HAND_BOX_PAD),
              min(frame_w, gx2 + HAND_BOX_PAD),
              min(frame_h, gy2 + HAND_BOX_PAD))

        z2 = (max(0, gcx - int(gw * 1.25)),
              max(0, gcy - int(gh * 1.25)),
              min(frame_w, gcx + int(gw * 1.25)),
              min(frame_h, gcy + int(gh * 1.25)))

        z3 = (0, 0, frame_w, frame_h)
        zones = [z1, z2, z3]

    best_shape = "none"
    best_label = ""
    best_conf = 0.0
    best_box_cm = (0.0, 0.0)
    best_obj = None

    for zone_idx, (zx1, zy1, zx2, zy2) in enumerate(zones):
        if zone_idx == 2 and best_conf >= 0.25:
            break

        for box in (results.boxes or []):
            label = obj_names[int(box.cls[0])].lower()
            mapped = _map_label_to_shape(label)
            if not mapped:
                continue
            conf = float(box.conf[0])
            # YOLOWorld open-vocab scores run lower than standard YOLO
            # Thin objects (pen etc.) need an even lower threshold
            min_conf = 0.12 if mapped == "cylinder_narrow" else 0.20
            if conf < min_conf:
                continue

            bx1, by1, bx2, by2 = map(int, box.xyxy[0])
            bcx = (bx1 + bx2) // 2
            bcy = (by1 + by2) // 2

            if not (zx1 <= bcx <= zx2 and zy1 <= bcy <= zy2):
                continue

            if conf > best_conf:
                best_conf = conf
                best_shape = mapped
                best_label = label
                best_obj = (bx1, by1, bx2, by2)
                best_box_cm = (abs(bx2 - bx1) / px_per_cm,
                                abs(by2 - by1) / px_per_cm)

    # Expand glove box to encompass object if it sticks out
    expanded = anchor
    if best_obj is not None:
        ox1, oy1, ox2, oy2 = best_obj
        ax1, ay1, ax2, ay2 = anchor
        expanded = (
            max(0, min(ax1, ox1) - HAND_BOX_PAD),
            max(0, min(ay1, oy1) - HAND_BOX_PAD),
            min(frame_w, max(ax2, ox2) + HAND_BOX_PAD),
            min(frame_h, max(ay2, oy2) + HAND_BOX_PAD),
        )

    return best_shape, best_label, best_conf, best_box_cm, best_obj, expanded


# ─────────────────────────────────────────────────────────────────────────────
# BACKGROUND YOLO WORKER
# ─────────────────────────────────────────────────────────────────────────────

_yolo_result = {
    "glove_box": None,
    "expanded_box": None,
    "obj_box": None,
    "shape": "none",
    "label": "",
    "conf": 0.0,
    "box_cm": (0.0, 0.0),
}
_yolo_lock = threading.Lock()


def _yolo_worker(pose_model, obj_model, frame_copy, glove_box, px_per_cm):
    h, w = frame_copy.shape[:2]

    # Pose model — hand location only
    pose_results = pose_model(frame_copy, verbose=False)
    raw_glove = _find_glove_bbox(pose_results)

    # Object model — what is being held
    obj_results = obj_model(frame_copy, verbose=False)
    shape, label, conf, box_cm, obj_box, expanded = _find_object_and_expand(
        obj_results[0], obj_model.names, glove_box or raw_glove, w, h, px_per_cm) # .names = set_classes dict

    with _yolo_lock:
        _yolo_result["glove_box"] = raw_glove
        _yolo_result["expanded_box"] = expanded
        _yolo_result["obj_box"] = obj_box
        _yolo_result["shape"] = shape
        _yolo_result["label"] = label
        _yolo_result["conf"] = conf
        _yolo_result["box_cm"] = box_cm


# ─────────────────────────────────────────────────────────────────────────────
# 2D OVERLAY (no skeleton — position anchored to YOLO boxes)
# ─────────────────────────────────────────────────────────────────────────────

def _draw_2d_overlay(frame, overlay_buf, shape, dims, glove_box, obj_box, px_per_cm):
    if shape == "none" or glove_box is None:
        return frame

    if obj_box is not None:
        ox1, oy1, ox2, oy2 = obj_box
        cx = (ox1 + ox2) // 2
        cy = (oy1 + oy2) // 2
        span_px = max(40, max(ox2 - ox1, oy2 - oy1))
    else:
        gx1, gy1, gx2, gy2 = glove_box
        cx = (gx1 + gx2) // 2
        cy = (gy1 + gy2) // 2
        span_px = max(40, max(gx2 - gx1, gy2 - gy1) // 2)

    with state_lock:
        sensor_state["grip_span_px"] = span_px

    color = SHAPE_2D_COLOR[shape]
    np.copyto(overlay_buf, frame)

    if shape == "sphere":
        r = max(15, int(dims.get("radius", 0.04) * 100 * px_per_cm))
        cv2.circle(overlay_buf, (cx, cy), r, color, -1)
        frame = cv2.addWeighted(overlay_buf, 0.38, frame, 0.62, 0)
        cv2.circle(frame, (cx, cy), r, color, 2)

    elif shape in ("cylinder_narrow", "cylinder_wide"):
        rh = max(20, int(dims.get("height", 0.15) * 100 * px_per_cm / 2))
        if shape == "cylinder_narrow":
            rw = max(5, int(dims.get("radius", 0.007) * 100 * px_per_cm * 1.4))
        else:
            rw = max(8, int(dims.get("radius", 0.035) * 100 * px_per_cm * 2.0))
        rh = min(rh, int(span_px * 2.0))
        cv2.ellipse(overlay_buf, (cx, cy), (rw, rh), 0, 0, 360, color, -1)
        frame = cv2.addWeighted(overlay_buf, 0.38, frame, 0.62, 0)
        cv2.ellipse(frame, (cx, cy), (rw, rh), 0, 0, 360, color, 2)

    elif shape == "box":
        bw = max(20, int(dims.get("width", 0.07) * 100 * px_per_cm / 2))
        bh = max(10, int(dims.get("depth", 0.12) * 100 * px_per_cm / 2))
        cv2.rectangle(overlay_buf,
                        (cx - bw, cy - bh), (cx + bw, cy + bh), color, -1)
        frame = cv2.addWeighted(overlay_buf, 0.38, frame, 0.62, 0)
        cv2.rectangle(frame,
                        (cx - bw, cy - bh), (cx + bw, cy + bh), color, 2)

    return frame


# ─────────────────────────────────────────────────────────────────────────────
# MAIN WEBCAM LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_webcam(no_cam=False):
    if no_cam:
        print("[CAM] Webcam disabled.")
        return

    pose_model = None
    obj_model = None
    if YOLO_OK:
        try:
            import torch
            device = 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
        print("[YOLO] Loading yolov8n-pose.pt (hand location) ...")
        pose_model = YOLO("yolov8n-pose.pt")
        pose_model.to(device)
        print("[YOLO] Loading yolov8s-worldv2.pt (open-vocab object detection) ...")
        obj_model = YOLOWorld("yolov8s-worldv2.pt")
        obj_model.set_classes([
            # Narrow cylinders
            "pen", "pencil", "marker", "stylus", "chopstick",
            "toothbrush", "knife", "fork", "spoon",
            # Wide cylinders
            "bottle", "cup", "mug", "can", "glass", "thermos", "flask",
            # Spheres
            "apple", "orange", "ball", "tennis ball", "golf ball",
            "baseball", "basketball", "orange fruit",
            # Boxes / flat
            "phone", "smartphone", "book", "wallet", "remote",
            "mouse", "tablet", "box", "card",
        ])
        obj_model.to(device)
        print(f"[YOLO] Both models ready on {'GPU' if device == 0 else 'CPU'}.")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    if not cap.isOpened():
        print("[CAM] Could not open webcam.")
        return

    glove_tracker = BBoxTracker(alpha=0.25, hold_frames=8)
    obj_tracker = BBoxTracker(alpha=0.20, hold_frames=5)
    px_smooth = Smoother(alpha=0.05)
    dim_smoother = DimSmoother(alpha=0.08)
    overlay_buf = None
    last_yolo_time = 0.0
    yolo_thread = None
    px_per_cm = 30.0

    print("[CAM] Running. Q = quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        now = time.time()

        if overlay_buf is None:
            overlay_buf = np.empty_like(frame)

        # ── Sensor state ──────────────────────────────────────────────────────
        with state_lock:
            fi = sensor_state["flex_index"]
            fm = sensor_state["flex_middle"]
            ft = sensor_state["flex_thumb"]
            touch = list(sensor_state["touch"])

        # ── Fire YOLO background thread ───────────────────────────────────────
        current_glove = glove_tracker.box
        if pose_model and obj_model and (now - last_yolo_time) >= YOLO_INTERVAL:
            if yolo_thread is None or not yolo_thread.is_alive():
                last_yolo_time = now
                yolo_thread = threading.Thread(
                    target=_yolo_worker,
                    args=(pose_model, obj_model, frame.copy(), current_glove, px_per_cm),
                    daemon=True)
                yolo_thread.start()

        # ── Read latest YOLO results (non-blocking) ───────────────────────────
        with _yolo_lock:
            raw_glove = _yolo_result["glove_box"]
            expanded_box = _yolo_result["expanded_box"]
            obj_box_raw = _yolo_result["obj_box"]
            best_shape = _yolo_result["shape"]
            best_label = _yolo_result["label"]
            best_conf = _yolo_result["conf"]
            best_box_cm = _yolo_result["box_cm"]

        # ── Smooth bboxes ─────────────────────────────────────────────────────
        glove_box = glove_tracker.update(raw_glove)
        obj_box = obj_tracker.update(obj_box_raw)

        # px/cm from expanded box width (~8cm typical hand width)
        scale_box = expanded_box or glove_box
        if scale_box is not None:
            bw_px = scale_box[2] - scale_box[0]
            if bw_px > 30:
                px_per_cm = px_smooth.update(bw_px / 8.0)

        # Smooth the object dimensions — prevents size flickering between YOLO ticks
        smooth_box_cm = dim_smoother.update(best_shape, best_box_cm)

        with state_lock:
            sensor_state["px_per_cm"] = px_per_cm
            sensor_state["yolo_shape"] = best_shape
            sensor_state["yolo_label"] = best_label
            sensor_state["yolo_conf"] = best_conf
            sensor_state["yolo_box_cm"] = smooth_box_cm
            if best_shape != "none" and best_conf >= LOCK_CONF_THRESH:
                sensor_state["locked_shape"] = best_shape
                sensor_state["locked_label"] = best_label
                sensor_state["lock_until"] = now + SHAPE_LOCK_SECS

        # ── Shape lock expiry ─────────────────────────────────────────────────
        with state_lock:
            if now > sensor_state["lock_until"]:
                sensor_state["locked_shape"] = "none"
                sensor_state["locked_label"] = ""
            locked_shape = sensor_state["locked_shape"]
            locked_label = sensor_state["locked_label"]
            box_cm = sensor_state["yolo_box_cm"]

        # ── Shape + dims ──────────────────────────────────────────────────────
        shape = locked_shape if locked_shape != "none" \
                else sensor_classify(fi, fm, ft, touch)
        dims = get_dimensions(shape, fi, fm, ft, box_cm)

        # ── Draw glove bbox ───────────────────────────────────────────────────
        if glove_box:
            gx1, gy1, gx2, gy2 = glove_box
            cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (0, 200, 255), 2)
            cv2.putText(frame, "glove",
                        (gx1, gy1 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 200, 255), 1)
        else:
            cv2.putText(frame, "No glove detected",
                        (12, CAM_H - 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 80, 255), 1)

        # ── Draw object bbox ──────────────────────────────────────────────────
        if obj_box:
            ox1, oy1, ox2, oy2 = obj_box
            obj_color = SHAPE_2D_COLOR.get(shape, (160, 160, 160))
            cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), obj_color, 2)
            cv2.putText(frame, f"{best_label} {best_conf:.0%}",
                        (ox1, oy1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, obj_color, 1)

        # ── Draw expanded box when object exceeds glove bbox ─────────────────
        if expanded_box and glove_box and expanded_box != glove_box:
            ex1, ey1, ex2, ey2 = expanded_box
            cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), (60, 180, 180), 1)

        # ── 2D shape overlay ──────────────────────────────────────────────────
        frame = _draw_2d_overlay(
            frame, overlay_buf, shape, dims, glove_box, obj_box, px_per_cm)

        # ── HUD ───────────────────────────────────────────────────────────────
        def outlined_text(img, text, pos, scale, color, thickness=1):
            """Draw text with a black outline so it reads on any background."""
            x, y = pos
            cv2.putText(img, text, (x-1, y-1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thickness+2)
            cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)

        src = f"YOLO:{locked_label}" if locked_shape != "none" else "sensors"
        outlined_text(frame,
                        f"Object: {LABEL_DISPLAY[shape]} [{src}]",
                        (12, 28), 0.75, (30, 30, 30), 2)
        outlined_text(frame,
                        f"I:{fi:.2f} M:{fm:.2f} T:{ft:.2f} {px_per_cm:.1f}px/cm",
                        (12, 56), 0.50, (40, 40, 40), 1)
        if dims:
            outlined_text(frame,
                            " ".join(f"{k}:{v*100:.1f}cm" for k, v in dims.items()),
                            (12, 80), 0.50, (20, 100, 180), 1)

        cv2.imshow("Glove — Camera View", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()