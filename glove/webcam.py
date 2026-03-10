"""
webcam.py — camera thread: glove color detection + geometry landmarks + YOLO
"""
import time, math
import numpy as np
import cv2

try:
    import mediapipe as mp
    MEDIAPIPE_OK = True
except ImportError:
    MEDIAPIPE_OK = False

try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False
    print("[WARN] ultralytics not installed")

from .config import (
    CAM_W, CAM_H, YOLO_INTERVAL, SHAPE_LOCK_SECS, LOCK_CONF_THRESH,
    HAND_LENGTH_CM, HAND_BOX_PAD,
    YOLO_SHAPE_MAP, SHAPE_2D_COLOR, LABEL_DISPLAY,
    state_lock, sensor_state,
)
from .sensor         import sensor_classify, get_dimensions
from .glove_geometry import extract_landmarks, draw_landmarks


# ─────────────────────────────────────────────────────────────────────────────
# GLOVE DETECTOR
# ─────────────────────────────────────────────────────────────────────────────
class GloveDetector:
    """
    Detects a dark glove by:
      1. Masking out skin-tone pixels (removes face, arms, neck)
      2. Applying V-channel threshold (dark = glove candidate)
      3. Among remaining blobs, picking the one closest to where the
         glove was last seen (or frame centre on first detection)

    Keys: C=calibrate  R=reset  D=debug  [/]=threshold
    """
    # Calibration ROI — centre 40% of frame
    CAL_X = int(CAM_W * 0.30);  CAL_W = int(CAM_W * 0.40)
    CAL_Y = int(CAM_H * 0.30);  CAL_H = int(CAM_H * 0.40)

    MIN_AREA     = 4000    # px² minimum blob
    MAX_AREA     = int(CAM_W * CAM_H * 0.20)  # ignore blobs > 20% of frame (body/hair)

    # Skin tone range in HSV (covers most skin tones under indoor lighting)
    SKIN_LOWER = np.array([0,  20,  60], dtype=np.uint8)
    SKIN_UPPER = np.array([25, 180, 255], dtype=np.uint8)

    def __init__(self):
        self.calibrated  = False
        self.v_min       = 0
        self.v_max       = 80
        self.debug       = False
        # Start at calibration ROI centre — not frame centre which is often the face
        self._last_cx    = self.CAL_X + self.CAL_W // 2
        self._last_cy    = self.CAL_Y + self.CAL_H // 2
        self._last_area  = 0     # area of last accepted blob (for hysteresis)

    def calibrate(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        roi = hsv[self.CAL_Y : self.CAL_Y + self.CAL_H,
                  self.CAL_X : self.CAL_X + self.CAL_W, 2].flatten()
        p2  = int(np.percentile(roi,  2))
        p90 = int(np.percentile(roi, 90))

        self.v_min = max(0,   p2  -  5)
        # Hard cap: black glove should never exceed V=140 even under bright light
        # If calibration sampled too much background the percentile shoots up —
        # clamp it so we don't accidentally threshold half the scene.
        self.v_max = min(140, p90 + 15)

        self.calibrated = True
        print(f"[GLOVE] Calibrated — V: {self.v_min}–{self.v_max}")
        if self.v_max > 110:
            print("[GLOVE] WARNING: V_MAX is high — background may have been in the box.")
            print("[GLOVE] Try recalibrating with ONLY the glove filling the yellow box.")
            print("[GLOVE] Press [ to lower threshold if too much background is detected.")
        print("[GLOVE] Press D to open debug mask, ] / [ to adjust threshold")

    def _skin_mask(self, hsv):
        """Returns a mask where skin pixels = 255."""
        # Primary skin range
        m1 = cv2.inRange(hsv, self.SKIN_LOWER, self.SKIN_UPPER)
        # Wrap-around for red/orange hues (hue > 170)
        m2 = cv2.inRange(hsv,
                         np.array([170, 20,  60], dtype=np.uint8),
                         np.array([179, 180, 255], dtype=np.uint8))
        skin = cv2.bitwise_or(m1, m2)
        # Dilate skin mask generously to remove skin-adjacent shadows
        k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        return cv2.dilate(skin, k, iterations=2)

    def detect(self, frame):
        """
        Returns (bbox, contour) or (None, None).
        bbox = (x1, y1, x2, y2) with padding.
        """
        if not self.calibrated:
            return None, None

        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Step 1: dark-value mask
        v     = hsv[:, :, 2]
        dark  = cv2.inRange(v, self.v_min, self.v_max)

        # Step 2: remove skin pixels — recompute skin mask every 8 frames
        if not hasattr(self, '_skin_cache'):
            self._skin_cache = None
            self._skin_frame = 0
        self._skin_frame += 1
        if self._skin_cache is None or self._skin_frame % 8 == 0:
            self._skin_cache = self._skin_mask(hsv)
        mask  = cv2.bitwise_and(dark, cv2.bitwise_not(self._skin_cache))

        # Step 3: morphology — close finger gaps, remove small noise
        k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=1)

        if self.debug:
            # Show three panels: dark mask | skin mask | final mask
            panel_dark  = cv2.cvtColor(dark,               cv2.COLOR_GRAY2BGR)
            panel_skin  = cv2.cvtColor(self._skin_cache,   cv2.COLOR_GRAY2BGR)
            panel_final = cv2.cvtColor(mask,               cv2.COLOR_GRAY2BGR)
            # colour-code panels
            panel_skin[:,:,0]  = 0; panel_skin[:,:,1]  = 0   # skin = red
            panel_dark[:,:,1]  = 0; panel_dark[:,:,2]  = 0   # dark = blue
            panel_final[:,:,0] = 0; panel_final[:,:,2] = 0   # final = green
            debug_frame = np.hstack([panel_dark, panel_skin, panel_final])
            debug_frame = cv2.resize(debug_frame, (CAM_W, CAM_H // 3))
            cv2.putText(debug_frame,
                        f"DARK(blue)  SKIN(red)  RESULT(green)   V:{self.v_min}-{self.v_max}  [/] adjust",
                        (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
            cv2.imshow("Glove Mask", debug_frame)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None

        # Filter by area
        valid = [c for c in contours
                 if self.MIN_AREA < cv2.contourArea(c) < self.MAX_AREA]
        if not valid:
            return None, None

        def centroid(c):
            M = cv2.moments(c)
            if M["m00"] == 0:
                return None
            return int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])

        # Score each blob: prefer proximity to last position AND larger area.
        # Hysteresis: once we have a tracked blob, strongly prefer it unless
        # another blob is much closer AND larger.
        best = None
        best_score = float("inf")
        for c in valid:
            ct = centroid(c)
            if ct is None:
                continue
            area = cv2.contourArea(c)
            dist = math.hypot(ct[0] - self._last_cx, ct[1] - self._last_cy)
            # Normalise dist by frame diagonal, penalise small blobs
            norm_dist  = dist / math.hypot(CAM_W, CAM_H)
            size_bonus = 1.0 - min(area / self.MAX_AREA, 0.8)  # bigger = lower score
            score = norm_dist * 0.7 + size_bonus * 0.3
            # Hysteresis: add penalty for switching away from current blob
            if self._last_area > 0 and area < self._last_area * 0.4:
                score += 0.3   # penalise blobs much smaller than current
            if score < best_score:
                best_score = score
                best = c

        if best is None:
            return None, None

        ct = centroid(best)
        self._last_cx, self._last_cy = ct
        self._last_area = cv2.contourArea(best)

        x, y, w, h = cv2.boundingRect(best)
        bbox = (max(0,     x - HAND_BOX_PAD),
                max(0,     y - HAND_BOX_PAD),
                min(CAM_W, x + w + HAND_BOX_PAD),
                min(CAM_H, y + h + HAND_BOX_PAD))
        return bbox, best

    def draw_calibration_ui(self, frame):
        x1, y1 = self.CAL_X, self.CAL_Y
        x2, y2 = x1 + self.CAL_W, y1 + self.CAL_H
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(frame, "Hold glove inside box, press C",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
class Smoother:
    def __init__(self, alpha=0.12):
        self.alpha = alpha; self.val = None
    def update(self, v):
        self.val = v if self.val is None else self.alpha*v + (1-self.alpha)*self.val
        return self.val


def _box_overlaps(bx1, by1, bx2, by2, hx1, hy1, hx2, hy2, min_iou=0.15):
    ix1 = max(bx1, hx1); iy1 = max(by1, hy1)
    ix2 = min(bx2, hx2); iy2 = min(by2, hy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    return ((ix2-ix1)*(iy2-iy1)) / max((bx2-bx1)*(by2-by1), 1) >= min_iou


def _draw_2d_overlay(frame, shape, dims, lm_pts, px_per_cm):
    if shape == "none" or lm_pts is None:
        return frame
    fh, fw = frame.shape[:2]
    color  = SHAPE_2D_COLOR[shape]

    def lpx(i):
        return (int(lm_pts[i][0] * fw), int(lm_pts[i][1] * fh))

    p_idx   = lpx(8);  p_thb   = lpx(4)
    p_mcp   = lpx(5);  p_wrist = lpx(0);  p_mid = lpx(12)

    if shape == "cylinder_narrow":
        cx = (p_mcp[0]+p_idx[0])//2;   cy = (p_mcp[1]+p_idx[1])//2
        dx = p_idx[0]-p_mcp[0];         dy = p_idx[1]-p_mcp[1]
    elif shape == "cylinder_wide":
        cx = (p_wrist[0]+p_mid[0])//2; cy = (p_wrist[1]+p_mid[1])//2
        dx = p_mid[0]-p_wrist[0];       dy = p_mid[1]-p_wrist[1]
    else:
        cx = (p_idx[0]+p_thb[0])//2;   cy = (p_idx[1]+p_thb[1])//2
        dx = p_idx[0]-p_thb[0];         dy = p_idx[1]-p_thb[1]

    angle_deg = math.degrees(math.atan2(dy, dx))
    span_px   = max(40, int(math.hypot(
        (lm_pts[8][0]-lm_pts[4][0])*fw,
        (lm_pts[8][1]-lm_pts[4][1])*fh)))

    with state_lock:
        sensor_state["grip_angle_deg"] = angle_deg
        sensor_state["grip_span_px"]   = span_px

    overlay = frame.copy()

    if shape == "sphere":
        r = max(15, int(dims.get("radius", 0.04)*100*px_per_cm))
        cv2.circle(overlay, (cx,cy), r, color, -1)
    elif shape in ("cylinder_narrow","cylinder_wide"):
        rh = max(20, int(dims.get("height",0.15)*100*px_per_cm/2))
        if shape == "cylinder_narrow":
            rw = max(5,  int(dims.get("radius",0.007)*100*px_per_cm*1.4))
            rh = min(rh, int(fw*0.35))
        else:
            rw = max(8,  int(dims.get("radius",0.035)*100*px_per_cm*2.0))
            rh = min(rh, int(span_px*2.0))
        cv2.ellipse(overlay, (cx,cy), (rw,rh), angle_deg+90, 0, 360, color, -1)
    elif shape == "box":
        bw = max(20, int(dims.get("width", 0.07)*100*px_per_cm/2))
        bh = max(10, int(dims.get("depth", 0.12)*100*px_per_cm/2))
        pts = np.array([[-bw,-bh],[bw,-bh],[bw,bh],[-bw,bh]], dtype=np.float32)
        rad = math.radians(angle_deg)
        rot = np.array([[math.cos(rad),-math.sin(rad)],
                         [math.sin(rad), math.cos(rad)]])
        rotated = (pts@rot.T).astype(np.int32)+np.array([cx,cy])
        cv2.fillPoly(overlay, [rotated], color)

    frame = cv2.addWeighted(overlay, 0.38, frame, 0.62, 0)

    if shape == "sphere":
        cv2.circle(frame, (cx,cy), r, color, 2)
    elif shape in ("cylinder_narrow","cylinder_wide"):
        cv2.ellipse(frame, (cx,cy), (rw,rh), angle_deg+90, 0, 360, color, 2)
    elif shape == "box":
        cv2.polylines(frame, [rotated], True, color, 2)

    cv2.circle(frame, p_idx, 5, (255,220,80), -1)
    cv2.circle(frame, p_thb, 5, (255,160,80), -1)
    return frame


# ─────────────────────────────────────────────────────────────────────────────
# MAIN WEBCAM LOOP
# ─────────────────────────────────────────────────────────────────────────────
def run_webcam(no_cam=False):
    if no_cam:
        print("[CAM] Webcam disabled."); return

    yolo_model  = None
    YOLO_DEVICE = "cpu"
    if YOLO_OK:
        print("[YOLO] Loading yolov8s.pt ...")
        yolo_model = YOLO("yolov8s.pt")
        try:
            import torch
            YOLO_DEVICE = 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            pass
        print(f"[YOLO] Ready on {'GPU' if YOLO_DEVICE==0 else 'CPU'}.")

    hands    = None
    mp_hands = None
    if MEDIAPIPE_OK:
        mp_hands = mp.solutions.hands
        hands    = mp_hands.Hands(max_num_hands=1,
                                   min_detection_confidence=0.6,
                                   min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    if not cap.isOpened():
        print("[CAM] Could not open webcam."); return

    glove          = GloveDetector()
    s_fi           = Smoother(0.15)
    s_fm           = Smoother(0.15)
    s_ft           = Smoother(0.15)
    px_smooth      = Smoother(0.05)
    last_yolo_time = 0.0

    print("[CAM] Running.")
    print("  C     = calibrate glove (hold in yellow box)")
    print("  R     = reset  |  D = debug mask  |  ] / [ = threshold  |  Q = quit")

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        now   = time.time()

        with state_lock:
            fi_raw = sensor_state["flex_index"]
            fm_raw = sensor_state["flex_middle"]
            ft_raw = sensor_state["flex_thumb"]
            touch  = list(sensor_state["touch"])

        fi = s_fi.update(fi_raw)
        fm = s_fm.update(fm_raw)
        ft = s_ft.update(ft_raw)

        # ── Step 1: Glove detection ───────────────────────────────────────
        if not glove.calibrated:
            glove.draw_calibration_ui(frame)
            hand_bbox = None
            contour   = None
        else:
            hand_bbox, contour = glove.detect(frame)
            if hand_bbox:
                hx1,hy1,hx2,hy2 = hand_bbox
                cv2.rectangle(frame, (hx1,hy1), (hx2,hy2), (0,200,255), 2)
                cv2.putText(frame, "glove", (hx1, hy1-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,255), 1)
            else:
                cv2.putText(frame,
                            f"Glove lost — V_MAX={glove.v_max}  press ] to raise",
                            (12, CAM_H-40), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0,80,255), 1)

        # ── Step 2: Landmark extraction from contour ──────────────────────
        lm_pts    = None
        px_per_cm = 30.0
        lm_source = "none"

        if contour is not None:
            lm_pts = extract_landmarks(contour, CAM_W, CAM_H)
            if lm_pts is not None:
                lm_source = "contour"
                draw_landmarks(frame, lm_pts, CAM_W, CAM_H)

        # ── Step 3: MediaPipe fallback (bare skin only) ───────────────────
        if lm_pts is None and hands is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)
            if res.multi_hand_landmarks:
                for hl in res.multi_hand_landmarks:
                    lm_pts    = [(lm.x, lm.y) for lm in hl.landmark]
                    lm_source = "mediapipe"
                    for conn in mp_hands.HAND_CONNECTIONS:
                        a, b = conn
                        ax=int(lm_pts[a][0]*CAM_W); ay=int(lm_pts[a][1]*CAM_H)
                        bx=int(lm_pts[b][0]*CAM_W); by=int(lm_pts[b][1]*CAM_H)
                        cv2.line(frame,(ax,ay),(bx,by),(180,180,220),1)
                    for lm in lm_pts:
                        cv2.circle(frame,
                                   (int(lm[0]*CAM_W),int(lm[1]*CAM_H)),
                                   3,(80,80,220),-1)

        # ── px/cm calibration ─────────────────────────────────────────────
        if lm_pts is not None:
            wrist=lm_pts[0]; tip=lm_pts[12]
            hpx = math.hypot(
                (tip[0]-wrist[0])*CAM_W,
                (tip[1]-wrist[1])*CAM_H)
            if hpx > 30:
                px_per_cm = px_smooth.update(hpx / HAND_LENGTH_CM)
            for i, li in enumerate([4,8,12,16]):
                if i < len(touch) and touch[i]:
                    cv2.circle(frame,
                               (int(lm_pts[li][0]*CAM_W),
                                int(lm_pts[li][1]*CAM_H)),
                               10,(0,255,120),-1)

        with state_lock:
            sensor_state["px_per_cm"] = px_per_cm

        # ── Step 4: YOLO full frame, filter by hand overlap ───────────────
        if yolo_model and (now - last_yolo_time) >= YOLO_INTERVAL:
            last_yolo_time = now
            results     = yolo_model(frame, verbose=False, device=YOLO_DEVICE)[0]
            best_shape  = "none"; best_label = ""; best_conf = 0.0
            best_box_cm = (0.0, 0.0)

            if results.boxes is not None:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    conf   = float(box.conf[0])
                    label  = yolo_model.names[cls_id].lower()
                    mapped = YOLO_SHAPE_MAP.get(label)
                    if not mapped or conf < 0.25:
                        continue
                    bx1=int(box.xyxy[0][0]); by1=int(box.xyxy[0][1])
                    bx2=int(box.xyxy[0][2]); by2=int(box.xyxy[0][3])
                    if hand_bbox:
                        if not _box_overlaps(bx1,by1,bx2,by2,*hand_bbox):
                            continue
                    bc = SHAPE_2D_COLOR.get(mapped,(160,160,160))
                    cv2.rectangle(frame,(bx1,by1),(bx2,by2),bc,2)
                    cv2.putText(frame,f"{label} {conf:.0%}",
                                (bx1,by1-8),cv2.FONT_HERSHEY_SIMPLEX,0.55,bc,1)
                    if conf > best_conf:
                        best_shape=mapped; best_label=label; best_conf=conf
                        best_box_cm=(abs(bx2-bx1)/px_per_cm,
                                     abs(by2-by1)/px_per_cm)

            with state_lock:
                sensor_state["yolo_shape"]  = best_shape
                sensor_state["yolo_label"]  = best_label
                sensor_state["yolo_conf"]   = best_conf
                sensor_state["yolo_box_cm"] = best_box_cm
                lu = sensor_state["lock_until"]
                if best_shape != "none" and best_conf >= LOCK_CONF_THRESH:
                    sensor_state["locked_shape"] = best_shape
                    sensor_state["locked_label"] = best_label
                    sensor_state["lock_until"]   = now + SHAPE_LOCK_SECS
                elif now > lu:
                    sensor_state["locked_shape"] = "none"
                    sensor_state["locked_label"] = ""

        # ── Step 5: Shape + overlay ───────────────────────────────────────
        with state_lock:
            locked_shape = sensor_state["locked_shape"]
            locked_label = sensor_state["locked_label"]
            box_cm       = sensor_state["yolo_box_cm"]

        shape = locked_shape if locked_shape != "none" \
                else sensor_classify(fi, fm, ft, touch)
        dims  = get_dimensions(shape, fi, fm, ft, box_cm)
        frame = _draw_2d_overlay(frame, shape, dims, lm_pts, px_per_cm)

        # ── HUD ───────────────────────────────────────────────────────────
        src = f"YOLO:{locked_label}" if locked_shape != "none" else "sensors"
        cv2.putText(frame, f"Object: {LABEL_DISPLAY[shape]}  [{src}]",
                    (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)
        cv2.putText(frame,
                    f"I:{fi_raw:.2f}  M:{fm_raw:.2f}  T:{ft_raw:.2f}  "
                    f"{px_per_cm:.1f}px/cm  lm:{lm_source}",
                    (12,56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200,200,200), 1)
        if dims:
            cv2.putText(frame,
                        "  ".join(f"{k}:{v*100:.1f}cm" for k,v in dims.items()),
                        (12,80), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140,200,255), 1)

        status = (f"Glove: OK  V={glove.v_min}-{glove.v_max}  "
                  f"D=debug  R=reset  [/]=threshold"
                  if glove.calibrated else
                  "Glove: NOT calibrated — press C")
        cv2.putText(frame, status, (12, CAM_H-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (80,220,120) if glove.calibrated else (80,80,220), 1)

        cv2.imshow("Glove — Camera View", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in (ord('c'), ord('C')):
            glove.calibrate(frame)
        elif key in (ord('r'), ord('R')):
            glove.calibrated = False
            if glove.debug:
                cv2.destroyWindow("Glove Mask")
                glove.debug = False
            print("[GLOVE] Reset.")
        elif key in (ord('d'), ord('D')):
            glove.debug = not glove.debug
            if not glove.debug:
                cv2.destroyWindow("Glove Mask")
        elif key == ord(']'):
            glove.v_max = min(255, glove.v_max + 5)
            print(f"[GLOVE] V_MAX → {glove.v_max}")
        elif key == ord('['):
            glove.v_max = max(glove.v_min + 5, glove.v_max - 5)
            print(f"[GLOVE] V_MAX → {glove.v_max}")

    cap.release()
    cv2.destroyAllWindows()