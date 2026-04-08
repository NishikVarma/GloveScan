import cv2
import numpy as np
import math

def _dist(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])
def _interp(a, b, t=0.5): return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
def _contour_pts(contour): return [tuple(p[0]) for p in contour]

def _closest_contour_idx(pts, target):
    best_i, best_d = 0, float("inf")
    for i, p in enumerate(pts):
        d = _dist(p, target)
        if d < best_d: best_d, best_i = d, i
    return best_i

def _arc_segment(pts, i_start, i_end):
    n = len(pts)
    fwd, bwd = [], []
    i = i_start
    while i != i_end:
        fwd.append(pts[i]); i = (i + 1) % n
    fwd.append(pts[i_end])
    i = i_start
    while i != i_end:
        bwd.append(pts[i]); i = (i - 1) % n
    bwd.append(pts[i_end])
    return fwd if len(fwd) <= len(bwd) else bwd

def _point_at_arc_fraction(arc, t):
    if len(arc) < 2: return arc[0] if arc else (0, 0)
    lengths = [0.0]
    for i in range(1, len(arc)): lengths.append(lengths[-1] + _dist(arc[i - 1], arc[i]))
    total = lengths[-1]
    if total < 1.0: return _interp(arc[0], arc[-1], t)
    target_len = t * total
    for i in range(1, len(lengths)):
        if lengths[i] >= target_len:
            seg_len = lengths[i] - lengths[i - 1]
            local_t = (target_len - lengths[i - 1]) / seg_len if seg_len > 0 else 0
            return _interp(arc[i - 1], arc[i], local_t)
    return arc[-1]

def _find_fingertips(contour, cx, cy, x, y, w, h):
    hull_pts = [tuple(p[0]) for p in cv2.convexHull(contour, returnPoints=True)]
    hand_mid_y = y + h * 0.65
    candidates = sorted([( _dist(pt, (cx, cy)), pt) for pt in hull_pts if pt[1] < hand_mid_y], reverse=True)
    min_sep, tips = max(15, int(w * 0.12)), []
    for _, pt in candidates:
        if all(_dist(pt, t) > min_sep for t in tips): tips.append(pt)
        if len(tips) == 5: break
    while len(tips) < 5: tips.append(tips[-1] if tips else (cx, y))
    return sorted(tips, key=lambda p: p[0])

def _find_mcp_joints(contour, tips, cx, cy, y, h):
    hull_idx = cv2.convexHull(contour, returnPoints=False)
    if hull_idx is None or len(hull_idx) < 3: return [_interp((cx, y + h), tip, 0.55) for tip in tips]
    try:
        defects = cv2.convexityDefects(contour, hull_idx)
    except cv2.error: return [_interp((cx, y + h), tip, 0.55) for tip in tips]
    if defects is None: return [_interp((cx, y + h), tip, 0.55) for tip in tips]
    valleys = sorted([tuple(contour[d[0][2]][0]) for d in defects if d[0][3] / 256.0 > 10 and contour[d[0][2]][0][1] < y + h * 0.65], key=lambda p: p[0])
    mcps = [_interp((cx, y + h), tip, 0.55) for tip in tips]
    n_v = len(valleys)
    if n_v >= 1: mcps[1] = _interp(valleys[0], tips[1], 0.25)
    if n_v >= 2: mcps[2] = _interp(_interp(valleys[0], valleys[1], 0.5), tips[2], 0.15)
    if n_v >= 3: mcps[3] = _interp(_interp(valleys[1], valleys[2], 0.5), tips[3], 0.15)
    if n_v >= 4: mcps[4] = _interp(valleys[3], tips[4], 0.25)
    return mcps

def extract_landmarks(contour, frame_w, frame_h):
    if contour is None or len(contour) < 20: return None
    x, y, w, h = cv2.boundingRect(contour)
    M = cv2.moments(contour)
    if M["m00"] == 0: return None
    cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
    wrist, tips = (cx, y + h), _find_fingertips(contour, cx, cy, x, y, w, h)
    mcps, pts = _find_mcp_joints(contour, tips, cx, cy, y, h), _contour_pts(contour)

    def finger_joints(mcp, tip):
        i_mcp, i_tip = _closest_contour_idx(pts, mcp), _closest_contour_idx(pts, tip)
        arc = _arc_segment(pts, i_mcp, i_tip)
        arc_total = sum(_dist(arc[i], arc[i+1]) for i in range(len(arc)-1)) if len(arc) > 1 else 0
        if arc_total < _dist(mcp, tip) * 0.5 or len(arc) < 3: return _interp(mcp, tip, 0.40), _interp(mcp, tip, 0.70)
        return _point_at_arc_fraction(arc, 0.40), _point_at_arc_fraction(arc, 0.70)

    lm = [None] * 21
    lm[0] = wrist
    for i in range(5):
        pip, dip = finger_joints(mcps[i], tips[i])
        idx = 1 + i * 4
        if i == 0: # Thumb
            lm[1], lm[2], lm[3], lm[4] = _interp(wrist, mcps[0], 0.55), mcps[0], pip, tips[0]
        else: # Fingers
            lm[idx], lm[idx+1], lm[idx+2], lm[idx+3] = mcps[i], pip, dip, tips[i]
    return [(p[0] / frame_w, p[1] / frame_h) for p in lm]

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]

def draw_landmarks(frame, lm_pts, cam_w, cam_h):
    if not lm_pts: return
    pts_px = [(int(p[0] * cam_w), int(p[1] * cam_h)) for p in lm_pts]
    for a, b in CONNECTIONS: cv2.line(frame, pts_px[a], pts_px[b], (180, 180, 220), 1)
    for i, p in enumerate(pts_px):
        is_tip = i in {4, 8, 12, 16, 20}
        cv2.circle(frame, p, 4 if is_tip else 2, (0, 255, 120) if is_tip else (80, 80, 220), -1)