"""
glove_geometry.py — extracts finger positions directly from the glove contour.

Since MediaPipe fails on dark gloves (no skin tone cues), we find fingertips
by analysing the convex hull defects of the glove silhouette.

Returns a lm_pts-compatible list of (x_norm, y_norm) tuples so the rest of
the pipeline (2D overlay, px/cm calibration) works unchanged.

Landmark indices we reconstruct (subset of MediaPipe's 21):
  0  = wrist (centroid bottom)
  4  = thumb tip
  5  = index MCP
  8  = index tip
  12 = middle tip
  16 = ring tip
  20 = pinky tip
All others are interpolated / estimated so downstream code never gets None.
"""

import cv2
import numpy as np
import math


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _angle(pt, centre):
    """Angle in degrees from centre to pt, measured from +X axis."""
    return math.degrees(math.atan2(pt[1] - centre[1], pt[0] - centre[0]))


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _interp(a, b, t=0.5):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────
def extract_landmarks(contour, frame_w, frame_h):
    """
    Given a glove contour, returns a 21-element list of (x_norm, y_norm)
    compatible with MediaPipe lm_pts, or None if extraction fails.

    contour: numpy array from cv2.findContours (largest glove blob)
    """
    if contour is None or len(contour) < 10:
        return None

    # Bounding rect and centroid
    x, y, w, h = cv2.boundingRect(contour)
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    # ── Convex hull + defects to find fingertips ──────────────────────────
    hull_idx = cv2.convexHull(contour, returnPoints=False)
    if hull_idx is None or len(hull_idx) < 3:
        return None

    try:
        defects = cv2.convexityDefects(contour, hull_idx)
    except cv2.error:
        return None

    hull_pts = cv2.convexHull(contour, returnPoints=True)
    hull_pts = [tuple(p[0]) for p in hull_pts]

    # ── Find fingertips as local maxima on the convex hull ────────────────
    # Fingertips are hull points that are far from the centroid AND
    # located in the upper half of the bounding box
    hand_top    = y
    hand_bottom = y + h
    hand_mid_y  = y + h * 0.65   # fingers are above this line

    # Candidates: hull points above midline, sorted by distance from centroid
    candidates = []
    for pt in hull_pts:
        if pt[1] < hand_mid_y:
            d = _dist(pt, (cx, cy))
            candidates.append((d, pt))
    candidates.sort(reverse=True)

    # Cluster nearby candidates — fingertips are spaced apart
    def cluster(pts, min_dist=20):
        out = []
        for _, pt in pts:
            if all(_dist(pt, o) > min_dist for o in out):
                out.append(pt)
        return out

    tips = cluster(candidates, min_dist=int(w * 0.12))

    # Sort fingertips left-to-right (thumb left for right hand)
    tips = sorted(tips[:5], key=lambda p: p[0])

    # Pad to 5 if fewer found
    while len(tips) < 5:
        tips.append(tips[-1] if tips else (cx, hand_top))

    # ── Assign tips to fingers (left→right: thumb, index, middle, ring, pinky)
    thumb_tip  = tips[0]
    index_tip  = tips[1] if len(tips) > 1 else tips[0]
    middle_tip = tips[2] if len(tips) > 2 else tips[1]
    ring_tip   = tips[3] if len(tips) > 3 else tips[2]
    pinky_tip  = tips[4] if len(tips) > 4 else tips[3]

    # ── Wrist: bottom-centre of the bounding box ─────────────────────────
    wrist = (cx, hand_bottom)

    # ── MCP joints: roughly 60% of the way from wrist to each fingertip ──
    def mcp(tip):
        return _interp(wrist, tip, 0.55)

    # ── Build 21-point list ───────────────────────────────────────────────
    # We fill all 21 slots — non-critical ones are interpolated so nothing
    # downstream crashes on index access.
    lm = [None] * 21

    lm[0]  = wrist                          # wrist
    lm[1]  = _interp(wrist, thumb_tip, 0.3) # thumb CMC
    lm[2]  = _interp(wrist, thumb_tip, 0.55)# thumb MCP
    lm[3]  = _interp(wrist, thumb_tip, 0.75)# thumb IP
    lm[4]  = thumb_tip                       # thumb tip

    lm[5]  = mcp(index_tip)                 # index MCP  ← used for overlay anchor
    lm[6]  = _interp(lm[5], index_tip, 0.4)
    lm[7]  = _interp(lm[5], index_tip, 0.7)
    lm[8]  = index_tip                       # index tip  ← used for overlay anchor

    lm[9]  = mcp(middle_tip)
    lm[10] = _interp(lm[9], middle_tip, 0.4)
    lm[11] = _interp(lm[9], middle_tip, 0.7)
    lm[12] = middle_tip                      # middle tip ← used for scale calibration

    lm[13] = mcp(ring_tip)
    lm[14] = _interp(lm[13], ring_tip, 0.4)
    lm[15] = _interp(lm[13], ring_tip, 0.7)
    lm[16] = ring_tip

    lm[17] = mcp(pinky_tip)
    lm[18] = _interp(lm[17], pinky_tip, 0.4)
    lm[19] = _interp(lm[17], pinky_tip, 0.7)
    lm[20] = pinky_tip

    # Normalise all to [0,1] range
    lm_norm = [(p[0] / frame_w, p[1] / frame_h) for p in lm]
    return lm_norm


def draw_landmarks(frame, lm_pts, cam_w, cam_h):
    """Draw skeleton from extracted landmarks onto frame."""
    if lm_pts is None:
        return

    CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),          # thumb
        (0,5),(5,6),(6,7),(7,8),          # index
        (0,9),(9,10),(10,11),(11,12),     # middle
        (0,13),(13,14),(14,15),(15,16),   # ring
        (0,17),(17,18),(18,19),(19,20),   # pinky
        (5,9),(9,13),(13,17),             # palm
    ]

    pts_px = [(int(p[0] * cam_w), int(p[1] * cam_h)) for p in lm_pts]

    for a, b in CONNECTIONS:
        cv2.line(frame, pts_px[a], pts_px[b], (180, 180, 220), 1)
    for i, p in enumerate(pts_px):
        color = (0, 255, 120) if i in (4, 8, 12, 16, 20) else (80, 80, 220)
        cv2.circle(frame, p, 4 if i in (4, 8, 12, 16, 20) else 2, color, -1)