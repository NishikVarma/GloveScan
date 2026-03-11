"""
glove_geometry.py — extracts finger joint positions from the glove contour.

Instead of linearly interpolating joints between wrist and fingertip (which
ignores bending), this version:

  1. Finds fingertips as convex hull peaks
  2. Finds MCP joints (knuckles) from convexity defect valleys
  3. For each finger, extracts the contour arc between MCP and tip
  4. Places PIP and DIP joints at arc-length fractions along that curve

This means bent fingers produce curved, anatomically correct skeletons.

Landmark indices returned (MediaPipe-compatible 21-point list):
  0  = wrist
  1-4  = thumb  (CMC, MCP, IP, tip)
  5-8  = index  (MCP, PIP, DIP, tip)
  9-12 = middle (MCP, PIP, DIP, tip)
  13-16= ring   (MCP, PIP, DIP, tip)
  17-20= pinky  (MCP, PIP, DIP, tip)
"""

import cv2
import numpy as np
import math


# ─────────────────────────────────────────────────────────────────────────────
# LOW-LEVEL GEOMETRY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _interp(a, b, t=0.5):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _contour_pts(contour):
    """Flatten contour to list of (x, y) tuples."""
    return [tuple(p[0]) for p in contour]


def _closest_contour_idx(pts, target):
    """Index of the contour point closest to target."""
    best_i, best_d = 0, float("inf")
    for i, p in enumerate(pts):
        d = _dist(p, target)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def _arc_segment(pts, i_start, i_end):
    """
    Extract contour points between index i_start and i_end,
    choosing the shorter arc direction around the closed contour.
    Returns list of (x, y).
    """
    n = len(pts)
    # Forward arc
    fwd = []
    i = i_start
    while i != i_end:
        fwd.append(pts[i])
        i = (i + 1) % n
    fwd.append(pts[i_end])

    # Backward arc
    bwd = []
    i = i_start
    while i != i_end:
        bwd.append(pts[i])
        i = (i - 1) % n
    bwd.append(pts[i_end])

    return fwd if len(fwd) <= len(bwd) else bwd


def _point_at_arc_fraction(arc, t):
    """
    Return the point at fraction t (0–1) along arc measured by cumulative
    Euclidean arc length. Falls back to linear interp if arc is too short.
    """
    if len(arc) < 2:
        return arc[0] if arc else (0, 0)

    # Build cumulative arc-length array
    lengths = [0.0]
    for i in range(1, len(arc)):
        lengths.append(lengths[-1] + _dist(arc[i - 1], arc[i]))
    total = lengths[-1]

    if total < 1.0:
        # Degenerate arc — fall back to lerp between endpoints
        return _interp(arc[0], arc[-1], t)

    target_len = t * total
    for i in range(1, len(lengths)):
        if lengths[i] >= target_len:
            # Interpolate between arc[i-1] and arc[i]
            seg_len = lengths[i] - lengths[i - 1]
            local_t = (target_len - lengths[i - 1]) / seg_len if seg_len > 0 else 0
            return _interp(arc[i - 1], arc[i], local_t)

    return arc[-1]


# ─────────────────────────────────────────────────────────────────────────────
# FINGERTIP DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def _find_fingertips(contour, cx, cy, bbox_x, bbox_y, bbox_w, bbox_h):
    """
    Find up to 5 fingertips as convex hull points that are:
      - In the upper region of the bounding box
      - Sufficiently separated from each other
      - Far from the centroid

    Returns list of (x, y) sorted left→right (thumb first for right hand).
    """
    hull_pts = cv2.convexHull(contour, returnPoints=True)
    hull_pts = [tuple(p[0]) for p in hull_pts]

    hand_mid_y = bbox_y + bbox_h * 0.65

    candidates = []
    for pt in hull_pts:
        if pt[1] < hand_mid_y:
            d = _dist(pt, (cx, cy))
            candidates.append((d, pt))
    candidates.sort(reverse=True)

    # Cluster — fingertips are at least 12% of bbox width apart
    min_sep = max(15, int(bbox_w * 0.12))
    tips = []
    for _, pt in candidates:
        if all(_dist(pt, t) > min_sep for t in tips):
            tips.append(pt)
        if len(tips) == 5:
            break

    # Pad if fewer than 5 found
    while len(tips) < 5:
        tips.append(tips[-1] if tips else (cx, bbox_y))

    # Sort left→right
    tips.sort(key=lambda p: p[0])
    return tips  # [thumb, index, middle, ring, pinky]


# ─────────────────────────────────────────────────────────────────────────────
# MCP JOINT DETECTION (convexity defect valleys)
# ─────────────────────────────────────────────────────────────────────────────

def _find_mcp_joints(contour, tips, cx, cy, bbox_y, bbox_h):
    """
    Convexity defects give the valleys between fingers — these correspond
    to the web spaces between MCP joints.

    Returns list of 5 MCP positions [thumb_mcp, index_mcp, middle_mcp,
    ring_mcp, pinky_mcp] by combining defect valleys with geometric estimation.
    """
    hull_idx = cv2.convexHull(contour, returnPoints=False)
    if hull_idx is None or len(hull_idx) < 3:
        return _estimate_mcps_geometric(tips, cx, cy, bbox_y, bbox_h)

    try:
        defects = cv2.convexityDefects(contour, hull_idx)
    except cv2.error:
        return _estimate_mcps_geometric(tips, cx, cy, bbox_y, bbox_h)

    if defects is None:
        return _estimate_mcps_geometric(tips, cx, cy, bbox_y, bbox_h)

    # Extract defect far-points with sufficient depth
    # depth is in units of 1/256 pixels
    hand_mid_y = bbox_y + bbox_h * 0.65
    valleys = []
    for d in defects:
        s, e, f, depth = d[0]
        if depth / 256.0 < 10:   # ignore shallow defects (noise)
            continue
        far_pt = tuple(contour[f][0])
        # Valleys between fingers sit roughly in the middle-lower region
        if far_pt[1] < hand_mid_y:
            valleys.append(far_pt)

    if len(valleys) < 2:
        return _estimate_mcps_geometric(tips, cx, cy, bbox_y, bbox_h)

    # Sort valleys left→right
    valleys.sort(key=lambda p: p[0])

    # We expect 4 valleys (between 5 fingers).
    # MCP of each finger ≈ midpoint between its two adjacent valleys,
    # shifted slightly toward the fingertip.
    # For thumb and pinky (edge fingers) we estimate geometrically.
    mcps = _estimate_mcps_geometric(tips, cx, cy, bbox_y, bbox_h)

    # Override inner fingers (index→ring) if we have enough valleys
    n_v = len(valleys)
    if n_v >= 1:
        # index MCP ≈ just above leftmost valley
        mcps[1] = _interp(valleys[0], tips[1], 0.25)
    if n_v >= 2:
        mcps[2] = _interp(_interp(valleys[0], valleys[1], 0.5), tips[2], 0.15)
    if n_v >= 3:
        mcps[3] = _interp(_interp(valleys[1], valleys[2], 0.5), tips[3], 0.15)
    if n_v >= 4:
        mcps[4] = _interp(valleys[3], tips[4], 0.25)

    return mcps


def _estimate_mcps_geometric(tips, cx, cy, bbox_y, bbox_h):
    """
    Fallback: place MCP joints 55% of the way from wrist to each fingertip.
    """
    wrist = (cx, bbox_y + bbox_h)
    return [_interp(wrist, tip, 0.55) for tip in tips]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

def extract_landmarks(contour, frame_w, frame_h):
    """
    Given a glove contour, returns a 21-element list of (x_norm, y_norm)
    or None if extraction fails.

    Joint positions follow the actual contour arc of each finger, so
    bent fingers produce anatomically correct curved skeletons.
    """
    if contour is None or len(contour) < 20:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    # Wrist — bottom centre of bounding box
    wrist = (cx, y + h)

    # ── Step 1: Fingertips ────────────────────────────────────────────────
    tips = _find_fingertips(contour, cx, cy, x, y, w, h)
    # tips = [thumb, index, middle, ring, pinky]

    # ── Step 2: MCP joints ────────────────────────────────────────────────
    mcps = _find_mcp_joints(contour, tips, cx, cy, y, h)

    # ── Step 3: PIP and DIP via contour arc ───────────────────────────────
    pts = _contour_pts(contour)

    def finger_joints(mcp, tip):
        """
        For a single finger, find PIP (40% arc) and DIP (70% arc)
        by tracing the contour between MCP and tip.
        Falls back to linear interp if the arc is degenerate.
        """
        i_mcp = _closest_contour_idx(pts, mcp)
        i_tip = _closest_contour_idx(pts, tip)

        arc = _arc_segment(pts, i_mcp, i_tip)

        # Sanity check — arc should be reasonably long relative to finger length
        finger_len = _dist(mcp, tip)
        arc_total  = sum(_dist(arc[i], arc[i+1]) for i in range(len(arc)-1)) if len(arc) > 1 else 0

        if arc_total < finger_len * 0.5 or len(arc) < 3:
            # Arc is too short or wrong direction — fall back to straight line
            pip = _interp(mcp, tip, 0.40)
            dip = _interp(mcp, tip, 0.70)
        else:
            pip = _point_at_arc_fraction(arc, 0.40)
            dip = _point_at_arc_fraction(arc, 0.70)

        return pip, dip

    # ── Step 4: Build 21-point landmark list ─────────────────────────────
    lm = [None] * 21

    # Wrist
    lm[0] = wrist

    # Thumb (tip[0])
    t_pip, t_dip = finger_joints(mcps[0], tips[0])
    lm[1] = _interp(wrist,    mcps[0], 0.55)   # CMC
    lm[2] = mcps[0]                              # MCP
    lm[3] = t_pip                                # IP  (thumb has 2 joints only)
    lm[4] = tips[0]                              # tip

    # Index (tip[1])
    i_pip, i_dip = finger_joints(mcps[1], tips[1])
    lm[5] = mcps[1]                              # MCP ← overlay anchor
    lm[6] = i_pip                                # PIP
    lm[7] = i_dip                                # DIP
    lm[8] = tips[1]                              # tip ← overlay anchor

    # Middle (tip[2])
    m_pip, m_dip = finger_joints(mcps[2], tips[2])
    lm[9]  = mcps[2]                             # MCP ← scale calibration uses lm[9]
    lm[10] = m_pip                               # PIP
    lm[11] = m_dip                               # DIP
    lm[12] = tips[2]                             # tip

    # Ring (tip[3])
    r_pip, r_dip = finger_joints(mcps[3], tips[3])
    lm[13] = mcps[3]
    lm[14] = r_pip
    lm[15] = r_dip
    lm[16] = tips[3]

    # Pinky (tip[4])
    p_pip, p_dip = finger_joints(mcps[4], tips[4])
    lm[17] = mcps[4]
    lm[18] = p_pip
    lm[19] = p_dip
    lm[20] = tips[4]

    # Normalise all to [0, 1]
    lm_norm = [(p[0] / frame_w, p[1] / frame_h) for p in lm]
    return lm_norm


# ─────────────────────────────────────────────────────────────────────────────
# SKELETON RENDERER
# ─────────────────────────────────────────────────────────────────────────────

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # index
    (0, 9), (9, 10), (10, 11), (11, 12),      # middle
    (0, 13), (13, 14), (14, 15), (15, 16),    # ring
    (0, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (5, 9), (9, 13), (13, 17),                # palm knuckle bar
]

TIP_INDICES = {4, 8, 12, 16, 20}


def draw_landmarks(frame, lm_pts, cam_w, cam_h):
    """Draw skeleton from extracted landmarks onto frame."""
    if lm_pts is None:
        return

    pts_px = [(int(p[0] * cam_w), int(p[1] * cam_h)) for p in lm_pts]

    for a, b in CONNECTIONS:
        cv2.line(frame, pts_px[a], pts_px[b], (180, 180, 220), 1)

    for i, p in enumerate(pts_px):
        is_tip = i in TIP_INDICES
        color  = (0, 255, 120) if is_tip else (80, 80, 220)
        radius = 4 if is_tip else 2
        cv2.circle(frame, p, radius, color, -1)