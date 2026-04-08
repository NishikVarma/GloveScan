# Sensor-Driven Dimension Editing System Design

## Overview

Instead of mapping flex sensors linearly to all dimensions, this system **adapts dimension mapping based on what object is being held**, using different sensor inputs for different shape types.

---

## Core Intent

The glove becomes an **intelligent manipulation device** where:
- **Grip geometry** (finger spread, thumb-finger distance) represents object size
- **Finger flex** represents how tightly you're controlling that dimension
- The system **infers which dimensions matter** based on the detected object class

---

## Part 1: Sphere / Wide-Radius Objects (Ball, Apple, Orange)

### Input Mapping
- **Primary Input**: Maximum finger flex across all three fingers
- **Sensor**: `max(flex_index, flex_middle, flex_thumb)`

### Dimension Calculation

```
flex_values = [flex_index, flex_middle, flex_thumb]
max_flex = max(flex_values)
dominant_finger = flex_values.index(max_flex)  # Which finger is most closed

# Sphere radius controlled ONLY by max flex
# Open hand (max_flex ≈ 0) → small sphere (like a marble)
# Closed fist (max_flex ≈ 1) → large sphere (like a grapefruit)

min_radius_cm = 1.0    # Minimum radius in cm
max_radius_cm = 6.0    # Maximum radius in cm

radius = min_radius_cm + max_flex * (max_radius_cm - min_radius_cm)
```

### Intuition
When you hold a ball and want to make it bigger:
- You naturally **squeeze harder with all fingers**
- The system detects this via the **dominant flex** 
- Radius grows as your grip tightens

### Example Ranges
| Flex State | Dominant Finger | Radius |
|-----------|-----------------|--------|
| All open (0%) | Any | 1.0 cm |
| 25% flex | Any | 2.25 cm |
| 50% flex | Any | 3.5 cm |
| 75% flex | Any | 4.75 cm |
| Closed (100%) | Any | 6.0 cm |

---

## Part 2: Cylindrical Objects (Pen, Bottle, Cup)

### There are two subtypes:

#### 2A. Narrow Cylinders (Pen, Toothbrush)
Thin objects you hold primarily for length control, radius minimal.

**Input Mapping**:
- **Length/Height**: Maximum finger flex (how open your hand is determines length)
- **Radius**: Index + thumb interaction (how tightly you pinch determines thickness)

```
# Length: controlled by how open your hand is
length = 5.0 + max(flex_index, flex_middle, flex_thumb) * 15.0  # 5-20 cm

# Radius: controlled by pinch (index vs thumb flex)
pinch_force = (flex_index + flex_thumb) / 2.0
radius = 0.1 + pinch_force * 0.4  # 0.1-0.5 mm
```

#### 2B. Wide Cylinders (Cup, Bottle)
Fat objects you hold primarily for radius control.

**Input Mapping**:
- **Radius**: Maximum finger flex (how much hand pressure)
- **Height**: Vision bounding box OR middle finger flex as secondary

```
# Radius: how tightly you squeeze
max_flex = max(flex_index, flex_middle, flex_thumb)
radius = 2.0 + max_flex * 4.0  # 2-6 cm radius

# Height: from vision or flex
height = 15.0 + flex_middle * 10.0  # 15-25 cm
```

### Intuition
- **Pen**: You grip tighter to make it thinner (pinch), length grows/shrinks with hand openness
- **Cup**: You squeeze to widen it, height stays roughly constant (determined by grip span)

---

## Part 3: Book / Flat Sheet Objects (Book, Phone, Remote, Card)

### Input Mapping
- **Primary Input**: Longest distance between thumb tip and any finger tip (from hand pose)
- **Secondary Input**: Flex sensors for fine adjustment

### Hand Pose Required
The system needs **real-time hand landmarks** (21-point hand pose):
- Landmarks [0]: Wrist
- Landmarks [1-4]: Thumb (CMC, MCP, PIP, DIP, TIP)
- Landmarks [5-8]: Index finger (MCP → TIP)
- Landmarks [9-12]: Middle finger
- Landmarks [13-16]: Ring finger
- Landmarks [17-20]: Pinky finger

**Landmarks already computed** by `glove_geometry.extract_landmarks()` in normalized coords (0-1).

### Dimension Calculation

```
# Extract finger tips (indices 4, 8, 12, 16, 20)
# TIP indices: thumb=4, index=8, middle=12, ring=16, pinky=20
# Wrist at index 0

thumb_tip = landmarks[4]  # (norm_x, norm_y)

# Get all other fingertips
other_finger_tips = [landmarks[i] for i in [8, 12, 16, 20]]

# Find max distance from thumb to any finger
distances_px = [distance_2d(thumb_tip, tip) for tip in other_finger_tips]
max_distance_norm = max(distances_px)  # Normalized to [0, 1]

# Convert normalized distance to cm
# CALIBRATION: Use hand length (19cm) as reference
hand_length_norm ≈ distance between wrist and middle fingertip
cm_per_norm_unit = HAND_LENGTH_CM / hand_length_norm

max_distance_cm = max_distance_norm * cm_per_norm_unit

# For book: map 2-spreads to dimension ranges
# Closed hand (0): compact 10×15 cm book
# Wide spread (1): large 25×35 cm book

# Width and Height both depend on same metric (intuitive)
width = 10.0 + max_distance_cm * 1.5   # 10-25 cm
height = 15.0 + max_distance_cm * 2.0  # 15-35 cm

# Thickness stays thin
thickness = 0.5 + flex_thumb * 1.5  # 0.5-2 cm (thumb controls pages)
```

### Intuition
When you hold a book and want to make it bigger:
- You **spread your hand wider** (thumbto-finger span increases)
- The system measures this spread via hand pose
- Width and height grow with the spread
- **Thumb flex** still controls thickness (how densely packed the pages are)

### Example Spread Ranges
| Thumb-Finger Spread | Width  | Height | Thickness |
|-------------------|--------|--------|-----------|
| Closed (0cm)      | 10 cm  | 15 cm  | 0.5 cm   |
| 3 cm spread       | 14.5cm | 21 cm  | 0.9 cm   |
| 6 cm spread       | 19 cm  | 27 cm  | 1.3 cm   |
| 10 cm spread      | 25 cm  | 35 cm  | 2.0 cm   |

---

## Part 4: Generic Box Objects (Phone, Wallet, Remote, Cube)

### Input Mapping
- **Width**: Index finger flex (primary control)
- **Height**: Middle finger flex (primary control)
- **Depth/Thickness**: Thumb flex (primary control)

```
# This is shape-agnostic, works for any rectangular object
width = width_min + flex_index * (width_max - width_min)
height = height_min + flex_middle * (height_max - height_min)
depth = depth_min + flex_thumb * (depth_max - depth_min)
```

### Per-Shape Customization

#### Phone Dimension Mapping
```
# Phones are thin but tall
width_range = (6.0, 8.0)      # 6-8 cm (typical phone width)
height_range = (14.0, 16.0)   # 14-16 cm (typical phone height)
depth_range = (0.5, 1.5)      # 0.5-1.5 mm (very thin!)

width = width_range[0] + flex_index * (width_range[1] - width_range[0])
height = height_range[0] + flex_middle * (height_range[1] - height_range[0])
depth = depth_range[0] + flex_thumb * (depth_range[1] - depth_range[0])
```

#### Generic Box Dimension Mapping
```
width_range = (3.0, 20.0)     # 3-20 cm
height_range = (4.0, 30.0)    # 4-30 cm
depth_range = (3.0, 20.0)     # 3-20 cm

width = width_range[0] + flex_index * (width_range[1] - width_range[0])
height = height_range[0] + flex_middle * (height_range[1] - height_range[0])
depth = depth_range[0] + flex_thumb * (depth_range[1] - depth_range[0])
```

### Intuition
- **Index flex** → "squeeze from left-right" → width changes
- **Middle flex** → "squeeze from top-bottom" → height changes
- **Thumb flex** → "squeeze from front-back" → depth changes

This is the **most direct mapping** and works when hand pose isn't reliable.

---

## Integration Architecture

### Modified Function Signatures

```python
def get_dimensions(shape: str, 
                  flex_index: float, 
                  flex_middle: float, 
                  flex_thumb: float,
                  hand_landmarks: list[tuple] = None,  # NEW: 21-point pose
                  box_cm: tuple = (0.0, 0.0)) -> dict:
    """
    Shape-aware dimension calculation.
    
    Args:
        shape: "sphere", "cylinder_narrow", "cylinder_wide", "box"
        flex_*: Normalized flex sensor values (0-1)
        hand_landmarks: Optional 21-point hand pose (normalized coordinates)
                       If provided, enables distance-based calculations
        box_cm: Vision-derived bounding box dimensions
        
    Returns:
        dict with dimensions: {"radius": X} or {"width": X, "height": Y, "depth": Z}
    """
    
    if shape == "sphere":
        return sphere_dimensions(flex_index, flex_middle, flex_thumb)
    
    elif shape == "cylinder_narrow":
        return narrow_cylinder_dimensions(flex_index, flex_thumb)
    
    elif shape == "cylinder_wide":
        return wide_cylinder_dimensions(flex_index, flex_middle, flex_thumb,
                                       hand_landmarks)
    
    elif shape == "box":
        if hand_landmarks and can_compute_book_dimensions(hand_landmarks):
            # Try distance-based calculation
            return book_dimensions_from_pose(hand_landmarks, flex_thumb)
        else:
            # Fall back to flex-only
            return box_dimensions_from_flex(flex_index, flex_middle, flex_thumb)
    
    return {}
```

### Supporting Functions

```python
def compute_max_finger_flex(flex_index, flex_middle, flex_thumb) -> tuple:
    """Return (max_value, finger_name)"""
    
def compute_thumb_to_finger_distance(hand_landmarks) -> float:
    """Return max distance (normalized) between thumb tip and other fingers"""
    
def normalize_hand_distance_to_cm(distance_norm, hand_landmarks) -> float:
    """Convert normalized distance to physical centimeters"""
    
def sphere_dimensions(max_flex) -> dict:
    """radius = f(max_flex)"""
    
def cylinder_narrow_dimensions(flex_index, flex_thumb) -> dict:
    """height = f(flex), radius = f(pinch)"""
    
def cylinder_wide_dimensions(flex_index, flex_middle, flex_thumb, landmarks=None) -> dict:
    """radius = f(flex), height = fallback or vision"""
    
def book_dimensions_from_pose(hand_landmarks, flex_thumb) -> dict:
    """width, height = f(thumb_spread), thickness = f(flex_thumb)"""
    
def box_dimensions_from_flex(flex_index, flex_middle, flex_thumb) -> dict:
    """width, height, depth = f(flex_index), f(flex_middle), f(flex_thumb)"""
```

---

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         SENSOR INPUTS                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Hand Contour          Flex Sensors                   Vision     │
│  (from webcam)         (ESP32 UDP)                  (YOLO)       │
│       │                     │                         │          │
│       └─────────┬───────────┴──────────┬──────────────┘          │
│                 │                      │                         │
│        Extract Landmarks      Normalize Flex Values    Classify  │
│        (21-point pose)        [0-1 range]             Shape     │
│                 │                      │                │        │
└─────────────────┼──────────────────────┼────────────────┼────────┘
                  │                      │                │
      ┌───────────▼──────┬───────────────▼────┬──────────▼──────┐
      │                  │                    │                │
      │  Hand Geometry   │  Flex Sensors      │  Object Shape  │
      │  • Distances     │  • max_flex        │  • sphere      │
      │  • Angles        │  • pinch_force     │  • cylinder*   │
      │  • Spread        │  • individual      │  • box         │
      │                  │                    │                │
      └────────┬─────────┴────────┬───────────┴────────┬────────┘
               │                  │                    │
               └──────────────────┼────────────────────┘
                                  │
                    ┌─────────────▼──────────────┐
                    │  SHAPE-SPECIFIC MAPPER     │
                    │                            │
                    │  if sphere:                │
                    │    → max_flex → radius     │
                    │                            │
                    │  if cylinder_narrow:       │
                    │    → flex → height/radius  │
                    │                            │
                    │  if cylinder_wide:         │
                    │    → flex + pose → dims    │
                    │                            │
                    │  if book:                  │
                    │    → thumb_spread → w,h   │
                    │    → thumb_flex → thick   │
                    │                            │
                    │  if generic_box:           │
                    │    → flex_i,m,t → w,h,d   │
                    │                            │
                    └─────────────┬──────────────┘
                                  │
                    ┌─────────────▼──────────────┐
                    │  DIMENSION DICT            │
                    │  {"radius": X} or          │
                    │  {"width", "height",       │
                    │   "depth": X, Y, Z}        │
                    └─────────────┬──────────────┘
                                  │
                       ┌──────────▼──────────┐
                       │  3D Mesh Scaling    │
                       │  & Rendering        │
                       │                     │
                       │  Display to user    │
                       └─────────────────────┘
```

---

## Implementation Steps (Not Executed Yet)

### Phase 1: Foundation
1. **Extend `get_dimensions()` in `glove/sensor.py`**
   - Add `hand_landmarks` parameter
   - Route based on shape classification
   - Keep existing logic as fallback

2. **Hand Landmark Extraction**
   - Modify `glove/webcam.py` to pass landmarks to renderer
   - Normalize landmarks for distance calculations

### Phase 2: Sphere & Box
3. **Implement sphere logic**
   - Simple: max flex → radius
   - No hand pose needed

4. **Implement generic box logic**
   - Each flex → each dimension
   - Works for phone, wallet, cube

### Phase 3: Advanced (Cylinders & Books)
5. **Implement narrow cylinder logic**
   - Height from max flex
   - Radius from index+thumb pinch

6. **Implement wide cylinder logic**
   - Radius from max flex
   - Height from vision or middle flex

7. **Implement book logic**
   - Compute hand pose distance
   - Convert to cm
   - Map to width/height based on spread
   - Use thumb flex for thickness

### Phase 4: Polish
8. **Calibration & Tuning**
   - Hand pose distance → cm calibration
   - Fine-tune dimension ranges per shape
   - Add smoothing (EMA filtering)

9. **Testing & Refinement**
   - Test with actual objects
   - Add visualization for debug mode
   - Document calibration process

---

## Key Design Decisions

### ✅ Why This Approach Works

1. **Intuitive Mapping**: How you naturally hold/grip an object maps to how you'd control it digitally
2. **Shape-Aware**: Each object uses its most relevant inputs
3. **Graceful Degradation**: Falls back to flex-only if hand pose fails
4. **Leverages Existing Data**: No new hardware required
5. **Gradual Transitions**: Can blend vision + sensor data smoothly
6. **Calibration Points**: Hand length provides reference for distance calculations

### ⚠️ Potential Challenges

1. **Hand Pose Reliability**: Performance in poor lighting, complex backgrounds
   - **Mitigation**: EMA smoothing, outlier detection
   
2. **Calibration Complexity**: Each user's hand differs
   - **Mitigation**: Auto-calibration from known objects, per-user profiles
   
3. **Transition Between Shapes**: Swap from book to sphere mid-motion
   - **Mitigation**: Short hysteresis, blend dimensions during shape changes
   
4. **Flex Sensor Variance**: Age, temperature, humidity affect readings
   - **Mitigation**: Periodic recalibration, per-finger bias correction

---

## Testing Strategy

### Unit Tests
- `test_sphere_dimensions(max_flex)` → verify radius ranges
- `test_cylinder_dimensions(flex_vals)` → verify height/radius bounds
- `test_book_dimensions(distance_norm)` → verify spread→dimension mapping
- `test_box_dimensions(flex_vals)` → verify flex→dimension mapping

### Integration Tests
- Load a sphere model, enable dimension mode, vary max flex → observe radius change
- Load a book model, spread fingers → observe width/height change
- Load a phone model, vary flex_index → observe width change
- Switch shapes mid-adjustment → verify smooth transition

### User Validation
- Invite users to adjust objects and verify intuitive feel
- Measure actual hand geometry vs. system estimates
- Collect feedback on dimension ranges

---

## Future Enhancements

1. **Multi-Finger Grip Analysis**: Use all 21 landmarks for more precise control
2. **Gesture Recognition**: Special sequences to swap edit modes
3. **ML-Based Mapping**: Train model to map hand pose → dimensions based on observed objects
4. **Haptic Feedback**: Vibrate glove when reaching min/max dimension
5. **Recording & Playback**: Record hand motions, replay to recreate object sizes
