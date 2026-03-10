# GloveScan

Real-time object detection and 3D visualisation using a wearable glove with flex sensors.  
Detects what object you're holding, estimates its dimensions, and renders a live 3D primitive.

---

## How It Works

```
Flex sensors  →  object shape/size (radius, thickness)
MediaPipe     →  hand landmark positions + px/cm scale
Glove mask    →  fingertip extraction (works with black glove, no skin tone needed)
YOLO v8s      →  object class identification (bottle, pen, phone, etc.)
OpenGL        →  real-time 3D primitive scaled to real-world dimensions
```

---

## Hardware

| Component | Details |
|-----------|---------|
| ESP32 | CP2102, ESP32-D0WD-V3 rev 3.1 |
| Flex sensors (×3) | 2.2 inch — index GPIO34, middle GPIO35, thumb GPIO32 |
| MPU6050 | SDA GPIO21, SCL GPIO22 |
| Touch sensors (×4) | GPIO4, GPIO5, GPIO18, GPIO19 |
| Power | LiPo + TP4056 charger + MT3608 boost converter |
| Resistors | 10kΩ (voltage dividers for flex sensors) |

---

## Software Requirements

- Python **3.11** (required — mediapipe does not support 3.13)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) package manager
- CUDA-compatible GPU (optional but strongly recommended)
- Arduino IDE 2.x (for firmware)

### Python Packages

| Package | Version | Purpose |
|---------|---------|---------|
| opencv-python | latest | camera capture, image processing |
| mediapipe | 0.10.9 | hand landmark detection (fallback) |
| ultralytics | latest | YOLOv8 object detection |
| pygame | latest | 3D window + HUD |
| PyOpenGL | latest | OpenGL 3D rendering |
| PyOpenGL-accelerate | latest | OpenGL performance |
| numpy | latest | array operations |
| torch + torchvision | cu130 | YOLO GPU inference |

### Arduino Libraries (install via Arduino IDE Library Manager)

| Library | Purpose |
|---------|---------|
| MPU6050 by Electronic Cats | IMU sensor |
| ArduinoJson | UDP packet serialisation |
| ESP32 board package v3.3.7 | ESP32 support |

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/NishikVarma/GloveScan.git
cd GloveScan
```

### 2. Create virtual environment

```bash
uv venv --python 3.11 --seed
```

Activate it:
```powershell
# Windows
.venv\Scripts\activate
```
```bash
# Mac/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
uv pip install -r requirements.txt
```

Then install PyTorch with the correct build for your machine:

```bash
# CUDA GPU (recommended)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# CPU only (no GPU)
uv pip install torch torchvision
```

> **Note:** `yolov8s.pt` is not included in the repo. It downloads automatically on first run.

### 4. Flash firmware

1. Open `firmware/glove_firmware/glove_firmware.ino` in Arduino IDE
2. Update your credentials at the top of the file:

```cpp
const char* WIFI_SSID     = "YOUR_SSID";
const char* WIFI_PASSWORD = "YOUR_PASSWORD";
const char* PC_IP         = "192.168.137.1";  // use Windows Mobile Hotspot
```

3. Select board: **ESP32 Dev Module**, port: your COM port
4. Flash

> **WiFi note:** Campus WPA2-Enterprise networks are not supported by ESP32.  
> Use **Windows Mobile Hotspot** set to **2.4 GHz**. PC IP will always be `192.168.137.1`.

### 5. Run

```bash
python main.py           # full mode (camera + 3D)
python main.py --no-cam  # sensor data + 3D only (no camera)
```

---

## Calibration

### Flex sensors
Run `firmware/flex_calibration/flex_calibration.ino` and open Serial Monitor.  
Note the flat/bent ADC values for each sensor and update in `glove_firmware.ino`:

```cpp
#define FLEX_INDEX_FLAT   947
#define FLEX_INDEX_BENT   249
// etc.
```

### Glove color (runtime)
With the program running, hold the glove inside the **yellow calibration box** and press **C**.

---

## Controls

| Key | Action |
|-----|--------|
| `C` | Calibrate glove color |
| `R` | Reset calibration |
| `D` | Toggle mask debug window (shows dark / skin / result panels) |
| `]` | Raise brightness threshold (if glove is lost) |
| `[` | Lower brightness threshold (if background is detected) |
| `Q` | Quit |

---

## Project Structure

```
GloveScan/
├── main.py                        # entry point
├── requirements.txt               # Python dependencies
├── pyproject.toml                 # uv project config
├── glove/
│   ├── __init__.py
│   ├── config.py                  # constants, YOLO shape map, shared state
│   ├── sensor.py                  # UDP listener, sensor classifier, dimension calc
│   ├── renderer3d.py              # OpenGL 3D window + HUD
│   ├── webcam.py                  # glove detection + YOLO camera thread
│   └── glove_geometry.py          # fingertip extraction from glove contour
└── firmware/
    ├── glove_firmware/
    │   └── glove_firmware.ino     # ESP32 main firmware
    └── flex_calibration/
        └── flex_calibration.ino   # flex sensor calibration tool
```

---

## Contributing

1. Create a branch: `git checkout -b feature/your-feature`
2. Make changes and test
3. Commit: `git commit -m "description of change"`
4. Push: `git push origin feature/your-feature`
5. Open a pull request on GitHub

---

## Known Limitations

- MediaPipe hand tracking fails on dark gloves (skin tone dependent) — glove contour geometry is used instead
- YOLO uses COCO classes, so pens map to `toothbrush`, which maps to `cylinder_narrow`
- Flex sensor ADC range is ~250–950 (not full 0–4095) — recalibrate if readings seem off
- MPU6050 not yet wired — accelerometer data currently unused