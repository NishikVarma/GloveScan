@"
# Smart Sensing Glove

Real-time object detection and 3D visualization using a wearable glove with flex sensors.

## Hardware
- ESP32 with flex sensors (index GPIO34, middle GPIO35, thumb GPIO32)
- MPU6050 IMU (SDA GPIO21, SCL GPIO22)
- LiPo battery + TP4056 + MT3608

## Setup

### Requirements
- Python 3.11
- CUDA-compatible GPU (optional but recommended)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

### Install
\`\`\`bash
uv venv --python 3.11 --seed
uv pip install -e .
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
\`\`\`

### Run
\`\`\`bash
python main.py           # full mode
python main.py --no-cam  # sensor + 3D only
\`\`\`

### Controls
| Key | Action |
|-----|--------|
| C | Calibrate glove color |
| R | Reset calibration |
| D | Toggle mask debug view |
| ] / [ | Raise / lower brightness threshold |
| Q | Quit |

## Project Structure
\`\`\`
main.py                  # entry point
glove/
  config.py              # constants, YOLO map, shared state
  sensor.py              # UDP listener, classifier, dimension calculator
  renderer3d.py          # OpenGL 3D window
  webcam.py              # glove detection + YOLO camera thread
  glove_geometry.py      # fingertip extraction from glove contour
firmware/
  glove_firmware/
    glove_firmware.ino   # ESP32 firmware
  flex_calibration/
    flex_calibration.ino # calibration tool
\`\`\`

## Firmware
Open `firmware/glove_firmware/glove_firmware.ino` in Arduino IDE.
Update WiFi credentials and PC IP before flashing:
\`\`\`cpp
const char* WIFI_SSID = "YOUR_SSID";
const char* WIFI_PASSWORD = "YOUR_PASSWORD";
const char* PC_IP = "192.168.137.1";
\`\`\`
"@ | Out-File -Encoding utf8 README.md