/*
  Smart Glove MVP Firmware
  ========================
  Sensors: 3x Flex, Touch sensors, MPU6050
  Output:  UDP JSON packets to PC at 50Hz
  
  Wiring:
    Flex Sensor 1 (Index)  → GPIO34 (ADC) + 10kΩ to GND
    Flex Sensor 2 (Middle) → GPIO35 (ADC) + 10kΩ to GND
    Flex Sensor 3 (Thumb)  → GPIO32 (ADC) + 10kΩ to GND
    Touch Sensor 1         → GPIO4
    Touch Sensor 2         → GPIO5
    Touch Sensor 3         → GPIO18
    Touch Sensor 4         → GPIO19
    MPU6050 SDA            → GPIO21
    MPU6050 SCL            → GPIO22
    
  Libraries needed (install via Arduino Library Manager):
    - MPU6050 by Electronic Cats
    - ArduinoJson by Benoit Blanchon
    - Wire (built-in)
    - WiFi (built-in ESP32)
*/

#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <MPU6050.h>
#include <ArduinoJson.h>

// ── WiFi Config ──────────────────────────────────────────────
const char* WIFI_SSID     = "ohmen";
const char* WIFI_PASSWORD = "Bombay@2005";
const char* PC_IP         = "192.168.137.1";  // Windows Mobile Hotspot default
const int   UDP_PORT      = 4210;

// ── Pin Definitions ──────────────────────────────────────────
#define FLEX_INDEX_PIN   34
#define FLEX_MIDDLE_PIN  35
#define FLEX_THUMB_PIN   32
#define TOUCH_PIN_1       4
#define TOUCH_PIN_2       5
#define TOUCH_PIN_3      18
#define TOUCH_PIN_4      19

// ── Flex Sensor Calibration ───────────────────────────────────
#define FLEX_INDEX_FLAT   269
#define FLEX_INDEX_BENT   82
#define FLEX_MIDDLE_FLAT  180
#define FLEX_MIDDLE_BENT  77
#define FLEX_THUMB_FLAT   416
#define FLEX_THUMB_BENT   179

// ── Globals ───────────────────────────────────────────────────
WiFiUDP udp;
MPU6050 mpu;
StaticJsonDocument<384> doc;
char udpBuffer[384];

// Smoothing buffers
const int SMOOTH_N = 8;
int flexIndexBuf[SMOOTH_N]  = {0};
int flexMiddleBuf[SMOOTH_N] = {0};
int flexThumbBuf[SMOOTH_N]  = {0};
int smoothIdx = 0;

unsigned long lastSendTime = 0;
const int SEND_INTERVAL_MS = 20; // 50Hz

void setup() {
  Serial.begin(115200);

  pinMode(TOUCH_PIN_1, INPUT);
  pinMode(TOUCH_PIN_2, INPUT);
  pinMode(TOUCH_PIN_3, INPUT);
  pinMode(TOUCH_PIN_4, INPUT);

  Serial.print("Connecting to WiFi");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nWiFi connected. IP: " + WiFi.localIP().toString());

  udp.begin(UDP_PORT);

  Wire.begin();
  mpu.initialize();
  if (!mpu.testConnection()) {
    Serial.println("MPU6050 connection FAILED - check wiring!");
  } else {
    Serial.println("MPU6050 OK");
    mpu.setFullScaleGyroRange(MPU6050_GYRO_FS_250);
    mpu.setFullScaleAccelRange(MPU6050_ACCEL_FS_2);
  }

  Serial.println("Glove ready. Streaming to " + String(PC_IP) + ":" + String(UDP_PORT));
}

float flexToBend(int raw, int flat, int bent) {
  float val = (float)(raw - bent) / (float)(flat - bent);
  return constrain(val, 0.0f, 1.0f);
}

int smoothedRead(int pin, int* buf) {
  buf[smoothIdx % SMOOTH_N] = analogRead(pin);
  int sorted[SMOOTH_N];
  memcpy(sorted, buf, sizeof(int) * SMOOTH_N);
  for (int i = 1; i < SMOOTH_N; i++) {
    int key = sorted[i], j = i - 1;
    while (j >= 0 && sorted[j] > key) { sorted[j+1] = sorted[j]; j--; }
    sorted[j+1] = key;
  }
  return sorted[SMOOTH_N / 2];
}

void loop() {
  unsigned long now = millis();
  if (now - lastSendTime < SEND_INTERVAL_MS) return;
  lastSendTime = now;

  smoothIdx++;

  // ── Read Flex Sensors ─────────────────────────────────────
  int rawIndex  = smoothedRead(FLEX_INDEX_PIN,  flexIndexBuf);
  int rawMiddle = smoothedRead(FLEX_MIDDLE_PIN, flexMiddleBuf);
  int rawThumb  = smoothedRead(FLEX_THUMB_PIN,  flexThumbBuf);

  float bendIndex  = flexToBend(rawIndex,  FLEX_INDEX_FLAT,  FLEX_INDEX_BENT);
  float bendMiddle = flexToBend(rawMiddle, FLEX_MIDDLE_FLAT, FLEX_MIDDLE_BENT);
  float bendThumb  = flexToBend(rawThumb,  FLEX_THUMB_FLAT,  FLEX_THUMB_BENT);

  // ── Read Touch Sensors ────────────────────────────────────
  bool t1 = digitalRead(TOUCH_PIN_1);
  bool t2 = digitalRead(TOUCH_PIN_2);
  bool t3 = digitalRead(TOUCH_PIN_3);
  bool t4 = digitalRead(TOUCH_PIN_4);

  // ── Read MPU6050 ──────────────────────────────────────────
  int16_t ax, ay, az, gx, gy, gz;
  mpu.getMotion6(&ax, &ay, &az, &gx, &gy, &gz);

  float accelX = ax / 16384.0f;
  float accelY = ay / 16384.0f;
  float accelZ = az / 16384.0f;
  float gyroX  = gx / 131.0f;
  float gyroY  = gy / 131.0f;
  float gyroZ  = gz / 131.0f;

  // ── Build JSON Packet ─────────────────────────────────────
  doc.clear();
  doc["t"] = now;

  JsonObject flex = doc.createNestedObject("flex");
  flex["index"]  = round(bendIndex  * 100) / 100.0f;
  flex["middle"] = round(bendMiddle * 100) / 100.0f;
  flex["thumb"]  = round(bendThumb  * 100) / 100.0f;

  JsonArray touch = doc.createNestedArray("touch");
  touch.add(t1); touch.add(t2); touch.add(t3); touch.add(t4);

  JsonObject accel = doc.createNestedObject("accel");
  accel["x"] = round(accelX * 100) / 100.0f;
  accel["y"] = round(accelY * 100) / 100.0f;
  accel["z"] = round(accelZ * 100) / 100.0f;

  JsonObject gyro = doc.createNestedObject("gyro");
  gyro["x"] = round(gyroX * 10) / 10.0f;
  gyro["y"] = round(gyroY * 10) / 10.0f;
  gyro["z"] = round(gyroZ * 10) / 10.0f;

  int len = serializeJson(doc, udpBuffer, sizeof(udpBuffer));
  udp.beginPacket(PC_IP, UDP_PORT);
  udp.write((uint8_t*)udpBuffer, len);
  udp.endPacket();

  // Debug
  Serial.print("idx:");  Serial.print(bendIndex,  2);
  Serial.print(" mid:"); Serial.print(bendMiddle, 2);
  Serial.print(" thm:"); Serial.print(bendThumb,  2);
  Serial.print(" touch:[");
  Serial.print(t1); Serial.print(t2); Serial.print(t3); Serial.print(t4);
  Serial.print("] ax:"); Serial.print(accelX, 2);
  Serial.print(" ay:"); Serial.print(accelY, 2);
  Serial.print(" az:"); Serial.println(accelZ, 2);
}