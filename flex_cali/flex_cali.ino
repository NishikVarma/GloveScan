/*
  Flex Sensor Calibration - Single Sensor
  ========================================
  Only reads INDEX finger flex sensor on GPIO34.
  
  Open Serial Monitor at 115200 baud.
  Type anything and hit Send to start each phase.
  
  Step 1: Hold sensor FLAT → type any key → wait 5 seconds
  Step 2: Bend sensor FULLY → type any key → wait 5 seconds
  Step 3: Note the printed values and copy into glove_firmware.ino
*/

#define FLEX_INDEX_PIN 35

int sampleCount = 0;
long sumIndex = 0;
unsigned long phase_start = 0;
int phase = 0;


void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("================================");
  Serial.println(" Flex Sensor Calibration Tool  ");
  Serial.println("================================");
  Serial.println("");
  Serial.println("Hold your flex sensor FLAT.");
  Serial.println("When ready, type anything and press Send.");
  Serial.println("");
}

void loop() {

  // Live readout while waiting
  if (phase == 0 || phase == 2) {
    static unsigned long lastPrint = 0;
    if (millis() - lastPrint > 300) {
      Serial.print("  Live reading: ");
      Serial.println(analogRead(FLEX_INDEX_PIN));
      lastPrint = millis();
    }
  }

  // Wait for user input to proceed
  if (Serial.available() > 0) {
    while (Serial.available()) Serial.read(); // flush

    if (phase == 0) {
      Serial.println("");
      Serial.println(">> Recording FLAT values for 5 seconds...");
      sumIndex = 0;
      sampleCount = 0;
      phase_start = millis();
      phase = 1;
    }
    else if (phase == 2) {
      Serial.println("");
      Serial.println(">> Recording BENT values for 5 seconds...");
      sumIndex = 0;
      sampleCount = 0;
      phase_start = millis();
      phase = 3;
    }
  }

  // Recording flat
  if (phase == 1) {
    sumIndex += analogRead(FLEX_INDEX_PIN);
    sampleCount++;

    static int lastSecond = -1;
    int elapsed = (millis() - phase_start) / 1000;
    if (elapsed != lastSecond && elapsed < 5) {
      Serial.print("  "); Serial.print(5 - elapsed); Serial.println(" seconds remaining...");
      lastSecond = elapsed;
    }

    if (millis() - phase_start >= 5000) {
      int avgFlat = sumIndex / sampleCount;
      Serial.println("");
      Serial.println("--- FLAT reading complete ---");
      Serial.print("FLEX_INDEX_FLAT = ");
      Serial.println(avgFlat);
      Serial.println("");
      Serial.println("Now bend the sensor FULLY.");
      Serial.println("When ready, type anything and press Send.");
      Serial.println("");
      phase = 2;
    }
    delay(10);
  }

  // Recording bent
  if (phase == 3) {
    sumIndex += analogRead(FLEX_INDEX_PIN);
    sampleCount++;

    static int lastSecond2 = -1;
    int elapsed = (millis() - phase_start) / 1000;
    if (elapsed != lastSecond2 && elapsed < 5) {
      Serial.print("  "); Serial.print(5 - elapsed); Serial.println(" seconds remaining...");
      lastSecond2 = elapsed;
    }

    if (millis() - phase_start >= 5000) {
      int avgBent = sumIndex / sampleCount;
      Serial.println("");
      Serial.println("--- BENT reading complete ---");
      Serial.print("FLEX_INDEX_BENT = ");
      Serial.println(avgBent);
      Serial.println("");
      Serial.println("================================");
      Serial.println("  Calibration complete!");
      Serial.println("  Copy these into glove_firmware.ino");
      Serial.println("================================");
      phase = 4;
    }
    delay(10);
  }
}