// ESP32 + 3x ADS1115 (12-Channel Voltage Calibrator & Reader)
//
// Simple Workflow (Serial Monitor @ 115200 baud):
//   1. At startup, enter the actual DC cell voltage from your multimeter ONCE (e.g., 3.852) + Enter.
//   2. Connect that cell to each channel one by one (in any order).
//   3. When a stable voltage is detected on a channel, it automatically calibrates,
//      saves it to ESP32 flash, and prints the measured calibrated voltage.
//   4. Touch any already-calibrated channel anytime to view its live calibrated voltage.
//   (Type 'r' + Enter anytime to re-enter voltage and recalibrate.)

#include <Arduino.h>
#include <Wire.h>
#include <Preferences.h>
#include <math.h>

// ===================== HARDWARE CONFIG =====================
const int     SDA_PIN        = 21;
const int     SCL_PIN        = 22;
const uint8_t NUM_BOARDS     = 3;
const uint8_t BOARD_ADDRS[3] = { 0x48, 0x49, 0x4A }; // ADDR: GND, VDD, SDA
const uint8_t TOTAL_CH       = 12;

// Multimeter-measured divider resistors (ohms):
const float R_TOP[12] = {
  328600.0f, 333200.0f, 326800.0f, 330400.0f,  // ADC1 (0x48): CH0..CH3
  328200.0f, 329800.0f, 332300.0f, 326900.0f,  // ADC2 (0x49): CH4..CH7
  328200.0f, 328700.0f, 329100.0f, 328300.0f   // ADC3 (0x4A): CH8..CH11
};

const float R_BOT[12] = {
  9900.0f,   9900.0f,   9850.0f,   9850.0f,    // ADC1 (0x48): CH0..CH3
  9900.0f,   9900.0f,   9930.0f,   9910.0f,    // ADC2 (0x49): CH4..CH7
  9900.0f,   9900.0f,   9920.0f,   9910.0f     // ADC3 (0x4A): CH8..CH11
};

// ADS1115 settings: +/-2.048 V PGA (covers up to ~69 V with 34x divider), 64 SPS
const uint16_t PGA_BITS        = 0x0400; // +/-2.048 V
const float    PGA_FULL_SCALE  = 2.048f;
const uint16_t DATA_RATE_BITS  = 0x0060; // 64 SPS (~15.6 ms/conversion)

const float    DETECT_PIN_V    = 0.025f; // Pin V >= 25 mV (~0.85 V input) = cell connected
const float    RELEASE_PIN_V   = 0.015f; // Pin V < 15 mV = cell disconnected
const float    STABLE_SPREAD_V = 0.012f; // Max spread (12 mV) allowed to accept a stable capture
const uint8_t  CAL_SAMPLES     = 20;     // Samples averaged when calibrating a channel
// ===========================================================

struct ChannelCal {
  float gain;     // Slope correction on top of nominal divider ratio
  float offsetV;  // Zero offset in Volts
  bool  done;     // Calibrated in this session?
};

ChannelCal  cal[12];
float       zeroUncal[12] = { 0 };
bool        boardOnline[3] = { false, false, false };
float       refVoltage = 0.0f;
uint8_t     calibratedCount = 0;
uint8_t     totalOnlineCh = 0;
bool        allDonePrinted = false;
Preferences prefs;
String      rxBuf = "";

// ---- ADS1115 I2C Driver ----
bool i2cPing(uint8_t addr) {
  Wire.beginTransmission(addr);
  return (Wire.endTransmission() == 0);
}

bool readRaw(uint8_t addr, uint8_t pin, int16_t &outRaw) {
  uint16_t cfg = 0x8000 | ((uint16_t)(0x04 + pin) << 12) | PGA_BITS | 0x0100 | DATA_RATE_BITS | 0x0003;
  Wire.beginTransmission(addr);
  Wire.write(0x01);
  Wire.write((uint8_t)(cfg >> 8));
  Wire.write((uint8_t)(cfg & 0xFF));
  if (Wire.endTransmission() != 0) return false;

  uint32_t t0 = millis();
  while (millis() - t0 < 100) {
    delay(3);
    Wire.beginTransmission(addr);
    Wire.write(0x01);
    if (Wire.endTransmission() == 0 && Wire.requestFrom(addr, (uint8_t)2) == 2) {
      uint16_t st = ((uint16_t)Wire.read() << 8) | Wire.read();
      if (st & 0x8000) break;
    }
  }

  Wire.beginTransmission(addr);
  Wire.write(0x00);
  if (Wire.endTransmission() != 0) return false;
  if (Wire.requestFrom(addr, (uint8_t)2) != 2) return false;

  outRaw = (int16_t)(((uint16_t)Wire.read() << 8) | Wire.read());
  return true;
}

float scaleOf(uint8_t ch) {
  return (R_TOP[ch] + R_BOT[ch]) / R_BOT[ch];
}

// Reads averaged pin voltage and peak-to-peak spread (in Volts)
bool readChannelAvg(uint8_t ch, uint8_t samples, float &vPin, float &spreadV, bool &saturated) {
  uint8_t b = ch / 4;
  uint8_t p = ch % 4;
  uint8_t addr = BOARD_ADDRS[b];
  if (!boardOnline[b]) return false;

  int16_t raw = 0;
  // Dummy read after mux switch
  if (!readRaw(addr, p, raw)) return false;

  long sum = 0;
  int16_t minR = 32767, maxR = -32768;
  for (uint8_t i = 0; i < samples; i++) {
    if (!readRaw(addr, p, raw)) return false;
    sum += raw;
    if (raw < minR) minR = raw;
    if (raw > maxR) maxR = raw;
  }

  float lsb = PGA_FULL_SCALE / 32768.0f;
  vPin = (sum / (float)samples) * lsb;
  if (vPin < 0.0f) vPin = 0.0f;
  spreadV = (maxR - minR) * lsb;
  saturated = (maxR >= 32700);
  return true;
}

// ---- Flash Storage ----
void saveCal(uint8_t ch) {
  char key[8];
  snprintf(key, sizeof(key), "c%u", ch);
  prefs.begin("vcal", false);
  prefs.putBytes(key, &cal[ch], sizeof(ChannelCal));
  prefs.end();
}

// ---- Clean Serial Line Reader (waits strictly for Enter, echoes keys, supports Backspace) ----
String readLineBlocking() {
  String line = "";
  while (true) {
    while (Serial.available()) {
      char c = (char)Serial.read();
      if (c == '\r' || c == '\n') {
        delay(5);
        if (Serial.available() && (Serial.peek() == '\n' || Serial.peek() == '\r')) Serial.read();
        Serial.println();
        line.trim();
        return line;
      } else if (c == '\b' || c == 127) {
        if (line.length() > 0) {
          line.remove(line.length() - 1);
          Serial.print("\b \b");
        }
      } else if (c >= 32 && c <= 126) {
        line += c;
        Serial.write(c);
      }
    }
    delay(10);
  }
}

void printSummaryTable() {
  Serial.println("\n================ CALIBRATION SUMMARY ================");
  Serial.println(" Ch   | Board (Addr) | Pin | GainTrim | Offset   | Status");
  Serial.println("------+--------------+-----+----------+----------+-------");
  for (uint8_t ch = 0; ch < TOTAL_CH; ch++) {
    uint8_t b = ch / 4;
    if (!boardOnline[b]) {
      Serial.printf(" CH%-2u | ADC%u (0x%02X)  | A%u  |      --- |      --- | OFFLINE\n",
                    ch, b + 1, BOARD_ADDRS[b], ch % 4);
    } else {
      Serial.printf(" CH%-2u | ADC%u (0x%02X)  | A%u  | %8.5f | %+6.1fmV | %s\n",
                    ch, b + 1, BOARD_ADDRS[b], ch % 4,
                    cal[ch].gain, cal[ch].offsetV * 1000.0f,
                    cal[ch].done ? "OK" : "PENDING");
    }
  }
  Serial.println("=====================================================\n");
}

void startSession() {
  // 1. Scan 3 ADS1115 boards
  uint8_t boardsFound = 0;
  totalOnlineCh = 0;
  Serial.println("\n=======================================================");
  Serial.println("  12-Channel Voltage Divider Calibration & Monitor");
  Serial.println("=======================================================");
  Serial.print("Boards: ");
  for (uint8_t b = 0; b < NUM_BOARDS; b++) {
    boardOnline[b] = i2cPing(BOARD_ADDRS[b]);
    if (boardOnline[b]) {
      boardsFound++;
      totalOnlineCh += 4;
    }
    Serial.printf("ADC%u(0x%02X)=%s%s", b + 1, BOARD_ADDRS[b],
                  boardOnline[b] ? "OK" : "MISSING",
                  (b < NUM_BOARDS - 1) ? " | " : "\n");
  }
  if (boardsFound == 0) {
    Serial.println("[ERROR] No ADS1115 boards found! Check 3V3, GND, SDA(21), SCL(22).");
  }

  // 2. Ask ONCE for the actual DC cell voltage from multimeter
  refVoltage = 0.0f;
  while (refVoltage <= 0.1f || refVoltage > 65.0f) {
    Serial.print("\nEnter actual DC cell voltage from multimeter (e.g. 3.852) and press Enter: ");
    String s = readLineBlocking();
    refVoltage = s.toFloat();
    if (refVoltage <= 0.1f || refVoltage > 65.0f) {
      Serial.println("  Invalid voltage. Enter a value between 0.2 and 65.0 Volts.");
    }
  }

  // 3. Capture 0 V baseline for all idle channels
  Serial.printf("\nReference cell voltage set to: %.3f V\n", refVoltage);
  Serial.print("Capturing 0V baseline for all channels...");
  calibratedCount = 0;
  allDonePrinted  = false;
  for (uint8_t ch = 0; ch < TOTAL_CH; ch++) {
    cal[ch].gain    = 1.0f;
    cal[ch].offsetV = 0.0f;
    cal[ch].done    = false;
    zeroUncal[ch]   = 0.0f;
    if (boardOnline[ch / 4]) {
      float vp = 0, sp = 0;
      bool sat = false;
      if (readChannelAvg(ch, 8, vp, sp, sat) && vp < RELEASE_PIN_V) {
        zeroUncal[ch] = vp * scaleOf(ch);
      }
    }
  }
  Serial.println(" done.");
  Serial.printf("\nReady! Connect your %.3f V cell to each channel one by one (hold steady ~1 sec).\n", refVoltage);
  Serial.println("(Type 'r' + Enter anytime to restart calibration with a new voltage.)\n");
}

void setup() {
  Serial.begin(115200);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}
  delay(800);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);
  startSession();
}

void loop() {
  // Allow simple 'r' + Enter to restart with a new multimeter voltage
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\r' || c == '\n') {
      rxBuf.trim();
      rxBuf.toLowerCase();
      if (rxBuf == "r") {
        Serial.println();
        rxBuf = "";
        startSession();
        return;
      }
      rxBuf = "";
    } else if (c >= 32 && c <= 126) {
      rxBuf += c;
      Serial.write(c);
    }
  }

  // Patiently scan channels one by one
  for (uint8_t ch = 0; ch < TOTAL_CH; ch++) {
    if (!boardOnline[ch / 4]) continue;

    float vPin = 0, spreadV = 0;
    bool sat = false;
    if (!readChannelAvg(ch, 2, vPin, spreadV, sat)) continue;

    if (vPin < DETECT_PIN_V) continue; // No cell connected on this channel

    // Voltage detected on `ch`!
    if (!cal[ch].done) {
      // Wait patiently for contact to settle (ignore momentary probe bounce)
      Serial.printf("Voltage detected on CH%u (ADC%u 0x%02X A%u) — hold steady...",
                    ch, (ch / 4) + 1, BOARD_ADDRS[ch / 4], ch % 4);
      delay(400);

      // Capture high-precision averaged reading
      if (!readChannelAvg(ch, CAL_SAMPLES, vPin, spreadV, sat)) {
        Serial.println(" read error, retrying...");
        continue;
      }
      if (vPin < DETECT_PIN_V) {
        Serial.println(" disconnected too early, try again.");
        continue;
      }
      if (sat) {
        Serial.println(" [ERROR] Input SATURATED (> 2.048 V at pin)!");
        continue;
      }
      if (spreadV > STABLE_SPREAD_V) {
        Serial.printf(" noisy (spread %.1f mV) — hold probes firmly...\n", spreadV * 1000.0f);
        delay(300);
        continue;
      }

      // Compute calibration from (zeroUncal -> 0V) and (vUncal -> refVoltage)
      float vUncal = vPin * scaleOf(ch);
      float denom  = vUncal - zeroUncal[ch];
      if (denom <= 0.05f) {
        Serial.println(" voltage too low, retry.");
        continue;
      }

      cal[ch].gain    = refVoltage / denom;
      cal[ch].offsetV = -cal[ch].gain * zeroUncal[ch];
      cal[ch].done    = true;
      calibratedCount++;
      saveCal(ch);

      float vCal = cal[ch].gain * vUncal + cal[ch].offsetV;
      Serial.printf(" SAVED! (%u/%u)\n", calibratedCount, totalOnlineCh);
      Serial.printf("  >>> CH%-2u (ADC%u 0x%02X A%u) | Pin: %.4f V | Uncal: %.3f V -> Calibrated: %.3f V (Gain: %.5f)\n",
                    ch, (ch / 4) + 1, BOARD_ADDRS[ch / 4], ch % 4,
                    vPin, vUncal, vCal, cal[ch].gain);

      if (calibratedCount >= totalOnlineCh && !allDonePrinted) {
        allDonePrinted = true;
        printSummaryTable();
        Serial.println("All online channels calibrated! Connect a cell to any channel to read its live voltage.\n");
      } else {
        // Wait patiently until cell is removed before moving on (prevents accidental double-trigger)
        Serial.printf("  -> Disconnect cell from CH%u when ready for the next channel...\n", ch);
        while (true) {
          delay(250);
          float checkPin = 0, checkSp = 0;
          bool checkSat = false;
          if (!readChannelAvg(ch, 2, checkPin, checkSp, checkSat) || checkPin < RELEASE_PIN_V) {
            Serial.printf("  -> CH%u clear. Waiting patiently for next channel (%u/%u done)...\n\n",
                          ch, calibratedCount, totalOnlineCh);
            break;
          }
        }
      }
    } else {
      // Already calibrated: print live calibrated voltage calmly
      if (readChannelAvg(ch, 6, vPin, spreadV, sat) && vPin >= DETECT_PIN_V) {
        float vUncal = vPin * scaleOf(ch);
        float vCal   = cal[ch].gain * vUncal + cal[ch].offsetV;
        Serial.printf("[LIVE] CH%-2u (ADC%u 0x%02X A%u) | Pin: %.4f V | Measured Voltage: %.3f V\n",
                      ch, (ch / 4) + 1, BOARD_ADDRS[ch / 4], ch % 4, vPin, vCal);
        delay(600);
      }
    }
  }

  delay(80);
}
