// Combined ESP32 Firmware: 12x Voltage Dividers + 24x NTCs (9x ADS1115 across 3
// I2C Buses) + Wi-Fi JSON API
//
// I2C Bus Architecture:
//   Bus 0 (Hardware Wire,  GPIO21=SDA, GPIO22=SCL): 3x ADS1115 (0x48, 0x49,
//   0x4A) -> 12 Voltage channels (CH0..CH11) Bus 1 (Hardware Wire1, GPIO25=SDA,
//   GPIO26=SCL): 4x ADS1115 (0x48..0x4B)       -> 16 NTC channels (NTC0..NTC15)
//   Bus 2 (Software BitBang,GPIO18=SDA, GPIO19=SCL): 2x ADS1115 (0x48, 0x49) ->
//   8 NTC channels (NTC16..NTC23)
//
// Self-contained drivers (no external ADS1115 or SoftWire libraries required).
// Serves JSON telemetry over Wi-Fi at: http://<ESP32-IP>/api/telemetry

#include <Arduino.h>
#include <Preferences.h>
#include <WebServer.h>
#include <WiFi.h>
#include <Wire.h>
#include <math.h>

// ===================== WIFI CONFIGURATION =====================
const char *WIFI_SSID = "YOGA";      // <-- Replace with your Wi-Fi name
const char *WIFI_PASS = "12345678"; // <-- Replace with your Wi-Fi password

// Fallback SoftAP if router Wi-Fi is unavailable (connect PC to this Wi-Fi &
// use http://192.168.4.1)
const char *AP_SSID = "ESP32-Battery-Monitor";
const char *AP_PASS = "12345678";
// ==============================================================

// ===================== PIN & BUS CONFIG =======================
const int BUS0_SDA = 21, BUS0_SCL = 22; // Hardware Wire  (Voltage: 3 boards)
const int BUS1_SDA = 25, BUS1_SCL = 26; // Hardware Wire1 (NTC 0..15: 4 boards)
const int BUS2_SDA = 18, BUS2_SCL = 19; // Software I2C   (NTC 16..23: 2 boards)

const uint8_t VOLT_ADDRS[3] = {0x48, 0x49, 0x4A};
const uint8_t NTC1_ADDRS[4] = {0x48, 0x49, 0x4A, 0x4B};
const uint8_t NTC2_ADDRS[2] = {0x48, 0x49};
// ==============================================================

// ===================== VOLTAGE DIVIDER CONFIG =================
const uint8_t N_VOLT_CH = 12;
const float R_TOP[12] = {
    328600.0f, 333200.0f, 326800.0f, 330400.0f, // ADC1 (0x48)
    328200.0f, 329800.0f, 332300.0f, 326900.0f, // ADC2 (0x49)
    328200.0f, 328700.0f, 329100.0f, 328300.0f  // ADC3 (0x4A)
};
const float R_BOT[12] = {9900.0f, 9900.0f, 9850.0f, 9850.0f, 9900.0f, 9900.0f,
                         9930.0f, 9910.0f, 9900.0f, 9900.0f, 9920.0f, 9910.0f};
// ==============================================================

// ===================== NTC THERMISTOR CONFIG ==================
const uint8_t N_NTC_CH = 24;
const float NTC_VREF_V = 2.495f;   // TL431 TP1 voltage
const float NTC_R_FIXED = 6800.0f; // 6.8k pull-up resistor
const float NTC_R25 = 10000.0f;    // 10k NTC @ 25 C
const float NTC_B = 3950.0f;       // Beta constant
// ==============================================================

// ===================== SAMPLING & STATE =======================
const uint16_t VOLT_PGA_BITS = 0x0400; // +/-2.048 V
const float VOLT_PGA_FS = 2.048f;
const uint16_t NTC_PGA_BITS =
    0x0200; // +/-4.096 V (covers 0..2.495 V + open-circuit)
const float NTC_PGA_FS = 4.096f;
const uint16_t RATE_BITS = 0x0080; // 128 SPS (~7.8 ms/conversion)
const uint8_t N_AVG = 4;
const uint32_t SAMPLE_MS = 1000;

WebServer server(80);
Preferences prefs;

struct VoltCal {
  float gain;
  float offsetV;
  bool calibrated;
};
VoltCal voltCal[12];

bool voltBoardOk[3] = {false, false, false};
bool ntc1BoardOk[4] = {false, false, false};
bool ntc2BoardOk[2] = {false, false};

float voltVal[12] = {0};
float prevVoltVal[12] = {0};
String voltStat[12];

float ntcVal[24] = {0};
float prevNtcVal[24] = {0};
float ntcVolt[24] = {0};
String ntcStat[24];

uint32_t packetSeq = 0;
uint32_t lastSampleMs = 0;
// ==============================================================

// ==============================================================
//  SELF-CONTAINED SOFTWARE I2C DRIVER (BUS 2: GPIO18 / GPIO19)
// ==============================================================
class SoftI2CBus {
public:
  int sda, scl;
  void begin(int sdaPin, int sclPin) {
    sda = sdaPin;
    scl = sclPin;
    pinMode(sda, INPUT_PULLUP);
    pinMode(scl, INPUT_PULLUP);
  }

  inline void halfDelay() { delayMicroseconds(5); } // ~100 kHz

  inline void sdaLow() {
    pinMode(sda, OUTPUT);
    digitalWrite(sda, LOW);
  }
  inline void sdaHigh() { pinMode(sda, INPUT_PULLUP); }
  inline void sclLow() {
    pinMode(scl, OUTPUT);
    digitalWrite(scl, LOW);
  }
  inline void sclHigh() {
    pinMode(scl, INPUT_PULLUP);
    uint32_t t0 = micros();
    while (digitalRead(scl) == LOW && (micros() - t0 < 2000)) {
    } // clock stretch guard
  }

  void start() {
    sdaHigh();
    sclHigh();
    halfDelay();
    sdaLow();
    halfDelay();
    sclLow();
    halfDelay();
  }

  void stop() {
    sdaLow();
    halfDelay();
    sclHigh();
    halfDelay();
    sdaHigh();
    halfDelay();
  }

  bool writeByte(uint8_t b) {
    for (uint8_t i = 0; i < 8; i++) {
      if (b & 0x80)
        sdaHigh();
      else
        sdaLow();
      halfDelay();
      sclHigh();
      halfDelay();
      sclLow();
      b <<= 1;
    }
    sdaHigh();
    halfDelay();
    sclHigh();
    halfDelay();
    bool ack = (digitalRead(sda) == LOW);
    sclLow();
    halfDelay();
    return ack;
  }

  uint8_t readByte(bool sendAck) {
    uint8_t b = 0;
    sdaHigh();
    for (uint8_t i = 0; i < 8; i++) {
      b <<= 1;
      halfDelay();
      sclHigh();
      halfDelay();
      if (digitalRead(sda))
        b |= 1;
      sclLow();
    }
    if (sendAck)
      sdaLow();
    else
      sdaHigh();
    halfDelay();
    sclHigh();
    halfDelay();
    sclLow();
    sdaHigh();
    return b;
  }

  bool ping(uint8_t addr) {
    start();
    bool ack = writeByte((addr << 1) | 0x00);
    stop();
    return ack;
  }

  bool writeReg16(uint8_t addr, uint8_t reg, uint16_t val) {
    start();
    if (!writeByte((addr << 1) | 0x00)) {
      stop();
      return false;
    }
    if (!writeByte(reg)) {
      stop();
      return false;
    }
    if (!writeByte((uint8_t)(val >> 8))) {
      stop();
      return false;
    }
    if (!writeByte((uint8_t)(val & 0xFF))) {
      stop();
      return false;
    }
    stop();
    return true;
  }

  bool readReg16(uint8_t addr, uint8_t reg, uint16_t &outVal) {
    start();
    if (!writeByte((addr << 1) | 0x00)) {
      stop();
      return false;
    }
    if (!writeByte(reg)) {
      stop();
      return false;
    }
    stop();
    delayMicroseconds(10);
    start();
    if (!writeByte((addr << 1) | 0x01)) {
      stop();
      return false;
    }
    uint8_t hi = readByte(true);
    uint8_t lo = readByte(false);
    stop();
    outVal = ((uint16_t)hi << 8) | lo;
    return true;
  }
};

SoftI2CBus softBus;

// ==============================================================
//  UNIFIED ADS1115 HELPERS (HW WIRE, HW WIRE1, SW BUS)
// ==============================================================
bool hwPing(TwoWire &bus, uint8_t addr) {
  bus.beginTransmission(addr);
  return (bus.endTransmission() == 0);
}

bool hwReadAds(TwoWire &bus, uint8_t addr, uint8_t pin, uint16_t pgaBits,
               int16_t &outRaw) {
  uint16_t cfg = 0x8000 | ((uint16_t)(0x04 + pin) << 12) | pgaBits | 0x0100 |
                 RATE_BITS | 0x0003;
  bus.beginTransmission(addr);
  bus.write(0x01);
  bus.write((uint8_t)(cfg >> 8));
  bus.write((uint8_t)(cfg & 0xFF));
  if (bus.endTransmission() != 0)
    return false;

  uint32_t t0 = millis();
  while (millis() - t0 < 25) {
    delay(2);
    bus.beginTransmission(addr);
    bus.write(0x01);
    if (bus.endTransmission() == 0 && bus.requestFrom(addr, (uint8_t)2) == 2) {
      uint16_t st = ((uint16_t)bus.read() << 8) | bus.read();
      if (st & 0x8000)
        break;
    }
  }
  bus.beginTransmission(addr);
  bus.write(0x00);
  if (bus.endTransmission() != 0)
    return false;
  if (bus.requestFrom(addr, (uint8_t)2) != 2)
    return false;
  outRaw = (int16_t)(((uint16_t)bus.read() << 8) | bus.read());
  return true;
}

bool swReadAds(SoftI2CBus &bus, uint8_t addr, uint8_t pin, uint16_t pgaBits,
               int16_t &outRaw) {
  uint16_t cfg = 0x8000 | ((uint16_t)(0x04 + pin) << 12) | pgaBits | 0x0100 |
                 RATE_BITS | 0x0003;
  if (!bus.writeReg16(addr, 0x01, cfg))
    return false;
  uint32_t t0 = millis();
  while (millis() - t0 < 25) {
    delay(2);
    uint16_t st = 0;
    if (bus.readReg16(addr, 0x01, st) && (st & 0x8000))
      break;
  }
  uint16_t raw = 0;
  if (!bus.readReg16(addr, 0x00, raw))
    return false;
  outRaw = (int16_t)raw;
  return true;
}

// ==============================================================
//  CALIBRATION LOAD & BUS SCANNING
// ==============================================================
void loadVoltageCal() {
  prefs.begin("vcal", true);
  for (uint8_t ch = 0; ch < N_VOLT_CH; ch++) {
    char key[8];
    snprintf(key, sizeof(key), "c%u", ch);
    if (prefs.getBytesLength(key) == sizeof(VoltCal)) {
      prefs.getBytes(key, &voltCal[ch], sizeof(VoltCal));
      if (isnan(voltCal[ch].gain) || voltCal[ch].gain <= 0.1f) {
        voltCal[ch] = {1.0f, 0.0f, false};
      }
    } else {
      voltCal[ch] = {1.0f, 0.0f, false};
    }
  }
  prefs.end();
}

void scanAllBuses() {
  Serial.println("\n--- Scanning 3 I2C Buses (9 ADS1115 Boards) ---");
  for (uint8_t i = 0; i < 3; i++) {
    voltBoardOk[i] = hwPing(Wire, VOLT_ADDRS[i]);
    Serial.printf("  Bus0 [Wire  21/22] Volt ADC%u (0x%02X): %s\n", i + 1,
                  VOLT_ADDRS[i], voltBoardOk[i] ? "OK" : "MISSING");
  }
  for (uint8_t i = 0; i < 4; i++) {
    ntc1BoardOk[i] = hwPing(Wire1, NTC1_ADDRS[i]);
    Serial.printf("  Bus1 [Wire1 25/26] NTC  ADC%u (0x%02X): %s\n", i + 1,
                  NTC1_ADDRS[i], ntc1BoardOk[i] ? "OK" : "MISSING");
  }
  for (uint8_t i = 0; i < 2; i++) {
    ntc2BoardOk[i] = softBus.ping(NTC2_ADDRS[i]);
    Serial.printf("  Bus2 [Soft  18/19] NTC  ADC%u (0x%02X): %s\n", i + 5,
                  NTC2_ADDRS[i], ntc2BoardOk[i] ? "OK" : "MISSING");
  }
  Serial.println("-----------------------------------------------");
}

// ==============================================================
//  TELEMETRY SAMPLING
// ==============================================================
float ntcVoltsToTempC(float v) {
  if (v <= 0.04f || v >= NTC_VREF_V - 0.04f)
    return NAN;
  float r = NTC_R_FIXED * v / (NTC_VREF_V - v);
  if (r <= 0.0f)
    return NAN;
  float invT = (1.0f / 298.15f) + (logf(r / NTC_R25) / NTC_B);
  return (1.0f / invT) - 273.15f;
}

void sampleAllSensors() {
  packetSeq++;

  // 1. Read 12 Voltage Channels (Bus 0)
  for (uint8_t ch = 0; ch < N_VOLT_CH; ch++) {
    prevVoltVal[ch] = voltVal[ch];
    uint8_t b = ch / 4, p = ch % 4;
    if (!voltBoardOk[b]) {
      voltVal[ch] = 0.0f;
      voltStat[ch] = "OFFLINE";
      continue;
    }
    int16_t raw = 0;
    if (!hwReadAds(Wire, VOLT_ADDRS[b], p, VOLT_PGA_BITS, raw)) {
      voltBoardOk[b] = false;
      voltVal[ch] = 0.0f;
      voltStat[ch] = "I2C_ERR";
      continue;
    }
    long sum = 0;
    int16_t minR = 32767, maxR = -32768;
    for (uint8_t k = 0; k < N_AVG; k++) {
      hwReadAds(Wire, VOLT_ADDRS[b], p, VOLT_PGA_BITS, raw);
      sum += raw;
      if (raw < minR)
        minR = raw;
      if (raw > maxR)
        maxR = raw;
    }
    float lsb = VOLT_PGA_FS / 32768.0f;
    float vPin = (sum / (float)N_AVG) * lsb;
    if (vPin < 0.0f)
      vPin = 0.0f;
    float spreadMv = (maxR - minR) * lsb * 1000.0f;

    float scale = (R_TOP[ch] + R_BOT[ch]) / R_BOT[ch];
    float vCal = voltCal[ch].gain * (vPin * scale) + voltCal[ch].offsetV;
    if (vPin < 0.01f)
      vCal = 0.0f;

    voltVal[ch] = vCal;
    if (maxR >= 32700)
      voltStat[ch] = "SATURATED";
    else if (spreadMv > 25)
      voltStat[ch] = "NOISY";
    else if (vPin < 0.01f)
      voltStat[ch] = "IDLE";
    else
      voltStat[ch] = "OK";
  }

  // 2. Read 24 NTC Channels (Bus 1: 0..15, Bus 2: 16..23)
  for (uint8_t ch = 0; ch < N_NTC_CH; ch++) {
    prevNtcVal[ch] = ntcVal[ch];
    bool isSoft = (ch >= 16);
    uint8_t b = isSoft ? ((ch - 16) / 4) : (ch / 4);
    uint8_t p = ch % 4;
    bool online = isSoft ? ntc2BoardOk[b] : ntc1BoardOk[b];
    uint8_t addr = isSoft ? NTC2_ADDRS[b] : NTC1_ADDRS[b];

    if (!online) {
      ntcVal[ch] = 0.0f;
      ntcVolt[ch] = 0.0f;
      ntcStat[ch] = "OFFLINE";
      continue;
    }

    int16_t raw = 0;
    bool ok = isSoft ? swReadAds(softBus, addr, p, NTC_PGA_BITS, raw)
                     : hwReadAds(Wire1, addr, p, NTC_PGA_BITS, raw);
    if (!ok) {
      if (isSoft)
        ntc2BoardOk[b] = false;
      else
        ntc1BoardOk[b] = false;
      ntcVal[ch] = 0.0f;
      ntcStat[ch] = "I2C_ERR";
      continue;
    }

    long sum = 0;
    for (uint8_t k = 0; k < N_AVG; k++) {
      if (isSoft)
        swReadAds(softBus, addr, p, NTC_PGA_BITS, raw);
      else
        hwReadAds(Wire1, addr, p, NTC_PGA_BITS, raw);
      sum += raw;
    }
    float v = (sum / (float)N_AVG) * (NTC_PGA_FS / 32768.0f);
    if (v < 0.0f)
      v = 0.0f;
    ntcVolt[ch] = v;

    if (v > NTC_VREF_V + 0.15f) {
      ntcVal[ch] = 0.0f;
      ntcStat[ch] = "OVER_VREF";
    } else if (v >= NTC_VREF_V - 0.05f) {
      ntcVal[ch] = 0.0f;
      ntcStat[ch] = "OPEN";
    } else if (v <= 0.05f) {
      ntcVal[ch] = 0.0f;
      ntcStat[ch] = "SHORT";
    } else {
      float tC = ntcVoltsToTempC(v);
      if (isnan(tC) || tC < -20.0f || tC > 150.0f) {
        ntcVal[ch] = 0.0f;
        ntcStat[ch] = "OUT_OF_RANGE";
      } else {
        ntcVal[ch] = tC;
        ntcStat[ch] = "OK";
      }
    }
  }
}

// ==============================================================
//  HTTP JSON API (CORS-ENABLED FOR DASHBOARD)
// ==============================================================
void sendCorsHeaders() {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
  server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
}

void handleTelemetry() {
  sendCorsHeaders();

  uint8_t onlineBoards = 0;
  for (int i = 0; i < 3; i++)
    if (voltBoardOk[i])
      onlineBoards++;
  for (int i = 0; i < 4; i++)
    if (ntc1BoardOk[i])
      onlineBoards++;
  for (int i = 0; i < 2; i++)
    if (ntc2BoardOk[i])
      onlineBoards++;

  float packV = 0.0f, maxT = -999.0f, sumT = 0.0f, peakDtDt = 0.0f;
  uint8_t validTCount = 0;
  for (uint8_t i = 0; i < N_VOLT_CH; i++) {
    if (voltStat[i] == "OK")
      packV += voltVal[i];
  }
  for (uint8_t i = 0; i < N_NTC_CH; i++) {
    if (ntcStat[i] == "OK") {
      sumT += ntcVal[i];
      validTCount++;
      if (ntcVal[i] > maxT)
        maxT = ntcVal[i];
      float dt = (ntcVal[i] - prevNtcVal[i]) / (SAMPLE_MS / 1000.0f);
      if (packetSeq > 1 && dt > peakDtDt)
        peakDtDt = dt;
    }
  }
  float meanT = (validTCount > 0) ? (sumT / validTCount) : 0.0f;
  if (validTCount == 0)
    maxT = 0.0f;

  // Deterministic status classification matching config.py thresholds
  int statusCode = 0;
  const char *statusText = "Normal";
  int risk = 5;
  if (maxT >= 65.0f || peakDtDt >= 3.0f) {
    statusCode = 3;
    statusText = "Critical Thermal Runaway";
    risk = 92;
  } else if (maxT >= 55.0f || peakDtDt >= 1.0f) {
    statusCode = 2;
    statusText = "Pre-Runaway Warning";
    risk = 68;
  } else if (validTCount > 1 && (maxT - meanT) >= 6.0f) {
    statusCode = 1;
    statusText = "Thermal Stress";
    risk = 38;
  }

  String json = "{";
  json += "\"seq\":" + String(packetSeq) + ",";
  json += "\"uptime_ms\":" + String(millis()) + ",";
  json += "\"boards_online\":" + String(onlineBoards) + ",";
  json += "\"boards_total\":9,";
  json += "\"pack_v\":" + String(packV, 3) + ",";
  json += "\"max_temp\":" + String(maxT, 2) + ",";
  json += "\"mean_temp\":" + String(meanT, 2) + ",";
  json += "\"peak_dt_dt\":" + String(peakDtDt, 3) + ",";
  json += "\"risk_score\":" + String(risk) + ",";
  json += "\"status_code\":" + String(statusCode) + ",";
  json += "\"status_text\":\"" + String(statusText) + "\",";

  json += "\"voltages\":[";
  for (uint8_t i = 0; i < N_VOLT_CH; i++) {
    if (i)
      json += ",";
    json += "{\"ch\":" + String(i) + ",\"v\":" + String(voltVal[i], 3) +
            ",\"status\":\"" + voltStat[i] + "\"}";
  }
  json += "],";

  json += "\"ntcs\":[";
  for (uint8_t i = 0; i < N_NTC_CH; i++) {
    if (i)
      json += ",";
    json += "{\"ch\":" + String(i) + ",\"t\":" + String(ntcVal[i], 2) +
            ",\"v\":" + String(ntcVolt[i], 3) + ",\"status\":\"" + ntcStat[i] +
            "\"}";
  }
  json += "]}";

  server.send(200, "application/json", json);
}

void handleScan() {
  sendCorsHeaders();
  scanAllBuses();
  handleTelemetry();
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== ESP32 Combined 12-Volt + 24-NTC Wi-Fi Telemetry ===");

  loadVoltageCal();

  Wire.begin(BUS0_SDA, BUS0_SCL, 100000);  // Bus 0: Voltage
  Wire1.begin(BUS1_SDA, BUS1_SCL, 100000); // Bus 1: NTC 0..15
  softBus.begin(BUS2_SDA, BUS2_SCL);       // Bus 2: NTC 16..23
  scanAllBuses();

  // Wi-Fi Connection with AP fallback
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.printf("Connecting to Wi-Fi '%s'", WIFI_SSID);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 10000) {
    delay(400);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("[WIFI OK] Dashboard URL Endpoint: http://");
    Serial.print(WiFi.localIP());
    Serial.println("/api/telemetry");
  } else {
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASS);
    Serial.printf("[WIFI AP] Router unavailable. Connect to '%s' (pass: %s)\n",
                  AP_SSID, AP_PASS);
    Serial.print("[WIFI AP] Endpoint: http://");
    Serial.print(WiFi.softAPIP());
    Serial.println("/api/telemetry");
  }

  server.on("/api/telemetry", HTTP_GET, handleTelemetry);
  server.on("/api/scan", HTTP_GET, handleScan);
  server.on("/api/telemetry", HTTP_OPTIONS, []() {
    sendCorsHeaders();
    server.send(204);
  });
  server.begin();
}

void loop() {
  server.handleClient();

  if (millis() - lastSampleMs >= SAMPLE_MS) {
    lastSampleMs = millis();
    sampleAllSensors();

    // Compact Serial Monitor summary
    uint8_t okV = 0, okT = 0;
    for (int i = 0; i < N_VOLT_CH; i++)
      if (voltStat[i] == "OK")
        okV++;
    for (int i = 0; i < N_NTC_CH; i++)
      if (ntcStat[i] == "OK")
        okT++;
    Serial.printf("[#%lu] Active Volt: %u/12 | Valid NTC: %u/24 | IP: %s\n",
                  packetSeq, okV, okT,
                  (WiFi.status() == WL_CONNECTED)
                      ? WiFi.localIP().toString().c_str()
                      : WiFi.softAPIP().toString().c_str());
  }
}
