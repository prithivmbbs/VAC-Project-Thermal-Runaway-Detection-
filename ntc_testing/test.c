// Arduino IDE + "esp32 by Espressif Systems" board package
// (Self-contained ADS1115 I2C driver included — works directly with or without Adafruit_ADS1X15 installed)
//
// Serial monitor: 115200 baud.
// Commands:
//   's' = I2C scan (also checks if SDA/SCL are swapped on GPIO21/GPIO22)
//   'n' = Noise / stability test
//   't' = Toggle table vs compact output format

#include <Arduino.h>
#include <Wire.h>
#include <math.h>

// ---- SET THESE FROM YOUR MULTIMETER ----
const float VREF_V  = 2.495f;    // measured TL431 output (TP1), volts
const float R_FIXED = 6800.0f;   // measured value of the 6.8k pull-up resistors, ohms
// ----------------------------------------

const float    NTC_R25          = 10000.0f; // 10k NTC at 25 C
const float    NTC_B            = 3950.0f;  // B value of your NTC
const uint8_t  ADS_ADDR_DEFAULT = 0x48;     // ADDR pin to GND (auto-detects 0x48..0x4B if different)
const int      SDA_PIN_DEFAULT  = 21;       // GPIO21 -> SDA
const int      SCL_PIN_DEFAULT  = 22;       // GPIO22 -> SCL
const uint8_t  N_CH             = 4;        // CH0..CH3 -> A0..A3
const uint8_t  N_AVG            = 8;        // readings averaged per channel
const uint32_t PERIOD_MS        = 1000;     // 1 second update interval for clear visibility

// Plausible operating temperature bounds (in Celsius)
const float TEMP_MIN_VALID_C    = -20.0f;
const float TEMP_MAX_VALID_C    = 150.0f;
const float SHORT_THRESH_V      = 0.05f;    // Below 50 mV -> NTC shorted to GND
const float OPEN_MARGIN_V       = 0.05f;    // Within 50 mV of Vref -> NTC open / disconnected
const float OVER_VREF_MARGIN_V  = 0.15f;    // Above Vref + 150 mV -> TL431 fault or wrong wiring

uint8_t activeAdsAddr = ADS_ADDR_DEFAULT;
int     activeSdaPin  = SDA_PIN_DEFAULT;
int     activeSclPin  = SCL_PIN_DEFAULT;
bool    detailedView  = true;

// Self-contained ADS1115 register driver (GAIN_ONE = +/-4.096V, 128 SPS)
struct DirectADS1115 {
  uint8_t addr = 0x48;

  bool begin(uint8_t i2cAddr) {
    addr = i2cAddr;
    Wire.beginTransmission(addr);
    return (Wire.endTransmission() == 0);
  }

  int16_t readADC_SingleEnded(uint8_t channel) {
    if (channel > 3) return 0;
    // Config register (0x01):
    // Bit 15:    1   = Start single conversion
    // Bits 14-12: 100 + channel (Single-ended AIN0..AIN3 vs GND)
    // Bits 11-9: 001 = PGA +/-4.096V (GAIN_ONE, 1 LSB = 0.125 mV)
    // Bit 8:     1   = Single-shot mode
    // Bits 7-5:  100 = 128 SPS
    // Bits 4-0:  00011 = Disable comparator
    uint16_t config = 0x8000 | ((uint16_t)(0x04 + channel) << 12) | 0x0200 | 0x0100 | 0x0080 | 0x0003;

    Wire.beginTransmission(addr);
    Wire.write(0x01); // Config register pointer
    Wire.write((uint8_t)(config >> 8));
    Wire.write((uint8_t)(config & 0xFF));
    if (Wire.endTransmission() != 0) return -32768;

    // Wait for conversion at 128 SPS (~7.8 ms + margin) via OS bit polling
    uint32_t tStart = millis();
    while (millis() - tStart < 25) {
      delay(2);
      Wire.beginTransmission(addr);
      Wire.write(0x01);
      if (Wire.endTransmission() == 0 && Wire.requestFrom(addr, (uint8_t)2) == 2) {
        uint16_t status = ((uint16_t)Wire.read() << 8) | Wire.read();
        if (status & 0x8000) break; // Conversion complete
      }
    }

    Wire.beginTransmission(addr);
    Wire.write(0x00); // Conversion register pointer
    if (Wire.endTransmission() != 0) return -32768;
    if (Wire.requestFrom(addr, (uint8_t)2) != 2) return -32768;

    uint16_t raw = ((uint16_t)Wire.read() << 8) | Wire.read();
    return (int16_t)raw;
  }

  float computeVolts(int16_t counts) {
    // GAIN_ONE (+/-4.096V full-scale across 32768 counts)
    return counts * (4.096f / 32768.0f);
  }
} ads;

enum ChannelStatus {
  STATUS_OK = 0,
  STATUS_I2C_READ_ERR,
  STATUS_SHORT_GND,
  STATUS_OPEN_NTC,
  STATUS_OVER_VREF,
  STATUS_OUT_OF_RANGE,
  STATUS_UNSTABLE_FLOATING
};

struct ChannelReading {
  uint8_t       ch;
  int16_t       rawAvg;
  float         volts;
  float         spreadMv;   // max - min across N_AVG samples (detects floating pin / missing 100nF cap)
  float         resistance; // calculated NTC resistance in ohms
  float         tempC;
  ChannelStatus status;
};

const char* statusName(ChannelStatus st) {
  switch (st) {
    case STATUS_OK:                return "OK";
    case STATUS_I2C_READ_ERR:      return "ERR: I2C/ADS1115 READ FAIL";
    case STATUS_SHORT_GND:         return "ERR: SHORT TO GND";
    case STATUS_OPEN_NTC:          return "ERR: OPEN / NTC DISCONNECTED";
    case STATUS_OVER_VREF:         return "ERR: V > VREF (CHECK TL431)";
    case STATUS_OUT_OF_RANGE:      return "ERR: TEMP OUT OF RANGE";
    case STATUS_UNSTABLE_FLOATING: return "WARN: NOISY / FLOATING";
    default:                       return "UNKNOWN";
  }
}

const char* statusHint(ChannelStatus st) {
  switch (st) {
    case STATUS_OK:
      return "Normal operation";
    case STATUS_I2C_READ_ERR:
      return "ADS1115 stopped responding on I2C (check SDA=21, SCL=22, VDD=3V3, GND)";
    case STATUS_SHORT_GND:
      return "Voltage ~0V: NTC or A-pin shorted to GND, or 6.8k resistor disconnected from TP1 (Vref)";
    case STATUS_OPEN_NTC:
      return "Voltage ~Vref: NTC thermistor missing/broken, or NTC ground leg disconnected";
    case STATUS_OVER_VREF:
      return "Voltage > 2.495V: Check TL431 wiring (K=1, A=2, REF=3) & 330 ohm resistor to 5V";
    case STATUS_OUT_OF_RANGE:
      return "Check resistor values (6.8k pull-up, 10k NTC, 1k series filter) or B-constant";
    case STATUS_UNSTABLE_FLOATING:
      return "High sample spread (>30mV): ADS1115 input A-pin may be floating or 100nF cap disconnected";
    default:
      return "";
  }
}

// Divider: Vref (2.495V) -- 6.8k -- node -- 10k NTC -- GND (measured via 1k + 100nF RC filter)
float calcResistance(float v) {
  if (v <= 0.0001f || v >= VREF_V) return -1.0f;
  return R_FIXED * v / (VREF_V - v);
}

float calcTempC(float r) {
  if (r <= 0.0f) return NAN;
  float invT = (1.0f / 298.15f) + (logf(r / NTC_R25) / NTC_B);
  if (invT <= 0.0f) return NAN;
  return (1.0f / invT) - 273.15f;
}

bool isAdsConnected() {
  Wire.beginTransmission(activeAdsAddr);
  return (Wire.endTransmission() == 0);
}

ChannelReading readChannel(uint8_t ch) {
  ChannelReading res;
  res.ch = ch;
  res.rawAvg = 0;
  res.volts = 0.0f;
  res.spreadMv = 0.0f;
  res.resistance = -1.0f;
  res.tempC = NAN;
  res.status = STATUS_OK;

  if (!isAdsConnected()) {
    res.status = STATUS_I2C_READ_ERR;
    return res;
  }

  // Dummy read after mux switch to allow ADS1115 input to settle
  ads.readADC_SingleEnded(ch);

  long sum = 0;
  int16_t minRaw = 32767;
  int16_t maxRaw = -32768;

  for (uint8_t i = 0; i < N_AVG; i++) {
    int16_t raw = ads.readADC_SingleEnded(ch);
    sum += raw;
    if (raw < minRaw) minRaw = raw;
    if (raw > maxRaw) maxRaw = raw;
  }

  res.rawAvg = (int16_t)(sum / N_AVG);
  res.volts = ads.computeVolts(res.rawAvg);
  if (res.volts < 0.0f) res.volts = 0.0f; // clamp slight negative single-ended offset

  float minV = ads.computeVolts(minRaw);
  float maxV = ads.computeVolts(maxRaw);
  res.spreadMv = (maxV - minV) * 1000.0f;

  // Fault classification for this channel
  if (res.volts > VREF_V + OVER_VREF_MARGIN_V) {
    res.status = STATUS_OVER_VREF;
    return res;
  }
  if (res.volts >= VREF_V - OPEN_MARGIN_V) {
    res.status = STATUS_OPEN_NTC;
    return res;
  }
  if (res.volts <= SHORT_THRESH_V) {
    res.status = STATUS_SHORT_GND;
    return res;
  }

  res.resistance = calcResistance(res.volts);
  res.tempC = calcTempC(res.resistance);

  if (isnan(res.tempC) || res.tempC < TEMP_MIN_VALID_C || res.tempC > TEMP_MAX_VALID_C) {
    res.status = STATUS_OUT_OF_RANGE;
    return res;
  }

  if (res.spreadMv > 30.0f) {
    res.status = STATUS_UNSTABLE_FLOATING;
    return res;
  }

  res.status = STATUS_OK;
  return res;
}

uint8_t scanBusOnPins(int sdaPin, int sclPin, bool verbose) {
  Wire.end();
  pinMode(sdaPin, INPUT_PULLUP);
  pinMode(sclPin, INPUT_PULLUP);
  delay(5);
  int sdaLevel = digitalRead(sdaPin);
  int sclLevel = digitalRead(sclPin);

  Wire.begin(sdaPin, sclPin);
  Wire.setClock(100000);

  if (verbose) {
    Serial.printf("\n--- I2C Bus Scan (SDA=GPIO%d [idle=%s], SCL=GPIO%d [idle=%s]) ---\n",
                  sdaPin, sdaLevel ? "HIGH" : "LOW",
                  sclPin, sclLevel ? "HIGH" : "LOW");
    if (!sdaLevel || !sclLevel) {
      Serial.println("  [WARN] I2C line stuck LOW! Check if 3V3 is connected to ADS1115 VDD or if SDA/SCL is shorted to GND.");
    }
  }

  uint8_t foundAddr = 0;
  uint8_t count = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      if (verbose) {
        Serial.printf("  Found device at 0x%02X", a);
        if (a == 0x48) Serial.print(" (ADS1115 - ADDR to GND)");
        else if (a == 0x49) Serial.print(" (ADS1115 - ADDR to VDD)");
        else if (a == 0x4A) Serial.print(" (ADS1115 - ADDR to SDA)");
        else if (a == 0x4B) Serial.print(" (ADS1115 - ADDR to SCL)");
        Serial.println();
      }
      if (a >= 0x48 && a <= 0x4B) foundAddr = a;
      else if (!foundAddr) foundAddr = a;
      count++;
    }
  }
  if (verbose && !count) {
    Serial.println("  [NONE] No I2C response on this pin pair.");
  }
  return foundAddr;
}

void i2cScan() {
  // 1. Scan normal wiring (SDA=GPIO21, SCL=GPIO22)
  uint8_t addr = scanBusOnPins(SDA_PIN_DEFAULT, SCL_PIN_DEFAULT, true);
  if (addr >= 0x48 && addr <= 0x4B) {
    activeSdaPin = SDA_PIN_DEFAULT;
    activeSclPin = SCL_PIN_DEFAULT;
    activeAdsAddr = addr;
    ads.begin(activeAdsAddr);
    Serial.printf("  [OK] Using ADS1115 at 0x%02X on SDA=GPIO%d, SCL=GPIO%d\n",
                  activeAdsAddr, activeSdaPin, activeSclPin);
    Serial.println("-----------------------------------------------------------------");
    return;
  }

  // 2. Check if SDA and SCL wires are accidentally swapped (SDA=GPIO22, SCL=GPIO21)
  Serial.println("  Checking if SDA/SCL wires are swapped (testing SDA=GPIO22, SCL=GPIO21)...");
  addr = scanBusOnPins(SCL_PIN_DEFAULT, SDA_PIN_DEFAULT, true);
  if (addr >= 0x48 && addr <= 0x4B) {
    activeSdaPin = SCL_PIN_DEFAULT;
    activeSclPin = SDA_PIN_DEFAULT;
    activeAdsAddr = addr;
    ads.begin(activeAdsAddr);
    Serial.printf("  [AUTO-FIXED] SDA and SCL wires are swapped! Using SDA=GPIO%d, SCL=GPIO%d at 0x%02X\n",
                  activeSdaPin, activeSclPin, activeAdsAddr);
    Serial.println("-----------------------------------------------------------------");
    return;
  }

  // Restore default pins if nothing found
  Wire.end();
  Wire.begin(activeSdaPin, activeSclPin);
  Wire.setClock(100000);
  Serial.println("  [ERROR] ADS1115 not detected on GPIO21/22 (even with swapped SDA/SCL).");
  Serial.println("  -> Verify ADS1115 VDD has 3.3V, GND is connected to ESP32 GND, and ADDR is tied to GND.");
  Serial.println("-----------------------------------------------------------------");
}

void noiseTest() {
  const uint16_t N = 150;
  Serial.println("\n--- Noise Test (keep NTCs steady, ~6 seconds) ---");
  for (uint8_t ch = 0; ch < N_CH; ch++) {
    double s = 0, s2 = 0;
    for (uint16_t i = 0; i < N; i++) {
      float v = ads.computeVolts(ads.readADC_SingleEnded(ch));
      s += v;
      s2 += (double)v * v;
    }
    double m = s / N;
    double var = s2 / N - m * m;
    if (var < 0) var = 0;
    double stdMv = sqrt(var) * 1000.0;
    Serial.printf("  CH%u (A%u): mean = %.4f V | std = %.3f mV %s\n",
                  ch, ch, m, stdMv,
                  (stdMv > 5.0) ? "[WARN: High noise - check 100nF cap & GND]" : "[OK]");
  }
  Serial.println("-------------------------------------------------");
}

void printReadings(ChannelReading readings[N_CH]) {
  uint8_t errCount = 0;
  uint8_t overVrefCount = 0;
  uint8_t openCount = 0;
  uint8_t shortCount = 0;

  for (uint8_t ch = 0; ch < N_CH; ch++) {
    if (readings[ch].status != STATUS_OK) errCount++;
    if (readings[ch].status == STATUS_OVER_VREF) overVrefCount++;
    if (readings[ch].status == STATUS_OPEN_NTC) openCount++;
    if (readings[ch].status == STATUS_SHORT_GND) shortCount++;
  }

  if (!detailedView) {
    // Compact single-line view
    Serial.printf("[%8lu ms]", millis());
    for (uint8_t ch = 0; ch < N_CH; ch++) {
      ChannelReading &r = readings[ch];
      Serial.printf(" | CH%u(A%u): %6.4fV ", r.ch, r.ch, r.volts);
      if (r.status == STATUS_OK || r.status == STATUS_UNSTABLE_FLOATING) {
        Serial.printf("%6.1fk %5.1fC [%s]", r.resistance / 1000.0f, r.tempC, statusName(r.status));
      } else {
        Serial.printf("[%s]", statusName(r.status));
      }
    }
    Serial.println();
    return;
  }

  // Detailed table view with explicit channel diagnostics
  Serial.println("\n================================================================================");
  Serial.printf(" Uptime: %lu ms | ADS1115: 0x%02X (SDA=%d,SCL=%d) | Vref: %.3f V | Status: %u/%u OK\n",
                millis(), activeAdsAddr, activeSdaPin, activeSclPin, VREF_V, (N_CH - errCount), N_CH);
  Serial.println("--------------------------------------------------------------------------------");
  Serial.println(" Channel  | Raw ADC | Voltage  | NTC Res (ohm) | Temp (C) | Status");
  Serial.println("----------+---------+----------+---------------+----------+---------------------");

  for (uint8_t ch = 0; ch < N_CH; ch++) {
    ChannelReading &r = readings[ch];
    char resBuf[14];
    char tempBuf[10];

    if (r.resistance > 0.0f) {
      snprintf(resBuf, sizeof(resBuf), "%9.1f", r.resistance);
    } else {
      snprintf(resBuf, sizeof(resBuf), "      ---");
    }

    if (!isnan(r.tempC) && (r.status == STATUS_OK || r.status == STATUS_UNSTABLE_FLOATING)) {
      snprintf(tempBuf, sizeof(tempBuf), "%6.2f C", r.tempC);
    } else {
      snprintf(tempBuf, sizeof(tempBuf), "   ---  ");
    }

    Serial.printf(" CH%u (A%u) | %7d | %6.4f V | %13s | %8s | %s\n",
                  r.ch, r.ch, r.rawAvg, r.volts, resBuf, tempBuf, statusName(r.status));
  }

  if (errCount > 0) {
    Serial.println("--------------------------------------------------------------------------------");
    Serial.printf(" [!] FAULT DETECTED ON %u CHANNEL(S):\n", errCount);

    // Global rail diagnostics if all 4 channels fail together
    if (overVrefCount == N_CH) {
      Serial.println("  -> ALL channels > Vref: Check TL431A GND pin (pin 2) & REF-to-K jumper (pins 1 & 3).");
    } else if (shortCount == N_CH) {
      Serial.println("  -> ALL channels ~0V: Check TP1 (Vref = 2.495V) and 5V/VIN -> 330 ohm resistor.");
    } else if (openCount == N_CH) {
      Serial.println("  -> ALL channels ~Vref: Common NTC ground rail may be disconnected from ESP32 GND.");
    }

    for (uint8_t ch = 0; ch < N_CH; ch++) {
      if (readings[ch].status != STATUS_OK) {
        Serial.printf("  -> CH%u (ADS1115 A%u): %s\n", ch, ch, statusName(readings[ch].status));
        Serial.printf("     Action: %s\n", statusHint(readings[ch].status));
      }
    }
  }
  Serial.println("================================================================================");
}

void setup() {
  Serial.begin(115200);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}
  delay(200);

  Serial.println("\n========================================================");
  Serial.println(" ESP32 + TL431 + 4x NTC + ADS1115 Temperature Monitor");
  Serial.println(" Commands: [s] I2C scan | [n] Noise test | [t] Toggle view");
  Serial.println("========================================================");

  i2cScan();

  while (!ads.begin(activeAdsAddr)) {
    Serial.println("[ERROR] Waiting for ADS1115 on I2C bus... Re-scanning in 2 seconds...");
    delay(2000);
    i2cScan();
  }

  Serial.println("[OK] ADS1115 initialized. Starting channel measurements...");
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 's' || c == 'S') i2cScan();
    if (c == 'n' || c == 'N') noiseTest();
    if (c == 't' || c == 'T') {
      detailedView = !detailedView;
      Serial.printf("\n[INFO] Switched to %s view.\n", detailedView ? "DETAILED TABLE" : "COMPACT LINE");
    }
  }

  static uint32_t last = 0;
  if (millis() - last < PERIOD_MS) return;
  last = millis();

  if (!isAdsConnected()) {
    Serial.println("\n[ERROR] ADS1115 disconnected from I2C bus! Running diagnostic scan...");
    i2cScan();
  }

  ChannelReading readings[N_CH];
  for (uint8_t ch = 0; ch < N_CH; ch++) {
    readings[ch] = readChannel(ch);
  }

  printReadings(readings);
}
