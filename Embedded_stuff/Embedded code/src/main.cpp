#include <ACS712.h>
#include <Adafruit_ADS1X15.h>
#include <Arduino.h>
#include <Wire.h>
#include <type_traits>

Adafruit_ADS1115 ads;
Adafruit_ADS1115 ads2;
Adafruit_ADS1115 ads3;
Adafruit_ADS1115 ads4;
// #define I2C_SDA 18
// #define I2C_SCL 19
#define ACS712_apin 5

ACS712 ACS(ACS712_apin, 3.3, 4095, 61.47);
const float SENSITIVITY = 0.100;
float zeroCurrentVoltage = 2.50;

const float voltageWeight[4] = {1.0320, 1.0131, 1.0184, 1.0265};
void setup() {

  Serial.begin(115200);
  Wire.begin(21, 20); // SDA, SCL
  pinMode(ACS712_apin, INPUT);

  if (!ads.begin(0x48)) {
    Serial.println("no ads1115 connection batt");
    while (1)
      ;
  }
  ads.setGain(GAIN_FOUR);

  // Wire1.begin(I2C_SDA, I2C_SCL); no need as we gave it through same i2c bus

  if (!ads2.begin(0x49)) {
    Serial.println("no ads1115 connection temp");
    while (1)
      ;
  }
  ads2.setGain(GAIN_ONE);

  if (!ads3.begin(0x4A)) {
    Serial.println("no ads1115 connection temp 2");
    while (1)
      ;
  }
  ads3.setGain(GAIN_ONE);

  if (!ads4.begin(0x4B)) {
    Serial.println("no ads1115 connection current");
    while (1)
      ;
  }
  ads4.setGain(GAIN_ONE);

  float totalVoltageSamples = 0;
  int sampleCount = 500; // average noise

  for (int i = 0; i < sampleCount; i++) {

    int16_t raw_adc = ads4.readADC_SingleEnded(0);

    totalVoltageSamples += ads4.computeVolts(raw_adc);

    delay(10);
  }

  // Calculate the average idle voltage baseline
  zeroCurrentVoltage = totalVoltageSamples / (float)sampleCount;

  // current sensor baseline calibration

  /* ACS.autoMidPointDC(100);
   Serial.printf("calibrated mid point value: %d", ACS.getMidPoint());*/

  Serial.println("Works");
}

void loop() {
  int16_t adsb[4];
  float volt[4];
  // need to incl calibratin fcator as voltage is varying due to resistance +-5%
  // ?

  int16_t adst;
  float ntc_volt;
  float temp[8];
  float temp_t;

  // voltage readings
  for (int i = 0; i < 4; i++) {

    delay(10);
    adsb[i] = ads.readADC_SingleEnded(i);
    volt[i] = ads.computeVolts(adsb[i]);
    volt[i] *= ((47.0 + 6.8) / 6.8);
    volt[i] *= voltageWeight[i];
  }

  for (int i = 0; i < 4; i++) {
    Serial.printf("voltage %d: ", i);
    Serial.println(volt[i], 4);
  }

  // temperature readings first 4 (10k series)
  for (int i = 0; i < 4; i++) {
    adst = ads2.readADC_SingleEnded(i);

    ntc_volt = ads2.computeVolts(adst);

    float ntc_r = (ntc_volt * 10000.0) / (3.3 - ntc_volt);

    float sth; // ntc equation

    sth = log(ntc_r / 10000.0);
    sth = sth / 3950.0;
    sth += 1.0 / (25 + 273.15);
    sth = 1.0 / sth;

    temp[i] = sth - 273.15;
  }

  // temp readings next 4 ( 6.8k series )
  for (int i = 0; i < 4; i++) {
    adst = ads3.readADC_SingleEnded(i);

    ntc_volt = ads3.computeVolts(adst);

    float ntc_r = (ntc_volt * 6800.0) / (3.3 - ntc_volt);

    float sth; // ntc equation

    sth = log(ntc_r / 10000.0);
    sth = sth / 3950.0;
    sth += 1.0 / (25 + 273.15);
    sth = 1.0 / sth;

    temp[i + 4] = sth - 273.15;
  }
  for (int i = 0; i < 8; i++) {
    Serial.printf("Temperature %d: ", i + 1);
    Serial.println(temp[i], 4);
  }

  // -------- CURRENT MEASUREMENT --------

  const int NUM_CURRENT_SAMPLES = 32;

  float currentVoltageSum = 0.0;

  for (int i = 0; i < NUM_CURRENT_SAMPLES; i++) {
    int16_t raw = ads4.readADC_SingleEnded(0);

    float voltage = ads4.computeVolts(raw);

    currentVoltageSum += voltage;

    delay(2);
  }

  float measuredVoltage = currentVoltageSum / NUM_CURRENT_SAMPLES;

  const float ACS_DIVIDER_GAIN = (47.0 + 6.8) / 6.8;

  float current_A =
      ((measuredVoltage - zeroCurrentVoltage) * ACS_DIVIDER_GAIN) / 0.100;

  Serial.print("Current: ");
  Serial.print(current_A, 3);
  Serial.println(" A");
  Serial.print("Zero voltage: ");
  Serial.println(zeroCurrentVoltage, 6);

  Serial.print("Measured voltage: ");
  Serial.println(measuredVoltage, 6);

  delay(1000);
}
