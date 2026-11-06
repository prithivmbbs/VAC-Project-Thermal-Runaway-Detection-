# ML Pipeline Documentation — EV Battery Thermal Runaway Detection

## Table of Contents
1. [System Overview](#1-system-overview)
2. [Architecture Diagram](#2-architecture-diagram)
3. [Dataset Inventory](#3-dataset-inventory)
4. [Pipeline Stages](#4-pipeline-stages)
   - [Stage 1: Windowing & Normalization](#stage-1-windowing--normalization)
   - [Stage 2: DTW Augmentation](#stage-2-dtw-augmentation)
   - [Stage 3: Anomaly Injection & NREL Integration](#stage-3-anomaly-injection--nrel-integration)
   - [Stage 4: Autoencoder Training & Threshold Tuning](#stage-4-autoencoder-training--threshold-tuning)
   - [Stage 5: INT8 Quantization & C++ Export](#stage-5-int8-quantization--c-export)
   - [Stage 6: Live Inference](#stage-6-live-inference)
5. [Model Architecture](#5-model-architecture)
6. [Anomaly Detection Logic](#6-anomaly-detection-logic)
7. [ESP32 Edge Deployment](#7-esp32-edge-deployment)
8. [Generated Artifacts](#8-generated-artifacts)
9. [Evaluation Metrics](#9-evaluation-metrics)
10. [Reproducing the Pipeline](#10-reproducing-the-pipeline)

---

## 1. System Overview

This project implements a **Hybrid Physics‑Informed Edge-AI Anomaly Detection System** for 18650 Li‑Ion battery cells, deployed on an ESP32 microcontroller. The system detects six categories of battery abnormalities — **Overcharge, Inrush Current, Internal Resistance Growth, Abnormal Voltage, Abnormal Temperature, and Internal Short Circuit (ISC)** — to predict the chronological risk of Thermal Runaway in real time.

The architecture combines three detection layers:

| Layer | Method | Target Anomalies | Resource Cost |
|-------|--------|-------------------|---------------|
| **Physics Rules** | Deterministic `if/else` thresholds | Overcharge, Inrush Current | Zero RAM, sub‑ms |
| **IR Regression** | Linear model `R0 = a·V + b·I + c` | Internal Resistance growth | ~2 KB Flash, <0.1 ms |
| **1D‑CNN Autoencoder** | Per‑channel reconstruction error (MSE) | Abnormal V, Abnormal T, ISC | ~45 KB Flash, <80 ms |

The ML pipeline transforms raw CALCE battery experiment data into a quantized INT8 TFLite model that runs inference at 0.25 Hz on an ESP32‑WROOM‑32 (240 MHz, 520 KB SRAM).

---

## 2. Architecture Diagram

```mermaid
graph TD
    subgraph "Raw Data (Datasets/)"
        A1["Low Current OCV<br/>0°C / 25°C / 45°C"]
        A2["Incremental Current OCV<br/>0°C / 25°C / 45°C"]
        A3["Dynamic Profiles<br/>DST / FUDS / US06<br/>× 3 temps × 2 SOC"]
        A4["NREL Failure Databank<br/>365 thermal runaway events"]
    end

    subgraph "Stage 1: 01_window_and_normalize.py"
        B1["Resample to 1 Hz"]
        B2["10s sliding windows<br/>(dynamic, 50% overlap)"]
        B3["60s windows<br/>(OCV, no overlap)"]
        B4["Per-cell StandardScaler<br/>fit on training-nominal"]
        B5["80/20 train/val split"]
    end

    subgraph "Stage 2: 02_dtw_warp.py"
        C1["Time-stretch by α<br/>α ∈ [1.05 … 1.40]"]
        C2["fastdtw alignment<br/>Sakoe-Chiba band ±10%"]
        C3["Barycentric averaging"]
        C4["50% raw + 50% warped<br/>mixed_training_set.npy"]
    end

    subgraph "Stage 3: 03_inject_anomalies.py"
        D1["ISC injection<br/>V -= |I| / R_isc<br/>R_isc ∈ [50, 500] Ω"]
        D2["Sudden V/T drop<br/>V × 0.95, T -= 2°C"]
        D3["NREL trajectory generator<br/>180s per event → 10s windows"]
    end

    subgraph "Stage 4: 04_train_ae_and_ir.py"
        E1["IR Linear Regression<br/>on OCV pulse data"]
        E2["1D-CNN Autoencoder<br/>Conv1D → Bottleneck(8) → Decoder"]
        E3["Youden J-statistic<br/>threshold tuning τ_V, τ_I, τ_T"]
    end

    subgraph "Stage 5: 05_quantize_and_logic.py"
        F1["TFLite INT8 PTQ<br/>ae_int8.tflite (~45 KB)"]
        F2["C++ byte array header<br/>ae_int8.h"]
        F3["State-machine simulation<br/>risk score + hysteresis"]
    end

    subgraph "Stage 6: ESP32 (src/main.cpp)"
        G1["4× ADS1115 ADCs<br/>V, I, T sensors"]
        G2["Ring buffer (10s × 4 cells)"]
        G3["TFLM Interpreter<br/>INT8 inference"]
        G4["Physics rules +<br/>AE flags → Risk %"]
        G5["WebSocket broadcast<br/>JSON to dashboard"]
    end

    A1 --> B3
    A2 --> B3
    A3 --> B1 --> B2 --> B4 --> B5
    B3 --> E1

    B5 -->|train windows| C1 --> C2 --> C3 --> C4
    B5 -->|val windows| E3

    C4 --> E2
    A4 --> D3
    B5 -->|5% of train| D1
    B5 -->|5% of train| D2
    D1 --> E3
    D2 --> E3
    D3 --> E3

    E1 -->|ir_params.json| F3
    E2 -->|ae_float32.h5| F1 --> F2
    E3 -->|physics_rules.json| F3

    F2 -->|ae_int8.h| G3
    G1 --> G2 --> G3 --> G4 --> G5
```

---

## 3. Dataset Inventory

All raw experimental data resides in `ML/Datasets/`:

### 3.1 Dynamic Test Profiles (18 files)

| Profile | Temperature | SOC Levels | Files |
|---------|-------------|------------|-------|
| **DST** (Dynamic Stress Test) | 0°C, 25°C, 45°C | 50%, 80% | 6 `.xls` files |
| **FUDS** (Federal Urban Driving Schedule) | 0°C, 25°C, 45°C | 50%, 80% | 6 `.xls` files |
| **US06** (Highway Driving Schedule) | 0°C, 25°C, 45°C | 50%, 80% | 6 `.xls` files |

> **DTW Rule**: These are the **only** files that undergo Dynamic Time Warping augmentation. DTW must **never** be applied to OCV data.

### 3.2 OCV Data (8 files)

| Type | Temperature Files | Purpose |
|------|-------------------|---------|
| **Low Current OCV** | 0°C, 25°C, 45°C + Initial Capacity | Ground-truth `OCV(z)` curve extraction |
| **Incremental Current OCV** | 0°C, 25°C, 45°C + Initial Capacity | DCIR pulse → R0, τ1, τ2 extraction |

> **OCV Rule**: Used exclusively for IR regression baseline and calibration. Windowed at 60s with no overlap; never fed to the Autoencoder.

### 3.3 NREL Battery Failure Databank (1 file)

`battery-failure-databank-revision2-feb24.xlsx` — **365 real-world thermal runaway events** with experimentally measured metadata:
- `Avg-Cell-Temp-At-Trigger-degC` — onset temperature
- `Cell-Nominal-Voltage-V` — voltage collapse profile
- `Corrected-Total-Energy-Yield-kJ` — thermal spike severity

### 3.4 Raw Column Format (CALCE Arbin Tester)

All dynamic/OCV Excel files share a common 17-column schema:

```
Data_Point | Test_Time(s) | Date_Time | Step_Time(s) | Step_Index |
Cycle_Index | Current(A) | Voltage(V) | Charge_Capacity(Ah) |
Discharge_Capacity(Ah) | Charge_Energy(Wh) | Discharge_Energy(Wh) |
dV/dt(V/s) | Internal_Resistance(Ohm) | Is_FC_Data |
AC_Impedance(Ohm) | ACI_Phase_Angle(Deg)
```

The pipeline extracts only three channels: **Voltage (V)**, **Current (A)**, and **Temperature (°C)** (inferred from directory naming or thermistor data when available).

---

## 4. Pipeline Stages

### Stage 1: Windowing & Normalization

**Script**: [`01_window_and_normalize.py`](file:///home/prithivmbbs/Projects/VAC%28Thermal%20Runaway%20detection%29/ML/5_Scripts/01_window_and_normalize.py)

| Step | Detail |
|------|--------|
| **Column Resolution** | Auto-maps Arbin column name variants (`Test_Time(s)`, `Voltage(V)`, `Current(A)`) to canonical names via `COL_ALIASES` dictionary. Raises `ValueError` if any required channel is missing. |
| **Resampling** | Resamples to uniform **1 Hz** grid. Forward-fills gaps ≤ 5 seconds; drops rows with longer gaps. |
| **Dynamic Windows** | 10-second sliding windows (10 samples × 3 channels) with 50% overlap (5-sample stride). |
| **OCV Windows** | 60-second non-overlapping windows for IR regression only. |
| **Normalization** | Per `(profile × temperature)` `StandardScaler` fit on training-nominal data only. No test-set statistics leakage. |
| **Train/Val Split** | Random 80/20 split. Validation windows saved separately for threshold tuning in Stage 4. |

**Outputs**:
- `2_Preprocessed_Baselines/windows_10s/normalized/` — 9 train `.npy` files (DST/FUDS/US06 × 0°C/25°C/45°C)
- `2_Preprocessed_Baselines/windows_10s/validation/` — 9 val `.npy` files
- `2_Preprocessed_Baselines/windows_10s/scalers/` — 9 `scaler_<profile>_<temp>.pkl` files
- `2_Preprocessed_Baselines/aging_profiles/` — 7 OCV 60s window `.npy` files

---

### Stage 2: DTW Augmentation

**Script**: [`02_dtw_warp.py`](file:///home/prithivmbbs/Projects/VAC%28Thermal%20Runaway%20detection%29/ML/5_Scripts/02_dtw_warp.py)

This stage expands the dataset by simulating battery aging via non-linear temporal warping.

**Algorithm** (per window, per α step):

1. **Time-stretch**: Create an "aged" reference by stretching the window's time axis by factor α:
   $$t' = \alpha \cdot t \quad \text{where } \alpha \in \{1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40\}$$
   α = 1.0 represents a fresh cell; α ≈ 1.4 approximates SOH ≈ 0.8.

2. **DTW Alignment**: Align the original window to the aged reference using `fastdtw` with Euclidean distance and a **Sakoe-Chiba band** constraint of ±10% of window length to prevent pathological alignments.

3. **Barycentric Averaging**: Reconstruct a warped window by averaging samples along the DTW alignment path, producing a synthetic signal that mimics slowed electrochemical response.

4. **50/50 Mixing**: The final training set = 50% raw dynamic windows + 50% DTW-warped windows, shuffled randomly.

**Outputs**:
- `3_DTW_Augmented_Training_Set/raw_dynamic/` — 9 copied raw window files
- `3_DTW_Augmented_Training_Set/warped_dynamic/alpha_<α>/` — 72 warped files (9 per α × 8 α steps)
- `3_DTW_Augmented_Training_Set/mixed_training_data/mixed_training_set.npy` — final mixed array

---

### Stage 3: Anomaly Injection & NREL Integration

**Script**: [`03_inject_anomalies.py`](file:///home/prithivmbbs/Projects/VAC%28Thermal%20Runaway%20detection%29/ML/5_Scripts/03_inject_anomalies.py)

#### 3a. Synthetic Fault Injection (5% of training windows)

| Fault | Physics Model | Implementation |
|-------|---------------|----------------|
| **Soft ISC** | Parallel leakage resistance $R_\text{isc} \in [50, 500]\,\Omega$ | Inverse-transform to physical units → $V \mathrel{-}= \|I\| / R_\text{isc}$ → $T \mathrel{+}= \text{Uniform}(1, 2)\,°\text{C}$ → re-normalize |
| **Sudden V/T Drop** | Cell voltage collapse + thermal dissipation | $V[t{:}] \mathrel{\times}= 0.95$ (5% drop) and $T[t{:}] \mathrel{-}= 2.0\,°\text{C}$ from a random midpoint |

> All injections are performed in **raw physical space** (using the per-temperature scaler to inverse-transform), ensuring physically correct perturbation magnitudes.

#### 3b. NREL Trajectory Generation

For each of the 365 NREL thermal runaway events, a 180-second trajectory is synthesized:

| Phase | Time Range | Behavior | Label |
|-------|------------|----------|-------|
| **Normal** | 0 – 60 s | $T \approx 25°\text{C}$, $V \approx V_\text{nom}$, $I \approx 1.0\,\text{A}$ | 0 |
| **Warning** | 60 – 120 s | $T$ ramps linearly to $T_\text{trigger}$, $V$ drops up to 0.20 V | 1 |
| **Catastrophic** | 120 – 180 s | $T$ escalates exponentially: $T_\text{trigger} + 5.0 \times E_\text{yield}$, $V \to 0$ | 2 |

Each 180-sample trajectory is sliced into 10-sample windows (stride 5) with majority-vote labels.

**Outputs**:
- `4_Synthesized_Anomalies/isc_injections/isc_windows.npy`
- `4_Synthesized_Anomalies/vt_drop_injections/vt_drop_windows.npy`
- `4_Synthesized_Anomalies/nrel_failure_trajectories/nrel_windows.npy` + `nrel_labels.npy`

---

### Stage 4: Autoencoder Training & Threshold Tuning

**Script**: [`04_train_ae_and_ir.py`](file:///home/prithivmbbs/Projects/VAC%28Thermal%20Runaway%20detection%29/ML/5_Scripts/04_train_ae_and_ir.py)

#### 4a. IR Linear Regression

Trained on Incremental OCV pulse data:
- Detects current-step transitions where $|\Delta I| \ge 0.5\,\text{A}$
- Extracts DC internal resistance: $R_0 = |\Delta V / \Delta I|$ (clamped to $0 < R_0 < 1.0\,\Omega$)
- Fits: $R_0 = a \cdot V + b \cdot I + c$
- Saves coefficients to `ir_params.json`

#### 4b. Autoencoder Training

See [§5 Model Architecture](#5-model-architecture) for the full network specification.

- **Input**: `mixed_training_set.npy` — shape $(N, 10, 3)$
- **Target**: Self-supervised reconstruction ($X_\text{train} \to X_\text{train}$)
- **Loss**: Mean Absolute Error (MAE)
- **Optimizer**: Adam
- **Callbacks**: `EarlyStopping(patience=5, restore_best_weights=True)`, `ModelCheckpoint`
- **Validation Split**: 15% of training data (internal to Keras `.fit`)

#### 4c. Threshold Tuning (Youden J-Statistic)

Uses the **held-out validation windows** (saved by Stage 1) to avoid data leakage:

1. Compute per-channel MSE on:
   - Nominal validation windows (label 0)
   - ISC fault windows (label 1)
   - V/T drop windows (label 1)
   - NREL anomaly windows with label ≥ 1 (label 1)

2. For each channel $c \in \{V, I, T\}$:
   $$\text{MSE}_c = \frac{1}{N} \sum_{t=1}^{N} \left(x_c[t] - \hat{x}_c[t]\right)^2$$

3. Find optimal threshold $\tau_c$ maximizing Youden's J-statistic:
   $$J = \text{TPR} - \text{FPR}$$

4. Report AUROC and AUPRC per channel.

**Outputs**:
- `6_Edge_Models/ae_float32/ae_float32.h5` — trained Keras model (~150 KB)
- `6_Edge_Models/ir_regression_float32/ir_params.json` — IR coefficients
- `6_Edge_Models/physics_rules.json` — thresholds $\tau_V, \tau_I, \tau_T$ + ROC/PRC metrics

---

### Stage 5: INT8 Quantization & C++ Export

**Script**: [`05_quantize_and_logic.py`](file:///home/prithivmbbs/Projects/VAC%28Thermal%20Runaway%20detection%29/ML/5_Scripts/05_quantize_and_logic.py)

| Step | Detail |
|------|--------|
| **Quantization** | `TFLiteConverter` with full INT8 post-training quantization. 200 representative samples from the training set calibrate activation ranges. `inference_input_type = tf.int8`, `inference_output_type = tf.int8`. |
| **C++ Header** | Reads `ae_int8.tflite` bytes → generates `const unsigned char ae_int8_tflite[] = {...};` header file for ESP-TFLM compilation. |
| **State-Machine Sim** | Python simulation of the ESP32 risk engine — validates N=3 persistence, risk accumulation, and hysteresis behavior before deployment. |

**Outputs**:
- `6_Edge_Models/ae_int8/ae_int8.tflite` — quantized model (~45 KB)
- `6_Edge_Models/ae_int8/ae_int8.h` — C++ byte array header

---

### Stage 6: Live Inference

**Script**: [`06_live_inference.py`](file:///home/prithivmbbs/Projects/VAC%28Thermal%20Runaway%20detection%29/ML/5_Scripts/06_live_inference.py)

Desktop-side live inference runner for testing before ESP32 deployment:

1. Accepts streaming $[V, I, T]$ tuples via `push_sample()`
2. Buffers into a rolling 10-sample window
3. Normalizes using the saved scaler (`scaler_FUDS_25deg.pkl`)
4. Quantizes inputs to INT8 using TFLite tensor scale/zero-point
5. Runs `interpreter.Invoke()` on `ae_int8.tflite`
6. Dequantizes outputs and computes per-channel MAE
7. Evaluates against thresholds from `physics_rules.json`

---

## 5. Model Architecture

### 5.1 1D-CNN Autoencoder

```
Input: (batch, 10, 3) — 10-second window × 3 channels [V, I, T]

┌─── ENCODER ──────────────────────────────────────────────┐
│  Conv1D(filters=16, kernel=3, padding='same', relu)      │
│  DepthwiseConv1D(kernel=3, depth_mult=1, padding='same') │
│  Conv1D(filters=8, kernel=3, padding='same', relu)       │
│  Flatten()                                               │
│  Dense(8, relu)  ← BOTTLENECK (latent vector)            │
└──────────────────────────────────────────────────────────┘

┌─── DECODER ──────────────────────────────────────────────┐
│  Dense(16, relu)                                         │
│  Dense(30, linear)  → 10 × 3 = 30 values                │
│  Reshape(10, 3)                                          │
└──────────────────────────────────────────────────────────┘

Output: (batch, 10, 3) — reconstructed window
Loss: MAE (Mean Absolute Error)
```

**Key Design Decisions**:
- Bottleneck of 8 units forces compression, ensuring the model learns the essential temporal structure of healthy battery signals
- Self-supervised training target is the input itself — anomalies produce high reconstruction error because the model has never seen them during training
- Architecture is deliberately small (~150 KB float32, ~45 KB INT8) to fit within ESP32 flash constraints

### 5.2 IR Linear Regression

$$R_0 = a \cdot V + b \cdot I + c$$

Trained on DCIR pulse transitions from Incremental Current OCV data. Stored as three `float64` coefficients in `ir_params.json`. On the ESP32, coefficients are cast to `int16_t` with fixed-point arithmetic for sub-ms inference.

---

## 6. Anomaly Detection Logic

### 6.1 Feature-Wise MSE Isolation

The Autoencoder reconstructs each 10-second window. Per-channel MSE isolates the **specific** anomaly type:

| Condition | Anomaly Classification |
|-----------|----------------------|
| $\text{MSE}_T > \tau_T$ **and** $\text{MSE}_V < \tau_V$ | **Abnormal Temperature** |
| $\text{MSE}_V > \tau_V$ **and** $\text{MSE}_T < \tau_T$ | **Abnormal Voltage** |
| $\text{MSE}_V > \tau_V$ **and** $\text{MSE}_T > \tau_T$ | **Internal Short Circuit (ISC)** |

### 6.2 Physics Rules (Zero-RAM, Every Sample)

| Flag | Rule | Threshold |
|------|------|-----------|
| `F_OV` (Overcharge) | $V > 4.25\,\text{V}$ sustained for ≥ 3 samples | 4.25 V |
| `F_INRUSH` | $\|dI/dt\| > 8\,\text{A/s}$ | 8 A/s |
| `F_TEMP` | $T > 60°\text{C}$ **or** $dT/dt > 1°\text{C/min}$ | 60°C / 1°C/min |
| `F_DROP` | $dV/dt_\text{rest} < -0.5\,\text{mV/min}$ | -0.5 mV/min |
| `F_IR` | $\Delta R / R_{0,\text{fresh}} > 0.30$ | 30% growth |

### 6.3 Risk Score State Machine

All flags require **N = 3 consecutive windows** of activation before being considered active (temporal persistence filter).

```python
risk = 0.0
if F_OV:       risk += 0.30   # Overcharge (high severity)
if F_INRUSH:   risk += 0.10   # Inrush current
if F_TEMP:     risk += 0.25   # Temperature warning
if F_DROP:     risk += 0.20   # Voltage drop (ISC heuristic)
if F_IR:       risk += 0.15   # Internal resistance growth
if F_AE_V:     risk += 0.10   # Autoencoder voltage anomaly
if F_AE_T:     risk += 0.10   # Autoencoder temperature anomaly
if F_AE_ISC:   risk += 0.30   # Autoencoder ISC pattern
risk = min(risk, 1.0)         # Clamp to [0, 1]
```

**Hysteresis**: Enters "High-Risk" state when `risk ≥ 70%` for 3 consecutive windows. Exits only when `risk ≤ 50%` for 3 consecutive windows.

**Recommended Actions**:
- `0` — Continue monitoring
- `1` — Increase sampling rate (risk > 40%)
- `2` — Trigger shutdown / isolate cell (High-Risk active)

---

## 7. ESP32 Edge Deployment

### 7.1 Hardware Configuration

**MCU**: ESP32-WROOM-32 (240 MHz dual-core, 520 KB SRAM, 2 MB Flash)

| Component | I2C Address | Function |
|-----------|-------------|----------|
| ADS1115 #1 | `0x48` | 4-cell battery voltages (via voltage divider: $(47\text{k} + 6.8\text{k}) / 6.8\text{k}$) |
| ADS1115 #2 | `0x49` | Thermistors NTC 1–4 (10k NTC + 10k pull-down) |
| ADS1115 #3 | `0x4A` | Thermistors NTC 5–8 (10k NTC + 6.8k pull-down) |
| ADS1115 #4 | `0x4B` | ACS712-20A current sensor (100 mV/A sensitivity) |

**Temperature Conversion**: Steinhart-Hart equation with $\beta = 3950$.

**Current Filtering**: 32× oversampling at 100 μs intervals → deadband cutoff at 0.10 A → EMA filter ($\alpha = 0.70$).

### 7.2 Firmware Architecture ([`src/main.cpp`](file:///home/prithivmbbs/Projects/VAC%28Thermal%20Runaway%20detection%29/src/main.cpp))

```
┌──────────── setup() ─────────────┐
│  Serial (115200) + I2C init      │
│  4× ADS1115 ADC init             │
│  TFLM: load ae_int8 model        │
│  SPIFFS: mount filesystem        │
│  WiFi AP+STA dual-mode           │
│  WebSocket + HTTP server         │
│  Current sensor zero calibration │
│  (300 samples averaged)          │
└──────────────────────────────────┘
              │
              ▼
┌──────────── loop() @ 1 Hz ───────┐
│  Read 4 cell voltages            │
│  Read 8 NTC temperatures         │
│  Read current (32× oversample)   │
│  Store [V, I, T] per cell        │
│  into ring_buffer[4][10][3]      │
│                                  │
│  Every 5 samples (buffer full):  │
│  ├─ For each of 4 cells:        │
│  │  ├─ Normalize window          │
│  │  ├─ Quantize to INT8          │
│  │  ├─ interpreter->Invoke()     │
│  │  ├─ Dequantize output         │
│  │  ├─ Compute MSE per channel   │
│  │  ├─ Evaluate physics flags    │
│  │  ├─ Evaluate AE flags         │
│  │  └─ Accumulate risk score     │
│  │                               │
│  Broadcast JSON via WebSocket    │
└──────────────────────────────────┘
```

### 7.3 Normalization Constants (from `scaler_DST_25deg.pkl`)

```cpp
const float V_MEAN = 3.80769199f,  V_SCALE = 0.28446599f;
const float I_MEAN = -0.18447869f, I_SCALE = 0.78681973f;
const float T_MEAN = 25.0f,        T_SCALE = 1.0f;
```

### 7.4 WebSocket JSON Payload

```json
{
  "cells": [
    {"voltage": 3.72, "temperature": 26.3, "risk": 0},
    {"voltage": 3.68, "temperature": 27.1, "risk": 0},
    {"voltage": 3.75, "temperature": 25.8, "risk": 0},
    {"voltage": 3.70, "temperature": 26.0, "risk": 0}
  ],
  "pack_voltage": 14.85,
  "current": 1.23,
  "power": 18.27,
  "max_temp": 27.1,
  "avg_temp": 26.3,
  "max_mse": 0.0012,
  "tau_v": 5.0,
  "tau_t": 5.0,
  "status": "SAFE",
  "logs": ["System initialized", "All cells nominal"]
}
```

**Dashboard**: Served from `data/index.html` via SPIFFS, displaying real-time per-cell metrics, risk gauges, and status alerts.

---

## 8. Generated Artifacts

### Complete Directory Tree

```
ML/
├── 2_Preprocessed_Baselines/
│   ├── aging_profiles/              ← 7 OCV 60s window .npy files
│   └── windows_10s/
│       ├── normalized/              ← 9 train window .npy files
│       ├── scalers/                 ← 9 scaler .pkl files
│       └── validation/              ← 9 val window .npy files
├── 3_DTW_Augmented_Training_Set/
│   ├── raw_dynamic/                 ← 9 raw window copies
│   ├── warped_dynamic/
│   │   ├── alpha_1.05/ … alpha_1.40/  ← 9 warped .npy files each (72 total)
│   └── mixed_training_data/
│       └── mixed_training_set.npy   ← Final 50/50 mixed array
├── 4_Synthesized_Anomalies/
│   ├── isc_injections/isc_windows.npy
│   ├── vt_drop_injections/vt_drop_windows.npy
│   └── nrel_failure_trajectories/   ← nrel_windows.npy + nrel_labels.npy
├── 5_Scripts/
│   ├── 01_window_and_normalize.py
│   ├── 02_dtw_warp.py
│   ├── 03_inject_anomalies.py
│   ├── 04_train_ae_and_ir.py
│   ├── 05_quantize_and_logic.py
│   └── 06_live_inference.py
└── 6_Edge_Models/
    ├── ae_float32/ae_float32.h5            ← Keras model (~150 KB)
    ├── ae_int8/ae_int8.tflite              ← INT8 quantized (~45 KB)
    ├── ae_int8/ae_int8.h                   ← C++ byte array for ESP-TFLM
    ├── ir_regression_float32/ir_params.json ← IR coefficients {a, b, c}
    └── physics_rules.json                  ← τ_V, τ_I, τ_T + metrics
```

---

## 9. Evaluation Metrics

### 9.1 Statistical ML Metrics

| Metric | Definition | Target |
|--------|------------|--------|
| **Precision** | $TP / (TP + FP)$ | ≥ 0.85 per anomaly class |
| **Recall** | $TP / (TP + FN)$ | ≥ 0.80 (especially soft-ISC) |
| **F1-Score** | Harmonic mean of Precision & Recall | ≥ 0.83 overall |
| **AUROC** | Area under ROC curve | ≥ 0.92 |
| **AUPRC** | Area under Precision-Recall curve | ≥ 0.88 |

Evaluated via per-cell Leave-One-Cell-Out Cross-Validation (LOCO-CV).

### 9.2 Edge Constraint Metrics

| Metric | Target | Actual |
|--------|--------|--------|
| **Model Size** | < 200 KB | ~45 KB |
| **Inference Latency** | < 80 ms @ 240 MHz | Measured per run |
| **SRAM Arena** | ≤ 250 KB | 16 KB allocated |
| **Energy per Inference** | < 0.5 mJ | Duty-cycled profile |
| **False-Positive Rate** | < 1% / hour | Per validation set |

---

## 10. Reproducing the Pipeline

### 10.1 Prerequisites

```bash
cd ML/
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 10.2 Execute Pipeline (Sequential)

```bash
# Stage 1: Window, resample, normalize, split
python 5_Scripts/01_window_and_normalize.py

# Stage 2: DTW augmentation (dynamic profiles only)
python 5_Scripts/02_dtw_warp.py

# Stage 3: Inject synthetic faults + NREL trajectories
python 5_Scripts/03_inject_anomalies.py

# Stage 4: Train IR regression + Autoencoder + tune thresholds
python 5_Scripts/04_train_ae_and_ir.py

# Stage 5: INT8 quantization + C++ header + state-machine validation
python 5_Scripts/05_quantize_and_logic.py

# Stage 6 (optional): Desktop live inference test
python 5_Scripts/06_live_inference.py
```

### 10.3 Flash to ESP32

```bash
# From project root (not ML/)
pio run --target upload
pio device monitor --baud 115200
```

The firmware automatically loads the INT8 model from the compiled `ae_int8.h` header and begins 1 Hz sampling + 0.25 Hz inference on all 4 battery cells.
