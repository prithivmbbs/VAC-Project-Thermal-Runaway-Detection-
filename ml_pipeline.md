# ML Project: Hybrid Physics-Informed Edge-AI Anomaly Detection for 18650 Li‑Ion Cells

## 1. Executive Abstract  
**Novelty:** This project introduces a *Hybrid Physics‑Informed Cascading Architecture* that fuses zero‑RAM physics thresholds with a single quantized TinyML model to predict the chronological risk of Thermal Runaway on an ESP32.

Key research contributions captured in the pipeline:

- **Degradation‑aware dynamic baselines:** Longitudinal CALCE data (Low/Incremental Current OCV + Dynamic Profiles DST/FUDS/US06) are used to establish a time‑varying normal envelope that separates natural aging from fault anomalies.
- **DTW‑only on dynamic profiles:** Dynamic Time Warping is applied **exclusively** to the three dynamic test profiles (DST, FUDS, US06) to synthesize SOH‑degraded windows; it is never applied to OCV data to preserve thermodynamic equilibrium.
- **NREL Failure Databank integration:** The NREL Battery Failure Databank (365 real‑world thermal runaway events) provides experimentally validated failure metadata — trigger temperatures, energy yields, and failure mechanisms — used to generate physics‑informed catastrophic failure trajectories for training.
- **Model Consolidation for ESP32:** Overcharge/Inrush are handled by deterministic physics `if/else` rules (zero RAM). Internal Resistance (IR) is a tiny regression model. All other anomalies (Abnormal Voltage, Abnormal Temperature, Internal Short Circuit) are detected by **one** Multi‑Variate 1D‑CNN Autoencoder.
- **Feature‑Wise MSE classification:** The Autoencoder outputs a per‑channel reconstruction‑error vector; channel‑wise MSE spikes isolate the specific anomaly (e.g., temp‑only error → Abnormal Temp; simultaneous voltage‑temp error → ISC).
- **Edge‑ready INT8 deployment:** Full post‑training quantization pipeline (TFLite → INT8 C++ byte array) respecting ≤200 KB model size and ≤80 ms inference latency at 240 MHz.

---

## 2. ML Project File Directory Structure  

```text
VAC(Thermal Runaway detection)/
├── Datasets/
│   ├── Low Current OCV/
│   │   ├── SP1_0C_LC_OCV/
│   │   │   └── 02_24_2016_SP20-1_0C_lowcurrentOCV.xls
│   │   ├── SP1_25C_LC_OCV/
│   │   │   └── 11_5_2015_low current OCV test_SP20-1.xlsx
│   │   ├── SP1_45C_LC_OCV/
│   │   │   └── 11_21_2015_low current OCV test_SP20-1.xlsx
│   │   └── SP1_Initial capacity/
│   │       └── 10_16_2015_Initial capacity_SP20-1.xlsx
│   ├── Incremental Current OCV/
│   │   ├── SP1_0C_IC_OCV/
│   │   │   └── 02_26_2016_SP20-1_0C_incrementalOCV.xls
│   │   ├── SP1_25C_IC_OCV/
│   │   │   └── 12_2_2015_Incremental OCV test_SP20-1.xlsx
│   │   ├── SP1_45C_IC_OCV/
│   │   │   └── 12_09_2015_Incremental OCV test_SP20-1.xlsx
│   │   └── SP1_Initial capacity/
│   │       └── 10_16_2015_Initial capacity_SP20-1.xlsx
│   ├── Dynamic Test Profile/
│   │   ├── DST/
│   │   │   ├── DST(0deg)/    ← 50SOC + 80SOC .xls files
│   │   │   ├── DST(25deg)/   ← 50SOC + 80SOC .xls files
│   │   │   └── DST(45deg)/   ← 50SOC + 80SOC .xls files
│   │   ├── FUDS/
│   │   │   ├── FUDS(0deg)/   ← 50SOC + 80SOC .xls files
│   │   │   ├── FUDS(25deg)/  ← 50SOC + 80SOC .xls files
│   │   │   └── FUDS(45deg)/  ← 50SOC + 80SOC .xls files
│   │   ├── US06/
│   │   │   ├── US06(0deg)/   ← 50SOC + 80SOC .xls files
│   │   │   ├── US06(25deg)/  ← 50SOC + 80SOC .xls files
│   │   │   └── US06(45deg)/  ← 50SOC + 80SOC .xls files
│   │   └── Initial_capacity/
│   │       └── 10_16_2015_Initial capacity_SP20-2.xls
│   └── General Thermal Runaway/
│       └── battery-failure-databank-revision2-feb24.xlsx   ← NREL 365‑event databank
├── 2_Preprocessed_Baselines/
│   ├── windows_10s/
│   │   ├── normalized/
│   │   └── scalers/
│   └── aging_profiles/
├── 3_DTW_Augmented_Training_Set/
│   ├── raw_dynamic/
│   ├── warped_dynamic/
│   │   ├── DST_alpha1.0/
│   │   ├── DST_alpha0.95/
│   │   └── … (SOH steps)
│   └── mixed_training_data/
├── 4_Synthesized_Anomalies/
│   ├── isc_injections/
│   ├── nrel_failure_trajectories/
│   ├── vt_drop_injections/
│   └── thresholds_tuning/
├── 5_Scripts/
│   ├── 01_window_and_normalize.py
│   ├── 02_dtw_warp.py
│   ├── 03_inject_anomalies.py
│   ├── 04_train_ae.py
│   ├── 05_quantize.py
│   └── 06_edge_deploy.py
└── 6_Edge_Models/
    ├── ae_float32/
    ├── ae_int8/
    ├── ir_regression_float32/
    └── physics_rules.json
```

- **`Datasets/`** contains all raw experimental data organized by test type. Dynamic profiles include DST, FUDS, and US06 at 0 °C, 25 °C, and 45 °C with 50 % and 80 % SOC levels (18 dynamic files total). OCV data covers Low‑Current and Incremental‑Current tests at all three temperatures. The NREL Battery Failure Databank provides 365 real‑world thermal runaway event summaries.
- **`2_Preprocessed_Baselines`** contains 10‑second sliding‑window files and per‑channel scalers (mean/std derived from *training‑nominal* only).  
- **`3_DTW_Augmented_Training_Set`** stores raw dynamic windows, DTW‑warped versions (alpha = 1.0 → 0.8 SOH steps), and the mixed set used for Autoencoder training.  
- **`4_Synthesized_Anomalies`** holds Python‑generated fault injections, NREL‑derived failure trajectories, and the resulting threshold‑tuning CSVs.  
- **`5_Scripts`** are the end‑to‑end data‑engineering / training / quantization notebooks/scripts.  
- **`6_Edge_Models`** stores the Float32 reference models, the INT8 quantized byte arrays, the tiny IR regression model, and the JSON physics‑rule dictionary.

---

## 3. Multi‑Dimensional Data Engineering & DTW Rules  

### 3.1 Windowing & Normalization  
| Step | Description |
|------|-------------|
| **Sampling** | CALCE data is originally at 1 Hz (dynamic) or 0.1–1 Hz (OCV). All series are resampled to a uniform **1 Hz** grid; forward‑fill gaps ≤ 5 s, otherwise mark window invalid. |
| **Window size (Dynamic)** | **10‑second** rolling windows → 10 samples per window at 1 Hz. Adjacent windows overlap by 50 % (5‑sample stride) to capture transient events. |
| **Window size (OCV)** | **60‑second** windows (matching rest‑period durations) with no overlap. OCV windows are used exclusively for baseline calibration and IR parameter extraction — they are **never** fed to the Autoencoder. |
| **Channels** | 3‑dimensional vector per sample: `[voltage (V), current (A), surface‑temperature (°C)]`. If multiple thermistors exist, the vector is expanded to *N* temperatures while preserving the same window length. |
| **Normalization** | All windows are normalized **per‑cell** using scalers fit on the *Training‑Nominal* subset only (mean ± 3 σ). Normalization formula: `x_norm = (x - μ)/σ`. Test windows use the *training* μ/σ – no test‑set statistics leakage. |
| **SOC embedding** (optional) | OCV‑derived SOC can be appended as a 4th feature, but the primary Autoencoder input remains the 3‑sensor vector. |

### 3.2 Dynamic Time Warping (DTW) – Strict Rules  

1. **DTW applies **only** to the *Dynamic Test Profiles* (DST, FUDS, US06).**  
   - Rationale: These profiles contain intentional load cycles whose temporal features (rise/fall times, pause durations) are physiologically meaningful. Warping them simulates slower electrochemical response (aging) without breaking the underlying charge‑conservation physics.  

2. **DTW **must NOT** be applied to Low‑Current OCV or Incremental‑Current OCV data.**  
   - OCV rests encode the true equilibrium `OCV(z)` relationship and pulse‑timing physics. Warping the time axis would alter the inferred SOC‑voltage mapping and break the thermodynamic baseline used for degradation tracking.  

3. **Warping function**  
   - For a target SOH factor `α` (α = 1.0 → fresh, α ≈ 1.3–1.4 → SOH ≈ 0.8), each time point is stretched: `t' = α * t`.  
   - DTW barycentric averaging is used to preserve monotonic path constraints; the warping path is constrained to a maximum step‑size of ± 10 % of the window length (Sakoe‑Chiba band) to avoid pathological alignments.  

4. **Training‑set mixing**  
   - The Autoencoder training set = **50 % raw dynamic windows** + **50 % DTW‑warped windows** across all three profiles (DST, FUDS, US06) × all three temperatures (0 °C, 25 °C, 45 °C) × both SOC levels (50 %, 80 %) = **18 base files** expanded via DTW.
   - This mixture forces the network to learn both nominal temporal dynamics and aged‑slow dynamics, improving robustness to SOH‑related latency shifts.

---

## 4. Model Consolidation & Feature‑Wise Classification Matrix  

| **Target Anomaly** | **Detection Method** | **Model / Rule** | **Implementation Detail** |
|--------------------|----------------------|------------------|---------------------------|
| **Overcharge** (`V > 4.25 V` sustained) | Physics Rule | Deterministic `if V_max > 4.25 V for N≥3 samples` | Zero‑RAM, executed every sampling cycle; immediate flag. |
| **Inrush Current** (`|dI/dt| > 8 A/s`) | Physics Rule | `abs(I_t - I_{t-1}) / Δt > 8` | Zero‑RAM; flagged before any ML inference. |
| **Internal Resistance (IR) growth** | Tiny Regression Model | Linear regression `R0 = a·V + b·I + c` trained on DCIR pulses | 1‑parameter model (~2 KB Flash, <0.1 ms). Outputs `R0_est` used to compute `ΔR` and flag when `ΔR / R0_fresh > 30 %`. |
| **Abnormal Voltage** (V deviation from OCV) | Multi‑Variate 1D‑CNN Autoencoder | `e_V = MSE(V_raw, V_recon)` per channel | Feature‑wise MSE extracted from the autoencoder's latent reconstruction. |
| **Abnormal Temperature** (`T_surf > 60 °C` or `dT/dt > 1 °C/min`) | Multi‑Variate 1D‑CNN Autoencoder | `e_T = MSE(T_raw, T_recon)` per channel | Same autoencoder; a spike **only** in the temperature channel → flag. |
| **Internal Short Circuit (ISC)** (soft‑short + voltage dip) | Multi‑Variate 1D‑CNN Autoencoder | Combined `e_V` + `e_T` pattern | Simultaneous voltage‑drop **and** temperature‑spike MSE → ISC flag. |

### 4.1 Feature‑Wise MSE Isolation Logic  

The Autoencoder outputs a reconstruction tensor `\hat{X}` of shape `(batch, window, 3)` (V, I, T). For each window we compute:

```
MSE_channel = (1 / N) * Σ_{t=1}^{N} (x_channel[t] - \hat{x}_channel[t])²
```

where `channel ∈ {V, I, T}`.  

- **Abnormal Temp:** `MSE_T > τ_T` **and** `MSE_V < τ_V`, `MSE_I < τ_I`.  
- **Abnormal Voltage:** `MSE_V > τ_V` **and** `MSE_T < τ_T`, `MSE_I < τ_I`.  
- **ISC:** `MSE_V > τ_V` **and** `MSE_T > τ_T` **both** exceed their thresholds (often with `MSE_I` moderate).  

Thresholds `τ_·` are set on a *per‑cell* validation set (nominal aging + injected faults) using the **Youden J‑statistic** to balance sensitivity/specificity. The thresholds are then quantized (INT8) alongside the network weights.

---

## 5. Dynamic Baseline & Synthesis Strategy  

### 5.1 Establishing the "Normal" Baseline  

1. **Collect Longitudinal Reference**  
   - Use the *Low‑Current OCV* and *Incremental Current OCV* runs from **healthy** cells (SOH ≈ 1.0) at all three temperatures (0 °C, 25 °C, 45 °C). These provide the ground‑truth `OCV(z)` curve, diffusion time constants (`τ1, τ2`), and fresh R0.  

2. **OCV Data Processing**
   - Low‑Current OCV files are parsed to extract the equilibrium voltage‑vs‑SOC curve `OCV(z)` for each temperature.
   - Incremental‑Current OCV files provide pulse‑response data for extracting R0, τ1, τ2 via exponential curve fitting.
   - These parameters are stored in `2_Preprocessed_Baselines/aging_profiles/` as JSON per cell per temperature.
   - The IR regression model (§4, row 3) is trained on these extracted R0 values.

3. **Dynamic‑Profile Nominal Sub‑set**  
   - From the three dynamic profiles (DST, FUDS, US06) select runs at all three temperatures (0 °C, 25 °C, 45 °C) with **no** injected faults.  
   - Compute per‑cell moving‑average statistics: `μ_V(t)`, `μ_I(t)`, `μ_T(t)` over a 60‑s window. These form the *baseline time‑series* that the Autoencoder learns to reconstruct.  

4. **Aging Envelope**  
   - Apply DTW warping (α from 1.0 → 1.4 in steps of 0.05) to the baseline dynamic windows to simulate progressive SOH loss.  
   - The resulting ensemble constitutes the **degradation‑aware baseline** that the training set will span.  

5. **Baseline Calibration**  
   - The Autoencoder is trained to minimize MSE on this mixed (raw + DTW‑warped) set. After training, the *reconstruction error distribution* under **nominal** (no‑fault) conditions defines the statistical thresholds (mean + 3σ per channel).  

### 5.2 Synthetic Fault Injection  

| Fault | Injection Method | Python‑level tweak |
|-------|------------------|---------------------|
| **ISC (soft)** | Add a parallel leakage resistance `R_isc` (50‑500 Ω) to the equivalent circuit model; modify voltage: `V_measured = V_ideal - I·R_isc`. | In the raw time‑series, subtract `I * R_isc` per sample; optionally add a modest temperature bump (`+1–2 °C`) to mimic exothermic heat. |
| **Sudden V/T drop** | Clip the voltage trajectory at a random point to simulate a sudden cell voltage dip; similarly truncate temperature. | `V[t:] = V[t:] * 0.95` (5 % drop) and `T[t:] = T[t:] - 2`. |
| **Inrush** | Insert a current step `ΔI` of 5 A lasting 2 s. | `I[t:t+2s] += 5`. |
| **Overcharge** | Force voltage beyond 4.25 V for N samples. | Directly set `V[t] = 4.30` for a window. |

- The injected anomalies are **mixed** at a low proportion (≈ 5 % of total windows) into the training set.  
- After each training epoch, reconstruction errors are inspected; thresholds are **re‑tuned** (moving‑average of per‑channel MSE) to maintain a target False‑Positive Rate (< 1 % on nominal windows).  

### 5.3 NREL Battery Failure Databank Integration

The NREL Battery Failure Databank (`Datasets/General Thermal Runaway/battery-failure-databank-revision2-feb24.xlsx`) provides **365 real‑world cell‑level thermal runaway events** with experimentally measured metadata including trigger temperature, total energy yield, conductive heat‑loss rate, cell format, and failure mechanism.

1. **Physics‑Informed Time‑Series Generation**  
   - Since the databank contains summary statistics (not raw time‑series), a physics‑informed generator extrapolates a **180‑second thermal runaway trajectory** per event using the recorded:
     - `Avg-Cell-Temp-At-Trigger-degC` → defines the onset temperature for exponential thermal excursion.
     - `Cell-Nominal-Voltage-V` → defines the voltage collapse profile.
     - `Corrected-Total-Energy-Yield-kJ` → scales the severity of the thermal spike.
   - Each trajectory includes three phases: **Normal** (t < 60 s, label 0), **Heating/Warning** (60 s ≤ t < 120 s, label 1), and **Catastrophic Runaway** (t ≥ 120 s, label 2).

2. **Integration with Training Pipeline**  
   - The 365 generated failure trajectories (65,700 total samples) are stored in `4_Synthesized_Anomalies/nrel_failure_trajectories/`.
   - These provide the model with realistic catastrophic failure patterns that complement the synthetic fault injections in §5.2.
   - During Autoencoder training, NREL failure windows serve as **out‑of‑distribution** examples that should produce high reconstruction error — they validate that thresholds are correctly calibrated.

---

## 6. Thermal Runaway Inference Logic (Probabilistic State‑Machine)  

The ESP32 runs a **lightweight state‑machine** that chronologically evaluates flags from three sources and outputs a **risk percentage** (0‑100 %).

### 6.1 Flag Sources (binary, updated each window)

| Source | Flag | Production Rule |
|--------|------|-----------------|
| **Physics** | `F_OV`, `F_INRUSH`, `F_TEMP`, `F_DROP` | `F_OV = V > 4.25 V` (3 consecutive); `F_INRUSH = |dI/dt| > 8 A/s`; `F_TEMP = T > 60 °C` OR `dT/dt > 1 °C/min`; `F_DROP = dV/dt_rest < -0.5 mV/min`. |
| **Regression (IR)** | `F_IR` | `ΔR / R0_fresh > 0.30` (computed from latest DCIR pulse). |
| **Autoencoder** | `F_AE_V`, `F_AE_T`, `F_AE_ISC` | Per‑channel MSE exceeds τ (see §4.1). |

### 6.2 Temporal Persistence & Hysteresis  

- Each flag must be **TRUE for N = 3 consecutive windows** (≈ 3 s) before it is considered active; otherwise it resets to FALSE. This prevents single‑sample noise from propagating.  

- **Risk score calculation** (after persistence):

```
risk = 0.0
if F_OV:           risk += 0.30   # Overcharge is high‑severity
if F_INRUSH:       risk += 0.10   # Inrush alone low, but contributes
if F_TEMP:         risk += 0.25   # Temperature warning
if F_DROP:         risk += 0.20   # ISC heuristic
if F_IR:           risk += 0.15   # IR growth
if F_AE_V:         risk += 0.10   # Autoencoder voltage anomaly
if F_AE_T:         risk += 0.10   # Autoencoder temp anomaly
if F_AE_ISC:       risk += 0.30   # Autoencoder ISC pattern (dominant)
risk = min(risk, 1.0)             # Clamp to [0, 1] range
```

- **Hysteresis:** The system **enters** "High‑Risk" state when `risk ≥ 70 %` and **exits** only when `risk ≤ 50 %` for three consecutive windows. This prevents flapping near the boundary.

### 6.3 Output  

- **`risk_percent`** (integer 0‑100) broadcast over UART/MQTT for the BMS UI.  
- **`active_flags`** bitmask (8 bits) for diagnostics.  
- **`recommended_action`** encoded: `0` = continue monitoring, `1` = increase sampling rate, `2` = trigger shutdown/isolate cell.

---

## 7. Edge Quantization & Deployment Pipeline  

| Step | Tool / Command | Output |
|------|----------------|--------|
| **7.1 Train Float32 Autoencoder** | Keras / TensorFlow `model.fit` on mixed DTW‑augmented data; loss=`mae`; architecture: `Conv1D(16, 3) → DepthwiseConv(8) → Conv1D(8, 3) → Flatten → Dense(16) → Dense(3)` (bottleneck 8 units). | `ae_float32.h5` (≈ 150 KB). |
| **7.2 Post‑Training Quantization (INT8)** | `tflite_convert --optimize DEFAULT --target_spec.supported_ops=SELECT_TF_OPS --experimental_new_quantizer=true --post_training_quantize=UInt8` on the `.h5` model (converted to SavedModel first). | `ae_int8.tflite` (≈ 45 KB). |
| **7.3 Extract C++ Byte Array** | `xxd -i ae_int8.tflite > ae_int8.h` → includes `const unsigned char ae_int8_tflite[] = {...};` | C‑header compiled with ESP‑TFLM. |
| **7.4 IR Regression Quantization** | Simple linear regression coefficients stored as `int16_t` after scaling (e.g., `R0 = (a_int16 * V + b_int16 * I + c_int16) >> 8`). | `< 2 KB` header. |
| **7.5 Physics Rules JSON** | Minimal JSON file `physics_rules.json` (thresholds, N‑persistence). | `< 1 KB`. |
| **7.6 Flash Layout** | - `ae_int8.tflite` + `ae_int8.h` occupy ~45 KB Flash. <br> - Total firmware < 1 MB (OTA‑safe). | Verified on ESP32‑WROOM‑32 (2 MB flash). |
| **7.7 Runtime** | At 1 Hz sampling, the AE runs **every 4 windows** (≈ 0.25 Hz) to stay within < 80 ms inference time and ≤ 200 KB SRAM arena. Physics rules execute every sample (sub‑ms). | Duty‑cycled power profile logged. |

### 7.8 Dependencies

The following Python dependencies are required for the full pipeline:

```text
# Core scientific computing
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0
scikit-learn>=1.2.0

# DTW augmentation
fastdtw>=0.3.4

# Excel data ingestion
openpyxl>=3.1.0
xlrd>=2.0.1

# Autoencoder training & quantization
tensorflow>=2.15.0
tflite-runtime>=2.14.0

# Visualization & reporting
matplotlib>=3.7.0
seaborn>=0.12.0

# Utilities
joblib>=1.2.0
pytest>=7.3.0
```

---

## 8. Model Evaluation Metrics  

### 8.1 Statistical ML Metrics (per‑anomaly, on held‑out Test‑Fault cells)

| Metric | Definition | Target (research acceptance) |
|--------|------------|------------------------------|
| **Precision** | `TP / (TP + FP)` | ≥ 0.85 per anomaly class |
| **Recall** (Sensitivity) | `TP / (TP + FN)` | ≥ 0.80; especially for soft‑ISC |
| **F1‑Score** | Harmonic mean of Precision & Recall | ≥ 0.83 overall; ≥ 0.78 per class |
| **AUROC** | Area under Receiver Operating Characteristic | ≥ 0.92 |
| **AUPRC** | Area under Precision‑Recall Curve (preferred for imbalanced data) | ≥ 0.88 |

*Report per‑cell LOCO‑CV (Leave‑One‑Cell‑Out) and macro‑average across the test set.*

### 8.2 Edge‑Constraint Metrics (measured on actual ESP32)

| Metric | How Measured | Target |
|--------|--------------|--------|
| **Model Size** | `ls -l ae_int8.tflite` (Flash) | **< 200 KB** (actual ≈ 45 KB). |
| **Inference Latency** | `time.ticks_diff` around `interpreter.invoke`; average over 100 runs | **< 80 ms** @ 240 MHz, 1 Hz sampling. |
| **SRAM Arena Usage** | TFLM `microran_alloc_get_size` after model load | **≤ 250 KB** (out of 520 KB total). |
| **Energy per Inference** | `mAh drawn × V_bus / N_inferences` (using built‑in power monitor) | **< 0.5 mJ** per AE run (to support deep‑sleep duty cycling). |
| **False‑Positive Rate (FPR)** | `# windows flagged / # nominal windows` on validation set | **< 1 % / hour** (≈ 0.0003 per 1 s window). |

All metrics must be **logged** (seed, cell ID, SOH level, temperature, TFLite version) in a CSV per experiment for reproducibility.
