"""
Configuration parameters for EV Battery Thermal Runaway Detection & DTW Machine Learning System.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models_saved"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Excel Column Synonyms (Fuzzy Mapping for EV Battery datasets)
COLUMN_MAPPINGS = {
    "voltage": ["voltage", "v_cell", "v", "volts", "cell_voltage", "voltage_v"],
    "current": ["current", "i_cell", "i", "amps", "current_a", "cell_current"],
    "temperature": ["temperature", "temp", "t_degc", "t", "cell_temp", "temperature_c", "temp_c"],
    "time": ["time", "t_sec", "timestamp", "time_s", "test_time", "seconds"],
    "internal_resistance": ["internal_resistance", "r_int", "resistance", "r_mOhm", "ir", "r"]
}

# Physical Features Used for ML Training
CORE_FEATURES = [
    "voltage",
    "current",
    "temperature",
    "dT_dt",       # Rate of temperature rise (°C/s)
    "dV_dt",       # Rate of voltage drop (V/s)
    "internal_resistance"
]

DTW_DERIVED_FEATURES = [
    "dtw_runaway_dist",
    "dtw_stress_dist",
    "dtw_normal_dist",
    "dtw_warp_cost",
    "dtw_min_path_ratio"
]

FEATURE_COLUMNS = CORE_FEATURES + DTW_DERIVED_FEATURES

# Thermal Runaway Classification Status Labels
STATUS_LABELS = {
    0: "Normal",
    1: "Thermal Stress",
    2: "Pre-Runaway Warning",
    3: "Critical Thermal Runaway"
}

# Physical Safety Thresholds for Early Warning (EV Battery standard)
THRESHOLDS = {
    "max_safe_temp": 55.0,         # °C
    "thermal_stress_temp": 65.0,    # °C
    "pre_runaway_dT_dt": 1.0,      # °C/s (Fast temperature rise)
    "critical_dT_dt": 3.0,         # °C/s (Catastrophic thermal runaway trigger)
    "min_cell_voltage": 2.5,       # V (Over-discharge threshold)
    "max_cell_voltage": 4.35       # V (Overcharge breakdown threshold)
}

# DTW Expander Parameters
DTW_CONFIG = {
    "expansion_factor": 5,        # 1 dataset sample -> 5 synthetic warped variations
    "max_warp_ratio": 0.25,       # Max non-linear time stretch/compression (25%)
    "noise_std_voltage": 0.01,    # Voltage sensor noise
    "noise_std_temp": 0.2,        # Temp sensor noise (°C)
    "window_size": 30             # Time series window length in samples
}

# General ML Model Hyperparameters
ML_CONFIG = {
    "n_estimators": 150,
    "max_depth": 8,
    "random_state": 42,
    "test_size": 0.2,
    "use_gpu": True  # Enable GPU acceleration via CUDA
}
