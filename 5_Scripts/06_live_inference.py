"""
06_live_inference.py
====================
Real-time / Live Sensor Inference Runner for Battery Thermal Runaway Anomaly Detection.

Accepts Voltage (V) and Temperature (C) readings (with optional Current in Amps).
Buffers readings into a rolling 10-second window, scales the data, and runs inference
using the trained INT8 TFLite model (or Float32 model) and physics rules engine.
"""

import json
import joblib
import numpy as np
import tensorflow as tf
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "6_Edge_Models"
SCALER_PATH = BASE_DIR / "2_Preprocessed_Baselines" / "windows_10s" / "scalers" / "scaler_FUDS_25deg.pkl"
TFLITE_PATH = MODELS_DIR / "ae_int8" / "ae_int8.tflite"
RULES_PATH = MODELS_DIR / "physics_rules.json"

class LiveAnomalyDetector:
    def __init__(self, scaler_path=SCALER_PATH, model_path=TFLITE_PATH, rules_path=RULES_PATH):
        # Load Scaler
        if not Path(scaler_path).exists():
            raise FileNotFoundError(f"Scaler not found at {scaler_path}")
        self.scaler = joblib.load(scaler_path)
        
        # Load Physics Rules / Thresholds
        with open(rules_path, "r") as f:
            self.rules = json.load(f)
            
        self.tau_V = self.rules["tau_V"]
        self.tau_I = self.rules["tau_I"]
        self.tau_T = self.rules["tau_T"]
        
        # Load TFLite Model
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Buffer for 10-second sliding window
        self.window_size = 10
        self.raw_buffer = [] # list of [V, I, T]
        
    def push_sample(self, voltage_v: float, temp_c: float, current_a: float = 0.0):
        """
        Pushes a single live sample [Voltage, Current, Temperature] into the 10s buffer.
        """
        sample = [voltage_v, current_a, temp_c]
        self.raw_buffer.append(sample)
        
        if len(self.raw_buffer) > self.window_size:
            self.raw_buffer.pop(0)
            
    def is_ready(self) -> bool:
        """Returns True once 10 samples are gathered."""
        return len(self.raw_buffer) == self.window_size

    def predict(self):
        """
        Runs inference on the current 10-second window.
        Returns:
            dict containing channel MAEs, threshold status, and risk level.
        """
        if not self.is_ready():
            return {"status": "WAITING_FOR_DATA", "samples_collected": len(self.raw_buffer)}
            
        raw_arr = np.array(self.raw_buffer, dtype=np.float32) # (10, 3)
        
        # 1. Standardize using fitted scaler
        norm_arr = self.scaler.transform(raw_arr) # (10, 3)
        
        # 2. Prepare for INT8 TFLite model
        in_scale, in_zero_point = self.input_details[0]['quantization']
        out_scale, out_zero_point = self.output_details[0]['quantization']
        
        if in_scale > 0:
            int8_input = np.round(norm_arr / in_scale + in_zero_point).astype(np.int8)
            int8_input = np.expand_dims(int8_input, axis=0) # (1, 10, 3)
            self.interpreter.set_tensor(self.input_details[0]['index'], int8_input)
            self.interpreter.invoke()
            int8_output = self.interpreter.get_tensor(self.output_details[0]['index'])
            recon_norm = (int8_output.astype(np.float32) - out_zero_point) * out_scale
            recon_norm = recon_norm[0] # (10, 3)
        else:
            # Fallback to float32 inference
            float_input = np.expand_dims(norm_arr, axis=0).astype(np.float32)
            self.interpreter.set_tensor(self.input_details[0]['index'], float_input)
            self.interpreter.invoke()
            recon_norm = self.interpreter.get_tensor(self.output_details[0]['index'])[0]

        # 3. Calculate Mean Absolute Error (MAE) per channel
        mae = np.mean(np.abs(norm_arr - recon_norm), axis=0) # [MAE_V, MAE_I, MAE_T]
        
        mae_V, mae_I, mae_T = mae[0], mae[1], mae[2]
        
        v_anom = bool(mae_V > self.tau_V)
        i_anom = bool(mae_I > self.tau_I)
        t_anom = bool(mae_T > self.tau_T)
        
        # Evaluate risk level
        anom_count = sum([v_anom, i_anom, t_anom])
        if anom_count == 0:
            risk = "NORMAL"
        elif anom_count == 1:
            risk = "LOW_RISK"
        elif anom_count == 2:
            risk = "MEDIUM_RISK"
        else:
            risk = "HIGH_RISK_THERMAL_RUNAWAY_WARNING"

        return {
            "status": "OK",
            "MAE_Voltage": round(float(mae_V), 5),
            "MAE_Temperature": round(float(mae_T), 5),
            "MAE_Current": round(float(mae_I), 5),
            "Threshold_V_Exceeded": v_anom,
            "Threshold_T_Exceeded": t_anom,
            "Risk_Level": risk,
            "Raw_Window_Mean_V": round(float(np.mean(raw_arr[:, 0])), 3),
            "Raw_Window_Mean_T": round(float(np.mean(raw_arr[:, 2])), 2)
        }

if __name__ == "__main__":
    print("Initializing Live Anomaly Detector...")
    detector = LiveAnomalyDetector()
    
    print("\n--- Simulating 10 seconds of Normal Sensor Data (V=3.7V, T=25.0C) ---")
    for i in range(10):
        detector.push_sample(voltage_v=3.70, temp_c=25.0, current_a=0.0)
    print("Inference Result:", json.dumps(detector.predict(), indent=2))
    
    print("\n--- Simulating Thermal Anomaly (V=3.10V drop, T=45.0C rise) ---")
    for i in range(10):
        detector.push_sample(voltage_v=3.10, temp_c=45.0, current_a=0.0)
    print("Inference Result:", json.dumps(detector.predict(), indent=2))
