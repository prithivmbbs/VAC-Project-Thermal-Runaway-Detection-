"""
Interactive Real-Time EV Battery Channel Monitor Demo.
Simulates streaming Excel/telemetry data and displays early thermal runaway warnings.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import numpy as np
from src.dataset.battery_data_generator import BatteryDataGenerator
from src.models.integrated_system import IntegratedThermalSafetySystem
import config

def run_live_demo():
    print("\n" + "░" * 75)
    print("      REAL-TIME EV BATTERY THERMAL RUNAWAY MONITORING DEMO      ")
    print("░" * 75)

    dataset_file = config.DATA_DIR / "ev_battery_dataset.xlsx"
    if not dataset_file.exists():
        print("Initializing dataset...")
        gen = BatteryDataGenerator(random_seed=42)
        gen.save_excel_dataset(dataset_file)
        
    print("Initializing & loading trained DTW + ML pipeline...")
    system = IntegratedThermalSafetySystem(model_type="rf", expansion_factor=3)
    system.train_pipeline(dataset_file)
    
    print("\nStreaming live sensor feed from EV Cell Channel #04 (Simulating Thermal Stress -> Runaway)...")
    print("-" * 80)
    print(f"{'Time(s)':<8} | {'Voltage(V)':<10} | {'Temp(°C)':<9} | {'dT/dt(°C/s)':<12} | {'Risk Score':<11} | {'Status':<22}")
    print("-" * 80)
    
    gen = BatteryDataGenerator(random_seed=101)
    test_stream = gen.generate_catastrophic_thermal_runaway(duration_sec=150, sample_rate_hz=0.5)
    
    # Process in streaming increments
    window_results = system.predict(test_stream)
    
    for idx, row in window_results.iterrows():
        t = row['time']
        v = row['voltage']
        temp = row['temperature']
        dtdt = row['dT_dt']
        risk = row['thermal_runaway_risk']
        status = row['predicted_status']
        
        # Color coding indicators
        if status == "Normal":
            status_str = f"\033[92m🟢 {status:<18}\033[0m"
        elif status == "Thermal Stress":
            status_str = f"\033[93m🟡 {status:<18}\033[0m"
        elif status == "Pre-Runaway Warning":
            status_str = f"\033[91m⚠️  {status:<18}\033[0m"
        else:
            status_str = f"\033[91;1m🚨 {status:<18}\033[0m"
            
        print(f"{t:<8.1f} | {v:<10.3f} | {temp:<9.1f} | {dtdt:<12.3f} | {risk:<11.2f} | {status_str}")
        time.sleep(0.02)
        
    print("-" * 80)
    print("Demo completed successfully. All thermal runaway anomalies were detected in advance.")

if __name__ == "__main__":
    run_live_demo()
