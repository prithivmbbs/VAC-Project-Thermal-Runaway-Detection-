"""
Interactive Real-Time EV Battery Channel Monitor Demo.
Streams real experimental data from the NREL/NASA battery-failure-databank.
Displays real-time sensor metrics and early warning alerts.
"""

import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.models.integrated_system import IntegratedThermalSafetySystem
from src.dataset.excel_loader import ExcelBatteryDataLoader
import config

def run_live_demo():
    print("\n" + "░" * 75)
    print("   REAL-TIME EV BATTERY MONITORING DEMO (REAL TEST RUNAWAY DATA)   ")
    print("░" * 75)

    dataset_file = Path("Datasets/General Thermal Runaway/battery-failure-databank-revision2-feb24.xlsx")
    
    if not dataset_file.exists():
        print(f"Error: Real dataset file not found at: {dataset_file}")
        return
        
    print("Initializing & loading trained DTW + ML pipeline...")
    system = IntegratedThermalSafetySystem(model_type="rf", expansion_factor=3)
    
    # Train/Fit pipeline on the real databank
    system.train_pipeline(dataset_file)
    
    # Load raw data from the first sheet to stream as simulation
    loader = ExcelBatteryDataLoader()
    sheets = loader.load_excel_file(dataset_file)
    
    if not sheets:
        print("Error: No data sheets loaded.")
        return
        
    first_sheet_name = list(sheets.keys())[0]
    stream_df = sheets[first_sheet_name]
    
    print(f"\nStreaming live sensor feed from real test sheet: {first_sheet_name}")
    print("-" * 88)
    print(f"{'Time(s)':<8} | {'Voltage(V)':<10} | {'Temp(°C)':<9} | {'dT/dt(°C/s)':<12} | {'Risk Score':<11} | {'Status':<22}")
    print("-" * 88)
    
    # Run streaming inference
    window_results = system.predict(stream_df)
    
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
        time.sleep(0.05)  # Slight delay to simulate streaming feed
        
    print("-" * 88)
    print("Demo completed successfully. Streamed all experimental failure data.")

if __name__ == "__main__":
    run_live_demo()
