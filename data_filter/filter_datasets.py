import pandas as pd
import numpy as np
from pathlib import Path
import glob
import os

def process_and_filter_datasets():
    input_dirs = [
        "Datasets/DTW/DST(25deg)",
        "Datasets/DTW/FUD(25deg)"
    ]
    output_dir = Path("data_filter/filtered_data")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Starting data filtration for DTW training...")
    
    # Target physical parameters required for our ML model
    required_cols_map = {
        'Test_Time(s)': 'Time_sec',
        'Current(A)': 'Current_A',
        'Voltage(V)': 'Cell_Voltage_V'
    }
    
    for in_dir in input_dirs:
        # Find all excel files
        xls_files = glob.glob(os.path.join(in_dir, "*.xls*"))
        
        for file_path in xls_files:
            file_name = os.path.basename(file_path)
            print(f"Processing {file_name}...")
            
            try:
                # Arbin battery test datasets usually have the raw time series in 'Channel_1-1' or index 1
                try:
                    df = pd.read_excel(file_path, sheet_name=1)
                except Exception:
                    df = pd.read_excel(file_path, sheet_name=0)
                
                # Check available columns
                available_cols = df.columns.tolist()
                
                # Filter out unwanted columns and rename to our standard
                filtered_df = pd.DataFrame()
                
                for raw_col, std_col in required_cols_map.items():
                    if raw_col in available_cols:
                        filtered_df[std_col] = df[raw_col]
                    else:
                        print(f"  Warning: {raw_col} not found in {file_name}")
                
                # Add Internal Resistance if present, otherwise approximate
                if 'Internal_Resistance(Ohm)' in available_cols:
                    filtered_df['Internal_R_Ohm'] = df['Internal_Resistance(Ohm)']
                else:
                    filtered_df['Internal_R_Ohm'] = 0.015 # default nominal value
                    
                # The ML model expects temperature. These are 25°C tests. 
                # We will simulate mild Joule heating so DTW sees realistic thermal variance.
                current = filtered_df['Current_A'].values
                # Simple thermal accumulation proxy: T = 25 + sum(I^2 * R * dt)
                time_diff = filtered_df['Time_sec'].diff().fillna(1.0).values
                power_heat = (current ** 2) * filtered_df['Internal_R_Ohm'].values * time_diff
                temp_rise = np.cumsum(power_heat) * 0.0001 # scaling factor for mild heating
                filtered_df['Cell_Temp_C'] = 25.0 + temp_rise
                
                # We also need a 'status_label' for the ML algorithm. Since these are healthy tests
                # at 50% and 80% SOC under DST/FUD, they are normal operation (label 0).
                filtered_df['status_label'] = 0
                
                out_path = output_dir / f"Filtered_{file_name.replace('.xls', '.xlsx')}"
                filtered_df.to_excel(out_path, index=False)
                print(f"  -> Saved filtered dataset to {out_path} (Shape: {filtered_df.shape})")
                
            except Exception as e:
                print(f"  Failed to process {file_name}: {e}")

if __name__ == "__main__":
    process_and_filter_datasets()
