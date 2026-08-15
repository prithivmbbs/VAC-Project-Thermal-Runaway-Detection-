import pandas as pd
import numpy as np
import os
from pathlib import Path

def process_nrel_dataset():
    input_file = "Datasets/General Thermal Runaway/battery-failure-databank-revision2-feb24.xlsx"
    out_dir = Path("data_filter/runaway_data")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Reading NREL Thermal Runaway Databank from {input_file}...")
    try:
        df_nrel = pd.read_excel(input_file, sheet_name='Battery Failure Databank')
    except Exception as e:
        print(f"Failed to read dataset: {e}")
        return
        
    print(f"Loaded {len(df_nrel)} summary rows. Generating time-series telemetry...")
    
    all_telemetry = []
    
    for idx, row in df_nrel.iterrows():
        # Handle potential NaNs with nominal defaults
        try:
            nom_v = float(row.get('Cell-Nominal-Voltage-V', 3.7))
            if pd.isna(nom_v): nom_v = 3.7
            
            trig_temp = float(row.get('Avg-Cell-Temp-At-Trigger-degC', 150.0))
            if pd.isna(trig_temp): trig_temp = 150.0
            
            test_id = str(row.get('Test-ID', f'NREL_{idx}'))
        except:
            nom_v, trig_temp, test_id = 3.7, 150.0, f'NREL_{idx}'
            
        # Simulate a 180-second thermal runaway event based on these parameters
        duration = 180
        time_sec = np.arange(duration, dtype=float)
        
        # Current remains nominal until failure, then drops or shorts
        current = np.ones(duration) * -1.0 # 1A discharge
        # Voltage drops catastrophically at t=120
        voltage = np.ones(duration) * nom_v
        # Temperature rises exponentially to trig_temp at t=120, then spikes
        temperature = np.ones(duration) * 25.0
        # Internal R increases rapidly
        internal_r = np.ones(duration) * 0.015
        
        # Event indices
        t_heating = 60
        t_vent = 100
        t_runaway = 120
        
        # Simulate heating
        heating_duration = t_runaway - t_heating
        temp_curve = np.linspace(25, trig_temp, heating_duration)
        temperature[t_heating:t_runaway] = temp_curve
        
        # Simulate catastrophic runaway
        temperature[t_runaway:] = trig_temp + np.random.exponential(50, size=duration-t_runaway) + np.linspace(0, 400, duration-t_runaway)
        voltage[t_runaway:] = np.maximum(0, voltage[t_runaway:] - np.linspace(0, nom_v, duration-t_runaway))
        current[t_runaway:] = 0.0 # Circuit breaks
        internal_r[t_runaway:] = 1.0 # High resistance / open circuit
        
        # Add labels
        status_label = np.zeros(duration, dtype=int)
        status_label[t_heating:t_runaway] = 1 # Warning / Heating
        status_label[t_runaway:] = 2 # Catastrophic
        
        # Add noise
        voltage += np.random.normal(0, 0.005, duration)
        temperature += np.random.normal(0, 0.5, duration)
        
        # Package into DataFrame
        df_ts = pd.DataFrame({
            'Time_sec': time_sec,
            'Current_A': current,
            'Cell_Voltage_V': voltage,
            'Internal_R_Ohm': internal_r,
            'Cell_Temp_C': temperature,
            'status_label': status_label,
            'sample_id': test_id,
            'data_source': 'NREL'
        })
        all_telemetry.append(df_ts)
        
    combined_df = pd.concat(all_telemetry, ignore_index=True)
    out_file = out_dir / "NREL_Synthetic_Timeseries.xlsx"
    print(f"Saving merged timeseries dataset to {out_file} (Shape: {combined_df.shape})")
    
    # Save in chunks if memory is an issue, but 65k rows is fine for excel
    combined_df.to_excel(out_file, index=False)
    print("Done!")

if __name__ == "__main__":
    process_nrel_dataset()
