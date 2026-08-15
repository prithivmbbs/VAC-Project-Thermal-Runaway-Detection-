"""
High-fidelity EV Battery Telemetry & Thermal Runaway Dataset Simulator.
Generates realistic multi-sheet Excel (.xlsx) workbooks and CSV files replicating
EV battery normal cycles, overcharging, internal short circuits, and thermal runaway.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Union, Tuple
import config

class BatteryDataGenerator:
    """
    Simulates time-series telemetry for EV battery cells across multiple failure modes.
    Saves outputs as Excel workbooks (.xlsx) with multiple cell channels.
    """

    def __init__(self, random_seed: int = 42):
        np.random.seed(random_seed)

    def generate_normal_cycle(self, duration_sec: int = 300, sample_rate_hz: float = 1.0) -> pd.DataFrame:
        """Simulate a healthy EV battery drive cycle."""
        num_samples = int(duration_sec * sample_rate_hz)
        time = np.linspace(0, duration_sec, num_samples)
        
        # Current fluctuation (+ charging, - discharging)
        current = 20.0 * np.sin(2 * np.pi * time / 60) + np.random.normal(0, 1.0, num_samples)
        voltage = 3.8 + 0.3 * np.sin(2 * np.pi * time / 120) - 0.005 * (time / 60) + np.random.normal(0, 0.005, num_samples)
        voltage = np.clip(voltage, 3.0, 4.2)
        
        # Temperature stabilizes between 25°C and 38°C
        temperature = 25.0 + 0.03 * (time / 1.5) + 3.0 * np.sin(2 * np.pi * time / 300) + np.random.normal(0, 0.1, num_samples)
        internal_resistance = 0.015 + 0.001 * (temperature - 25.0) / 10.0 + np.random.normal(0, 0.0002, num_samples)

        df = pd.DataFrame({
            "Time_sec": time,
            "Cell_Voltage_V": voltage,
            "Current_A": current,
            "Cell_Temp_C": temperature,
            "Internal_R_Ohm": internal_resistance
        })
        return df

    def generate_overcharge_stress(self, duration_sec: int = 300, sample_rate_hz: float = 1.0) -> pd.DataFrame:
        """Simulate overcharge stress leading to thermal elevation."""
        num_samples = int(duration_sec * sample_rate_hz)
        time = np.linspace(0, duration_sec, num_samples)
        
        current = np.full(num_samples, 45.0) + np.random.normal(0, 0.5, num_samples) # High C-rate charging
        
        # Voltage rises beyond safe limit (4.2V -> 4.5V)
        voltage = 3.7 + 0.8 * (time / duration_sec) ** 1.2 + np.random.normal(0, 0.008, num_samples)
        
        # Temperature rises to 70°C
        temperature = 25.0 + 45.0 * (time / duration_sec) ** 1.8 + np.random.normal(0, 0.3, num_samples)
        internal_resistance = 0.015 + 0.02 * (time / duration_sec) ** 2.0 + np.random.normal(0, 0.001, num_samples)

        df = pd.DataFrame({
            "Time_sec": time,
            "Cell_Voltage_V": voltage,
            "Current_A": current,
            "Cell_Temp_C": temperature,
            "Internal_R_Ohm": internal_resistance
        })
        return df

    def generate_internal_short_circuit(self, duration_sec: int = 300, sample_rate_hz: float = 1.0) -> pd.DataFrame:
        """Simulate internal micro-short circuit causing self-discharge and thermal pre-runaway."""
        num_samples = int(duration_sec * sample_rate_hz)
        time = np.linspace(0, duration_sec, num_samples)
        
        # Short circuit onset at t = 100s
        short_onset = 100
        onset_idx = int(short_onset * sample_rate_hz)
        
        current = np.random.normal(0, 0.5, num_samples)
        voltage = np.full(num_samples, 4.1)
        temperature = np.full(num_samples, 28.0)
        internal_resistance = np.full(num_samples, 0.015)
        
        # Post onset behavior
        post_time = time[onset_idx:] - short_onset
        voltage[onset_idx:] = 4.1 - 1.5 * (1 - np.exp(-post_time / 50.0)) + np.random.normal(0, 0.01, len(post_time))
        temperature[onset_idx:] = 28.0 + 55.0 * (post_time / 200.0) ** 1.5 + np.random.normal(0, 0.4, len(post_time))
        internal_resistance[onset_idx:] = 0.015 + 0.05 * (post_time / 200.0) + np.random.normal(0, 0.002, len(post_time))

        df = pd.DataFrame({
            "Time_sec": time,
            "Cell_Voltage_V": voltage,
            "Current_A": current,
            "Cell_Temp_C": temperature,
            "Internal_R_Ohm": internal_resistance
        })
        return df

    def generate_catastrophic_thermal_runaway(self, duration_sec: int = 300, sample_rate_hz: float = 1.0) -> pd.DataFrame:
        """Simulate explosive thermal runaway (e.g. nail penetration / separator collapse)."""
        num_samples = int(duration_sec * sample_rate_hz)
        time = np.linspace(0, duration_sec, num_samples)
        
        event_time = 120
        event_idx = int(event_time * sample_rate_hz)
        
        current = np.random.normal(0, 0.2, num_samples)
        voltage = np.full(num_samples, 4.15)
        temperature = np.full(num_samples, 30.0)
        internal_resistance = np.full(num_samples, 0.012)
        
        # Before event: mild heating
        voltage[:event_idx] -= 0.05 * (time[:event_idx] / event_time)
        temperature[:event_idx] += 10.0 * (time[:event_idx] / event_time)
        
        # At event: instant voltage drop to 0V, explosive temperature spike to 180°C
        post_time = time[event_idx:] - event_time
        voltage[event_idx:] = 0.1 * np.exp(-post_time / 5.0) + np.random.normal(0, 0.01, len(post_time))
        voltage = np.clip(voltage, 0.0, 4.35)
        
        # Exponential thermal runaway spike
        temp_spike = 150.0 * (1 - np.exp(-post_time / 15.0))
        temperature[event_idx:] = 40.0 + temp_spike + np.random.normal(0, 1.0, len(post_time))
        internal_resistance[event_idx:] = 0.5 + np.random.normal(0, 0.05, len(post_time))

        df = pd.DataFrame({
            "Time_sec": time,
            "Cell_Voltage_V": voltage,
            "Current_A": current,
            "Cell_Temp_C": temperature,
            "Internal_R_Ohm": internal_resistance
        })
        return df

    def save_excel_dataset(self, output_filepath: Union[str, Path]) -> Path:
        """
        Generates a multi-sheet Excel workbook containing all 4 battery testing scenarios.
        """
        output_filepath = Path(output_filepath)
        output_filepath.parent.mkdir(parents=True, exist_ok=True)
        
        normal_df = self.generate_normal_cycle()
        overcharge_df = self.generate_overcharge_stress()
        short_df = self.generate_internal_short_circuit()
        runaway_df = self.generate_catastrophic_thermal_runaway()
        
        with pd.ExcelWriter(output_filepath, engine="openpyxl") as writer:
            normal_df.to_excel(writer, sheet_name="Cell_01_Normal", index=False)
            overcharge_df.to_excel(writer, sheet_name="Cell_02_Overcharge", index=False)
            short_df.to_excel(writer, sheet_name="Cell_03_InternalShort", index=False)
            runaway_df.to_excel(writer, sheet_name="Cell_04_ThermalRunaway", index=False)
            
        return output_filepath
