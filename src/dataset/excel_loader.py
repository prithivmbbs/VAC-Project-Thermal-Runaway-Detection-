"""
Excel & CSV Battery Data Preprocessor & Loader.
Parses multi-sheet EV battery telemetry workbooks, standardizes column headers,
handles missing values, and computes physical rate of change features (dT/dt, dV/dt).
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Union, Tuple, Optional
from pathlib import Path
import config

class ExcelBatteryDataLoader:
    """
    DataLoader for EV Battery experiment datasets stored as Excel (.xlsx/.xls) or CSV files.
    Supports multi-sheet workbooks representing multiple battery cells or testing channels.
    """
    
    def __init__(self, column_mappings: Optional[Dict[str, List[str]]] = None):
        self.column_mappings = column_mappings or config.COLUMN_MAPPINGS

    def _normalize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map varying raw Excel column names (e.g. 'Volts', 'Temp_degC', 'Cell_V')
        to standardized feature names ('voltage', 'temperature', 'current', etc.).
        """
        df = df.copy()
        raw_cols = df.columns
        rename_dict = {}
        
        for col in raw_cols:
            col_str = str(col).strip().lower().replace(" ", "_")
            
            # Use exact matches against expected synonyms instead of substring matching
            if col_str in ["time", "timestamp", "seconds", "t_sec", "time_sec", "time_s", "test_time"]:
                rename_dict[col] = "time"
            elif col_str in ["temp", "temperature", "t_degc", "cell_temp", "degc", "temp_c", "cell_temp_c"]:
                rename_dict[col] = "temperature"
            elif col_str in ["volt", "v_cell", "cell_v", "voltage", "volts", "cell_voltage", "voltage_v"]:
                rename_dict[col] = "voltage"
            elif col_str in ["curr", "current", "i_cell", "amps", "i_a", "current_a", "cell_current"]:
                rename_dict[col] = "current"
            elif col_str in ["resist", "internal_r", "r_int", "r_ohm", "mohm", "ir", "internal_resistance"]:
                rename_dict[col] = "internal_resistance"
            elif col_str in ["status", "label", "target", "state", "runaway", "status_label"]:
                rename_dict[col] = "status_label"
                
        df = df.rename(columns=rename_dict)
        return df

    def _ensure_physical_defaults(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fill missing required physical columns with reasonable estimates if absent.
        """
        df = df.copy()
        if "time" not in df.columns:
            df["time"] = np.arange(len(df), dtype=float)
        
        if "voltage" not in df.columns:
            df["voltage"] = 3.7  # Nominal Li-ion voltage
            
        if "current" not in df.columns:
            df["current"] = 0.0
            
        if "temperature" not in df.columns:
            df["temperature"] = 25.0
            
        if "internal_resistance" not in df.columns:
            df["internal_resistance"] = 0.015  # 15 mOhm nominal
            
        return df

    def compute_derivatives(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute physics-based derivatives:
        - dT/dt: Rate of temperature rise (°C/s)
        - dV/dt: Rate of voltage change (V/s)
        """
        df = df.copy()
        
        # Ensure critical columns are numeric to avoid sorting or computation errors with str vs float
        for col in ["time", "temperature", "voltage", "current", "internal_resistance", "status_label"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Sort by time
        df = df.sort_values("time").reset_index(drop=True)
        
        # Interpolate missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].interpolate(method="linear").bfill().ffill()
        
        time_diff = df["time"].diff().fillna(1.0)
        time_diff = np.where(time_diff <= 0, 1.0, time_diff) # Avoid division by zero
        
        # Temperature derivative (dT/dt) with smoothing
        temp_diff = df["temperature"].diff().fillna(0.0)
        df["dT_dt"] = (temp_diff / time_diff).rolling(window=3, min_periods=1, center=True).mean()
        
        # Voltage derivative (dV/dt) with smoothing
        volt_diff = df["voltage"].diff().fillna(0.0)
        df["dV_dt"] = (volt_diff / time_diff).rolling(window=3, min_periods=1, center=True).mean()
        
        return df

    def assign_runaway_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Assign thermal runaway severity labels based on EV battery physical criteria if not provided:
        0: Normal (T < 55°C, dT/dt < 0.5)
        1: Thermal Stress (55°C <= T < 65°C or 0.5 <= dT/dt < 1.0)
        2: Pre-Runaway Warning (65°C <= T < 80°C or 1.0 <= dT/dt < 3.0)
        3: Critical Thermal Runaway (T >= 80°C or dT/dt >= 3.0)
        """
        df = df.copy()
        if "status_label" in df.columns:
            return df
            
        conditions = [
            (df["temperature"] >= 80.0) | (df["dT_dt"] >= config.THRESHOLDS["critical_dT_dt"]),
            (df["temperature"] >= 65.0) | (df["dT_dt"] >= config.THRESHOLDS["pre_runaway_dT_dt"]),
            (df["temperature"] >= 55.0) | (df["dT_dt"] >= 0.5),
        ]
        choices = [3, 2, 1]
        df["status_label"] = np.select(conditions, choices, default=0)
        return df

    def load_excel_file(self, filepath: Union[str, Path]) -> Dict[str, pd.DataFrame]:
        """
        Load an Excel file (.xlsx or .xls) and return a dictionary of clean DataFrames per sheet.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Excel file not found: {filepath}")
            
        xls = pd.ExcelFile(filepath)
        sheets_data = {}
        
        for sheet_name in xls.sheet_names:
            # Skip documentation or non-data sheets
            if sheet_name.lower() in ["disclaimer", "readme", "index", "notes"]:
                continue
                
            raw_df = pd.read_excel(xls, sheet_name=sheet_name)
            if raw_df.empty:
                continue
            
            clean_df = self._normalize_column_names(raw_df)
            clean_df = self._ensure_physical_defaults(clean_df)
            clean_df = self.compute_derivatives(clean_df)
            clean_df = self.assign_runaway_labels(clean_df)
            
            sheets_data[sheet_name] = clean_df
            
        return sheets_data

    def load_dataset(self, file_or_dir: Union[str, Path]) -> pd.DataFrame:
        """
        Load single or multiple Excel/CSV files and return a consolidated Pandas DataFrame.
        """
        path = Path(file_or_dir)
        all_dfs = []
        
        if path.is_file():
            if path.suffix in [".xlsx", ".xls"]:
                sheets = self.load_excel_file(path)
                for sheet_name, df in sheets.items():
                    df["sheet_name"] = sheet_name
                    df["file_name"] = path.name
                    all_dfs.append(df)
            elif path.suffix == ".csv":
                raw_df = pd.read_csv(path)
                clean_df = self._normalize_column_names(raw_df)
                clean_df = self._ensure_physical_defaults(clean_df)
                clean_df = self.compute_derivatives(clean_df)
                clean_df = self.assign_runaway_labels(clean_df)
                clean_df["file_name"] = path.name
                all_dfs.append(clean_df)
        elif path.is_dir():
            for file_path in path.rglob("*.*"):
                if file_path.suffix in [".xlsx", ".xls", ".csv"]:
                    sub_df = self.load_dataset(file_path)
                    all_dfs.append(sub_df)
                    
        if not all_dfs:
            raise ValueError(f"No valid Excel or CSV battery files found at {path}")
            
        return pd.concat(all_dfs, ignore_index=True)
