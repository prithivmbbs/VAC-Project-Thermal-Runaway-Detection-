import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from src.dataset.excel_loader import ExcelBatteryDataLoader
from src.dataset.battery_data_generator import BatteryDataGenerator

def test_excel_loader_with_synthetic_excel(tmp_path):
    # Generate temporary synthetic Excel file
    gen = BatteryDataGenerator(random_seed=42)
    excel_path = tmp_path / "test_battery.xlsx"
    gen.save_excel_dataset(excel_path)
    
    loader = ExcelBatteryDataLoader()
    sheets_data = loader.load_excel_file(excel_path)
    
    assert len(sheets_data) == 4
    assert "Cell_01_Normal" in sheets_data
    
    df_normal = sheets_data["Cell_01_Normal"]
    assert "voltage" in df_normal.columns
    assert "temperature" in df_normal.columns
    assert "dT_dt" in df_normal.columns
    assert "dV_dt" in df_normal.columns
    assert "status_label" in df_normal.columns

def test_consolidated_dataset_loading(tmp_path):
    gen = BatteryDataGenerator(random_seed=123)
    excel_path = tmp_path / "sample_ev_pack.xlsx"
    gen.save_excel_dataset(excel_path)
    
    loader = ExcelBatteryDataLoader()
    full_df = loader.load_dataset(excel_path)
    
    assert not full_df.empty
    assert len(full_df) >= 1200
    assert "sheet_name" in full_df.columns
