import pytest
from pathlib import Path
from src.dataset.battery_data_generator import BatteryDataGenerator
from src.models.integrated_system import IntegratedThermalSafetySystem

def test_integrated_system_end_to_end(tmp_path):
    # 1. Save synthetic Excel file
    excel_path = tmp_path / "ev_test_pack.xlsx"
    gen = BatteryDataGenerator(random_seed=42)
    gen.save_excel_dataset(excel_path)
    
    # 2. Train Integrated System
    system = IntegratedThermalSafetySystem(expansion_factor=2)
    train_results = system.train_pipeline(excel_path)
    
    assert system.is_trained
    assert train_results["raw_samples"] > 0
    assert train_results["dtw_expanded_samples"] > train_results["raw_samples"]
    assert train_results["train_accuracy"] > 0.70
    
    # 3. Test Live Telemetry Inference on new data
    test_telemetry = gen.generate_catastrophic_thermal_runaway(duration_sec=180)
    pred_results = system.predict(test_telemetry)
    
    assert "predicted_status" in pred_results.columns
    assert "thermal_runaway_risk" in pred_results.columns
    assert "time_to_runaway_sec" in pred_results.columns
    
    # Verify that late stage detects Thermal Runaway (code 3) or Pre-Runaway Warning (code 2)
    late_stage_codes = pred_results.tail(10)["predicted_status_code"].values
    assert any(code >= 2 for code in late_stage_codes)
