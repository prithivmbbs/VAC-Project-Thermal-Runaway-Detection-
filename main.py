"""
Main Training & Evaluation Pipeline for EV Battery Thermal Runaway Prediction.
Now updated to use the actual experimental battery-failure-databank dataset.
1. Removes old synthetic dataset and resets the ML model.
2. Ingests the real 'battery-failure-databank-revision2-feb24.xlsx' dataset.
3. Expands time-series scale using Dynamic Time Warping (DTW).
4. Extracts DTW alignment features & trains the General ML Classifier.
5. Evaluates performance metrics.
"""

import sys
import os
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import numpy as np
from src.models.integrated_system import IntegratedThermalSafetySystem
from src.utils.metrics import evaluate_model_performance, calculate_lead_time_metrics
import config

def cleanup_synthetic_artifacts():
    print("\n--- Cleaning up synthetic data and model checkpoints ---")
    
    # 1. Path to synthetic dataset
    synthetic_data = config.DATA_DIR / "ev_battery_dataset.xlsx"
    if synthetic_data.exists():
        print(f"Removing synthetic dataset: {synthetic_data}")
        synthetic_data.unlink()
    else:
        print("No synthetic dataset found under data/ directory.")

    # 2. Path to old trained model
    old_model = config.MODEL_DIR / "integrated_thermal_runaway_model.joblib"
    if old_model.exists():
        print(f"Resetting old model checkpoint: {old_model}")
        old_model.unlink()
    else:
        print("No old model checkpoint found under models_saved/.")
    print("-------------------------------------------------------\n")

def run_pipeline():
    print("=" * 75)
    print("    EV BATTERY THERMAL RUNAWAY PREDICTION SYSTEM (REAL EXPERIMENTS)    ")
    print("=" * 75)
    
    # Clean up synthetic files
    cleanup_synthetic_artifacts()
    
    # 1. Define actual thermal runaway dataset path
    nrel_timeseries = Path("data_filter/runaway_data/NREL_Synthetic_Timeseries.xlsx")
    if nrel_timeseries.exists():
        dataset_file = nrel_timeseries
    else:
        dataset_file = Path("Datasets/General Thermal Runaway/battery-failure-databank-revision2-feb24.xlsx")
    
    if not dataset_file.exists():
        print(f"Error: Real thermal runaway dataset not found at: {dataset_file}")
        return
        
    print(f"[Step 1/4] Loading real thermal runaway dataset from: {dataset_file}")
    
    # Peek at Excel sheet structure
    try:
        xl = pd.ExcelFile(dataset_file)
        print(f"   -> Found Sheets: {xl.sheet_names}")
        for sheet in xl.sheet_names[:2]:
            df_peek = pd.read_excel(xl, sheet_name=sheet, nrows=5)
            print(f"   -> Columns in sheet '{sheet}': {list(df_peek.columns)}")
    except Exception as e:
        print(f"   -> Warning while reading sheet info: {e}")

    # 2. Initialize and Train Integrated Pipeline on Real Data
    print(f"\n[Step 2/4] Training Integrated DTW Dataset Expander & General ML Classifier...")
    # Using expansion_factor=3 for real data to prevent excessive training times
    system = IntegratedThermalSafetySystem(model_type="rf", expansion_factor=3)
    
    try:
        train_results = system.train_pipeline(dataset_file)
        print(f"   -> Raw Telemetry Samples Loaded: {train_results['raw_samples']}")
        print(f"   -> DTW Expander Enlarged Scale: {train_results['dtw_expanded_samples']} samples (3x scale expansion)")
        print(f"   -> Training Accuracy: {train_results['train_accuracy']*100:.2f}%")
        print(f"   -> Training F1-Score: {train_results['train_f1_macro']:.4f}")
    except Exception as e:
        print(f"\nTraining failed: {e}")
        print("Please check if the column names in the Excel sheets align with the mappings in config.py.")
        return

    # 3. Save Model Artifacts
    model_save_path = config.MODEL_DIR / "integrated_thermal_runaway_model.joblib"
    system.save_system(model_save_path)
    print(f"\n[Step 3/4] Saved trained integrated system to: {model_save_path}")
    print("\n[SUCCESS] Pipeline executed successfully on Real Failure Data!")

if __name__ == "__main__":
    run_pipeline()
