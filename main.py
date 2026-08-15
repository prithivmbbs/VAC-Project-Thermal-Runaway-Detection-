"""
Main Training & Evaluation Pipeline for EV Battery Thermal Runaway Prediction.
1. Synthesizes/Ingests multi-sheet Excel EV battery dataset.
2. Expands time-series scale using Dynamic Time Warping (DTW).
3. Extracts DTW alignment features & trains General ML Classifier.
4. Evaluates performance metrics and early warning lead times.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import numpy as np
from src.dataset.battery_data_generator import BatteryDataGenerator
from src.models.integrated_system import IntegratedThermalSafetySystem
from src.utils.metrics import evaluate_model_performance, calculate_lead_time_metrics
import config

def run_pipeline():
    print("=" * 75)
    print("      EV BATTERY THERMAL RUNAWAY PREDICTION SYSTEM (DTW + ML)      ")
    print("=" * 75)
    
    # 1. Generate / Check Excel Dataset
    dataset_file = config.DATA_DIR / "ev_battery_dataset.xlsx"
    print(f"\n[Step 1/4] Preparing EV Battery Excel Dataset...")
    if not dataset_file.exists():
        print(f"Creating synthetic multi-sheet Excel dataset at: {dataset_file}")
        generator = BatteryDataGenerator(random_seed=42)
        generator.save_excel_dataset(dataset_file)
    else:
        print(f"Using existing Excel dataset at: {dataset_file}")

    # 2. Initialize and Train Integrated Pipeline
    print(f"\n[Step 2/4] Training Integrated DTW Dataset Expander & General ML Classifier...")
    system = IntegratedThermalSafetySystem(model_type="rf", expansion_factor=5)
    
    train_results = system.train_pipeline(dataset_file)
    print(f"   -> Raw Telemetry Samples Loaded: {train_results['raw_samples']}")
    print(f"   -> DTW Expander Enlarged Scale: {train_results['dtw_expanded_samples']} samples (5x scale expansion)")
    print(f"   -> Training Accuracy: {train_results['train_accuracy']*100:.2f}%")
    print(f"   -> Training F1-Score: {train_results['train_f1_macro']:.4f}")

    # 3. Evaluate Early Warning & Inference on Test Thermal Runaway Sequence
    print(f"\n[Step 3/4] Testing Real-Time Early Warning & Lead Time on Failure Sequence...")
    generator = BatteryDataGenerator(random_seed=99)
    runaway_test_df = generator.generate_catastrophic_thermal_runaway(duration_sec=180)
    
    inference_results = system.predict(runaway_test_df)
    
    # Evaluate performance
    eval_metrics = evaluate_model_performance(
        y_true=inference_results["status_label"].values,
        y_pred=inference_results["predicted_status_code"].values
    )
    lead_time = calculate_lead_time_metrics(inference_results)

    print("\n" + "=" * 50)
    print("             MODEL EVALUATION REPORT             ")
    print("=" * 50)
    print(f"Test Accuracy: {eval_metrics['accuracy']*100:.2f}%")
    print(f"Macro Precision: {eval_metrics['precision_macro']:.4f}")
    print(f"Macro Recall:    {eval_metrics['recall_macro']:.4f}")
    print(f"Macro F1-Score:  {eval_metrics['f1_macro']:.4f}")
    print(f"Early Warning Lead Time: {lead_time['lead_time_sec']:.1f} seconds BEFORE Thermal Runaway!")
    
    print("\nFeature Importances (Top Physical + DTW Metrics):")
    importances = system.ml_classifier.get_feature_importances()
    for feat_name, score in sorted(importances.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {feat_name:<22}: {score*100:.2f}%")

    # 4. Save Model Artifacts
    model_save_path = config.MODEL_DIR / "integrated_thermal_runaway_model.joblib"
    system.save_system(model_save_path)
    print(f"\n[Step 4/4] Saved trained integrated system to: {model_save_path}")
    print("\n[SUCCESS] Pipeline executed successfully!")

if __name__ == "__main__":
    run_pipeline()
