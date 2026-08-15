"""
Training Pipeline for Filtered DTW Datasets (DST & FUD)
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.models.integrated_system import IntegratedThermalSafetySystem
from src.dataset.battery_data_generator import BatteryDataGenerator
from src.utils.metrics import evaluate_model_performance, calculate_lead_time_metrics
import config

def run_training_on_filtered():
    print("=" * 75)
    print("      TRAINING ON FILTERED FUD & DST DATASETS FOR DTW ML      ")
    print("=" * 75)
    
    filtered_dir = Path("data_filter/filtered_data")
    if not filtered_dir.exists() or not list(filtered_dir.glob("*.xlsx")):
        print("Error: Filtered data directory is empty or does not exist.")
        return
        
    print(f"\n[Step 1/3] Loading and Training DTW & ML Classifier on {filtered_dir}...")
    # Initialize the system
    system = IntegratedThermalSafetySystem(model_type="rf", expansion_factor=3)
    
    # Train pipeline on the folder containing the filtered Excel sheets
    train_results = system.train_pipeline(filtered_dir)
    
    print(f"   -> Raw Telemetry Samples Loaded: {train_results['raw_samples']}")
    print(f"   -> DTW Expander Enlarged Scale: {train_results['dtw_expanded_samples']} samples (3x scale expansion)")
    print(f"   -> Training Accuracy: {train_results['train_accuracy']*100:.2f}%")
    print(f"   -> Training F1-Score: {train_results['train_f1_macro']:.4f}")

    print(f"\n[Step 2/3] Testing Inference & Early Warning...")
    # We test on a synthetic catastrophic thermal runaway sequence to ensure the model 
    # learned what 'normal' (DST/FUD) vs 'anomalous' looks like, despite being trained 
    # on predominantly healthy DST/FUD data.
    generator = BatteryDataGenerator(random_seed=123)
    runaway_test_df = generator.generate_catastrophic_thermal_runaway(duration_sec=180)
    
    inference_results = system.predict(runaway_test_df)
    eval_metrics = evaluate_model_performance(
        y_true=inference_results["status_label"].values,
        y_pred=inference_results["predicted_status_code"].values
    )
    lead_time = calculate_lead_time_metrics(inference_results)

    print("\n" + "=" * 50)
    print("             MODEL EVALUATION REPORT             ")
    print("=" * 50)
    print(f"Test Accuracy on Anomaly: {eval_metrics['accuracy']*100:.2f}%")
    print(f"Early Warning Lead Time: {lead_time['lead_time_sec']:.1f} seconds BEFORE Thermal Runaway!")
    
    # Save Model Artifacts
    model_save_path = config.MODEL_DIR / "dtw_fud_dst_model.joblib"
    system.save_system(model_save_path)
    print(f"\n[Step 3/3] Saved trained system on FUD/DST to: {model_save_path}")
    print("\n[SUCCESS] Pipeline executed successfully on Filtered Datasets!")

if __name__ == "__main__":
    run_training_on_filtered()
