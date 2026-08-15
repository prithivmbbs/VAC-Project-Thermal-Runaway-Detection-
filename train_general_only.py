"""
Training script for the standalone General ML Model using NREL Thermal Runaway Data.
This script bypasses DTW feature expansion and trains purely on the physical parameters.
"""
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.models.thermal_runaway_model import ThermalRunawayClassifier
from src.dataset.excel_loader import ExcelBatteryDataLoader
from src.utils.metrics import evaluate_model_performance
import config

def train_general_model_only():
    print("=" * 75)
    print("   TRAINING GENERAL ML CLASSIFIER (NREL THERMAL RUNAWAY DATABANK)   ")
    print("=" * 75)
    
    data_file = Path("data_filter/runaway_data/NREL_Synthetic_Timeseries.xlsx")
    if not data_file.exists():
        print(f"Error: Dataset not found at {data_file}")
        return
        
    print(f"\n[Step 1/3] Loading dataset from: {data_file}")
    loader = ExcelBatteryDataLoader()
    try:
        # Load the excel file directly
        sheets = loader.load_excel_file(data_file)
        if not sheets:
            print("No valid sheets found.")
            return
            
        # NREL_Synthetic_Timeseries was saved without multiple sheets, 
        # so it's likely just "Sheet1". Let's concat all found sheets anyway.
        df_list = list(sheets.values())
        df = pd.concat(df_list, ignore_index=True)
        print(f"   -> Loaded {len(df)} physical telemetry samples.")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    # Compute rate-of-change physics derivatives if not already present
    df = loader.compute_derivatives(df)
    
    print("\n[Step 2/3] Training XGBoost Thermal Runaway Classifier on GPU...")
    # Initialize the general ML classifier
    classifier = ThermalRunawayClassifier(model_type="xgb", random_state=42)
    
    # We do NOT apply DTW features here. The classifier will only use 
    # the physical parameters defined in config.FEATURE_COLUMNS that are present.
    metrics = classifier.fit(df, target_col="status_label")
    
    print(f"   -> Training Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"   -> Training F1-Score: {metrics['f1_macro']:.4f}")
    
    # Optional: Basic evaluation on the same dataset to display metrics breakdown
    print("\n[Step 3/3] Evaluating internal metrics...")
    y_true = df["status_label"].values
    y_pred = classifier.predict(df)
    
    eval_report = evaluate_model_performance(y_true, y_pred)
    print(f"   -> Macro Precision: {eval_report['precision_macro']:.4f}")
    print(f"   -> Macro Recall:    {eval_report['recall_macro']:.4f}")
    
    print("\nFeature Importances:")
    importances = classifier.get_feature_importances()
    for feat_name, score in sorted(importances.items(), key=lambda x: x[1], reverse=True):
        if score > 0:
            print(f"  - {feat_name:<22}: {score*100:.2f}%")
            
    # Save the model
    model_save_path = config.MODEL_DIR / "general_thermal_runaway_model.joblib"
    classifier.save(model_save_path)
    print(f"\n[SUCCESS] Saved standalone General ML model to: {model_save_path}")

if __name__ == "__main__":
    train_general_model_only()
