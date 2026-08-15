"""
Training script for the General ML Model using the Extended DTW Dataset
and the Anomaly (NREL) dataset.
"""
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.models.thermal_runaway_model import ThermalRunawayClassifier
from src.dataset.excel_loader import ExcelBatteryDataLoader
from src.models.integrated_system import IntegratedThermalSafetySystem
from src.utils.metrics import evaluate_model_performance
import config

def train_dtw_extended_model():
    print("=" * 75)
    print("   TRAINING DTW ML CLASSIFIER (EXTENDED DATA + NREL DATABANK)   ")
    print("=" * 75)
    
    dtw_file = Path("Extended_Data_DTW/Extended_DTW_Dataset.xlsx")
    anomaly_file = Path("data_filter/runaway_data/NREL_Synthetic_Timeseries.xlsx")
    
    if not dtw_file.exists() or not anomaly_file.exists():
        print("Error: Required datasets not found.")
        return
        
    loader = ExcelBatteryDataLoader()
    
    print(f"\n[Step 1/4] Loading Extended DTW Dataset from: {dtw_file}")
    df_dtw = pd.read_excel(dtw_file)
    print(f"   -> Loaded {len(df_dtw)} healthy DTW-extended telemetry samples.")
    
    print(f"\n[Step 2/4] Loading and Processing Anomaly Dataset from: {anomaly_file}")
    sheets = loader.load_excel_file(anomaly_file)
    df_anomaly = pd.concat(list(sheets.values()), ignore_index=True)
    df_anomaly = loader.compute_derivatives(df_anomaly)
    
    print("   -> Calculating missing DTW features for Anomaly Data...")
    system = IntegratedThermalSafetySystem()
    df_anomaly = system.apply_dtw_features(df_anomaly)
    print(f"   -> Loaded and processed {len(df_anomaly)} anomaly telemetry samples.")
    
    # Merge datasets
    print("\n[Step 3/4] Merging datasets and Training XGBoost Classifier...")
    df_combined = pd.concat([df_dtw, df_anomaly], ignore_index=True)
    
    # Initialize the ML classifier
    classifier = ThermalRunawayClassifier(model_type="xgb", random_state=42)
    
    metrics = classifier.fit(df_combined, target_col="status_label")
    
    print(f"   -> Training Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"   -> Training F1-Score: {metrics['f1_macro']:.4f}")
    
    print("\n[Step 4/4] Evaluating internal metrics...")
    y_true = df_combined["status_label"].values
    y_pred = classifier.predict(df_combined)
    
    eval_report = evaluate_model_performance(y_true, y_pred)
    print(f"   -> Macro Precision: {eval_report['precision_macro']:.4f}")
    print(f"   -> Macro Recall:    {eval_report['recall_macro']:.4f}")
    
    print("\nFeature Importances:")
    importances = classifier.get_feature_importances()
    for feat_name, score in sorted(importances.items(), key=lambda x: x[1], reverse=True):
        if score > 0:
            print(f"  - {feat_name:<22}: {score*100:.2f}%")
            
    # Save the model
    model_save_path = config.MODEL_DIR / "dtw_extended_model.joblib"
    classifier.save(model_save_path)
    print(f"\n[SUCCESS] Saved DTW ML model to: {model_save_path}")

if __name__ == "__main__":
    train_dtw_extended_model()
