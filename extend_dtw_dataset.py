"""
Script to expand DTW dataset and extract alignment features, 
saving the final processed dataset to a separate folder.
"""
import sys
import os
from pathlib import Path
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.dataset.excel_loader import ExcelBatteryDataLoader
from src.models.dtw_model import DTWDatasetExpander
from src.models.integrated_system import IntegratedThermalSafetySystem

def main():
    print("=" * 75)
    print("      PERFORMING DTW EXTENDING CALCULATIONS      ")
    print("=" * 75)
    
    input_dir = Path("data_filter/filtered_data")
    output_dir = Path("Extended_Data_DTW")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not input_dir.exists():
        print(f"Error: Input directory {input_dir} not found.")
        return
        
    print(f"\n[Step 1/3] Loading filtered datasets from {input_dir}...")
    loader = ExcelBatteryDataLoader()
    try:
        # Load all excel files in the input directory
        df_raw = loader.load_dataset(input_dir)
        print(f"   -> Successfully loaded {len(df_raw)} telemetry rows.")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    # Add sample_id if not present for grouping
    if "sample_id" not in df_raw.columns:
        df_raw["sample_id"] = df_raw["file_name"]

    print("\n[Step 2/3] Expanding Dataset Scale via DTW Time Warping...")
    # Initialize expander (using factor 3 for balance of dataset size and speed)
    expander = DTWDatasetExpander(expansion_factor=3)
    df_expanded = expander.fit_transform(df_raw)
    print(f"   -> Expanded dataset from {len(df_raw)} to {len(df_expanded)} samples.")

    print("\n[Step 3/3] Calculating DTW Alignment Distances (This may take a moment)...")
    # We use the Integrated system just to utilize its optimized apply_dtw_features method
    system = IntegratedThermalSafetySystem(model_type="rf") 
    df_final = system.apply_dtw_features(df_expanded)
    
    # Save the dataset
    out_file = output_dir / "Extended_DTW_Dataset.xlsx"
    print(f"\nSaving final extended DTW dataset to {out_file}...")
    # Fill any remaining NaNs in features with 0.0 just in case
    df_final = df_final.fillna(0.0)
    df_final.to_excel(out_file, index=False)
    
    print(f"[SUCCESS] Dataset successfully extended and saved! (Shape: {df_final.shape})")

if __name__ == "__main__":
    main()
