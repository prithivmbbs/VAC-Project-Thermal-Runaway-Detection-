"""
Seamless Integrated EV Battery Thermal Safety & Runaway Prediction System.
Integrates Excel ingestion, DTW time-series scale expansion, DTW alignment feature extraction,
and General ML Classifier into a unified real-time early warning pipeline.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Union, Optional
from pathlib import Path

from src.dataset.excel_loader import ExcelBatteryDataLoader
from src.models.dtw_model import DTWDatasetExpander, DTWFeatureExtractor
from src.models.thermal_runaway_model import ThermalRunawayClassifier
import config

class IntegratedThermalSafetySystem:
    """
    Seamless integrated system combining DTW dataset expander, DTW template aligner,
    and General ML thermal runaway classifier.
    """

    def __init__(self, model_type: str = "rf", expansion_factor: int = 5):
        self.data_loader = ExcelBatteryDataLoader()
        self.dtw_expander = DTWDatasetExpander(expansion_factor=expansion_factor)
        self.dtw_extractor = DTWFeatureExtractor()
        self.ml_classifier = ThermalRunawayClassifier(model_type=model_type)
        self.is_trained = False

    def train_pipeline(self, excel_or_dir_path: Union[str, Path]) -> Dict[str, float]:
        """
        End-to-End Training Pipeline:
        1. Ingest Excel (.xlsx/.xls) or CSV battery dataset.
        2. Fit DTW reference templates from extreme/normal cases.
        3. Expand dataset scale via DTW time warping.
        4. Extract DTW trajectory alignment features.
        5. Train General ML Classifier on physical + DTW features.
        """
        # 1. Load Excel / CSV dataset
        raw_df = self.data_loader.load_dataset(excel_or_dir_path)
        
        # 2. Extract baseline reference trajectories for DTW alignment
        normal_samples = raw_df[raw_df["status_label"] == 0]["temperature"].values
        stress_samples = raw_df[raw_df["status_label"] == 1]["temperature"].values
        runaway_samples = raw_df[raw_df["status_label"] >= 2]["temperature"].values
        
        if len(normal_samples) == 0:
            normal_samples = np.linspace(25, 35, 50)
        if len(stress_samples) == 0:
            stress_samples = np.linspace(35, 65, 50)
        if len(runaway_samples) == 0:
            runaway_samples = np.linspace(65, 150, 50)
            
        self.dtw_extractor.fit_references(normal_samples, stress_samples, runaway_samples)
        
        # 3. Scale dataset size using DTW Expander Model
        expanded_df = self.dtw_expander.fit_transform(raw_df)
        
        # 4. Extract DTW features across sequences
        expanded_df = self.apply_dtw_features(expanded_df)
        
        # 5. Train ML classifier
        metrics = self.ml_classifier.fit(expanded_df)
        self.is_trained = True
        
        return {
            "raw_samples": len(raw_df),
            "dtw_expanded_samples": len(expanded_df),
            "train_accuracy": metrics["accuracy"],
            "train_f1_macro": metrics["f1_macro"]
        }

    def apply_dtw_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute DTW feature columns for every row or window in the DataFrame.
        Optimized with striding and grouping to prevent CPU overload and cross-boundary errors.
        """
        df = df.copy()
        window = config.DTW_CONFIG["window_size"]
        stride = 5  # Calculate DTW every 5 samples, forward-fill the rest (massive speedup)
        
        # Initialize DTW feature columns with NaNs
        feature_keys = ["dtw_runaway_dist", "dtw_stress_dist", "dtw_normal_dist", "dtw_warp_cost", "dtw_min_path_ratio"]
        for key in feature_keys:
            df[key] = np.nan
            
        group_col = "sample_id" if "sample_id" in df.columns else "file_name"
        
        def process_group(group_df):
            temp_seq = group_df["temperature"].values
            n_samples = len(temp_seq)
            features_dict = {key: np.zeros(n_samples) * np.nan for key in feature_keys}
            
            # Efficient sequential strided loop
            for i in range(0, n_samples, stride):
                start_idx = max(0, i - window + 1)
                sample_subseq = temp_seq[start_idx:i+1]
                
                feat = self.dtw_extractor.extract_features(sample_subseq)
                for k in feature_keys:
                    features_dict[k][i] = feat[k]
                    
            # Update group dataframe
            for k in feature_keys:
                group_df[k] = features_dict[k]
            
            # Forward-fill and backward-fill the gaps caused by striding
            group_df[feature_keys] = group_df[feature_keys].ffill().bfill()
            return group_df

        # Process per sequence to avoid cross-boundary leakage
        if group_col in df.columns:
            df = df.groupby(group_col, group_keys=False).apply(process_group)
        else:
            df = process_group(df)
            
        return df

    def predict(self, raw_telemetry_df: pd.DataFrame) -> pd.DataFrame:
        """
        Seamless Live Telemetry Ingestion & Inference:
        Preprocesses raw data, extracts derivatives, computes DTW features,
        and outputs thermal runaway prediction, risk scores, and TTR.
        """
        if not self.is_trained:
            raise RuntimeError("IntegratedThermalSafetySystem must be trained before predicting.")
            
        # 1. Normalize and compute physics derivatives
        clean_df = self.data_loader._normalize_column_names(raw_telemetry_df)
        clean_df = self.data_loader._ensure_physical_defaults(clean_df)
        clean_df = self.data_loader.compute_derivatives(clean_df)
        clean_df = self.data_loader.assign_runaway_labels(clean_df)
        
        # 2. Extract DTW alignment features
        processed_df = self.apply_dtw_features(clean_df)
        
        # 3. Run ML Classifier
        status_preds = self.ml_classifier.predict(processed_df)
        risk_scores = self.ml_classifier.predict_risk_score(processed_df)
        ttr_estimates = self.ml_classifier.estimate_time_to_runaway(processed_df)
        
        results_df = processed_df.copy()
        results_df["predicted_status_code"] = status_preds
        results_df["predicted_status"] = [config.STATUS_LABELS.get(code, "Unknown") for code in status_preds]
        results_df["thermal_runaway_risk"] = risk_scores
        results_df["time_to_runaway_sec"] = ttr_estimates
        
        return results_df

    def save_system(self, model_path: Union[str, Path]):
        """Save the trained integrated model system."""
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.ml_classifier.save(model_path)

    def load_system(self, model_path: Union[str, Path]):
        """Load a pre-trained integrated model system."""
        self.ml_classifier.load(model_path)
        self.is_trained = True
