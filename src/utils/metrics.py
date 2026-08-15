"""
Evaluation metrics for Thermal Runaway classification, early warning lead times, and anomaly detection.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support, confusion_matrix
import config

def evaluate_model_performance(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Computes accuracy, precision, recall, F1-score, and confusion matrix.
    """
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    report_dict = classification_report(
        y_true, y_pred,
        target_names=[config.STATUS_LABELS.get(i, f"Class_{i}") for i in range(4) if i in np.unique(y_true) or i in np.unique(y_pred)],
        output_dict=True,
        zero_division=0
    )
    
    return {
        "accuracy": float(acc),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict
    }

def calculate_lead_time_metrics(time_series_df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculates early warning lead time: time difference (in seconds) between the first
    'Pre-Runaway Warning' (code 2) alert and the actual 'Critical Thermal Runaway' (code 3) event.
    """
    if "predicted_status_code" not in time_series_df.columns:
        return {"lead_time_sec": 0.0}
        
    warning_mask = time_series_df["predicted_status_code"] >= 2
    runaway_mask = time_series_df["status_label"] == 3
    
    warning_indices = time_series_df[warning_mask].index
    runaway_indices = time_series_df[runaway_mask].index
    
    if len(warning_indices) > 0 and len(runaway_indices) > 0:
        first_warning_time = time_series_df.loc[warning_indices[0], "time"]
        first_runaway_time = time_series_df.loc[runaway_indices[0], "time"]
        lead_time = max(0.0, first_runaway_time - first_warning_time)
    else:
        lead_time = 0.0
        
    return {"lead_time_sec": float(lead_time)}
