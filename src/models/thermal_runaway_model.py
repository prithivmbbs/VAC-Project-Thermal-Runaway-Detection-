"""
General ML Thermal Runaway & Battery Abnormality Classifier.
Trained on physical battery parameters (V, I, T, dT/dt, dV/dt, R) and DTW alignment features
to classify battery thermal runaway states and predict failure lead time.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Union, Optional
from pathlib import Path
import joblib

import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, f1_score, accuracy_score
import config

class ThermalRunawayClassifier:
    """
    General Machine Learning Classifier for EV Battery Thermal Runaway Prediction.
    Combines physical sensor telemetry and DTW time-series alignment metrics.
    """

    def __init__(self, model_type: str = "rf", random_state: int = 42):
        self.model_type = model_type
        self.random_state = random_state
        self.scaler = StandardScaler()
        
        device = "cuda" if config.ML_CONFIG.get("use_gpu", True) else "cpu"
        
        if model_type == "rf":
            self.model = xgb.XGBRFClassifier(
                n_estimators=config.ML_CONFIG["n_estimators"],
                max_depth=config.ML_CONFIG["max_depth"],
                random_state=random_state,
                tree_method="hist",
                device=device,
                n_jobs=-1
            )
        else:
            self.model = xgb.XGBClassifier(
                n_estimators=config.ML_CONFIG["n_estimators"],
                max_depth=config.ML_CONFIG["max_depth"],
                random_state=random_state,
                tree_method="hist",
                device=device,
                n_jobs=-1
            )
            
        self.feature_names = config.FEATURE_COLUMNS
        self.is_fitted = False

    def _prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract and align feature columns, substituting missing features with 0.0."""
        X_df = pd.DataFrame()
        for col in self.feature_names:
            if col in df.columns:
                X_df[col] = df[col]
            else:
                X_df[col] = 0.0
                
        return X_df[self.feature_names].values

    def fit(self, df: pd.DataFrame, target_col: str = "status_label") -> Dict[str, float]:
        """
        Train the general ML model on battery features and status labels.
        """
        if target_col not in df.columns:
            raise KeyError(f"Target column '{target_col}' not found in training DataFrame.")
            
        X = self._prepare_features(df)
        y = df[target_col].values
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        # Evaluate on training data
        y_pred = self.model.predict(X_scaled)
        metrics = {
            "accuracy": float(accuracy_score(y, y_pred)),
            "f1_macro": float(f1_score(y, y_pred, average="macro"))
        }
        return metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict thermal runaway status classes (0..3)."""
        if not self.is_fitted:
            raise RuntimeError("ThermalRunawayClassifier must be fitted before calling predict.")
            
        X = self._prepare_features(df)
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict class probability distributions."""
        if not self.is_fitted:
            raise RuntimeError("ThermalRunawayClassifier must be fitted before calling predict_proba.")
            
        X = self._prepare_features(df)
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def predict_risk_score(self, df: pd.DataFrame) -> np.ndarray:
        """
        Compute continuous thermal runaway risk score between 0.0 (safe) and 1.0 (imminent runaway).
        Calculated as weighted sum of class probabilities (Stress, Pre-Runaway, Critical).
        """
        probas = self.predict_proba(df)
        classes = self.model.classes_
        
        weights = {0: 0.0, 1: 0.3, 2: 0.7, 3: 1.0}
        
        risk_scores = np.zeros(len(df))
        for idx, cls_id in enumerate(classes):
            w = weights.get(cls_id, 0.0)
            risk_scores += probas[:, idx] * w
            
        return np.clip(risk_scores, 0.0, 1.0)

    def estimate_time_to_runaway(self, df: pd.DataFrame) -> np.ndarray:
        """
        Estimate lead time before critical runaway based on current temperature and dT/dt.
        Returns time in seconds (or np.inf if safe).
        """
        dT_dt = np.maximum(df["dT_dt"].values if "dT_dt" in df.columns else 0.0, 0.01)
        temp = df["temperature"].values if "temperature" in df.columns else 25.0
        
        temp_gap = np.maximum(80.0 - temp, 0.0) # 80°C threshold for runaway onset
        
        ttr_sec = np.where(temp >= 80.0, 0.0, temp_gap / dT_dt)
        return np.round(ttr_sec, 1)

    def get_feature_importances(self) -> Dict[str, float]:
        """Return relative feature importance scores."""
        if not self.is_fitted:
            return {}
        importances = self.model.feature_importances_
        return {name: float(imp) for name, imp in zip(self.feature_names, importances)}

    def save(self, filepath: Union[str, Path]):
        """Save model and scaler weights to disk."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler, "feature_names": self.feature_names}, filepath)

    def load(self, filepath: Union[str, Path]):
        """Load saved model and scaler from disk."""
        data = joblib.load(filepath)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.feature_names = data["feature_names"]
        self.is_fitted = True
