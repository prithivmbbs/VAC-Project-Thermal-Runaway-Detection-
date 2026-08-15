import pytest
import pandas as pd
import numpy as np
from src.models.thermal_runaway_model import ThermalRunawayClassifier
import config

def test_thermal_runaway_classifier_training():
    classifier = ThermalRunawayClassifier(model_type="rf", random_state=42)
    
    # Create mock training data
    n_samples = 100
    df = pd.DataFrame({
        "voltage": np.random.uniform(3.0, 4.2, n_samples),
        "current": np.random.uniform(-20, 40, n_samples),
        "temperature": np.random.uniform(25, 90, n_samples),
        "dT_dt": np.random.uniform(0, 5, n_samples),
        "dV_dt": np.random.uniform(-0.1, 0.1, n_samples),
        "internal_resistance": np.random.uniform(0.01, 0.05, n_samples),
        "dtw_runaway_dist": np.random.uniform(0, 10, n_samples),
        "dtw_stress_dist": np.random.uniform(0, 10, n_samples),
        "dtw_normal_dist": np.random.uniform(0, 10, n_samples),
        "dtw_warp_cost": np.random.uniform(0, 2, n_samples),
        "dtw_min_path_ratio": np.random.uniform(0, 1, n_samples),
        "status_label": np.random.choice([0, 1, 2, 3], size=n_samples)
    })
    
    metrics = classifier.fit(df)
    assert metrics["accuracy"] > 0.5
    
    preds = classifier.predict(df)
    assert len(preds) == n_samples
    
    risk_scores = classifier.predict_risk_score(df)
    assert len(risk_scores) == n_samples
    assert np.all(risk_scores >= 0.0) and np.all(risk_scores <= 1.0)
