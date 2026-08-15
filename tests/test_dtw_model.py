import pytest
import numpy as np
import pandas as pd
from src.models.dtw_model import DTWDatasetExpander, DTWFeatureExtractor

def test_dtw_dataset_expander():
    expander = DTWDatasetExpander(expansion_factor=3, max_warp_ratio=0.2)
    
    time = np.linspace(0, 100, 50)
    df = pd.DataFrame({
        "time": time,
        "voltage": np.linspace(4.2, 3.0, 50),
        "temperature": 25.0 + 0.1 * time,
        "current": np.full(50, 10.0),
        "internal_resistance": np.full(50, 0.015),
        "sheet_name": ["cell_1"] * 50
    })
    
    expanded_dfs = expander.expand_dataframe(df)
    assert len(expanded_dfs) == 3
    
    full_expanded = expander.fit_transform(df)
    assert len(full_expanded) == 3 * len(df)

def test_dtw_feature_extractor():
    extractor = DTWFeatureExtractor()
    seq_normal = np.linspace(25, 35, 30)
    seq_runaway = np.exp(np.linspace(0, 3, 30))
    
    extractor.fit_references(seq_normal, seq_normal * 1.5, seq_runaway)
    
    features = extractor.extract_features(seq_runaway)
    assert "dtw_runaway_dist" in features
    assert "dtw_normal_dist" in features
    assert features["dtw_runaway_dist"] < features["dtw_normal_dist"]
