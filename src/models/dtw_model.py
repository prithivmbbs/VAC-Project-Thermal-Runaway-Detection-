"""
Dynamic Time Warping (DTW) ML Engine.
1. DTWDatasetExpander: Scales limited EV battery experiment datasets via non-linear
   temporal warping, phase perturbation, and noise-injected profile synthesis.
2. DTWFeatureExtractor: Computes alignment distances & cost paths against reference
   failure templates for input into the thermal runaway classifier.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Union, Optional
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
import config

class DTWDatasetExpander:
    """
    Model used to extend the scale of the ML dataset using Dynamic Time Warping principles.
    Expands input time-series data while preserving EV physical invariants.
    """

    def __init__(self, expansion_factor: int = 5, max_warp_ratio: float = 0.25):
        self.expansion_factor = expansion_factor
        self.max_warp_ratio = max_warp_ratio

    def warp_time_series(self, sequence: np.ndarray, warp_factor: float = 0.15) -> np.ndarray:
        """
        Apply non-linear time warping using sinusoidal phase deformation.
        """
        N = len(sequence)
        if N < 5:
            return sequence.copy()
            
        t_orig = np.linspace(0, 1, N)
        # Generate non-linear warp trajectory phi(t)
        warp = warp_factor * np.sin(np.pi * t_orig)
        t_warped = np.clip(t_orig + warp, 0, 1)
        t_warped = (t_warped - t_warped[0]) / (t_warped[-1] - t_warped[0]) # Re-normalize 0..1
        
        # Interpolate sequence values onto original linear time grid
        warped_seq = np.interp(t_orig, t_warped, sequence)
        return warped_seq

    def expand_dataframe(self, df: pd.DataFrame) -> List[pd.DataFrame]:
        """
        Takes a single battery sequence DataFrame and generates `expansion_factor` synthetic variations.
        """
        expanded_dfs = [df.copy()] # Include original
        
        feature_cols = [col for col in config.CORE_FEATURES if col in df.columns]
        
        for idx in range(1, self.expansion_factor):
            warped_df = df.copy()
            
            # Select random warp ratio between [-max_warp_ratio, +max_warp_ratio]
            warp_ratio = np.random.uniform(-self.max_warp_ratio, self.max_warp_ratio)
            
            # Apply time warping to numeric sensor features
            for col in feature_cols:
                seq = df[col].values
                warped_seq = self.warp_time_series(seq, warp_factor=warp_ratio)
                
                # Add sensor noise based on column type
                if col == "voltage":
                    noise = np.random.normal(0, config.DTW_CONFIG["noise_std_voltage"], len(warped_seq))
                    warped_seq = np.clip(warped_seq + noise, 0.0, 5.0)
                elif col == "temperature":
                    noise = np.random.normal(0, config.DTW_CONFIG["noise_std_temp"], len(warped_seq))
                    warped_seq = np.clip(warped_seq + noise, -10.0, 300.0)
                elif col in ["current", "internal_resistance", "dT_dt", "dV_dt"]:
                    noise = np.random.normal(0, 0.01 * np.std(warped_seq) if np.std(warped_seq) > 0 else 0.001, len(warped_seq))
                    warped_seq = warped_seq + noise
                    
                warped_df[col] = warped_seq
            
            sheet_tag = df["sheet_name"].iloc[0] if "sheet_name" in df.columns and len(df) > 0 else "sheet"
            warped_df["sample_id"] = f"{sheet_tag}_dtw_{idx}"
            expanded_dfs.append(warped_df)
            
        return expanded_dfs

    def fit_transform(self, dataset_df: pd.DataFrame) -> pd.DataFrame:
        """
        Expand the entire dataset by processing sequences grouped by cell/file/sheet.
        """
        group_cols = [col for col in ["file_name", "sheet_name"] if col in dataset_df.columns]
        
        if not group_cols:
            expanded_list = self.expand_dataframe(dataset_df)
        else:
            expanded_list = []
            for _, group in dataset_df.groupby(group_cols):
                expanded_list.extend(self.expand_dataframe(group))
                
        return pd.concat(expanded_list, ignore_index=True)


class DTWFeatureExtractor:
    """
    Extracts Dynamic Time Warping alignment distances against reference templates
    to produce invariant features for the General ML Classifier.
    """

    def __init__(self):
        self.reference_templates: Dict[str, np.ndarray] = {}

    def fit_references(self, normal_seq: np.ndarray, stress_seq: np.ndarray, runaway_seq: np.ndarray):
        """
        Store baseline reference profiles for DTW alignment.
        Profiles represent normalized temperature + dT/dt trajectories.
        """
        self.reference_templates["normal"] = self._standardize(normal_seq)
        self.reference_templates["stress"] = self._standardize(stress_seq)
        self.reference_templates["runaway"] = self._standardize(runaway_seq)

    def _standardize(self, seq: np.ndarray) -> np.ndarray:
        """Zero-mean unit-variance scaling for sequence alignment."""
        seq_arr = np.asarray(seq, dtype=float).flatten()
        if len(seq_arr) == 0:
            return np.zeros(2, dtype=float)
        std = np.std(seq_arr)
        if std < 1e-8:
            return np.zeros_like(seq_arr)
        return (seq_arr - np.mean(seq_arr)) / std

    def compute_dtw_distance(self, seq1: np.ndarray, seq2: np.ndarray) -> Tuple[float, float]:
        """
        Compute fast DTW distance and warp cost path ratio between two 1D sequences.
        """
        s1 = self._standardize(seq1)
        s2 = self._standardize(seq2)
        
        if len(s1) < 2:
            s1 = np.pad(s1, (0, 2 - len(s1)), mode='edge')
        if len(s2) < 2:
            s2 = np.pad(s2, (0, 2 - len(s2)), mode='edge')
            
        try:
            distance, path = fastdtw(s1, s2, dist=euclidean)
            warp_cost_ratio = float(distance / max(len(path), 1))
            distance = float(distance)
        except Exception:
            distance = float(np.linalg.norm(np.mean(s1) - np.mean(s2)))
            warp_cost_ratio = distance
            
        return distance, warp_cost_ratio

    def extract_features(self, sample_seq: np.ndarray) -> Dict[str, float]:
        """
        Extract DTW alignment distance metrics against all failure reference templates.
        """
        if not self.reference_templates:
            # Fallback default synthetic references if fit_references wasn't explicitly called
            t_ref = np.linspace(0, 1, len(sample_seq))
            self.reference_templates["normal"] = t_ref * 0.1
            self.reference_templates["stress"] = t_ref ** 2
            self.reference_templates["runaway"] = np.exp(3.0 * t_ref) - 1.0

        d_norm, c_norm = self.compute_dtw_distance(sample_seq, self.reference_templates["normal"])
        d_stress, c_stress = self.compute_dtw_distance(sample_seq, self.reference_templates["stress"])
        d_runaway, c_runaway = self.compute_dtw_distance(sample_seq, self.reference_templates["runaway"])
        
        min_dist = min(d_norm, d_stress, d_runaway)
        
        return {
            "dtw_runaway_dist": d_runaway,
            "dtw_stress_dist": d_stress,
            "dtw_normal_dist": d_norm,
            "dtw_warp_cost": min(c_norm, c_stress, c_runaway),
            "dtw_min_path_ratio": min_dist / (len(sample_seq) + 1e-5)
        }
