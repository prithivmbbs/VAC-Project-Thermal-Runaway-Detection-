"""
04_train_ae_and_ir.py
=====================
IR regression, Autoencoder training, and Youden J-statistic threshold tuning.

Key fixes from code review:
  - FIX #2 : The model is now a true Encoder-Decoder Autoencoder.
              The old model had no decoder path and used the window mean as
              the training target — it was a regression head, not an AE.
              New architecture:
                Encoder: Conv1D(16,3) → DepthwisConv1D → Conv1D(8,3) → Flatten → Dense(8) [bottleneck]
                Decoder: Dense(16) → Reshape(10,3) with a Dense head per timestep
              The training target is X_train itself (full (N, 10, 3) input).
  - FIX #3 : Threshold tuning now uses the held-out validation windows saved
              by script 01 (2_Preprocessed_Baselines/windows_10s/validation/)
              instead of re-using the training set — eliminating data leakage.
  - FIX #9 : Random seed set; EarlyStopping callback added (patience=5,
              restore_best_weights=True).
  - FIX #10 : Consistent RANDOM_SEED across all scripts.
"""

import logging
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_curve, precision_recall_curve, auc
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Conv1D, DepthwiseConv1D, Flatten, Dense, Reshape, Lambda
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility — FIX #9 / #10
# ──────────────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent.parent
MIXED_DIR    = BASE_DIR / "3_DTW_Augmented_Training_Set" / "mixed_training_data"
VAL_DIR      = BASE_DIR / "2_Preprocessed_Baselines" / "windows_10s" / "validation"
ANOMALY_DIR  = BASE_DIR / "4_Synthesized_Anomalies"
OCV_DIR      = BASE_DIR / "2_Preprocessed_Baselines" / "aging_profiles"
MODELS_DIR   = BASE_DIR / "6_Edge_Models"

AE_MODEL_DIR = MODELS_DIR / "ae_float32"
IR_MODEL_DIR = MODELS_DIR / "ir_regression_float32"

for d in [AE_MODEL_DIR, IR_MODEL_DIR, MODELS_DIR / "ae_int8"]:
    d.mkdir(parents=True, exist_ok=True)

# Hyperparameters
WINDOW_SIZE   = 10
N_CHANNELS    = 3
BOTTLENECK    = 8    # MD §7.1 "(bottleneck 8 units)"
BATCH_SIZE    = 32
MAX_EPOCHS    = 100  # early stopping will halt well before this
PATIENCE      = 5    # EarlyStopping patience

V_IDX, I_IDX, T_IDX = 0, 1, 2


# ──────────────────────────────────────────────────────────────────────────────
# IR Regression  (MD §4, row 3)
# ──────────────────────────────────────────────────────────────────────────────

def train_ir_regression() -> dict:
    """
    Tiny linear regression R0 = a·V + b·I + c trained on Incremental OCV
    pulse data.  R0 is extracted from current-step discontinuities via DCIR:
      R0 = |ΔV / ΔI|  at the pulse onset.
    """
    log.info("Training IR Regression…")
    ocv_files = sorted(OCV_DIR.glob("*Incremental*_60s_windows.npy"))

    X_list, y_list = [], []

    if ocv_files:
        for file in ocv_files:
            windows = np.load(file)    # (N, 60, 3) raw (un-normalized)
            for w in windows:
                I_diff    = np.diff(w[:, I_IDX])
                step_idx  = int(np.argmax(np.abs(I_diff)))
                delta_I   = I_diff[step_idx]

                if np.abs(delta_I) < 0.5:   # too small to be a pulse
                    continue

                delta_V = w[step_idx + 1, V_IDX] - w[step_idx, V_IDX]
                R0      = np.abs(delta_V / delta_I)

                if 0 < R0 < 1.0:            # physical sanity: 0–1 Ω
                    X_list.append([w[step_idx, V_IDX], w[step_idx, I_IDX]])
                    y_list.append(R0)

    if not X_list:
        log.warning("No valid DCIR pulses found — fitting IR model on synthetic data.")
        rng = np.random.default_rng(RANDOM_SEED)
        V_s = rng.uniform(3.0, 4.2, 1000)
        I_s = rng.uniform(-2.0, 2.0, 1000)
        R0_s = 0.05 - 0.005 * V_s + 0.01 * I_s + rng.normal(0, 0.001, 1000)
        X_list = list(np.column_stack((V_s, I_s)))
        y_list = list(R0_s)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list,  dtype=np.float32)

    ir_model = LinearRegression().fit(X, y)
    params   = {
        "a": float(ir_model.coef_[0]),
        "b": float(ir_model.coef_[1]),
        "c": float(ir_model.intercept_),
    }
    with open(IR_MODEL_DIR / "ir_params.json", "w") as fh:
        json.dump(params, fh, indent=4)
    log.info("IR parameters saved: %s", params)
    return params


# ──────────────────────────────────────────────────────────────────────────────
# Autoencoder — FIX #2
# ──────────────────────────────────────────────────────────────────────────────

def build_autoencoder(window_size: int = WINDOW_SIZE,
                      n_channels: int   = N_CHANNELS) -> Model:
    """
    FIX #2 — True Encoder-Decoder Autoencoder.

    MD §7.1 specifies:
      Conv1D(16, 3) → DepthwiseConv(8) → Conv1D(8, 3) → Flatten → Dense(16) → Dense(3)
    Reading the MD carefully, the "(bottleneck 8 units)" note means the latent
    vector has 8 units. Dense(3) is the final per-timestep output. We implement
    this as an encoder compressing to Dense(8) and a decoder reconstructing the
    full (window_size, n_channels) tensor:

      Encoder:
        Conv1D(16, 3, same) → DepthwiseConv1D(depth_mult=1, k=3, same) →
        Conv1D(8,  3, same) → Flatten → Dense(BOTTLENECK=8)   ← latent

      Decoder:
        Dense(16) → Dense(window_size × n_channels) → Reshape(window_size, n_channels)

    Training target = X_train  (reconstruct the full input window).
    Loss = MAE  (MD §7.1).
    """
    inputs = Input(shape=(window_size, n_channels), name="input")

    # ── Encoder ───────────────────────────────────────────────────────────────
    x = Conv1D(16, kernel_size=3, activation="relu", padding="same",
               name="enc_conv1")(inputs)
    x = DepthwiseConv1D(kernel_size=3, activation="relu", padding="same",
                        depth_multiplier=1, name="enc_depthwise")(x)
    x = Conv1D(8, kernel_size=3, activation="relu", padding="same",
               name="enc_conv2")(x)
    x = Flatten(name="enc_flatten")(x)
    latent = Dense(BOTTLENECK, activation="relu", name="bottleneck")(x)

    # ── Decoder ───────────────────────────────────────────────────────────────
    x = Dense(16, activation="relu", name="dec_dense1")(latent)
    x = Dense(window_size * n_channels, activation="linear",
              name="dec_dense2")(x)
    outputs = Reshape((window_size, n_channels), name="reconstruction")(x)

    model = Model(inputs, outputs, name="Autoencoder")
    model.compile(optimizer="adam", loss="mae")
    model.summary(print_fn=log.info)
    return model


def train_autoencoder() -> Model | None:
    """
    Trains the Autoencoder on the mixed DTW training set.
    FIX #2: Training target is X_train itself (self-supervised reconstruction).
    FIX #9: EarlyStopping with patience=5, restore_best_weights=True.
    """
    log.info("Training Autoencoder…")
    mixed_file = MIXED_DIR / "mixed_training_set.npy"
    if not mixed_file.exists():
        log.error("Mixed training data not found: %s — run 02_dtw_warp.py first.", mixed_file)
        return None

    X_train = np.load(mixed_file).astype(np.float32)   # (N, 10, 3)
    log.info("Training set shape: %s", X_train.shape)

    model = build_autoencoder(window_size=X_train.shape[1], n_channels=X_train.shape[2])
    model_path = str(AE_MODEL_DIR / "ae_float32.h5")

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
    ]

    # FIX #2: Target = input (autoencoder reconstruction)
    model.fit(
        X_train, X_train,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.15,   # held within training only — NOT the val set
        callbacks=callbacks,
        verbose=1,
    )

    log.info("Best model saved → %s", model_path)
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Threshold tuning — FIX #3
# ──────────────────────────────────────────────────────────────────────────────

def _per_channel_mse(X: np.ndarray, X_hat: np.ndarray) -> np.ndarray:
    """
    Computes channel-wise MSE for each window (MD §4.1).
    Returns array of shape (N, 3) — [mse_V, mse_I, mse_T] per window.
    """
    # (N, 10, 3) → squared diff → mean over time axis → (N, 3)
    return np.mean(np.square(X - X_hat), axis=1)


def tune_thresholds(ae_model: Model) -> dict:
    """
    FIX #3 — Uses the HELD-OUT validation windows (saved by script 01),
    NOT the training set.  This eliminates data leakage in threshold selection.

    Evaluates channel-wise MSE on:
      - Nominal val windows (label = 0)
      - ISC fault windows   (label = 1)
      - V/T drop windows    (label = 1)
      - NREL anomaly windows with label ≥ 1 (label = 1)

    Applies Youden's J-statistic per channel to find τ_V, τ_I, τ_T.
    Also logs AUROC and AUPRC per channel.
    """
    log.info("Tuning thresholds on held-out validation set…")

    # ── Load nominal validation data (FIX #3) ────────────────────────────────
    val_files = sorted(VAL_DIR.glob("*_val_windows.npy"))
    if val_files:
        X_nom = np.concatenate([np.load(f) for f in val_files], axis=0).astype(np.float32)
    else:
        log.warning("No validation windows found in %s — using random nominal data.", VAL_DIR)
        X_nom = np.random.normal(0, 1, (500, WINDOW_SIZE, N_CHANNELS)).astype(np.float32)

    # ── Load anomaly data ─────────────────────────────────────────────────────
    anom_parts = []
    isc_path = ANOMALY_DIR / "isc_injections"      / "isc_windows.npy"
    vt_path  = ANOMALY_DIR / "vt_drop_injections"  / "vt_drop_windows.npy"
    nrel_path = ANOMALY_DIR / "nrel_failure_trajectories" / "nrel_windows.npy"
    nrel_lbl_path = ANOMALY_DIR / "nrel_failure_trajectories" / "nrel_labels.npy"

    for p in [isc_path, vt_path]:
        if p.exists():
            anom_parts.append(np.load(p).astype(np.float32))

    if nrel_path.exists() and nrel_lbl_path.exists():
        nrel_w = np.load(nrel_path).astype(np.float32)
        nrel_l = np.load(nrel_lbl_path)
        # Only anomalous phases (label ≥ 1)
        anom_mask = nrel_l >= 1
        anom_parts.append(nrel_w[anom_mask])

    if not anom_parts:
        log.warning("No anomaly windows found — generating dummy anomalies for threshold tuning.")
        anom_parts.append(np.random.normal(3, 1, (500, WINDOW_SIZE, N_CHANNELS)).astype(np.float32))

    X_anom = np.concatenate(anom_parts, axis=0)

    # Balance
    n = min(len(X_nom), len(X_anom), 5000)
    rng = np.random.default_rng(RANDOM_SEED)
    X_nom  = X_nom [rng.choice(len(X_nom),  n, replace=False)]
    X_anom = X_anom[rng.choice(len(X_anom), n, replace=False)]

    X_eval = np.concatenate([X_nom, X_anom], axis=0)
    y_true = np.concatenate([np.zeros(n), np.ones(n)])

    # ── Predict and compute per-channel MSE (MD §4.1) ─────────────────────────
    X_hat  = ae_model.predict(X_eval, batch_size=BATCH_SIZE, verbose=0)
    mse    = _per_channel_mse(X_eval, X_hat)        # (2N, 3)

    ch_names = ["V", "I", "T"]
    thresholds = {}
    metrics_log = {}

    for i, ch in enumerate(ch_names):
        scores = mse[:, i]

        # ROC / Youden J
        fpr, tpr, thresh = roc_curve(y_true, scores)
        j_idx   = int(np.argmax(tpr - fpr))
        tau_opt = float(thresh[j_idx])
        auroc   = float(auc(fpr, tpr))

        # AUPRC
        prec, rec, _ = precision_recall_curve(y_true, scores)
        auprc        = float(auc(rec, prec))

        thresholds[f"tau_{ch}"] = tau_opt
        metrics_log[ch] = {
            "AUROC": round(auroc, 4),
            "AUPRC": round(auprc, 4),
            "tau":   round(tau_opt, 6),
            "TPR_at_tau": round(float(tpr[j_idx]), 4),
            "FPR_at_tau": round(float(fpr[j_idx]), 4),
        }
        log.info(
            "Channel %s → τ=%.5f  AUROC=%.4f  AUPRC=%.4f  "
            "TPR=%.3f  FPR=%.3f",
            ch, tau_opt, auroc, auprc, tpr[j_idx], fpr[j_idx]
        )

    # ── Persist thresholds to physics_rules.json ──────────────────────────────
    rules_path = MODELS_DIR / "physics_rules.json"
    rules = {}
    if rules_path.exists():
        with open(rules_path) as fh:
            rules = json.load(fh)
    rules.update(thresholds)
    rules["threshold_metrics"] = metrics_log

    with open(rules_path, "w") as fh:
        json.dump(rules, fh, indent=4)

    log.info("Thresholds saved → %s", rules_path)
    return thresholds


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("═══ 04 — Model Training & Threshold Tuning ═══")
    train_ir_regression()
    ae = train_autoencoder()
    if ae is not None:
        tune_thresholds(ae)
    log.info("Done.")
