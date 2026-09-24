"""
03_inject_anomalies.py
======================
Synthetic fault injection and NREL physics-informed trajectory generation.

Key fixes from code review:
  - FIX #6 : ISC injection now uses actual physics (V = I × R_isc in raw
              physical units) instead of a random normalized perturbation.
              Requires the per-temperature scaler to un-normalize first.
  - FIX #7 : NREL 180 s trajectories are sliced into 10 s windows (stride=5)
              matching the Autoencoder's expected input shape (10, 3), so they
              can directly be used in threshold tuning.
  - FIX #10 : Random seed added for reproducibility.
"""

import logging
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility — FIX #10
# ──────────────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
WINDOW_DIR  = BASE_DIR / "2_Preprocessed_Baselines" / "windows_10s" / "normalized"
SCALER_DIR  = BASE_DIR / "2_Preprocessed_Baselines" / "windows_10s" / "scalers"
DATA_DIR    = BASE_DIR / "Datasets"
NREL_FILE   = DATA_DIR / "General Thermal Runaway" / "battery-failure-databank-revision2-feb24.xlsx"

OUT_DIR     = BASE_DIR / "4_Synthesized_Anomalies"
ISC_DIR     = OUT_DIR / "isc_injections"
VT_DROP_DIR = OUT_DIR / "vt_drop_injections"
NREL_DIR    = OUT_DIR / "nrel_failure_trajectories"

for d in [ISC_DIR, VT_DROP_DIR, NREL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Channel indices (consistent across all scripts)
V_IDX, I_IDX, T_IDX = 0, 1, 2
CHANNELS = ["Voltage (V)", "Current (A)", "Temperature (C)"]

# ISC leakage resistance range (MD §5.2)
R_ISC_MIN_OHM = 50.0
R_ISC_MAX_OHM = 500.0

# Fault proportion (MD §5.2 — ≈ 5% of total windows)
FAULT_PROPORTION = 0.05

# Window parameters (must match script 01)
DYN_WINDOW_SIZE = 10
DYN_STEP_SIZE   = 5


# ──────────────────────────────────────────────────────────────────────────────
# Helper: load the correct scaler for a given window file
# ──────────────────────────────────────────────────────────────────────────────

def _load_scaler_for_file(window_file: Path):
    """
    Derives the scaler filename from the window filename convention:
      '<profile>_<temp>_train_windows.npy' → 'scaler_<profile>_<temp>.pkl'
    Returns None if the scaler is not found.
    """
    # e.g. 'DST_25deg_train_windows' → 'scaler_DST_25deg.pkl'
    stem = window_file.stem.replace("_train_windows", "")
    scaler_path = SCALER_DIR / f"scaler_{stem}.pkl"
    if not scaler_path.exists():
        log.warning("Scaler not found: %s — skipping physics injection.", scaler_path.name)
        return None
    return joblib.load(scaler_path)


# ──────────────────────────────────────────────────────────────────────────────
# Fault injection functions — FIX #6
# ──────────────────────────────────────────────────────────────────────────────

def inject_soft_isc(
    norm_window: np.ndarray,
    scaler,
    r_isc_ohm: float | None = None,
) -> np.ndarray:
    """
    FIX #6 — Physics-correct ISC injection.

    Previous version applied a random 5–20% voltage drop in *normalized* space,
    which has no physical grounding and was orders of magnitude too aggressive.

    Correct approach (MD §5.2):
      V_measured = V_ideal - I_A * R_isc
    where I_A is the instantaneous current in Amperes and R_isc ∈ [50, 500] Ω.

    Steps:
      1. Inverse-transform the normalized window to raw physical units.
      2. Apply: V_raw -= |I_raw| / R_isc   (parallel leakage drops voltage)
         Add temperature bump: T_raw += Uniform(1, 2) °C  (exothermic heating)
      3. Re-normalize using the same scaler and return.
    """
    if scaler is None:
        # Fallback: normalized-space perturbation (soft, small)
        faulty = norm_window.copy()
        faulty[:, V_IDX] -= np.abs(faulty[:, I_IDX]) * 0.02
        faulty[:, T_IDX] += 0.3
        return faulty

    if r_isc_ohm is None:
        r_isc_ohm = np.random.uniform(R_ISC_MIN_OHM, R_ISC_MAX_OHM)

    # 1. Un-normalize → physical units
    raw_window = scaler.inverse_transform(norm_window)          # (10, 3)

    # 2. Apply physics
    # Voltage drop due to ISC parallel leakage: ΔV = I_A / R_isc
    raw_window[:, V_IDX] -= np.abs(raw_window[:, I_IDX]) / r_isc_ohm

    # Modest exothermic temperature rise (MD §5.2 "+1–2 °C")
    t_bump = np.random.uniform(1.0, 2.0)
    raw_window[:, T_IDX] += t_bump

    # 3. Re-normalize
    faulty_norm = scaler.transform(raw_window)
    return faulty_norm.astype(np.float32)


def inject_sudden_vt_drop(
    norm_window: np.ndarray,
    scaler,
) -> np.ndarray:
    """
    Sudden V/T drop injection (MD §5.2).
    Drops voltage by 5% and temperature by 2 °C from a random midpoint.
    Also performed in raw physical space for physical correctness.
    """
    if scaler is None:
        faulty = norm_window.copy()
        drop_idx = np.random.randint(2, len(norm_window) - 2)
        faulty[drop_idx:, V_IDX] *= 0.95
        faulty[drop_idx:, T_IDX] -= 0.5
        return faulty

    raw_window = scaler.inverse_transform(norm_window)
    drop_idx = np.random.randint(2, len(raw_window) - 2)

    # MD §5.2 exact spec
    raw_window[drop_idx:, V_IDX] *= 0.95
    raw_window[drop_idx:, T_IDX] -= 2.0

    faulty_norm = scaler.transform(raw_window)
    return faulty_norm.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Synthetic fault generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_synthetic_faults():
    """
    Loads per-(profile, temperature) normalized training windows and
    injects ISC and V/T-drop faults.

    FIX #6: Fault injection is performed in physical space using the
    matching per-temperature scaler, then re-normalized.
    """
    raw_files = sorted(WINDOW_DIR.glob("*_train_windows.npy"))
    if not raw_files:
        log.error("No train windows found. Run 01_window_and_normalize.py first.")
        return

    all_isc      = []
    all_vt_drops = []

    for file in raw_files:
        windows = np.load(file)          # (N, 10, 3) — normalized
        scaler  = _load_scaler_for_file(file)

        # ≈ 5% of windows (MD §5.2)
        num_faults = max(1, int(len(windows) * FAULT_PROPORTION))

        # ISC
        idx_isc = np.random.choice(len(windows), num_faults, replace=False)
        isc_windows = np.array(
            [inject_soft_isc(windows[i], scaler) for i in idx_isc],
            dtype=np.float32,
        )
        all_isc.append(isc_windows)

        # V/T Drop
        idx_vt = np.random.choice(len(windows), num_faults, replace=False)
        vt_windows = np.array(
            [inject_sudden_vt_drop(windows[i], scaler) for i in idx_vt],
            dtype=np.float32,
        )
        all_vt_drops.append(vt_windows)

        log.info("%-30s  ISC=%d  VT-drop=%d",
                 file.name, num_faults, num_faults)

    if all_isc:
        isc_arr = np.concatenate(all_isc, axis=0)
        np.save(ISC_DIR / "isc_windows.npy", isc_arr)
        log.info("Saved %d ISC fault windows.", len(isc_arr))

    if all_vt_drops:
        vt_arr = np.concatenate(all_vt_drops, axis=0)
        np.save(VT_DROP_DIR / "vt_drop_windows.npy", vt_arr)
        log.info("Saved %d V/T-drop fault windows.", len(vt_arr))


# ──────────────────────────────────────────────────────────────────────────────
# NREL trajectory generation — FIX #7
# ──────────────────────────────────────────────────────────────────────────────

def _slice_to_windows(
    trajectory: np.ndarray, label_series: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    FIX #7: Slices a 180-sample (180 s × 3-channel) NREL trajectory into
    (N, 10, 3) windows with 5-sample stride to match the AE input shape.
    Returns the windowed data and the majority label for each window.
    """
    T = len(trajectory)
    windows, labels = [], []

    for start in range(0, T - DYN_WINDOW_SIZE + 1, DYN_STEP_SIZE):
        w = trajectory[start : start + DYN_WINDOW_SIZE]
        # Majority label in the window
        lbl = int(np.bincount(label_series[start : start + DYN_WINDOW_SIZE].astype(int)).argmax())
        windows.append(w)
        labels.append(lbl)

    return (
        np.array(windows, dtype=np.float32),
        np.array(labels,  dtype=np.int8),
    )


def generate_nrel_trajectories():
    """
    MD §5.3: Physics-informed generator that reads the NREL Battery Failure
    Databank and extrapolates a 180-second thermal runaway trajectory per event.

    Phases (MD §5.3.1):
      t < 60 s  → Normal      (label 0)
      60–120 s  → Warning     (label 1)
      ≥ 120 s   → Catastrophic (label 2)

    FIX #7: Each 180-sample trajectory is further sliced into 10-sample
    windows (stride 5) before saving, so they can be directly compared
    against the Autoencoder's output in tune_thresholds().
    """
    if not NREL_FILE.exists():
        log.warning("NREL databank not found at %s. Skipping.", NREL_FILE)
        return

    try:
        df = pd.read_excel(NREL_FILE)
    except Exception as exc:
        log.error("Failed to read NREL file: %s", exc)
        return

    # ── Column resolution (MD §5.3.1 canonical names) ────────────────────────
    temp_col   = next((c for c in df.columns if "temp"   in c.lower() and "trigger" in c.lower()),
                      "Avg-Cell-Temp-At-Trigger-degC")
    volt_col   = next((c for c in df.columns if "nominal" in c.lower() and "volt"  in c.lower()),
                      "Cell-Nominal-Voltage-V")
    energy_col = next((c for c in df.columns if "energy" in c.lower() and "yield"  in c.lower()),
                      "Corrected-Total-Energy-Yield-kJ")

    log.info("NREL columns resolved → temp=%s  volt=%s  energy=%s",
             temp_col, volt_col, energy_col)

    all_windows, all_labels = [], []
    skipped = 0

    for _, row in df.iterrows():
        try:
            t_trigger = float(row[temp_col])
            v_nom     = float(row[volt_col])
            e_yield   = float(row[energy_col])

            # Clamp unreasonable sensor readings
            if not (20 < t_trigger < 500) or v_nom <= 0 or e_yield <= 0:
                skipped += 1
                continue
        except (ValueError, KeyError, TypeError):
            skipped += 1
            continue

        # ── Build 180-sample (180 s × 1 Hz) trajectory ───────────────────────
        V = np.zeros(180, dtype=np.float32)
        I = np.zeros(180, dtype=np.float32)
        T = np.zeros(180, dtype=np.float32)
        L = np.zeros(180, dtype=np.float32)

        # Phase 0 — Normal (0–59 s)
        T[:60] = 25.0 + np.random.normal(0, 0.5, 60)
        V[:60] = v_nom + np.random.normal(0, 0.01, 60)
        I[:60] = np.random.normal(1.0, 0.2, 60)
        L[:60] = 0

        # Phase 1 — Heating / Warning (60–119 s)
        T[60:120] = np.linspace(25.0, t_trigger, 60) + np.random.normal(0, 1.0, 60)
        V[60:120] = v_nom - np.linspace(0, 0.20, 60)
        I[60:120] = 0.0   # cell typically disconnects at warning stage
        L[60:120] = 1

        # Phase 2 — Catastrophic Runaway (120–179 s)
        # Exponential thermal excursion scaled by energy yield (MD §5.3.1)
        max_temp = t_trigger + e_yield * 5.0
        T[120:] = np.clip(
            t_trigger * np.exp(np.linspace(0, 2, 60)), None, max_temp
        ).astype(np.float32)
        V[120:] = np.clip(
            V[119] - np.linspace(0, v_nom, 60), 0, None
        ).astype(np.float32)
        I[120:] = 0.0
        L[120:] = 2

        # Stack into (180, 3) trajectory — [V, I, T]
        trajectory = np.column_stack((V, I, T))

        # FIX #7: Slice into 10-sample windows (stride=5)
        win_arr, lbl_arr = _slice_to_windows(trajectory, L)
        all_windows.append(win_arr)
        all_labels.append(lbl_arr)

    if all_windows:
        windows_out = np.concatenate(all_windows, axis=0)
        labels_out  = np.concatenate(all_labels,  axis=0)
        np.save(NREL_DIR / "nrel_windows.npy", windows_out)
        np.save(NREL_DIR / "nrel_labels.npy",  labels_out)
        log.info(
            "Saved %d NREL windows from %d events  (skipped=%d)  shape=%s",
            len(windows_out),
            len(all_windows),
            skipped,
            windows_out.shape,
        )
    else:
        log.error("No valid NREL events parsed. Check databank columns.")


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("═══ 03 — Anomaly Injection ═══")
    generate_synthetic_faults()
    generate_nrel_trajectories()
    log.info("Done.")
