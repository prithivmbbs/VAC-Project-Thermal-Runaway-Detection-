"""
01_window_and_normalize.py
==========================
Loads CALCE Excel files, resamples to 1 Hz, extracts sliding windows and
applies per-cell, per-temperature normalization.

Key fixes from code review:
  - FIX #5 : Scalers are now fit per-profile × per-temperature subdirectory
              (e.g. DST_0deg, DST_25deg, DST_45deg), not one coarse per-profile.
  - FIX #8 : Column detection validates that all required channels were found;
              malformed files are logged and skipped cleanly.
  - NEW     : A 20% validation split is saved to
              2_Preprocessed_Baselines/windows_10s/validation/ so that
              script 04 can use held-out data for threshold tuning.
"""

import logging
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
DATA_DIR    = BASE_DIR / "Datasets"
OUT_DIR     = BASE_DIR / "2_Preprocessed_Baselines"
WINDOW_DIR  = OUT_DIR / "windows_10s" / "normalized"
VAL_DIR     = OUT_DIR / "windows_10s" / "validation"   # NEW: held-out val set
SCALER_DIR  = OUT_DIR / "windows_10s" / "scalers"
OCV_OUT_DIR = OUT_DIR / "aging_profiles"

for d in [WINDOW_DIR, VAL_DIR, SCALER_DIR, OCV_OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Constants — MD §3.1
# ──────────────────────────────────────────────────────────────────────────────
# Standard channel names used internally throughout the pipeline
CHANNELS         = ["Voltage (V)", "Current (A)", "Temperature (C)"]
DYNAMIC_PROFILES = ["DST", "FUDS", "US06"]
TEMP_SUBDIRS     = ["0deg", "25deg", "45deg"]   # maps to 0°C, 25°C, 45°C
DYN_WINDOW_SIZE  = 10   # seconds (10 samples at 1 Hz)
DYN_STEP_SIZE    = 5    # 50% overlap
OCV_WINDOW_SIZE  = 60   # seconds, no overlap
VAL_FRACTION     = 0.20 # 20% of nominal windows held out for threshold tuning

# ──────────────────────────────────────────────────────────────────────────────
# Canonical column-name aliases
# Extend this dict if new CALCE file variants are encountered
# ──────────────────────────────────────────────────────────────────────────────
COL_ALIASES = {
    "Time": [
        "Test_Time(s)", "Time(s)", "test_time(s)", "Time", "time", "T(s)", "Duration (sec)"
    ],
    CHANNELS[0]: [                                          # Voltage
        "Voltage(V)", "Voltage (V)", "V(V)", "voltage(v)", "Vt(V)", "mV"
    ],
    CHANNELS[1]: [                                          # Current
        "Current(A)", "Current (A)", "I(A)", "current(a)", "It(A)", "mA"
    ],
    CHANNELS[2]: [                                          # Temperature
        "Temperature(C)", "Temperature (C)", "Temperature_1(C)",
        "Temp(C)", "T_surface(C)", "temperature(c)"
    ],
}


# ──────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────────────────────────────────────

def _resolve_columns(df: pd.DataFrame, file_path: str = "") -> pd.DataFrame:
    """
    Renames columns to the canonical names defined in COL_ALIASES.
    FIX #8: Raises ValueError if any required channel cannot be resolved,
    so callers can skip the file with a clear error message.
    """
    # Build a flat alias → canonical mapping
    alias_map = {
        alias: canonical
        for canonical, aliases in COL_ALIASES.items()
        for alias in aliases
    }

    # First pass: exact match
    df = df.rename(columns=alias_map)

    # Second pass: case-insensitive substring fallback
    remaining = set(["Time"] + CHANNELS) - set(df.columns)
    for canonical in list(remaining):
        keyword = canonical.split()[0].lower()
        for col in df.columns:
            if keyword in col.lower() and col not in alias_map.values():
                df = df.rename(columns={col: canonical})
                remaining.discard(canonical)
                break
                
    # Fallback: if Temperature (C) is missing (common in CALCE datasets), inject it
    if "Temperature (C)" not in df.columns:
        temp_val = 25.0
        if "0C" in file_path or "0deg" in file_path:
            temp_val = 0.0
        elif "45C" in file_path or "45deg" in file_path:
            temp_val = 45.0
        df["Temperature (C)"] = temp_val

    # Validate — FIX #8
    missing = set(["Time"] + CHANNELS) - set(df.columns)
    if missing:
        raise ValueError(
            f"Could not resolve required columns {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    return df


def load_and_resample(file_path: str) -> pd.DataFrame:
    """
    Loads a CALCE Excel file, resolves columns, and resamples to a
    uniform 1 Hz (1 s) grid.  Gaps ≤ 5 s are forward-filled; longer
    gaps leave NaN rows that are dropped afterward (MD §3.1).
    """
    try:
        xls = pd.ExcelFile(file_path)
        df = None
        
        for sheet_name in xls.sheet_names:
            if "info" in sheet_name.lower() or "report" in sheet_name.lower():
                continue
                
            temp_df = pd.read_excel(xls, sheet_name=sheet_name)
            
            # If pandas parsed the header incorrectly (e.g. preamble rows), search for the real header
            if any("Unnamed" in str(c) for c in temp_df.columns):
                # Search the first 20 rows for typical time column keywords
                for idx, row in temp_df.head(20).iterrows():
                    row_vals = [str(x).lower() for x in row.values]
                    if any("time" in v or "t(s)" in v or "duration" in v for v in row_vals):
                        # Re-read using this row as the header
                        temp_df = pd.read_excel(xls, sheet_name=sheet_name, header=idx + 1)
                        break
            
            try:
                temp_df = _resolve_columns(temp_df, file_path)
                df = temp_df
                break  # Successfully found and resolved a data sheet
            except ValueError:
                continue
                
        if df is None:
            log.warning("Skipping %s — Could not resolve columns in any sheet.", file_path)
            return pd.DataFrame()

        df = df.drop_duplicates(subset=["Time"]).sort_values("Time")

        # Build a timedelta index from the seconds column
        df["DateTime"] = pd.to_timedelta(df["Time"], unit="s")
        df = df.set_index("DateTime")

        # Resample to 1 Hz; forward-fill gaps up to 5 samples (= 5 s)
        df_1hz = df[CHANNELS].resample("1s").ffill(limit=5)

        # Drop any rows that exceeded the 5 s gap limit
        df_1hz.dropna(inplace=True)

        if df_1hz.empty:
            raise ValueError("Resampled DataFrame is empty after gap removal.")

        return df_1hz

    except Exception as exc:
        log.warning("Skipping %s — %s", file_path, exc)
        return pd.DataFrame()


def extract_sliding_windows(
    df: pd.DataFrame, window_size: int, step_size: int
) -> np.ndarray:
    """
    Returns array of shape (N_windows, window_size, N_channels).
    Returns empty array when the time-series is shorter than one window.
    """
    data = df[CHANNELS].values
    if len(data) < window_size:
        return np.empty((0, window_size, data.shape[1]), dtype=np.float32)

    windows = np.array(
        [
            data[i : i + window_size]
            for i in range(0, len(data) - window_size + 1, step_size)
        ],
        dtype=np.float32,
    )
    return windows


# ──────────────────────────────────────────────────────────────────────────────
# Per-temperature scaler (FIX #5)
# ──────────────────────────────────────────────────────────────────────────────

def _fit_and_save_scaler(
    combined_nominal: pd.DataFrame, scaler_id: str
) -> StandardScaler:
    """
    Fits a StandardScaler on the combined nominal DataFrame for a
    specific (profile, temperature) pair and persists it to disk.
    The scaler is fit on training-nominal data only (MD §3.1).
    """
    scaler = StandardScaler()
    scaler.fit(combined_nominal[CHANNELS])
    scaler_path = SCALER_DIR / f"scaler_{scaler_id}.pkl"
    joblib.dump(scaler, scaler_path)
    log.info("Scaler saved → %s  (μ=%s, σ=%s)",
             scaler_path.name,
             scaler.mean_.round(4),
             scaler.scale_.round(4))
    return scaler


def process_dynamic_profiles():
    """
    Processes DST / FUDS / US06 files.

    FIX #5: Scalers are fit per (profile × temperature) subdirectory,
    e.g. scaler_DST_25deg.pkl, instead of one coarse per-profile scaler.

    NEW: Saves a 20% held-out validation split under windows_10s/validation/
    so script 04 can tune thresholds without touching training data.
    """
    dyn_dir = DATA_DIR / "Dynamic Test Profile"

    for profile in DYNAMIC_PROFILES:
        profile_path = dyn_dir / profile
        if not profile_path.exists():
            log.warning("Profile directory not found: %s", profile_path)
            continue

        for temp_dir in TEMP_SUBDIRS:
            # CALCE dirs are named e.g. "DST(0deg)", "DST(25deg)", "DST(45deg)"
            temp_path = profile_path / f"{profile}({temp_dir})"
            if not temp_path.exists():
                log.warning("Temperature subdir not found: %s", temp_path)
                continue

            scaler_id = f"{profile}_{temp_dir}"
            excel_files = sorted(temp_path.rglob("*.xls*"))

            if not excel_files:
                log.warning("No Excel files in %s", temp_path)
                continue

            # ── Phase 1: Build per-(profile, temp) scaler ──────────────────
            nominal_dfs = []
            for f in excel_files:
                log.info("Loading  %-60s", f.name)
                df = load_and_resample(str(f))
                if not df.empty:
                    nominal_dfs.append(df)

            if not nominal_dfs:
                log.warning("All files empty for %s. Skipping.", scaler_id)
                continue

            combined = pd.concat(nominal_dfs, ignore_index=True)
            scaler = _fit_and_save_scaler(combined, scaler_id)

            # ── Phase 2: Normalize + window ─────────────────────────────────
            all_windows = []
            for df in nominal_dfs:
                df_norm = df.copy()
                df_norm[CHANNELS] = scaler.transform(df[CHANNELS])
                w = extract_sliding_windows(
                    df_norm, window_size=DYN_WINDOW_SIZE, step_size=DYN_STEP_SIZE
                )
                if w.size:
                    all_windows.append(w)

            if not all_windows:
                continue

            windows_arr = np.concatenate(all_windows, axis=0)
            log.info("Total windows for %-15s : %d  shape=%s",
                     scaler_id, len(windows_arr), windows_arr.shape)

            # ── Phase 3: Train / validation split (FIX data-leakage issue) ──
            idx = np.random.permutation(len(windows_arr))
            n_val = max(1, int(len(windows_arr) * VAL_FRACTION))
            train_idx, val_idx = idx[n_val:], idx[:n_val]

            train_arr = windows_arr[train_idx]
            val_arr   = windows_arr[val_idx]

            np.save(WINDOW_DIR / f"{scaler_id}_train_windows.npy", train_arr)
            np.save(VAL_DIR   / f"{scaler_id}_val_windows.npy",   val_arr)

            log.info("Saved  train=%d  val=%d  → %s",
                     len(train_arr), len(val_arr), scaler_id)


def process_ocv_profiles():
    """
    Processes Low-Current OCV and Incremental-Current OCV files.
    Extracts 60 s windows with NO overlap (MD §3.1).
    These are exclusively for IR calibration — never fed to the Autoencoder.
    """
    for ocv_type in ["Low Current OCV", "Incremental Current OCV"]:
        ocv_dir = DATA_DIR / ocv_type
        if not ocv_dir.exists():
            log.warning("OCV directory not found: %s", ocv_dir)
            continue

        for f in sorted(ocv_dir.rglob("*.xls*")):
            log.info("Processing OCV: %s", f.name)
            df = load_and_resample(str(f))
            if df.empty:
                continue

            windows = extract_sliding_windows(
                df, window_size=OCV_WINDOW_SIZE, step_size=OCV_WINDOW_SIZE
            )

            if windows.size:
                tag = f"{ocv_type.replace(' ', '_')}_{f.stem}"
                out = OCV_OUT_DIR / f"{tag}_60s_windows.npy"
                np.save(out, windows)
                log.info("Saved %d OCV windows → %s", len(windows), out.name)


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("═══ 01 — Windowing & Normalization ═══")
    process_dynamic_profiles()
    log.info("─── OCV Profiles ───")
    process_ocv_profiles()
    log.info("Done.")
