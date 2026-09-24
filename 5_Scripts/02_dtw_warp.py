"""
02_dtw_warp.py
==============
DTW augmentation applied *exclusively* to the three Dynamic Test Profiles
(DST, FUDS, US06) as mandated by MD §3.2.

Key fixes from code review:
  - FIX #1 : Actually calls fastdtw. The old implementation used only
              scipy.interp1d (plain resampling), which is NOT DTW at all.
  - FIX #1b: Sakoe-Chiba band is now enforced inside fastdtw via the
              `radius` parameter set to 10% of the window length.
  - FIX #1c: Applies barycentric averaging on the warping path to reconstruct
              an augmented time-series that respects the alignment path.
  - FIX #10 : np.random.seed added for reproducibility.

DTW augmentation strategy (MD §3.2.3–3.2.4):
  - For each alpha ∈ [1.05 … 1.4]: time-stretch the window by alpha,
    align the stretched series to the original via DTW, then reconstruct
    a synthetic window of identical length via barycentric averaging.
  - Final dataset = 50% raw dynamic + 50% warped dynamic.
"""

import logging
import numpy as np
from pathlib import Path
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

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
OUT_DIR     = BASE_DIR / "3_DTW_Augmented_Training_Set"
WARPED_DIR  = OUT_DIR / "warped_dynamic"
MIXED_DIR   = OUT_DIR / "mixed_training_data"
RAW_OUT_DIR = OUT_DIR / "raw_dynamic"

for d in [WARPED_DIR, MIXED_DIR, RAW_OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# DTW parameters — MD §3.2.3
# alpha = 1.0 → fresh cell; alpha = 1.4 → SOH ≈ 0.8
# ──────────────────────────────────────────────────────────────────────────────
ALPHA_STEPS = [1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40]
WINDOW_SIZE = 10   # samples at 1 Hz


def _create_aged_reference(window: np.ndarray, alpha: float) -> np.ndarray:
    """
    Time-stretches `window` by `alpha` using linear interpolation to produce
    a synthetic "aged" reference signal of the same length.
    The stretched signal is what the DTW path will align back to the original.
    t' = alpha * t  (MD §3.2.3)
    """
    n = len(window)
    t_orig    = np.arange(n, dtype=float)
    t_stretch = t_orig / alpha                    # compress sample grid so
                                                  # stretched_ref[t] ≈ window[t/α]
    stretched = np.zeros_like(window)
    for ch in range(window.shape[1]):
        stretched[:, ch] = np.interp(t_orig, t_stretch, window[:, ch])
    return stretched


def apply_dtw_warping(window: np.ndarray, alpha: float) -> np.ndarray:
    """
    FIX #1 / #1b / #1c — True DTW augmentation via fastdtw.

    Steps:
      1. Create an aged reference (time-stretched by alpha).
      2. Align original → aged_ref using fastdtw with a Sakoe-Chiba band of
         10% of window length (MD §3.2.3 constraint).
      3. Reconstruct a warped window of the original length by averaging
         (barycentric) the original samples that map to each output timestep.

    The result is a synthetic window that looks like `window` after SOH
    degradation has slowed the electrochemical response.

    Parameters
    ----------
    window : np.ndarray, shape (T, C)
    alpha  : float — time-stretch factor; 1.0 = no aging, 1.4 ≈ SOH 0.8

    Returns
    -------
    np.ndarray, shape (T, C)
    """
    n_samples, n_features = window.shape

    # Sakoe-Chiba band: 10% of window length (MD §3.2.3)
    sc_radius = max(1, int(n_samples * 0.10))

    # 1. Produce aged reference
    aged_ref = _create_aged_reference(window, alpha)

    # 2. Compute warping path  (fastdtw returns (distance, path))
    #    We compare multi-channel windows using Euclidean distance row-wise.
    _, path = fastdtw(window, aged_ref, radius=sc_radius, dist=euclidean)

    # 3. Barycentric averaging: for each output index (aged_ref index),
    #    collect all original indices mapped to it and average them.
    #    This preserves the original temporal grid length.
    warped = np.zeros((n_samples, n_features), dtype=np.float32)
    counts = np.zeros(n_samples, dtype=np.int32)

    for (src_idx, tgt_idx) in path:
        warped[tgt_idx] += window[src_idx]
        counts[tgt_idx] += 1

    # Avoid division by zero for any output timestep not covered by path
    mask = counts > 0
    warped[mask]  /= counts[mask, np.newaxis]
    warped[~mask]  = window[~mask]   # fall back to original if uncovered

    return warped


def augment_and_mix():
    """
    FIX #1: Reads per-(profile, temperature) training windows, applies DTW
    warping with the fastdtw-based implementation, and builds the 50/50
    mixed training set required by MD §3.2.4.
    """
    raw_files = sorted(WINDOW_DIR.glob("*_train_windows.npy"))

    if not raw_files:
        log.error(
            "No train windows found in %s. "
            "Run 01_window_and_normalize.py first.", WINDOW_DIR
        )
        return

    all_raw_windows     = []
    all_warped_windows  = []

    for file in raw_files:
        log.info("Loading %s for DTW augmentation…", file.name)
        windows = np.load(file)          # shape (N, 10, 3)
        all_raw_windows.append(windows)

        # Mirror to raw_dynamic/ for traceability
        np.save(RAW_OUT_DIR / file.name, windows)

        # ── Warp across all alpha steps ──────────────────────────────────
        for alpha in ALPHA_STEPS:
            log.info("  alpha=%.2f  (SOH≈%.2f)…", alpha, 1.0 / alpha)

            # Spread the warp budget evenly across alpha steps
            num_to_warp = max(1, len(windows) // len(ALPHA_STEPS))
            idx = np.random.choice(len(windows), num_to_warp, replace=False)
            subset = windows[idx]

            warped_subset = np.array(
                [apply_dtw_warping(w, alpha) for w in subset],
                dtype=np.float32,
            )
            all_warped_windows.append(warped_subset)

            # Persist per-alpha warped windows (MD §2 dir structure)
            alpha_dir = WARPED_DIR / f"alpha_{alpha:.2f}"
            alpha_dir.mkdir(exist_ok=True)
            np.save(alpha_dir / f"warped_{file.name}", warped_subset)

    # ── 50/50 mix — MD §3.2.4 ────────────────────────────────────────────────
    combined_raw    = np.concatenate(all_raw_windows,    axis=0)
    combined_warped = np.concatenate(all_warped_windows, axis=0)

    log.info("Total raw windows    : %d", len(combined_raw))
    log.info("Total warped windows : %d", len(combined_warped))

    min_len = min(len(combined_raw), len(combined_warped))
    idx_raw    = np.random.choice(len(combined_raw),    min_len, replace=False)
    idx_warped = np.random.choice(len(combined_warped), min_len, replace=False)

    mixed = np.concatenate(
        [combined_raw[idx_raw], combined_warped[idx_warped]], axis=0
    )
    np.random.shuffle(mixed)

    out = MIXED_DIR / "mixed_training_set.npy"
    np.save(out, mixed)
    log.info("Mixed training set saved → %s  shape=%s", out.name, mixed.shape)


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("═══ 02 — DTW Augmentation ═══")
    augment_and_mix()
    log.info("Done.")
