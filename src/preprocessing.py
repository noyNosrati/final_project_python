"""
Preprocessing, input validation, blink detection, smoothing, and velocity calculation
for eye-tracking time-series data.

Why do we need this file?
Raw eye-tracking data has two main problems:
1. Blinks: When the person blinks, the eye tracker loses the eye (NaN gaze, 0 pupil).
2. Sensor noise: At high sampling rates (500 Hz = every 2 ms), tiny measurement jitter
   makes the eye look like it is moving fast even when it is completely still.

This module cleans the data step-by-step so the event detectors (I-VT and I-DT)
can work accurately.
"""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.config import (
    MAX_BLINK_INTERP_MS,
    MIN_VALID_PUPIL_MM,
    SAMPLING_RATE_HZ,
)

# Every input DataFrame MUST have at least these 4 columns
REQUIRED_COLUMNS = {"time_ms", "x_deg", "y_deg", "pupil_mm"}


def validate_eye_data(df: pd.DataFrame) -> None:
    """
    Safety check before we touch the data.
    Makes sure the table is not empty, has all required columns, and that time
    moves forward normally without missing timestamps.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    # Check if any required column is missing
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    # Time cannot have missing values (NaN) or go backwards
    if df["time_ms"].isna().any():
        raise ValueError("Column 'time_ms' contains NaN values.")
    if not df["time_ms"].is_monotonic_increasing:
        raise ValueError("Column 'time_ms' must be monotonically increasing.")


def preprocess_eye_data(
    df: pd.DataFrame,
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
    min_valid_pupil_mm: float = MIN_VALID_PUPIL_MM,
    max_blink_interp_ms: float = MAX_BLINK_INTERP_MS,
    apply_smoothing: bool = True,
    savgol_window: int = 11,
    savgol_polyorder: int = 2,
) -> pd.DataFrame:
    """
    Clean raw eye-tracking data and compute angular velocity (degrees per second).

    Pipeline steps:
    1. Validate the input table.
    2. Mark blinks / missing samples (where gaze is NaN or pupil is too small).
    3. Fill short blink gaps with linear interpolation (drawing a straight line across the gap).
    4. Smooth the gaze signal using a Savitzky-Golay filter to remove tiny sensor jitter
       without blurring real saccades.
    5. Calculate eye speed (velocity) from sample to sample.

    Returns a copy of the DataFrame with new columns:
    - 'is_blink' (bool): True if the sample was a blink or lost tracking.
    - 'x_clean', 'y_clean', 'pupil_clean' (float): Cleaned (and smoothed) signals.
    - 'velocity_deg_s' (float): Eye movement speed in degrees/second.
    """
    # Step 1: Run safety checks and make a copy so we don't overwrite the original data
    validate_eye_data(df)
    out = df.copy().reset_index(drop=True)

    # ------------------------------------------------------------------
    # Step 2: Detect blinks / data loss
    # ------------------------------------------------------------------
    # A sample is considered a blink/invalid if X, Y, or pupil is NaN,
    # OR if the pupil diameter is unrealistically small (< 1.5 mm).
    is_blink = (
        out["x_deg"].isna()
        | out["y_deg"].isna()
        | out["pupil_mm"].isna()
        | (out["pupil_mm"] < min_valid_pupil_mm)
    )
    out["is_blink"] = is_blink

    # ------------------------------------------------------------------
    # Step 3: Fill blink gaps (Interpolation)
    # ------------------------------------------------------------------
    # First, turn all blink samples into NaN so interpolation knows what to fill
    x_clean = out["x_deg"].astype(float).mask(is_blink, np.nan)
    y_clean = out["y_deg"].astype(float).mask(is_blink, np.nan)
    pupil_clean = out["pupil_mm"].astype(float).mask(is_blink, np.nan)

    # Convert max blink duration from milliseconds to number of samples
    # Example: 400 ms at 500 Hz = 200 samples
    max_gap_samples = max(1, int((max_blink_interp_ms / 1000.0) * sampling_rate_hz))

    # Connect the dots across short gaps; bfill/ffill handles edge cases at start/end
    x_clean = x_clean.interpolate(method="linear", limit=max_gap_samples).bfill().ffill()
    y_clean = y_clean.interpolate(method="linear", limit=max_gap_samples).bfill().ffill()
    pupil_clean = pupil_clean.interpolate(method="linear", limit=max_gap_samples).bfill().ffill()

    # ------------------------------------------------------------------
    # Step 4: Smooth the gaze signal (Savitzky-Golay filter)
    # ------------------------------------------------------------------
    # Why? At 500 Hz (2 ms steps), even 0.05 deg of random sensor noise creates
    # fake speeds of ~40 deg/s, which tricks the I-VT detector into thinking
    # a quiet fixation is a saccade.
    # Savitzky-Golay fits a tiny smooth curve over `savgol_window` samples (11 samples = 22 ms),
    # removing tiny jitter while keeping sharp saccades intact.
    if apply_smoothing and len(out) >= savgol_window:
        x_clean = pd.Series(
            savgol_filter(x_clean.to_numpy(dtype=float), window_length=savgol_window, polyorder=savgol_polyorder),
            index=out.index,
        )
        y_clean = pd.Series(
            savgol_filter(y_clean.to_numpy(dtype=float), window_length=savgol_window, polyorder=savgol_polyorder),
            index=out.index,
        )

    out["x_clean"] = x_clean
    out["y_clean"] = y_clean
    out["pupil_clean"] = pupil_clean

    # ------------------------------------------------------------------
    # Step 5: Compute point-to-point angular velocity (degrees / second)
    # ------------------------------------------------------------------
    # Speed = Distance / Time
    # Time step between consecutive samples (converted from ms to seconds)
    dt_sec = np.diff(out["time_ms"].to_numpy(dtype=float)) / 1000.0
    # Safety guard: avoid dividing by zero if two timestamps are identical
    dt_sec = np.where(dt_sec <= 0, 1.0 / sampling_rate_hz, dt_sec)

    # Distance moved between consecutive samples using Pythagoras: sqrt(dx^2 + dy^2)
    dx = np.diff(out["x_clean"].to_numpy(dtype=float))
    dy = np.diff(out["y_clean"].to_numpy(dtype=float))
    dist_deg = np.hypot(dx, dy)

    # First sample has no previous sample to compare to, so its velocity is 0
    velocity = np.zeros(len(out), dtype=float)
    velocity[1:] = dist_deg / dt_sec

    # Force velocity to 0 during blinks so blink boundaries don't create fake speed spikes
    velocity[is_blink.to_numpy()] = 0.0
    out["velocity_deg_s"] = velocity

    return out


def compute_data_quality_summary(df: pd.DataFrame) -> dict[str, float]:
    """
    Calculate a quick summary of data quality:
    total samples, how many were blinks/lost, and the percentage of data loss.
    """
    n_total = len(df)
    n_blinks = int(df["is_blink"].sum()) if "is_blink" in df.columns else 0
    loss_pct = (100.0 * n_blinks / n_total) if n_total > 0 else 0.0
    return {
        "n_samples": float(n_total),
        "n_blink_samples": float(n_blinks),
        "data_loss_pct": round(loss_pct, 2),
    }