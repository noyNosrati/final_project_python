"""
Eye-movement event detection algorithms implemented from Andersson et al. (2017):
1. I-VT (Identification by Velocity Threshold; Salvucci & Goldberg, 2000)
2. I-DT (Identification by Dispersion Threshold; Salvucci & Goldberg, 2000)
"""

import numpy as np
import pandas as pd

from src.config import (
    EVENT_BLINK,
    EVENT_FIXATION,
    EVENT_SACCADE,
    IDT_DISPERSION_THRESHOLD_DEG,
    IDT_MIN_DURATION_MS,
    IVT_VELOCITY_THRESHOLD_DEG_S,
    SAMPLING_RATE_HZ,
)


def detect_ivt(
    df: pd.DataFrame,
    velocity_threshold: float = IVT_VELOCITY_THRESHOLD_DEG_S,
) -> np.ndarray:
    """
    Identification by Velocity Threshold (I-VT).

    Samples with point-to-point velocity >= velocity_threshold are classified
    as saccades; samples below the threshold are classified as fixations.
    Samples flagged as 'is_blink' are labeled as blinks.
    """
    if "velocity_deg_s" not in df.columns or "is_blink" not in df.columns:
        raise ValueError("DataFrame must be preprocessed before calling detect_ivt.")

    vel = df["velocity_deg_s"].to_numpy(dtype=float)
    is_blink = df["is_blink"].to_numpy(dtype=bool)

    labels = np.where(vel >= velocity_threshold, EVENT_SACCADE, EVENT_FIXATION)
    labels = np.where(is_blink, EVENT_BLINK, labels)
    return labels


def detect_idt(
    df: pd.DataFrame,
    dispersion_threshold_deg: float = IDT_DISPERSION_THRESHOLD_DEG,
    min_duration_ms: float = IDT_MIN_DURATION_MS,
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
) -> np.ndarray:
    """
    Identification by Dispersion Threshold (I-DT).

    Uses the Salvucci & Goldberg (2000) / Andersson et al. (2017) dispersion metric:
        D = (max(x) - min(x)) + (max(y) - min(y))

    A sliding window of at least `min_duration_ms` is expanded while D <= threshold
    and no blink occurs. Samples inside qualifying windows are labeled as fixations;
    remaining non-blink samples are labeled as saccades.
    """
    required = {"x_clean", "y_clean", "is_blink"}
    if not required.issubset(df.columns):
        raise ValueError("DataFrame must be preprocessed before calling detect_idt.")

    x = df["x_clean"].to_numpy(dtype=float)
    y = df["y_clean"].to_numpy(dtype=float)
    is_blink = df["is_blink"].to_numpy(dtype=bool)

    n = len(df)
    min_samples = max(1, int(round((min_duration_ms / 1000.0) * sampling_rate_hz)))
    labels = np.full(n, EVENT_SACCADE, dtype=object)
    labels[is_blink] = EVENT_BLINK

    i = 0
    while i < n:
        if is_blink[i]:
            i += 1
            continue

        end = i + min_samples
        if end > n:
            break

        # If a blink occurs inside the initial window, advance past the current sample
        if np.any(is_blink[i:end]):
            i += 1
            continue

        x_win = x[i:end]
        y_win = y[i:end]
        x_min, x_max = x_win.min(), x_win.max()
        y_min, y_max = y_win.min(), y_win.max()
        dispersion = (x_max - x_min) + (y_max - y_min)

        if dispersion <= dispersion_threshold_deg:
            # Expand window until dispersion exceeds threshold or a blink is reached
            while end < n and not is_blink[end]:
                new_x_min = min(x_min, x[end])
                new_x_max = max(x_max, x[end])
                new_y_min = min(y_min, y[end])
                new_y_max = max(y_max, y[end])
                new_disp = (new_x_max - new_x_min) + (new_y_max - new_y_min)
                if new_disp <= dispersion_threshold_deg:
                    x_min, x_max = new_x_min, new_x_max
                    y_min, y_max = new_y_min, new_y_max
                    end += 1
                else:
                    break

            labels[i:end] = EVENT_FIXATION
            i = end
        else:
            i += 1

    return labels


if __name__ == "__main__":
    from src.preprocessing import compute_data_quality_summary, preprocess_eye_data
    from src.simulator import simulate_operator_session

    raw_df = simulate_operator_session()
    clean_df = preprocess_eye_data(raw_df)
    clean_df["ivt_event"] = detect_ivt(clean_df)
    clean_df["idt_event"] = detect_idt(clean_df)

    print("Data Quality:", compute_data_quality_summary(clean_df))
    print("\nGround Truth counts:")
    print(clean_df["true_event"].value_counts())
    print("\nI-VT detected counts:")
    print(clean_df["ivt_event"].value_counts())
    print("\nI-DT detected counts:")
    print(clean_df["idt_event"].value_counts())
