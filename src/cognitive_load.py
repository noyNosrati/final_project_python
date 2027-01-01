"""
Application Layer: Cognitive Load Monitoring & Safety Alert System
==================================================================
This file turns raw eye-tracking events into practical safety alerts for an operator
(such as a pilot or air-traffic controller).

How it works:
Imagine looking at the 30-second recording through a 5-second magnifying glass
(a "sliding window") that moves forward by 1 second at a time:
  Window 1: 0s -> 5s
  Window 2: 1s -> 6s
  Window 3: 2s -> 7s  ...and so on.

Inside EACH 5-second window, we check three warning signs:
1. Pupil Dilation (Z-score): Is the pupil much larger than the operator's calm baseline?
2. Saccade Rate (jumps/sec): Are the eyes darting around frantically (High Load Scanning)?
3. Max Fixation Duration (ms): Is the operator "stuck" staring at one spot (Tunnel Vision)?

Finally, we combine these into a single Load Score (0.0 = calm, 1.0 = extreme load)
and trigger an alert if any safety threshold is crossed.
"""

import numpy as np
import pandas as pd

from src.config import (
    COGNITIVE_LOAD_ALERT_THRESHOLD,
    EVENT_FIXATION,
    EVENT_SACCADE,
    HIGH_LOAD_SACCADE_RATE_HZ,
    PUPIL_DILATION_ALERT_Z,
    SAMPLING_RATE_HZ,
    TUNNEL_VISION_FIXATION_MS,
    WINDOW_SIZE_SEC,
    WINDOW_STEP_SEC,
)


def extract_event_durations_ms(
    labels: np.ndarray,
    target_event: str,
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
) -> list[float]:
    """
    Group consecutive identical labels into separate events and measure how long
    each event lasted (in milliseconds).

    Simple example (at 500 Hz, where 1 sample = 2 ms):
    If labels = ['fixation', 'fixation', 'fixation', 'saccade', 'fixation', 'fixation']
    and target_event = 'fixation':
    - First streak has 3 samples -> 3 * 2 ms = 6.0 ms
    - Second streak has 2 samples -> 2 * 2 ms = 4.0 ms
    Returns: [6.0, 4.0]
    """
    durations_ms: list[float] = []
    ms_per_sample = 1000.0 / sampling_rate_hz  # At 500 Hz, each sample is 2.0 ms

    count = 0  # Counts how many samples in a row match `target_event`
    for lbl in labels:
        if lbl == target_event:
            count += 1
        elif count > 0:
            # The streak just ended! Save its duration and reset the counter
            durations_ms.append(count * ms_per_sample)
            count = 0

    # If the recording ended while we were still in the middle of a streak, save it too
    if count > 0:
        durations_ms.append(count * ms_per_sample)

    return durations_ms


def compute_cognitive_load_timeline(
    df: pd.DataFrame,
    event_col: str = "ivt_event",
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
    window_size_sec: float = WINDOW_SIZE_SEC,
    window_step_sec: float = WINDOW_STEP_SEC,
    baseline_duration_sec: float = 10.0,
) -> pd.DataFrame:
    """
    Slide a 5-second window across the session and compute cognitive load scores
    and safety alerts for every window.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame with 'time_ms', 'pupil_clean', 'is_blink', and a detector column.
    event_col : str
        Which detector's labels to use ('ivt_event' or 'idt_event').
    baseline_duration_sec : float
        The first N seconds of the session used to learn the operator's normal,
        resting pupil size (so alerts are personalized to this specific person).

    Returns
    -------
    pd.DataFrame
        A summary table with one row per 5-second window.
    """
    # Safety check: make sure all needed columns exist
    required = {"time_ms", "pupil_clean", "is_blink", event_col}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame missing required columns: {sorted(required - set(df.columns))}")

    # ------------------------------------------------------------------
    # STEP 1: Learn the operator's personal resting pupil baseline
    # ------------------------------------------------------------------
    # Take the first `baseline_duration_sec` (default 10s = 5000 samples)
    baseline_samples = min(len(df), int(baseline_duration_sec * sampling_rate_hz))
    baseline_df = df.iloc[:baseline_samples]

    # Ignore blinks so 0.0 mm blink values don't ruin the baseline average
    valid_baseline_pupil = baseline_df.loc[~baseline_df["is_blink"], "pupil_clean"]
    baseline_mean = float(valid_baseline_pupil.mean())

    # Standard deviation tells us how much the pupil normally fluctuates.
    # max(..., 0.05) prevents dividing by zero if the signal were perfectly flat.
    baseline_std = max(float(valid_baseline_pupil.std()), 0.05)

    # ------------------------------------------------------------------
    # STEP 2: Slide the 5-second window across the entire session
    # ------------------------------------------------------------------
    win_samples = int(window_size_sec * sampling_rate_hz)       # 5s * 500Hz = 2500 samples
    step_samples = max(1, int(window_step_sec * sampling_rate_hz))  # 1s * 500Hz = 500 samples

    records = []
    for start in range(0, len(df) - win_samples + 1, step_samples):
        end = start + win_samples
        win = df.iloc[start:end]  # Slice out the current 5-second chunk

        # Record the time range of this window (in seconds)
        window_start_sec = float(win["time_ms"].iloc[0]) / 1000.0
        window_end_sec = float(win["time_ms"].iloc[-1]) / 1000.0
        window_center_sec = 0.5 * (window_start_sec + window_end_sec)

        # --- Metric A: Pupil Dilation Z-score ---
        # Z-score = (Current Pupil - Baseline Mean) / Baseline Std
        # Example: Z = 0 means normal; Z = +3 means much larger than usual!
        valid_pupil = win.loc[~win["is_blink"], "pupil_clean"]
        if len(valid_pupil) > 0:
            mean_pupil = float(valid_pupil.mean())
            pupil_z = (mean_pupil - baseline_mean) / baseline_std
        else:
            mean_pupil = baseline_mean
            pupil_z = 0.0

        # --- Metric B: Saccade Rate (saccades per second) ---
        # Count how many separate saccades happened in this 5s window, then divide by 5s
        win_events = win[event_col].to_numpy()
        saccade_durations = extract_event_durations_ms(win_events, EVENT_SACCADE, sampling_rate_hz)
        saccade_rate_hz = len(saccade_durations) / window_size_sec

        # --- Metric C: Longest Fixation in this window (ms) ---
        # If the operator stared at one spot for > 1200 ms, that's Tunnel Vision
        fixation_durations = extract_event_durations_ms(win_events, EVENT_FIXATION, sampling_rate_hz)
        max_fixation_ms = max(fixation_durations) if fixation_durations else 0.0

        # ------------------------------------------------------------------
        # STEP 3: Convert each metric into a 0.0 -> 1.0 risk score
        # ------------------------------------------------------------------
        # np.clip(..., 0.0, 1.0) keeps every sub-score neatly between 0 and 1
        pupil_risk = float(np.clip(pupil_z / (PUPIL_DILATION_ALERT_Z * 2.0), 0.0, 1.0))
        saccade_risk = float(np.clip(saccade_rate_hz / HIGH_LOAD_SACCADE_RATE_HZ, 0.0, 1.0))
        tunnel_risk = float(np.clip(max_fixation_ms / TUNNEL_VISION_FIXATION_MS, 0.0, 1.0))

        # Final Load Score = 50% Physiological (pupil) + 50% Behavioral (worst of scanning or tunnel vision)
        # We use max(saccade_risk, tunnel_risk) because an operator can't have both at the exact same time.
        behavioral_risk = max(saccade_risk, tunnel_risk)
        load_score = float(np.clip(0.5 * pupil_risk + 0.5 * behavioral_risk, 0.0, 1.0))

        # ------------------------------------------------------------------
        # STEP 4: Decide whether to trigger a safety alert and explain WHY
        # ------------------------------------------------------------------
        reasons = []
        if max_fixation_ms >= TUNNEL_VISION_FIXATION_MS:
            reasons.append("tunnel_vision")
        if saccade_rate_hz >= HIGH_LOAD_SACCADE_RATE_HZ:
            reasons.append("high_load_scanning")
        if pupil_z >= PUPIL_DILATION_ALERT_Z and not reasons:
            reasons.append("pupil_dilation")

        alert_triggered = bool(load_score >= COGNITIVE_LOAD_ALERT_THRESHOLD or len(reasons) > 0)
        alert_reason = ", ".join(reasons) if reasons else "normal"

        # Save all results for this 5-second window
        records.append(
            {
                "window_start_sec": round(window_start_sec, 2),
                "window_end_sec": round(window_end_sec, 2),
                "window_center_sec": round(window_center_sec, 2),
                "mean_pupil_mm": round(mean_pupil, 3),
                "pupil_z": round(pupil_z, 2),
                "saccade_rate_hz": round(saccade_rate_hz, 2),
                "max_fixation_ms": round(max_fixation_ms, 1),
                "load_score": round(load_score, 3),
                "alert_triggered": alert_triggered,
                "alert_reason": alert_reason,
            }
        )

    return pd.DataFrame(records)


if __name__ == "__main__":
    # Quick sanity check when running this file directly: `python -m src.cognitive_load`
    from src.detectors import detect_ivt
    from src.preprocessing import preprocess_eye_data
    from src.simulator import simulate_operator_session

    # Run the full pipeline up to cognitive load scoring
    raw_df = simulate_operator_session()
    clean_df = preprocess_eye_data(raw_df)
    clean_df["ivt_event"] = detect_ivt(clean_df)

    timeline = compute_cognitive_load_timeline(clean_df, event_col="ivt_event")
    print("Cognitive Load Timeline (sliding 5s windows):")
    print(
        timeline[
            ["window_center_sec", "pupil_z", "saccade_rate_hz", "max_fixation_ms", "load_score", "alert_reason"]
        ].to_string(index=False)
    )