"""
Synthetic eye-tracking data generator for simulating an operator's session
under three cognitive states:

1. routine (Calm Routine):
   Normal fixations (~250–400 ms), moderate saccades, and baseline pupil diameter.
2. high_load_scanning (Cognitive Overload / Frantic Scanning):
   Very short fixations (~100–160 ms), rapid and frequent shifts between targets,
   and pupil dilation.
3. tunnel_vision (Tunnel Vision / Fixation Lock):
   Prolonged fixation ("getting stuck") on a single point for an abnormally long
   duration (~1500–2500 ms), accompanied by pupil dilation.

Includes controlled Gaussian gaze noise and eye blinks for realistic testing.
Note on parameter sources:
- Sampling rate (500 Hz) matches Andersson et al. (2017).
- Saccade duration follows the classic "main sequence" approximation.
- Pupil baseline (~3.5 mm) and task-evoked dilation (+0.35 to +0.45 mm) reflect
  typical indoor physiological ranges (e.g., Kahneman & Beatty, 1966; Beatty, 1982).
"""

from typing import Optional
import numpy as np
import pandas as pd

from src.config import (
    BASELINE_PUPIL_MM,
    DEFAULT_RANDOM_SEED,
    EVENT_BLINK,
    EVENT_FIXATION,
    EVENT_SACCADE,
    GAZE_NOISE_STD_DEG,
    PUPIL_NOISE_STD_MM,
    SAMPLING_RATE_HZ,
    SCREEN_X_RANGE,
    SCREEN_Y_RANGE,
)


def _generate_saccade_trajectory(
    start_pos: tuple[float, float],
    end_pos: tuple[float, float],
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a smooth trajectory for a saccade between two screen points.

    Real human saccades do not move at a constant speed: they accelerate rapidly,
    reach peak velocity in the middle, and decelerate as they land on the target.
    The cubic polynomial (3t^2 - 2t^3) creates this realistic bell-shaped velocity profile.
    """
    # Normalized time vector from 0.0 (start of saccade) to 1.0 (end of saccade)
    t = np.linspace(0.0, 1.0, n_samples)

    # Smooth S-curve (Hermite interpolation) going from 0 to 1
    profile = 3 * t**2 - 2 * t**3

    # Interpolate X and Y coordinates along the S-curve
    x = start_pos[0] + (end_pos[0] - start_pos[0]) * profile
    y = start_pos[1] + (end_pos[1] - start_pos[1]) * profile
    return x, y


def _simulate_segment(
    state: str,
    duration_sec: float,
    start_pos: tuple[float, float],
    rng: np.random.Generator,
    sampling_rate_hz: int,
) -> tuple[list[float], list[float], list[float], list[str], list[str], tuple[float, float]]:
    """
    Simulate a single continuous segment of one cognitive state by alternating
    between Fixations and Saccades until the target duration is reached.
    """
    # Convert segment duration from seconds to total number of samples (e.g., 10s * 500Hz = 5000)
    target_samples = int(duration_sec * sampling_rate_hz)

    # Lists to accumulate sample-by-sample values for this segment
    x_vals, y_vals, pupil_vals, events, states = [], [], [], [], []
    current_pos = start_pos

    # Define behavioral (fixation duration) and physiological (pupil size) parameters per state
    if state == "routine":
        fix_dur_range_ms = (250, 400)            # Calm Routine: normal fixation length
        pupil_mean = BASELINE_PUPIL_MM           # Baseline pupil diameter (~3.50 mm)
    elif state == "high_load_scanning":
        fix_dur_range_ms = (100, 160)            # Cognitive Overload: very short fixations
        pupil_mean = BASELINE_PUPIL_MM + 0.45    # Task-evoked pupil dilation (~3.95 mm)
    elif state == "tunnel_vision":
        fix_dur_range_ms = (1500, 2500)          # Tunnel Vision: abnormally long fixation lock
        pupil_mean = BASELINE_PUPIL_MM + 0.35    # Elevated pupil dilation (~3.85 mm)
    else:
        raise ValueError(f"Unknown cognitive state: '{state}'")

    # Keep generating Fixation -> Saccade pairs until we fill the entire segment duration
    while len(x_vals) < target_samples:
        # ------------------------------------------------------------------
        # STEP 1: Generate a Fixation at the current gaze position
        # ------------------------------------------------------------------
        # Draw a random fixation duration (in ms) from the state's range
        fix_ms = rng.uniform(*fix_dur_range_ms)
        n_fix = max(1, int((fix_ms / 1000.0) * sampling_rate_hz))
        # Trim the last fixation so we don't exceed target_samples
        n_fix = min(n_fix, target_samples - len(x_vals))

        # During a fixation, the eye stays near current_pos with small measurement noise/jitter
        fix_x = np.full(n_fix, current_pos[0]) + rng.normal(0, GAZE_NOISE_STD_DEG, n_fix)
        fix_y = np.full(n_fix, current_pos[1]) + rng.normal(0, GAZE_NOISE_STD_DEG, n_fix)
        fix_pupil = rng.normal(pupil_mean, PUPIL_NOISE_STD_MM, n_fix)

        # Append fixation samples and their Ground Truth labels
        x_vals.extend(fix_x)
        y_vals.extend(fix_y)
        pupil_vals.extend(fix_pupil)
        events.extend([EVENT_FIXATION] * n_fix)
        states.extend([state] * n_fix)

        # Stop if we already reached the target number of samples
        if len(x_vals) >= target_samples:
            break

        # ------------------------------------------------------------------
        # STEP 2: Generate a Saccade to a new random target on the screen
        # ------------------------------------------------------------------
        # Pick a new target that is at least 3 visual degrees away from current_pos
        # so it represents a clear, detectable saccade (not a microsaccade)
        while True:
            next_x = rng.uniform(*SCREEN_X_RANGE)
            next_y = rng.uniform(*SCREEN_Y_RANGE)
            amp = np.hypot(next_x - current_pos[0], next_y - current_pos[1])
            if amp >= 3.0:
                break

        # Main-sequence relationship: larger saccades take slightly longer
        # Approximation: duration (ms) = 20 ms + 2.2 ms per degree of amplitude
        sacc_ms = 20.0 + 2.2 * amp
        n_sacc = max(3, int((sacc_ms / 1000.0) * sampling_rate_hz))
        n_sacc = min(n_sacc, target_samples - len(x_vals))

        # Build the smooth saccade path and add realistic sensor noise
        sacc_x, sacc_y = _generate_saccade_trajectory(current_pos, (next_x, next_y), n_sacc)
        sacc_x += rng.normal(0, GAZE_NOISE_STD_DEG, n_sacc)
        sacc_y += rng.normal(0, GAZE_NOISE_STD_DEG, n_sacc)
        sacc_pupil = rng.normal(pupil_mean, PUPIL_NOISE_STD_MM, n_sacc)

        # Append saccade samples and their Ground Truth labels
        x_vals.extend(sacc_x)
        y_vals.extend(sacc_y)
        pupil_vals.extend(sacc_pupil)
        events.extend([EVENT_SACCADE] * n_sacc)
        states.extend([state] * n_sacc)

        # Update current gaze position to the new landing target for the next fixation
        current_pos = (next_x, next_y)

    return x_vals, y_vals, pupil_vals, events, states, current_pos


def simulate_operator_session(
    segment_plan: Optional[list[tuple[str, float]]] = None,
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
    blink_rate_per_min: float = 12.0,
    seed: int = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    """
    Simulate a complete eye-tracking session across multiple cognitive states.

    Parameters
    ----------
    segment_plan : list of (state_name, duration_sec), optional
        Sequence of cognitive states and their durations. Defaults to a 30s session:
        10s routine -> 10s high_load_scanning -> 10s tunnel_vision.
    sampling_rate_hz : int
        Sampling frequency in Hz (default 500 Hz, matching Andersson et al., 2017).
    blink_rate_per_min : float
        Average number of eye blinks per minute to inject (normal human rate ~12–15/min).
    seed : int
        Random seed so results are reproducible across runs.

    Returns
    -------
    pd.DataFrame
        Columns: ['time_ms', 'x_deg', 'y_deg', 'pupil_mm', 'true_event', 'true_state']
    """
    # Default 30-second scenario covering all three states equally
    if segment_plan is None:
        segment_plan = [
            ("routine", 10.0),
            ("high_load_scanning", 10.0),
            ("tunnel_vision", 10.0),
        ]

    # Initialize reproducible random number generator
    rng = np.random.default_rng(seed)

    all_x, all_y, all_pupil, all_events, all_states = [], [], [], [], []
    current_pos = (0.0, 0.0)  # Start looking at the center of the screen

    # Simulate each state segment sequentially, keeping gaze position continuous
    for state, duration_sec in segment_plan:
        x_seg, y_seg, p_seg, ev_seg, st_seg, current_pos = _simulate_segment(
            state=state,
            duration_sec=duration_sec,
            start_pos=current_pos,
            rng=rng,
            sampling_rate_hz=sampling_rate_hz,
        )
        all_x.extend(x_seg)
        all_y.extend(y_seg)
        all_pupil.extend(p_seg)
        all_events.extend(ev_seg)
        all_states.extend(st_seg)

    # Create timestamp column in milliseconds (at 500 Hz, each step is 2.0 ms)
    n_total = len(all_x)
    time_ms = np.arange(n_total) * (1000.0 / sampling_rate_hz)

    # Assemble everything into a structured pandas DataFrame
    df = pd.DataFrame(
        {
            "time_ms": time_ms,
            "x_deg": np.array(all_x, dtype=float),
            "y_deg": np.array(all_y, dtype=float),
            "pupil_mm": np.array(all_pupil, dtype=float),
            "true_event": all_events,
            "true_state": all_states,
        }
    )

    # ------------------------------------------------------------------
    # STEP 3: Inject realistic eye blinks (signal loss)
    # ------------------------------------------------------------------
    # When an eye blinks, the eye tracker loses the pupil:
    # gaze coordinates become NaN and pupil diameter drops to 0.0 mm.
    total_duration_min = (n_total / sampling_rate_hz) / 60.0
    n_blinks = int(round(blink_rate_per_min * total_duration_min))

    if n_blinks > 0:
        margin = int(0.5 * sampling_rate_hz)  # Avoid placing blinks in the first/last 0.5s
        blink_starts = rng.integers(margin, max(margin + 1, n_total - margin), size=n_blinks)
        for start_idx in blink_starts:
            # Typical human blink lasts ~120–220 ms
            blink_dur_ms = rng.uniform(120.0, 220.0)
            n_blink = int((blink_dur_ms / 1000.0) * sampling_rate_hz)
            end_idx = min(n_total, start_idx + n_blink)

            df.loc[start_idx:end_idx, "x_deg"] = np.nan
            df.loc[start_idx:end_idx, "y_deg"] = np.nan
            df.loc[start_idx:end_idx, "pupil_mm"] = 0.0
            df.loc[start_idx:end_idx, "true_event"] = EVENT_BLINK

    return df


if __name__ == "__main__":
    # Quick sanity check when running this file directly: `python -m src.simulator`
    sim_df = simulate_operator_session()
    print(f"Simulated {len(sim_df)} samples ({sim_df['time_ms'].iloc[-1] / 1000:.1f}s)")
    print("\nEvent counts (Ground Truth):")
    print(sim_df["true_event"].value_counts())
    print("\nMean pupil diameter by state (excluding blinks):")
    valid = sim_df[sim_df["true_event"] != EVENT_BLINK]
    print(valid.groupby("true_state")["pupil_mm"].mean().round(2))