"""
Unit Tests for `src/cognitive_load.py`
======================================
These tests verify that our Cognitive Load & Alert System:
1. Correctly measures the duration of consecutive events (e.g., fixations).
2. Stays calm (no alerts) during a pure 'routine' session.
3. Triggers alerts when the operator enters 'high_load_scanning' or 'tunnel_vision'.
"""

import numpy as np

from src.cognitive_load import compute_cognitive_load_timeline, extract_event_durations_ms
from src.config import EVENT_FIXATION, EVENT_SACCADE
from src.detectors import detect_ivt
from src.preprocessing import preprocess_eye_data
from src.simulator import simulate_operator_session


def test_extract_event_durations_ms():
    """
    At 500 Hz, each sample is 2 ms.
    A streak of 3 fixations = 6 ms, followed by a saccade, followed by 2 fixations = 4 ms.
    """
    labels = np.array(
        [EVENT_FIXATION, EVENT_FIXATION, EVENT_FIXATION, EVENT_SACCADE, EVENT_FIXATION, EVENT_FIXATION]
    )
    durations = extract_event_durations_ms(labels, target_event=EVENT_FIXATION, sampling_rate_hz=500)
    assert durations == [6.0, 4.0]


def test_routine_session_triggers_no_alerts():
    """A calm 15-second 'routine' session should not trigger cognitive load alerts."""
    raw_df = simulate_operator_session(segment_plan=[("routine", 15.0)], blink_rate_per_min=0.0, seed=42)
    clean_df = preprocess_eye_data(raw_df)
    clean_df["ivt_event"] = detect_ivt(clean_df)

    timeline = compute_cognitive_load_timeline(clean_df, event_col="ivt_event", baseline_duration_sec=5.0)
    assert not timeline["alert_triggered"].any()


def test_high_load_and_tunnel_vision_trigger_alerts():
    """A full 30s session (routine -> high_load -> tunnel_vision) must trigger both alert types."""
    raw_df = simulate_operator_session(seed=42)
    clean_df = preprocess_eye_data(raw_df)
    clean_df["ivt_event"] = detect_ivt(clean_df)

    timeline = compute_cognitive_load_timeline(clean_df, event_col="ivt_event")
    reasons_text = " ".join(timeline["alert_reason"].tolist())

    assert "high_load_scanning" in reasons_text
    assert "tunnel_vision" in reasons_text