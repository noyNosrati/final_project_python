"""
Unit Tests for `src/detectors.py` (I-VT and I-DT)
=================================================
These tests verify that both Andersson et al. (2017) algorithms behave as expected
on simple, controlled test cases:
1. A completely still eye -> classified as 100% 'fixation'.
2. A large, fast jump across the screen -> detects 'saccade' samples.
3. Blink samples -> always labeled as 'blink' by both detectors.
"""

import numpy as np
import pandas as pd

from src.config import EVENT_BLINK, EVENT_FIXATION, EVENT_SACCADE
from src.detectors import detect_idt, detect_ivt
from src.preprocessing import preprocess_eye_data


def test_still_eye_is_classified_as_fixation():
    """If the eye never moves (constant X=0, Y=0), both I-VT and I-DT should label everything 'fixation'."""
    n = 100  # 200 ms at 500 Hz
    df = pd.DataFrame(
        {
            "time_ms": np.arange(n) * 2.0,
            "x_deg": np.zeros(n),
            "y_deg": np.zeros(n),
            "pupil_mm": np.full(n, 3.5),
        }
    )
    clean_df = preprocess_eye_data(df, apply_smoothing=False)

    ivt_labels = detect_ivt(clean_df)
    idt_labels = detect_idt(clean_df)

    assert np.all(ivt_labels == EVENT_FIXATION)
    assert np.all(idt_labels == EVENT_FIXATION)


def test_fast_jump_is_detected_as_saccade():
    """
    Simulate: 50 samples still at X=0 -> 20 samples jumping fast to X=10 deg -> 50 samples still at X=10.
    Both I-VT and I-DT should detect at least some 'saccade' samples in the middle
    and 'fixation' samples on both sides.
    """
    x = np.concatenate([np.zeros(50), np.linspace(0.0, 10.0, 20), np.full(50, 10.0)])
    n = len(x)
    df = pd.DataFrame(
        {
            "time_ms": np.arange(n) * 2.0,
            "x_deg": x,
            "y_deg": np.zeros(n),
            "pupil_mm": np.full(n, 3.5),
        }
    )
    clean_df = preprocess_eye_data(df, apply_smoothing=False)

    ivt_labels = detect_ivt(clean_df)
    idt_labels = detect_idt(clean_df)

    assert EVENT_SACCADE in ivt_labels
    assert EVENT_FIXATION in ivt_labels
    assert EVENT_SACCADE in idt_labels
    assert EVENT_FIXATION in idt_labels


def test_blinks_are_preserved_by_both_detectors():
    """Any sample flagged as `is_blink` must be labeled 'blink' by both I-VT and I-DT."""
    n = 100
    df = pd.DataFrame(
        {
            "time_ms": np.arange(n) * 2.0,
            "x_deg": np.zeros(n),
            "y_deg": np.zeros(n),
            "pupil_mm": np.full(n, 3.5),
        }
    )
    df.loc[40:49, "pupil_mm"] = 0.0  # 10 blink samples
    clean_df = preprocess_eye_data(df, apply_smoothing=False)

    ivt_labels = detect_ivt(clean_df)
    idt_labels = detect_idt(clean_df)

    assert np.all(ivt_labels[40:50] == EVENT_BLINK)
    assert np.all(idt_labels[40:50] == EVENT_BLINK)