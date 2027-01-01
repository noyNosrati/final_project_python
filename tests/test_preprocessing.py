"""
Unit Tests for `src/preprocessing.py`
=====================================
These automated tests verify that our data-cleaning module:
1. Rejects bad inputs (empty table, missing columns, backwards time) with clear errors.
2. Correctly flags blinks (NaN gaze or very small pupil).
3. Fills blink gaps so the cleaned signals have zero NaN values left.
4. Computes angular velocity (speed) without crashing.
"""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import preprocess_eye_data, validate_eye_data


def _make_sample_df(n: int = 50) -> pd.DataFrame:
    """Helper function that builds a tiny, valid eye-tracking table for testing."""
    return pd.DataFrame(
        {
            "time_ms": np.arange(n) * 2.0,          # 500 Hz -> 2 ms per sample
            "x_deg": np.zeros(n, dtype=float),      # Looking steadily at X = 0
            "y_deg": np.zeros(n, dtype=float),      # Looking steadily at Y = 0
            "pupil_mm": np.full(n, 3.5, dtype=float),
        }
    )


def test_validate_rejects_empty_dataframe():
    """An empty table should raise a ValueError instead of crashing mysteriously."""
    empty_df = pd.DataFrame()
    with pytest.raises(ValueError, match="empty"):
        validate_eye_data(empty_df)


def test_validate_rejects_missing_columns():
    """If a required column (like 'pupil_mm') is missing, raise a ValueError."""
    bad_df = pd.DataFrame({"time_ms": [0, 2], "x_deg": [0.0, 0.0], "y_deg": [0.0, 0.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_eye_data(bad_df)


def test_validate_rejects_non_monotonic_time():
    """Time must always move forward; going backwards should raise a ValueError."""
    df = _make_sample_df(10)
    df.loc[5, "time_ms"] = 1.0  # Jump backwards in time
    with pytest.raises(ValueError, match="monotonically increasing"):
        validate_eye_data(df)


def test_preprocess_detects_and_interpolates_blink():
    """
    Inject a fake blink in the middle of the table and verify:
    1. `is_blink` is True for those exact samples.
    2. `x_clean`, `y_clean`, and `pupil_clean` have NO NaN values left after interpolation.
    3. Velocity during the blink is forced to 0.0.
    """
    df = _make_sample_df(50)
    # Inject a 5-sample blink at indices 20..24
    df.loc[20:24, ["x_deg", "y_deg"]] = np.nan
    df.loc[20:24, "pupil_mm"] = 0.0

    clean_df = preprocess_eye_data(df, apply_smoothing=True)

    # Check that exactly 5 samples were flagged as blinks
    assert int(clean_df["is_blink"].sum()) == 5
    # Check that interpolation filled all NaN gaps
    assert not clean_df["x_clean"].isna().any()
    assert not clean_df["y_clean"].isna().any()
    assert not clean_df["pupil_clean"].isna().any()
    # Check that velocity during the blink is 0.0
    assert (clean_df.loc[20:24, "velocity_deg_s"] == 0.0).all()