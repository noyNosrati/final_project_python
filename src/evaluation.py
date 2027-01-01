"""
Evaluation Module ("The Grader")
================================
This file checks how well our eye-movement detectors (I-VT and I-DT) performed
compared to the Ground Truth (what we KNOW the eye actually did).

It calculates three standard metrics from Andersson et al. (2017):
1. Confusion Matrix: A scoreboard table showing where the detector was right
   and where it got confused (e.g., called a saccade a fixation).
2. Cohen's Kappa: A "fair" accuracy score from 0 to 1 that removes credit for
   lucky guesses (1.0 = perfect match, 0.0 = random guessing).
3. RMSD (Root Mean Square Deviation): Measures how steady or "shaky" the gaze
   is during detected fixations (smaller number = steadier/cleaner).
"""

from typing import Sequence
import numpy as np
import pandas as pd

from src.config import EVENT_BLINK, EVENT_FIXATION, EVENT_SACCADE


def compute_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: list[str] | None = None,
) -> pd.DataFrame:
    """
    Build a scoreboard table (Confusion Matrix) comparing True vs. Predicted events.

    How to read the output table:
    - Rows    = What ACTUALLY happened (True event).
    - Columns = What the algorithm GUESSED (Predicted event).
    - Numbers on the main diagonal (top-left to bottom-right) are CORRECT guesses.
    - Numbers off the diagonal are MISTAKES.
    """
    # Default list of the 3 event types we care about
    if labels is None:
        labels = [EVENT_FIXATION, EVENT_SACCADE, EVENT_BLINK]

    # Convert inputs to NumPy arrays so we can compare them quickly
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    # Create an empty 3x3 grid of zeros
    matrix = np.zeros((len(labels), len(labels)), dtype=int)

    # Fill each cell (row i, column j) by counting how many samples had:
    # True label == labels[i]  AND  Predicted label == labels[j]
    for i, true_lbl in enumerate(labels):
        for j, pred_lbl in enumerate(labels):
            matrix[i, j] = int(np.sum((y_true_arr == true_lbl) & (y_pred_arr == pred_lbl)))

    # Wrap the grid in a pandas DataFrame with clear row and column names
    return pd.DataFrame(matrix, index=labels, columns=labels)


def compute_cohens_kappa(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """
    Calculate Cohen's Kappa from scratch (no external ML library needed).

    Why not just use simple Accuracy (% correct)?
    Because the eye is in a 'fixation' ~83% of the time! A lazy algorithm that
    ALWAYS guesses 'fixation' would get 83% accuracy without doing any real work.
    Cohen's Kappa fixes this by subtracting the agreement you'd get by pure luck.

    Formula:
        kappa = (p_o - p_e) / (1 - p_e)
    - p_o = Observed agreement (simple % of samples where True == Predicted)
    - p_e = Expected agreement by pure chance
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    n = len(y_true_arr)
    if n == 0:
        raise ValueError("Cannot compute Cohen's Kappa on empty arrays.")

    # Step 1: Simple accuracy (fraction of samples where both match)
    p_o = float(np.mean(y_true_arr == y_pred_arr))

    # Step 2: Find all unique event names that appear in either array
    all_labels = np.union1d(y_true_arr, y_pred_arr)

    # Step 3: Calculate how often they would match by pure random chance
    # For each event type, multiply (% of time it's true) * (% of time it's predicted)
    p_e = 0.0
    for lbl in all_labels:
        p_true = float(np.mean(y_true_arr == lbl))
        p_pred = float(np.mean(y_pred_arr == lbl))
        p_e += p_true * p_pred

    # Safety check: avoid dividing by zero if 100% of samples are the exact same label
    if np.isclose(1.0 - p_e, 0.0):
        return 1.0 if np.isclose(p_o, 1.0) else 0.0

    # Step 4: Final Kappa score
    return (p_o - p_e) / (1.0 - p_e)


def compute_rmsd(x: np.ndarray, y: np.ndarray) -> float:
    """
    Calculate Root Mean Square Deviation (RMSD) of sample-to-sample eye movement.

    In plain English:
    How much does the gaze jump around from one millisecond to the next?
    - Take the distance moved between every pair of consecutive samples.
    - Square those distances, take the average, and take the square root.
    - Lower RMSD (in visual degrees) = steadier, less noisy fixation signal.
    """
    # Need at least 2 points to measure a step between them
    if len(x) < 2:
        return 0.0

    # Step-to-step changes in X and Y coordinates
    dx = np.diff(x)
    dy = np.diff(y)

    # Squared Euclidean distance for each step: (dx^2 + dy^2)
    squared_distances = dx**2 + dy**2

    # Root of the Mean of Squared Distances
    return float(np.sqrt(np.mean(squared_distances)))


def evaluate_detector(
    df: pd.DataFrame,
    pred_col: str,
    true_col: str = "true_event",
) -> dict[str, object]:
    """
    Run the full evaluation report for one detector (e.g., 'ivt_event' or 'idt_event').

    Returns a dictionary with:
    - accuracy:          Overall % of correct samples (0.0 to 1.0)
    - cohens_kappa:      Chance-corrected agreement score (0.0 to 1.0)
    - fixation_rmsd_deg: Spatial jitter during samples the detector called 'fixation'
    - confusion_matrix:  Full breakdown table of right vs. wrong classifications
    """
    # Make sure both columns exist in the table
    if pred_col not in df.columns or true_col not in df.columns:
        raise ValueError(f"Columns '{pred_col}' and '{true_col}' must exist in DataFrame.")

    y_true = df[true_col].to_numpy()
    y_pred = df[pred_col].to_numpy()

    # Compute the main classification metrics
    accuracy = float(np.mean(y_true == y_pred))
    kappa = compute_cohens_kappa(y_true, y_pred)
    cm = compute_confusion_matrix(y_true, y_pred)

    # Compute RMSD ONLY on samples that the detector labeled as 'fixation'
    # (We don't include saccades here because saccades are supposed to move fast!)
    fix_mask = y_pred == EVENT_FIXATION
    if np.sum(fix_mask) >= 2 and {"x_clean", "y_clean"}.issubset(df.columns):
        rmsd = compute_rmsd(
            df.loc[fix_mask, "x_clean"].to_numpy(dtype=float),
            df.loc[fix_mask, "y_clean"].to_numpy(dtype=float),
        )
    else:
        rmsd = 0.0

    return {
        "accuracy": round(accuracy, 4),
        "cohens_kappa": round(kappa, 4),
        "fixation_rmsd_deg": round(rmsd, 4),
        "confusion_matrix": cm,
    }


if __name__ == "__main__":
    # Quick sanity check when running this file directly: `python -m src.evaluation`
    from src.detectors import detect_idt, detect_ivt
    from src.preprocessing import preprocess_eye_data
    from src.simulator import simulate_operator_session

    # 1. Generate data -> 2. Clean it -> 3. Run both detectors
    raw_df = simulate_operator_session()
    clean_df = preprocess_eye_data(raw_df)
    clean_df["ivt_event"] = detect_ivt(clean_df)
    clean_df["idt_event"] = detect_idt(clean_df)

    # 4. Print a side-by-side report card for I-VT and I-DT
    for name, col in [("I-VT", "ivt_event"), ("I-DT", "idt_event")]:
        res = evaluate_detector(clean_df, pred_col=col)
        print(f"\n=== {name} Evaluation ===")
        print(f"Accuracy:          {res['accuracy'] * 100:.2f}%")
        print(f"Cohen's Kappa:     {res['cohens_kappa']:.4f}")
        print(f"Fixation RMSD:     {res['fixation_rmsd_deg']:.4f} deg")
        print("Confusion Matrix (rows=True, cols=Pred):")
        print(res["confusion_matrix"])