"""
Visualization Module ("The Chart Maker")
========================================
This file turns our numbers and tables into clean, easy-to-read graphs
and saves them as PNG images inside the `outputs/` folder.

It creates two main figures:
1. `cognitive_load_dashboard.png`: A 3-panel timeline showing:
   - Panel 1: Horizontal gaze position (X) over time (shows fixations vs. saccades).
   - Panel 2: Cleaned pupil diameter over time (shows pupil dilation under load).
   - Panel 3: Cognitive load score (0 to 1) with a red alert threshold line.
2. `detector_comparison.png`: A side-by-side bar chart comparing I-VT vs. I-DT
   on Accuracy and Cohen's Kappa.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import COGNITIVE_LOAD_ALERT_THRESHOLD


def plot_cognitive_load_dashboard(
    clean_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    output_path: str | Path = "outputs/cognitive_load_dashboard.png",
) -> Path:
    """
    Create and save a 3-panel dashboard of the operator's 30-second session.
    """
    # Make sure the `outputs/` folder exists before saving
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert time from milliseconds to seconds so the X-axis is easy to read (0s to 30s)
    time_sec = clean_df["time_ms"] / 1000.0

    # Create a figure with 3 stacked subplots that share the exact same X-axis (time)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.suptitle("Operator Eye-Tracking & Cognitive Load Monitoring Dashboard", fontsize=14, fontweight="bold")

    # ------------------------------------------------------------------
    # PANEL 1: Horizontal Gaze Position (X in visual degrees)
    # ------------------------------------------------------------------
    # Flat horizontal steps = Fixations (eye is still)
    # Sharp vertical jumps  = Saccades (eye jumped to a new target)
    axes[0].plot(time_sec, clean_df["x_clean"], color="#1f77b4", linewidth=1.0, label="Cleaned Gaze X")
    axes[0].set_ylabel("Gaze X (deg)")
    axes[0].set_title("1. Horizontal Gaze Signal (Flat = Fixation, Jumps = Saccades)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    # ------------------------------------------------------------------
    # PANEL 2: Pupil Diameter (mm)
    # ------------------------------------------------------------------
    # Shows how the pupil dilates (grows larger) when cognitive load increases
    axes[1].plot(time_sec, clean_df["pupil_clean"], color="#2ca02c", linewidth=1.2, label="Pupil Diameter")
    axes[1].set_ylabel("Pupil (mm)")
    axes[1].set_title("2. Pupil Diameter (Task-Evoked Dilation)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    # ------------------------------------------------------------------
    # PANEL 3: Cognitive Load Score & Safety Alerts
    # ------------------------------------------------------------------
    # Plot the 0.0 -> 1.0 composite load score for each sliding 5-second window
    axes[2].plot(
        timeline_df["window_center_sec"],
        timeline_df["load_score"],
        color="#d62728",
        marker="o",
        linewidth=2.0,
        label="Cognitive Load Score",
    )

    # Draw a horizontal dashed line showing where safety alerts turn ON (0.7)
    axes[2].axhline(
        COGNITIVE_LOAD_ALERT_THRESHOLD,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"Alert Threshold ({COGNITIVE_LOAD_ALERT_THRESHOLD})",
    )

    # Shade the danger zone above the threshold in light red
    axes[2].axhspan(COGNITIVE_LOAD_ALERT_THRESHOLD, 1.05, color="#d62728", alpha=0.12)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Load Score (0–1)")
    axes[2].set_title("3. Composite Cognitive Load Score & Alert Zone")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="lower right")

    # Add light vertical dashed lines at 10s and 20s to mark the 3 simulated phases
    for ax in axes:
        ax.axvline(10.0, color="gray", linestyle=":", alpha=0.7)
        ax.axvline(20.0, color="gray", linestyle=":", alpha=0.7)

    # Label the three phases at the top of Panel 1
    axes[0].text(5.0, axes[0].get_ylim()[1] * 0.85, "Routine", ha="center", fontweight="bold", color="dimgray")
    axes[0].text(15.0, axes[0].get_ylim()[1] * 0.85, "High Load Scanning", ha="center", fontweight="bold", color="darkorange")
    axes[0].text(25.0, axes[0].get_ylim()[1] * 0.85, "Tunnel Vision", ha="center", fontweight="bold", color="darkred")

    # Adjust spacing so titles and labels don't overlap, save to disk, and close
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_detector_comparison(
    ivt_eval: dict[str, object],
    idt_eval: dict[str, object],
    output_path: str | Path = "outputs/detector_comparison.png",
) -> Path:
    """
    Create and save a side-by-side bar chart comparing I-VT vs. I-DT
    on Accuracy and Cohen's Kappa.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = ["Accuracy", "Cohen's Kappa"]
    ivt_scores = [float(ivt_eval["accuracy"]), float(ivt_eval["cohens_kappa"])]
    idt_scores = [float(idt_eval["accuracy"]), float(idt_eval["cohens_kappa"])]

    x = np.arange(len(metrics))  # Positions for the groups on the X-axis
    width = 0.35                 # Width of each bar

    fig, ax = plt.subplots(figsize=(7, 5))
    bars_ivt = ax.bar(x - width / 2, ivt_scores, width, label="I-VT (Velocity)", color="#1f77b4")
    bars_idt = ax.bar(x + width / 2, idt_scores, width, label="I-DT (Dispersion)", color="#ff7f0e")

    # Write the exact score number on top of each bar so it's easy to read
    for bars in (bars_ivt, bars_idt):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("Event Detector Performance: I-VT vs. I-DT")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0.0, 1.12)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path