"""
Animated Operator Gaze, Eye & Alert Monitor (`gaze_replay.gif`)
===============================================================
Creates a side-by-side animated GIF replaying the 30-second operator session:
- Left Panel (Gaze Monitor): Moving gaze dot with trail, flashing GREEN/RED
  status light, and warning banner when Cognitive Load triggers an alert.
- Right Panel (Live Eye): Animated eye whose iris tracks gaze (x, y),
  pupil dilates/contracts with `pupil_clean`, and eyelid closes on `is_blink`.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Ellipse


def _get_timeline_time_col(timeline_df: pd.DataFrame) -> str:
    """Finds the time column in timeline_df safely."""
    for col in ["window_center_sec", "time_sec", "window_end_sec", "window_start_sec"]:
        if col in timeline_df.columns:
            return col
    raise ValueError("Could not find a time column in timeline_df.")


def create_gaze_replay_gif(
    clean_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    output_path: str = "outputs/gaze_replay.gif",
    fps: int = 10,
    sampling_rate_hz: int = 500,
) -> Path:
    """
    Generates and saves a side-by-side GIF animation of the operator's gaze,
    live animated eye, and real-time alert status.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Downsample from 500 Hz to `fps` (e.g., every 50th sample -> 300 frames)
    step = max(1, sampling_rate_hz // fps)
    frames_df = clean_df.iloc[::step].reset_index(drop=True)
    times_sec = frames_df["time_ms"].to_numpy() / 1000.0
    x_vals = frames_df["x_clean"].to_numpy()
    y_vals = frames_df["y_clean"].to_numpy()
    pupil_vals = frames_df["pupil_clean"].to_numpy()

    # Check if any sample inside each frame's bin was a blink so short blinks aren't missed
    if "is_blink" in clean_df.columns:
        raw_blinks = clean_df["is_blink"].to_numpy(dtype=bool)
        blink_vals = np.array(
            [raw_blinks[i * step : (i + 1) * step].any() for i in range(len(frames_df))],
            dtype=bool,
        )
    else:
        blink_vals = np.zeros(len(frames_df), dtype=bool)

    # 2. Prepare timeline lookup for alerts & load scores
    t_col = _get_timeline_time_col(timeline_df)
    tl_times = timeline_df[t_col].to_numpy()
    tl_scores = timeline_df["load_score"].to_numpy()
    tl_alerts = timeline_df["alert_triggered"].to_numpy()
    tl_reasons = timeline_df["alert_reason"].astype(str).to_numpy()

    # 3. Set up the dark side-by-side "Operator Monitor" figure
    fig, (ax_gaze, ax_eye) = plt.subplots(
        1, 2, figsize=(11.0, 5.2), dpi=100, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.patch.set_facecolor("#12151c")

    # --- LEFT PANEL: Gaze Monitor ---
    ax_gaze.set_facecolor("#1b202b")
    ax_gaze.set_xlim(-17, 17)
    ax_gaze.set_ylim(-17, 17)
    ax_gaze.set_xlabel("Horizontal Gaze X (deg)", color="white")
    ax_gaze.set_ylabel("Vertical Gaze Y (deg)", color="white")
    ax_gaze.tick_params(colors="lightgray")
    ax_gaze.grid(True, color="#2e3646", linestyle="--", alpha=0.6)
    ax_gaze.axhline(0, color="#3e485c", linewidth=0.8)
    ax_gaze.axvline(0, color="#3e485c", linewidth=0.8)

    (trail_line,) = ax_gaze.plot([], [], color="#4cc9f0", linewidth=2, alpha=0.65)
    gaze_dot = ax_gaze.scatter([], [], s=120, color="#4cc9f0", edgecolors="white", linewidth=1.5, zorder=5)
    status_light = ax_gaze.scatter([-14.8], [14.8], s=260, color="#2ecc71", edgecolors="white", linewidth=1.5, zorder=6)
    status_text = ax_gaze.text(
        -13.0, 14.8, "STATUS: NORMAL", color="#2ecc71",
        fontsize=10.5, fontweight="bold", va="center", ha="left", zorder=6
    )
    telemetry_text = ax_gaze.text(
        15.8, -15.5, "", color="lightgray",
        fontsize=9.5, va="bottom", ha="right", family="monospace"
    )
    ax_gaze.set_title("Operator Gaze & Alert Monitor", color="white", fontsize=12.5, fontweight="bold", pad=10)

    # --- RIGHT PANEL: Live Animated Eye ---
    ax_eye.set_facecolor("#12151c")
    ax_eye.set_xlim(-2.3, 2.3)
    ax_eye.set_ylim(-2.3, 2.3)
    ax_eye.set_aspect("equal")
    ax_eye.axis("off")
    ax_eye.set_title("Live Eye & Pupil Response", color="white", fontsize=12.5, fontweight="bold", pad=10)

    sclera = Ellipse((0, 0), width=3.8, height=2.2, facecolor="#f4f6f8", edgecolor="#4a5568", linewidth=2.5, zorder=1)
    iris = Circle((0, 0), radius=0.68, facecolor="#3b82f6", edgecolor="#1e3a8a", linewidth=1.5, zorder=2)
    pupil_patch = Circle((0, 0), radius=0.28, facecolor="#0b0f19", zorder=3)
    glint = Circle((0.18, 0.18), radius=0.09, facecolor="white", alpha=0.85, zorder=4)
    eyelid = Ellipse((0, 0), width=3.9, height=2.3, facecolor="#1b202b", edgecolor="#4a5568", linewidth=2.5, zorder=5, visible=False)
    (blink_line,) = ax_eye.plot([-1.75, 1.75], [0, 0], color="#94a3b8", linewidth=2.5, zorder=6, visible=False)

    for patch in (sclera, iris, pupil_patch, glint, eyelid):
        ax_eye.add_patch(patch)

    eye_status_text = ax_eye.text(
        0, -1.65, "", color="lightgray", fontsize=10.5, ha="center", va="center", family="monospace"
    )

    plt.tight_layout()
    trail_len = 10

    def update(frame_idx: int):
        t = times_sec[frame_idx]
        x = x_vals[frame_idx]
        y = y_vals[frame_idx]
        pupil = pupil_vals[frame_idx]
        is_blink = bool(blink_vals[frame_idx])

        # Update gaze trail & dot
        start = max(0, frame_idx - trail_len)
        trail_line.set_data(x_vals[start : frame_idx + 1], y_vals[start : frame_idx + 1])
        gaze_dot.set_offsets([[x, y]])
        dot_size = np.clip((pupil - 3.0) * 260, 80, 420)
        gaze_dot.set_sizes([dot_size])

        # Update live eye (iris position, pupil dilation, blink eyelid)
        dx = float(np.clip(x / 15.0, -1.0, 1.0) * 0.72)
        dy = float(np.clip(y / 15.0, -1.0, 1.0) * 0.35)
        iris.center = (dx, dy)
        pupil_patch.center = (dx, dy)
        glint.center = (dx + 0.16, dy + 0.16)

        p_radius = float(np.clip(0.20 + (pupil - 3.3) * 0.38, 0.18, 0.54))
        pupil_patch.set_radius(p_radius)

        eyelid.set_visible(is_blink)
        blink_line.set_visible(is_blink)

        # Find closest cognitive-load window
        nearest_idx = int(np.argmin(np.abs(tl_times - t)))
        in_window_range = abs(tl_times[nearest_idx] - t) <= 3.0
        is_alert = bool(tl_alerts[nearest_idx]) if in_window_range else False
        score = float(tl_scores[nearest_idx]) if in_window_range else 0.0
        reason = tl_reasons[nearest_idx] if in_window_range else ""

        # Update colors, border, and alert light
        if is_alert:
            light_color = "#ff2e2e" if (frame_idx % 4 < 2) else "#ff7b7b"
            status_light.set_facecolor(light_color)
            gaze_dot.set_facecolor("#ff4d4d")
            trail_line.set_color("#ff4d4d")
            ax_gaze.set_facecolor("#2b1619")
            sclera.set_edgecolor("#ff2e2e")
            for spine in ax_gaze.spines.values():
                spine.set_edgecolor("#ff2e2e")
                spine.set_linewidth(3.0)

            label = "ALERT: TUNNEL VISION" if "tunnel_vision" in reason else "ALERT: HIGH LOAD SCANNING"
            status_text.set_text(f"⚠ {label}")
            status_text.set_color("#ff4d4d")
        else:
            status_light.set_facecolor("#2ecc71")
            gaze_dot.set_facecolor("#4cc9f0")
            trail_line.set_color("#4cc9f0")
            ax_gaze.set_facecolor("#1b202b")
            sclera.set_edgecolor("#4a5568")
            for spine in ax_gaze.spines.values():
                spine.set_edgecolor("#4a5568")
                spine.set_linewidth(1.2)

            status_text.set_text("STATUS: NORMAL")
            status_text.set_color("#2ecc71")

        telemetry_text.set_text(f"Time: {t:4.1f}s | Load: {score:.2f}")
        if is_blink:
            eye_status_text.set_text("BLINK DETECTED")
            eye_status_text.set_color("#facc15")
        else:
            eye_status_text.set_text(f"Pupil: {pupil:.2f} mm")
            eye_status_text.set_color("#ff7b7b" if is_alert else "lightgray")

        return (
            trail_line, gaze_dot, status_light, status_text, telemetry_text,
            iris, pupil_patch, glint, eyelid, blink_line, eye_status_text,
        )

    anim = FuncAnimation(fig, update, frames=len(frames_df), interval=1000 / fps, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path