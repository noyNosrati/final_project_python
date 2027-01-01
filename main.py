"""
Main Entry Point for the Eye-Tracking Cognitive Load Monitoring Pipeline
========================================================================
Run this file from the terminal using:
    python main.py

It runs the entire project end-to-end in 6 clear steps:
1. Simulate a 30-second operator eye-tracking session (3 cognitive states).
2. Preprocess the raw signal (detect blinks, interpolate gaps, smooth noise, compute velocity).
3. Run both Andersson et al. (2017) event detectors: I-VT and I-DT.
4. Evaluate both detectors against Ground Truth (Accuracy, Cohen's Kappa, RMSD).
5. Compute the sliding-window Cognitive Load score and trigger safety alerts.
6. Save CSV reports and PNG visualizations to the `outputs/` folder.

------------------------------------------------------------------------
Pipeline Overview & Scientific Basis
====================================
1. Event Detection (Andersson et al., 2017; Salvucci & Goldberg, 2000):
   - I-VT (Velocity Threshold, 45 deg/s): Classifies saccades vs. fixations by speed.
     Achieved 99.3% accuracy after Savitzky-Golay smoothing; selected for load scoring.
   - I-DT (Dispersion Threshold, 2.7 deg, 55 ms): Classifies fixations by spatial clustering.
     More noise-resistant, but misses saccade edges (93.6% accuracy).

2. Validation Metrics (Andersson et al., 2017):
   - Accuracy & Confusion Matrix: Overall correctness and error breakdown vs. Ground Truth.
   - Cohen's Kappa: Chance-corrected agreement (critical since ~83% of samples are fixations).
   - RMSD: Spatial precision/jitter during fixations (in degrees).

3. Cognitive Load Layer (Psychophysiology Literature + Heuristic Prototype):
   - Pupil Z-score: Task-evoked dilation above personal baseline (Kahneman & Beatty, 1966).
   - Saccade Rate (Hz): Detects frantic scanning under high load (Human Factors literature).
   - Max Fixation Duration (ms): Detects tunnel vision / fixation lock (e.g., Wickens).
   - Composite Load Score [0-1]: Project heuristic combining 50% pupil risk + 50% max
     behavioral risk (scanning or tunnel vision); alerts trigger at >= 0.7.
"""

from pathlib import Path

from src.cognitive_load import compute_cognitive_load_timeline
from src.detectors import detect_idt, detect_ivt
from src.evaluation import evaluate_detector
from src.preprocessing import compute_data_quality_summary, preprocess_eye_data
from src.simulator import simulate_operator_session
from src.visualization import plot_cognitive_load_dashboard, plot_detector_comparison
from src.animation import create_gaze_replay_gif

def run_pipeline() -> None:
    """Execute the full eye-tracking analysis and cognitive load pipeline."""
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("EYE-TRACKING COGNITIVE LOAD MONITORING PIPELINE")
    print("=" * 60)

    # STEP 1: Generate synthetic operator eye-tracking data (30 seconds at 500 Hz)
    print("\n[1/6] Simulating operator session...")
    raw_df = simulate_operator_session()
    print(f"      Generated {len(raw_df)} samples ({raw_df['time_ms'].iloc[-1] / 1000:.1f} seconds).")

    # STEP 2: Clean data (blink detection, interpolation, Savitzky-Golay smoothing, velocity)
    print("\n[2/6] Preprocessing raw eye-tracking signal...")
    clean_df = preprocess_eye_data(raw_df)
    quality = compute_data_quality_summary(clean_df)
    print(f"      Data loss (blinks): {quality['data_loss_pct']}% ({int(quality['n_blink_samples'])} samples).")

    # STEP 3: Run both event-detection algorithms (I-VT and I-DT)
    print("\n[3/6] Running I-VT and I-DT event detectors...")
    clean_df["ivt_event"] = detect_ivt(clean_df)
    clean_df["idt_event"] = detect_idt(clean_df)

    # STEP 4: Compare both detectors against Ground Truth
    print("\n[4/6] Evaluating detector performance against Ground Truth...")
    ivt_eval = evaluate_detector(clean_df, pred_col="ivt_event")
    idt_eval = evaluate_detector(clean_df, pred_col="idt_event")

    print(f"      I-VT -> Accuracy: {ivt_eval['accuracy'] * 100:.2f}% | Cohen's Kappa: {ivt_eval['cohens_kappa']:.4f}")
    print(f"      I-DT -> Accuracy: {idt_eval['accuracy'] * 100:.2f}% | Cohen's Kappa: {idt_eval['cohens_kappa']:.4f}")

    # STEP 5: Compute sliding-window cognitive load and safety alerts (using I-VT events)
    print("\n[5/6] Computing cognitive load timeline & safety alerts...")
    timeline_df = compute_cognitive_load_timeline(clean_df, event_col="ivt_event")
    n_alerts = int(timeline_df["alert_triggered"].sum())
    print(f"      Evaluated {len(timeline_df)} windows -> {n_alerts} alert windows triggered.")

    # STEP 6: Save tables (CSV), graphs (PNG), and animation (GIF) to the `outputs/` folder
    print("\n[6/6] Saving outputs to 'outputs/' folder...")
    timeline_csv = output_dir / "cognitive_load_timeline.csv"
    timeline_df.to_csv(timeline_csv, index=False)

    dash_path = plot_cognitive_load_dashboard(clean_df, timeline_df, output_dir / "cognitive_load_dashboard.png")
    comp_path = plot_detector_comparison(ivt_eval, idt_eval, output_dir / "detector_comparison.png")
    gif_path = create_gaze_replay_gif(clean_df, timeline_df, output_dir / "gaze_replay.gif")

    print(f"      Saved CSV:   {timeline_csv}")
    print(f"      Saved Chart: {dash_path}")
    print(f"      Saved Chart: {comp_path}")
    print(f"      Saved GIF:   {gif_path}")
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    run_pipeline()