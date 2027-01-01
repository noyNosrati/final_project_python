"""
Configuration parameters for the Eye-Tracking Cognitive Load Monitoring Pipeline.

Core event-detection thresholds are based on the empirical human parameters
reported in Andersson et al. (2017), Behavior Research Methods.
"""

# --- Data & Simulation Parameters ---
SAMPLING_RATE_HZ: int = 500          # Matches Andersson et al. (2017) dataset
DT_SEC: float = 1.0 / SAMPLING_RATE_HZ
DEFAULT_RANDOM_SEED: int = 42

# Spatial bounds of the simulated operator screen (in visual degrees)
SCREEN_X_RANGE: tuple[float, float] = (-15.0, 15.0)
SCREEN_Y_RANGE: tuple[float, float] = (-10.0, 10.0)

# Baseline physiological parameters
BASELINE_PUPIL_MM: float = 3.5       # Typical resting pupil diameter (mm)
GAZE_NOISE_STD_DEG: float = 0.05     # Measurement noise (RMSD ~0.03-0.05 deg)
PUPIL_NOISE_STD_MM: float = 0.03

# --- Event Detection Parameters (Andersson et al., 2017) ---
# I-VT (Identification by Velocity Threshold)
IVT_VELOCITY_THRESHOLD_DEG_S: float = 45.0   # Minimum saccade velocity (deg/s)

# I-DT (Identification by Dispersion Threshold)
IDT_DISPERSION_THRESHOLD_DEG: float = 2.7    # Max fixation dispersion (deg)
IDT_MIN_DURATION_MS: float = 55.0            # Min fixation duration (ms)

# Blink detection & preprocessing
MIN_VALID_PUPIL_MM: float = 1.5      # Pupil values below this indicate a blink/loss
MAX_BLINK_INTERP_MS: float = 400.0   # Max gap duration to interpolate

# --- Cognitive Load & Safety Alert Parameters (Application Layer) ---
WINDOW_SIZE_SEC: float = 5.0         # Sliding window for cognitive load scoring
WINDOW_STEP_SEC: float = 1.0         # Step size for sliding window

# Alert thresholds
PUPIL_DILATION_ALERT_Z: float = 1.5          # Z-score above baseline pupil
TUNNEL_VISION_FIXATION_MS: float = 1200.0    # Abnormally long fixation (ms)
HIGH_LOAD_SACCADE_RATE_HZ: float = 3.5       # Rapid, frantic scanning (saccades/sec)
COGNITIVE_LOAD_ALERT_THRESHOLD: float = 0.7  # Composite score [0, 1] triggering alert

# Event label constants (used consistently across simulation, detectors & evaluation)
EVENT_FIXATION: str = "fixation"
EVENT_SACCADE: str = "saccade"
EVENT_BLINK: str = "blink"
EVENT_UNDEFINED: str = "undefined"