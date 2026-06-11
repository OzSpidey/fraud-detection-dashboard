"""
config.py - Central configuration for the Fraud Detection Dashboard.

All constants, color tokens, and tunable parameters live here.
No magic numbers elsewhere in the codebase.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
BG = "#0a0a1a"
CARD_BG = "rgba(18,18,42,0.95)"
BORDER = "rgba(255,255,255,0.08)"
TEXT = "#e2e2f0"
MUTED = "#6b7280"
ACCENT = "#7c3aed"
GREEN = "#22c55e"
RED = "#ef4444"
YELLOW = "#f59e0b"
BLUE = "#3b82f6"
ORANGE = "#f97316"

# ---------------------------------------------------------------------------
# Data / model paths
# ---------------------------------------------------------------------------
DATA_DIR = "data"
CSV_PATH = "data/creditcard.csv"
MODEL_PATH = "data/model.pkl"
SHAP_PATH = "data/shap_data.pkl"

# ---------------------------------------------------------------------------
# Dataset download URLs (primary + fallback)
# ---------------------------------------------------------------------------
DATA_URL_PRIMARY = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DATA_URL_FALLBACK = "https://raw.githubusercontent.com/mlg-ulb/creditcardfraud/master/creditcard.csv"

# ---------------------------------------------------------------------------
# Synthetic dataset parameters (used only if both URLs fail)
# ---------------------------------------------------------------------------
SYNTH_N_ROWS = 284_807
SYNTH_FRAUD_RATE = 0.0017
SYNTH_AMOUNT_MEAN = 88.0
SYNTH_AMOUNT_STD = 250.0
SYNTH_AMOUNT_LOG_SIGMA = 1.5
SYNTH_N_V_FEATURES = 28

# ---------------------------------------------------------------------------
# Model hyper-parameters
# ---------------------------------------------------------------------------
TEST_SIZE = 0.20
RANDOM_STATE = 42

XGB_N_ESTIMATORS = 500
XGB_MAX_DEPTH = 6
XGB_LEARNING_RATE = 0.05
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE_BYTREE = 0.8
XGB_EVAL_METRIC = "aucpr"

ISO_N_ESTIMATORS = 200
ISO_CONTAMINATION = 0.002

ENSEMBLE_XGB_WEIGHT = 0.7
ENSEMBLE_ISO_WEIGHT = 0.3

SHAP_SAMPLE_SIZE = 1_000

# ---------------------------------------------------------------------------
# Simulator / stream parameters
# ---------------------------------------------------------------------------
STREAM_BUFFER_SIZE = 200
STREAM_TABLE_ROWS = 50
STREAM_HISTORY_LEN = 100
STREAM_INTERVAL_MS = 500

SPEED_OPTIONS = [1, 5, 10, 50]

DEFAULT_THRESHOLD = 0.5

ALERT_HIGH_CONFIDENCE = 0.80
ALERT_MEDIUM_CONFIDENCE_LOW = 0.50

# ---------------------------------------------------------------------------
# Dashboard layout
# ---------------------------------------------------------------------------
import os
APP_PORT = int(os.environ.get('PORT', 8053))
APP_HOST = "0.0.0.0"
APP_TITLE = "Real-Time Fraud Detection Simulator"

PATTERN_TOP_FEATURES = 5
SHAP_GLOBAL_TOP_N = 20
SHAP_BEESWARM_TOP_N = 10
SHAP_BEESWARM_SAMPLE = 100

THRESHOLD_RANGE_START = 0.10
THRESHOLD_RANGE_STOP = 0.91
THRESHOLD_RANGE_STEP = 0.01

TIME_BUCKET_HOURS = 24

# ---------------------------------------------------------------------------
# Base Plotly layout shared by all figures
# ---------------------------------------------------------------------------
BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0d0d20",
    font=dict(color=TEXT, family="Inter, system-ui, sans-serif", size=12),
    margin=dict(l=40, r=20, t=40, b=40),
    legend=dict(
        bgcolor="rgba(0,0,0,0)",
        bordercolor=BORDER,
        font=dict(color=TEXT),
    ),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.05)",
        zerolinecolor="rgba(255,255,255,0.10)",
        tickfont=dict(color=MUTED),
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.05)",
        zerolinecolor="rgba(255,255,255,0.10)",
        tickfont=dict(color=MUTED),
    ),
)

