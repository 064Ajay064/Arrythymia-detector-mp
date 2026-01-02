# config.py

import os
from datetime import datetime

# =========================
# CONFIGURATION
# =========================
class Config:
    # Data settings
    DATA_DIR = "./mitdb"
    MODEL_PATH = "arrhythmia_model.keras"
    HISTORY_PATH = "training_history.json"
    
    # Signal processing
    FS = 360  # Sampling rate (Hz)
    WIN_SEC = 0.8  # Window length (seconds)
    PRE_SEC = 0.2  # Pre-R portion
    BASELINE_SEC = 10
    
    # Model settings
    NUM_CLASSES = 5
    BATCH_SIZE = 64
    EPOCHS = 100 # Increased for Early Stopping
    VALIDATION_SPLIT = 0.2
    LEARNING_RATE = 0.0001
    
    # Alert thresholds
    ALERT_THRESHOLD_HIGH = 0.8  # Confidence threshold for high severity
    ALERT_THRESHOLD_MODERATE = 0.6
    
    # Random seed
    RANDOM_STATE = 42
    
    # MIT-BIH Records (Full list is moved here)
    RECORDS = [
        "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
        "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
        "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
        "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
        "222", "223", "228", "230", "231", "232", "233", "234"
    ]

# =========================
# LABEL MAPPING & CONSTANTS
# =========================
SYM_TO_AAMI = {
    # Normal (N)
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N", "B": "N",
    # SVEB (S)
    "A": "S", "a": "S", "J": "S", "S": "S", "n": "S",
    # Ventricular (V)
    "V": "V", "E": "V", "r": "V", "!": "V", # ! = Ventricular Flutter -> Treat as V
    # Fusion (F)
    "F": "F",
    # Unknown/Paced (Q)
    "/": "Q", "f": "Q", "Q": "Q", "|": "Q", "?": "Q"
}

AAMI_TO_INDEX = {"N": 0, "S": 1, "V": 2, "F": 3, "Q": 4}
INDEX_TO_AAMI = {v: k for k, v in AAMI_TO_INDEX.items()}

CLASS_NAMES = {
    "N": "Normal Beat",
    "S": "Supraventricular Ectopic",
    "V": "Ventricular Ectopic",
    "F": "Fusion Beat",
    "Q": "Unknown/Paced"
}

SEVERITY_COLORS = {
    "LOW": "\033[92m",      # Green
    "MODERATE": "\033[93m", # Yellow
    "HIGH": "\033[91m",     # Red
    "CRITICAL": "\033[95m"  # Magenta
}
RESET_COLOR = "\033[0m"

# Frontend Hex Colors (Single Source of Truth)
SEVERITY_HEX_COLORS = {
    "LOW": "#00ff00",       # Green
    "MODERATE": "#ffcc00",  # Yellow/Orange
    "HIGH": "#ff0000",      # Red
    "CRITICAL": "#ff00ff"   # Magenta
}

# Set random seeds early for reproducibility
import numpy as np
np.random.seed(Config.RANDOM_STATE)
# TensorFlow random seed will be set in the model training code if needed