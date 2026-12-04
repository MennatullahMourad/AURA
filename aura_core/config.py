"""
Central configuration: every path is relative to the project root, so the
project runs on any machine. Override locations with environment variables
(AURA_DATA_DIR, AURA_RESULTS_DIR, AURA_VIDEOS_DIR) if your data lives elsewhere.
"""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR    = Path(os.environ.get("AURA_DATA_DIR", ROOT_DIR / "data"))
RESULTS_DIR = Path(os.environ.get("AURA_RESULTS_DIR", ROOT_DIR / "results"))
VIDEOS_DIR  = Path(os.environ.get("AURA_VIDEOS_DIR", ROOT_DIR / "videos"))

# ── Datasets ────────────────────────────────────────────────
BEHAVIORAL_CSV      = DATA_DIR / "behavioral" / "AURA_Data_B.csv"
EYE_IMAGES_DIR      = DATA_DIR / "eye_images"                 # Low/ Mild/ Medium/ High/
EYE_TRACKING_CSV_DIR = DATA_DIR / "eye_tracking" / "csv"
EYE_TRACKING_META   = DATA_DIR / "eye_tracking" / "Metadata_Participants.csv"

# ── Trained artifacts ───────────────────────────────────────
BEHAVIORAL_DIR   = RESULTS_DIR / "behavioral_model"
IMAGE_DIR        = RESULTS_DIR / "image_model"
EYETRACKING_DIR  = RESULTS_DIR / "eyetracking_model"

BEHAVIORAL_MODEL_PATH  = BEHAVIORAL_DIR / "xgb_model.pkl"
BEHAVIORAL_PREPROC_PATH = BEHAVIORAL_DIR / "preprocessor.pkl"
IMAGE_WEIGHTS_PATH     = IMAGE_DIR / "image_model_weights.pth"
EYETRACKING_WEIGHTS_PATH = EYETRACKING_DIR / "eyetracking_model_weights.pth"
EYETRACKING_SCALER_PATH  = EYETRACKING_DIR / "scaler.pkl"

# ── Shared constants ────────────────────────────────────────
RANDOM_STATE = 42

IMAGE_SIZE    = 224
IMAGE_CLASSES = ["Low", "Mild", "Medium", "High"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
# Heuristic mapping from predicted image severity class to a 0-1 score
# used by the fusion step (not a calibrated probability).
SEVERITY_TO_SCORE = {"Low": 0.1, "Mild": 0.4, "Medium": 0.7, "High": 1.0}

ET_WINDOW_SIZE = 50
ET_STEP_SIZE   = 10
ET_N_FEATURES  = 11


def device():
    """Torch device (imported lazily so non-torch code does not need torch)."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
