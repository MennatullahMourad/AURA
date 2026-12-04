"""
Preprocessing shared by training and inference, so both always transform
data the same way.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from .config import ET_N_FEATURES, ET_STEP_SIZE, ET_WINDOW_SIZE

# ============================================================
# Model 1 — behavioural questionnaire
# ============================================================
AQ_COLS   = [f"A{i}" for i in range(1, 11)]
META_COLS = ["age", "gender", "jaundice", "family_history"]
FEATURES  = AQ_COLS + META_COLS

SOCIAL_ITEMS     = ["A1", "A2", "A4", "A5", "A7"]
REPETITIVE_ITEMS = ["A3", "A6", "A8", "A9", "A10"]
QUESTION_PAIRS   = [("A1", "A2"), ("A1", "A3"), ("A2", "A4"), ("A3", "A5"), ("A4", "A6"),
                    ("A5", "A7"), ("A6", "A8"), ("A7", "A9"), ("A8", "A10")]


def _yes(value) -> int:
    return 1 if str(value).strip().lower() in ("yes", "1", "true") else 0


def encode_questionnaire(answers, age, gender, jaundice, family_history) -> np.ndarray:
    """Turn raw web-form inputs into one row in FEATURES order."""
    if len(answers) != len(AQ_COLS):
        raise ValueError(f"Expected {len(AQ_COLS)} answers, got {len(answers)}")
    answers = [int(a) for a in answers]
    if any(a not in (0, 1) for a in answers):
        raise ValueError("Each answer must be 0 or 1")
    gender_m = 1 if str(gender).strip().lower() in ("m", "male") else 0
    return np.array([answers + [float(age), gender_m, _yes(jaundice), _yes(family_history)]],
                    dtype=float)


class AURAPreprocessor(BaseEstimator, TransformerMixin):
    """Feature engineering (14 raw -> engineered features) + StandardScaler.
    Saved with the model and required at inference time."""

    def fit(self, X, y=None):
        Xe = self._engineer(pd.DataFrame(np.asarray(X, dtype=float), columns=FEATURES))
        self.feature_names_out_ = Xe.columns.tolist()
        self.scaler = StandardScaler().fit(Xe)
        return self

    def transform(self, X, y=None):
        Xe = self._engineer(pd.DataFrame(np.asarray(X, dtype=float), columns=FEATURES))
        return self.scaler.transform(Xe)

    @staticmethod
    def _engineer(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["AQ_Total"] = df[AQ_COLS].sum(axis=1)
        out["AQ_Ratio"] = out["AQ_Total"] / len(AQ_COLS)
        out["AQ_Sq"]    = out["AQ_Total"] ** 2
        out["AQ_Cube"]  = out["AQ_Total"] ** 3

        out["Social_Score"]       = df[SOCIAL_ITEMS].sum(axis=1)
        out["Repetitive_Score"]   = df[REPETITIVE_ITEMS].sum(axis=1)
        out["Social_Repet_Ratio"] = out["Social_Score"] / (out["Repetitive_Score"] + 1)
        out["Score_Diff"]         = out["Social_Score"] - out["Repetitive_Score"]

        out["Age_Log"]    = np.log1p(df["age"])
        out["Age_Sqrt"]   = np.sqrt(df["age"].clip(0))
        out["Age_Child"]  = (df["age"] < 12).astype(int)
        out["Age_Teen"]   = ((df["age"] >= 12) & (df["age"] < 18)).astype(int)
        out["Age_Adult"]  = ((df["age"] >= 18) & (df["age"] < 40)).astype(int)
        out["Age_Senior"] = (df["age"] >= 40).astype(int)

        out["High_Risk_Flag"] = (out["AQ_Total"] >= 6).astype(int)
        out["Very_High_Risk"] = (out["AQ_Total"] >= 8).astype(int)

        out["Jaundice_AQ"]   = df["jaundice"] * out["AQ_Total"]
        out["Family_AQ"]     = df["family_history"] * out["AQ_Total"]
        out["Family_Social"] = df["family_history"] * out["Social_Score"]

        for a, b in QUESTION_PAIRS:
            out[f"{a}x{b}"] = df[a] * df[b]
        return out


# ============================================================
# Model 3 — eye-tracking time series
# ============================================================
CATEGORY_MAP = {"Fixation": 1, "Saccade": 2, "Blink": 3, "Separator": 0, "-": 0}
AOI_MAP = {"corps": 1, "BallonVisible": 2, "BallonInvisible": 2,
           "Pointage D": 2, "Pointage G": 2, "-": 0}
EYE_MOVEMENTS = ["Fixation", "Saccade", "Blink"]


def _unsigned(v) -> float:
    """Magnitude-only parse (removes '-' characters), as used for pupil
    diameter and tracking ratio in the original training code."""
    try:
        return float(str(v).replace("-", "").strip() or "0")
    except ValueError:
        return 0.0


def _signed(v) -> float:
    s = str(v).strip()
    if s in ("", "-", "nan", "NaN"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


# (column, parser) in model feature order
ET_COLUMNS = [
    ("Category Right",               lambda v: CATEGORY_MAP.get(str(v), 0)),
    ("Pupil Diameter Right [mm]",    _unsigned),
    ("Point of Regard Right X [px]", _signed),
    ("Point of Regard Right Y [px]", _signed),
    ("Gaze Vector Right Z",          _signed),
    ("AOI Name Right",               lambda v: AOI_MAP.get(str(v), 0)),
    ("Tracking Ratio [%]",           _unsigned),
    ("Pupil Diameter Left [mm]",     _unsigned),
    ("Point of Regard Left X [px]",  _signed),
    ("Point of Regard Left Y [px]",  _signed),
    ("Gaze Vector Left Z",           _signed),
]
assert len(ET_COLUMNS) == ET_N_FEATURES


def eye_tracking_features(df: pd.DataFrame) -> np.ndarray:
    """Keep eye-movement rows and convert them to an (n_rows, 11) array.
    Missing columns become zeros."""
    if "Category Right" in df.columns:
        df = df[df["Category Right"].isin(EYE_MOVEMENTS)]
    df = df.reset_index(drop=True)
    cols = [df[name].map(parse).to_numpy(dtype=float) if name in df.columns
            else np.zeros(len(df)) for name, parse in ET_COLUMNS]
    if not len(df):
        return np.zeros((0, ET_N_FEATURES))
    return np.nan_to_num(np.column_stack(cols), nan=0.0)


def sliding_windows(arr: np.ndarray, window: int = ET_WINDOW_SIZE,
                    step: int = ET_STEP_SIZE) -> np.ndarray:
    """(n_rows, n_feat) -> (n_windows, window, n_feat). Empty if too short."""
    starts = range(0, len(arr) - window + 1, step)
    if not len(starts):
        return np.zeros((0, window, arr.shape[1]))
    return np.stack([arr[s:s + window] for s in starts])


def scale_windows(windows: np.ndarray, scaler) -> np.ndarray:
    """Apply a scaler fitted on flattened (rows, features) training data."""
    n, t, f = windows.shape
    return scaler.transform(windows.reshape(-1, f)).reshape(n, t, f)
