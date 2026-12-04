"""
Inference for the three AURA models. Models are loaded lazily on first use
and cached. Every function returns scores on a 0-100 scale.
"""
import pickle
import threading

import numpy as np
import pandas as pd

from . import config
from .fusion import risk_level
from .preprocessing import (encode_questionnaire, eye_tracking_features,
                            scale_windows, sliding_windows)

_lock = threading.Lock()
_cache = {}


class ModelNotAvailable(RuntimeError):
    """Raised when trained artifacts are missing."""


class _CompatUnpickler(pickle.Unpickler):
    """Loads preprocessors pickled by the old training script, where
    AURAPreprocessor lived in __main__."""

    def find_class(self, module, name):
        if name == "AURAPreprocessor":
            from . import preprocessing
            return preprocessing.AURAPreprocessor
        return super().find_class(module, name)


def _load_pickle(path):
    with open(path, "rb") as f:
        return _CompatUnpickler(f).load()


def _require(*paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise ModelNotAvailable(
            "Trained model files not found: " + ", ".join(missing)
            + ". Train the model (see README) or place the files there.")


def _get(name, loader):
    with _lock:
        if name not in _cache:
            _cache[name] = loader()
        return _cache[name]


def is_loaded(name: str) -> bool:
    return name in _cache


# ============================================================
# Model 1 — behavioural questionnaire
# ============================================================
def _load_behavioral():
    _require(config.BEHAVIORAL_MODEL_PATH, config.BEHAVIORAL_PREPROC_PATH)
    return _load_pickle(config.BEHAVIORAL_MODEL_PATH), _load_pickle(config.BEHAVIORAL_PREPROC_PATH)


def predict_questionnaire(answers, age, gender, jaundice, family_history) -> dict:
    ensemble, preprocessor = _get("behavioral", _load_behavioral)
    x = encode_questionnaire(answers, age, gender, jaundice, family_history)
    prob = float(ensemble.predict_proba(preprocessor.transform(x))[0, 1]) * 100
    return {
        "final_prob": round(prob, 2),
        "risk_level": risk_level(prob),
        "q_score": int(sum(int(a) for a in answers)),
    }


# ============================================================
# Model 2 — eye image
# ============================================================
def _load_image():
    import torch
    from .models import ImageModel
    _require(config.IMAGE_WEIGHTS_PATH)
    dev = config.device()
    model = ImageModel(num_classes=len(config.IMAGE_CLASSES)).to(dev)
    model.load_state_dict(torch.load(config.IMAGE_WEIGHTS_PATH, map_location=dev, weights_only=True))
    model.eval()
    return model, dev


def _tta_transforms():
    from torchvision import transforms as T
    s = config.IMAGE_SIZE
    norm = [T.ToTensor(), T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)]
    return [
        T.Compose([T.Resize((s, s)), *norm]),
        T.Compose([T.Resize((s, s)), T.RandomHorizontalFlip(p=1.0), *norm]),
        T.Compose([T.Resize((s + 20, s + 20)), T.RandomRotation((10, 10)), T.CenterCrop(s), *norm]),
        T.Compose([T.Resize((s + 20, s + 20)), T.RandomRotation((-10, -10)), T.CenterCrop(s), *norm]),
        T.Compose([T.Resize((s + 30, s + 30)), T.CenterCrop(s), *norm]),
    ]


def predict_eye_image(image_path, use_tta: bool = True) -> dict:
    """Severity class of an eye image. With TTA, softmax outputs of 5 views are averaged."""
    import torch
    from PIL import Image
    model, dev = _get("image", _load_image)
    img = Image.open(image_path).convert("RGB")
    tfms = _tta_transforms() if use_tta else _tta_transforms()[:1]
    with torch.no_grad():
        batch = torch.stack([t(img) for t in tfms]).to(dev)
        probs = torch.softmax(model(batch), dim=1).mean(dim=0).cpu().numpy()
    idx = int(probs.argmax())
    severity = config.IMAGE_CLASSES[idx]
    return {
        "severity": severity,
        "severity_prob_pct": round(config.SEVERITY_TO_SCORE[severity] * 100, 2),
        "confidence": round(float(probs[idx]) * 100, 2),
        "class_probs": {c: round(float(p) * 100, 2) for c, p in zip(config.IMAGE_CLASSES, probs)},
        "tta_used": use_tta,
    }


# ============================================================
# Model 3 — eye-tracking CSV
# ============================================================
def _load_eye_tracking():
    import torch
    from .models import EyeTrackingModel
    _require(config.EYETRACKING_WEIGHTS_PATH, config.EYETRACKING_SCALER_PATH)
    dev = config.device()
    model = EyeTrackingModel().to(dev)
    model.load_state_dict(torch.load(config.EYETRACKING_WEIGHTS_PATH, map_location=dev, weights_only=True))
    model.eval()
    with open(config.EYETRACKING_SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler, dev


def predict_eye_tracking(csv_path) -> dict:
    """ASD probability from an eye-tracking CSV, using the same feature
    extraction, windowing and scaler as training. Window probabilities are averaged."""
    import torch
    model, scaler, dev = _get("eye_tracking", _load_eye_tracking)
    feats = eye_tracking_features(pd.read_csv(csv_path, low_memory=False))
    windows = sliding_windows(feats)
    if len(windows) == 0:
        raise ValueError(
            f"Not enough eye-movement samples: got {len(feats)}, need at least {config.ET_WINDOW_SIZE}")
    x = torch.tensor(scale_windows(windows, scaler), dtype=torch.float32, device=dev)
    with torch.no_grad():
        probs = model(x).cpu().numpy().ravel()
    prob = float(np.mean(probs)) * 100
    return {
        "asd_prob": round(prob, 2),
        "num_sequences": int(len(windows)),
        "risk_level": risk_level(prob),
    }
