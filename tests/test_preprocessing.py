import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from aura_core.preprocessing import (FEATURES, AURAPreprocessor, encode_questionnaire,
                                     eye_tracking_features, scale_windows, sliding_windows)


def test_encode_questionnaire_order_and_flags():
    x = encode_questionnaire([1, 0] * 5, 4, "male", "yes", "no")
    assert x.shape == (1, len(FEATURES))
    assert x[0, 10:].tolist() == [4.0, 1, 1, 0]


@pytest.mark.parametrize("answers", [[1] * 9, [2] + [0] * 9])
def test_encode_questionnaire_rejects_bad_answers(answers):
    with pytest.raises(ValueError):
        encode_questionnaire(answers, 4, "f", "no", "no")


def test_preprocessor_fit_transform():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.integers(0, 2, (40, 10)), rng.uniform(1, 60, 40),
                         rng.integers(0, 2, (40, 3))]).astype(float)
    pre = AURAPreprocessor().fit(X)
    out = pre.transform(X[:3])
    assert out.shape == (3, len(pre.feature_names_out_))
    assert len(pre.feature_names_out_) > len(FEATURES)


def _et_frame(n):
    return pd.DataFrame({
        "Category Right": (["Fixation", "Saccade", "Separator"] * n)[:n],
        "Pupil Diameter Right [mm]": ["3.5"] * n,
        "Point of Regard Right X [px]": ["-12.5"] * n,
        "Point of Regard Right Y [px]": ["-"] * n,
        "AOI Name Right": ["corps"] * n,
        "Tracking Ratio [%]": ["95.0"] * n,
    })


def test_eye_tracking_features_filters_and_parses():
    feats = eye_tracking_features(_et_frame(9))
    assert feats.shape == (6, 11)            # Separator rows removed
    assert feats[0, 0] == 1 and feats[1, 0] == 2
    assert feats[0, 2] == -12.5               # signed column keeps sign
    assert feats[0, 3] == 0.0                 # '-' -> 0
    assert feats[0, 4] == 0.0                 # missing column -> 0
    assert feats[0, 5] == 1                   # AOI map


def test_windows_and_scaling():
    arr = np.arange(120 * 11, dtype=float).reshape(120, 11)
    w = sliding_windows(arr, window=50, step=10)
    assert w.shape == (8, 50, 11)
    assert sliding_windows(arr[:49], window=50, step=10).shape[0] == 0
    scaler = MinMaxScaler().fit(arr)
    s = scale_windows(w, scaler)
    assert s.shape == w.shape and s.min() >= 0 and s.max() <= 1
