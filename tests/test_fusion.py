import pytest

from aura_core.fusion import fuse, risk_level


@pytest.mark.parametrize("score,level", [(0, "Low"), (29.9, "Low"), (30, "Moderate"),
                                         (55, "High"), (74.9, "High"), (75, "Very High"),
                                         (100, "Very High")])
def test_risk_levels(score, level):
    assert risk_level(score) == level


def test_all_models_use_configured_weights():
    out = fuse({"behavioral": 50, "image": 100, "eye_tracking": 0})
    assert out["final_prob"] == pytest.approx(0.4 * 50 + 0.2 * 100 + 0.4 * 0)


def test_missing_model_does_not_count_as_zero():
    # Old behaviour treated a missing image as 0 and halved the score
    out = fuse({"behavioral": 80, "image": None, "eye_tracking": None})
    assert out["final_prob"] == 80
    assert out["weights_used"] == {"behavioral": 1.0}


def test_zero_is_a_valid_score():
    out = fuse({"behavioral": 60, "image": None, "eye_tracking": 0.0})
    assert out["final_prob"] == 30


def test_no_results_raises():
    with pytest.raises(ValueError):
        fuse({"behavioral": None, "image": None, "eye_tracking": None})
