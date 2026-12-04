"""
Late fusion of the three model outputs (all on a 0-100 scale).

Weights are renormalised over the modalities that are actually available,
so a missing test (e.g. no eye image) does not pull the score down as if
it had returned 0.
"""
FUSION_WEIGHTS = {"behavioral": 0.4, "image": 0.2, "eye_tracking": 0.4}

# (upper bound, label) — score < bound
RISK_LEVELS = [(30, "Low"), (55, "Moderate"), (75, "High"), (float("inf"), "Very High")]


def risk_level(score_pct: float) -> str:
    for bound, label in RISK_LEVELS:
        if score_pct < bound:
            return label
    return RISK_LEVELS[-1][1]


def fuse(scores: dict) -> dict:
    """scores: {'behavioral': pct or None, 'image': pct or None, 'eye_tracking': pct or None}"""
    available = {k: float(v) for k, v in scores.items()
                 if k in FUSION_WEIGHTS and v is not None}
    if not available:
        raise ValueError("No model results available to fuse")
    total_w = sum(FUSION_WEIGHTS[k] for k in available)
    weights = {k: FUSION_WEIGHTS[k] / total_w for k in available}
    final = sum(weights[k] * v for k, v in available.items())
    return {
        "final_prob": round(final, 2),
        "risk_level": risk_level(final),
        "weights_used": {k: round(w, 3) for k, w in weights.items()},
    }
