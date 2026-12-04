"""
AURA — Model 1: Behavioural questionnaire classifier
=====================================================
Stacking ensemble (XGBoost + LightGBM + GradientBoosting -> LogisticRegression).

Leakage-free protocol:
  1. Hold out a stratified test set FIRST (real samples only).
  2. Feature scaling, SMOTE and Optuna tuning use the training split only
     (SMOTE runs inside each CV fold through an imblearn Pipeline).
  3. The test set is used once, for the final report.

Run from the project root:
    python -m training.train_behavioral [--trials 100]
"""
import argparse
import json
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from aura_core import config
from aura_core.preprocessing import AQ_COLS, FEATURES, AURAPreprocessor

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

TARGET = "Final_Class"
SEED = config.RANDOM_STATE


def load_data(path):
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[FEATURES + [TARGET]].copy()
    df[AQ_COLS] = df[AQ_COLS].fillna(0)
    df = df.dropna(subset=[c for c in FEATURES + [TARGET] if c != "age"])
    df[TARGET] = df[TARGET].astype(int)
    return df


def xgb_params(trial):
    return {
        "n_estimators":     trial.suggest_int("n_estimators", 200, 500),
        "max_depth":        trial.suggest_int("max_depth", 4, 8),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "subsample":        trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
    }


def make_xgb(params):
    return xgb.XGBClassifier(**params, eval_metric="logloss", random_state=SEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.BEHAVIORAL_CSV))
    ap.add_argument("--trials", type=int, default=100)
    args = ap.parse_args()

    df = load_data(args.data)
    print(f"Data: {df.shape} | class counts: {df[TARGET].value_counts().to_dict()}")

    X, y = df[FEATURES].to_numpy(dtype=float), df[TARGET].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    # Age median imputation from the training split only
    age_idx = FEATURES.index("age")
    age_median = np.nanmedian(X_train[:, age_idx])
    for arr in (X_train, X_test):
        arr[np.isnan(arr[:, age_idx]), age_idx] = age_median

    # ── Optuna on the training split, SMOTE inside each fold ──
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def objective(trial):
        pipe = ImbPipeline([
            ("pre", AURAPreprocessor()),
            ("smote", SMOTE(random_state=SEED)),
            ("clf", make_xgb(xgb_params(trial))),
        ])
        return cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1).mean()

    print(f"Tuning XGBoost ({args.trials} trials)...")
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)
    print(f"Best CV accuracy (train split): {study.best_value * 100:.2f}%")

    # ── Final fit on the (SMOTE-balanced) training split ──
    preprocessor = AURAPreprocessor().fit(X_train)
    X_tr, y_tr = SMOTE(random_state=SEED).fit_resample(preprocessor.transform(X_train), y_train)

    ensemble = StackingClassifier(
        estimators=[
            ("xgb", make_xgb(study.best_params)),
            ("lgb", lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63,
                                       random_state=SEED, verbose=-1)),
            ("gb", GradientBoostingClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                              random_state=SEED)),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5, n_jobs=-1,
    )
    ensemble.fit(X_tr, y_tr)

    # ── Evaluation on untouched real test samples ──
    X_te = preprocessor.transform(X_test)
    y_pred = ensemble.predict(X_te)
    y_proba = ensemble.predict_proba(X_te)[:, 1]
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "f1": round(f1_score(y_test, y_pred), 4),
        "auc": round(roc_auc_score(y_test, y_proba), 4),
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "cv_accuracy_train": round(study.best_value * 100, 2),
        "best_params": study.best_params,
        "n_features": len(preprocessor.feature_names_out_),
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, y_pred, target_names=["No ASD", "ASD"]))

    # ── Save artifacts ──
    out = config.BEHAVIORAL_DIR
    out.mkdir(parents=True, exist_ok=True)
    with open(config.BEHAVIORAL_MODEL_PATH, "wb") as f:
        pickle.dump(ensemble, f)
    with open(config.BEHAVIORAL_PREPROC_PATH, "wb") as f:
        pickle.dump(preprocessor, f)
    with open(out / "model_info.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved model, preprocessor and model_info.json -> {out}")

    _save_shap(study.best_params, X_tr, y_tr, X_te, preprocessor.feature_names_out_, out)


def _save_shap(params, X_tr, y_tr, X_te, feature_names, out):
    """Optional SHAP bar chart (requires `pip install shap`)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
    except ImportError:
        print("SHAP not installed — skipping feature-importance chart.")
        return
    model = make_xgb(params).fit(X_tr, y_tr)
    values = shap.TreeExplainer(model).shap_values(X_te[:200])
    plt.figure(figsize=(12, 8))
    shap.summary_plot(values, X_te[:200], feature_names=feature_names,
                      plot_type="bar", show=False, max_display=20)
    plt.title("AURA Model 1 — Top 20 features (SHAP)")
    plt.tight_layout()
    plt.savefig(out / "feature_importance_shap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP chart saved -> {out / 'feature_importance_shap.png'}")


if __name__ == "__main__":
    main()
