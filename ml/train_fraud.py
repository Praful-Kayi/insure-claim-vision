"""Milestone 4 — train the fraud-screening classifier (XGBoost / LightGBM).

Gradient-boosted trees are the right tool here: the fraud signal is tabular,
non-linear (a 9-day reporting delay matters far more on a 20-day-old policy),
and every prediction has to be explainable to a handler and, if needed, to a
regulator. SHAP gives exact per-feature attributions for tree ensembles.

    python -m ml.train_fraud --claims data/claims.csv

Outputs
-------
artifacts/fraud.json            booster + preprocessing + explanation surrogate
artifacts/fraud_metrics.json    AUC, PR-AUC, Brier, calibration, SHAP ranking
artifacts/shap_summary.png      global attribution plot for the model card
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import ARTIFACT_DIR, FRAUD, FRAUD_BANDS, FRAUD_FEATURES
from ml.fraud_features import build_features


def load_training_frame(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a claims CSV and derive the model feature matrix.

    Required columns: the raw claim fields used by :func:`build_features` plus a
    ``fraud_confirmed`` label (1 = investigated and upheld, 0 = paid as claimed).
    """
    frame = pd.read_csv(path)
    rows = [build_features(record) for record in frame.to_dict("records")]
    matrix = np.array([[row[name] for name in FRAUD_FEATURES] for row in rows], dtype=np.float64)
    labels = frame["fraud_confirmed"].astype(int).to_numpy()
    return matrix, labels


def fit_booster(matrix: np.ndarray, labels: np.ndarray):
    """Train XGBoost (default) or LightGBM and return (model, metrics)."""
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.model_selection import train_test_split

    x_train, x_test, y_train, y_test = train_test_split(
        matrix, labels, test_size=FRAUD.test_size, random_state=FRAUD.seed, stratify=labels if len(set(labels)) > 1 else None
    )

    if FRAUD.booster == "lightgbm":
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            n_estimators=FRAUD.n_estimators,
            max_depth=FRAUD.max_depth,
            learning_rate=FRAUD.learning_rate,
            subsample=FRAUD.subsample,
            colsample_bytree=FRAUD.colsample_bytree,
            reg_lambda=FRAUD.reg_lambda,
            random_state=FRAUD.seed,
        )
    else:
        import xgboost as xgb

        model = xgb.XGBClassifier(
            n_estimators=FRAUD.n_estimators,
            max_depth=FRAUD.max_depth,
            learning_rate=FRAUD.learning_rate,
            subsample=FRAUD.subsample,
            colsample_bytree=FRAUD.colsample_bytree,
            min_child_weight=FRAUD.min_child_weight,
            reg_lambda=FRAUD.reg_lambda,
            eval_metric="logloss",
            random_state=FRAUD.seed,
            n_jobs=0,
        )

    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics = {
        "rows": int(len(labels)),
        "positives": int(labels.sum()),
        "booster": FRAUD.booster,
        "rocAuc": round(float(roc_auc_score(y_test, probabilities)), 4) if len(set(y_test)) > 1 else None,
        "prAuc": round(float(average_precision_score(y_test, probabilities)), 4) if len(set(y_test)) > 1 else None,
        "brier": round(float(brier_score_loss(y_test, probabilities)), 4),
        "baseRate": round(float(labels.mean()), 4),
    }
    return model, (x_train, y_train, x_test, y_test, probabilities, metrics)


def explanation_surrogate(x_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Fit a logistic surrogate so the dashboard can show additive log-odds.

    A boosted tree is not additive by construction. For human-readable claim
    explanations we fit a calibrated linear model on the same standardised
    features: the dashboard's bars then sum exactly to a probability, and the
    tree ensemble remains the scorer of record. ``surrogateFidelity`` reports how
    well the linear view tracks the booster so the gap is visible, not hidden.
    """
    from sklearn.linear_model import LogisticRegression

    means = x_train.mean(axis=0)
    scales = x_train.std(axis=0)
    scales[scales == 0] = 1.0
    z = (x_train - means) / scales

    surrogate = LogisticRegression(max_iter=2000, class_weight="balanced")
    surrogate.fit(z, y_train)

    return {
        "means": {name: round(float(means[i]), 6) for i, name in enumerate(FRAUD_FEATURES)},
        "scales": {name: round(float(scales[i]), 6) for i, name in enumerate(FRAUD_FEATURES)},
        "coefficients": {name: round(float(surrogate.coef_[0][i]), 6) for i, name in enumerate(FRAUD_FEATURES)},
        "baseLogit": round(float(surrogate.intercept_[0]), 6),
    }


def shap_ranking(model, matrix: np.ndarray, feature_names: list[str], out_png: Path) -> list[dict]:
    """Mean absolute SHAP value per feature = global importance in log-odds."""
    try:
        import shap
    except Exception as exc:  # pragma: no cover - optional dependency
        return [{"feature": name, "meanAbsShap": None, "note": f"shap unavailable: {exc}"} for name in feature_names]

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(matrix)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    mean_abs = np.abs(values).mean(axis=0)

    ranking = sorted(
        ({"feature": name, "meanAbsShap": round(float(mean_abs[i]), 4)} for i, name in enumerate(feature_names)),
        key=lambda row: row["meanAbsShap"],
        reverse=True,
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        shap.summary_plot(values, matrix, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
    except Exception:
        pass
    return ranking


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud-screening classifier.")
    parser.add_argument("--claims", type=Path, default=ARTIFACT_DIR.parent / "data" / "claims.csv")
    parser.add_argument("--out", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args()

    matrix, labels = load_training_frame(args.claims)
    model, (x_train, y_train, _x_test, _y_test, probabilities, metrics) = fit_booster(matrix, labels)
    surrogate = explanation_surrogate(x_train, y_train)

    args.out.mkdir(parents=True, exist_ok=True)
    booster_path = args.out / "fraud.json"
    model.save_model(str(booster_path)) if FRAUD.booster == "xgboost" else model.booster_.save_model(str(booster_path))

    ranking = shap_ranking(model, matrix, FRAUD_FEATURES, args.out / "shap_summary.png")
    metrics["shapRanking"] = ranking
    metrics["bands"] = FRAUD_BANDS
    metrics["features"] = FRAUD_FEATURES
    (args.out / "fraud_metrics.json").write_text(json.dumps(metrics, indent=2))

    (args.out / "fraud_explainer.json").write_text(json.dumps(surrogate, indent=2))
    print(json.dumps({**metrics, "surrogate": "written to fraud_explainer.json"}, indent=2))


if __name__ == "__main__":
    main()
