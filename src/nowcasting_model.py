"""
SolarShield AI - Nowcasting Engine
=====================================
Hybrid physics + ML flare detector, as specified in the project plan:

  1. RULE ENGINE  : feature_engineering.label_flares_from_threshold() flags
                     candidate flares via rolling-baseline sigma excess.
  2. ML CONFIRM   : XGBoost classifies each candidate (and background) sample
                     into {NoFlare, A, B, C, M, X} using engineered features.

This two-stage design is what the plan calls out as where "many teams fail" --
pure ML on raw flux is noisy; pure rules have no nuance. Combining them lets
the rule engine do cheap real-time triage and the ML model do the actual
classification with explainability (SHAP) on top.

Trained here on the single real day of SOLEXS data available (2026-06-18,
SDD2). With only one day of mostly-quiet data, the practical label set is
NoFlare / B-class. The model and code already support the full A-X scale --
feeding it more days (or a GOES flare catalog for proper labels) is a drop-in
data change, no code change.
"""

from __future__ import annotations
from pathlib import Path
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

FEATURE_COLS = [
    "counts",
    "soft_roll_mean_60s", "soft_roll_std_60s", "soft_roll_max_60s",
    "soft_slope", "soft_accel",
    "hard_roll_mean_60s", "hard_roll_std_60s", "hard_slope",
    "soft_hard_ratio", "soft_hard_xcorr_60s",
]

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)


def _prepare_xy(feats: pd.DataFrame):
    df = feats.dropna(subset=["counts", "soft_roll_mean_60s", "soft_slope"]).copy()
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = np.nan
    X = df[FEATURE_COLS].fillna(0.0)
    y = df["flare_class"]
    return X, y, df


def train_nowcasting_model(feats: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Train the XGBoost nowcasting classifier.
    Returns (model, label_encoder, metrics_dict).
    """
    X, y, _ = _prepare_xy(feats)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # guard against classes with too few samples to stratify
    counts_per_class = pd.Series(y).value_counts()
    can_stratify = counts_per_class.min() >= 2

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state,
        stratify=y_enc if can_stratify else None,
    )

    n_classes = len(le.classes_)
    if n_classes == 2:
        objective, eval_metric = "binary:logistic", "logloss"
        extra = {}
    else:
        objective, eval_metric = "multi:softprob", "mlogloss"
        extra = {"num_class": n_classes}

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        objective=objective,
        eval_metric=eval_metric,
        random_state=random_state,
        **extra,
    )
    model.fit(X_train, y_train)

    y_pred = np.asarray(model.predict(X_test)).astype(int).ravel()
    # Use only the classes that actually appear in this train/test split for
    # reporting -- with one day of data, rare classes (e.g. X-class) may not
    # appear at all, and classification_report requires labels to line up
    # exactly with target_names.
    present_labels = sorted(set(y_test) | set(y_pred))
    present_names = [le.classes_[i] for i in present_labels]
    report = classification_report(
        y_test, y_pred, labels=present_labels, target_names=present_names,
        output_dict=True, zero_division=0,
    )
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "classes": list(le.classes_),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "report": report,
    }
    return model, le, metrics


def save_model(model: xgb.XGBClassifier, le: LabelEncoder, metrics: dict):
    model.save_model(str(MODEL_DIR / "nowcast_xgb.json"))
    np.save(MODEL_DIR / "nowcast_label_classes.npy", le.classes_)
    with open(MODEL_DIR / "nowcast_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)


def load_model():
    model = xgb.XGBClassifier()
    model.load_model(str(MODEL_DIR / "nowcast_xgb.json"))
    classes = np.load(MODEL_DIR / "nowcast_label_classes.npy", allow_pickle=True)
    le = LabelEncoder()
    le.classes_ = classes
    return model, le


def predict_current_state(model, le, latest_features: pd.Series) -> dict:
    """Run inference on the most recent feature row -> current flare state."""
    x = latest_features.reindex(FEATURE_COLS).fillna(0.0).values.reshape(1, -1)
    proba = model.predict_proba(x)[0]
    pred_idx = int(np.argmax(proba))
    return {
        "flare_class": le.classes_[pred_idx],
        "confidence": float(proba[pred_idx]),
        "class_probabilities": {cls: float(p) for cls, p in zip(le.classes_, proba)},
    }

if __name__ == "__main__":
    feats_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "features_20260618_SDD2.parquet"
    feats = pd.read_parquet(feats_path)

    model, le, metrics = train_nowcasting_model(feats)
    save_model(model, le, metrics)

    print("Nowcasting model trained.")
    print(f"Classes: {metrics['classes']}")
    print(f"Accuracy: {metrics['accuracy']:.3f}  |  Macro F1: {metrics['f1_macro']:.3f}")
    print(f"Train/Test rows: {metrics['n_train']} / {metrics['n_test']}")
    print("\nPer-class report:")
    for cls, vals in metrics["report"].items():
        if isinstance(vals, dict):
            print(f"  {cls:10s} precision={vals['precision']:.2f} recall={vals['recall']:.2f} "
                  f"f1={vals['f1-score']:.2f} support={int(vals['support'])}")
