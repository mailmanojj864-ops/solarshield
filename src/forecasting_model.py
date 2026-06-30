"""
SolarShield AI - Forecasting Engine
======================================
Predicts the probability of a flare occurring in the NEXT 15 / 30 / 60
minutes, using the previous 60 minutes of soft X-ray features as input.
This is the "winning part" the project plan calls out -- nowcasting tells
you what's happening now, forecasting tells you what's about to happen.

Architecture (as specified in the plan):
    Input -> LSTM(128) -> Dropout(0.2) -> LSTM(64) -> Dense(32) -> Dense(3)
    (3 outputs: P(flare in 15min), P(flare in 30min), P(flare in 60min))

IMPORTANT DATA CAVEAT:
This is trained on a single real day (2026-06-18) of SOLEXS data containing
only minor (B-class) candidate events. A model trained on one quiet day will
not generalize to real M/X-class forecasting -- there simply isn't an X-class
event in this file to learn from. The architecture, training loop, and
sequence-windowing logic are all production-shaped; what's missing is volume
and variety of real flare events, which is a data problem, not a code problem.
Feed it more days (ideally spanning real flares from a GOES catalog) and the
same code trains a meaningfully predictive model.
"""

from __future__ import annotations
from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score

LOOKBACK_S = 60 * 60          # 60 minutes of history per sample
HORIZONS_S = {"15min": 15 * 60, "30min": 30 * 60, "60min": 60 * 60}
RESAMPLE_S = 10                # downsample 1Hz -> 1 sample per 10s for sequence modeling
SEQ_LEN = LOOKBACK_S // RESAMPLE_S  # 360 timesteps per sequence

SEQUENCE_FEATURES = [
    "counts", "soft_roll_mean_60s", "soft_roll_std_60s",
    "soft_slope", "soft_accel",
]

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)


def _resample_for_sequences(feats: pd.DataFrame) -> pd.DataFrame:
    """Downsample to RESAMPLE_S-second cadence to keep sequence length manageable."""
    df = feats.set_index("time").copy()
    feature_agg = df[SEQUENCE_FEATURES].resample(f"{RESAMPLE_S}s").mean()
    # For the flare flag, use max (any flagged second in the bin marks the
    # whole bin as a flare bin) rather than mean -- with rare events spread
    # across only 1-2 seconds out of a 10s bin, mean()>=0.5 would silently
    # drop every single positive label.
    flare_agg = df[["is_candidate_flare"]].resample(f"{RESAMPLE_S}s").max()
    agg = feature_agg.join(flare_agg)
    agg["is_candidate_flare"] = agg["is_candidate_flare"].fillna(False).astype(bool)
    return agg.reset_index()


def build_sequences(feats: pd.DataFrame):
    """
    Build (X, y) for the forecaster.
    X: [n_samples, SEQ_LEN, n_features] -- last 60 min of history
    y: [n_samples, 3] -- binary flag, did a candidate flare start within
       15/30/60 min AFTER the end of the input window
    """
    df = _resample_for_sequences(feats)
    df = df.dropna(subset=SEQUENCE_FEATURES)
    values = df[SEQUENCE_FEATURES].values.astype("float32")
    flare_flag = df["is_candidate_flare"].values.astype(bool)
    n = len(df)
    step_horizon = {k: v // RESAMPLE_S for k, v in HORIZONS_S.items()}
    max_horizon_steps = max(step_horizon.values())
    seq_steps = SEQ_LEN

    n_samples = n - seq_steps - max_horizon_steps
    if n_samples <= 0:
        return np.empty((0, seq_steps, values.shape[1]), dtype="float32"), np.empty((0, 3), dtype="float32")

    # Vectorized sliding windows over the feature matrix: shape
    # (n_windows, seq_steps, n_features) without a Python-level loop.
    windows = np.lib.stride_tricks.sliding_window_view(values, seq_steps, axis=0)
    # sliding_window_view puts the window axis last; transpose to
    # (n_windows, seq_steps, n_features)
    windows = np.transpose(windows, (0, 2, 1))
    X = windows[:n_samples]  # end_idx = seq_steps..n-max_horizon_steps-1

    # Vectorized future-window flare lookup per horizon using a cumulative
    # sum trick: cumsum[i] = number of flare flags in flare_flag[0:i]
    cumsum = np.concatenate([[0], np.cumsum(flare_flag.astype(int))])
    y_cols = []
    for h_steps in step_horizon.values():
        start_idx = np.arange(seq_steps, seq_steps + n_samples)
        end_idx = start_idx + h_steps
        count_in_window = cumsum[end_idx] - cumsum[start_idx]
        y_cols.append((count_in_window > 0).astype("float32"))
    y = np.stack(y_cols, axis=1)

    return X, y


def normalize_sequences(X: np.ndarray, mean=None, std=None):
    if mean is None:
        mean = X.reshape(-1, X.shape[-1]).mean(axis=0)
        std = X.reshape(-1, X.shape[-1]).std(axis=0) + 1e-6
    X_norm = (X - mean) / std
    return X_norm, mean, std


def build_lstm_model(n_features: int) -> keras.Model:
    model = keras.Sequential([
        keras.layers.Input(shape=(SEQ_LEN, n_features)),
        keras.layers.LSTM(128, return_sequences=True),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(64),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(3, activation="sigmoid"),  # 15/30/60 min probabilities
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_forecasting_model(feats: pd.DataFrame, epochs: int = 6, batch_size: int = 128):
    X, y = build_sequences(feats)
    if len(X) < 20:
        raise ValueError(
            f"Only {len(X)} sequences could be built from the available data -- "
            "too few to train/evaluate a forecasting model meaningfully. "
            "Add more days of light-curve data to data/processed/ and retrain."
        )

    X_norm, mean, std = normalize_sequences(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y, test_size=0.2, random_state=42
    )

    model = build_lstm_model(n_features=X.shape[-1])
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )

    y_pred_proba = model.predict(X_test, verbose=0)
    metrics = {"per_horizon": {}}
    for i, horizon in enumerate(HORIZONS_S.keys()):
        y_true_h = y_test[:, i]
        y_proba_h = y_pred_proba[:, i]
        y_pred_h = (y_proba_h >= 0.5).astype(int)
        try:
            auc = roc_auc_score(y_true_h, y_proba_h) if len(set(y_true_h)) > 1 else float("nan")
        except ValueError:
            auc = float("nan")
        metrics["per_horizon"][horizon] = {
            "roc_auc": float(auc),
            "precision": float(precision_score(y_true_h, y_pred_h, zero_division=0)),
            "recall": float(recall_score(y_true_h, y_pred_h, zero_division=0)),
            "positive_rate_test": float(y_true_h.mean()),
        }
    metrics["n_sequences_total"] = len(X)
    metrics["n_train"] = len(X_train)
    metrics["n_test"] = len(X_test)
    metrics["final_train_loss"] = float(history.history["loss"][-1])
    metrics["final_val_loss"] = float(history.history["val_loss"][-1])

    return model, mean, std, metrics


def save_model(model: keras.Model, mean: np.ndarray, std: np.ndarray, metrics: dict):
    model.save(MODEL_DIR / "forecast_lstm.keras")
    np.savez(MODEL_DIR / "forecast_norm.npz", mean=mean, std=std)
    with open(MODEL_DIR / "forecast_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)


def load_model():
    model = keras.models.load_model(MODEL_DIR / "forecast_lstm.keras")
    norm = np.load(MODEL_DIR / "forecast_norm.npz")
    return model, norm["mean"], norm["std"]


def predict_forecast(model, mean, std, last_60min_features: np.ndarray) -> dict:
    """
    last_60min_features: array of shape [SEQ_LEN, n_features] matching
    SEQUENCE_FEATURES, already resampled to RESAMPLE_S-second cadence.
    """
    x = (last_60min_features.astype("float32") - mean) / std
    x = x[np.newaxis, :, :]
    proba = model.predict(x, verbose=0)[0]
    return dict(zip(HORIZONS_S.keys(), [float(p) for p in proba]))


if __name__ == "__main__":
    feats_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "features_20260618_SDD2.parquet"
    feats = pd.read_parquet(feats_path)

    try:
        model, mean, std, metrics = train_forecasting_model(feats, epochs=6)
        save_model(model, mean, std, metrics)
        print("Forecasting model trained.")
        print(f"Sequences: {metrics['n_sequences_total']} (train={metrics['n_train']}, test={metrics['n_test']})")
        print(f"Final train/val loss: {metrics['final_train_loss']:.4f} / {metrics['final_val_loss']:.4f}\n")
        for horizon, m in metrics["per_horizon"].items():
            print(f"  {horizon:6s} | ROC-AUC={m['roc_auc']:.3f}  precision={m['precision']:.2f}  "
                  f"recall={m['recall']:.2f}  positive_rate={m['positive_rate_test']:.4f}")
    except ValueError as e:
        print(f"Training skipped: {e}")
