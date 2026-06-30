"""
SolarShield AI - Feature Engineering
=====================================
Turns the cleaned 1Hz soft X-ray light curve into the engineered features
used by both the Nowcasting (XGBoost) and Forecasting (LSTM) models.

Because this archive contains only SOLEXS soft X-ray data (no HEL1OS hard
X-ray channel), the "fusion" features described in the original plan
(soft/hard ratio, cross-correlation) are implemented but will simply be
skipped / left as NaN-safe no-ops until a hard_counts column is present.
Add a 'hard_counts' column (see data_pipeline.load_hard_xray) and these
functions will automatically pick it up.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


SOFT_WINDOW_S = 60          # rolling-window length for soft X-ray stats (seconds)
SLOPE_WINDOW_S = 10         # window for instantaneous slope / rate-of-change
FORECAST_LOOKBACK_S = 60 * 60   # 60 minutes of history feeds the forecaster


def add_soft_xray_features(df: pd.DataFrame, value_col: str = "counts") -> pd.DataFrame:
    """
    Add rolling statistics, slope, and acceleration for the soft X-ray channel.
    Operates on raw 1Hz samples; downstream models can resample as needed.
    """
    out = df.copy()
    s = out[value_col]

    out["soft_roll_mean_60s"] = s.rolling(SOFT_WINDOW_S, min_periods=10).mean()
    out["soft_roll_std_60s"] = s.rolling(SOFT_WINDOW_S, min_periods=10).std()
    out["soft_roll_max_60s"] = s.rolling(SOFT_WINDOW_S, min_periods=10).max()

    # slope = rate of change over SLOPE_WINDOW_S seconds
    out["soft_slope"] = s.diff(SLOPE_WINDOW_S) / SLOPE_WINDOW_S
    # acceleration = change in slope (second derivative)
    out["soft_accel"] = out["soft_slope"].diff(SLOPE_WINDOW_S) / SLOPE_WINDOW_S

    return out


def add_hard_xray_features(df: pd.DataFrame, value_col: str = "hard_counts") -> pd.DataFrame:
    """Mirror of add_soft_xray_features for the hard X-ray channel, if present."""
    out = df.copy()
    if value_col not in out.columns:
        return out  # no hard X-ray channel available yet -- no-op
    s = out[value_col]
    out["hard_roll_mean_60s"] = s.rolling(SOFT_WINDOW_S, min_periods=10).mean()
    out["hard_roll_std_60s"] = s.rolling(SOFT_WINDOW_S, min_periods=10).std()
    out["hard_roll_max_60s"] = s.rolling(SOFT_WINDOW_S, min_periods=10).max()
    out["hard_slope"] = s.diff(SLOPE_WINDOW_S) / SLOPE_WINDOW_S
    return out


def add_fusion_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Soft/hard fusion features. Safely no-op (NaN) if hard_counts is absent,
    so the rest of the pipeline runs unchanged on soft-X-ray-only data.
    """
    out = df.copy()
    if "hard_counts" not in out.columns:
        out["soft_hard_ratio"] = np.nan
        out["soft_hard_xcorr_60s"] = np.nan
        return out

    # Use a larger epsilon relative to typical count rates, and clip the
    # result -- hard_counts is frequently 0 in quiet periods, and counts/eps
    # with a tiny eps (1e-6) produces values in the millions that would
    # dominate and destabilize the XGBoost model's splits. Clipping keeps
    # the *signal* (soft activity high relative to hard) without the
    # numerically extreme tail.
    eps = 0.5
    raw_ratio = out["counts"] / (out["hard_counts"] + eps)
    out["soft_hard_ratio"] = raw_ratio.clip(upper=raw_ratio.quantile(0.99))

    # rolling cross-correlation between soft and hard channels, vectorized
    # with sliding_window_view rather than a per-row Python loop (the latter
    # is far too slow at 1Hz over a full day -- ~86k iterations).
    vals_soft = out["counts"].values.astype("float64")
    vals_hard = out["hard_counts"].values.astype("float64")
    n = len(out)
    xcorr = np.full(n, np.nan)
    if n > SOFT_WINDOW_S:
        soft_windows = np.lib.stride_tricks.sliding_window_view(vals_soft, SOFT_WINDOW_S)
        hard_windows = np.lib.stride_tricks.sliding_window_view(vals_hard, SOFT_WINDOW_S)
        # window ending at index i (exclusive) corresponds to
        # soft_windows[i - SOFT_WINDOW_S], aligning with out.index[i]
        soft_mean = soft_windows.mean(axis=1, keepdims=True)
        hard_mean = hard_windows.mean(axis=1, keepdims=True)
        soft_dev = soft_windows - soft_mean
        hard_dev = hard_windows - hard_mean
        soft_std = soft_windows.std(axis=1)
        hard_std = hard_windows.std(axis=1)
        cov = (soft_dev * hard_dev).mean(axis=1)
        denom = soft_std * hard_std
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.where(denom > 0, cov / denom, np.nan)
        # require no NaNs anywhere in either window
        soft_has_nan = np.isnan(soft_windows).any(axis=1)
        hard_has_nan = np.isnan(hard_windows).any(axis=1)
        corr[soft_has_nan | hard_has_nan] = np.nan
        xcorr[SOFT_WINDOW_S:] = corr[:-1]  # windows[k] covers out[k : k+SOFT_WINDOW_S], so it informs out.index[k+SOFT_WINDOW_S]
    out["soft_hard_xcorr_60s"] = xcorr
    return out


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature pipeline. Input must have a `counts` column."""
    out = add_soft_xray_features(df)
    out = add_hard_xray_features(out)
    out = add_fusion_features(out)
    return out


def label_flares_from_threshold(df: pd.DataFrame, value_col: str = "counts",
                                 baseline_window_s: int = 600,
                                 sigma_threshold: float = 4.0) -> pd.DataFrame:
    """
    Rule-based candidate flare labeling used to bootstrap training labels
    when no official GOES/flare catalog is joined in yet.

    A timestep is flagged as a "candidate flare" if counts exceed the local
    baseline (rolling median over `baseline_window_s`) by more than
    `sigma_threshold` rolling standard deviations. This is the physics-based
    rule engine described in the project plan -- ML (XGBoost) is layered on
    top of this for classification/confirmation, it does not replace it.
    """
    out = df.copy()
    baseline = out[value_col].rolling(baseline_window_s, min_periods=30, center=True).median()
    spread = out[value_col].rolling(baseline_window_s, min_periods=30, center=True).std()
    out["baseline"] = baseline
    out["spread"] = spread
    out["is_candidate_flare"] = (out[value_col] - baseline) > (sigma_threshold * spread.replace(0, np.nan))
    out["is_candidate_flare"] = out["is_candidate_flare"].fillna(False)
    return out


GOES_CLASS_THRESHOLDS = {
    # Rough proxy mapping from SOLEXS count-rate excess above baseline to a
    # GOES-style class label. These thresholds are NOT calibrated against an
    # official flux catalog (none was provided in this archive) -- they exist
    # so the classifier has discrete labels to learn from. Replace with a
    # proper count-rate -> W/m^2 calibration (or join a GOES catalog) before
    # treating the class labels as scientifically authoritative.
    "A": 0,
    "B": 5,
    "C": 15,
    "M": 35,
    "X": 70,
}


def assign_flare_class(excess: float) -> str:
    """Map a baseline-subtracted count excess to a proxy flare class label."""
    if pd.isna(excess):
        return "NoFlare"
    cls = "NoFlare"
    for label, thresh in GOES_CLASS_THRESHOLDS.items():
        if excess >= thresh:
            cls = label
    return cls if excess >= GOES_CLASS_THRESHOLDS["A"] else "NoFlare"


def add_flare_class_labels(df: pd.DataFrame, value_col: str = "counts") -> pd.DataFrame:
    out = df.copy()
    if "baseline" not in out.columns:
        out = label_flares_from_threshold(out, value_col=value_col)
    excess = out[value_col] - out["baseline"]
    out["flare_class"] = excess.apply(assign_flare_class)
    out.loc[~out["is_candidate_flare"], "flare_class"] = "NoFlare"
    return out


if __name__ == "__main__":
    from pathlib import Path
    in_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "soft_xray_20260618_SDD2.parquet"
    df = pd.read_parquet(in_path)
    feats = build_feature_table(df)
    feats = label_flares_from_threshold(feats)
    feats = add_flare_class_labels(feats)
    print(feats[["time", "counts", "soft_roll_mean_60s", "soft_slope",
                 "is_candidate_flare", "flare_class"]].dropna().tail(10))
    print()
    print("Flare class distribution:")
    print(feats["flare_class"].value_counts())
    out_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "features_20260618_SDD2.parquet"
    feats.to_parquet(out_path)
    print(f"\nSaved -> {out_path}")
