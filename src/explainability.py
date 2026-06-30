"""
SolarShield AI - Explainable AI (XAI) Module
================================================
SHAP-based explanations for the XGBoost nowcasting model, as called out in
the project plan: "Judges love that you can show WHY a prediction was made."
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import shap

from nowcasting_model import FEATURE_COLS

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def build_explainer(model):
    return shap.TreeExplainer(model)


def explain_prediction(explainer, x_row: pd.Series) -> dict:
    """
    Returns per-feature SHAP contributions for a single prediction, sorted
    by absolute contribution, expressed as percentage-of-total-impact so it
    can be shown directly in the dashboard (e.g. "Soft X-ray slope: 35%").
    """
    x = x_row.reindex(FEATURE_COLS).fillna(0.0).values.reshape(1, -1)
    shap_values = explainer.shap_values(x)

    # shap_values may be a list (one array per class) for multiclass models
    if isinstance(shap_values, list):
        # use the class with the largest absolute total contribution
        totals = [np.abs(sv).sum() for sv in shap_values]
        sv = shap_values[int(np.argmax(totals))][0]
    else:
        sv = np.asarray(shap_values)[0]
        if sv.ndim > 1:
            sv = sv[:, 0]

    abs_sv = np.abs(sv)
    total = abs_sv.sum() or 1.0
    pct = 100 * abs_sv / total

    contributions = sorted(
        zip(FEATURE_COLS, sv, pct), key=lambda t: abs(t[1]), reverse=True
    )
    return {
        "top_features": [
            {"feature": f, "shap_value": float(v), "pct_contribution": float(p)}
            for f, v, p in contributions
        ]
    }


def format_explanation_text(explanation: dict, top_n: int = 3) -> str:
    """Human-readable summary, e.g. 'Soft X-ray slope contributed 35%'."""
    lines = []
    label_map = {
        "counts": "Raw count rate",
        "soft_roll_mean_60s": "60s rolling mean flux",
        "soft_roll_std_60s": "60s flux volatility",
        "soft_roll_max_60s": "60s peak flux",
        "soft_slope": "Soft X-ray slope (rate of rise)",
        "soft_accel": "Soft X-ray acceleration",
        "hard_roll_mean_60s": "Hard X-ray rolling mean",
        "hard_roll_std_60s": "Hard X-ray volatility",
        "hard_slope": "Hard X-ray slope",
        "soft_hard_ratio": "Soft/hard X-ray ratio",
        "soft_hard_xcorr_60s": "Soft/hard cross-correlation",
    }
    for item in explanation["top_features"][:top_n]:
        name = label_map.get(item["feature"], item["feature"])
        lines.append(f"{name} contributed {item['pct_contribution']:.0f}%")
    return "\n".join(lines)


if __name__ == "__main__":
    import nowcasting_model as ncm

    feats_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "features_20260618_SDD2.parquet"
    feats = pd.read_parquet(feats_path)

    model, le = ncm.load_model()
    explainer = build_explainer(model)

    X, y, df = ncm._prepare_xy(feats)
    # pick a row that was actually flagged as a candidate flare, for a meaningful demo
    flare_rows = df[df["flare_class"] != "NoFlare"]
    sample_row = flare_rows.iloc[0] if len(flare_rows) else df.iloc[0]

    explanation = explain_prediction(explainer, sample_row.reindex(FEATURE_COLS))
    print(f"Explaining prediction at {sample_row.get('time')}  (actual class: {sample_row.get('flare_class')})")
    print(format_explanation_text(explanation))
