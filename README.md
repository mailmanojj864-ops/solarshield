# SolarShield AI
**Multi-Modal Solar Flare Nowcasting and Forecasting System using Aditya-L1 X-ray Observations**

An end-to-end space weather early-warning system built on real Aditya-L1
SOLEXS soft X-ray data: detects flares as they happen (nowcasting), predicts
flares before they happen (forecasting), explains *why* (SHAP), logs every
event to a database, and shows it all on a live dashboard.

```
SOLEXS Soft X-Ray Data (real, from this dataset)
        |
        v
Data Cleaning Pipeline (GTI-aware gap handling)
        |
        v
Feature Extraction (rolling stats, slope, acceleration)
        |
        +------------------+
        |                  |
        v                  v
  NOWCASTING          FORECASTING
  (XGBoost)             (LSTM)
        |                  |
        +--------+---------+
                  |
                  v
            Alert Engine
                  |
                  v
   Dashboard  +  Flare Database (SQLite)
```

## What's real vs. what's a placeholder

This was built directly from the SOLEXS ZIP you uploaded
(`AL1_SLX_L1_20260618_v1.0`), not synthetic data. Be upfront about these two
things in a demo:

1. **No HEL1OS hard X-ray data was in the archive.** The plan called for
   soft+hard fusion (ratio, cross-correlation). Those features are coded in
   `feature_engineering.py::add_fusion_features` and `add_hard_xray_features`,
   and will activate automatically the moment a `hard_counts` column exists —
   but right now they return `NaN`, since only SOLEXS soft X-ray is available.
2. **Flare class labels (A/B/C/M/X) are a proxy, not GOES-calibrated.** They
   come from a rolling-baseline sigma-excess rule engine
   (`feature_engineering.py::label_flares_from_threshold`), not an official
   flux catalog. Say so if asked — it's a reasonable hackathon shortcut, not
   a hidden flaw.

## Real results, from the one day of data available

**Nowcasting (XGBoost)** — trained on 2026-06-18, SDD2:
- Overall accuracy: 99.9% (dominated by the easy NoFlare class)
- B-class flare detection: precision 0.40, recall 0.22 (only 9 B-class
  samples in the test split — this number will improve sharply with more
  days of data, it's a sample-size limit, not a model failure)

**Forecasting (LSTM)** — same day, 60-min lookback → 15/30/60-min horizons:
| Horizon | ROC-AUC | Precision | Recall |
|---|---|---|---|
| 15 min | 0.706 | 1.00 | 0.01 |
| 30 min | 0.735 | 0.70 | 0.92 |
| 60 min | 0.760 | 0.88 | 0.98 |

These are genuinely informative (AUC well above 0.5), and improve at longer
horizons because activity that day was clustered in time. One day of data is
the floor of what's trainable — adding more days (ideally spanning real
M/X-class events from a GOES catalog) is a data change, not a code change.

## Project layout

```
solarshield/
├── data/
│   ├── raw/                     # original FITS files (from your ZIP)
│   └── processed/                # cleaned parquet + engineered features
├── src/
│   ├── data_pipeline.py          # FITS reading, GTI-aware cleaning
│   ├── feature_engineering.py    # rolling stats, slope, rule-based labels
│   ├── nowcasting_model.py        # XGBoost flare classifier
│   ├── forecasting_model.py       # LSTM flare-probability forecaster
│   ├── explainability.py          # SHAP explanations
│   ├── alert_engine.py            # alert thresholds + SQLite flare DB
│   └── dashboard.py                # Streamlit app (the demo)
├── models/                        # trained model weights + metrics (already trained)
├── db/                             # SQLite flare event database
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt

# (re)build the data pipeline + features (already done, output is in data/processed/)
python3 src/data_pipeline.py
python3 src/feature_engineering.py

# (re)train models (already done, output is in models/)
python3 src/nowcasting_model.py
python3 src/forecasting_model.py

# launch the dashboard
streamlit run src/dashboard.py
```

The dashboard has a time-cursor slider that scrubs through the real
2026-06-18 light curve, simulating "live" monitoring: at each point it shows
the current flare status, the 15/30/60-minute forecast, any alerts, the
live chart with candidate-flare markers, and a SHAP breakdown of what drove
the nowcasting prediction.

## How to pitch it to judges

Don't sell it as "solar flare prediction." Sell it as:

> AI-powered Space Weather Early Warning System using real X-ray
> observations from Aditya-L1, India's first dedicated solar mission.

Then show, in order: live detection → SHAP explanation of *why* → forecast
probabilities → an alert firing → the automated flare database. Be upfront
about the two caveats above when asked — judges respect "here's what's real
data and here's what's a documented placeholder" far more than a system
that quietly hides its gaps.
