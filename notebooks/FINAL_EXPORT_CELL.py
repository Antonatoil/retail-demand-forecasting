# Paste this cell at the END of:
# D:\бгуир\DSMABY\Total\Retail Demand Forecasting.ipynb

from pathlib import Path
import json
import pandas as pd

PROJECT_DIR = Path(r"D:\бгуир\DSMABY\Total\retail-demand-forecasting")
PREPARED_DIR = PROJECT_DIR / "data" / "prepared"
PREPARED_DIR.mkdir(parents=True, exist_ok=True)

PRODUCTION_CUTOFF = pd.Timestamp("2017-06-16")
FORECAST_START = pd.Timestamp("2017-06-17")
HORIZON = 7

FEATURES = list(MODEL_FEATURES_V2_7D)
CATEGORICAL = list(CATEGORICAL_FEATURES)
TARGET = "target_next_7"

LATEST_TRAINING_ORIGIN = PRODUCTION_CUTOFF - pd.Timedelta(days=HORIZON - 1)

training_mask = (
    fresh_model_panel["date"].le(LATEST_TRAINING_ORIGIN)
    & fresh_model_panel[TARGET].notna()
)
if "training_eligible" in fresh_model_panel.columns:
    training_mask &= fresh_model_panel["training_eligible"].eq(1)

id_columns = [
    c for c in ["date", "pair_code", "store_nbr", "item_nbr", "family", "class"]
    if c in fresh_model_panel.columns
]
train_columns = list(dict.fromkeys(id_columns + FEATURES + [TARGET]))
train_export = fresh_model_panel.loc[training_mask, train_columns].copy()

forecast_mask = fresh_model_panel["date"].eq(FORECAST_START)
if "active_pair_proxy" in fresh_model_panel.columns:
    forecast_mask &= fresh_model_panel["active_pair_proxy"].eq(1)

inference_columns = list(dict.fromkeys(id_columns + FEATURES))
inference_export = fresh_model_panel.loc[forecast_mask, inference_columns].copy()

actual_columns = list(dict.fromkeys(id_columns + [TARGET]))
actuals_export = fresh_model_panel.loc[
    forecast_mask & fresh_model_panel[TARGET].notna(),
    actual_columns,
].copy()

train_export.to_parquet(PREPARED_DIR / "train_features.parquet", index=False)
inference_export.to_parquet(PREPARED_DIR / "inference_features.parquet", index=False)
actuals_export.to_parquet(PREPARED_DIR / "monitoring_actuals.parquet", index=False)

feature_schema = {
    "features": FEATURES,
    "categorical_features": CATEGORICAL,
    "target": TARGET,
    "horizon_days": HORIZON,
    "production_cutoff": str(PRODUCTION_CUTOFF.date()),
    "latest_training_origin": str(LATEST_TRAINING_ORIGIN.date()),
    "demo_forecast_start": str(FORECAST_START.date()),
}
(PREPARED_DIR / "feature_schema.json").write_text(
    json.dumps(feature_schema, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("Prepared MLOps exports:")
print("train:", train_export.shape)
print("inference:", inference_export.shape)
print("actuals:", actuals_export.shape)
print("directory:", PREPARED_DIR)
