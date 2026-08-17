from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd

from .config import load_config, resolve_path, mlflow_tracking_uri
from .io import read_json, read_parquet
from .replenishment import build_replenishment_recommendations
from .validation import enforce_categorical_schema, validate_frame

def run_batch_forecast(config_path: str | Path | None = None) -> dict[str, str]:
    cfg = load_config(config_path)
    pointer = read_json(resolve_path(cfg, "production_pointer"))
    features = pointer["features"]
    categorical = pointer["categorical_features"]
    horizon = int(pointer["horizon_days"])

    df = read_parquet(resolve_path(cfg, "inference_data"))
    df["date"] = pd.to_datetime(df["date"])
    validate_frame(
        df,
        required_columns=["date", "store_nbr", "item_nbr", *features],
        key_columns=["date", "store_nbr", "item_nbr"],
    )
    df = enforce_categorical_schema(df, categorical)

    mlflow.set_tracking_uri(mlflow_tracking_uri(cfg))
    model = mlflow.lightgbm.load_model(pointer["model_uri"])
    prediction = np.clip(model.predict(df[features]), 0, None)

    forecast_date = pd.Timestamp(df["date"].min()).date().isoformat()
    generated_at = datetime.now(timezone.utc).isoformat()

    id_columns = [c for c in ["date", "store_nbr", "item_nbr", "family", "class"] if c in df.columns]
    forecast = df[id_columns].copy()
    forecast["forecast_7d"] = prediction
    forecast["model_run_id"] = pointer["run_id"]
    forecast["generated_at_utc"] = generated_at

    pred_dir = resolve_path(cfg, "predictions_dir")
    pred_dir.mkdir(parents=True, exist_ok=True)
    forecast_path = pred_dir / f"forecast_{forecast_date}.parquet"
    forecast.to_parquet(forecast_path, index=False)

    bcfg = cfg["business"]
    recommendations = build_replenishment_recommendations(
        forecast,
        forecast_col="forecast_7d",
        horizon_days=horizon,
        service_level=float(bcfg["service_level"]),
        review_period_days=int(bcfg["review_period_days"]),
        lead_time_days=int(bcfg["lead_time_days"]),
        forecast_error_cv=float(bcfg["forecast_error_cv"]),
        demo_current_inventory_days=float(bcfg["demo_current_inventory_days"]),
        demo_incoming_supply_days=float(bcfg["demo_incoming_supply_days"]),
    )

    rec_dir = resolve_path(cfg, "recommendations_dir")
    rec_dir.mkdir(parents=True, exist_ok=True)
    recommendation_path = rec_dir / f"order_recommendations_{forecast_date}.parquet"
    recommendations.to_parquet(recommendation_path, index=False)

    return {
        "forecast_date": forecast_date,
        "forecast_rows": str(len(forecast)),
        "forecast_path": str(forecast_path),
        "recommendation_path": str(recommendation_path),
        "inventory_source": str(recommendations["inventory_source"].iloc[0]),
    }
