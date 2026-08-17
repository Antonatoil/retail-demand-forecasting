from __future__ import annotations
from pathlib import Path
import mlflow
import numpy as np
import pandas as pd

from .config import load_config, resolve_path, mlflow_tracking_uri
from .io import read_json, read_parquet, write_json
from .monitoring import calculate_psi, evaluate_forecast, monitoring_status
from .validation import validate_frame

def run_monitoring(config_path: str | Path | None = None) -> dict:
    cfg = load_config(config_path)
    pointer = read_json(resolve_path(cfg, "production_pointer"))
    schema = read_json(resolve_path(cfg, "feature_schema"))

    inference = read_parquet(resolve_path(cfg, "inference_data"))
    inference["date"] = pd.to_datetime(inference["date"])
    validate_frame(
        inference,
        required_columns=["date", "store_nbr", "item_nbr", *schema["features"]],
        key_columns=["date", "store_nbr", "item_nbr"],
    )

    forecast_date = pd.Timestamp(inference["date"].min()).date().isoformat()
    forecast_path = resolve_path(cfg, "predictions_dir") / f"forecast_{forecast_date}.parquet"
    if not forecast_path.exists():
        raise FileNotFoundError(f"Forecast file does not exist yet: {forecast_path}")

    forecast = pd.read_parquet(forecast_path)
    actuals = read_parquet(resolve_path(cfg, "actuals_data"))
    actuals["date"] = pd.to_datetime(actuals["date"])

    metrics = evaluate_forecast(
        forecast, actuals,
        key_columns=["date", "store_nbr", "item_nbr"],
        prediction_col="forecast_7d",
        actual_col=schema["target"],
    )

    profile = read_json(resolve_path(cfg, "reference_profile"))
    psi = calculate_psi(inference, profile)

    mcfg = cfg["monitoring"]
    status = monitoring_status(
        metrics=metrics,
        psi=psi,
        wmape_threshold=float(mcfg["wmape_threshold"]),
        abs_bias_threshold=float(mcfg["abs_bias_threshold"]),
        psi_threshold=float(mcfg["psi_threshold"]),
    )

    report = {
        "forecast_date": forecast_date,
        "model_run_id": pointer["run_id"],
        "metrics": metrics,
        "psi": psi,
        **status,
    }

    out_dir = resolve_path(cfg, "monitoring_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(report, out_dir / f"monitoring_{forecast_date}.json")

    mlflow.set_tracking_uri(mlflow_tracking_uri(cfg))
    mlflow.set_experiment(cfg["mlflow"]["monitoring_experiment_name"])
    with mlflow.start_run(run_name=f"monitor_{forecast_date}"):
        mlflow.set_tag("model_run_id", pointer["run_id"])
        mlflow.set_tag("monitoring_status", status["status"])
        for name, value in metrics.items():
            if isinstance(value, (int, float)) and np.isfinite(value):
                mlflow.log_metric(name, float(value))
        for feature, value in psi.items():
            if np.isfinite(value):
                mlflow.log_metric(f"psi__{feature}", float(value))
        mlflow.log_dict(report, "monitoring_report.json")

    return report
