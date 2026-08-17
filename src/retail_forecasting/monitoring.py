from __future__ import annotations
import math
from typing import Any
import numpy as np
import pandas as pd
from .metrics import forecast_metrics

def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()

def build_reference_profile(df: pd.DataFrame, features: list[str], bins: int = 10) -> dict[str, Any]:
    profile: dict[str, Any] = {"features": {}}
    for feature in features:
        if feature not in df.columns:
            continue
        values = _safe_numeric(df[feature])
        if values.empty:
            continue
        edges = np.unique(values.quantile(np.linspace(0, 1, bins + 1)).to_numpy(dtype="float64"))
        if len(edges) < 3:
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(values, bins=edges)
        proportions = counts / max(counts.sum(), 1)
        profile["features"][feature] = {
            "edges": [float(x) for x in edges],
            "proportions": [float(x) for x in proportions],
        }
    return profile

def calculate_psi(current_df: pd.DataFrame, reference_profile: dict[str, Any],
                  epsilon: float = 1e-6) -> dict[str, float]:
    result = {}
    for feature, data in reference_profile.get("features", {}).items():
        if feature not in current_df.columns:
            result[feature] = float("nan")
            continue
        values = _safe_numeric(current_df[feature])
        if values.empty:
            result[feature] = float("nan")
            continue
        edges = np.asarray(data["edges"], dtype="float64")
        expected = np.asarray(data["proportions"], dtype="float64")
        counts, _ = np.histogram(values, bins=edges)
        actual = counts / max(counts.sum(), 1)
        e = np.clip(expected, epsilon, None)
        a = np.clip(actual, epsilon, None)
        result[feature] = float(np.sum((a - e) * np.log(a / e)))
    return result

def evaluate_forecast(forecast_df: pd.DataFrame, actual_df: pd.DataFrame,
                      key_columns: list[str], prediction_col: str, actual_col: str) -> dict[str, float]:
    merged = forecast_df.merge(
        actual_df[key_columns + [actual_col]],
        on=key_columns, how="inner", validate="one_to_one"
    )
    if merged.empty:
        raise ValueError("No rows available after joining forecasts with actuals")
    metrics = forecast_metrics(merged[actual_col].to_numpy(), merged[prediction_col].to_numpy())
    metrics["evaluated_rows"] = int(len(merged))
    return metrics

def monitoring_status(metrics: dict[str, float], psi: dict[str, float],
                      wmape_threshold: float, abs_bias_threshold: float,
                      psi_threshold: float) -> dict[str, Any]:
    alerts = []
    if metrics.get("WMAPE", 0.0) > wmape_threshold:
        alerts.append(f"WMAPE>{wmape_threshold:.3f}")
    if abs(metrics.get("Bias_pct", 0.0)) > abs_bias_threshold:
        alerts.append(f"|Bias_pct|>{abs_bias_threshold:.3f}")
    drifted = [f for f, v in psi.items() if not math.isnan(v) and v > psi_threshold]
    if drifted:
        alerts.append(f"PSI drift: {', '.join(drifted)}")
    return {"status": "WARNING" if alerts else "OK", "alerts": alerts}
