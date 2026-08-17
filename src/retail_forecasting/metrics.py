from __future__ import annotations
import numpy as np

def forecast_metrics(actual, prediction) -> dict[str, float]:
    y = np.asarray(actual, dtype="float64")
    p = np.asarray(prediction, dtype="float64")
    if y.shape != p.shape:
        raise ValueError("actual and prediction must have the same shape")
    err = p - y
    abs_err = np.abs(err)
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean(err ** 2)))
    positive = y > 0
    mape_positive = float(np.mean(abs_err[positive] / y[positive])) if positive.any() else float("nan")
    denominator = float(np.sum(np.abs(y)))
    wmape = float(abs_err.sum() / denominator) if denominator else float("nan")
    bias_pct = float(err.sum() / denominator) if denominator else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE_positive": mape_positive,
            "WMAPE": wmape, "Bias_pct": bias_pct}
