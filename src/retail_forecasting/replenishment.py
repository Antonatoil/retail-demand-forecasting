from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm

def build_replenishment_recommendations(
    forecast_df: pd.DataFrame,
    forecast_col: str,
    horizon_days: int,
    service_level: float,
    review_period_days: int,
    lead_time_days: int,
    forecast_error_cv: float,
    demo_current_inventory_days: float,
    demo_incoming_supply_days: float,
) -> pd.DataFrame:
    result = forecast_df.copy()
    forecast = result[forecast_col].clip(lower=0).astype("float64")
    daily_forecast = forecast / horizon_days

    protection_period_days = review_period_days + lead_time_days
    protection_demand = daily_forecast * protection_period_days

    z_value = float(norm.ppf(service_level))
    sigma_daily = daily_forecast * forecast_error_cv
    safety_stock = z_value * sigma_daily * np.sqrt(protection_period_days)

    if "current_inventory" not in result.columns:
        result["current_inventory"] = daily_forecast * demo_current_inventory_days
        inventory_source = "simulated_demo"
    else:
        inventory_source = "provided"

    if "incoming_supply" not in result.columns:
        result["incoming_supply"] = daily_forecast * demo_incoming_supply_days
    else:
        inventory_source = "provided"

    result["daily_forecast"] = daily_forecast
    result["protection_period_days"] = protection_period_days
    result["protection_demand"] = protection_demand
    result["safety_stock"] = safety_stock

    result["recommended_order_qty"] = np.ceil(
        (
            protection_demand
            + safety_stock
            - result["current_inventory"].astype("float64")
            - result["incoming_supply"].astype("float64")
        ).clip(lower=0)
    ).astype("int64")

    result["service_level"] = service_level
    result["lead_time_days"] = lead_time_days
    result["review_period_days"] = review_period_days
    result["inventory_source"] = inventory_source
    return result
