from __future__ import annotations
import os
import subprocess
import pendulum
from airflow.sdk import dag, task

PROJECT_DIR = "/opt/airflow/project"

def _run(script_name: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_DIR}/src"
    subprocess.run(
        ["python", f"{PROJECT_DIR}/scripts/{script_name}"],
        check=True,
        cwd=PROJECT_DIR,
        env=env,
    )

@dag(
    schedule="@daily",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    tags=["retail", "forecasting", "portfolio"],
)
def retail_demand_forecast():

    @task(retries=2)
    def validate_input():
        _run("validate_input.py")

    @task(retries=2)
    def forecast_and_replenish():
        _run("run_daily_forecast.py")

    @task(retries=1)
    def monitor():
        # Historical portfolio demo: actuals are already available.
        _run("run_monitoring.py")

    validate_input() >> forecast_and_replenish() >> monitor()

retail_demand_forecast()
