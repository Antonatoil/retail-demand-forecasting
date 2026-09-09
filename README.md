# Retail Demand Forecasting & Replenishment

End-to-end retail demand forecasting project based on the **Corporación Favorita Grocery Sales Forecasting** dataset.

The project covers the full path from research to a reproducible MLOps pipeline:

- demand reconstruction for sparse retail data;
- feature engineering and temporal backtesting;
- LightGBM forecasting at **SKU × Store** level;
- SARIMA and Prophet experiments on aggregated demand;
- MLflow experiment tracking and model artifacts;
- batch inference;
- replenishment recommendations;
- forecast-quality and feature-drift monitoring;
- Airflow orchestration;
- Dockerized execution.

## Business Goal

Predict **7-day cumulative demand** for active SKU × Store combinations and demonstrate how forecasts can feed a replenishment workflow.

Final historical inference batch:

- **36,015 SKU × Store pairs**
- forecast horizon: **7 days**
- production model: **LightGBM**

## Architecture

```text
Favorita Dataset
      ↓
Research / Feature Engineering
      ↓
Prepared Parquet
      ↓
Data Validation
      ↓
LightGBM Training
      ↓
MLflow
      ↓
Batch Forecast
      ↓
Replenishment Recommendations
      ↓
Monitoring

Airflow:
validate_input
      ↓
forecast_and_replenish
      ↓
monitor
```

## Data & Features

The original sales table is a sparse event log, so missing rows are not treated blindly as zero demand.

The pipeline reconstructs a store operating calendar and distinguishes:

- observed sales;
- reconstructed zero-sales days;
- store closures;
- unknown store gaps.

The final model uses around **70 features**, including demand lags, rolling statistics, activity features, calendar features, hierarchical aggregates, and holiday features.

Promotion features were excluded from the production model because `onpromotion` is structurally incomplete in earlier history and cannot be defined consistently for all zero-sales observations.

## Backtesting & Model Selection

Time-based backtesting is used instead of random splitting.

| Horizon | LightGBM WMAPE | Mean-28 WMAPE | Seasonal Naive WMAPE |
|---|---:|---:|---:|
| 7 days | **0.2296** | 0.2404 | 0.2539 |
| 14 days | 0.2085 | 0.2097 | — |
| 30 days | 0.2025 | **0.1969** | — |

The **7-day LightGBM** model was selected for productionization.

Aggregated-demand experiments were also performed:

- SARIMA(1,1,1) × (1,1,1,7): WMAPE ≈ **5.94%**
- Prophet: WMAPE ≈ **6.04%**

These aggregated results are not directly comparable with SKU × Store metrics.

## Production Training

Production candidate:

- model: **LightGBM**
- horizon: **7 days**
- rolling training window: **180 days**
- training rows: **6,178,669**
- best iteration: **439**

Internal temporal validation:

- WMAPE: **21.997%**
- MAE: **12.49**
- RMSE: **34.73**
- Bias: **-2.15%**

## Monitoring

Historical monitoring batch:

- evaluated rows: **36,015**
- WMAPE: **20.39%**
- MAE: **11.24**
- RMSE: **29.20**
- Bias: **-0.91%**
- status: **OK**

Feature drift is monitored with PSI. Observed PSI values were around **0.007–0.011**, below the configured warning threshold of **0.20**.

Because this is a historical demo, actuals are already available. In production, 7-day forecast quality would only be evaluated after the forecast horizon closes.

## Replenishment Layer

The pipeline converts demand forecasts into demonstration order recommendations using:

```text
forecast demand
+ safety stock
- current inventory
- incoming supply
```

The Favorita dataset does not contain real inventory balances, supplier lead times, or incoming purchase orders, so these inputs are simulated and explicitly marked:

```text
inventory_source = simulated_demo
```

The replenishment layer demonstrates integration logic; it does not claim measured inventory optimization.


## MS SQL Server Source Layer

The project includes a production-like **Microsoft SQL Server 2022** source layer running in Docker.

The demo database contains:

- `dbo.sales_daily` ? daily SKU ? Store sales fact table;
- `dbo.stores` ? store dimension;
- `dbo.items` ? item dimension.

For reproducible development, a representative historical sample is loaded into SQL Server:

- 10 stores;
- 300 items;
- 185,246 daily sales rows.

The SQL extraction layer demonstrates:

- CTEs;
- `INNER JOIN`;
- `LAG()` window functions;
- rolling `AVG() OVER()`;
- `SUM() OVER()`;
- `ROW_NUMBER()`;
- indexes for date and SKU ? Store access patterns.

Python connects to SQL Server through `pymssql` and receives the extracted dataset for downstream ML processing.

~~~text
MS SQL Server
      |
      v
sales_daily + stores + items
      |
      v
SQL extraction
CTE / JOIN / LAG / rolling windows
      |
      v
Python feature pipeline
      |
      v
Demand forecasting
SKU x Store
7 / 14 / 30 days
~~~

The full 125M-row Favorita source is not copied into the demo database. A smaller representative slice is used to demonstrate the database and extraction architecture.

### Run MS SQL Server source layer

~~~bash
docker compose -f docker-compose.yml -f docker-compose.mssql.yml up -d mssql
python scripts/init_mssql.py
python scripts/extract_from_mssql.py
~~~



## External Weather API Layer

The project also includes an external weather ingestion layer based on the **Open-Meteo Historical Weather API**.

Store cities are read from Microsoft SQL Server, resolved to geographic coordinates, and used to retrieve historical daily weather data.

Prepared weather features include:

- mean, minimum and maximum temperature;
- daily temperature range;
- precipitation;
- rain amount;
- binary rain indicator.

The weather dataset is joined with retail sales by **date and store city**.

For the current demo slice:

- 2 store cities were processed;
- 142 city-date weather records were retrieved;
- 185,246 sales rows were enriched;
- weather join match rate was 100%.

~~~text
MS SQL Server
stores + sales
      |
      +------------------+
      |                  |
      v                  v
store city        Open-Meteo API
                         |
                         v
                 historical weather
                         |
                         v
              temperature / rain
                         |
      +------------------+
      |
      v
sales + weather features
~~~

Weather features are prepared as an external feature source but are **not included in the final production LightGBM model**. Their impact on forecast quality was not evaluated, so no model improvement from weather is claimed.

### Run weather ingestion

~~~bash
python scripts/fetch_weather.py
~~~

Generated weather datasets are stored locally under `data/weather/` and are excluded from Git.


## MLOps

The project includes:

- **MLflow** — experiments, metrics, model artifacts, feature importance;
- **Airflow** — validation → forecast → monitoring orchestration;
- **Docker / Docker Compose** — MLflow, Airflow, standalone batch;
- **data validation** — schema, duplicates, missingness, infinities;
- **model monitoring** — WMAPE, MAE, RMSE, Bias;
- **drift monitoring** — PSI.

The full Airflow DAG was successfully tested:

```text
validate_input              SUCCESS
forecast_and_replenish      SUCCESS
monitor                     SUCCESS
```

Standalone Docker batch was also successfully tested.

## Repository Structure

```text
retail-demand-forecasting/
├── configs/
├── dags/
├── data/
├── notebooks/
├── scripts/
├── src/retail_forecasting/
├── artifacts/
├── Dockerfile
├── Dockerfile.airflow
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Run

```bash
python -m venv .venv
pip install -r requirements.txt
pip install -e .
docker compose up -d mlflow
python scripts/train_model.py
python scripts/run_daily_forecast.py
python scripts/run_monitoring.py
docker compose --profile batch run --rm batch
docker compose up -d --build airflow
```

MLflow UI: `http://localhost:5000`  
Airflow UI: `http://localhost:8080`

## Stack

**Python, SQL, Microsoft SQL Server, pandas, NumPy, LightGBM, scikit-learn, statsmodels, Prophet, MLflow, Apache Airflow, Docker, Docker Compose, Parquet, PyArrow, Jupyter**

## Limitations

- no real inventory or supplier lead-time data;
- promotion features are not used in production;
- no live production database;
- no real-time inference;
- monitoring is demonstrated on historical data;
- no automated retraining policy.
