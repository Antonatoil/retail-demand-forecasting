from __future__ import annotations

from pathlib import Path

import pandas as pd

from retail_forecasting.sql_source import (
    query_dataframe,
)

from retail_forecasting.weather import (
    fetch_historical_weather,
    geocode_city,
)


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "weather"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Read cities directly from MS SQL Server
# ============================================================

stores = query_dataframe(
    """
    SELECT DISTINCT
        city,
        state
    FROM dbo.stores
    WHERE city IS NOT NULL
    ORDER BY city;
    """
)


if stores.empty:
    raise RuntimeError(
        "No stores found in MS SQL Server"
    )


# ============================================================
# Determine weather interval from sales history
# ============================================================

period = query_dataframe(
    """
    SELECT
        MIN(sale_date) AS start_date,
        MAX(sale_date) AS end_date
    FROM dbo.sales_daily;
    """
)


start_date = pd.to_datetime(
    period.loc[
        0,
        "start_date",
    ]
).strftime(
    "%Y-%m-%d"
)


end_date = pd.to_datetime(
    period.loc[
        0,
        "end_date",
    ]
).strftime(
    "%Y-%m-%d"
)


print()
print(
    "=== WEATHER INGESTION ==="
)

print(
    f"Period: "
    f"{start_date} -> {end_date}"
)

print(
    f"Unique cities: {len(stores)}"
)


# ============================================================
# Fetch historical weather city by city
# ============================================================

frames = []


for row in (
    stores.itertuples(
        index=False
    )
):

    city = str(
        row.city
    )

    state = str(
        row.state
    )


    print()
    print(
        f"Geocoding: "
        f"{city}, {state}"
    )


    location = geocode_city(
        city=city,
        country_code="EC",
    )


    print(
        "Resolved:",
        location[
            "resolved_name"
        ],
        location[
            "latitude"
        ],
        location[
            "longitude"
        ],
    )


    weather = (
        fetch_historical_weather(
            latitude=location[
                "latitude"
            ],

            longitude=location[
                "longitude"
            ],

            start_date=start_date,
            end_date=end_date,
        )
    )


    weather[
        "city"
    ] = city

    weather[
        "state"
    ] = state

    weather[
        "latitude"
    ] = location[
        "latitude"
    ]

    weather[
        "longitude"
    ] = location[
        "longitude"
    ]

    weather[
        "weather_source"
    ] = "Open-Meteo Historical API"


    frames.append(
        weather
    )


weather_all = (
    pd.concat(
        frames,
        ignore_index=True,
    )
)


weather_all = weather_all[
    [
        "date",
        "city",
        "state",
        "latitude",
        "longitude",

        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_range",

        "precipitation_sum",
        "rain_sum",
        "is_rain",

        "weather_source",
    ]
]


weather_all = (
    weather_all
    .sort_values(
        [
            "date",
            "city",
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# Validate weather data
# ============================================================

duplicates = int(
    weather_all.duplicated(
        subset=[
            "date",
            "city",
            "state",
        ]
    ).sum()
)


if duplicates:
    raise RuntimeError(
        f"Weather dataset contains "
        f"{duplicates} duplicate keys"
    )


if (
    weather_all[
        "temperature_2m_mean"
    ]
    .isna()
    .all()
):
    raise RuntimeError(
        "All temperature values are missing"
    )


# ============================================================
# Save raw prepared weather features
# ============================================================

weather_csv = (
    OUTPUT_DIR
    / "historical_weather.csv"
)

weather_parquet = (
    OUTPUT_DIR
    / "historical_weather.parquet"
)


weather_all.to_csv(
    weather_csv,
    index=False,
)

weather_all.to_parquet(
    weather_parquet,
    index=False,
)


# ============================================================
# Read sales from SQL Server for integration demonstration
# ============================================================

sales = query_dataframe(
    """
    SELECT
        s.sale_date,
        s.store_nbr,
        s.item_nbr,
        s.unit_sales,

        st.city,
        st.state

    FROM dbo.sales_daily AS s

    INNER JOIN dbo.stores AS st
        ON s.store_nbr = st.store_nbr;
    """
)


sales[
    "sale_date"
] = pd.to_datetime(
    sales[
        "sale_date"
    ]
)


# ============================================================
# Join SQL sales with external weather features
# ============================================================

weather_for_join = (
    weather_all.drop(
        columns=[
            "latitude",
            "longitude",
            "weather_source",
        ]
    )
)


enriched = sales.merge(
    weather_for_join,

    left_on=[
        "sale_date",
        "city",
        "state",
    ],

    right_on=[
        "date",
        "city",
        "state",
    ],

    how="left",

    validate="many_to_one",
)


match_rate = float(
    enriched[
        "temperature_2m_mean"
    ]
    .notna()
    .mean()
)


if match_rate < 0.95:
    raise RuntimeError(
        f"Weather join match rate "
        f"is too low: {match_rate:.2%}"
    )


enriched_path = (
    OUTPUT_DIR
    / "weather_enriched_sales.parquet"
)


enriched.to_parquet(
    enriched_path,
    index=False,
)


# ============================================================
# Output
# ============================================================

print()
print(
    "=== WEATHER DATASET ==="
)

print(
    "weather rows:",
    len(weather_all),
)

print(
    "cities:",
    weather_all[
        "city"
    ].nunique(),
)

print(
    "date range:",
    weather_all[
        "date"
    ].min(),
    "->",
    weather_all[
        "date"
    ].max(),
)


print()
print(
    "=== SQL + WEATHER JOIN ==="
)

print(
    "sales rows:",
    len(sales),
)

print(
    "enriched rows:",
    len(enriched),
)

print(
    "weather match rate:",
    f"{match_rate:.2%}",
)


print()
print(
    enriched[
        [
            "sale_date",
            "store_nbr",
            "item_nbr",
            "city",
            "unit_sales",

            "temperature_2m_mean",
            "precipitation_sum",
            "is_rain",
        ]
    ]
    .head(10)
    .to_string(
        index=False
    )
)


print()
print(
    "weather file:",
    weather_parquet,
)

print(
    "enriched file:",
    enriched_path,
)


print()
print(
    "WEATHER API INGESTION OK"
)
