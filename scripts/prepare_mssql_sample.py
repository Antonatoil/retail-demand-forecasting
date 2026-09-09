from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    PROJECT_ROOT
    / "data"
    / "prepared"
    / "train_features.parquet"
)

OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "sql_sample"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


if not SOURCE.exists():
    raise FileNotFoundError(
        f"Prepared training dataset not found: {SOURCE}"
    )


columns = [
    "date",
    "store_nbr",
    "item_nbr",
    "demand_lag_1",
    "family",
    "class",
    "city",
    "state",
    "store_type",
    "cluster",
]


print("Reading representative historical slice...")


df = pd.read_parquet(
    SOURCE,

    columns=columns,

    filters=[
        (
            "date",
            ">=",
            datetime(2017, 4, 1),
        ),
        (
            "date",
            "<=",
            datetime(2017, 6, 10),
        ),
    ],
)


df["date"] = pd.to_datetime(
    df["date"]
)


df["store_nbr"] = pd.to_numeric(
    df["store_nbr"],
    errors="coerce",
)

df["item_nbr"] = pd.to_numeric(
    df["item_nbr"],
    errors="coerce",
)


# -------------------------------------------------------------------------
# Keep 10 stores for a lightweight database demo
# -------------------------------------------------------------------------

store_ids = (
    df["store_nbr"]
    .dropna()
    .astype(int)
    .drop_duplicates()
    .sort_values()
    .head(10)
    .tolist()
)


df = df[
    df["store_nbr"]
    .isin(store_ids)
].copy()


# -------------------------------------------------------------------------
# Keep 300 most active items
# -------------------------------------------------------------------------

item_activity = (
    df.assign(
        demand_for_rank=pd.to_numeric(
            df["demand_lag_1"],
            errors="coerce",
        )
        .fillna(0)
        .clip(lower=0)
    )
    .groupby(
        "item_nbr",
        observed=True,
    )["demand_for_rank"]
    .sum()
    .sort_values(
        ascending=False
    )
)


top_items = (
    item_activity
    .head(300)
    .index
)


df = df[
    df["item_nbr"]
    .isin(top_items)
].copy()


# -------------------------------------------------------------------------
# Stores dimension
# -------------------------------------------------------------------------

stores = (
    df[
        [
            "store_nbr",
            "city",
            "state",
            "store_type",
            "cluster",
        ]
    ]
    .drop_duplicates(
        subset=[
            "store_nbr"
        ]
    )
    .copy()
)


stores["store_nbr"] = (
    pd.to_numeric(
        stores["store_nbr"],
        errors="coerce",
    )
    .astype("int64")
)


stores["cluster"] = (
    pd.to_numeric(
        stores["cluster"],
        errors="coerce",
    )
    .fillna(-1)
    .astype("int64")
)


for column in [
    "city",
    "state",
    "store_type",
]:

    stores[column] = (
        stores[column]
        .astype("string")
        .fillna("UNKNOWN")
    )


# -------------------------------------------------------------------------
# Items dimension
# -------------------------------------------------------------------------

items = (
    df[
        [
            "item_nbr",
            "family",
            "class",
        ]
    ]
    .drop_duplicates(
        subset=[
            "item_nbr"
        ]
    )
    .copy()
)


items["item_nbr"] = (
    pd.to_numeric(
        items["item_nbr"],
        errors="coerce",
    )
    .astype("int64")
)


items["class"] = (
    pd.to_numeric(
        items["class"],
        errors="coerce",
    )
    .fillna(-1)
    .astype("int64")
)


items["family"] = (
    items["family"]
    .astype("string")
    .fillna("UNKNOWN")
)


# -------------------------------------------------------------------------
# Daily sales
#
# At forecast-origin date t, demand_lag_1 is the historically observed
# demand at t-1. Therefore we map it back to its original sale date.
# -------------------------------------------------------------------------

sales = (
    df[
        [
            "date",
            "store_nbr",
            "item_nbr",
            "demand_lag_1",
        ]
    ]
    .rename(
        columns={
            "demand_lag_1":
            "unit_sales",
        }
    )
    .copy()
)


sales["sale_date"] = (
    sales["date"]
    -
    pd.Timedelta(
        days=1
    )
)


sales = sales.drop(
    columns=[
        "date"
    ]
)


sales["store_nbr"] = (
    pd.to_numeric(
        sales["store_nbr"],
        errors="coerce",
    )
)


sales["item_nbr"] = (
    pd.to_numeric(
        sales["item_nbr"],
        errors="coerce",
    )
)


sales["unit_sales"] = (
    pd.to_numeric(
        sales["unit_sales"],
        errors="coerce",
    )
)


sales = (
    sales
    .dropna(
        subset=[
            "sale_date",
            "store_nbr",
            "item_nbr",
            "unit_sales",
        ]
    )
    .drop_duplicates(
        subset=[
            "sale_date",
            "store_nbr",
            "item_nbr",
        ]
    )
)


sales["store_nbr"] = (
    sales["store_nbr"]
    .astype("int64")
)

sales["item_nbr"] = (
    sales["item_nbr"]
    .astype("int64")
)


sales = sales[
    sales["store_nbr"]
    .isin(
        stores[
            "store_nbr"
        ]
    )
    &
    sales["item_nbr"]
    .isin(
        items[
            "item_nbr"
        ]
    )
]


stores = stores.sort_values(
    "store_nbr"
)

items = items.sort_values(
    "item_nbr"
)

sales = sales[
    [
        "sale_date",
        "store_nbr",
        "item_nbr",
        "unit_sales",
    ]
].sort_values(
    [
        "sale_date",
        "store_nbr",
        "item_nbr",
    ]
)


stores.to_csv(
    OUTPUT / "stores.csv",
    index=False,
)

items.to_csv(
    OUTPUT / "items.csv",
    index=False,
)

sales.to_csv(
    OUTPUT / "sales_daily.csv",
    index=False,
    date_format="%Y-%m-%d",
)


print()
print("SQL sample prepared:")
print("stores:", len(stores))
print("items:", len(items))
print("sales_daily:", len(sales))

print()
print(
    "date range:",
    sales["sale_date"].min(),
    "→",
    sales["sale_date"].max(),
)

print()
print("directory:", OUTPUT)

