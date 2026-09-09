from retail_forecasting.sql_source import (
    extract_feature_sample,
    query_dataframe,
)


counts = query_dataframe(
    """
    SELECT
        (SELECT COUNT(*) FROM dbo.stores)
            AS stores,

        (SELECT COUNT(*) FROM dbo.items)
            AS items,

        (SELECT COUNT(*) FROM dbo.sales_daily)
            AS sales_rows
    """
)


print()
print("=== MSSQL SOURCE COUNTS ===")

print(
    counts.to_string(
        index=False
    )
)


stores = int(
    counts.loc[0, "stores"]
)

items = int(
    counts.loc[0, "items"]
)

sales_rows = int(
    counts.loc[0, "sales_rows"]
)


if stores <= 0:
    raise RuntimeError(
        "dbo.stores is empty"
    )

if items <= 0:
    raise RuntimeError(
        "dbo.items is empty"
    )

if sales_rows <= 0:
    raise RuntimeError(
        "dbo.sales_daily is empty"
    )


sample = extract_feature_sample(
    limit=20
)


if sample.empty:
    raise RuntimeError(
        "SQL feature extraction returned zero rows"
    )


print()
print("=== SQL FEATURE SAMPLE ===")

print(
    sample.to_string(
        index=False
    )
)


print()
print("MSSQL EXTRACTION OK")
