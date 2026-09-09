from __future__ import annotations

import re
import time
from pathlib import Path

import pymssql

from retail_forecasting.sql_source import (
    get_mssql_connection,
)


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)


def split_sql_batches(
    text: str,
) -> list[str]:

    return [
        batch.strip()

        for batch
        in re.split(
            r"(?im)^\s*GO\s*$",
            text,
        )

        if batch.strip()
    ]


print(
    "Waiting for SQL Server..."
)


connection = None


for attempt in range(
    1,
    61,
):

    try:

        connection = (
            get_mssql_connection(
                database="master"
            )
        )

        print(
            "SQL Server is ready."
        )

        break


    except Exception as exc:

        if attempt == 60:
            raise


        print(
            f"Attempt {attempt}/60: "
            "SQL Server is not ready yet."
        )

        time.sleep(2)


assert connection is not None


schema_sql = (
    PROJECT_ROOT
    / "sql"
    / "schema.sql"
).read_text(
    encoding="utf-8-sig"
)


load_sql = (
    PROJECT_ROOT
    / "sql"
    / "load_sample.sql"
).read_text(
    encoding="utf-8-sig"
)


with connection:

    cursor = (
        connection.cursor()
    )


    print()
    print(
        "Applying schema..."
    )


    for batch in (
        split_sql_batches(
            schema_sql
        )
    ):

        cursor.execute(
            batch
        )


    print(
        "Schema created."
    )


    print()
    print(
        "Loading sample data..."
    )


    for batch in (
        split_sql_batches(
            load_sql
        )
    ):

        cursor.execute(
            batch
        )


print(
    "Sample data loaded."
)
