from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pymssql


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)


def _load_local_env() -> None:

    env_file = (
        PROJECT_ROOT
        / ".env"
    )

    if not env_file.exists():
        return


    for raw_line in (
        env_file
        .read_text(
            encoding="utf-8-sig"
        )
        .splitlines()
    ):

        line = (
            raw_line
            .strip()
        )

        if (
            not line
            or line.startswith("#")
            or "=" not in line
        ):
            continue


        key, value = (
            line.split(
                "=",
                1,
            )
        )


        os.environ.setdefault(
            key.strip(),
            value.strip(),
        )


def get_mssql_connection(
    database: str | None = None,
):

    _load_local_env()


    return pymssql.connect(

        server=os.getenv(
            "MSSQL_HOST",
            "localhost",
        ),

        port=int(
            os.getenv(
                "MSSQL_PORT",
                "14333",
            )
        ),

        user=os.getenv(
            "MSSQL_USER",
            "sa",
        ),

        password=os.environ[
            "MSSQL_SA_PASSWORD"
        ],

        database=(
            database
            or os.getenv(
                "MSSQL_DATABASE",
                "RetailForecasting",
            )
        ),

        autocommit=True,
    )


def query_dataframe(
    sql: str,
    database: str | None = None,
) -> pd.DataFrame:

    with get_mssql_connection(
        database=database
    ) as connection:

        cursor = (
            connection.cursor()
        )

        cursor.execute(
            sql
        )


        columns = [
            description[0]

            for description
            in cursor.description
        ]


        rows = (
            cursor.fetchall()
        )


    return pd.DataFrame(
        rows,
        columns=columns,
    )


def extract_feature_sample(
    limit: int = 20,
) -> pd.DataFrame:

    limit = max(
        1,
        min(
            int(limit),
            5000,
        ),
    )


    query_path = (
        PROJECT_ROOT
        / "sql"
        / "queries"
        / "feature_extract.sql"
    )


    sql = (
        query_path
        .read_text(
            encoding="utf-8-sig"
        )
        .replace(
            "__TOP_N__",
            str(limit),
        )
    )


    return query_dataframe(
        sql
    )
