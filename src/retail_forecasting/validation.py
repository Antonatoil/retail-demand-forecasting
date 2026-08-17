from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd


class DataValidationError(ValueError):
    pass


@dataclass
class ValidationReport:
    rows: int
    columns: int

    missing_required_columns: list[str]

    duplicate_key_rows: int

    numeric_inf_values: int

    max_column_missing_rate: float

    passed: bool


    def to_dict(self) -> dict:
        return asdict(self)


def _count_infinite_values_memory_safe(
    df: pd.DataFrame,
) -> int:
    """
    Проверяет +/-inf по одному столбцу.

    ВАЖНО:
    не преобразуем весь DataFrame в один float64 ndarray,
    потому что на миллионах строк это создаёт огромную
    временную копию в памяти.
    """

    total_inf = 0


    numeric_columns = (
        df.select_dtypes(
            include=[np.number]
        )
        .columns
        .tolist()
    )


    for column in numeric_columns:

        series = df[column]


        # Большинство наших features уже float32/int.
        # to_numpy(copy=False) позволяет не создавать
        # общий огромный float64 matrix.
        values = series.to_numpy(
            copy=False
        )


        try:

            total_inf += int(
                np.isinf(values)
                .sum()
            )


        except TypeError:

            # Fallback для nullable / extension numeric dtype.
            values_float = (
                pd.to_numeric(
                    series,
                    errors="coerce",
                )
                .to_numpy(
                    dtype="float64",
                    na_value=np.nan,
                )
            )


            total_inf += int(
                np.isinf(
                    values_float
                )
                .sum()
            )


    return total_inf


def _max_missing_rate_memory_safe(
    df: pd.DataFrame,
) -> float:
    """
    Missing-rate считаем column-by-column.

    Не создаём огромный DataFrame из True/False
    размером rows × columns.
    """

    if len(df.columns) == 0:
        return 0.0


    max_missing_rate = 0.0


    for column in df.columns:

        missing_rate = float(
            df[column]
            .isna()
            .mean()
        )


        if (
            missing_rate
            >
            max_missing_rate
        ):

            max_missing_rate = (
                missing_rate
            )


    return max_missing_rate


def validate_frame(
    df: pd.DataFrame,

    required_columns: Iterable[str],

    key_columns: Iterable[str] | None = None,

    max_allowed_missing_rate: float = 0.50,

) -> ValidationReport:

    required_columns = list(
        required_columns
    )


    # =========================================================================
    # Required columns
    # =========================================================================

    missing_required = [
        column
        for column
        in required_columns

        if column
        not in df.columns
    ]


    # =========================================================================
    # Duplicate business keys
    # =========================================================================

    duplicate_key_rows = 0


    if key_columns:

        key_columns = list(
            key_columns
        )


        if all(
            column in df.columns
            for column
            in key_columns
        ):

            duplicate_key_rows = int(
                df.duplicated(
                    subset=key_columns,
                    keep=False,
                )
                .sum()
            )


    # =========================================================================
    # +/- infinity
    # =========================================================================

    numeric_inf_values = (
        _count_infinite_values_memory_safe(
            df
        )
    )


    # =========================================================================
    # Missing values
    # =========================================================================

    max_missing_rate = (
        _max_missing_rate_memory_safe(
            df
        )
    )


    # =========================================================================
    # Final status
    # =========================================================================

    passed = (
        len(df) > 0

        and not missing_required

        and duplicate_key_rows == 0

        and numeric_inf_values == 0

        and (
            max_missing_rate
            <=
            max_allowed_missing_rate
        )
    )


    report = ValidationReport(
        rows=len(df),

        columns=len(
            df.columns
        ),

        missing_required_columns=(
            missing_required
        ),

        duplicate_key_rows=(
            duplicate_key_rows
        ),

        numeric_inf_values=(
            numeric_inf_values
        ),

        max_column_missing_rate=(
            max_missing_rate
        ),

        passed=passed,
    )


    if not passed:

        raise DataValidationError(
            "Data validation failed:\n"
            f"{report.to_dict()}"
        )


    return report


def enforce_categorical_schema(
    df: pd.DataFrame,

    categorical_columns: Iterable[str],

) -> pd.DataFrame:

    df = df.copy()


    for column in categorical_columns:

        if column not in df.columns:

            raise DataValidationError(
                "Categorical column "
                f"is missing: {column}"
            )


        if not isinstance(
            df[column].dtype,
            pd.CategoricalDtype,
        ):

            df[column] = (
                df[column]
                .astype("category")
            )


    return df