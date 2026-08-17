from __future__ import annotations

import gc
from pathlib import Path

import lightgbm as lgb

import mlflow
import mlflow.lightgbm

import numpy as np
import pandas as pd

from mlflow.models import (
    infer_signature,
)


from .config import (
    load_config,
    mlflow_tracking_uri,
    resolve_path,
)

from .io import (
    read_json,
    write_json,
)

from .metrics import (
    forecast_metrics,
)

from .monitoring import (
    build_reference_profile,
)

from .validation import (
    enforce_categorical_schema,
    validate_frame,
)


# =============================================================================
# Custom WMAPE for LightGBM early stopping
# =============================================================================

def _wmape_eval(
    preds,
    dataset,
):

    actual = (
        dataset.get_label()
    )


    preds = np.clip(
        preds,
        0,
        None,
    )


    denominator = (
        np.abs(
            actual
        )
        .sum()
    )


    value = (
        np.abs(
            actual
            -
            preds
        )
        .sum()
        /
        denominator
        if denominator
        else np.nan
    )


    return (
        "wmape",
        float(value),
        False,
    )


# =============================================================================
# Unicode-safe LightGBM model save
# =============================================================================

def _unicode_safe_save(
    model: lgb.Booster,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    path.write_text(
        model.model_to_string(
            num_iteration=(
                model.current_iteration()
            )
        ),

        encoding="utf-8",
    )


# =============================================================================
# Production training
# =============================================================================

def train_production_model(
    config_path: str | Path | None = None,
) -> dict:

    cfg = load_config(
        config_path
    )


    # =========================================================================
    # Feature contract
    # =========================================================================

    schema = read_json(
        resolve_path(
            cfg,
            "feature_schema",
        )
    )


    features = list(
        schema["features"]
    )


    categorical = list(
        schema[
            "categorical_features"
        ]
    )


    target = (
        schema["target"]
    )


    horizon = int(
        cfg["model"][
            "horizon_days"
        ]
    )


    training_window_days = int(
        cfg["model"][
            "training_window_days"
        ]
    )


    validation_days = int(
        cfg["model"][
            "validation_days"
        ]
    )


    # =========================================================================
    # IMPORTANT:
    #
    # Latest permitted training origin was already calculated
    # by the research notebook so that its H-day target is fully
    # observable by the historical cutoff.
    # =========================================================================

    latest_origin = pd.Timestamp(
        schema[
            "latest_training_origin"
        ]
    )


    window_start = (
        latest_origin
        -
        pd.Timedelta(
            days=(
                training_window_days
                -
                1
            )
        )
    )


    print(
        "Training origin window:"
    )

    print(
        window_start.date(),
        "→",
        latest_origin.date(),
    )


    print(
        "Window days:",
        training_window_days,
    )


    # =========================================================================
    # Read ONLY required columns and ONLY the 180-day window.
    #
    # Это ключевое memory optimisation.
    # =========================================================================

    training_path = (
        resolve_path(
            cfg,
            "training_data",
        )
    )


    parquet_columns = list(
        dict.fromkeys(
            [
                "date",
                "store_nbr",
                "item_nbr",
                target,
            ]
            +
            features
        )
    )


    print()
    print(
        "Loading filtered "
        "training Parquet..."
    )


    df = pd.read_parquet(
        training_path,

        columns=(
            parquet_columns
        ),

        filters=[
            (
                "date",
                ">=",
                window_start,
            ),

            (
                "date",
                "<=",
                latest_origin,
            ),
        ],
    )


    df["date"] = (
        pd.to_datetime(
            df["date"]
        )
    )


    print(
        "Loaded rows:",
        f"{len(df):,}",
    )


    print(
        "Loaded columns:",
        len(
            df.columns
        ),
    )


    memory_gb = (
        df.memory_usage(
            deep=True
        )
        .sum()
        /
        1024**3
    )


    print(
        "DataFrame memory:",
        f"{memory_gb:.2f} GB",
    )


    # =========================================================================
    # Validation
    # =========================================================================

    print()
    print(
        "Validating training data..."
    )


    validation_report = (
        validate_frame(
            df,

            required_columns=[
                "date",
                target,
                *features,
            ],

            key_columns=[
                "date",
                "store_nbr",
                "item_nbr",
            ],
        )
    )


    print(
        "Validation passed."
    )


    print(
        validation_report.to_dict()
    )


    # =========================================================================
    # Restore categorical schema
    # =========================================================================

    df = (
        enforce_categorical_schema(
            df,
            categorical,
        )
    )


    # =========================================================================
    # Purged inner temporal validation
    # =========================================================================
    #
    # Full production origin window:
    #
    # [---------------- 180 days ----------------]
    #
    # Inner validation:
    #                        [---- 28 days ----]
    #
    # Purge:
    #                  <- H days ->
    #
    # Target windows from inner train therefore cannot
    # overlap the validation-origin period.
    # =========================================================================

    inner_validation_end = (
        latest_origin
    )


    inner_validation_start = (
        inner_validation_end
        -
        pd.Timedelta(
            days=(
                validation_days
                -
                1
            )
        )
    )


    inner_training_end = (
        inner_validation_start
        -
        pd.Timedelta(
            days=horizon
        )
    )


    train_mask = (
        df["date"]
        .between(
            window_start,
            inner_training_end,
        )
    )


    validation_mask = (
        df["date"]
        .between(
            inner_validation_start,
            inner_validation_end,
        )
    )


    if not train_mask.any():

        raise ValueError(
            "Inner training split "
            "is empty."
        )


    if not validation_mask.any():

        raise ValueError(
            "Inner validation split "
            "is empty."
        )


    print()
    print(
        "Temporal split:"
    )


    print(
        "Inner train:",
        window_start.date(),
        "→",
        inner_training_end.date(),
    )


    print(
        "Purge:",
        (
            inner_training_end
            +
            pd.Timedelta(days=1)
        ).date(),
        "→",
        (
            inner_validation_start
            -
            pd.Timedelta(days=1)
        ).date(),
    )


    print(
        "Inner validation:",
        inner_validation_start.date(),
        "→",
        inner_validation_end.date(),
    )


    print(
        "Inner train rows:",
        f"{int(train_mask.sum()):,}",
    )


    print(
        "Inner validation rows:",
        f"{int(validation_mask.sum()):,}",
    )


    # =========================================================================
    # Build LightGBM inner datasets
    # =========================================================================

    X_train = (
        df.loc[
            train_mask,
            features,
        ]
    )


    y_train = (
        df.loc[
            train_mask,
            target,
        ]
        .astype(
            "float32"
        )
    )


    X_val = (
        df.loc[
            validation_mask,
            features,
        ]
    )


    y_val = (
        df.loc[
            validation_mask,
            target,
        ]
        .astype(
            "float32"
        )
    )


    categorical_present = [
        column
        for column
        in categorical

        if column
        in features
    ]


    train_set = lgb.Dataset(
        X_train,

        label=y_train,

        categorical_feature=(
            categorical_present
        ),

        free_raw_data=True,
    )


    val_set = lgb.Dataset(
        X_val,

        label=y_val,

        categorical_feature=(
            categorical_present
        ),

        reference=train_set,

        free_raw_data=True,
    )


    # =========================================================================
    # Model parameters
    # =========================================================================

    params = dict(
        cfg["model"][
            "params"
        ]
    )


    # =========================================================================
    # MLflow
    # =========================================================================

    mlflow.set_tracking_uri(
        mlflow_tracking_uri(
            cfg
        )
    )


    mlflow.set_experiment(
        cfg["mlflow"][
            "experiment_name"
        ]
    )


    # =========================================================================
    # Training run
    # =========================================================================

    with mlflow.start_run(
        run_name=(
            "fresh_lgbm_7d_"
            "production_candidate"
        )
    ) as run:

        mlflow.log_params(
            {
                "horizon_days": (
                    horizon
                ),

                "training_window_days": (
                    training_window_days
                ),

                "validation_days": (
                    validation_days
                ),

                "window_start": str(
                    window_start.date()
                ),

                "latest_origin": str(
                    latest_origin.date()
                ),

                "inner_training_end": str(
                    inner_training_end.date()
                ),

                "inner_validation_start": str(
                    inner_validation_start.date()
                ),

                **{
                    f"lgb_{key}": value

                    for key, value
                    in params.items()

                    if isinstance(
                        value,
                        (
                            str,
                            int,
                            float,
                            bool,
                        ),
                    )
                },
            }
        )


        # =====================================================================
        # Early stopping
        # =====================================================================

        print()
        print(
            "Training LightGBM "
            "with early stopping..."
        )


        early_model = lgb.train(
            params=params,

            train_set=train_set,

            num_boost_round=int(
                cfg["model"][
                    "num_boost_round"
                ]
            ),

            valid_sets=[
                val_set
            ],

            valid_names=[
                "validation"
            ],

            feval=_wmape_eval,

            callbacks=[
                lgb.early_stopping(
                    stopping_rounds=int(
                        cfg["model"][
                            "early_stopping_rounds"
                        ]
                    ),

                    verbose=True,
                ),
            ],
        )


        best_iteration = int(
            early_model.best_iteration
        )


        # =====================================================================
        # Validation prediction
        # =====================================================================

        val_pred = np.clip(
            early_model.predict(
                X_val,

                num_iteration=(
                    best_iteration
                ),
            ),

            0,
            None,
        )


        metrics = (
            forecast_metrics(
                y_val.to_numpy(),
                val_pred,
            )
        )


        print()
        print(
            "Validation metrics:"
        )


        for (
            metric_name,
            metric_value,
        ) in metrics.items():

            print(
                f"{metric_name}: "
                f"{metric_value:.6f}"
            )


            if np.isfinite(
                metric_value
            ):

                mlflow.log_metric(
                    metric_name,
                    float(
                        metric_value
                    ),
                )


        mlflow.log_metric(
            "best_iteration",
            best_iteration,
        )


        # =====================================================================
        # Free inner-validation memory BEFORE final refit
        # =====================================================================

        del (
            X_train,
            y_train,
            X_val,
            y_val,
            train_set,
            val_set,
            early_model,
            val_pred,
        )


        gc.collect()


        # =====================================================================
        # Final refit on the complete 180-day origin window
        # =====================================================================

        print()
        print(
            "Refitting production "
            "model on full "
            "180-day window..."
        )


        X_full = (
            df[
                features
            ]
        )


        y_full = (
            df[
                target
            ]
            .astype(
                "float32"
            )
        )


        full_set = lgb.Dataset(
            X_full,

            label=y_full,

            categorical_feature=(
                categorical_present
            ),

            free_raw_data=True,
        )


        final_model = lgb.train(
            params=params,

            train_set=full_set,

            num_boost_round=(
                best_iteration
            ),
        )


        # =====================================================================
        # Local LightGBM artifact
        # =====================================================================

        local_model_path = (
            resolve_path(
                cfg,
                "local_model",
            )
        )


        _unicode_safe_save(
            final_model,
            local_model_path,
        )


        # =====================================================================
        # Feature importance
        # =====================================================================

        importance = pd.DataFrame(
            {
                "feature": (
                    features
                ),

                "gain": (
                    final_model
                    .feature_importance(
                        importance_type=(
                            "gain"
                        )
                    )
                ),

                "split": (
                    final_model
                    .feature_importance(
                        importance_type=(
                            "split"
                        )
                    )
                ),
            }
        )


        total_gain = (
            importance[
                "gain"
            ]
            .sum()
        )


        if total_gain > 0:

            importance[
                "gain_pct"
            ] = (
                importance[
                    "gain"
                ]
                /
                total_gain
                *
                100
            )


        importance = (
            importance
            .sort_values(
                "gain",
                ascending=False,
            )
            .reset_index(
                drop=True
            )
        )


        importance_path = (
            local_model_path
            .parent
            /
            "feature_importance.csv"
        )


        importance.to_csv(
            importance_path,
            index=False,
        )


        mlflow.log_artifact(
            str(
                importance_path
            ),

            artifact_path=(
                "reports"
            ),
        )


        # =====================================================================
        # MLflow model
        # =====================================================================

        sample = (
            df[
                features
            ]
            .head(
                min(
                    100,
                    len(df),
                )
            )
            .copy()
        )


        sample_prediction = (
            final_model.predict(
                sample
            )
        )


        signature = (
            infer_signature(
                sample,
                sample_prediction,
            )
        )


        mlflow.lightgbm.log_model(
            final_model,

            name="model",

            signature=signature,

            input_example=(
                sample.head(5)
            ),
        )


        # =====================================================================
        # Drift reference profile
        # =====================================================================

        monitored_features = (
            cfg["monitoring"][
                "features"
            ]
        )


        profile = (
            build_reference_profile(
                df,

                features=(
                    monitored_features
                ),

                bins=int(
                    cfg["monitoring"][
                        "profile_bins"
                    ]
                ),
            )
        )


        profile_path = (
            resolve_path(
                cfg,
                "reference_profile",
            )
        )


        write_json(
            profile,
            profile_path,
        )


        mlflow.log_artifact(
            str(
                profile_path
            ),

            artifact_path=(
                "monitoring"
            ),
        )


        # =====================================================================
        # Production model pointer
        # =====================================================================

        metadata = {
            "run_id": (
                run.info.run_id
            ),

            "model_uri": (
                f"runs:/"
                f"{run.info.run_id}"
                f"/model"
            ),

            "best_iteration": (
                best_iteration
            ),

            "features": (
                features
            ),

            "categorical_features": (
                categorical
            ),

            "target": (
                target
            ),

            "horizon_days": (
                horizon
            ),

            "training_window_days": (
                training_window_days
            ),

            "window_start": str(
                window_start.date()
            ),

            "latest_training_origin": str(
                latest_origin.date()
            ),

            "validation_metrics": (
                metrics
            ),
        }


        pointer_path = (
            resolve_path(
                cfg,
                "production_pointer",
            )
        )


        write_json(
            metadata,
            pointer_path,
        )


        mlflow.log_dict(
            metadata,
            "production_metadata.json",
        )


        print()
        print(
            "MLflow run ID:",
            run.info.run_id,
        )


        print(
            "Production pointer:",
            pointer_path,
        )


    # =========================================================================
    # Cleanup
    # =========================================================================

    del (
        df,
        X_full,
        y_full,
        full_set,
        final_model,
    )


    gc.collect()


    return metadata