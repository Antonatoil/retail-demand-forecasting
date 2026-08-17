from retail_forecasting.config import load_config, resolve_path
from retail_forecasting.io import read_json, read_parquet
from retail_forecasting.validation import validate_frame

if __name__ == "__main__":
    cfg = load_config()
    schema = read_json(resolve_path(cfg, "feature_schema"))
    df = read_parquet(resolve_path(cfg, "inference_data"))
    report = validate_frame(
        df,
        required_columns=["date", "store_nbr", "item_nbr", *schema["features"]],
        key_columns=["date", "store_nbr", "item_nbr"],
    )
    print("Input validation passed.")
    print(report.to_dict())
