from retail_forecasting.inference import run_batch_forecast

if __name__ == "__main__":
    result = run_batch_forecast()
    print("Batch inference completed.")
    for key, value in result.items():
        print(f"{key}: {value}")
