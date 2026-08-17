from retail_forecasting.training import train_production_model

if __name__ == "__main__":
    result = train_production_model()
    print("Production model trained.")
    print(result)
