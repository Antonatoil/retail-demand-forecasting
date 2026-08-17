from retail_forecasting.monitor_runner import run_monitoring

if __name__ == "__main__":
    report = run_monitoring()
    print("Monitoring completed.")
    print(report)
