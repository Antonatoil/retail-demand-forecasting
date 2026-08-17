$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$TotalRoot = Split-Path -Parent $ProjectRoot
$Source = Join-Path $TotalRoot "Retail Demand Forecasting.ipynb"
$Destination = Join-Path $ProjectRoot "notebooks\Retail Demand Forecasting.ipynb"

if (-not (Test-Path $Source)) {
    throw "Notebook not found: $Source"
}
Copy-Item $Source $Destination -Force
Write-Host "Copied notebook to: $Destination"
