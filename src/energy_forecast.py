import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# Load dataset
data = pd.read_csv(
    "data/household_power_consumption.txt",
    sep=';',
    low_memory=False
)

# Prepare datetime
data['Datetime'] = pd.to_datetime(
    data['Date'] + ' ' + data['Time'],
    format='%d/%m/%Y %H:%M:%S',
    errors='coerce'
)

data['Global_active_power'] = pd.to_numeric(
    data['Global_active_power'], errors='coerce'
)

data = data.dropna(subset=['Datetime','Global_active_power'])
data = data.set_index('Datetime')

# Create hourly data
hourly_data = data['Global_active_power'].resample('h').mean()

# Train ARIMA model
model = ARIMA(hourly_data.dropna(), order=(2,1,2))
model_fit = model.fit()

# Forecast next 24 hours
forecast = model_fit.forecast(steps=24)

# Create datetime index for forecast
last_time = hourly_data.dropna().index[-1]
forecast_index = pd.date_range(start=last_time, periods=25, freq='h')[1:]

forecast_series = pd.Series(forecast.values, index=forecast_index)

# Plot results
hourly_data.tail(200).plot(label="Actual")
forecast_series.plot(label="Forecast")

plt.legend()
plt.title("Energy Consumption Forecast")
plt.savefig("results/energy_forecast.png")
plt.show()