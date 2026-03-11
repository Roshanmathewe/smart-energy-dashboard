import pandas as pd

# Load dataset
data = pd.read_csv(
    "data/household_power_consumption.txt",
    sep=';',
    low_memory=False
)

# Combine Date and Time columns
data['Datetime'] = pd.to_datetime(data['Date'] + ' ' + data['Time'],
                                  format='%d/%m/%Y %H:%M:%S',
                                  errors='coerce')

# Convert energy column to numeric
data['Global_active_power'] = pd.to_numeric(
    data['Global_active_power'], errors='coerce'
)

# Drop missing values
data = data.dropna(subset=['Datetime','Global_active_power'])

# Set datetime as index
data = data.set_index('Datetime')

# Create hourly average
hourly_data = data['Global_active_power'].resample('h').mean()

print(hourly_data.head())