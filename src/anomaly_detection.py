import pandas as pd
from sklearn.ensemble import IsolationForest

# Load dataset
data = pd.read_csv(
    "data/household_power_consumption.txt",
    sep=";",
    low_memory=False
)

data["Global_active_power"] = pd.to_numeric(
    data["Global_active_power"], errors="coerce"
)

data = data.dropna(subset=["Global_active_power"])

series = data[["Global_active_power"]].head(50000)

# Train anomaly detector
model = IsolationForest(contamination=0.01)

series["anomaly"] = model.fit_predict(series)

# Show anomalies
anomalies = series[series["anomaly"] == -1]

print("Number of anomalies detected:", len(anomalies))
print(anomalies.head())