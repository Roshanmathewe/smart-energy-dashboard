import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
data = pd.read_csv(
    "data/household_power_consumption.txt",
    sep=";",
    low_memory=False
)

data["Global_active_power"] = pd.to_numeric(
    data["Global_active_power"], errors="coerce"
)

data = data.dropna(subset=["Global_active_power"])

series = data["Global_active_power"].values
series = series[:50000]

# Create lag features
X = []
y = []

lag = 5

for i in range(lag, len(series)):
    X.append(series[i-lag:i])
    y.append(series[i])

X = np.array(X)
y = np.array(y)

# Train-test split
split = int(len(X)*0.8)

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Random Forest
rf = RandomForestRegressor(n_estimators=10)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# Metrics
print("Linear Regression MAE:", mean_absolute_error(y_test, lr_pred))
print("Linear Regression RMSE:", np.sqrt(mean_squared_error(y_test, lr_pred)))

print("\nRandom Forest MAE:", mean_absolute_error(y_test, rf_pred))
print("Random Forest RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))