import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv(
    "data/household_power_consumption.txt",
    sep=';',
    low_memory=False
)

# Show first rows
print(data.head())

# Convert Global_active_power to numeric
data['Global_active_power'] = pd.to_numeric(
    data['Global_active_power'], errors='coerce'
)

# Plot energy usage
plt.title("Energy Consumption Sample")
plt.xlabel("Time Index")
plt.ylabel("Global Active Power")

# Save graph
plt.savefig("results/energy_consumption_sample.png")

plt.show()