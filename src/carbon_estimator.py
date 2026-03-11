import pandas as pd

# Approximate emission factor
# 0.92 kg CO2 per kWh (average fossil electricity)
EMISSION_FACTOR = 0.92

# Load dataset
data = pd.read_csv(
    "data/household_power_consumption.txt",
    sep=";",
    low_memory=False
)

# Prepare data
data["Global_active_power"] = pd.to_numeric(
    data["Global_active_power"], errors="coerce"
)

data = data.dropna(subset=["Global_active_power"])

# Calculate carbon emission
data["CO2_kg"] = data["Global_active_power"] * EMISSION_FACTOR

# Show sample
print(data[["Global_active_power", "CO2_kg"]].head())

# Total emission
total_emission = data["CO2_kg"].sum()

print("\nEstimated Total CO2 Emission (kg):", total_emission)