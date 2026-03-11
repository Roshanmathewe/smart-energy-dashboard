import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import IsolationForest

st.title("⚡ Smart Energy Consumption Dashboard")
st.write("Machine Learning analysis of household energy consumption")

# ---------------- Project Description ----------------
st.markdown("""
### 🔎 Project Overview
This dashboard analyzes **household electricity consumption** using **machine learning techniques**.

Features:
- 📊 Interactive energy visualization
- 🚨 Machine learning anomaly detection
- ⚡ Energy usage analytics
- 🌍 Carbon emission estimation
- ⬇ Download anomaly reports

Goal: Identify unusual electricity consumption patterns and understand energy usage behavior.
""")

# ---------------- Load dataset ----------------
df = pd.read_csv(
    "data/household_power_consumption.txt",
    sep=";",
    low_memory=False,
    na_values="?"
)

# Clean column names
df.columns = df.columns.str.strip()

# Convert energy column to numeric
df["Global_active_power"] = pd.to_numeric(df["Global_active_power"], errors="coerce")

# ---------------- Create DateTime column ----------------
df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True,
    errors="coerce"
)

# Remove missing values
df = df.dropna(subset=["Global_active_power", "Datetime"])

# ---------------- Sidebar ----------------
st.sidebar.header("Dashboard Controls")

rows = st.sidebar.slider("Select number of rows", 100, 5000, 1000)

contamination = st.sidebar.slider(
    "Anomaly Sensitivity",
    0.001,
    0.1,
    0.01
)

data = df.head(rows)

# ---------------- Dataset Preview ----------------
st.subheader("📊 Dataset Preview")
st.dataframe(data.head())

# ---------------- Energy Graph ----------------
st.subheader("📈 Energy Consumption Over Time")

fig = px.line(
    data,
    x="Datetime",
    y="Global_active_power",
    title="Energy Usage Over Time"
)

st.plotly_chart(fig)

# ---------------- Average Energy ----------------
st.subheader("⚡ Average Energy Usage")

avg_energy = data["Global_active_power"].mean()

st.metric(
    label="Average Global Active Power",
    value=round(avg_energy, 2)
)

# ---------------- ML Anomaly Detection ----------------
st.subheader("🚨 ML Anomaly Detection")

model = IsolationForest(contamination=contamination)

data["anomaly"] = model.fit_predict(
    data[["Global_active_power"]]
)

anomalies = data[data["anomaly"] == -1]

st.write("Detected anomalies:", len(anomalies))

fig2 = px.scatter(
    data,
    x="Datetime",
    y="Global_active_power",
    color="anomaly",
    title="Energy Anomaly Detection"
)

st.plotly_chart(fig2)

# ---------------- Download Anomaly Data ----------------
st.download_button(
    label="⬇ Download Anomaly Data",
    data=anomalies.to_csv(index=False),
    file_name="energy_anomalies.csv",
    mime="text/csv"
)

# ---------------- Carbon Estimation ----------------
st.subheader("🌍 Estimated Carbon Emission")

carbon = avg_energy * 0.4

st.metric(
    label="Estimated CO₂ Emission",
    value=str(round(carbon, 2)) + " kg"
)