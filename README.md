AI-Based Energy Consumption Forecasting and Carbon Emission Analysis Using Machine Learning
Project Overview
This project analyzes **household energy consumption data** using **Machine Learning** and provides insights through an interactive **Streamlit dashboard**.
The system detects abnormal energy usage patterns, estimates carbon emissions, and visualizes electricity consumption trends.
Features
* Interactive **Energy Consumption Dashboard**
* Energy Usage Trend Visualization**
* **Machine Learning Anomaly Detection** using Isolation Forest
* **Carbon Emission Estimation**
* **Interactive Controls** for anomaly sensitivity and data range
* Dynamic graphs using **Plotly**

Machine Learning Used

* **Isolation Forest Algorithm**
* Used to detect **unusual energy consumption patterns**

Project Structure

```
smart-energy-dashboard
│
├── data
│   └── household_power_consumption.txt
│
├── src
│   ├── anomaly_detection.py
│   ├── carbon_estimator.py
│   ├── energy_forecast.py
│   ├── load_energy_data.py
│   ├── model_comparison.py
│   └── prepare_timeseries.py
│
├── streamlit_app.py
├── dataset_notes.txt
├── ideas_log.txt
└── README.md
```

Dataset

Dataset used:
**Household Electric Power Consumption Dataset**

It contains measurements of electric power consumption in one household over several years.

Main features include:

* Global Active Power
* Voltage
* Global Intensity
* Sub-metering values

Installation

Clone the repository:

```bash
git clone https://github.com/Roshanmathewe/smart-energy-dashboard.git
```

Navigate to the project folder:

```bash
cd smart-energy-dashboard
```

Install required libraries:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run streamlit_app.py
```

## 📷 Dashboard Preview

The dashboard provides:

* Energy usage visualization
* Anomaly detection results
* Carbon emission estimation
* Interactive controls

 Carbon Emission Calculation

Carbon emissions are estimated using the formula:

```
CO₂ Emission = Energy Consumption × Emission Factor
```

Where:

* Emission factor ≈ **0.4 kg CO₂ per kWh**
Future Improvements

* Energy consumption **forecasting using LSTM**
* Smart **energy recommendation system**
* Real-time **IoT energy monitoring**
* Advanced anomaly detection models
 Author

**Roshan Mathew E**

GitHub:
https://github.com/Roshanmathewe
