# ============================================================
# ECOX ENERGY AI BACKEND
# Full Working Prototype: Demand Forecast + Solar + AI Recs
# ============================================================

import pandas as pd
import numpy as np
from prophet import Prophet
import json

print("Starting EcoX AI Backend...")

# ============================================================
# 1. LOAD CONFIG
# ============================================================

with open("config.json") as f:
    cfg = json.load(f)

FORECAST_HORIZON = cfg.get("forecast_horizon", 24)
GRID_RATE = cfg.get("grid_rate", 0.218)
EF = cfg.get("emission_factor", 0.6)

# ============================================================
# 2. LOAD HOUSEHOLD ENERGY DATA
# ============================================================

filename = "household_power_consumption.txt"
df = pd.read_csv(filename, sep=';', low_memory=False)
df = df.replace("?", np.nan)

cols = ['Global_active_power','Global_reactive_power','Voltage','Global_intensity',
        'Sub_metering_1','Sub_metering_2','Sub_metering_3']
for c in cols:
    df[c] = pd.to_numeric(df[c], errors='coerce')

df['Datetime'] = pd.to_datetime(df['Date'] + " " + df['Time'], dayfirst=True, errors='coerce')
df = df.dropna(subset=['Datetime'])
df = df.set_index('Datetime').sort_index()

print("Data loaded. Example:")
print(df.head())

# ============================================================
# 3. RESAMPLE TO HOURLY ENERGY USAGE
# ============================================================

hourly = df['Global_active_power'].resample('h').mean()
hourly = hourly.ffill()
df_hourly = pd.DataFrame({'demand_kWh': hourly})

print("\nHourly data sample:")
print(df_hourly.head())

# ============================================================
# 4. TRAIN PROPHET FORECASTER
# ============================================================

df_prophet = df_hourly.reset_index().rename(columns={"Datetime": "ds", "demand_kWh": "y"})
model = Prophet(daily_seasonality=True, weekly_seasonality=True)
model.fit(df_prophet)

future = model.make_future_dataframe(periods=FORECAST_HORIZON, freq='H')
forecast = model.predict(future)
df_forecast = forecast[['ds', 'yhat']].rename(columns={'ds':'timestamp', 'yhat':'forecast_kWh'})

# ============================================================
# 5. GENERATE SAMPLE SOLAR SUPPLY DATA
# ============================================================

def generate_solar_power(n):
    solar = []
    for i in range(n):
        hour = df_forecast['timestamp'].iloc[i].hour
        if 8 <= hour <= 18:
            peak = np.exp(-(hour-13)**2/10) * 5
        else:
            peak = 0
        solar.append(peak)
    return solar

df_forecast['solar_kWh'] = generate_solar_power(len(df_forecast))

# ============================================================
# 6. AI RECOMMENDATION ENGINE
# ============================================================

def get_recommendation(demand, solar):
    if solar > demand:
        return "Excess solar available → Recommended: Charge EVs, run AC/chillers now, store energy in battery."
    else:
        return "High demand vs low solar → Recommended: Shift heavy loads to off-peak hours and limit non-essential usage."

df_forecast["recommendation"] = [
    get_recommendation(d, s)
    for d, s in zip(df_forecast['forecast_kWh'], df_forecast['solar_kWh'])
]

# ============================================================
# 7. IMPACT METRICS
# ============================================================

total_demand = df_forecast['forecast_kWh'].sum()
solar_used = df_forecast['solar_kWh'].sum()
solar_pct = (solar_used / total_demand) * 100 if total_demand > 0 else 0
co2_baseline = total_demand * EF
co2_optimized = (total_demand - solar_used) * EF
co2_saved = co2_baseline - co2_optimized

df_forecast['solar_utilization_pct'] = solar_pct
df_forecast['co2_avoided_kg'] = co2_saved

# ============================================================
# 8. SAVE OUTPUT AS JSON
# ============================================================

output_file = "ecoX_output.json"
df_forecast.to_json(output_file, orient="records")

print(f"\nSaved output to {output_file}")
print("\nSample output record:")
print(df_forecast.head(3))
print("\nBackend completeeeeed!")