import matplotlib
matplotlib.use('TkAgg')

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.metrics import mean_squared_error, r2_score

# ==============================
# LOAD DATA
# ==============================

df = pd.read_excel("Indian Urban Air Quality and Health Impact 2019-2024.xlsx")

print(df.head())
print(df.columns)

# ==============================
# HANDLE MISSING VALUES
# ==============================

print(df.isnull().sum())
df = df.dropna()

df.columns = df.columns.str.strip()

df = df.rename(columns={
    'PM2.5': 'PM25',
    'Temperature (°C)': 'Temperature',
    'Humidity (%)': 'Humidity',
    'Wind Speed (km/h)': 'WindSpeed',
    'Rainfall (mm)': 'Rainfall',
    'Pressure (hPa)': 'Pressure',
    'Vehicle Count': 'VehicleCount',
    'Industrial Activity Index': 'IndustrialIndex',
    'Health Impact Score': 'HealthScore'
})

# ==============================
# BASIC POLLUTION TREND GRAPH
# ==============================

plt.figure(figsize=(12,5))
plt.plot(df['PM25'], label='PM2.5')
plt.plot(df['PM10'], label='PM10')
plt.legend()
plt.title("Pollution Trend")
plt.show()

# ==============================
# FEATURE ENGINEERING (LAG + ROLLING)
# ==============================

df['PM25_lag1'] = df['PM25'].shift(1)
df['PM25_lag2'] = df['PM25'].shift(2)
df['PM25_lag3'] = df['PM25'].shift(3)

df['PM25_roll3'] = df['PM25'].rolling(3).mean()

df.dropna(inplace=True)

# ==============================
# PM2.5 PREDICTION MODEL
# ==============================

features = [
    'PM25','PM10','NO2','CO','SO2','O3',
    'Temperature','Humidity','WindSpeed',
    'Rainfall','Pressure',
    'VehicleCount','IndustrialIndex'
]

target = 'PM25'

train_size = int(len(df) * 0.8)

train = df.iloc[:train_size]
test = df.iloc[train_size:]

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

model_pm25 = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

model_pm25.fit(X_train, y_train)

predictions_pm25 = model_pm25.predict(X_test)

rmse_pm25 = np.sqrt(mean_squared_error(y_test, predictions_pm25))
r2_pm25 = r2_score(y_test, predictions_pm25)

print("PM2.5 RMSE:", rmse_pm25)
print("PM2.5 R2 Score:", r2_pm25)

# Save PM2.5 model
joblib.dump(model_pm25, "pm25_model.pkl")
print("PM2.5 model saved successfully.")

# Visualization
plt.figure(figsize=(12,5))
plt.plot(y_test.values, label='Actual PM2.5', linewidth=2)
plt.plot(predictions_pm25, label='Predicted PM2.5', linewidth=2)
plt.xlabel("Test Data Index")
plt.ylabel("PM2.5 Concentration")
plt.title("Actual vs Predicted PM2.5 Concentration")
plt.legend()
plt.tight_layout()
plt.show()

# ==============================
# ANOMALY DETECTION
# ==============================

iso = IsolationForest(contamination=0.01, random_state=42)

pollution_features = ['PM25','PM10','NO2','CO','SO2','O3']

df['anomaly'] = iso.fit_predict(df[pollution_features])

plt.figure(figsize=(12,5))
plt.plot(df['PM25'])
plt.scatter(df.index[df['anomaly'] == -1],
            df['PM25'][df['anomaly'] == -1],
            color='red')
plt.title("Pollution Anomaly Detection")
plt.show()

# ==============================
# AQI PREDICTION MODEL
# ==============================

target = 'AQI'

train_size = int(len(df) * 0.8)

train = df.iloc[:train_size]
test = df.iloc[train_size:]

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

model_aqi = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

model_aqi.fit(X_train, y_train)

predictions_aqi = model_aqi.predict(X_test)

rmse_aqi = np.sqrt(mean_squared_error(y_test, predictions_aqi))
r2_aqi = r2_score(y_test, predictions_aqi)

print("AQI RMSE:", rmse_aqi)
print("AQI R2 Score:", r2_aqi)

# Save AQI model
joblib.dump(model_aqi, "aqi_model.pkl")
print("AQI model saved successfully.")

# Visualization
plt.figure(figsize=(12,5))
plt.plot(y_test.values, label='Actual AQI', linewidth=2)
plt.plot(predictions_aqi, label='Predicted AQI', linewidth=2)
plt.xlabel("Test Data Index")
plt.ylabel("AQI")
plt.title("Actual vs Predicted AQI (Random Forest)")
plt.legend()
plt.tight_layout()
plt.show()

# ==============================
# AQI CATEGORY FUNCTION
# ==============================

def aqi_category(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"

df['AQI_Category'] = df['AQI'].apply(aqi_category)
predicted_categories = [aqi_category(val) for val in predictions_aqi]

print("\nSample Predicted AQI Categories:")
print(predicted_categories[:10])

plt.figure(figsize=(8,4))
sns.countplot(x='AQI_Category', data=df)
plt.title("Distribution of AQI Categories")
plt.xticks(rotation=45)
plt.show()

# ==============================
# SAVE PROCESSED DATASET
# ==============================

df.to_csv("processed_pollution_data.csv", index=False)
print("Processed dataset saved successfully.")

# ==============================
# CITY RANKING DATA FOR DASHBOARD
# ==============================

# Check if City column exists
if 'City' in df.columns:
    
    city_ranking = df.groupby('City')['AQI'].mean().reset_index()
    city_ranking = city_ranking.sort_values(by='AQI', ascending=False)

    city_ranking.rename(columns={'AQI': 'Average_AQI'}, inplace=True)

    city_ranking.to_csv("city_ranking.csv", index=False)

    print("City ranking dataset saved successfully.")

else:
    print("City column not found in dataset.")