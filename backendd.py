#-------------------------------------------------
# AI-Based AQI Forecasting Framework
#-------------------------------------------------
#-PM2.5 Vs PM10 plot
#-PM2.5 as a target pactual vs prediction plot
#-Pollution anomaly detection
#-AQI actual vs prediction plot
#-AQI categorization plot
#-Citywise AQI vs temp plot
#-citywise comparison plot(AQI,temp,humidity,pm2.5)
#-User prediction

import matplotlib 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import numpy as np
from sklearn.ensemble import RandomForestRegressor

df = pd.read_excel("Indian Urban Air Quality and Health Impact 2019-2024.xlsx")

print(df.head())
print(df.columns)
#handling missing values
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

plt.figure(figsize=(12,5))
plt.plot(df['PM25'], label='PM2.5')
plt.plot(df['PM10'], label='PM10')
plt.legend()
plt.title("Pollution Trend")
plt.show()
plt.close()

#Feature Engineering-create lag features
df['PM25_lag1'] = df['PM25'].shift(1)
df['PM25_lag2'] = df['PM25'].shift(2)
df['PM25_lag3'] = df['PM25'].shift(3)

df['PM25_roll3'] = df['PM25'].rolling(3).mean()

df.dropna(inplace=True)

#Random forwst prediction model
features = [
    'PM10','NO2','CO','SO2','O3',
    'Temperature','Humidity','WindSpeed',
    'Rainfall','Pressure',
    'VehicleCount','IndustrialIndex','PM25_lag1','PM25_lag2','PM25_lag3','PM25_roll3'
]


target = 'PM25'
#Train-Test split data(Time series)
train_size = int(len(df) * 0.8)

train = df.iloc[:train_size]
test = df.iloc[train_size:]

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

#Random forest
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("RMSE:", rmse)
print("R2 Score:", r2)

import joblib
joblib.dump(model, "pm25_model.pkl")
print("PM2.5 model saved!")

# Visualization: Actual vs Predicted PM2.5
plt.figure(figsize=(12,5))

plt.plot(y_test.values, label='Actual PM2.5', linewidth=2)
plt.plot(predictions, label='Predicted PM2.5', linewidth=2)

plt.xlabel("Test Data Index")
plt.ylabel("PM2.5 Concentration")
plt.title("Actual vs Predicted PM2.5 Concentration")
plt.legend()

plt.tight_layout()
plt.show()
plt.close()


#anomaly detection-for better graphs
from sklearn.ensemble import IsolationForest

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
plt.close()

#AQI
df['aqi_lag1'] = df['AQI'].shift(1)
df['aqi_lag2'] = df['AQI'].shift(2)
df['aqi_lag3'] = df['AQI'].shift(3)

df['aqi_roll3'] = df['AQI'].rolling(3).mean()

df.dropna(inplace=True)
features = [
    'PM25','PM10','NO2','CO','SO2','O3',
    'Temperature','Humidity','WindSpeed',
    'Rainfall','Pressure',
    'VehicleCount','IndustrialIndex','aqi_lag1','aqi_lag2','aqi_lag3','aqi_roll3'
]


target = 'AQI'

#Train-Test split data(Time series)
train_size = int(len(df) * 0.8)

train = df.iloc[:train_size]
test = df.iloc[train_size:]

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

#Random forest
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

joblib.dump(model, "aqi_model.pkl")
print("AQI model saved!")

#visualization
plt.figure(figsize=(12,5))

plt.plot(y_test.values, label='Actual AQI', linewidth=2)
plt.plot(predictions, label='Predicted AQI', linewidth=2)

plt.xlabel("Test Data Index")
plt.ylabel("AQI")
plt.title("Actual vs Predicted AQI (Random Forest)")
plt.legend()
plt.tight_layout()
plt.show()
plt.close()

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
predicted_categories = [aqi_category(val) for val in predictions]

print("\nSample Predicted AQI Categories:")
print(predicted_categories[:10])

import seaborn as sns

plt.figure(figsize=(8,4))
sns.countplot(x='AQI_Category', data=df)
plt.title("Distribution of AQI Categories")
plt.xticks(rotation=45)
plt.show()
plt.close()

#city-wise comparison
city_group = df.groupby('City')[[
    'AQI', 'Temperature', 'Humidity', 'PM25'
]].mean().reset_index()

print(city_group.head())

#-aqi vs temp
plt.figure(figsize=(10,6))

for city in city_group['City']:
    city_data = city_group[city_group['City'] == city]
    plt.scatter(city_data['Temperature'], city_data['AQI'], label=city)

plt.xlabel("Average Temperature")
plt.ylabel("Average AQI")
plt.title("City-wise AQI vs Temperature Comparison")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()
plt.close()

#multiple parameter comparison
city_group.set_index('City')[['AQI','Temperature','Humidity','PM25']].plot(
    kind='bar',
    figsize=(12,6)
)

plt.title("City-wise Comparison of AQI, Temperature, Humidity & PM2.5")
plt.ylabel("Average Values")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
plt.close()

#USER PREDICTION
from sklearn.linear_model import LinearRegression
model = LinearRegression()
X = df[['AQI']]
Y = df[['Temperature', 'Humidity', 'Rainfall']]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)
model.fit(X_train, y_train)

def calculate_health_score(aqi):
    max_aqi = 500  # Standard AQI upper bound
    score = 100 - (aqi / max_aqi) * 100
    return max(0, min(100, score))

user_aqi = float(input("Enter AQI value: "))
input_data = [[user_aqi]]
predicted_values = model.predict(input_data)

pred_temp = predicted_values[0][0]
pred_humidity = predicted_values[0][1]
pred_rainfall = predicted_values[0][2]

# Calculate health score
health_score = calculate_health_score(user_aqi)

print("\n--- Prediction Results ---")
print(f"Predicted Temperature: {pred_temp:.2f} °C")
print(f"Predicted Humidity: {pred_humidity:.2f} %")
print(f"Predicted Rainfall: {pred_rainfall:.2f} mm")
print(f"Health Score: {health_score:.2f} / 100")

# ---------------------------------
# SAVE PROCESSED DATA FOR STREAMLIT
# ---------------------------------

# Ensure AQI Category exists
df['AQI_Category'] = df['AQI'].apply(aqi_category)

# Keep only required columns for app
required_columns = [
    'PM25', 'PM10', 'NO2', 'CO', 'SO2', 'O3',
    'Temperature', 'Humidity', 'WindSpeed',
    'Rainfall', 'Pressure',
    'VehicleCount', 'IndustrialIndex',
    'AQI', 'AQI_Category', 'City',
    'PM25_lag1'
]

# Filter dataset
processed_df = df[required_columns]

# Save to CSV (used by Streamlit)
processed_df.to_csv("processed_pollution_data.csv", index=False)

print("✅ processed_pollution_data.csv created successfully!")