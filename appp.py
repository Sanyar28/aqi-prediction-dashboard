import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(page_title="AI AQI Forecasting Dashboard", layout="wide")
st.title("🌍 AI-Based Air Quality Forecasting Dashboard")

# ---------------------------------
# Load Models
# ---------------------------------
pm25_model = joblib.load("pm25_model.pkl")
aqi_model = joblib.load("aqi_model.pkl")

# ---------------------------------
# Load Data
# ---------------------------------
df = pd.read_csv("processed_pollution_data.csv")

# ---------------------------------
# Sidebar Inputs
# ---------------------------------
st.sidebar.header("Enter Pollution Parameters")

PM25 = st.sidebar.number_input("PM2.5", 0.0)
PM10 = st.sidebar.number_input("PM10", 0.0)
NO2 = st.sidebar.number_input("NO2", 0.0)
CO = st.sidebar.number_input("CO", 0.0)
SO2 = st.sidebar.number_input("SO2", 0.0)
O3 = st.sidebar.number_input("O3", 0.0)

Temperature = st.sidebar.number_input("Temperature", 0.0)
Humidity = st.sidebar.number_input("Humidity", 0.0)
WindSpeed = st.sidebar.number_input("Wind Speed", 0.0)
Rainfall = st.sidebar.number_input("Rainfall", 0.0)
Pressure = st.sidebar.number_input("Pressure", 0.0)

VehicleCount = st.sidebar.number_input("Vehicle Count", 0.0)
IndustrialIndex = st.sidebar.number_input("Industrial Index", 0.0)

# ---------------------------------
# AQI Color Function
# ---------------------------------
def get_aqi_color(aqi):
    if aqi <= 50:
        return "green"
    elif aqi <= 100:
        return "yellow"
    elif aqi <= 200:
        return "orange"
    elif aqi <= 300:
        return "red"
    elif aqi <= 400:
        return "purple"
    else:
        return "maroon"

# ---------------------------------
# Tabs Layout
# ---------------------------------
tab1, tab2, tab3 = st.tabs(["Prediction", "Pollution Analysis", "City Comparison"])

# =================================
# TAB 1 : PREDICTION
# =================================
with tab1:

    if st.sidebar.button("Predict"):

        last_row = df.iloc[-1]

        # AQI lag features
        aqi_lag1 = last_row['AQI']
        aqi_lag2 = df.iloc[-2]['AQI']
        aqi_lag3 = df.iloc[-3]['AQI']
        aqi_roll3 = (aqi_lag1 + aqi_lag2 + aqi_lag3) / 3

        # PM2.5 input (16 features)
        pm25_input = np.array([[ 
            PM10, NO2, CO, SO2, O3,
            Temperature, Humidity, WindSpeed,
            Rainfall, Pressure,
            VehicleCount, IndustrialIndex,
            last_row['PM25'],
            df.iloc[-2]['PM25'],
            df.iloc[-3]['PM25'],
            (last_row['PM25'] + df.iloc[-2]['PM25'] + df.iloc[-3]['PM25']) / 3
        ]])

        # AQI input (17 features)
        aqi_input = np.array([[ 
            PM25, PM10, NO2, CO, SO2, O3,
            Temperature, Humidity, WindSpeed,
            Rainfall, Pressure,
            VehicleCount, IndustrialIndex,
            aqi_lag1, aqi_lag2, aqi_lag3, aqi_roll3
        ]])

        # Predictions
        pm25_prediction = pm25_model.predict(pm25_input)[0]
        aqi_prediction = aqi_model.predict(aqi_input)[0]

        # Display
        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Predicted PM2.5", f"{pm25_prediction:.2f}")
        col2.metric("Predicted AQI", f"{aqi_prediction:.2f}")

        health_score = 100 - (aqi_prediction / 500) * 100
        col3.metric("Health Score", f"{health_score:.2f}/100")

        color = get_aqi_color(aqi_prediction)

        st.markdown(
            f"<h2 style='color:{color}'>AQI Level: {aqi_prediction:.2f}</h2>",
            unsafe_allow_html=True
        )

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=aqi_prediction,
            title={'text': "AQI Gauge"},
            gauge={'axis': {'range': [0, 500]}}
        ))

        st.plotly_chart(fig)

# =================================
# TAB 2 : POLLUTION ANALYSIS
# =================================
with tab2:

    st.subheader("PM2.5 Trend")
    st.plotly_chart(px.line(df, y="PM25"))

    st.subheader("PM2.5 vs PM10")
    fig = go.Figure()
    fig.add_scatter(y=df["PM25"], name="PM2.5")
    fig.add_scatter(y=df["PM10"], name="PM10")
    st.plotly_chart(fig)

    st.subheader("AQI Category Distribution")
    st.plotly_chart(px.pie(df, names="AQI_Category"))

# =================================
# TAB 3 : CITY + FORECAST
# =================================
with tab3:

    st.subheader("City-wise Comparison")

    city_group = df.groupby('City')[['AQI','Temperature','Humidity','PM25']].mean().reset_index()
    st.dataframe(city_group)

    st.markdown("---")
    st.subheader("📅 City Analysis & Forecast")

    city = st.text_input("Enter City Name")

    if city:
        city_data = df[df['City'].str.lower() == city.lower()]

        if not city_data.empty:

            last_week = city_data.tail(7)
            st.dataframe(last_week[['AQI','Temperature','Rainfall']])

            st.subheader("🔮 Next 7 Days Prediction")

            last_row = city_data.iloc[-1]

            future_aqi, future_temp, future_rain = [], [], []

            for i in range(7):

                # AQI lag features
                aqi_lag1 = last_row['AQI']
                aqi_lag2 = city_data.iloc[-2]['AQI']
                aqi_lag3 = city_data.iloc[-3]['AQI']
                aqi_roll3 = (aqi_lag1 + aqi_lag2 + aqi_lag3) / 3

                aqi_input = np.array([[ 
                    last_row['PM25'], last_row['PM10'], last_row['NO2'],
                    last_row['CO'], last_row['SO2'], last_row['O3'],
                    last_row['Temperature'], last_row['Humidity'], last_row['WindSpeed'],
                    last_row['Rainfall'], last_row['Pressure'],
                    last_row['VehicleCount'], last_row['IndustrialIndex'],
                    aqi_lag1, aqi_lag2, aqi_lag3, aqi_roll3
                ]])

                pred_aqi = aqi_model.predict(aqi_input)[0]

                future_aqi.append(pred_aqi)
                future_temp.append(last_row['Temperature'] + np.random.uniform(-2,2))
                future_rain.append(max(0, last_row['Rainfall'] + np.random.uniform(-5,5)))

                last_row['AQI'] = pred_aqi

            future_df = pd.DataFrame({
                "Day": [f"Day {i+1}" for i in range(7)],
                "AQI": future_aqi,
                "Temperature": future_temp,
                "Rainfall": future_rain
            })

            st.dataframe(future_df)

            fig = go.Figure()
            fig.add_scatter(x=future_df["Day"], y=future_df["AQI"], name="AQI")
            fig.add_scatter(x=future_df["Day"], y=future_df["Temperature"], name="Temp")
            fig.add_scatter(x=future_df["Day"], y=future_df["Rainfall"], name="Rain")

            st.plotly_chart(fig)

        else:
            st.error("City not found")