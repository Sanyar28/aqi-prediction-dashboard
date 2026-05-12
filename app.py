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

        input_data = np.array([[
            PM25, PM10, NO2, CO, SO2, O3,
            Temperature, Humidity, WindSpeed,
            Rainfall, Pressure,
            VehicleCount, IndustrialIndex
        ]])

        pm25_prediction = pm25_model.predict(input_data)[0]
        aqi_prediction = aqi_model.predict(input_data)[0]

        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Predicted PM2.5", f"{pm25_prediction:.2f}")
        col2.metric("Predicted AQI", f"{aqi_prediction:.2f}")

        health_score = 100 - (aqi_prediction/500)*100
        col3.metric("Health Score", f"{health_score:.2f}/100")

        color = get_aqi_color(aqi_prediction)

        st.markdown(
            f"<h2 style='color:{color}'>AQI Level: {aqi_prediction:.2f}</h2>",
            unsafe_allow_html=True
        )

        # AQI Gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=aqi_prediction,
            title={'text': "AQI Gauge"},
            gauge={
                'axis': {'range': [0, 500]},
                'steps': [
                    {'range': [0, 50], 'color': "green"},
                    {'range': [50, 100], 'color': "yellow"},
                    {'range': [100, 200], 'color': "orange"},
                    {'range': [200, 300], 'color': "red"},
                    {'range': [300, 400], 'color': "purple"},
                    {'range': [400, 500], 'color': "maroon"},
                ]
            }
        ))

        st.plotly_chart(fig, use_container_width=True)

# =================================
# TAB 2 : POLLUTION ANALYSIS
# =================================
with tab2:

    st.subheader("PM2.5 Trend")

    fig = px.line(df, y="PM25_lag1", title="PM2.5 Pollution Trend")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("PM2.5 vs PM10 Comparison")

    fig = go.Figure()

    fig.add_scatter(y=df["PM25"], name="PM2.5")
    fig.add_scatter(y=df["PM10"], name="PM10")

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("AQI Category Distribution")

    fig = px.pie(df, names="AQI_Category", title="AQI Category Distribution")
    st.plotly_chart(fig)

    if "anomaly" in df.columns:

        st.subheader("Pollution Anomaly Detection")

        anomalies = df[df["anomaly"] == -1]

        fig = go.Figure()

        fig.add_scatter(y=df["PM25"], mode="lines", name="PM2.5")

        fig.add_scatter(
            x=anomalies.index,
            y=anomalies["PM25"],
            mode="markers",
            marker=dict(color="red", size=8),
            name="Anomaly"
        )

        st.plotly_chart(fig)

# =================================
# TAB 3 : CITY COMPARISON
# =================================
with tab3:

    st.subheader("City-wise Pollution Comparison")

    city_group = df.groupby('City')[[
        'AQI', 'Temperature', 'Humidity', 'PM25'
    ]].mean().reset_index()

    st.dataframe(city_group)

    fig = px.bar(
        city_group,
        x="City",
        y=["AQI","Temperature","Humidity","PM25"],
        barmode="group",
        title="City-wise Pollution Indicators"
    )

    st.plotly_chart(fig, use_container_width=True)