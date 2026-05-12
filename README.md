# 🌫️ AI-Based Air Quality Prediction & Analytics Dashboard

A machine learning-powered backend system for predicting **PM2.5 concentration** and **Air Quality Index (AQI)** across Indian cities, paired with an interactive analytics dashboard for real-time visualization and environmental insights.

---

## 🚀 Features

- **AQI & PM2.5 Prediction** — Random Forest regression models trained on real Indian urban air quality data
- **Anomaly Detection** — Flags unusual pollution patterns deviating from historical norms
- **City Rankings** — Compares air quality across cities using processed pollution data
- **Interactive Dashboard** — Streamlit-based UI with dynamic charts, gauge indicators, and trend visualizations
- **Data Pipeline** — End-to-end ETL covering ingestion, cleaning, feature engineering, and model inference

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Backend | Python, FastAPI |
| ML Models | Scikit-learn (Random Forest), Pandas, NumPy |
| Dashboard | Streamlit, Matplotlib, Seaborn |
| Database | MySQL |
| Data | Indian Urban Air Quality & Health Impact Dataset |
| Version Control | Git, GitHub |

---

## 📁 Project Structure
aqi-prediction-dashboard/
│
├── app.py                  # Streamlit dashboard (main UI)
├── appp.py                 # Extended dashboard with additional visualizations
├── backend.py              # FastAPI backend — API endpoints & model serving
├── backendd.py             # Extended backend with anomaly detection logic
├── city_ranking.xls        # City-wise AQI ranking data
├── processed_pollution_data.xls  # Cleaned & feature-engineered dataset
├── PROJECT                 # Project documentation & notes
├── aqi_model.pkl           # Trained AQI prediction model (Random Forest)
└── pm25_model.pkl          # Trained PM2.5 prediction model (Random Forest)

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8+
- pip

### Install dependencies

```bash
pip install fastapi uvicorn streamlit scikit-learn pandas numpy matplotlib seaborn openpyxl
```

### Run the Backend API

```bash
uvicorn backend:app --reload
```

API will be available at `http://localhost:8000`

### Run the Dashboard

```bash
streamlit run app.py
```

Dashboard will open at `http://localhost:8501`

---

## 📊 Model Details

| Model | Algorithm | Target Variable |
|---|---|---|
| AQI Prediction | Random Forest Regressor | Air Quality Index |
| PM2.5 Prediction | Random Forest Regressor | PM2.5 Concentration (µg/m³) |

- **Dataset:** Indian Urban Air Quality and Health Impact data (~1,786 KB)
- **Preprocessing:** Missing value handling, outlier removal, feature scaling, and engineering
- **Anomaly Detection:** Statistical thresholding on predicted vs. historical pollution levels

---

## 🔍 Key API Endpoints
GET  /predict/aqi       — Predict AQI given environmental parameters
GET  /predict/pm25      — Predict PM2.5 concentration
GET  /cities/ranking    — Get city-wise air quality rankings
GET  /anomalies         — Fetch detected pollution anomalies

---

## 📈 Dashboard Highlights

- Real-time AQI gauge indicators per city
- PM2.5 trend charts over time
- City comparison bar charts
- Anomaly highlight overlays on pollution trend graphs

---

## 🎓 Context

Built as part of a data engineering and machine learning project at **KIIT University, Bhubaneswar** (B.Tech CSE, 2023–2027). The goal was to apply end-to-end backend engineering skills — from raw data ingestion to model serving and interactive visualization — on a real-world environmental dataset.

---

## 👩‍💻 Author

**Sanya Raitani**
[LinkedIn](https://www.linkedin.com/in/sanya-raitani-247536409/) · [GitHub](https://github.com/Sanyar28)
