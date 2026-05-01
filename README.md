# Smart-City-Analysis
This is a Flask-based web dashboard for analyzing smart city data across 100 Indian cities. It combines PySpark for big data processing, scikit-learn for machine learning, and Plotly for interactive visualizations.

📊 Data Sources
Dataset	Records	Description
city_master_100.csv	100 cities	City master data (name, state, region, population)
aqi_weather_hourly_90d_100cities.csv	216,000+ rows	Hourly AQI, PM2.5, PM10, weather data (90 days)
traffic_15min_30d_100cities.csv	288,000+ rows	15-min traffic metrics (congestion, speed, incidents)
citizen_grievances_2025_100cities_200k.csv	200,000+ tickets	Citizen complaint tickets with SLA tracking
smart_city_projects_100cities.csv	8,000+ projects	Smart City Mission project details

⚙️ Technology Stack
Web Framework: Flask
Big Data Processing: PySpark (local[2] mode, 2GB driver)
Data Manipulation: Pandas
Machine Learning: scikit-learn (RandomForestRegressor, MinMaxScaler)
Visualization: Plotly (JSON-encoded charts)
Model Persistence: joblib

🔬 Key Components

1. PySpark Data Ingestion (Lines 79–127)
Reads the large AQI CSV (216,000+ rows) using Spark
Computes city-level aggregates: avg_aqi, avg_pm25, max_aqi, min_aqi
Adds AQI risk category using Spark's when():
≥300: Severe | ≥200: Poor | ≥100: Moderate | Otherwise: Good
Converts aggregated results to pandas (100 rows) for downstream use

2. City Ranking Engine (Lines 179–223)
Builds a composite Health Score (0–1) using normalized metrics:
AQI (30%), Congestion (25%), SLA Breaches (25%), Project Completion (20%)
Uses MinMaxScaler to normalize all features
Inverts negative metrics (lower AQI/congestion = better score)

3. AQI Forecasting Model (Lines 226–308)
Features: 24 lag values + weather (temp, humidity, wind, rain) + temporal (hour, day-of-week)
Model: RandomForestRegressor (50 trees, max_depth=10)
Trains on 30% sampled data, saves model to aqi_forecast_rf.pkl
Generates 24-hour forecasts using iterative prediction

🌐 Routes
Route	Description
/	Home page
/dashboard	City-specific KPIs: AQI, congestion, complaints, projects + charts
/city-ranking	Top N cities ranked by health score
/aqi-forecast	7-day historical + 24-hour forecast for selected city
/aqi-summary	Spark-computed city-level AQI summary table
/datasets	Dataset metadata and download links

📈 Dashboard Metrics
For each selected city, the dashboard displays:

Latest AQI (integer)
Average Congestion Index (float)
Average Speed (km/h)
Total Complaints & SLA Breach %
Total Projects & Completion %
4 Interactive Charts: Daily AQI, Daily Congestion, Complaints by Department, Project Status Donut

📁 Project Structure

smart city analysis/
├── app.py                    # Main Flask app (all logic)
├── example.py               # Additional example code
├── requirements.txt         # Dependencies
├── models/                  # Saved ML models
│   └── aqi_forecast_rf.pkl
├── smart_city_bigdata_100cities/  # Data files
├── templates/               # HTML templates
│   ├── home.html
│   ├── dashboard.html
│   ├── city_ranking.html
│   ├── aqi_forecast.html
│   ├── aqi_summary.html
│   └── datasets.html
└── static/                  # CSS/JS assets

🚀 Running the App

python app.py

The app starts PySpark on startup, loads all datasets, trains the AQI model (if not cached), then launches Flask on http://127.0.0.1:5000.


https://github.com/user-attachments/assets/fd5d8a50-1f38-4abb-97db-0e348b80b00d

