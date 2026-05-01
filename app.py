from flask import Flask, render_template, request, send_from_directory
import json
import os
from datetime import timedelta

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
import joblib

# PySpark — used for AQI data ingestion and city-level AQI aggregation
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# -----------------------------
# Flask
# -----------------------------
app = Flask(__name__)


# -----------------------------
# Paths
# -----------------------------
DATA_DIR = "smart_city_bigdata_100cities"

CITY_MASTER_CSV = f"{DATA_DIR}/city_master_100.csv"
AQI_CSV         = f"{DATA_DIR}/aqi_weather_hourly_90d_100cities.csv"
TRAFFIC_CSV     = f"{DATA_DIR}/traffic_15min_30d_100cities.csv"
GRIEV_CSV       = f"{DATA_DIR}/citizen_grievances_2025_100cities_200k.csv"
PROJECTS_CSV    = f"{DATA_DIR}/smart_city_projects_100cities.csv"

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
AQI_MODEL_PATH = os.path.join(MODEL_DIR, "aqi_forecast_rf.pkl")


# -----------------------------
# Dataset Info
# -----------------------------
DATASET_INFO = [
    {
        "file": "city_master_100.csv",
        "title": "City Master Dataset",
        "description": "City-level master data including city name, state, region, latitude, longitude, and population.",
        "records": "100 cities",
        "time_range": "Static reference data"
    },
    {
        "file": "aqi_weather_hourly_90d_100cities.csv",
        "title": "AQI & Weather (Hourly)",
        "description": "Hourly air quality and weather data including AQI, PM2.5, PM10, temperature, humidity, wind, and rainfall.",
        "records": "216,000+ rows",
        "time_range": "Last 90 days (hourly)"
    },
    {
        "file": "traffic_15min_30d_100cities.csv",
        "title": "Traffic & Mobility Analytics",
        "description": "15-minute traffic metrics including congestion index, average speed, and incidents.",
        "records": "288,000+ rows",
        "time_range": "Last 30 days (15-min intervals)"
    },
    {
        "file": "citizen_grievances_2025_100cities_200k.csv",
        "title": "Citizen Grievance Records",
        "description": "Complaint tickets with department, status, SLA breach flag, and resolution duration.",
        "records": "200,000+ tickets",
        "time_range": "Year 2025"
    },
    {
        "file": "smart_city_projects_100cities.csv",
        "title": "Smart City Mission Projects",
        "description": "Infrastructure project details including sector, progress, budget utilization, and delay indicators.",
        "records": "8,000+ projects",
        "time_range": "Multi-year project lifecycle"
    }
]


# ============================================================
# ✅ PYSPARK SECTION
# Used to:
#   1. Read the large AQI CSV (216,000+ rows)
#   2. Compute avg AQI + avg PM2.5 per city using Spark SQL
#   3. Add an AQI risk category column using Spark's when()
#   4. Convert the small aggregated result to pandas for the rest of the app
# ============================================================
print("⚡ Starting PySpark for AQI ingestion and aggregation...")

spark = (
    SparkSession.builder
    .appName("SmartCity-AQI-Aggregation")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

# Step 1: Read AQI CSV with Spark
aqi_spark = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(AQI_CSV)
    .select("timestamp", "city", "aqi", "pm25", "pm10", "temp_c", "humidity_pct", "wind_kmh", "rain_mm")
    .withColumn("timestamp", F.to_timestamp("timestamp"))
)

# Step 2: Compute city-level AQI summary using Spark SQL functions
aqi_city_summary_spark = (
    aqi_spark
    .groupBy("city")
    .agg(
        F.round(F.avg("aqi"),  2).alias("avg_aqi"),
        F.round(F.avg("pm25"), 2).alias("avg_pm25"),
        F.round(F.max("aqi"),  2).alias("max_aqi"),
        F.round(F.min("aqi"),  2).alias("min_aqi"),
    )
    # Step 3: Add risk category column using Spark's when()
    .withColumn(
        "aqi_risk",
        F.when(F.col("avg_aqi") >= 300, "Severe")
         .when(F.col("avg_aqi") >= 200, "Poor")
         .when(F.col("avg_aqi") >= 100, "Moderate")
         .otherwise("Good")
    )
    .orderBy(F.col("avg_aqi").desc())
)

# Step 4: Collect small aggregated result into pandas (100 rows — one per city)
AQI_CITY_SUMMARY = aqi_city_summary_spark.toPandas()

# Step 5: Also bring full AQI data to pandas for ML and dashboard use
aqi_pd = aqi_spark.toPandas()

# Done with Spark — stop the session cleanly
spark.stop()

print(f"✅ PySpark done. AQI summary ready for {len(AQI_CITY_SUMMARY)} cities.")
print(f"   Full AQI dataset: {len(aqi_pd):,} rows now in pandas.")


# ============================================================
# Load remaining datasets with Pandas (no Spark needed)
# ============================================================
print("📂 Loading remaining datasets with Pandas...")

city_master_pd = pd.read_csv(CITY_MASTER_CSV)

traffic_pd = pd.read_csv(
    TRAFFIC_CSV,
    usecols=["timestamp", "city", "congestion_index", "avg_speed_kmph", "incidents_reported", "accidents_reported"]
)
traffic_pd["timestamp"] = pd.to_datetime(traffic_pd["timestamp"])

griev_pd = pd.read_csv(
    GRIEV_CSV,
    usecols=["complaint_id", "city", "department", "created_date", "status", "sla_breach_flag", "resolution_days"]
)

projects_pd = pd.read_csv(
    PROJECTS_CSV,
    usecols=["project_id", "city", "sector", "status", "progress_percent", "budget_utilization_percent", "delay_days"]
)

print("✅ All datasets loaded.")


# -----------------------------
# Plotly helpers
# -----------------------------
def plotly_line(x, y, name, ytitle):
    return json.dumps({
        "data": [{"x": x, "y": y, "type": "scatter", "mode": "lines+markers", "name": name}],
        "layout": {
            "margin": {"l": 40, "r": 20, "t": 30, "b": 40},
            "xaxis": {"title": "Date/Time"},
            "yaxis": {"title": ytitle},
            "legend": {"orientation": "h"},
        }
    })

def plotly_bar(x, y, name, ytitle):
    return json.dumps({
        "data": [{"x": x, "y": y, "type": "bar", "name": name}],
        "layout": {
            "margin": {"l": 40, "r": 20, "t": 30, "b": 120},
            "xaxis": {"title": "", "tickangle": -30},
            "yaxis": {"title": ytitle},
        }
    })

def plotly_donut(labels, values, title):
    return json.dumps({
        "data": [{"type": "pie", "labels": labels, "values": values, "hole": 0.55}],
        "layout": {
            "margin": {"l": 20, "r": 20, "t": 30, "b": 20},
            "title": {"text": title, "x": 0.5}
        }
    })


# -----------------------------
# Utilities
# -----------------------------
def get_cities():
    return sorted(city_master_pd["city"].unique().tolist())


# ============================================================
# ML PART 1: City Ranking (Pandas + sklearn MinMaxScaler)
# ============================================================
def build_city_ranking():
    print("🏙️  Building city ranking...")

    # Use Spark-computed AQI averages directly
    aqi_kpi = AQI_CITY_SUMMARY[["city", "avg_aqi"]].copy()

    tr_kpi = traffic_pd.groupby("city")["congestion_index"].mean().rename("avg_congestion").reset_index()

    griev_grp = griev_pd.groupby("city").agg(
        total=("sla_breach_flag", "count"),
        breaches=("sla_breach_flag", "sum")
    ).reset_index()
    griev_grp["sla_breach_pct"] = (
        (griev_grp["breaches"] / griev_grp["total"]) * 100
    ).fillna(0)

    proj_grp = projects_pd.groupby("city").agg(
        total=("status", "count"),
        completed=("status", lambda x: (x == "Completed").sum())
    ).reset_index()
    proj_grp["project_completion_pct"] = (
        (proj_grp["completed"] / proj_grp["total"]) * 100
    ).fillna(0)

    df = city_master_pd[["city"]].copy()
    df = df.merge(aqi_kpi, on="city", how="left")
    df = df.merge(tr_kpi,  on="city", how="left")
    df = df.merge(griev_grp[["city", "sla_breach_pct"]], on="city", how="left")
    df = df.merge(proj_grp[["city", "project_completion_pct"]], on="city", how="left")
    df = df.fillna(0)

    scaler = MinMaxScaler()
    cols_to_scale = ["avg_aqi", "avg_congestion", "sla_breach_pct", "project_completion_pct"]
    df[["aqi_norm", "cong_norm", "sla_norm", "proj_norm"]] = scaler.fit_transform(df[cols_to_scale])

    w_aqi, w_tr, w_sla, w_proj = 0.30, 0.25, 0.25, 0.20
    df["health_score"] = (
        w_aqi  * (1 - df["aqi_norm"])  +
        w_tr   * (1 - df["cong_norm"]) +
        w_sla  * (1 - df["sla_norm"])  +
        w_proj * df["proj_norm"]
    )

    df = df.sort_values("health_score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    print("✅ City ranking built.")
    return df

CITY_RANKING = build_city_ranking()


# ============================================================
# ML PART 2: AQI Forecast (Pandas + sklearn RandomForest)
# ============================================================
FEATURE_COLS = (
    [f"lag_{i}" for i in range(1, 25)]
    + ["temp_c", "humidity_pct", "wind_kmh", "rain_mm", "hour", "dow"]
)

def make_aqi_features():
    print("🔧 Building AQI lag features...")
    d = aqi_pd.copy().sort_values(["city", "timestamp"]).reset_index(drop=True)
    d["hour"] = d["timestamp"].dt.hour
    d["dow"]  = d["timestamp"].dt.dayofweek

    for lag in range(1, 25):
        d[f"lag_{lag}"] = d.groupby("city")["aqi"].shift(lag)

    d = d.dropna(subset=FEATURE_COLS).copy()
    d["label"] = d["aqi"].astype(float)

    for c in ["temp_c", "humidity_pct", "wind_kmh", "rain_mm"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)

    print(f"✅ AQI features ready: {len(d):,} rows")
    return d


def train_or_load_aqi_model():
    if os.path.exists(AQI_MODEL_PATH):
        print("✅ Loading saved AQI model...")
        return joblib.load(AQI_MODEL_PATH)

    print("🤖 Training AQI forecast model (~1-2 minutes)...")
    feat_df = make_aqi_features().sample(frac=0.3, random_state=42)

    X = feat_df[FEATURE_COLS].values
    y = feat_df["label"].values

    rf = RandomForestRegressor(
        n_estimators=50,
        max_depth=10,
        n_jobs=-1,
        random_state=42
    )
    rf.fit(X, y)

    joblib.dump(rf, AQI_MODEL_PATH)
    print("✅ AQI model trained and saved.")
    return rf

AQI_MODEL = train_or_load_aqi_model()


def forecast_next_24h(city_name):
    df_city = aqi_pd[aqi_pd["city"] == city_name].sort_values("timestamp")
    if df_city.empty:
        return [], [], [], []

    last_ts = df_city["timestamp"].max()

    hist = df_city[df_city["timestamp"] >= last_ts - pd.Timedelta(days=7)]
    hist_t = hist["timestamp"].tolist()
    hist_y = hist["aqi"].astype(float).tolist()

    last_row = df_city[df_city["timestamp"] == last_ts].iloc[0]
    temp_c   = float(last_row.get("temp_c", 0) or 0)
    humidity = float(last_row.get("humidity_pct", 0) or 0)
    wind     = float(last_row.get("wind_kmh", 0) or 0)
    rain     = float(last_row.get("rain_mm", 0) or 0)

    last24 = df_city.tail(24)["aqi"].astype(float).tolist()
    if len(last24) < 24:
        return hist_t, hist_y, [], []

    future_times, preds = [], []
    current_time = last_ts
    lags = last24.copy()

    for _ in range(24):
        current_time = current_time + timedelta(hours=1)
        lag_features = list(reversed(lags))

        row = [lag_features[i] for i in range(24)] + [
            temp_c, humidity, wind, rain,
            float(current_time.hour),
            float(current_time.weekday())
        ]

        pred = float(AQI_MODEL.predict([row])[0])
        pred = max(0.0, min(500.0, pred))
        future_times.append(current_time)
        preds.append(round(pred, 1))
        lags = lags[1:] + [pred]

    return hist_t, hist_y, future_times, preds


# ============================================================
# Routes
# ============================================================
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/dashboard")
def dashboard():
    cities = get_cities()
    selected_city = request.args.get("city", cities[0])

    city_aqi = aqi_pd[aqi_pd["city"] == selected_city].sort_values("timestamp")
    latest_aqi = int(city_aqi.iloc[-1]["aqi"]) if not city_aqi.empty else 0

    city_tr = traffic_pd[traffic_pd["city"] == selected_city]
    avg_cong  = float(city_tr["congestion_index"].mean() or 0)
    avg_speed = float(city_tr["avg_speed_kmph"].mean() or 0)

    city_g = griev_pd[griev_pd["city"] == selected_city]
    total_complaints = len(city_g)
    breaches = float(city_g["sla_breach_flag"].sum() or 0)
    sla_breach_pct = round((breaches / total_complaints) * 100, 2) if total_complaints else 0.0

    city_p = projects_pd[projects_pd["city"] == selected_city]
    projects_total     = len(city_p)
    completed_projects = int((city_p["status"] == "Completed").sum())
    completion_pct = round((completed_projects / projects_total) * 100, 2) if projects_total else 0.0

    aqi_daily = (
        city_aqi.groupby(city_aqi["timestamp"].dt.date)["aqi"]
        .mean().reset_index()
        .rename(columns={"timestamp": "d"})
        .sort_values("d")
    )
    aqi_fig = plotly_line(
        aqi_daily["d"].astype(str).tolist(),
        aqi_daily["aqi"].round(1).tolist(),
        "AQI (Daily Avg)", "AQI"
    ) if not aqi_daily.empty else plotly_line([], [], "AQI (Daily Avg)", "AQI")

    tr_daily = (
        city_tr.groupby(city_tr["timestamp"].dt.date)["congestion_index"]
        .mean().reset_index()
        .rename(columns={"timestamp": "d", "congestion_index": "cong"})
        .sort_values("d")
    )
    traffic_fig = plotly_line(
        tr_daily["d"].astype(str).tolist(),
        tr_daily["cong"].round(3).tolist(),
        "Congestion (Daily Avg)", "Congestion Index"
    ) if not tr_daily.empty else plotly_line([], [], "Congestion (Daily Avg)", "Congestion Index")

    dept = city_g["department"].value_counts().head(10)
    griev_fig = plotly_bar(
        dept.index.tolist(), dept.values.tolist(), "Complaints", "Count"
    ) if not dept.empty else plotly_bar([], [], "Complaints", "Count")

    status_counts = city_p["status"].value_counts()
    proj_fig = plotly_donut(
        status_counts.index.tolist(), status_counts.values.tolist(), "Project Status"
    ) if not status_counts.empty else plotly_donut([], [], "Project Status")

    return render_template(
        "dashboard.html",
        cities=cities,
        selected_city=selected_city,
        latest_aqi=latest_aqi,
        avg_cong=round(avg_cong, 3),
        avg_speed=round(avg_speed, 1),
        total_complaints=total_complaints,
        sla_breach_pct=sla_breach_pct,
        projects_total=projects_total,
        completion_pct=completion_pct,
        aqi_fig=aqi_fig,
        traffic_fig=traffic_fig,
        griev_fig=griev_fig,
        proj_fig=proj_fig
    )


@app.route("/city-ranking")
def city_ranking():
    top_n = int(request.args.get("top", 20))
    top_pd = CITY_RANKING.head(top_n)

    rank_fig = plotly_bar(
        top_pd["city"].tolist(),
        (top_pd["health_score"] * 100).round(1).tolist(),
        "Health Score", "Score (0-100)"
    )

    return render_template(
        "city_ranking.html",
        top_n=top_n,
        table_rows=top_pd[[
            "rank", "city", "health_score",
            "avg_aqi", "avg_congestion", "sla_breach_pct", "project_completion_pct"
        ]].to_dict(orient="records"),
        rank_fig=rank_fig
    )


@app.route("/aqi-forecast")
def aqi_forecast():
    cities = get_cities()
    selected_city = request.args.get("city", cities[0])

    hist_t, hist_y, fut_t, fut_y = forecast_next_24h(selected_city)

    x_hist = [t.strftime("%Y-%m-%d %H:%M") for t in hist_t]
    x_fut  = [t.strftime("%Y-%m-%d %H:%M") for t in fut_t]

    forecast_fig = json.dumps({
        "data": [
            {"x": x_hist, "y": [float(v) for v in hist_y], "type": "scatter", "mode": "lines", "name": "Last 7 Days"},
            {"x": x_fut,  "y": fut_y, "type": "scatter", "mode": "lines+markers", "name": "Next 24h Forecast"}
        ],
        "layout": {
            "margin": {"l": 50, "r": 20, "t": 30, "b": 60},
            "xaxis": {"title": "Time", "tickangle": -30},
            "yaxis": {"title": "AQI"},
            "legend": {"orientation": "h"},
        }
    })

    risk = "Low"
    if fut_y:
        mx = max(fut_y)
        if mx >= 300:   risk = "Severe"
        elif mx >= 200: risk = "Poor"
        elif mx >= 100: risk = "Moderate"

    return render_template(
        "aqi_forecast.html",
        cities=cities,
        selected_city=selected_city,
        forecast_fig=forecast_fig,
        risk=risk
    )


@app.route("/aqi-summary")
def aqi_summary():
    """
    Displays the Spark-computed AQI city summary table and chart.
    This page shows the output of PySpark's groupBy + aggregation + when() operations.
    """
    rows = AQI_CITY_SUMMARY.to_dict(orient="records")

    summary_fig = plotly_bar(
        AQI_CITY_SUMMARY["city"].tolist(),
        AQI_CITY_SUMMARY["avg_aqi"].tolist(),
        "Avg AQI (computed by PySpark)", "AQI"
    )

    return render_template(
        "aqi_summary.html",
        rows=rows,
        summary_fig=summary_fig
    )


@app.route("/datasets")
def datasets():
    return render_template("datasets.html", datasets=DATASET_INFO)


@app.route("/download/<filename>")
def download_file(filename):
    return send_from_directory(directory=DATA_DIR, path=filename, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)