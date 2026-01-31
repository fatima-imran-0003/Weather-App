import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib

# =========================
# CONFIG
# =========================
DATA_PATH = "Pakistan Air Quality & Weather Data.csv"

DAILY_OUT = "final_daily_air_quality_dataset.csv"
LEADTIME_RESULTS = "lead_time_results.csv"
FORECAST_OUT = "forecast_3days_output.csv"

MODEL_T1 = "rf_model_t1.pkl"
MODEL_T2 = "rf_model_t2.pkl"
MODEL_T3 = "rf_model_t3.pkl"

RANDOM_STATE = 42
TRAIN_SPLIT = 0.80

# =========================
# 1) LOAD DATA
# =========================
data = pd.read_csv(DATA_PATH)

if "datetime" not in data.columns:
    raise ValueError("Column 'datetime' not found in dataset.")

data["datetime"] = pd.to_datetime(data["datetime"], errors="coerce")
data = data.dropna(subset=["datetime"]).copy()
data["date"] = data["datetime"].dt.date

# =========================
# 2) CITY COLUMN (fallback: unknown_city)
# =========================
possible_city_cols = ["city", "City", "location", "Location", "station", "Station"]
city_col = None
for c in possible_city_cols:
    if c in data.columns:
        city_col = c
        break

if city_col is None:
    data["city"] = "unknown_city"
    city_col = "city"
else:
    data[city_col] = data[city_col].astype(str).str.strip()

# =========================
# 3) DAILY AGGREGATION
# =========================
df_daily = (
    data.groupby([city_col, "date"])
        .mean(numeric_only=True)
        .reset_index()
        .rename(columns={city_col: "city"})
)

df_daily = df_daily.sort_values(["city", "date"]).reset_index(drop=True)

# =========================
# 4) HANDLE MISSING VALUES
# =========================
num_cols = df_daily.select_dtypes(include=[np.number]).columns
df_daily[num_cols] = (
    df_daily.groupby("city")[num_cols]
            .apply(lambda g: g.ffill().bfill())
            .reset_index(level=0, drop=True)
)

# =========================
# 5) TARGET: AQI CATEGORY
# =========================
if "main_aqi" not in df_daily.columns:
    raise ValueError("Column 'main_aqi' not found in dataset.")

def aqi_category(aqi_code):
    if aqi_code == 1:
        return "Good"
    elif aqi_code == 2:
        return "Moderate"
    elif aqi_code == 3:
        return "Unhealthy for Sensitive Groups"
    elif aqi_code == 4:
        return "Unhealthy"
    elif aqi_code == 5:
        return "Very Unhealthy"
    else:
        return "Hazardous"

df_daily["AQI_Category"] = df_daily["main_aqi"].apply(aqi_category)

# =========================
# 6) FEATURE ENGINEERING
# =========================
df_daily["aqi_lag_1"] = df_daily.groupby("city")["main_aqi"].shift(1)
df_daily["aqi_lag_2"] = df_daily.groupby("city")["main_aqi"].shift(2)
df_daily["aqi_lag_3"] = df_daily.groupby("city")["main_aqi"].shift(3)

df_daily["aqi_roll_3"] = (
    df_daily.groupby("city")["main_aqi"]
            .rolling(3).mean()
            .reset_index(level=0, drop=True)
)

df_daily["aqi_roll_7"] = (
    df_daily.groupby("city")["main_aqi"]
            .rolling(7).mean()
            .reset_index(level=0, drop=True)
)

df_daily = df_daily.dropna(
    subset=["aqi_lag_1","aqi_lag_2","aqi_lag_3","aqi_roll_3","aqi_roll_7"]
).reset_index(drop=True)

# =========================
# SAVE DAILY DATASET
# =========================
df_daily.to_csv(DAILY_OUT, index=False)
print("Saved daily dataset:", DAILY_OUT)
print("Daily shape:", df_daily.shape)

# =========================
# 7) FEATURES
# =========================
candidate_features = [
    "components_pm2_5",
    "components_pm10",
    "components_no2",
    "components_so2",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "surface_pressure",
    "aqi_lag_1",
    "aqi_lag_2",
    "aqi_lag_3",
    "aqi_roll_3",
    "aqi_roll_7",
]

features = [f for f in candidate_features if f in df_daily.columns]
if not features:
    raise ValueError("No feature columns found.")

# =========================
# 8) MULTI-HORIZON LABELS
# =========================
df_forecast = df_daily.copy()

df_forecast["y_t1"] = df_forecast.groupby("city")["AQI_Category"].shift(-1)
df_forecast["y_t2"] = df_forecast.groupby("city")["AQI_Category"].shift(-2)
df_forecast["y_t3"] = df_forecast.groupby("city")["AQI_Category"].shift(-3)

df_forecast = df_forecast.dropna(
    subset=["y_t1","y_t2","y_t3"]
).reset_index(drop=True)

X_f = df_forecast[features]
y1 = df_forecast["y_t1"]
y2 = df_forecast["y_t2"]
y3 = df_forecast["y_t3"]

# =========================
# 9) TRAIN / TEST SPLIT
# =========================
split_idx = int(len(df_forecast) * TRAIN_SPLIT)

X_train, X_test = X_f.iloc[:split_idx], X_f.iloc[split_idx:]
y1_train, y1_test = y1.iloc[:split_idx], y1.iloc[split_idx:]
y2_train, y2_test = y2.iloc[:split_idx], y2.iloc[split_idx:]
y3_train, y3_test = y3.iloc[:split_idx], y3.iloc[split_idx:]

# =========================
# 10) TRAIN MODELS
# =========================
def train_rf(Xtr, ytr):
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    )
    model.fit(Xtr, ytr)
    return model

rf_t1 = train_rf(X_train, y1_train)
rf_t2 = train_rf(X_train, y2_train)
rf_t3 = train_rf(X_train, y3_train)

# =========================
# 11) EVALUATION
# =========================
def evaluate(model, Xte, yte, name):
    pred = model.predict(Xte)
    acc = accuracy_score(yte, pred)
    f1 = f1_score(yte, pred, average="weighted")
    print("\n", name)
    print("Accuracy:", acc)
    print("Weighted F1:", f1)
    print(classification_report(yte, pred))
    return acc, f1, pred

acc1, f11, pred1 = evaluate(rf_t1, X_test, y1_test, "T+1")
acc2, f12, pred2 = evaluate(rf_t2, X_test, y2_test, "T+2")
acc3, f13, pred3 = evaluate(rf_t3, X_test, y3_test, "T+3")

results = pd.DataFrame({
    "Horizon": ["T+1","T+2","T+3"],
    "Accuracy": [acc1, acc2, acc3],
    "Weighted_F1": [f11, f12, f13]
})
results.to_csv(LEADTIME_RESULTS, index=False)
print("Saved:", LEADTIME_RESULTS)

# =========================
# 12) SAVE MODELS
# =========================
joblib.dump({"model": rf_t1, "features": features}, MODEL_T1)
joblib.dump({"model": rf_t2, "features": features}, MODEL_T2)
joblib.dump({"model": rf_t3, "features": features}, MODEL_T3)
print("Models saved.")

# =========================
# 13) SAVE FORECAST OUTPUT
# =========================
out = df_forecast.iloc[split_idx:][["city","date"]].copy()
out["pred_T+1"] = pred1
out["pred_T+2"] = pred2
out["pred_T+3"] = pred3

out.to_csv(FORECAST_OUT, index=False)
print("Saved:", FORECAST_OUT)

print("Training completed successfully.")
