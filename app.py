import streamlit as st
import pandas as pd
import joblib

DATA_FILE = "final_daily_air_quality_dataset.csv"
MODEL_T1 = "rf_model_t1.pkl"
MODEL_T2 = "rf_model_t2.pkl"
MODEL_T3 = "rf_model_t3.pkl"

st.set_page_config(page_title="Pakistan AQI Forecast", layout="centered")
st.title("🌫️ Pakistan AQI Category Forecast — Next 3 Days")
st.write("City-wise AQI category forecast using ML (Random Forest).")

# Load models
m1 = joblib.load(MODEL_T1)
m2 = joblib.load(MODEL_T2)
m3 = joblib.load(MODEL_T3)

model_t1 = m1["model"]
model_t2 = m2["model"]
model_t3 = m3["model"]
features = m1["features"]

# Load daily dataset (must include lag/rolling features)
df = pd.read_csv(DATA_FILE)
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Debug view (optional)
# st.write("CSV Columns:", list(df.columns))

if "city" not in df.columns:
    st.error("❌ 'city' column missing in CSV. Please run train.py again.")
    st.stop()

# City selection
df["city"] = df["city"].astype(str).str.strip()
city = st.selectbox("Select City", sorted(df["city"].unique()))
df_city = df[df["city"] == city].sort_values("date").reset_index(drop=True)

st.caption(f"Selected: **{city}**")

# Latest row
latest_row = df_city.iloc[-1]
latest_date = latest_row["date"].date()

st.subheader("Latest Available Data")
st.write(f"Latest Date: **{latest_date}**")

# Ensure features exist
missing_feats = [f for f in features if f not in df_city.columns]
if missing_feats:
    st.error(f"❌ Missing feature columns in dataset: {missing_feats}")
    st.stop()

X_input = pd.DataFrame([latest_row[features].values], columns=features)

# Predict next 3 days
pred1 = model_t1.predict(X_input)[0]
pred2 = model_t2.predict(X_input)[0]
pred3 = model_t3.predict(X_input)[0]

forecast_df = pd.DataFrame({
    "Forecast Day": ["T+1 (Next Day)", "T+2 (2 Days)", "T+3 (3 Days)"],
    "Predicted AQI Category": [pred1, pred2, pred3]
})

st.subheader("Forecast (Next 3 Days)")
st.table(forecast_df)

# Alerts
def is_unhealthy(label: str) -> bool:
    return label in ["Unhealthy", "Very Unhealthy", "Hazardous", "Unhealthy for Sensitive Groups"]

st.subheader("Alerts")

alerts = [pred1, pred2, pred3]
if any(is_unhealthy(x) for x in alerts):
    st.error("⚠️ Unhealthy air expected in coming days. Take precautions!")
else:
    st.success("✅ Air quality looks acceptable in coming days.")

with st.expander("See latest input features used for prediction"):
    st.dataframe(X_input)
