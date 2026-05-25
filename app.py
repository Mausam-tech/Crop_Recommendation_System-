import streamlit as st
import numpy as np
import joblib
import pandas as pd

# --------------------------------------------------
# Load trained model and scaler
# --------------------------------------------------
model = joblib.load("random_forest_model.pkl")
scaler = joblib.load("scaler.pkl")

# --------------------------------------------------
# Load Nepal province climate & soil dataset
# --------------------------------------------------
df = pd.read_csv("nepal_data.csv")

# --------------------------------------------------
# App Title
# --------------------------------------------------
st.title("🌾 Nepal Crop Recommendation System")
st.subheader("Province & Season Based AI Decision Support Tool")

# --------------------------------------------------
# Province Selection
# --------------------------------------------------
province = st.selectbox("Select Province", df["Province"].unique())

# Extract selected province data
row = df[df["Province"] == province].iloc[0]

# --------------------------------------------------
# Season Selection
# --------------------------------------------------
season = st.selectbox("Select Season", ["Winter", "Summer", "All Time"])

# Auto-filled climate values based on season
if season == "Winter":
    temperature = row["Winter Temp (°C)"]
    rainfall = row["Winter Rainfall (mm/month)"]
    humidity = row["Winter Humidity (%)"]

elif season == "Summer":
    temperature = row["Summer Temp (°C)"]
    rainfall = row["Summer Rainfall (mm/month)"]
    humidity = row["Summer Humidity (%)"]

else:
    temperature = row["Annual Temp (°C)"]
    rainfall = row["Annual Rainfall (mm/year)"]
    humidity = row["Annual Humidity (%)"]

# --------------------------------------------------
# Editable Climate Inputs
# --------------------------------------------------
st.markdown("### 🌡️ Climate Parameters (Auto-filled & Editable)")
temperature = st.number_input("Temperature (°C)", value=float(temperature))
rainfall = st.number_input("Rainfall (mm)", value=float(rainfall))
humidity = st.number_input("Humidity (%)", value=float(humidity))

# --------------------------------------------------
# Soil Parameters
# --------------------------------------------------
st.markdown("---")
st.markdown("### 🌱 Soil Parameters (Province Defaults – Editable)")

N = st.number_input("Nitrogen (N)", value=float(row["Soil N (kg/ha)"]))
P = st.number_input("Phosphorus (P)", value=float(row["Soil P (kg/ha)"]))
K = st.number_input("Potassium (K)", value=float(row["Soil K (kg/ha)"]))
ph = st.number_input("Soil pH", value=float(row["Soil pH"]))

# --------------------------------------------------
# Crop Mapping Dictionary
# --------------------------------------------------
crop_dict = {
    0: 'Rice', 1: 'Maize', 2: 'Chickpea', 3: 'Kidney Beans',
    4: 'Pigeon Peas', 5: 'Moth Beans', 6: 'Mung Bean',
    7: 'Black Gram', 8: 'Lentil', 9: 'Pomegranate',
    10: 'Banana', 11: 'Mango', 12: 'Grapes',
    13: 'Watermelon', 14: 'Muskmelon', 15: 'Apple',
    16: 'Orange', 17: 'Papaya', 18: 'Coconut',
    19: 'Cotton', 20: 'Jute', 21: 'Coffee'
}

# --------------------------------------------------
# Season-based Crop Suitability Rules (DOMAIN LOGIC)
# --------------------------------------------------
season_crop_map = {
    "Winter": ["Wheat", "Lentil", "Chickpea", "Apple", "Orange"],
    "Summer": ["Rice", "Maize", "Cotton", "Jute", "Banana", "Mango", "Watermelon"],
    "All Time": ["Papaya", "Coconut", "Coffee", "Pomegranate", "Grapes"]
}

# --------------------------------------------------
# Prediction Button
# --------------------------------------------------
if st.button("🌾 Recommend Crops"):

    # Prepare input data
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    input_scaled = scaler.transform(input_data)

    # Predict probabilities
    probabilities = model.predict_proba(input_scaled)[0]
    top3_indices = np.argsort(probabilities)[-3:][::-1]

    # Convert predicted indices to crop names
    predicted_crops = [crop_dict[i] for i in top3_indices]

    # --------------------------------------------------
    # APPLY SEASON-BASED FILTERING (POST-PROCESSING)
    # --------------------------------------------------
    allowed_crops = season_crop_map.get(season, [])
    filtered_crops = [c for c in predicted_crops if c in allowed_crops]

    # Fallback if no crop matches season rules
    if not filtered_crops:
        filtered_crops = predicted_crops

    best_crop = filtered_crops[0]
    alternative_crops = filtered_crops[1:]

    # --------------------------------------------------
    # Display Results
    # --------------------------------------------------
    st.subheader("🌾 Crop Recommendation Result")

    # ⭐ TOP RECOMMENDATION CARD
    st.markdown(
        f"""
        <div style="
            padding:25px;
            border-radius:15px;
            background-color:#dcfce7;
            border:2px solid #22c55e;
            box-shadow:0 4px 8px rgba(0,0,0,0.1);
            margin-bottom:25px;
            text-align:center;
            font-size:22px;
            color:#000000;
        ">
            🌾 <b>{best_crop}</b><br>
            <span style="font-size:14px; color:#000000;">
                Season-appropriate and soil-compatible crop recommendation
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 🔹 ALTERNATIVE CROPS
    if alternative_crops:
        st.markdown("### 🔹 Optional Alternative Crops")
        for crop in alternative_crops:
            st.markdown(
                f"""
                <div style="
                    padding:15px;
                    border-radius:10px;
                    background-color:#f0fdf4;
                    border-left:6px solid #22c55e;
                    margin-bottom:10px;
                    font-size:18px;
                    color:#000000;
                ">
                🌱 <b>{crop}</b>
                </div>
                """,
                unsafe_allow_html=True
            )
