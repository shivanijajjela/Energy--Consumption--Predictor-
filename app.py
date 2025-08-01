import streamlit as st
import pandas as pd
import joblib
import datetime
import shap
import matplotlib.pyplot as plt

# --- Load Model ---
rf_model = joblib.load("Random-Forest-model.pkl")

# --- Page Config ---
st.set_page_config(page_title="Energy Consumption Predictor", layout="wide")

# --- Title ---
st.markdown("<h1 style='text-align: center; color: #007BFF;'>🔋 Energy Consumption Predictor</h1>", unsafe_allow_html=True)
st.markdown("#### Predict the household's energy consumption and understand the reasons behind it.")

# --- Layout ---
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("🏠 Household & Environment Features")
    
    num_occupants = st.number_input("👨‍👩‍👧 Number of Occupants", min_value=1, value=7)
    house_size_sqft = st.number_input("🏡 House Size (sqft)", min_value=1000, value=10000)
    monthly_income = st.number_input("💰 Monthly Income", min_value=10000, value=100000)
    outside_temp_celsius = st.number_input("🌡 Outside Temperature (°C)", min_value=15, value=26)
    energy_star_home = st.checkbox("🏅 Energy Star Certified Home", value=False)

with right_col:
    st.subheader("📅 Date & System Features")
    
    year = st.number_input("Year", min_value=1990, max_value=2070, value=2025)
    month = st.number_input("Month", min_value=1, max_value=12, value=8)
    day = st.number_input("Day", min_value=1, max_value=31, value=1)
    
    obj = datetime.date(year, month, day)
    day_of_week = obj.weekday()
    is_weekend = int(day_of_week >= 6)

    if month in [12, 1, 2]:
        season_label = "winter"
    elif month in [3, 4, 5]:
        season_label = "summer"
    elif month in [6, 7, 8]:
        season_label = "Rainy"
    else:
        season_label = "spring"

    heating_type = st.selectbox("🔥 Heating Type", ["Electric", "Gas", "None"])
    cooling_type = st.selectbox("❄ Cooling Type", ["AC", "Fan", "None"])
    manual_override = st.radio("🧠 Manual Override", ["Yes", "No"])

# --- Derived Features ---
income_per_person = monthly_income / num_occupants
square_feet_per_person = house_size_sqft / num_occupants
high_income_flag = int(monthly_income > 40000)
low_temp_flag = int(outside_temp_celsius < 28)

# --- Input Dictionary ---
input_data = {
    'num_occupants': num_occupants,
    'house_size_sqft': house_size_sqft,
    'monthly_income': monthly_income,
    'outside_temp_celsius': outside_temp_celsius,
    'year': year,
    'month': month,
    'day': day,
    'season': {"winter": 1, "summer": 2, "spring": 3, "Rainy": 4}[season_label],
    'is_weekend': is_weekend,
    'heating_type_Electric': int(heating_type == "Electric"),
    'heating_type_Gas': int(heating_type == "Gas"),
    'heating_type_None': int(heating_type == "None"),
    'cooling_type_AC': int(cooling_type == "AC"),
    'cooling_type_Fan': int(cooling_type == "Fan"),
    'cooling_type_None': int(cooling_type == "None"),
    'manual_override_Y': int(manual_override == "Yes"),
    'manual_override_N': int(manual_override == "No"),
    'income_per_person': income_per_person,
    'square_feet_per_person': square_feet_per_person,
    'high_income_flag': high_income_flag,
    'low_temp_flag': low_temp_flag,
    'season_spring': int(season_label == "spring"),
    'season_summer': int(season_label == "summer"),
    'season_fall': int(season_label == "fall"),  
    'season_winter': int(season_label == "winter"),
    'day_of_week_0': int(day_of_week == 0),
    'day_of_week_6': int(day_of_week == 6),
    'energy_star_home': int(energy_star_home)
}

model_columns = [
    'num_occupants',
    'house_size_sqft',
    'monthly_income',
    'outside_temp_celsius',
    'year',
    'month',
    'day',
    'season',
    'is_weekend',
    'heating_type_Electric',
    'heating_type_Gas',
    'heating_type_None',
    'cooling_type_AC',
    'cooling_type_Fan',
    'cooling_type_None',
    'manual_override_Y',
    'manual_override_N',
    'income_per_person',
    'square_feet_per_person',
    'high_income_flag',
    'low_temp_flag',
    'season_spring',
    'season_summer',
    'season_fall',  
    'season_winter',
    'day_of_week_0',
    'day_of_week_6'
]

# --- Prediction Section ---
st.markdown("---")
st.subheader("📈 Prediction")

input_df = pd.DataFrame([input_data])
try:
    input_df = input_df[model_columns]  # ensure correct order
except KeyError as e:
    st.error(f"Column mismatch: {e}")

if st.button("🔮 Predict Energy Consumption"):
    try:
        prediction = rf_model.predict(input_df)[0]
        st.success(f"⚡ Estimated Energy Consumption: **{prediction:.2f} kWh**")

        # --- SHAP Explanation ---
        explainer = shap.Explainer(rf_model, input_df)
        shap_values = explainer(input_df)

        st.subheader("🧾 Why this prediction?")
        st.markdown("The graph below shows the features that most influenced this prediction.")

        # Plot SHAP values
        fig, ax = plt.subplots()
        shap.plots.bar(shap_values[0], max_display=10, show=False)
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# --- About ---
st.markdown("---")
with st.expander("ℹ️ About this App"):
    st.markdown("""
        This dashboard predicts household energy consumption using a trained **Random Forest Regression** model.
        
        The prediction is based on demographic, environmental, and lifestyle-related inputs provided by the user.
        
        - Built  using Streamlit  
        - Powered by a machine learning model trained in Google Colab  
        - Uses SHAP for interpretability
    """)

