import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 1. Page Configuration and Title
st.set_page_config(
    page_title="Taxi Trip Price Prediction",
    page_icon="🚖",
    layout="centered"
)

st.title("🚖 Taxi Trip Price Prediction App")
st.write("Enter the trip details below to estimate the total ride cost.")

# 2. Sidebar / Info Panel
st.sidebar.header("About the Model")
st.sidebar.write("This app uses a trained Lasso Regression model to predict taxi trip prices based on distance, duration, traffic conditions, and other trip dynamics.")

# --- NOTE: How to load your model and scaler ---
# In your notebook, you used a StandardScaler and a Lasso model.
# To make this app work fully, make sure to save them from your notebook first using:
# import pickle
# pickle.dump(modelLasso, open('lasso_model.pkl', 'wb'))
# pickle.dump(scaler, open('scaler.pkl', 'wb'))

@st.cache_resource
def load_saved_artifacts():
    try:
        # Load your trained lasso model and standard scaler
        model = pickle.load(open("lasso_model.pkl", "rb"))
        scaler = pickle.load(open("scaler.pkl", "rb"))
        return model, scaler
    except FileNotFoundError:
        st.warning("⚠️ Saved model files ('lasso_model.pkl' / 'scaler.pkl') not found. Using a mockup layout mode.")
        return None, None

model, scaler = load_saved_artifacts()

# 3. User Inputs matching your dataset columns
st.subheader("Trip Parameters")

col1, col2 = st.columns(2)

with col1:
    trip_distance = st.number_input("Trip Distance (km)", min_value=0.0, max_value=200.0, value=15.0, step=0.1)
    trip_duration = st.number_input("Trip Duration (minutes)", min_value=1.0, max_value=240.0, value=30.0, step=0.5)
    passenger_count = st.slider("Passenger Count", min_value=1, max_value=4, value=1)
    base_fare = st.number_input("Base Fare ($)", min_value=0.0, max_value=10.0, value=3.5, step=0.1)

with col2:
    per_km_rate = st.number_input("Per Km Rate ($)", min_value=0.0, max_value=5.0, value=1.2, step=0.05)
    per_minute_rate = st.number_input("Per Minute Rate ($)", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
    
    # Categorical fields matching your exact notebook unique categories
    time_of_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])
    day_of_week = st.selectbox("Day of the Week", ["Weekday", "Weekend"])
    traffic_conditions = st.selectbox("Traffic Conditions", ["Low", "Medium", "High"])
    weather = st.selectbox("Weather Condition", ["Clear", "Rain", "Snow"])

# 4. Processing User Input to match model feature columns
if st.button("Calculate Estimated Price", type="primary"):
    
    # Reconstructing the exact one-hot encoded columns your model trained on:
    # Features from your notebook feature importance map:
    # ['Trip_Distance_km', 'Passenger_Count', 'Base_Fare', 'Per_Km_Rate', 'Per_Minute_Rate', 'Trip_Duration_Minutes', 
    #  'Time_of_Day_Evening', 'Time_of_Day_Morning', 'Time_of_Day_Night', 'Day_of_Week_Weekend', 
    #  'Traffic_Conditions_Low', 'Traffic_Conditions_Medium', 'Weather_Rain', 'Weather_Snow']
    
    input_data = {
        "Trip_Distance_km": trip_distance,
        "Passenger_Count": passenger_count,
        "Base_Fare": base_fare,
        "Per_Km_Rate": per_km_rate,
        "Per_Minute_Rate": per_minute_rate,
        "Trip_Duration_Minutes": trip_duration,
        
        # One-hot encoded Categoricals (True/False or 1/0)
        "Time_of_Day_Evening": 1 if time_of_day == "Evening" else 0,
        "Time_of_Day_Morning": 1 if time_of_day == "Morning" else 0,
        "Time_of_Day_Night": 1 if time_of_day == "Night" else 0,
        "Day_of_Week_Weekend": 1 if day_of_week == "Weekend" else 0,
        "Traffic_Conditions_Low": 1 if traffic_conditions == "Low" else 0,
        "Traffic_Conditions_Medium": 1 if traffic_conditions == "Medium" else 0,
        "Weather_Rain": 1 if weather == "Rain" else 0,
        "Weather_Snow": 1 if weather == "Snow" else 0
    }
    
    # Convert input to DataFrame
    input_df = pd.DataFrame([input_data])
    
    if model is not None and scaler is not None:
        # Scale the numerical/all inputs exactly how X_train_scaled was produced
        scaled_input = scaler.transform(input_df)
        
        # Make Prediction
        prediction = model.predict(scaled_input)[0]
        
        # Display Result Safely
        st.success(f"### Predicted Trip Price: ${max(0.0, prediction):.2f}")
    else:
        # Demonstration Mode fallback calculation if pickle files aren't uploaded yet
        st.info("💡 **Demo Calculation Mode (Real model pickle files not attached):**")
        dummy_calc = base_fare + (trip_distance * per_km_rate) + (trip_duration * per_minute_rate)
        if traffic_conditions == "High": dummy_calc *= 1.2
        st.success(f"### Estimated Trip Price (Demo Mode): ${dummy_calc:.2f}")
