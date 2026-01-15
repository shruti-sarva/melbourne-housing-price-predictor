import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

@st.cache_data
def load_and_train_model():
    df = pd.read_csv("melbourne_housing_data.csv")
    
    df = df.rename(columns={
        "ID": "id", "Suburb": "suburb", "Address": "address",
        "Property_Type": "property_type", "Bedrooms": "bedrooms",
        "Bathrooms": "bathrooms", "Car_Spaces": "car_spaces",
        "Land_Size_sqm": "land_size_sqm", "Sold_Price_AUD": "sold_price",
        "Sold_Date": "sold_date"
    })
    
    df["sold_date"] = pd.to_datetime(df["sold_date"], errors="coerce")
    
    # Imputation
    df["land_missing_flag"] = df["land_size_sqm"].isna().astype(int)
    df["land_size_sqm"] = df["land_size_sqm"].fillna(df["land_size_sqm"].median())
    df["bathrooms"] = df["bathrooms"].fillna(df["bathrooms"].median())
    df["car_spaces"] = df["car_spaces"].fillna(0)
    df["bedrooms"] = df["bedrooms"].fillna(df["bedrooms"].median())
    
    # Feature engineering
    df["sold_month"] = df["sold_date"].dt.month
    df["land_per_bedroom"] = df["land_size_sqm"] / df["bedrooms"]
    
    # One-hot encoding
    df = pd.get_dummies(df, columns=["suburb", "property_type"], drop_first=True, dtype=int)
    
    # Prepare features
    feature_cols = ["bedrooms", "bathrooms", "car_spaces", "land_size_sqm",
                    "land_missing_flag", "sold_month", "land_per_bedroom",
                    "suburb_Glen Waverley", "suburb_Werribee",
                    "property_type_House", "property_type_Unit"]
    
    X = df[feature_cols].copy()
    y = df["sold_price"]
    
    # Scale ONLY numerical columns
    num_cols = ["bedrooms", "bathrooms", "car_spaces", "land_size_sqm", "sold_month", "land_per_bedroom"]
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    return model, scaler, feature_cols, num_cols

# Load model
model, scaler, feature_cols, num_cols = load_and_train_model()

# App title
st.title("🏠 Melbourne Housing Price Predictor")
st.write("Enter property details to get price prediction")

# Input fields
col1, col2 = st.columns(2)

with col1:
    suburb = st.selectbox("Suburb", ["Clayton", "Glen Waverley", "Werribee"])
    property_type = st.selectbox("Property Type", ["House", "Unit", "Apartment"])
    bedrooms = st.slider("Bedrooms", 1, 8, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)

with col2:
    car_spaces = st.slider("Car Spaces", 0, 6, 2)
    land_size = st.number_input("Land Size (sqm)", min_value=50, max_value=1500, value=500)
    sold_month = st.selectbox("Month of Sale", [8, 9, 10, 11, 12, 1], 
                               format_func=lambda x: {1:"Jan", 8:"Aug", 9:"Sep", 10:"Oct", 11:"Nov", 12:"Dec"}[x])

# Predict button
if st.button("Predict Price", type="primary"):
    
    # Safe division
    land_per_bedroom = land_size / max(bedrooms, 1)
    
    input_data = {
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "car_spaces": car_spaces,
        "land_size_sqm": land_size,
        "land_missing_flag": 0,
        "sold_month": sold_month,
        "land_per_bedroom": land_per_bedroom,
        "suburb_Glen Waverley": 1 if suburb == "Glen Waverley" else 0,
        "suburb_Werribee": 1 if suburb == "Werribee" else 0,
        "property_type_House": 1 if property_type == "House" else 0,
        "property_type_Unit": 1 if property_type == "Unit" else 0
    }
    
    input_df = pd.DataFrame([input_data])
    
    # Scale ONLY numerical columns
    input_df[num_cols] = scaler.transform(input_df[num_cols])
    
    # Predict
    prediction = model.predict(input_df)[0]
    
    st.success(f"### Predicted Price: A${prediction:,.0f}")
    
    st.write("---")
    st.write("**Input Summary:**")
    st.write(f"📍 {suburb} | 🏠 {property_type} | 🛏️ {bedrooms} bed | 🛁 {bathrooms} bath | 🚗 {car_spaces} car | 📐 {land_size} sqm")