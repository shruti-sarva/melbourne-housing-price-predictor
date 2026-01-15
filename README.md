# melbourne-housing-price-predictor
A machine learning web app that predicts Melbourne housing prices for 3 suburbs using Random Forest regression, built with real sales data.

## Live Demo
https://melbourne-housing-price-predictor.streamlit.app/

## About
This project predicts property prices for three Melbourne suburbs:
- Glen Waverley (Premium)
- Clayton (Mid-range)
- Werribee (Affordable)s

## Model
- **Algorithm:** Random Forest Regression
- **R² Score:** 0.71
- **MAE:** A$219,122

## Features Used
- Bedrooms, Bathrooms, Car Spaces
- Land Size
- Property Type (House/Unit/Apartment)
- Suburb
- Month of Sale

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` - Web application
- `melbourne_housing_data.csv` - Dataset (234 records)
- `Melbourne_Housing_Analysis.ipynb` - Full analysis

## Author
Shruti Sarva
