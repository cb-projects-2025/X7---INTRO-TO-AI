from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# Initialize FastAPI
app = FastAPI(title="Starbucks Spend Predictor API")

# Load the trained model pipeline
model = joblib.load("linear_regression_pipeline.pkl")

# Define the input schema
class InputData(BaseModel):
    cart_size: float
    num_customizations: float
    fulfillment_time_min: float
    customer_satisfaction: float
    order_month: int
    order_day: int
    order_hour: int
    is_rewards_member: int
    has_food_item: int
    order_ahead: int
    order_channel: str
    store_location_type: str
    region: str
    customer_age_group: str
    customer_gender: str
    drink_category: str

# Root endpoint
@app.get("/")
def root():
    return {"message": "Starbucks Spend Predictor API is running"}

# Health check endpoint
@app.get("/health")
def health():
    return {"status": "OK"}

# Prediction endpoint
@app.post("/predict")
def predict(data: InputData):
    # Convert input to DataFrame for the pipeline
    input_df = pd.DataFrame([data.dict()])
    
    # Compute missing features
    age_map = {'18-24': 0, '25-34': 1, '35-44': 2, '45-54': 3, '55+': 4, '65+': 5}
    input_df['customer_age_group_encoded'] = input_df['customer_age_group'].map(age_map).fillna(0)
    
    # For day_of_week_num, assume a default (e.g., 1 for Monday) or require it
    # Since it's missing, let's assume 1 (Monday)
    input_df['day_of_week_num'] = 1  # Default to Monday
    
    prediction = model.predict(input_df)
    return {"predicted_total_spend": float(prediction[0])}