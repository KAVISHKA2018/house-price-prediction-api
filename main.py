from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator
import joblib
import numpy as np
from typing import List, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load trained model and scaler
try:
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    logger.info("Model and scaler loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None
    scaler = None

# Initialize FastAPI app
app = FastAPI(
    title="House Price Prediction API",
    description="API for predicting house prices based on property features using Linear Regression",
    version="1.0.0"
)

# Input schema with validation
class HouseFeatures(BaseModel):
    area: int = Field(
        ..., 
        gt=0, 
        le=20000,
        description="Area of the house in square feet",
        example=5000
    )
    bedrooms: int = Field(
        ..., 
        ge=1, 
        le=10,
        description="Number of bedrooms",
        example=3
    )
    bathrooms: int = Field(
        ..., 
        ge=1, 
        le=5,
        description="Number of bathrooms",
        example=2
    )
    stories: int = Field(
        ..., 
        ge=1, 
        le=4,
        description="Number of stories/floors",
        example=2
    )

    @validator('area')
    def validate_area(cls, v):
        if v < 1000:
            raise ValueError('Area seems too small for a house')
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "area": 5000,
                "bedrooms": 3,
                "bathrooms": 2,
                "stories": 2
            }
        }

# Output schema
class PredictionOutput(BaseModel):
    predicted_price: float = Field(..., description="Predicted house price")
    formatted_price: str = Field(..., description="Formatted price string")
    input_features: dict = Field(..., description="Input features used for prediction")

class BatchPredictionInput(BaseModel):
    houses: List[HouseFeatures] = Field(..., max_items=50, description="List of houses (max 50)")

class BatchPredictionOutput(BaseModel):
    predictions: List[PredictionOutput]
    count: int

# Health check endpoint
@app.get("/", tags=["Health"])
def health_check():
    """
    Health check endpoint to verify API is running
    """
    model_status = "loaded" if model is not None else "not loaded"
    return {
        "status": "healthy",
        "message": "House Price Prediction API is running",
        "model_status": model_status,
        "dataset": "Real Housing Dataset"
    }

# Main prediction endpoint
@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
def predict(house: HouseFeatures):
    """
    Predict house price based on input features
    
    - **area**: Area of the house in square feet (1000-20000)
    - **bedrooms**: Number of bedrooms (1-10)
    - **bathrooms**: Number of bathrooms (1-5)
    - **stories**: Number of stories/floors (1-4)
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input to array in the correct order
        features = np.array([[
            house.area,
            house.bedrooms,
            house.bathrooms,
            house.stories
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        logger.info(f"Prediction made: ₹{prediction:,.2f}")
        
        return PredictionOutput(
            predicted_price=round(prediction, 2),
            formatted_price=f"{prediction:,.2f}",
            input_features={
                "area": house.area,
                "bedrooms": house.bedrooms,
                "bathrooms": house.bathrooms,
                "stories": house.stories
            }
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

# Batch prediction endpoint (Bonus)
@app.post("/predict-batch", response_model=BatchPredictionOutput, tags=["Prediction"])
def predict_batch(batch: BatchPredictionInput):
    """
    Predict prices for multiple houses at once (max 50)
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        predictions = []
        for house in batch.houses:
            pred = predict(house)
            predictions.append(pred)
        
        return BatchPredictionOutput(
            predictions=predictions,
            count=len(predictions)
        )
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {str(e)}")

# Model info endpoint
@app.get("/model-info", tags=["Information"])
def model_info():
    """
    Get information about the trained model
    """
    if model is None:
        return {"error": "Model not loaded"}
    
    return {
        "model_type": "Linear Regression",
        "problem_type": "regression",
        "target": "house_price",
        "features": [
            "area",
            "bedrooms",
            "bathrooms",
            "stories"
        ],
        "feature_descriptions": {
            "area": "Area of the house in square feet",
            "bedrooms": "Number of bedrooms",
            "bathrooms": "Number of bathrooms",
            "stories": "Number of stories/floors"
        },
        "model_coefficients": {
            "area": float(model.coef_[0]),
            "bedrooms": float(model.coef_[1]),
            "bathrooms": float(model.coef_[2]),
            "stories": float(model.coef_[3])
        },
        "intercept": float(model.intercept_),
        "dataset": "Real Housing Dataset (545 samples)",
        "scaling": "StandardScaler applied to all features"
    }

# Get example requests
@app.get("/examples", tags=["Information"])
def get_examples():
    """
    Get example requests for testing the API
    """
    return {
        "examples": [
            {
                "description": "Small compact house",
                "request": {
                    "area": 3000,
                    "bedrooms": 2,
                    "bathrooms": 1,
                    "stories": 1
                }
            },
            {
                "description": "Average family home",
                "request": {
                    "area": 5000,
                    "bedrooms": 3,
                    "bathrooms": 2,
                    "stories": 2
                }
            },
            {
                "description": "Large luxury house",
                "request": {
                    "area": 8000,
                    "bedrooms": 4,
                    "bathrooms": 3,
                    "stories": 3
                }
            },
            {
                "description": "Very large estate",
                "request": {
                    "area": 12000,
                    "bedrooms": 5,
                    "bathrooms": 4,
                    "stories": 2
                }
            }
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)