# House Price Prediction API

A FastAPI-based machine learning API that predicts house prices using a real housing dataset.

## Problem Description

This API predicts house prices using a **Linear Regression** model trained on a real housing dataset with 545 samples. The model takes into account four key features:
- **Area**: Total area of the house in square feet
- **Bedrooms**: Number of bedrooms
- **Bathrooms**: Number of bathrooms  
- **Stories**: Number of floors/stories

The dataset contains real housing data with prices in Indian Rupees (₹).

## Model Choice Justification

**Linear Regression** was chosen for the following reasons:

1. **Simplicity**: Easy to understand, interpret, and deploy
2. **Fast Training**: Quick to train even with limited compute resources
3. **Interpretability**: Coefficients show direct relationship between features and price
4. **Low Complexity**: Minimal risk of overfitting with proper feature scaling
5. **Fast Inference**: Instant predictions suitable for real-time API deployment
6. **Baseline Performance**: Good starting point for regression problems
7. **Resource Efficient**: Low memory footprint for deployment

### Model Performance
Based on the training notebook:
- **R² Score**: ~0.67-0.70 (explains 67-70% of price variance)
- **RMSE**: ~₹900,000-1,100,000
- **MAE**: ~₹700,000-900,000

The model generalizes well with minimal overfitting (train/test R² difference < 0.05).

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Your Data
Make sure `Housing.csv` is in the same directory

### 3. Train the Model
Run the Jupyter notebook `housing_price_model_training.ipynb` or convert it to a Python script:

This will:
- Load the Housing.csv dataset (545 records)
- Perform exploratory data analysis
- Train a Linear Regression model with StandardScaler
- Save `model.pkl` and `scaler.pkl`
- Display performance metrics and visualizations

### 4. Run the API
```bash
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`

## API Endpoints

### 1. Health Check
**GET** `/`

Check if the API is running and model is loaded.

**Response:**
```json
{
  "status": "healthy",
  "message": "House Price Prediction API is running",
  "model_status": "loaded",
  "dataset": "Real Housing Dataset"
}
```

### 2. Predict House Price
**POST** `/predict`

Make a single price prediction.

**Request Body:**
```json
{
  "area": 5000,
  "bedrooms": 3,
  "bathrooms": 2,
  "stories": 2
}
```

**Response:**
```json
{
  "predicted_price": 5250000.50,
  "formatted_price": "5,250,000.50",
  "input_features": {
    "area": 5000,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 2
  }
}
```

### 3. Batch Predictions (Bonus Feature)
**POST** `/predict-batch`

Predict prices for multiple houses (max 50).

**Request Body:**
```json
{
  "houses": [
    {
      "area": 3000,
      "bedrooms": 2,
      "bathrooms": 1,
      "stories": 1
    },
    {
      "area": 8000,
      "bedrooms": 4,
      "bathrooms": 3,
      "stories": 3
    }
  ]
}
```

**Response:**
```json
{
  "predictions": [
    {
      "predicted_price": 3200000.00,
      "formatted_price": "3,200,000.00",
      "input_features": {...}
    },
    {
      "predicted_price": 7500000.00,
      "formatted_price": "7,500,000.00",
      "input_features": {...}
    }
  ],
  "count": 2
}
```

### 4. Model Information
**GET** `/model-info`

Get details about the trained model including coefficients.

**Response:**
```json
{
  "model_type": "Linear Regression",
  "problem_type": "regression",
  "target": "house_price",
  "features": ["area", "bedrooms", "bathrooms", "stories"],
  "model_coefficients": {
    "area": 1234.56,
    "bedrooms": 500000.00,
    "bathrooms": 750000.00,
    "stories": 300000.00
  },
  "intercept": 1000000.00,
  "dataset": "Real Housing Dataset (545 samples)",
  "scaling": "StandardScaler applied to all features"
}
```

### 5. Example Requests
**GET** `/examples`

Get example requests for testing.

## Usage Examples

### Using cURL

```bash
# Health check
curl http://localhost:8000/

# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "area": 5000,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 2
  }'

# Model info
curl http://localhost:8000/model-info
```

### Using Python Requests

```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "area": 5000,
        "bedrooms": 3,
        "bathrooms": 2,
        "stories": 2
    }
)
print(response.json())

# Batch prediction
response = requests.post(
    "http://localhost:8000/predict-batch",
    json={
        "houses": [
            {"area": 3000, "bedrooms": 2, "bathrooms": 1, "stories": 1},
            {"area": 8000, "bedrooms": 4, "bathrooms": 3, "stories": 3}
        ]
    }
)
print(response.json())
```

### Using FastAPI Interactive Docs

1. Start the server: `uvicorn main:app --reload`
2. Visit `http://localhost:8000/docs`
3. Try out the endpoints using the interactive Swagger UI interface
4. Or visit `http://localhost:8000/redoc` for ReDoc documentation

## Input Validation

The API validates all inputs using Pydantic:
- **area**: 1,000-20,000 sq ft (must be greater than 1000)
- **bedrooms**: 1-10
- **bathrooms**: 1-5  
- **stories**: 1-4

Invalid inputs will return a 422 Unprocessable Entity error with validation details.

## Error Handling

The API handles common errors gracefully:
- **400 Bad Request**: Invalid input or prediction failure
- **422 Unprocessable Entity**: Input validation errors (Pydantic)
- **503 Service Unavailable**: Model not loaded

All errors include descriptive messages to help debug issues.

## Project Structure

```
.
├── Housing.csv                          # Original dataset (545 samples)
├── housing_price_model_training.ipynb   # Model training notebook
├── main.py                              # FastAPI application
├── model.pkl                            # Trained Linear Regression model
├── scaler.pkl                           # StandardScaler for features
├── requirements.txt                     # Python dependencies
└── README.md                            # This file
```

## Dataset Information

**Source**: Real Housing Dataset (Kaggle)  
**Samples**: 545 houses  
**Features Used**: area, bedrooms, bathrooms, stories  
**Target**: price 
**Other Features Available**: mainroad, guestroom, basement, hotwaterheating, airconditioning, parking, prefarea, furnishingstatus (not used in current model)

## Assumptions & Limitations

### Assumptions
1. House prices have a linear relationship with the selected features
2. The dataset represents a specific housing market (likely Indian market)
3. All measurements are accurate and standardized
5. Feature scaling improves model performance

### Limitations
1. **Limited Features**: Only 4 out of 13 available features used
2. **Small Dataset**: 545 samples may not capture all market variations
3. **No Location Data**: Location is often the most important factor in real estate
4. **Linear Assumption**: May not capture complex non-linear relationships
5. **No Temporal Effects**: Doesn't account for market trends over time
6. **Static Model**: No online learning or automatic retraining
7. **Market Specific**: May not generalize to different housing markets

## Future Improvements

### Model Enhancements
- [ ] Add more features (location, amenities, furnishing status)
- [ ] Try ensemble models (Random Forest, Gradient Boosting)
- [ ] Implement feature engineering (area per bedroom, etc.)
- [ ] Add categorical feature encoding
- [ ] Experiment with polynomial features
- [ ] Implement cross-validation

### API Enhancements
- [ ] Add confidence intervals for predictions
- [ ] Implement model versioning
- [ ] Add prediction history logging
- [ ] Include data drift detection
- [ ] Add rate limiting
- [ ] Implement authentication and authorization
- [ ] Add caching for common requests
- [ ] Create async endpoints for better performance

### Deployment
- [ ] Docker containerization
- [ ] Deploy to cloud (AWS, GCP, Azure)
- [ ] Set up CI/CD pipeline
- [ ] Add monitoring and alerting
- [ ] Implement A/B testing for model updates

## Model Performance Details

The Linear Regression model was trained with:
- **Training/Test Split**: 80/20 (80% train, 20% test)
- **Feature Scaling**: StandardScaler (zero mean, unit variance)
- **Cross-Validation**: 5-fold CV performed
- **Regularization**: None (standard Linear Regression)

**Feature Importance** (based on scaled coefficients):
The model coefficients show the contribution of each feature (after scaling):
- Area: Largest positive coefficient
- Bathrooms: Strong positive coefficient  
- Bedrooms: Moderate positive coefficient
- Stories: Positive coefficient

Check `/model-info` endpoint for actual coefficient values.

## Testing

### Manual Testing
1. Start the server: `uvicorn main:app --reload`
2. Visit `http://localhost:8000/docs` for Swagger UI
3. Try the example requests from `/examples` endpoint
4. Test with your own values
5. Test error handling with invalid inputs (negative area, too many bedrooms, etc.)

### Example Test Cases
```python
# Test Case 1: Small house
{"area": 3000, "bedrooms": 2, "bathrooms": 1, "stories": 1}

# Test Case 2: Average house
{"area": 5000, "bedrooms": 3, "bathrooms": 2, "stories": 2}

# Test Case 3: Large house
{"area": 10000, "bedrooms": 5, "bathrooms": 3, "stories": 3}

# Test Case 4: Invalid input (should fail)
{"area": 500, "bedrooms": 2, "bathrooms": 1, "stories": 1}
```

## Bonus Features Implemented

✅ **Batch Prediction**: `/predict-batch` endpoint for multiple predictions  
✅ **Logging**: Server logs all predictions and errors  
✅ **Model Coefficients**: `/model-info` shows interpretable coefficients  
✅ **Input Validation**: Custom validators for realistic house features  
✅ **Example Endpoint**: `/examples` provides ready-to-use test cases

## Running the Application

### Development Mode
```bash
uvicorn main:app --reload
```

### Production Mode
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Testing Endpoints
```bash
# Health check
curl http://localhost:8000/

# Get examples
curl http://localhost:8000/examples

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"area": 5000, "bedrooms": 3, "bathrooms": 2, "stories": 2}'
```

## License

MIT License - Free to use for educational purposes.

## Author

Created for ML Model Inference with FastAPI class assignment.

## GitHub Repository

[Add your GitHub repository link here]

## Acknowledgments

- **Dataset**: Real Housing Dataset from Kaggle
- **Framework**: FastAPI for high-performance API development
- **ML Library**: scikit-learn for Linear Regression
- **Model**: Linear Regression with StandardScaler preprocessing