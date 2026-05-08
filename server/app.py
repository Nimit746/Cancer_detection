"""
Cancer Detection FastAPI Server
================================
A FastAPI server that provides cancer detection predictions using three different
machine learning models:
- Logistic Regression
- Random Forest
- Decision Tree

All models are pre-trained on the Wisconsin Breast Cancer dataset.
"""

import os
from typing import Optional
from pathlib import Path

import numpy as np
import joblib as jb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ============================================================================
# App Configuration
# ============================================================================

app = FastAPI(
    title="Cancer Detection API",
    description="Predict breast cancer diagnosis using ML models (Logistic Regression, Random Forest, Decision Tree)",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Configuration - Allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=['https://cancerdetection7.onrender.com'],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Load Pre-trained Models
# ============================================================================

MODEL_DIR = Path(__file__).parent / "models"

try:
    logistic_model = jb.load(MODEL_DIR / "logistic.pkl")
    random_forest_model = jb.load(MODEL_DIR / "random_forest.pkl")
    decision_tree_model = jb.load(MODEL_DIR / "decision_tree.pkl")
    print("✅ All models loaded successfully!")
except FileNotFoundError as e:
    print(f"❌ Error loading models: {e}")
    logistic_model = None
    random_forest_model = None
    decision_tree_model = None


# ============================================================================
# Pydantic Schemas
# ============================================================================

class CancerFeatures(BaseModel):
    """
    Input features for breast cancer prediction.
    Based on Wisconsin Breast Cancer Dataset features.
    """
    # Mean features
    radius_mean: float = Field(..., description="Mean of distances from center to points on the perimeter")
    texture_mean: float = Field(..., description="Standard deviation of gray-scale values")
    perimeter_mean: float = Field(..., description="Mean perimeter of cell nuclei")
    area_mean: float = Field(..., description="Mean area of cell nuclei")
    smoothness_mean: float = Field(..., description="Local variation in radius lengths")
    compactness_mean: float = Field(..., description="Perimeter^2 / area - 1.0")
    concavity_mean: float = Field(..., description="Severity of concave portions of the contour")
    concave_points_mean: float = Field(..., description="Number of concave portions of the contour")
    symmetry_mean: float = Field(..., description="Symmetry of cell nuclei")
    fractal_dimension_mean: float = Field(..., description="Coastline approximation - 1")
    
    # Standard error features
    radius_se: float = Field(..., description="Standard error of radius")
    texture_se: float = Field(..., description="Standard error of texture")
    perimeter_se: float = Field(..., description="Standard error of perimeter")
    area_se: float = Field(..., description="Standard error of area")
    smoothness_se: float = Field(..., description="Standard error of smoothness")
    compactness_se: float = Field(..., description="Standard error of compactness")
    concavity_se: float = Field(..., description="Standard error of concavity")
    concave_points_se: float = Field(..., description="Standard error of concave points")
    symmetry_se: float = Field(..., description="Standard error of symmetry")
    fractal_dimension_se: float = Field(..., description="Standard error of fractal dimension")
    
    # Worst features
    radius_worst: float = Field(..., description="Worst (largest) radius")
    texture_worst: float = Field(..., description="Worst texture")
    perimeter_worst: float = Field(..., description="Worst perimeter")
    area_worst: float = Field(..., description="Worst area")
    smoothness_worst: float = Field(..., description="Worst smoothness")
    compactness_worst: float = Field(..., description="Worst compactness")
    concavity_worst: float = Field(..., description="Worst concavity")
    concave_points_worst: float = Field(..., description="Worst concave points")
    symmetry_worst: float = Field(..., description="Worst symmetry")
    fractal_dimension_worst: float = Field(..., description="Worst fractal dimension")

    class Config:
        json_schema_extra = {
            "example": {
                "radius_mean": 17.99,
                "texture_mean": 10.38,
                "perimeter_mean": 122.8,
                "area_mean": 1001.0,
                "smoothness_mean": 0.1184,
                "compactness_mean": 0.2776,
                "concavity_mean": 0.3001,
                "concave_points_mean": 0.1471,
                "symmetry_mean": 0.2419,
                "fractal_dimension_mean": 0.07871,
                "radius_se": 1.095,
                "texture_se": 0.9053,
                "perimeter_se": 8.589,
                "area_se": 153.4,
                "smoothness_se": 0.006399,
                "compactness_se": 0.04904,
                "concavity_se": 0.05373,
                "concave_points_se": 0.01587,
                "symmetry_se": 0.03003,
                "fractal_dimension_se": 0.006193,
                "radius_worst": 25.38,
                "texture_worst": 17.33,
                "perimeter_worst": 184.6,
                "area_worst": 2019.0,
                "smoothness_worst": 0.1622,
                "compactness_worst": 0.6656,
                "concavity_worst": 0.7119,
                "concave_points_worst": 0.2654,
                "symmetry_worst": 0.4601,
                "fractal_dimension_worst": 0.1189
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for individual model prediction."""
    model_name: str
    prediction: int
    diagnosis: str
    confidence: Optional[float] = None


class AllPredictionsResponse(BaseModel):
    """Response schema for all model predictions."""
    logistic_regression: PredictionResponse
    random_forest: PredictionResponse
    decision_tree: PredictionResponse
    consensus: str
    message: str


# ============================================================================
# Helper Functions
# ============================================================================

def features_to_array(features: CancerFeatures) -> np.ndarray:
    """Convert CancerFeatures Pydantic model to numpy array for prediction."""
    return np.array([[
        features.radius_mean,
        features.texture_mean,
        features.perimeter_mean,
        features.area_mean,
        features.smoothness_mean,
        features.compactness_mean,
        features.concavity_mean,
        features.concave_points_mean,
        features.symmetry_mean,
        features.fractal_dimension_mean,
        features.radius_se,
        features.texture_se,
        features.perimeter_se,
        features.area_se,
        features.smoothness_se,
        features.compactness_se,
        features.concavity_se,
        features.concave_points_se,
        features.symmetry_se,
        features.fractal_dimension_se,
        features.radius_worst,
        features.texture_worst,
        features.perimeter_worst,
        features.area_worst,
        features.smoothness_worst,
        features.compactness_worst,
        features.concavity_worst,
        features.concave_points_worst,
        features.symmetry_worst,
        features.fractal_dimension_worst
    ]])


def get_diagnosis(prediction: int) -> str:
    """Convert numeric prediction to diagnosis string."""
    return "Malignant (Cancerous)" if prediction == 1 else "Benign (Non-Cancerous)"


def get_confidence(model, features: np.ndarray) -> Optional[float]:
    """Get prediction confidence/probability if available."""
    try:
        proba = model.predict_proba(features)
        return float(max(proba[0]))
    except AttributeError:
        return None


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", tags=["Health"])
async def root():
    """Root endpoint - API health check."""
    return {
        "message": "🏥 Cancer Detection API is running!",
        "version": "1.0.0",
        "models_available": {
            "logistic_regression": logistic_model is not None,
            "random_forest": random_forest_model is not None,
            "decision_tree": decision_tree_model is not None
        },
        "documentation": "/docs"
    }


@app.get("/health", tags=["Health"])
@app.head("/")
async def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy",
        "models_loaded": all([logistic_model, random_forest_model, decision_tree_model])
    }


@app.post("/predict/logistic", response_model=PredictionResponse, tags=["Predictions"])
async def predict_logistic(features: CancerFeatures):
    """
    Predict cancer diagnosis using Logistic Regression model.
    
    Returns prediction (0: Benign, 1: Malignant) with confidence percentage.
    """
    if logistic_model is None:
        raise HTTPException(status_code=503, detail="Logistic Regression model not loaded")
    
    X = features_to_array(features)
    prediction = int(logistic_model.predict(X)[0])
    confidence = get_confidence(logistic_model, X)
    
    return PredictionResponse(
        model_name="Logistic Regression",
        prediction=prediction,
        diagnosis=get_diagnosis(prediction),
        confidence=round(confidence * 100, 2) if confidence else None
    )


@app.post("/predict/random-forest", response_model=PredictionResponse, tags=["Predictions"])
async def predict_random_forest(features: CancerFeatures):
    """
    Predict cancer diagnosis using Random Forest model.
    
    Returns prediction (0: Benign, 1: Malignant) with confidence percentage.
    """
    if random_forest_model is None:
        raise HTTPException(status_code=503, detail="Random Forest model not loaded")
    
    X = features_to_array(features)
    prediction = int(random_forest_model.predict(X)[0])
    confidence = get_confidence(random_forest_model, X)
    
    return PredictionResponse(
        model_name="Random Forest",
        prediction=prediction,
        diagnosis=get_diagnosis(prediction),
        confidence=round(confidence * 100, 2) if confidence else None
    )


@app.post("/predict/decision-tree", response_model=PredictionResponse, tags=["Predictions"])
async def predict_decision_tree(features: CancerFeatures):
    """
    Predict cancer diagnosis using Decision Tree model.
    
    Returns prediction (0: Benign, 1: Malignant) with confidence percentage.
    """
    if decision_tree_model is None:
        raise HTTPException(status_code=503, detail="Decision Tree model not loaded")
    
    X = features_to_array(features)
    prediction = int(decision_tree_model.predict(X)[0])
    confidence = get_confidence(decision_tree_model, X)
    
    return PredictionResponse(
        model_name="Decision Tree",
        prediction=prediction,
        diagnosis=get_diagnosis(prediction),
        confidence=round(confidence * 100, 2) if confidence else None
    )


@app.post("/predict/all", response_model=AllPredictionsResponse, tags=["Predictions"])
async def predict_all_models(features: CancerFeatures):
    """
    Get predictions from all three models at once.
    
    Also provides a consensus diagnosis based on majority voting.
    """
    if not all([logistic_model, random_forest_model, decision_tree_model]):
        raise HTTPException(status_code=503, detail="One or more models not loaded")
    
    X = features_to_array(features)
    
    # Get predictions from all models
    lr_pred = int(logistic_model.predict(X)[0])
    rf_pred = int(random_forest_model.predict(X)[0])
    dt_pred = int(decision_tree_model.predict(X)[0])
    
    # Calculate consensus (majority voting)
    predictions = [lr_pred, rf_pred, dt_pred]
    consensus = 1 if sum(predictions) >= 2 else 0
    
    return AllPredictionsResponse(
        logistic_regression=PredictionResponse(
            model_name="Logistic Regression",
            prediction=lr_pred,
            diagnosis=get_diagnosis(lr_pred),
            confidence=round(get_confidence(logistic_model, X) * 100, 2) if get_confidence(logistic_model, X) else None
        ),
        random_forest=PredictionResponse(
            model_name="Random Forest",
            prediction=rf_pred,
            diagnosis=get_diagnosis(rf_pred),
            confidence=round(get_confidence(random_forest_model, X) * 100, 2) if get_confidence(random_forest_model, X) else None
        ),
        decision_tree=PredictionResponse(
            model_name="Decision Tree",
            prediction=dt_pred,
            diagnosis=get_diagnosis(dt_pred),
            confidence=round(get_confidence(decision_tree_model, X) * 100, 2) if get_confidence(decision_tree_model, X) else None
        ),
        consensus=get_diagnosis(consensus),
        message=f"Based on majority voting ({sum(predictions)}/3 models), the consensus diagnosis is: {get_diagnosis(consensus)}"
    )


@app.get("/models/info", tags=["Models"])
async def get_model_info():
    """Get information about the loaded models."""
    return {
        "models": {
            "logistic_regression": {
                "name": "Logistic Regression",
                "loaded": logistic_model is not None,
                "description": "Linear model for binary classification with probability estimates"
            },
            "random_forest": {
                "name": "Random Forest",
                "loaded": random_forest_model is not None,
                "description": "Ensemble of decision trees with high accuracy and stability"
            },
            "decision_tree": {
                "name": "Decision Tree",
                "loaded": decision_tree_model is not None,
                "description": "Single tree model with interpretable decision rules"
            }
        },
        "feature_count": 30,
        "target_classes": {
            0: "Benign (Non-Cancerous)",
            1: "Malignant (Cancerous)"
        }
    }


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
