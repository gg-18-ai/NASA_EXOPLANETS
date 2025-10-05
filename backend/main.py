import os
import sys
import joblib
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.exceptions import NotFittedError

from MachineLearning import ExoplanetClassifier

sys.modules['__main__'].ExoplanetClassifier = ExoplanetClassifier

app = FastAPI(
    title="Exoplanet Classifier API",
    description="An API to use a pre-trained ML model for exoplanet classification.",
    version="2.0.0"
)

origins = [
    "http://localhost",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_DIR = "models"
PRETRAINED_MODEL_PATH = os.path.join(MODELS_DIR, "exoplanet_classifier.pkl")

# --- Pydantic Models ---
class ModelDetailsResponse(BaseModel):
    feature_names: list[str]

class PredictRequest(BaseModel):
    features: List[float]

class PredictResponse(BaseModel):
    prediction: str
    prediction_label: int
    confidence: float

class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float

class FeatureImportanceResponse(BaseModel):
    importances: List[FeatureImportanceItem]

# --- API Endpoints ---
@app.get("/model_details", response_model=ModelDetailsResponse)
async def get_model_details():
    if not os.path.exists(PRETRAINED_MODEL_PATH):
        raise HTTPException(status_code=404, detail=f"Pre-trained model not found at {PRETRAINED_MODEL_PATH}.")
    
    try:
        loaded_data = joblib.load(PRETRAINED_MODEL_PATH)
        if 'feature_names' not in loaded_data:
             raise HTTPException(status_code=501, detail="Model file is missing 'feature_names' key.")
        return {"feature_names": loaded_data['feature_names']}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading pre-trained model: {str(e)}")

@app.get("/feature_importance", response_model=FeatureImportanceResponse)
async def get_feature_importance():
    """
    Returns the top 10 most important features from the model.
    """
    if not os.path.exists(PRETRAINED_MODEL_PATH):
        raise HTTPException(status_code=404, detail="Pre-trained model not found.")

    try:
        loaded_data = joblib.load(PRETRAINED_MODEL_PATH)
        model = loaded_data.get('model')
        feature_names = loaded_data.get('feature_names')

        if not model or not feature_names:
            raise ValueError("Invalid model file.")

        importances = model.feature_importances_
        
        feature_importance_list = [
            {"feature": name, "importance": score}
            for name, score in zip(feature_names, importances)
        ]
        
        sorted_importances = sorted(feature_importance_list, key=lambda x: x['importance'], reverse=True)
        
        return {"importances": sorted_importances[:10]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")

@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    if not os.path.exists(PRETRAINED_MODEL_PATH):
        raise HTTPException(status_code=404, detail="Pre-trained model not found.")

    try:
        loaded_data = joblib.load(PRETRAINED_MODEL_PATH)
        classifier = loaded_data.get('model_class')
        feature_names = loaded_data.get('feature_names')

        if not classifier or not feature_names:
            raise ValueError("Invalid model file: 'model_class' or 'feature_names' not found.")

        if len(req.features) != len(feature_names):
            raise ValueError(f"Invalid number of features. Expected {len(feature_names)}, got {len(req.features)}.")

        input_data = dict(zip(feature_names, req.features))
        
        prediction_result = classifier.predict(input_data)
        
        is_exoplanet = prediction_result['prediction'] == 'EXOPLANET'
        
        return {
            "prediction": "Confirmed Exoplanet" if is_exoplanet else "Not an Exoplanet",
            "prediction_label": 1 if is_exoplanet else 0,
            "confidence": prediction_result['confidence']
        }
    
    except (NotFittedError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")
