import os
from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.impute import SimpleImputer

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR.parent / "models" / "hotel_cancellation_pipeline.joblib"))
artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
FEATURE_NAMES = artifact["feature_names"]
CATEGORICAL_FEATURES = artifact["categorical_features"]
TARGET_NAMES = {int(k): v for k, v in artifact["target_names"].items()}

def _patch_sklearn_compatibility(est):
    """Ensure SimpleImputer artifacts pickled on older scikit-learn versions have _fill_dtype."""
    if isinstance(est, SimpleImputer) and hasattr(est, "_fit_dtype") and not hasattr(est, "_fill_dtype"):
        est._fill_dtype = est._fit_dtype
    if hasattr(est, "steps"):
        for _, step in est.steps:
            _patch_sklearn_compatibility(step)
    if hasattr(est, "transformers_"):
        for _, trans, _ in est.transformers_:
            _patch_sklearn_compatibility(trans)

_patch_sklearn_compatibility(pipeline)

app = FastAPI(
    title="Hotel Booking Cancellation API",
    description=(
        "Educational demonstration only. The model was trained on a balanced (oversampled) dataset, "
        "so the probabilities are higher than the real cancellation rate: use the prediction, "
        "or compare probabilities between bookings."
    ),
    version="1.0.0"
)

class PredictionInput(BaseModel):
    features: dict[str, Union[float, str, None]]

def to_model_value(name, value):
    if value is None:
        return np.nan
    if name in CATEGORICAL_FEATURES and isinstance(value, float) and value.is_integer():
        return str(int(value))
    return value

@app.get("/")
def home():
    return {
        "message": "Hotel Booking Cancellation API is running",
        "docs": "/docs",
        "prediction_endpoint": "/predict"
    }

@app.post("/predict")
def predict(payload: PredictionInput):
    received = payload.features
    missing = [name for name in FEATURE_NAMES if name not in received]
    extra = [name for name in received if name not in FEATURE_NAMES]

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Input features do not match the model requirements",
                "missing_features": missing,
                "unexpected_features": extra
            }
        )

    try:
        input_df = pd.DataFrame(
            [[to_model_value(name, received[name]) for name in FEATURE_NAMES]],
            columns=FEATURE_NAMES
        )
        input_df[CATEGORICAL_FEATURES] = input_df[CATEGORICAL_FEATURES].astype(object)

        prediction = int(pipeline.predict(input_df)[0])
        probabilities = pipeline.predict_proba(input_df)[0]

        return {
            "prediction": TARGET_NAMES[prediction],
            "class_id": prediction,
            "probabilities": {
                TARGET_NAMES[int(class_id)]: round(float(prob), 4)
                for class_id, prob in zip(pipeline.classes_, probabilities)
            }
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
