"""Request/response models for the prediction API."""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE = {
    "age": 67, "sex": 1, "cp": 4, "trestbps": 160, "chol": 286, "fbs": 0,
    "restecg": 2, "thalach": 108, "exang": 1, "oldpeak": 1.5, "slope": 2,
    "ca": 3, "thal": 3,
}


class PatientFeatures(BaseModel):
    """One patient record using the UCI Cleveland encoding.

    ``ca`` and ``thal`` may be null; they are imputed by the model pipeline.
    """
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE})

    age: float = Field(..., ge=1, le=120, description="Age in years")
    sex: Literal[0, 1] = Field(..., description="1 = male, 0 = female")
    cp: Literal[1, 2, 3, 4] = Field(..., description="Chest pain: 1 typical angina, "
                                    "2 atypical, 3 non-anginal, 4 asymptomatic")
    trestbps: float = Field(..., gt=50, le=250, description="Resting blood pressure (mm Hg)")
    chol: float = Field(..., gt=50, le=700, description="Serum cholesterol (mg/dl)")
    fbs: Literal[0, 1] = Field(..., description="Fasting blood sugar > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(..., description="Resting ECG result")
    thalach: float = Field(..., gt=50, le=250, description="Maximum heart rate achieved")
    exang: Literal[0, 1] = Field(..., description="Exercise induced angina")
    oldpeak: float = Field(..., ge=-3, le=10, description="ST depression induced by exercise")
    slope: Literal[1, 2, 3] = Field(..., description="Slope of peak exercise ST segment")
    ca: Optional[Literal[0, 1, 2, 3]] = Field(None, description="# major vessels (0-3)")
    thal: Optional[Literal[3, 6, 7]] = Field(None, description="3 normal, 6 fixed, "
                                             "7 reversible defect")


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="1 = heart disease predicted")
    label: str
    probability_disease: float = Field(..., ge=0, le=1)
    confidence: float = Field(..., ge=0, le=1,
                              description="Probability of the predicted class")
    risk_band: str
    model_name: str
    model_version: str


class BatchRequest(BaseModel):
    patients: List[PatientFeatures] = Field(..., min_length=1, max_length=500)


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]
