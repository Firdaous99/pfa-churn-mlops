import sys
from pathlib import Path
from typing import Optional

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_prep import encode_features

app = FastAPI(title="Churn Prediction API", version="1.0")

MODEL_URI = "models:/churn_predictor@staging"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model(MODEL_URI)

TRAIN_COLUMNS = pd.read_csv(
    Path(__file__).resolve().parent.parent / "data" / "processed" / "train.csv"
).drop(columns=["Churn"]).columns.tolist()


class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@app.get("/")
def root():
    return {"message": "Churn Prediction API — utilisez POST /predict"}


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_URI}


@app.post("/predict")
def predict(customer: CustomerData):
    df = pd.DataFrame([customer.model_dump()])
    df["Churn"] = "No"  # placeholder requis par encode_features
    encoded = encode_features(df).drop(columns=["Churn"])

    # Aligner les colonnes avec celles utilisées à l'entraînement
    encoded = encoded.reindex(columns=TRAIN_COLUMNS, fill_value=0)

    prediction = int(model.predict(encoded)[0])

    # Probabilité que le client appartienne à la classe "Churn = Yes"
    probability = float(model.predict_proba(encoded)[0][1])

    return {
    "churn_prediction": "Yes" if prediction == 1 else "No",
    #"churn_probability": f"{probability * 100:.2f}%"
    "churn_probability": round(probability, 4)  # ex: 0.7834
    
}
