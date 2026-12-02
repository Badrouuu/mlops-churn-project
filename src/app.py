import os
from typing import Literal
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Telco Churn Prediction API",
    description="API MLOps servant le modele enregistre dans MLflow Registry",
    version="1.0.0",
)

# Chargement du modele au demarrage (configurable via variable d'environnement)
MODEL_URI = os.getenv("MODEL_URI", "models/prediction_model")
model = None


@app.on_event("startup")
def load_model():
    global model
    try:
        model = mlflow.pyfunc.load_model(MODEL_URI)
        print(f"Modele charge avec succes depuis : {MODEL_URI}")
    except Exception as e:
        print(f"Attention : impossible de charger {MODEL_URI} ({e})")


# Contrat d'interface strict pour les donnees entrantes
class ClientFeatures(BaseModel):
    anciennete_mois: int = Field(..., ge=0, le=120, description="Anciennete en mois")
    facture_mensuelle: float = Field(..., gt=0, le=500, description="Montant facture mensuelle (euros)")
    appels_sav: int = Field(..., ge=0, le=50, description="Nombre d'appels au SAV")
    type_contrat: Literal["Mensuel", "Un_an", "Deux_ans"]


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_uri": MODEL_URI,
    }


@app.post("/predict")
def predict_churn(client: ClientFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Modele non disponible")

    input_df = pd.DataFrame([client.model_dump()])
    prediction = model.predict(input_df)[0]

    return {
        "churn_prediction": int(prediction),
        "risque": "Eleve" if int(prediction) == 1 else "Faible",
        "donnees_recues": client.model_dump(),
    }