"""ROL: Engineer 1 — API con FastAPI que expone el modelo."""
import os
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from train import FEATURES, MODEL_PATH, train_and_save

MODEL_VERSION = "1.0"

# Si el modelo aún no existe (primer arranque en Replit), se entrena automáticamente.
if not os.path.exists(MODEL_PATH):
    train_and_save()
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Titanic – Probabilidad de supervivencia", version=MODEL_VERSION)


class Pasajero(BaseModel):
    """Validación de entrada: rechaza datos fuera de rango antes de llegar al modelo."""
    Pclass: Literal[1, 2, 3]
    Sex: Literal["male", "female"]
    Age: float = Field(ge=0, le=100)
    SibSp: int = Field(ge=0, le=10)
    Parch: int = Field(ge=0, le=10)
    Fare: float = Field(ge=0, le=600)
    Embarked: Literal["C", "Q", "S"]


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict")
def predict(p: Pasajero):
    # No se guarda ni se imprime lo que ingresa el usuario (restricción de privacidad).
    X = pd.DataFrame([p.model_dump()])[FEATURES]
    X["Pclass"] = X["Pclass"].astype(str)
    prob = float(model.predict_proba(X)[0, 1])
    return {
        "survived": int(prob >= 0.5),
        "probability": round(prob, 4),
        "model_version": MODEL_VERSION,
    }


# El formulario HTML se sirve desde la misma API (evita problemas de CORS).
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")
