"""API del prototipo de clasificacion de ictus.

Ejecutar (desde la raiz del proyecto):
    python -m uvicorn api.app:app --reload
Documentacion interactiva: http://127.0.0.1:8000/docs

Carga el paquete del modelo elegido (modelo + preprocesado + configuracion) de modelos/final/.
"""
import json
import os
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

RUTA_MODELO = os.getenv("RUTA_MODELO", "modelos/final")
AVISO = ("Prototipo de clasificacion basado en datos historicos: indica si el perfil del "
         "paciente se parece al de pacientes que tuvieron un ictus. No es un diagnostico ni "
         "predice un riesgo futuro; debe valorarlo un profesional sanitario.")

estado = {}


def cargar_paquete(ruta):
    with open(os.path.join(ruta, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    prep = joblib.load(os.path.join(ruta, "preprocesador.joblib"))
    if config["tipo"] == "logreg":
        modelo = joblib.load(os.path.join(ruta, "modelo.joblib"))
    else:
        import keras
        modelo = keras.models.load_model(os.path.join(ruta, "modelo.keras"))
    return config, prep, modelo


def probabilidad(config, modelo, X):
    if config["tipo"] == "logreg":
        return float(modelo.predict_proba(X)[0, 1])
    return float(modelo.predict(X, verbose=0).ravel()[0])


@asynccontextmanager
async def lifespan(app):
    config, prep, modelo = cargar_paquete(RUTA_MODELO)
    codificador = prep.named_transformers_["cat"]
    estado["config"], estado["prep"], estado["modelo"] = config, prep, modelo
    # Valores permitidos de cada variable categorica, leidos del propio preprocesador
    estado["categorias"] = {
        col: [str(v) for v in cats]
        for col, cats in zip(codificador.feature_names_in_, codificador.categories_)
    }
    yield
    estado.clear()


app = FastAPI(title="Clasificacion de ictus - Hospital F5", version="1.0", lifespan=lifespan)


class Paciente(BaseModel):
    gender: str = Field(description="Genero del paciente")
    age: float = Field(ge=0, le=120, description="Edad en anos")
    hypertension: int = Field(ge=0, le=1, description="1 si tiene hipertension, 0 si no")
    heart_disease: int = Field(ge=0, le=1, description="1 si tiene enfermedad cardiaca, 0 si no")
    ever_married: str = Field(description="Alguna vez casado/a (Yes / No)")
    work_type: str = Field(description="Tipo de trabajo")
    Residence_type: str = Field(description="Tipo de residencia (Urban / Rural)")
    avg_glucose_level: float = Field(gt=0, le=500, description="Glucosa media en sangre")
    bmi: Optional[float] = Field(default=None, gt=5, le=100,
                                 description="Indice de masa corporal (opcional)")
    smoking_status: str = Field(description="Habito de fumar")

    model_config = {"json_schema_extra": {"examples": [{
        "gender": "Male", "age": 67, "hypertension": 0, "heart_disease": 1,
        "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
        "avg_glucose_level": 228.69, "bmi": 36.6, "smoking_status": "formerly smoked"}]}}


class Prediccion(BaseModel):
    prediccion: int = Field(description="1 = clasificado como ictus, 0 = no")
    riesgo: str = Field(description="'alto' si la probabilidad supera el umbral, si no 'bajo'")
    probabilidad: float
    umbral: float
    modelo: str
    aviso: str


@app.get("/health")
def health():
    return {"status": "ok", "modelo": estado["config"]["nombre"],
            "umbral": estado["config"]["umbral"]}


@app.get("/opciones")
def opciones():
    """Valores permitidos de las variables categoricas."""
    return estado["categorias"]


@app.post("/predict", response_model=Prediccion)
def predict(paciente: Paciente):
    datos = paciente.model_dump()
    for col, validas in estado["categorias"].items():
        if datos[col] not in validas:
            raise HTTPException(
                status_code=422,
                detail=f"Valor no valido para '{col}': {datos[col]!r}. Opciones: {validas}")

    config = estado["config"]
    X = pd.DataFrame([datos])[config["columnas_entrada"]]
    X["bmi"] = X["bmi"].astype("float64")  # un bmi vacio pasa a NaN y lo imputa el preprocesado
    proba = probabilidad(config, estado["modelo"], estado["prep"].transform(X))
    pred = int(proba >= config["umbral"])
    return Prediccion(prediccion=pred, riesgo="alto" if pred else "bajo",
                      probabilidad=round(proba, 4), umbral=round(config["umbral"], 4),
                      modelo=config["nombre"], aviso=AVISO)
