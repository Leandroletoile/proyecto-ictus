"""Preprocesado compartido por el entrenamiento y la API."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "stroke"
NUMERICAS = ["age", "avg_glucose_level", "bmi"]
BINARIAS = ["hypertension", "heart_disease"]
CATEGORICAS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]


def preprocesar(df: pd.DataFrame) -> pd.DataFrame:
    """Recibe un DataFrame y devuelve solo las features (sin id ni target)."""
    return df.drop(columns=["id", TARGET], errors="ignore")[NUMERICAS + BINARIAS + CATEGORICAS]


def construir_preprocesador() -> ColumnTransformer:
    """Imputa y escala lo numerico, codifica lo categorico. Se ajusta SOLO con train."""
    numericas = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categoricas = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("num", numericas, NUMERICAS),
        ("cat", categoricas, CATEGORICAS),
        ("bin", "passthrough", BINARIAS),
    ])
