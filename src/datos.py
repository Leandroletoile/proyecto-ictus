"""Carga y particion de datos compartidas por todos los modelos."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocesado import TARGET, preprocesar

RUTA_DATOS = "data/stroke_dataset.csv"
SEMILLA = 42


def cargar_y_dividir():
    """60 % train / 20 % validacion / 20 % test, estratificado y con semilla fija.

    Todos los modelos usan exactamente esta particion para que sean comparables.
    """
    df = pd.read_csv(RUTA_DATOS)
    X, y = preprocesar(df), df[TARGET]
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEMILLA)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.25, stratify=y_tv, random_state=SEMILLA)
    return X_train, X_val, X_test, y_train, y_val, y_test
