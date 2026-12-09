"""Entrena el baseline y muestra metricas en validacion. Ejecutar: python -m src.train"""
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocesado import TARGET, construir_preprocesador, preprocesar

RUTA_DATOS = "data/stroke_dataset.csv"
SEMILLA = 42


def main():
    df = pd.read_csv(RUTA_DATOS)
    X, y = preprocesar(df), df[TARGET]

    # 60% train / 20% validacion / 20% test (el test NO se toca hasta el final)
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEMILLA)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.25, stratify=y_tv, random_state=SEMILLA)

    modelo = Pipeline([
        ("prep", construir_preprocesador()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    modelo.fit(X_train, y_train)

    pred = modelo.predict(X_val)
    proba = modelo.predict_proba(X_val)[:, 1]
    print(classification_report(y_val, pred, digits=3))
    print("AUC-ROC (val):", round(roc_auc_score(y_val, proba), 3))

    joblib.dump(modelo, "modelos/baseline.joblib")


if __name__ == "__main__":
    main()
