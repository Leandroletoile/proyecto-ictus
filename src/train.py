"""Entrena el baseline (regresion logistica) y muestra metricas en validacion.

Ejecutar: python -m src.train
"""
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.datos import cargar_y_dividir
from src.evaluacion import metricas
from src.preprocesado import construir_preprocesador


def main():
    X_train, X_val, _X_test, y_train, y_val, _y_test = cargar_y_dividir()

    modelo = Pipeline([
        ("prep", construir_preprocesador()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    modelo.fit(X_train, y_train)

    m = metricas(y_val, modelo.predict_proba(X_val)[:, 1], umbral=0.5)
    print("Baseline en VALIDACION (umbral 0.5):")
    for k in ["recall", "precision", "f1", "auc_roc"]:
        print(f"  {k:10s} {m[k]:.3f}")
    print(f"  matriz de confusion: tn={m['tn']} fp={m['fp']} fn={m['fn']} tp={m['tp']}")

    joblib.dump(modelo, "modelos/baseline.joblib")


if __name__ == "__main__":
    main()
