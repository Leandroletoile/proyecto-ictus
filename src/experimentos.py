"""Experimentos registrados en MLflow (baseline y redes neuronales).

Ejecutar:  python -m src.experimentos
Ver:       python -m mlflow ui --backend-store-uri sqlite:///mlflow.db

Reglas del proyecto:
  * Todos los experimentos usan la misma particion train/validacion/test (src/datos.py).
  * Se registran SIEMPRE las mismas metricas, en train y en validacion. El TEST no se toca aqui.
  * Cada run guarda el paquete del modelo: modelo + preprocesado + configuracion.
  * Regla de eleccion del modelo final (ver elegir_ganador):
      1. Solo candidatos con recall >= RECALL_MIN en validacion y |AUC train - AUC val| <= GAP_MAX.
      2. Entre ellos, el de mayor F1 en validacion.
      3. Si hay empate (diferencia de F1 <= EMPATE), el modelo con menos parametros.
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

from src.datos import SEMILLA, cargar_y_dividir  # noqa: E402
from src.evaluacion import METRICAS, elegir_umbral, metricas  # noqa: E402
from src.preprocesado import construir_preprocesador  # noqa: E402
from src.train_nn import RECALL_MIN, construir_modelo, guardar_curvas  # noqa: E402

NOMBRE_EXPERIMENTO = "riesgo-ictus"
GAP_MAX = 0.05   # diferencia maxima de AUC entre train y validacion (control de sobreajuste)
EMPATE = 0.005   # diferencias de F1 menores que esto se consideran empate

BASE_NN = {"tipo": "red_neuronal", "unidades": [32, 16], "dropout": 0.3, "l2": 1e-4,
           "lr": 1e-3, "batch_size": 64, "epochs": 200, "paciencia": 15}

EXPERIMENTOS = [
    {"nombre": "logreg_C1", "tipo": "logreg", "C": 1.0},
    {"nombre": "logreg_C0.1", "tipo": "logreg", "C": 0.1},
    {**BASE_NN, "nombre": "nn_16", "unidades": [16], "dropout": 0.2},
    {**BASE_NN, "nombre": "nn_32_16"},
    {**BASE_NN, "nombre": "nn_64_32_16", "unidades": [64, 32, 16], "dropout": 0.4, "l2": 1e-3},
    {**BASE_NN, "nombre": "nn_32_16_sin_regularizar", "dropout": 0.0, "l2": 0.0},
    {**BASE_NN, "nombre": "nn_32_16_lr_bajo", "lr": 3e-4, "batch_size": 32},
    {**BASE_NN, "nombre": "nn_32_16_reg_fuerte", "dropout": 0.5, "l2": 1e-3},
]


def entrenar_logreg(cfg, Xtr, ytr, Xva):
    modelo = LogisticRegression(C=cfg["C"], class_weight="balanced", max_iter=1000).fit(Xtr, ytr)
    n_params = int(modelo.coef_.size + modelo.intercept_.size)
    return modelo, modelo.predict_proba(Xtr)[:, 1], modelo.predict_proba(Xva)[:, 1], n_params, None


def entrenar_nn(cfg, Xtr, ytr, Xva, yva):
    keras.utils.set_random_seed(SEMILLA)
    pesos = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    class_weight = {0: float(pesos[0]), 1: float(pesos[1])}
    w_val = np.where(yva == 1, pesos[1], pesos[0])
    modelo = construir_modelo(Xtr.shape[1], cfg)
    hist = modelo.fit(
        Xtr, ytr, validation_data=(Xva, yva, w_val),
        epochs=cfg["epochs"], batch_size=cfg["batch_size"], class_weight=class_weight,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg["paciencia"], restore_best_weights=True)],
        verbose=0)
    ptr = modelo.predict(Xtr, verbose=0).ravel()
    pva = modelo.predict(Xva, verbose=0).ravel()
    return modelo, ptr, pva, int(modelo.count_params()), hist


def ejecutar(cfg, prep, Xtr, ytr, Xva, yva, columnas, carpeta):
    with mlflow.start_run(run_name=cfg["nombre"]) as run:
        params = {k: v for k, v in cfg.items() if k != "nombre"}
        mlflow.log_params({**params, "class_weight": "balanced",
                           "recall_min": RECALL_MIN, "semilla": SEMILLA})

        if cfg["tipo"] == "logreg":
            modelo, ptr, pva, n_params, hist = entrenar_logreg(cfg, Xtr, ytr, Xva)
        else:
            modelo, ptr, pva, n_params, hist = entrenar_nn(cfg, Xtr, ytr, Xva, yva)

        umbral = elegir_umbral(yva, pva, RECALL_MIN)
        m_tr, m_va = metricas(ytr, ptr, umbral), metricas(yva, pva, umbral)

        # Siempre las mismas metricas, en todos los experimentos
        res = {"nombre": cfg["nombre"], "run_id": run.info.run_id, "umbral": umbral,
               "n_parametros": n_params,
               "epocas": len(hist.history["loss"]) if hist is not None else 0}
        for k in METRICAS:
            res[f"train_{k}"], res[f"val_{k}"] = m_tr[k], m_va[k]
        res["gap_auc_roc"] = m_tr["auc_roc"] - m_va["auc_roc"]
        res["gap_f1"] = m_tr["f1"] - m_va["f1"]
        mlflow.log_metrics({k: v for k, v in res.items()
                            if k not in ("nombre", "run_id")})

        # Paquete del modelo: modelo + preprocesado + configuracion
        paquete = os.path.join(carpeta, cfg["nombre"])
        os.makedirs(paquete, exist_ok=True)
        joblib.dump(prep, os.path.join(paquete, "preprocesador.joblib"))
        if cfg["tipo"] == "logreg":
            joblib.dump(modelo, os.path.join(paquete, "modelo.joblib"))
        else:
            modelo.save(os.path.join(paquete, "modelo.keras"))
        config = {"nombre": cfg["nombre"], "tipo": cfg["tipo"], "umbral": umbral,
                  "recall_min": RECALL_MIN, "semilla": SEMILLA, "params": params,
                  "columnas_entrada": columnas}
        with open(os.path.join(paquete, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        mlflow.log_artifacts(paquete, artifact_path="paquete_modelo")

        if hist is not None:
            ruta = os.path.join(carpeta, f"curvas_{cfg['nombre']}.png")
            guardar_curvas(hist, ruta)
            mlflow.log_artifact(ruta)

        res["paquete"] = paquete
        return res


def elegir_ganador(resultados):
    """Regla documentada en el README (ver docstring del modulo)."""
    aptos = [r for r in resultados
             if r["val_recall"] >= RECALL_MIN and abs(r["gap_auc_roc"]) <= GAP_MAX]
    if not aptos:
        print("Ningun modelo cumple las condiciones; se elige entre todos.")
        aptos = resultados
    mejor_f1 = max(r["val_f1"] for r in aptos)
    candidatos = [r for r in aptos if mejor_f1 - r["val_f1"] <= EMPATE]
    return min(candidatos, key=lambda r: r["n_parametros"])


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(NOMBRE_EXPERIMENTO)

    X_train, X_val, _X_test, y_train, y_val, _y_test = cargar_y_dividir()
    prep = construir_preprocesador().fit(X_train)
    Xtr, Xva = prep.transform(X_train), prep.transform(X_val)
    ytr, yva = y_train.to_numpy(), y_val.to_numpy()
    columnas = list(X_train.columns)

    carpeta = os.path.join("modelos", "_experimentos")
    os.makedirs(carpeta, exist_ok=True)

    resultados = []
    for cfg in EXPERIMENTOS:
        print(f"Entrenando {cfg['nombre']} ...")
        resultados.append(ejecutar(cfg, prep, Xtr, ytr, Xva, yva, columnas, carpeta))

    cols = ["nombre", "val_recall", "val_precision", "val_f1", "val_auc_roc",
            "gap_auc_roc", "umbral", "n_parametros", "epocas"]
    tabla = pd.DataFrame(resultados)[cols].sort_values("val_f1", ascending=False)
    print("\nRESULTADOS EN VALIDACION (ordenados por F1)")
    print(tabla.round(3).to_string(index=False))

    ganador = elegir_ganador(resultados)
    MlflowClient().set_tag(ganador["run_id"], "ganador", "true")
    print(f"\nModelo elegido por la regla: {ganador['nombre']} "
          f"(F1 val {ganador['val_f1']:.3f}, recall val {ganador['val_recall']:.3f}, "
          f"{ganador['n_parametros']} parametros)")

    # Copia del paquete ganador para la API / Streamlit
    final = os.path.join("modelos", "final")
    if os.path.isdir(final):
        for nombre in os.listdir(final):
            os.remove(os.path.join(final, nombre))
    os.makedirs(final, exist_ok=True)
    for nombre in os.listdir(ganador["paquete"]):
        origen = os.path.join(ganador["paquete"], nombre)
        with open(origen, "rb") as src, open(os.path.join(final, nombre), "wb") as dst:
            dst.write(src.read())
    tabla.to_csv("reportes/experimentos_validacion.csv", index=False) \
        if os.path.isdir("reportes") else None
    print("Paquete del ganador copiado a modelos/final/")


if __name__ == "__main__":
    main()
