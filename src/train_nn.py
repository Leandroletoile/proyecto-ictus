"""Red neuronal densa (Keras) comparada con el baseline.

Uso:
    python -m src.train_nn          # entrena y evalua en TRAIN y VALIDACION (no toca el test)
    python -m src.train_nn --test   # ademas evalua en TEST: hacerlo UNA SOLA VEZ, con el modelo final

Decisiones (modelo, hiperparametros y umbral) se toman SOLO con validacion.
"""
import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import matplotlib
import numpy as np
import pandas as pd
from keras import layers, regularizers
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.datos import SEMILLA, cargar_y_dividir  # noqa: E402
from src.evaluacion import METRICAS, elegir_umbral, metricas  # noqa: E402
from src.preprocesado import construir_preprocesador  # noqa: E402

RECALL_MIN = 0.80   # regla del umbral: mayor precision con recall >= 0.80 en validacion
ALARMA = 0.05       # diferencia train-test (en puntos) a partir de la cual hay que explicarla

PARAMS = {
    "unidades": [32, 16],
    "dropout": 0.3,
    "l2": 1e-4,
    "lr": 1e-3,
    "batch_size": 64,
    "epochs": 200,
    "paciencia": 15,
}


def construir_modelo(n_features, p):
    reg = regularizers.l2(p["l2"])
    capas = [keras.Input(shape=(n_features,))]
    for unidades in p["unidades"]:
        capas.append(layers.Dense(unidades, activation="relu", kernel_regularizer=reg))
        capas.append(layers.Dropout(p["dropout"]))
    capas.append(layers.Dense(1, activation="sigmoid"))
    modelo = keras.Sequential(capas)
    modelo.compile(optimizer=keras.optimizers.Adam(p["lr"]),
                   loss="binary_crossentropy",
                   metrics=[keras.metrics.AUC(name="auc")])
    return modelo


def tabla(filas):
    df = pd.DataFrame(filas).T[METRICAS].round(3)
    return df


def guardar_curvas(hist, ruta):
    h = hist.history
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    ejes[0].plot(h["loss"], label="train")
    ejes[0].plot(h["val_loss"], label="validacion")
    ejes[0].set_title("Perdida (ponderada por clase)")
    ejes[0].set_xlabel("epoca")
    ejes[0].legend()
    ejes[1].plot(h["auc"], label="train")
    ejes[1].plot(h["val_auc"], label="validacion")
    ejes[1].set_title("AUC")
    ejes[1].set_xlabel("epoca")
    ejes[1].legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def main(evaluar_test):
    keras.utils.set_random_seed(SEMILLA)
    X_train, X_val, X_test, y_train, y_val, y_test = cargar_y_dividir()

    # El preprocesado se ajusta solo con train
    prep = construir_preprocesador().fit(X_train)
    Xtr, Xva = prep.transform(X_train), prep.transform(X_val)
    ytr, yva = y_train.to_numpy(), y_val.to_numpy()

    # --- Baseline sobre las mismas features ---
    base = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xtr, ytr)
    pb_tr, pb_va = base.predict_proba(Xtr)[:, 1], base.predict_proba(Xva)[:, 1]

    # --- Red neuronal ---
    # Desbalance: class_weight inversamente proporcional a la frecuencia de cada clase.
    # La validacion tambien se pondera para que las curvas train/val sean comparables.
    pesos = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    class_weight = {0: float(pesos[0]), 1: float(pesos[1])}
    w_val = np.where(yva == 1, pesos[1], pesos[0])

    red = construir_modelo(Xtr.shape[1], PARAMS)
    hist = red.fit(
        Xtr, ytr,
        validation_data=(Xva, yva, w_val),
        epochs=PARAMS["epochs"], batch_size=PARAMS["batch_size"],
        class_weight=class_weight,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PARAMS["paciencia"], restore_best_weights=True)],
        verbose=0,
    )
    epocas = len(hist.history["loss"])
    pn_tr = red.predict(Xtr, verbose=0).ravel()
    pn_va = red.predict(Xva, verbose=0).ravel()

    # --- Umbrales elegidos con validacion ---
    umbral_nn = elegir_umbral(yva, pn_va, RECALL_MIN)
    umbral_base = elegir_umbral(yva, pb_va, RECALL_MIN)

    print(f"Epocas entrenadas: {epocas} (EarlyStopping, paciencia {PARAMS['paciencia']})")
    print(f"Umbral red neuronal (elegido en validacion): {umbral_nn:.3f}")
    print(f"Umbral baseline    (elegido en validacion): {umbral_base:.3f}\n")

    m_val = {
        "Baseline (umbral 0.5)": metricas(yva, pb_va, 0.5),
        "Baseline (umbral val)": metricas(yva, pb_va, umbral_base),
        "Red neuronal (umbral val)": metricas(yva, pn_va, umbral_nn),
    }
    print("VALIDACION")
    print(tabla(m_val).to_string(), "\n")

    m_tr = metricas(ytr, pn_tr, umbral_nn)
    m_va = m_val["Red neuronal (umbral val)"]
    print("Red neuronal: train vs validacion")
    print(pd.DataFrame({"train": m_tr, "validacion": m_va}).loc[METRICAS].round(3).to_string(), "\n")

    # --- Guardado ---
    os.makedirs("modelos", exist_ok=True)
    os.makedirs("reportes", exist_ok=True)
    red.save("modelos/red_neuronal.keras")
    joblib.dump(prep, "modelos/preprocesador.joblib")
    config = {
        "umbral": umbral_nn, "recall_min": RECALL_MIN, "semilla": SEMILLA,
        "epocas_entrenadas": epocas, "params": PARAMS, "class_weight": class_weight,
        "columnas_entrada": list(X_train.columns),
    }
    with open("modelos/config_nn.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    tabla(m_val).to_csv("reportes/comparativa_validacion.csv")
    guardar_curvas(hist, "reportes/curvas_perdida.png")
    print("Guardado: modelos/ (modelo, preprocesador, config) y reportes/ (tabla y curvas)")

    # --- TEST: solo con --test, una unica vez ---
    if evaluar_test:
        Xte, yte = prep.transform(X_test), y_test.to_numpy()
        pn_te = red.predict(Xte, verbose=0).ravel()
        pb_te = base.predict_proba(Xte)[:, 1]
        m_te = {
            "Baseline (umbral val)": metricas(yte, pb_te, umbral_base),
            "Red neuronal (umbral val)": metricas(yte, pn_te, umbral_nn),
        }
        print("\nTEST (mirar una sola vez)")
        print(tabla(m_te).to_string(), "\n")
        nn = m_te["Red neuronal (umbral val)"]
        print(f"Matriz de confusion red neuronal: tn={nn['tn']} fp={nn['fp']} "
              f"fn={nn['fn']} tp={nn['tp']}\n")
        print("Diferencia train - test (red neuronal):")
        for k in METRICAS:
            d = m_tr[k] - nn[k]
            aviso = "  <-- ALARMA: supera 5 puntos, hay que explicarla en el informe" \
                if abs(d) > ALARMA else ""
            print(f"  {k:10s} {d:+.3f}{aviso}")
        tabla(m_te).to_csv("reportes/comparativa_test.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true",
                        help="evalua tambien en test (usar una sola vez, con el modelo final)")
    main(parser.parse_args().test)
