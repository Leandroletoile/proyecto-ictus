"""Evaluacion FINAL del modelo elegido sobre el conjunto de TEST.

Ejecutar UNA SOLA VEZ, cuando el modelo y el umbral ya estan decididos con validacion:
    python -m src.evaluar_final

Genera en reportes/:
    informe_rendimiento.md       tablas listas para pegar en el README / informe
    metricas_finales.csv         recall, precision, F1 y AUC-ROC en train, validacion y test
    matriz_confusion_test.png    matriz de confusion en test
    curva_roc_test.png           curva ROC en test
    importancia_variables.csv/png  importancia por permutacion (calculada en VALIDACION)
    coeficientes_logreg.csv      coeficientes y odds ratio (solo si el modelo es logistico)
    informe_test.json            marca de que el test ya se evaluo (el script no se repite
                                 salvo con --forzar)

La diferencia train - test se informa tal cual: si supera 5 puntos es una alarma que hay que
EXPLICAR en el informe, no un numero que se ajuste mirando el test.
"""
import argparse
import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.datos import SEMILLA, cargar_y_dividir  # noqa: E402
from src.evaluacion import METRICAS, metricas  # noqa: E402

SALIDA = "reportes"
MARCA = os.path.join(SALIDA, "informe_test.json")
ALARMA = 0.05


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


def probabilidades(config, modelo, X):
    if config["tipo"] == "logreg":
        return modelo.predict_proba(X)[:, 1]
    return modelo.predict(X, verbose=0).ravel()


def importancia_permutacion(predecir, X, y, repeticiones=20):
    """Cuanto cae el AUC al barajar cada variable (cuanto mas cae, mas pesa)."""
    rng = np.random.default_rng(SEMILLA)
    base = roc_auc_score(y, predecir(X))
    filas = []
    for col in X.columns:
        caidas = []
        for _ in range(repeticiones):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            caidas.append(base - roc_auc_score(y, predecir(Xp)))
        filas.append({"variable": col, "caida_auc": float(np.mean(caidas)),
                      "desv": float(np.std(caidas))})
    return pd.DataFrame(filas).sort_values("caida_auc", ascending=False).reset_index(drop=True)


def tabla_md(df, decimales=3):
    cols = list(df.columns)
    lineas = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, fila in df.iterrows():
        celdas = [f"{v:.{decimales}f}" if isinstance(v, (float, np.floating)) else str(v)
                  for v in fila]
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas)


def main(ruta, forzar):
    if os.path.exists(MARCA) and not forzar:
        print("El TEST ya se evaluo (existe reportes/informe_test.json).")
        print("El test se mira una sola vez. Si es realmente necesario repetirlo "
              "(por ejemplo, por un error en el script), usa --forzar.")
        return

    os.makedirs(SALIDA, exist_ok=True)
    config, prep, modelo = cargar_paquete(ruta)
    umbral = config["umbral"]
    X_train, X_val, X_test, y_train, y_val, y_test = cargar_y_dividir()

    def predecir(X):
        return probabilidades(config, modelo, prep.transform(X))

    p_tr, p_va, p_te = predecir(X_train), predecir(X_val), predecir(X_test)
    m = {"train": metricas(y_train, p_tr, umbral),
         "validacion": metricas(y_val, p_va, umbral),
         "test": metricas(y_test, p_te, umbral)}
    tabla = pd.DataFrame({k: {met: v[met] for met in METRICAS} for k, v in m.items()})
    tabla.to_csv(os.path.join(SALIDA, "metricas_finales.csv"))

    dif = {k: m["train"][k] - m["test"][k] for k in METRICAS}
    alarmas = [k for k, d in dif.items() if abs(d) > ALARMA]
    te = m["test"]

    # --- Graficos ---
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (p_te >= umbral).astype(int), display_labels=["sin ictus", "ictus"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Matriz de confusion en test\n({config['nombre']}, umbral {umbral:.3f})")
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "matriz_confusion_test.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    RocCurveDisplay.from_predictions(y_test, p_te, ax=ax, name=config["nombre"])
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="azar")
    ax.set_title("Curva ROC en test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "curva_roc_test.png"), dpi=130)
    plt.close(fig)

    # --- Variables que mas pesan (en VALIDACION, sin usar el test) ---
    imp = importancia_permutacion(predecir, X_val, y_val)
    imp.to_csv(os.path.join(SALIDA, "importancia_variables.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp["variable"][::-1], imp["caida_auc"][::-1], xerr=imp["desv"][::-1])
    ax.set_xlabel("Caida del AUC al barajar la variable")
    ax.set_title("Importancia de las variables (permutacion, validacion)")
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "importancia_variables.png"), dpi=130)
    plt.close(fig)

    coef = None
    if config["tipo"] == "logreg":
        nombres = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
        coef = pd.DataFrame({"variable": nombres, "coeficiente": modelo.coef_[0]})
        coef["odds_ratio"] = np.exp(coef["coeficiente"])
        coef = coef.reindex(coef["coeficiente"].abs().sort_values(ascending=False).index)
        coef.to_csv(os.path.join(SALIDA, "coeficientes_logreg.csv"), index=False)

    # --- Informe en markdown ---
    t_md = tabla.round(3).reset_index().rename(columns={"index": "metrica"})
    d_md = pd.DataFrame({"metrica": METRICAS, "train - test": [dif[k] for k in METRICAS],
                         "alarma (>5 puntos)": ["SI" if k in alarmas else "no" for k in METRICAS]})
    md = [
        "# Informe de rendimiento",
        f"\nModelo: **{config['nombre']}** ({config['tipo']}). Umbral de decision: "
        f"**{umbral:.3f}**, elegido con validacion (regla: mayor precision con recall >= "
        f"{config['recall_min']} en validacion). Las metricas son de la clase positiva (ictus).",
        "\n## Metricas en train, validacion y test\n", tabla_md(t_md),
        "\n## Matriz de confusion en test\n",
        "| | predicho: sin ictus | predicho: ictus |", "|---|---|---|",
        f"| **real: sin ictus** | {te['tn']} | {te['fp']} |",
        f"| **real: ictus** | {te['fn']} | {te['tp']} |",
        f"\nDe {te['tp'] + te['fn']} pacientes con ictus en test se detectan {te['tp']} "
        f"(recall {te['recall']:.3f}). De {te['tp'] + te['fp']} alertas, {te['tp']} son "
        f"ictus reales (precision {te['precision']:.3f}).",
        "\n## Diferencia entre train y test\n", tabla_md(d_md),
    ]
    if alarmas:
        md.append("\n> **ALARMA:** la diferencia supera 5 puntos en: " + ", ".join(alarmas) +
                  ". Hay que explicarla en este informe (por ejemplo, el numero reducido de "
                  "positivos en test hace que las metricas sean muy variables). No se corrige "
                  "ajustando el modelo con el test.\n\n"
                  "**Explicacion:** _(completar)_")
    else:
        md.append("\nNinguna metrica supera los 5 puntos de diferencia entre train y test.")
    md += ["\n## Variables que mas pesan\n",
           "Importancia por permutacion (caida del AUC en validacion al barajar la variable):\n",
           tabla_md(imp.round({"caida_auc": 4, "desv": 4}), decimales=4)]
    if coef is not None:
        md += ["\nCoeficientes de la regresion logistica (variables numericas estandarizadas; "
               "odds ratio > 1 aumenta la probabilidad de ictus):\n",
               tabla_md(coef.head(10).round(3))]
    md += ["\n## Graficos\n", "![Matriz de confusion](matriz_confusion_test.png)",
           "![Curva ROC](curva_roc_test.png)",
           "![Importancia de variables](importancia_variables.png)\n"]
    with open(os.path.join(SALIDA, "informe_rendimiento.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    with open(MARCA, "w", encoding="utf-8") as f:
        json.dump({"modelo": config["nombre"], "umbral": umbral, "test": te,
                   "diferencia_train_test": dif, "alarmas": alarmas}, f, indent=2)

    # --- Resumen por pantalla ---
    print(f"Modelo evaluado: {config['nombre']} (umbral {umbral:.3f})\n")
    print(tabla.round(3).to_string(), "\n")
    print(f"Matriz de confusion en TEST: tn={te['tn']} fp={te['fp']} fn={te['fn']} tp={te['tp']}\n")
    print("Diferencia train - test:")
    for k in METRICAS:
        aviso = "  <-- ALARMA: supera 5 puntos, hay que explicarla" if k in alarmas else ""
        print(f"  {k:10s} {dif[k]:+.3f}{aviso}")
    print("\nVariables que mas pesan (caida de AUC al barajar):")
    print(imp.head(5).round(4).to_string(index=False))
    print(f"\nArchivos guardados en {SALIDA}/ (empieza por informe_rendimiento.md)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ruta", default="modelos/final", help="carpeta del paquete del modelo")
    parser.add_argument("--forzar", action="store_true", help="repetir aunque el test ya se haya evaluado")
    args = parser.parse_args()
    main(args.ruta, args.forzar)
