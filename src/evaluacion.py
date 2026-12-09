"""Metricas y eleccion de umbral compartidas por todos los modelos."""
import numpy as np
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

METRICAS = ["recall", "precision", "f1", "auc_roc"]


def elegir_umbral(y_val, proba_val, recall_min=0.80):
    """Elige el umbral SOLO con datos de validacion.

    Regla: entre los umbrales con recall >= recall_min, el de mayor precision.
    Si ninguno alcanza ese recall, el de mayor F1.
    """
    precision, recall, umbrales = precision_recall_curve(y_val, proba_val)
    precision, recall = precision[:-1], recall[:-1]  # alinear con los umbrales
    validos = recall >= recall_min
    if validos.any():
        idx = int(np.argmax(np.where(validos, precision, -1.0)))
    else:
        f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
        idx = int(np.argmax(f1))
    return float(umbrales[idx])


def metricas(y, proba, umbral):
    """Recall, precision, F1 y AUC-ROC de la clase positiva + matriz de confusion."""
    y = np.asarray(y)
    pred = (np.asarray(proba) >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y, proba)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
