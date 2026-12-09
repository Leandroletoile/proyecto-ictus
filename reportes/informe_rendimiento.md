# Informe de rendimiento

Modelo: **logreg_C1** (logreg). Umbral de decision: **0.542**, elegido con validacion (regla: mayor precision con recall >= 0.8 en validacion). Las metricas son de la clase positiva (ictus).

## Metricas en train, validacion y test

| metrica | train | validacion | test |
|---|---|---|---|
| recall | 0.772 | 0.816 | 0.760 |
| precision | 0.145 | 0.161 | 0.150 |
| f1 | 0.244 | 0.269 | 0.250 |
| auc_roc | 0.846 | 0.840 | 0.840 |

## Matriz de confusion en test

| | predicho: sin ictus | predicho: ictus |
|---|---|---|
| **real: sin ictus** | 731 | 216 |
| **real: ictus** | 12 | 38 |

De 50 pacientes con ictus en test se detectan 38 (recall 0.760). De 254 alertas, 38 son ictus reales (precision 0.150).

## Diferencia entre train y test

| metrica | train - test | alarma (>5 puntos) |
|---|---|---|
| recall | 0.012 | no |
| precision | -0.005 | no |
| f1 | -0.006 | no |
| auc_roc | 0.006 | no |

Ninguna metrica supera los 5 puntos de diferencia entre train y test.

## Variables que mas pesan

Importancia por permutacion (caida del AUC en validacion al barajar la variable):

| variable | caida_auc | desv |
|---|---|---|
| age | 0.3123 | 0.0381 |
| work_type | 0.0079 | 0.0079 |
| hypertension | 0.0050 | 0.0034 |
| smoking_status | 0.0030 | 0.0039 |
| heart_disease | 0.0010 | 0.0005 |
| ever_married | -0.0001 | 0.0010 |
| bmi | -0.0003 | 0.0044 |
| avg_glucose_level | -0.0004 | 0.0049 |
| Residence_type | -0.0021 | 0.0015 |
| gender | -0.0043 | 0.0029 |

Coeficientes de la regresion logistica (variables numericas estandarizadas; odds ratio > 1 aumenta la probabilidad de ictus):

| variable | coeficiente | odds_ratio |
|---|---|---|
| age | 1.711 | 5.533 |
| work_type_children | 0.833 | 2.300 |
| hypertension | 0.598 | 1.818 |
| work_type_Govt_job | -0.487 | 0.614 |
| work_type_Self-employed | -0.426 | 0.653 |
| smoking_status_never smoked | -0.377 | 0.686 |
| gender_Male | -0.291 | 0.747 |
| Residence_type_Urban | -0.241 | 0.786 |
| avg_glucose_level | 0.231 | 1.260 |
| work_type_Private | -0.229 | 0.795 |

## Graficos

![Matriz de confusion](matriz_confusion_test.png)
![Curva ROC](curva_roc_test.png)
![Importancia de variables](importancia_variables.png)
