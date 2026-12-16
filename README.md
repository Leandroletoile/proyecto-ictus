# Clasificación de riesgo de ictus con redes neuronales y MLOps

Proyecto de Data Science de Factoría F5 Madrid.
**Autor:** Leandro ([@Leandroletoile](https://github.com/Leandroletoile))

## 1. Planteamiento

El hospital F5 ha recogido datos de salud de sus pacientes y sabe cuáles han sufrido un ictus. Este prototipo recibe los datos de un paciente antes de la consulta con el médico y lo clasifica, y viene acompañado de un informe de rendimiento.

> **Aviso:** el dataset dice si cada paciente tuvo un ictus, no lo que le pasó después. Es un ejercicio de **clasificación**; demostrar un riesgo futuro necesitaría otros datos y otra validación. El resultado no es un diagnóstico y debe valorarlo siempre un profesional sanitario.

Solo un ~5 % de los pacientes ha tenido un ictus, así que un modelo que dijera siempre «no» acertaría el 95 % de las veces y no serviría para nada. La métrica que importa es el **recall de la clase positiva** (de los que sí tuvieron un ictus, cuántos detectamos), sin que la precisión se hunda. Por eso se informa de recall, precisión, F1 y AUC-ROC, y no de la accuracy.

## 2. Resumen de resultados

| | |
|---|---|
| Modelo final | Regresión logística (`logreg_C1`, `class_weight="balanced"`) |
| Umbral de decisión | 0,542 (elegido con validación) |
| Recall en test | **0,760** (38 de los 50 ictus del test) |
| Precisión en test | 0,150 |
| F1 en test | 0,250 |
| AUC-ROC en test | 0,840 |
| Diferencia train − test | ≤ 1,2 puntos en todas las métricas (sin alarma de sobreajuste) |

La red neuronal con Keras no mejoró al baseline, por lo que se elige el modelo más simple (ver [sección 7](#7-regla-de-elección-del-modelo-final)).

## 3. Datos

- Fichero: `data/stroke_dataset.csv` (Stroke Dataset de Kaggle: [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)).
- 4981 pacientes y 11 columnas: `gender`, `age`, `hypertension`, `heart_disease`, `ever_married`, `work_type`, `Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status` y el target `stroke`.
- El 4,98 % de los pacientes tiene `stroke = 1`.
- El CSV **no se sube al repositorio** (`.gitignore`): hay que descargarlo y guardarlo en `data/`.
- El análisis exploratorio (distribución del target, nulos y variables más relacionadas con el ictus) está en [`notebooks/01_eda_y_modelos.ipynb`](notebooks/01_eda_y_modelos.ipynb).

## 4. Estructura del repositorio

```
proyecto-ictus/
├── data/                  # el CSV (no se sube a Git)
├── notebooks/
│   └── 01_eda_y_modelos.ipynb
├── src/
│   ├── preprocesado.py    # preprocesar(df) -> X; construir_preprocesador()
│   ├── datos.py           # carga y partición train/validación/test (compartida)
│   ├── evaluacion.py      # métricas y elección del umbral
│   ├── train.py           # baseline: regresión logística
│   ├── train_nn.py        # red neuronal densa con Keras
│   ├── experimentos.py    # 8 experimentos registrados en MLflow
│   └── evaluar_final.py   # evaluación única en test + informe
├── api/
│   └── app.py             # FastAPI: /health, /opciones y /predict
├── modelos/final/         # paquete del modelo elegido (modelo, preprocesado y configuración)
├── reportes/              # tablas, gráficos e informe de rendimiento
├── tests/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 5. Instalación

```powershell
git clone https://github.com/Leandroletoile/proyecto-ictus.git
cd proyecto-ictus
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Después, descargar el CSV y guardarlo como `data/stroke_dataset.csv`.

### Nota para Windows con «Control de aplicaciones» (Smart App Control)

En algunos equipos Windows bloquea archivos compilados de ciertos paquetes y aparece el error *«Una directiva de Control de aplicaciones bloqueó este archivo»*. Lo que se hizo para resolverlo:

- Ejecutar siempre las herramientas a través de Python (`python -m pip`, `python -m uvicorn`, `python -m mlflow`, `python -m notebook`), porque los `.exe` sueltos pueden estar bloqueados.
- Si un paquete concreto se bloquea (por ejemplo `scipy`, `scikit-learn` o `tensorflow`), reinstalar una versión anterior: `python -m pip install --force-reinstall --no-cache-dir "paquete<X.Y"`.
- Si se bloquea SQLAlchemy (lo usa MLflow para guardar los experimentos), instalarlo sin extensiones compiladas:

```powershell
$env:DISABLE_SQLALCHEMY_CEXT = "1"
python -m pip install --force-reinstall --no-cache-dir --no-binary sqlalchemy "sqlalchemy==2.1.10"
Remove-Item Env:DISABLE_SQLALCHEMY_CEXT
```

## 6. Cómo ejecutar el proyecto

Todos los comandos se lanzan desde la raíz del proyecto, con el entorno virtual activado.

| Paso | Comando |
|---|---|
| Baseline (regresión logística) | `python -m src.train` |
| Red neuronal (Keras) | `python -m src.train_nn` |
| 8 experimentos en MLflow | `python -m src.experimentos` |
| Interfaz de MLflow | `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db` (http://localhost:5000) |
| Evaluación final en test (**una sola vez**) | `python -m src.evaluar_final` |
| API | `python -m uvicorn api.app:app --reload` (http://127.0.0.1:8000/docs) |

`python -m src.train_nn --test` evalúa también en test, pero el flujo del proyecto reserva el test para `evaluar_final`, que se niega a repetirse (`reportes/informe_test.json`) salvo que se use `--forzar`.

## 7. Metodología

- **Partición:** 60 % train, 20 % validación y 20 % test, estratificada por el target y con semilla fija (42). Todos los modelos usan exactamente la misma partición (`src/datos.py`).
- **Preprocesado** (`src/preprocesado.py`): imputación de `bmi` con la mediana, estandarización de las variables numéricas y one-hot de las categóricas. Se ajusta **solo con train**. La misma función se usa en el entrenamiento y en la API.
- **Desbalance:** `class_weight="balanced"` en todos los modelos y ajuste del umbral con validación. No se hace sobremuestreo, para no duplicar pacientes y mantener limpia la evaluación.
- **Umbral de decisión:** entre los umbrales con recall ≥ 0,80 en validación, el de mayor precisión (si ninguno llega, el de mayor F1).
- **Control del sobreajuste en la red neuronal:** `Dropout`, regularización L2 y `EarlyStopping` sobre la pérdida de validación (con `restore_best_weights`). Las curvas de pérdida y AUC están en `reportes/curvas_perdida.png`.
- **Test:** las decisiones (modelo, hiperparámetros y umbral) se toman solo con validación. El test se mira una única vez, al final.

![Curvas de pérdida y AUC de la red neuronal](reportes/curvas_perdida.png)

## 8. Experimentos en MLflow

Se registraron 8 experimentos en el experimento `riesgo-ictus`. En todos se guardan los mismos parámetros y métricas (recall, precisión, F1 y AUC-ROC en train y validación, diferencia train − validación, umbral, número de parámetros y épocas) y el **paquete del modelo**: modelo, preprocesado y configuración (`paquete_modelo/`). El resumen también está en `reportes/experimentos_validacion.csv`.

| Experimento | Recall val | Precisión val | F1 val | AUC val | Gap AUC (train − val) | Parámetros |
|---|---|---|---|---|---|---|
| **logreg_C1** | 0,816 | 0,161 | **0,269** | 0,840 | 0,007 | 20 |
| nn_32_16 | 0,816 | 0,159 | 0,266 | 0,829 | 0,028 | 1185 |
| logreg_C0.1 | 0,816 | 0,158 | 0,265 | 0,839 | 0,007 | 20 |
| nn_32_16_sin_regularizar | 0,816 | 0,151 | 0,255 | 0,830 | 0,035 | 1185 |
| nn_16 | 0,816 | 0,149 | 0,252 | 0,830 | 0,027 | 337 |
| nn_64_32_16 | 0,837 | 0,141 | 0,242 | 0,834 | 0,029 | 3905 |
| nn_32_16_lr_bajo | 0,816 | 0,140 | 0,240 | 0,828 | 0,030 | 1185 |
| nn_32_16_reg_fuerte | 0,816 | 0,138 | 0,237 | 0,828 | 0,029 | 1185 |

Los experimentos comparan dos configuraciones de regresión logística y seis redes neuronales densas que varían la arquitectura (16 / 32+16 / 64+32+16 neuronas), el dropout, la regularización L2, el learning rate y el tamaño de batch. `nn_32_16_sin_regularizar` (sin dropout ni L2) tiene el mayor gap de AUC entre train y validación, lo que muestra el efecto de la regularización.

## 9. Regla de elección del modelo final

La regla está implementada en `src/experimentos.py` (`elegir_ganador`) y se aplicó **solo con métricas de validación**:

1. Solo son candidatos los modelos con **recall ≥ 0,80 en validación** y con una diferencia de AUC entre train y validación **≤ 0,05** (control de sobreajuste).
2. Entre ellos se elige el de **mayor F1 en validación**.
3. Si hay empate (diferencia de F1 ≤ 0,005), se elige el modelo **con menos parámetros**.

**Resultado:** `logreg_C1` tiene el mayor F1 (0,269), y la mejor red neuronal (`nn_32_16`, F1 0,266) queda dentro del empate, así que gana el modelo más simple (20 parámetros frente a 1185). La red neuronal no aporta una mejora apreciable sobre la regresión logística con estas variables. Con solo 49 positivos en validación, diferencias de una centésima entre modelos no son significativas. El paquete del modelo elegido se guarda en `modelos/final/`.

## 10. Informe de rendimiento (conjunto de test)

Modelo `logreg_C1`, umbral 0,542. Métricas de la clase positiva (ictus). El informe completo generado por el script está en [`reportes/informe_rendimiento.md`](reportes/informe_rendimiento.md).

| Métrica | Train | Validación | Test |
|---|---|---|---|
| Recall | 0,772 | 0,816 | 0,760 |
| Precisión | 0,145 | 0,161 | 0,150 |
| F1 | 0,244 | 0,269 | 0,250 |
| AUC-ROC | 0,846 | 0,840 | 0,840 |

**Matriz de confusión en test**

| | Predicho: sin ictus | Predicho: ictus |
|---|---|---|
| **Real: sin ictus** | 731 | 216 |
| **Real: ictus** | 12 | 38 |

![Matriz de confusión en test](reportes/matriz_confusion_test.png)
![Curva ROC en test](reportes/curva_roc_test.png)

**Diferencia entre train y test:** recall +0,012, precisión −0,005, F1 −0,006 y AUC-ROC +0,006. Ninguna supera los 5 puntos, así que no hay señal de sobreajuste.

**Interpretación**

- El modelo detecta 38 de los 50 pacientes con ictus del test (recall 0,76) y se le escapan 12. El recall de validación (0,816) era algo optimista porque el umbral se eligió con esos datos; el valor de referencia es el de test.
- De 254 alertas, 38 son ictus reales (precisión 0,15). Es unas 3 veces la tasa base (~5 %), pero implica muchos falsos positivos: el modelo sirve para **priorizar** pacientes antes de la consulta, no para diagnosticar.
- Con unos 50 positivos en test, las métricas son muy variables: un paciente más o menos cambia el recall en unos 2 puntos.

**Variables que más pesan.** Importancia por permutación (caída del AUC en validación al barajar cada variable):

| Variable | Caída del AUC |
|---|---|
| `age` | 0,312 |
| `work_type` | 0,008 |
| `hypertension` | 0,005 |
| `smoking_status` | 0,003 |
| `heart_disease` | 0,001 |

La edad domina con diferencia. El resto de las variables aportan muy poco y sus efectos no se pueden distinguir con claridad entre sí. La tabla completa y los coeficientes de la regresión logística están en `reportes/importancia_variables.csv` y `reportes/coeficientes_logreg.csv`.

![Importancia de las variables](reportes/importancia_variables.png)

## 11. API

La API (FastAPI) carga el paquete de `modelos/final/` y expone:

| Endpoint | Descripción |
|---|---|
| `GET /health` | Estado de la API, modelo cargado y umbral |
| `GET /opciones` | Valores permitidos de las variables categóricas |
| `POST /predict` | Recibe los datos de un paciente y devuelve la clasificación |

```powershell
python -m uvicorn api.app:app --reload
```

La documentación interactiva está en http://127.0.0.1:8000/docs. Ejemplo de petición:

```powershell
$paciente = @{
  gender = "Male"; age = 67; hypertension = 0; heart_disease = 1
  ever_married = "Yes"; work_type = "Private"; Residence_type = "Urban"
  avg_glucose_level = 228.69; bmi = 36.6; smoking_status = "formerly smoked"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $paciente
```

La respuesta incluye `prediccion` (1 = clasificado como ictus), `riesgo` (alto o bajo), `probabilidad`, `umbral`, `modelo` y un aviso. El campo `bmi` es opcional (si falta, se imputa). La API valida los rangos (por ejemplo, edad entre 0 y 120) y las categorías, y devuelve un error 422 con las opciones válidas si algo no es correcto.

## 12. Gestión del proyecto

- **Repositorio con ramas:** cada hito se desarrolla en una rama `feature/*` (`estructura-inicial`, `eda`, `red-neuronal`, `mlflow`, `api`, `evaluacion-final`) y se integra en `main` mediante Pull Request.
- **Commits:** mensajes descriptivos con prefijos (`feat:`, `docs:`).
- **Tablero Kanban:** https://github.com/users/Leandroletoile/projects/1.

## 13. Estado y mejoras futuras

- **Nivel esencial:** completado (EDA, baseline, red neuronal con Keras, tratamiento del desbalance, control del sobreajuste, MLflow, informe de rendimiento, API y repositorio).
- **Pendiente / posibles mejoras:** ajuste de hiperparámetros con Optuna o KerasTuner, validación cruzada del baseline (útil dado el pequeño número de positivos), tests unitarios con pytest (preprocesado y endpoint), versión dockerizada de la API, guardado de predicciones en una base de datos y despliegue en un servidor público.

## 14. Limitaciones

- Es un ejercicio de clasificación sobre datos históricos: no estima un riesgo futuro ni sustituye el criterio médico.
- Hay pocos positivos (alrededor de 250 en total), por lo que las métricas tienen mucha variabilidad.
- La precisión es baja (0,15): el modelo genera muchas falsas alarmas a cambio de detectar la mayoría de los casos.
