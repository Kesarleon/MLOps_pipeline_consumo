# Forecasting MLOps Course Project

## 🎯 Objetivo

Este proyecto es un ejemplo completo de un sistema de MLOps para forecasting de demanda retail, diseñado como material educativo para una clase avanzada.

El sistema simula un entorno de retail donde:
- Se generan datos diarios de ventas para múltiples productos con tendencia, estacionalidad y anomalías.
- Se entrenan y comparan modelos de Machine Learning y Series Temporales (Naive, Prophet, XGBoost).
- Se selecciona automáticamente el mejor modelo.
- Se despliega el modelo para generar predicciones batch.
- Se monitorea la calidad de las predicciones detectando drift (desviación de datos).

## 🏗 Arquitectura y Flujo de Datos

El proyecto sigue una arquitectura modular "Production-Ready":

```mermaid
graph TD
    A[Simulación de Datos] -->|data/raw| B[Feature Engineering]
    B -->|data/processed| C[Entrenamiento & Validación]
    C -->|Registro de Modelo| D[MLflow Model Registry]
    D -->|Cargar Mejor Modelo| E[Batch Inference]
    E -->|predictions/| F[Monitoreo & Drift Detection]

    subgraph MLOps
    C -.-> MLflow[MLflow Tracking]
    F -.-> Logs[Logs & Alertas]
    end
```

### Estructura de Carpetas

```
forecasting_mlops_course/
│
├── data/               # Almacenamiento local de datos
│   ├── raw/            # Datos simulados crudos
│   └── processed/      # Datos con features (lags, rolling means)
│
├── src/                # Código fuente modular
│   ├── simulate_data.py    # Generador de datos sintéticos
│   ├── feature_engineering.py # Transformación de series temporales
│   ├── models.py           # Wrappers para Prophet, XGBoost, Naive
│   ├── evaluate.py         # Métricas (MAE, RMSE, MAPE)
│   ├── model_selection.py  # Validación cruzada temporal (Time Series Split)
│   ├── train.py            # Lógica de entrenamiento y MLflow logging
│   ├── predict.py          # Inferencia (soporta predicción recursiva)
│   ├── monitoring.py       # Cálculo de PSI (Population Stability Index)
│   └── utils.py            # Utilidades de configuración y logging
│
├── pipelines/          # Pipelines de orquestación
│   ├── training_pipeline.py        # Pipeline de entrenamiento completo
│   └── batch_inference_pipeline.py # Pipeline de inferencia y monitoreo
│
├── tests/              # Tests unitarios
├── config.yaml         # Configuración centralizada (parámetros, rutas)
├── requirements.txt    # Dependencias
└── README.md           # Documentación
```

## 🚀 Guía de Ejecución

### 1. Configuración del Entorno

Instala las dependencias necesarias:

```bash
pip install -r requirements.txt
```

### 2. Pipeline de Entrenamiento

Este pipeline ejecuta los siguientes pasos:
1. **Simulación**: Genera datos desde 2021 a 2023.
2. **Ingeniería de Características**: Crea lags, medias móviles y features de calendario.
3. **Entrenamiento y Selección**:
   - Entrena modelos Naive, Prophet y XGBoost.
   - Evalúa usando Cross-Validation Temporal.
   - Registra métricas y artefactos en MLflow.
   - Selecciona el mejor modelo basado en RMSE.

```bash
# Asegúrate de estar en la raíz del proyecto y que src sea visible
export PYTHONPATH=.
python pipelines/training_pipeline.py
```

### 3. Pipeline de Inferencia

Este pipeline:
1. Carga el **mejor modelo** registrado en la etapa anterior.
2. Genera predicciones para los próximos 30 días.
   - Si el modelo es XGBoost/Naive, utiliza predicción recursiva.
   - Si es Prophet, utiliza su método nativo.
3. Calcula el **Data Drift** (PSI) comparando con la historia reciente.

```bash
export PYTHONPATH=.
python pipelines/batch_inference_pipeline.py
```

### 4. Explorar Resultados en MLflow

Para visualizar los experimentos, métricas y modelos guardados:

```bash
mlflow ui
```
Abre tu navegador en `http://127.0.0.1:5000`.

## 📊 Modelos Implementados

1.  **Baseline Naive**: Predice el valor basándose en la estacionalidad semanal (`lag_7`). Sirve como punto de referencia.
2.  **Prophet**: Modelo de componentes aditivos (tendencia + estacionalidad) robusto a outliers y datos faltantes.
3.  **XGBoost**: Gradient Boosting que utiliza features diseñadas manualmente (lags, rolling stats). Implementado con predicción recursiva para horizontes largos.

## 📈 Monitoreo y MLOps

-   **Experiment Tracking**: Cada ejecución de entrenamiento se registra como un "Run" en MLflow.
-   **Model Registry**: El mejor modelo se etiqueta automáticamente.
-   **Drift Detection**: Se utiliza el **PSI (Population Stability Index)** para detectar cambios significativos en la distribución de las predicciones frente a los datos históricos.
    -   PSI < 0.1: Estable
    -   PSI > 0.2: Drift Severo (Alerta)

## 🔧 Configuración

Todo el comportamiento del sistema se controla desde `config.yaml`. Puedes modificar:
-   Parámetros de simulación (tendencia, ruido, anomalías).
-   Ventanas de lags y rolling means.
-   Hiperparámetros de los modelos (learning rate, seasonality, etc.).
-   Horizonte de predicción.

---
**Autor:** Jules (AI Assistant)
**Propósito:** Material educativo para MLOps y Forecasting.
