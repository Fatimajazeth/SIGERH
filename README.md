# SIGERH
## Sistema de Gestión y Predicción del Riesgo Hipotecario

**Aplicación:** [SIGERH en Streamlit](https://sigerh-hipotecario-v2.streamlit.app/)

### Objetivo

Analizar una cartera sintética de 100,000 créditos hipotecarios de las 16 alcaldías de la Ciudad de México y explorar factores de vulnerabilidad financiera relacionados con las obligaciones hipotecarias, incluida la indexación a UMA.

### Funcionalidades

- Indicadores ejecutivos, consulta de cartera y fichas individuales.
- MPRH: clasificación experimental a seis meses en escenarios variable y persistente.
- Dashboard predictivo: comparación de métodos de pronóstico y evaluación temporal separada de la selección.
- Análisis territorial, financiero y comparación de escenarios.
- Chatbot hipotecario híbrido mediante reglas y TF-IDF.
- Clasificador independiente: regresión logística, Random Forest y red neuronal MLP; partición estratificada 60/20/20, selección por AUC-ROC y umbral por F1 en validación.
- Simulador financiero de alternativas hipotéticas de reestructuración.

### Estructura del repositorio

| Archivo | Función |
| --- | --- |
| `app.py` | Aplicación principal e interfaz |
| `dashboard_predictivo.py` | Análisis temporal y pronósticos |
| `motor.py` | Entrenamiento del clasificador independiente y cálculo de cuotas |
| `modulos_ia.py` | Chatbot, clasificador y simulador |
| `BD_hipotecarios_SIGERH_limpia.csv.gz` | Cartera sintética comprimida |
| `clasificacion_*.csv` | Cuatro archivos de resultados del MPRH por escenario y conjunto |
| `requirements.txt` | Dependencias |
| `.streamlit/config.toml` | Configuración visual |

### Ejecución local

Con Python y pip instalados, abrir una terminal y ejecutar:

```bash
git clone https://github.com/Fatimajazeth/SIGERH.git
cd SIGERH
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Mantener los archivos de datos en la raíz del repositorio. No es necesario descomprimir la cartera ni configurar una API externa para el chatbot.

### Tecnologías

Python, Pandas, NumPy, Scikit-learn, Plotly, Streamlit, GitHub y Streamlit Community Cloud.

### Alcance metodológico y limitaciones

La cartera es sintética. El MPRH utiliza etiquetas simuladas y niveles de riesgo definidos mediante percentiles de validación. Su conjunto de prueba fue utilizado en análisis exploratorios previos, por lo que no constituye una validación independiente. El repositorio distribuye los resultados del MPRH, no su procedimiento original completo de entrenamiento.

El clasificador independiente utiliza la etiqueta de incumplimiento de la cartera y no sustituye al MPRH. Las puntuaciones no están calibradas contra eventos reales. Los pronósticos agregados y las simulaciones financieras son ejercicios experimentales, no estimaciones causales ni garantías de resultados futuros.

El prototipo público incorpora controles básicos de validación y restricciones de rutas, pero no cuenta con una auditoría integral de seguridad. No debe utilizarse con datos personales reales ni para otorgar, rechazar o reestructurar créditos automáticamente.

El repositorio incluye los scripts utilizados para la simulación y evaluación experimental del MPRH, incluyendo regresión logística, Random Forest y XGBoost, además de los resultados obtenidos.

Los archivos base_entrenamiento_variable.csv y base_entrenamiento_persistente.csv no están incluidos. Por ello, para volver a ejecutar los entrenamientos es necesario generar o proporcionar previamente esas bases.

Los resultados corresponden a datos y etiquetas simuladas, por lo que no representan predicciones validadas con información hipotecaria real.


### Autores

- Fatima Rodas Montiel
- Mauricio Rodríguez Adalid

