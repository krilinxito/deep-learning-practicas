---
titulo: Guía línea por línea del código — Práctica 5
tags: [practica, guia, codigo, defensa]
categoria: practica
practica: practica5
conceptos: [red-neuronal-recurrente, lstm, gru, gradiente-desvaneciente, series-de-tiempo, codificacion-ciclica, tokenizacion, padding-de-secuencias, embeddings, mfcc, metricas-de-regresion, division-por-grupos, pesos-de-clase, aprendizaje-supervisado, clasificacion, regresion, desbalance-de-clases, valores-faltantes, estandarizacion-z-score, train-test-split, conjunto-de-validacion, fuga-de-informacion, correlacion-de-pearson, histograma-y-boxplot, funciones-de-activacion, dropout, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, early-stopping, tensorflow-keras, pytorch, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, validacion-cruzada]
---

# Guía línea por línea del código — Práctica 5 (RNN, LSTM y GRU en Keras y PyTorch)

> Complemento de defensa oral de [[practica5/GUIA_DUMMIES|Guía general de la Práctica 5]]. Recorre **las 40 celdas de código** de `practica5_rnn.ipynb`, **línea por línea**, explicando qué hace cada instrucción en español llano y qué ocurriría si el profesor pide cambiar cualquier pieza.

---

## Mapa mental y generalidades (para dummies)

Antes de ver la primera línea de código, conviene tener claro el mapa mental de toda la práctica: entrenamos **3 tipos de red recurrente** (**RNN simple**, [[lstm|LSTM]] y [[gru|GRU]]) en **2 frameworks** ([[tensorflow-keras|Keras]] y [[pytorch|PyTorch]]) sobre **3 datasets de secuencia muy distintos** = **18 modelos**.

1. **¿Qué es una secuencia y qué forma tiene el tensor?**
   - En un [[mlp|MLP]] tabular los datos tienen forma `(lote, características)` (2D) y en una [[cnn|CNN]] de imágenes `(lote, alto, ancho, canales)` (4D).
   - En una [[red-neuronal-recurrente|red recurrente]], la entrada siempre es un cubo 3D: **`(lote, pasos_temporales, características)`**.
     - **Jena (clima):** `(lote, 48 horas, 19 variables meteorológicas y cíclicas)`.
     - **IMDB (texto):** antes del `Embedding` entra `(lote, 250 índices_de_palabras)`; al pasar por `Embedding` se convierte en `(lote, 250 palabras, 64 dimensiones)`.
     - **ICBHI (sonido):** `(lote, 157 ventanas de 32 ms, 20 coeficientes MFCC)`.
   - La red lee los pasos **de izquierda a derecha** (paso $0, 1, \dots, T-1$) actualizando una "memoria" en cada paso. Al terminar el último paso ($T-1$), ese resumen final pasa por `Dropout` y una capa lineal (`Dense` / `nn.Linear`) que da la predicción.

2. **RNN simple vs. LSTM vs. GRU (en 30 segundos):**
   - **RNN simple (`SimpleRNN` / `nn.RNN`):** solo tiene **un estado oculto `h`** (una libreta chiquita donde sobreescribe lo que acaba de leer mezclándolo con lo anterior). Es ligera y rápida, pero sufre mucho de [[gradiente-desvaneciente|gradiente desvaneciente]] cuando la secuencia es larga (como las 250 palabras de IMDB): olvida el principio.
   - **[[lstm|LSTM]] (`LSTM` / `nn.LSTM`):** añade una **celda de memoria `c`** (una "autopista" de memoria a largo plazo) controlada por **3 compuertas** (*olvido*, *entrada* y *salida*). Por eso tiene **4× los parámetros** de una RNN simple del mismo tamaño, pero recuerda dependencias largas sin borrar lo importante.
   - **[[gru|GRU]] (`GRU` / `nn.GRU`):** simplificación de la LSTM. Fusiona `c` y `h` en un solo estado y usa solo **2 compuertas** (*actualización* y *reinicio*). Tiene **3× los parámetros** de una RNN simple (≈25 % menos que LSTM), entrena más rápido y rinde igual o mejor (en Jena gana).

3. **[[gradiente-desvaneciente|Gradiente desvaneciente y explosivo]] + recorte de gradiente:**
   - Al hacer retropropagación a través del tiempo (BPTT), el gradiente se multiplica por la misma matriz de pesos una vez por paso. Si los valores son $<1$ se **desvanece** (la red no aprende de pasos lejanos → solución: LSTM/GRU). Si son $>1$ **explota** (los pesos saltan a `NaN` → solución: **recorte de gradiente**, `clipnorm=1.0` en Keras y `clip_grad_norm_(..., 1.0)` en PyTorch, que frena la norma del gradiente si pasa de 1.0).

4. **Cómo se prepara cada tipo de secuencia sin hacer trampa:**
   - **Jena ([[series-de-tiempo|series de tiempo]]):** ventanas deslizantes de 48 horas para predecir la temperatura 6 horas después. La división train/val/test es **estrictamente cronológica** (sin barajar, para evitar [[fuga-de-informacion|fuga temporal]]), la [[estandarizacion-z-score|estandarización]] usa media y desviación **solo de entrenamiento**, y la hora/año/dirección del viento usan [[codificacion-ciclica|codificación cíclica]] (`sin`/`cos`) para que 23:00 y 00:00 (o 359° y 1°) queden pegados.
   - **IMDB (texto):** [[tokenizacion|tokenización]] con vocabulario de 20 000 palabras construido **solo con train**, [[padding-de-secuencias|padding con ceros al inicio y truncado por el inicio]] (para que los últimos pasos que lee la RNN sean palabras reales del final de la reseña, no ceros) y capa de [[embeddings|Embedding]] que aprende un vector denso de 64 números por palabra.
   - **ICBHI (sonido):** remuestreo uniforme a 4 000 Hz, ciclos de 5 s con silencio al inicio, extracción de 20 [[mfcc|MFCC]] cada 32 ms, [[division-por-grupos|división por paciente]] (`StratifiedGroupKFold`) para que ningún paciente aparezca en train y test a la vez, y [[pesos-de-clase|pesos de clase]] suavizados con raíz cuadrada para combatir el [[desbalance-de-clases|desbalance]].

---

## Sección 0 — Configuración y funciones comunes

## Celda de código #1 — Configuración de entorno, librerías y semillas (Celda 3 del notebook)

**¿Qué hace esta celda en cristiano?**
Detecta si el notebook corre en Google Colab o en una PC local, configura carpetas de datos/salidas y credenciales de Kaggle, importa todas las librerías de Deep Learning, audio y métricas, fija las semillas aleatorias y comprueba si hay GPU disponible.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `import os` | Importa utilidades del sistema operativo (crear carpetas, unir rutas, variables de entorno). |
| 2 | `import sys` | Permite inspeccionar el intérprete Python; aquí se usa para consultar `sys.modules` y detectar Colab. |
| 3 | `import time` | Sirve para cronometrar cuántos segundos tarda en entrenar cada modelo y extraer los MFCC. |
| 4 | `import copy` | Se usa luego (`copy.deepcopy`) para guardar una copia congelada de los mejores pesos en el early stopping de PyTorch. |
| 5 | `import glob` | Busca archivos que cumplan un patrón con comodines (`*.txt`, `*.wav`) dentro de carpetas. |
| 6 | `import re` | Expresiones regulares; se usará en IMDB para separar palabras y descartar signos de puntuación. |
| 7 | `import tarfile` | Permite descomprimir el archivo `.tar.gz` del dataset IMDB. |
| 8 | `from collections import Counter` | Diccionario especializado en contar frecuencias (palabras en IMDB y frecuencias de muestreo en ICBHI). |
| 10 | `EN_COLAB = "google.colab" in sys.modules` | Devuelve `True` solo si el código corre dentro de Google Colab (donde ese módulo ya está cargado). |
| 11 | `if EN_COLAB:` | Rama de configuración exclusiva para Google Colab. |
| 12 | `from google.colab import drive, userdata` | Importa las utilidades de Colab para montar Google Drive y leer secretos guardados de forma segura. |
| 13 | `drive.mount("/content/drive")` | Monta tu Google Drive como una carpeta local en `/content/drive` para guardar resultados de forma permanente. |
| 14 | `DIR_DATOS = "/content/datos"` | Carpeta para datasets descargados en el disco local temporal de Colab (muy rápido, se borra al cerrar sesión). |
| 15 | `DIR_SALIDAS = "/content/drive/MyDrive/practica5/salidas"` | Carpeta en Google Drive para guardar CSVs, gráficas, caché MFCC y modelos sin perderlos si Colab se reinicia. |
| 16 | `os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")` | Lee el usuario de Kaggle desde los *Secrets* de Colab y lo pone en el entorno sin escribir credenciales en el código. |
| 17 | `os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")` | Igual con la API key de Kaggle, necesaria para que `kagglehub` descargue ICBHI. |
| 18 | `else:` | Rama de configuración si el notebook corre en la PC local. |
| 19 | `DIR_DATOS = "datos"` | En local, guarda los datasets descargados en una subcarpeta `datos`. |
| 20 | `DIR_SALIDAS = "salidas"` | En local, guarda modelos, historiales y gráficas en la subcarpeta `salidas`. |
| 21 | `os.makedirs(DIR_DATOS, exist_ok=True)` | Crea la carpeta de datos si no existe; `exist_ok=True` evita error si ya estaba creada. |
| 22 | `os.makedirs(DIR_SALIDAS, exist_ok=True)` | Crea la carpeta de salidas si no existe. |
| 24 | `os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"` | Silencia los avisos informativos/warnings de C++ de TensorFlow (solo muestra errores graves). Debe ir **antes** de importar `tensorflow`. |
| 26 | `import numpy as np` | Librería de arreglos numéricos rápidos, base para matrices, ventanas y tensores. |
| 27 | `import pandas as pd` | Librería de tablas (`DataFrame`) para explorar Jena, armar tablas de ciclos ICBHI y guardar CSVs. |
| 28 | `import matplotlib.pyplot as plt` | Librería para dibujar todas las gráficas del notebook. |
| 30 | `import tensorflow as tf` | Importa TensorFlow (backend de Keras). |
| 31 | `from tensorflow import keras` | Importa la API de alto nivel Keras dentro de TensorFlow. |
| 32 | `from tensorflow.keras import layers` | Importa las capas de Keras (`SimpleRNN`, `LSTM`, `GRU`, `Embedding`, `Dropout`, `Dense`). |
| 34 | `import torch` | Importa PyTorch para implementar, entrenar y guardar los mismos modelos en el segundo framework. |
| 35 | `from torch import nn` | Importa el módulo de bloques neuronales de PyTorch (`nn.Module`, `nn.RNN`, `nn.LSTM`, `nn.GRU`, pérdidas). |
| 37 | `import librosa` | Librería estándar de procesamiento de audio; aquí remuestrea `.wav`, calcula espectrogramas STFT y extrae MFCC. |
| 38 | `import soundfile` | Lee los metadatos de cada `.wav` (frecuencia de muestreo y duración) sin tener que cargar todo el audio en memoria. |
| 39 | `import kagglehub` | Descarga automáticamente datasets de Kaggle (se usa para ICBHI). |
| 41 | `from sklearn.model_selection import StratifiedGroupKFold` | Divisor que mantiene proporciones de clases **sin partir un mismo grupo (paciente)** entre train y test. |
| 42 | `from sklearn.metrics import (accuracy_score, f1_score, mean_squared_error, mean_absolute_error,` | Importa métricas de clasificación y regresión ([[metricas-de-clasificacion]], [[metricas-de-regresion]]). |
| 43 | `classification_report, confusion_matrix, ConfusionMatrixDisplay)` | Continúa el import: reporte detallado por clase y herramientas para calcular/graficar la [[matriz-de-confusion\|matriz de confusión]]. |
| 45 | `COLOR_AZUL = "#2a78d6"` | Constante hexadecimal de color azul para mantener una paleta visual coherente en todas las gráficas. |
| 46 | `COLOR_NARANJA = "#eb6834"` | Constante hexadecimal de color naranja para contrastar series/frameworks en las gráficas. |
| 47 | `COLORES_MODELOS = {"RNN": "#7f7f7f", "LSTM": "#2a78d6", "GRU": "#eb6834"}` | Diccionario de colores fijos para cada arquitectura (gris=RNN, azul=LSTM, naranja=GRU) en todas las curvas. |
| 48 | `SEMILLA = 42` | Semilla fija para garantizar reproducibilidad al inicializar pesos, barajar lotes y hacer splits. |
| 49 | `keras.utils.set_random_seed(SEMILLA)` | Fija a la vez las semillas de Python, NumPy y TensorFlow/Keras. |
| 50 | `torch.manual_seed(SEMILLA)` | Fija la semilla de PyTorch (CPU y GPU actual en versiones recientes). |
| 52 | `dispositivo = "cuda" if torch.cuda.is_available() else "cpu"` | Elige GPU (`"cuda"`) si PyTorch detecta tarjeta NVIDIA compatible; si no, cae a `"cpu"`. |
| 53 | `print("TensorFlow:", tf.__version__, "\| Keras:", keras.__version__, "\| PyTorch:", torch.__version__)` | Muestra en pantalla las versiones exactas de los frameworks para documentar el experimento. |
| 54 | `print("GPU TensorFlow:", tf.config.list_physical_devices("GPU"))` | Verifica si TensorFlow detectó GPU (lista vacía `[]` significa que correrá en CPU). |
| 55 | `print("Dispositivo PyTorch:", dispositivo, "\|", torch.cuda.get_device_name(0) if dispositivo == "cuda" else "")` | Imprime qué dispositivo usará PyTorch y, si hay GPU, el nombre de la tarjeta (p. ej. `Tesla T4`). |

### Conceptos y generalidades
- **Portabilidad Colab/local:** separar `DIR_DATOS` (efímero, rápido en SSD local) de `DIR_SALIDAS` (persistente en Drive) evita cuello de botella al leer miles de archivos de IMDB/ICBHI desde Drive, sin perder los resultados entrenados.
- **Reproducibilidad:** fijar semillas en ambos frameworks ([[tensorflow-keras]] y [[pytorch]]) hace que las comparaciones entre RNN, LSTM y GRU sean justas.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si ponemos `DIR_DATOS` dentro de Google Drive?** El código funciona, pero extraer 50 000 `.txt` de IMDB y leer 920 `.wav` de ICBHI a través de Drive montado tarda muchísimo más (latencia de red/FUSE) y puede dar timeouts.
- **¿Qué pasa si ponemos `os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"` *después* de `import tensorflow as tf`?** No tiene efecto: TensorFlow lee esa variable cuando inicializa su runtime C++ durante el `import`.
- **¿Qué pasa si borramos `SEMILLA` y no fijamos semillas?** Cada ejecución daría resultados ligeramente distintos (distintos pesos iniciales, distinto orden de lotes y distinta partición de pacientes/validación), haciendo imposible reproducir exactamente las tablas del informe.

---

## Celda de código #2 — Hiperparámetros comunes y arquitecturas Keras y PyTorch (Celda 5 del notebook)

**¿Qué hace esta celda en cristiano?**
Define los hiperparámetros compartidos por los 18 entrenamientos y construye la misma arquitectura recurrente (`[Embedding] → SimpleRNN/LSTM/GRU(64) → Dropout(0.3) → Dense/Linear`) tanto en **Keras** (`crear_modelo_keras`) como en **PyTorch** (`RedRecurrente`), más una función para contar parámetros en PyTorch.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `TIPOS_RNN = ["RNN", "LSTM", "GRU"]` | Lista fija de los tres tipos de celda recurrente que se comparan en cada dataset. |
| 2 | `UNIDADES = 64` | Número de neuronas ocultas (dimensión del estado `h`) en todas las capas recurrentes para compararlas en igualdad de condiciones. |
| 3 | `TASA_DROPOUT = 0.3` | Porcentaje (30 %) de activaciones que se apagan al azar durante el entrenamiento para reducir el [[sobreajuste]]. |
| 4 | `TASA_APRENDIZAJE = 0.001` | Paso (*learning rate*) estándar del [[optimizador-adam\|optimizador Adam]]. |
| 5 | `PACIENCIA = 5` | Número máximo de épocas seguidas sin mejorar `val_loss` antes de activar [[early-stopping\|early stopping]]. |
| 6 | `TAMANO_LOTE = 128` | Cantidad de ejemplos que procesa la red antes de actualizar sus pesos ([[epocas-y-lotes]]). |
| 9 | `def crear_modelo_keras(tipo, forma_entrada, salidas, activacion_salida,` | Define la fábrica de modelos Keras; recibe arquitectura, forma de entrada, número de neuronas de salida y activación final. |
| 10 | `tamano_vocabulario=None, dimension_embedding=None):` | Parámetros opcionales usados solo cuando el dataset es texto (IMDB) y necesita capa [[embeddings\|Embedding]]. |
| 11 | `capas = [keras.Input(shape=forma_entrada)]` | Empieza la lista de capas declarando la forma de un ejemplo (sin incluir el tamaño de lote). |
| 12 | `if tamano_vocabulario is not None:` | Comprueba si se trata de un problema de texto con índices de palabras. |
| 13 | `capas.append(layers.Embedding(tamano_vocabulario, dimension_embedding))` | Agrega tabla de búsqueda aprendible que transforma cada entero de palabra en un vector denso de tamaño `dimension_embedding`. |
| 14 | `if tipo == "RNN":` | Si se pidió RNN simple... |
| 15 | `capas.append(layers.SimpleRNN(UNIDADES))` | ...añade `SimpleRNN(64)`. Por defecto `return_sequences=False`, así que solo devuelve el estado oculto del último paso. |
| 16 | `elif tipo == "LSTM":` | Si se pidió LSTM... |
| 17 | `capas.append(layers.LSTM(UNIDADES))` | ...añade `LSTM(64)` (también devuelve solo el último paso por defecto). |
| 18 | `else:` | En caso contrario (`"GRU"`)... |
| 19 | `capas.append(layers.GRU(UNIDADES))` | ...añade `GRU(64)`. |
| 20 | `capas.append(layers.Dropout(TASA_DROPOUT))` | Aplica [[dropout\|Dropout]] del 30 % al vector resumen del último paso antes de clasificar/predecir. |
| 21 | `capas.append(layers.Dense(salidas, activation=activacion_salida))` | Capa densa de salida: `None` (lineal) en Jena, `"sigmoid"` en IMDB, `"softmax"` en ICBHI ([[funciones-de-activacion]]). |
| 22 | `return keras.Sequential(capas)` | Encadena todas las capas en orden secuencial y devuelve el modelo Keras listo para compilar. |
| 25 | `class RedRecurrente(nn.Module):` | Define la arquitectura equivalente en PyTorch heredando de `nn.Module`. |
| 26 | `def __init__(self, tipo, entradas, salidas, tamano_vocabulario=None, dimension_embedding=None):` | Constructor: recibe tipo de RNN, nº de variables por paso (`entradas`), nº de salidas y opcionales de texto. |
| 27 | `super().__init__()` | Inicializa la clase padre `nn.Module` (obligatorio para que PyTorch registre los parámetros). |
| 28 | `self.embedding = None` | Inicializa la capa de embedding como vacía (para series de tiempo y audio). |
| 29 | `if tamano_vocabulario is not None:` | Si el problema es texto (IMDB)... |
| 30 | `self.embedding = nn.Embedding(tamano_vocabulario, dimension_embedding)` | ...crea la tabla de embeddings de tamaño `(20000, 64)`. |
| 31 | `entradas = dimension_embedding` | Actualiza `entradas` a 64, porque eso es lo que recibirá la capa recurrente en cada paso tras el embedding. |
| 32 | `if tipo == "RNN":` | Selecciona la capa recurrente de PyTorch según `tipo`. |
| 33 | `self.recurrente = nn.RNN(entradas, UNIDADES, batch_first=True)` | Crea RNN simple; `batch_first=True` indica que la entrada llega como `(lote, pasos, entradas)` y no `(pasos, lote, entradas)`. |
| 34 | `elif tipo == "LSTM":` | Si es LSTM... |
| 35 | `self.recurrente = nn.LSTM(entradas, UNIDADES, batch_first=True)` | ...crea `nn.LSTM` con el mismo formato `(lote, pasos, entradas)`. |
| 36 | `else:` | Si es GRU... |
| 37 | `self.recurrente = nn.GRU(entradas, UNIDADES, batch_first=True)` | ...crea `nn.GRU` con `batch_first=True`. |
| 38 | `self.dropout = nn.Dropout(TASA_DROPOUT)` | Capa de dropout del 30 % (solo actúa cuando el modelo está en modo `train()`). |
| 39 | `self.salida = nn.Linear(UNIDADES, salidas)` | Capa lineal final sin sigmoide ni softmax: devuelve **logits** (o valor continuo en regresión). |
| 41 | `def forward(self, x):` | Define el paso hacia adelante (cómo se transforman los datos al atravesar la red). |
| 42 | `if self.embedding is not None:` | Solo en texto... |
| 43 | `x = self.embedding(x)` | ...convierte índices enteros `(lote, pasos)` en vectores `(lote, pasos, 64)`. |
| 44 | `salidas_por_paso, _ = self.recurrente(x)` | Ejecuta la capa recurrente; devuelve `(salidas_en_todos_los_pasos, estado_final)`. Se ignora el 2.º valor (`_`) porque en LSTM es tupla `(h_n, c_n)` y en RNN/GRU es solo `h_n`. |
| 45 | `ultimo_paso = salidas_por_paso[:, -1, :]` | Toma el estado oculto del **último paso temporal** (`-1`) de cada secuencia del lote: forma `(lote, 64)`. |
| 46 | `return self.salida(self.dropout(ultimo_paso))` | Pasa el resumen final por Dropout y la capa lineal; las funciones sigmoide/softmax se aplican dentro de la pérdida para estabilidad numérica. |
| 49 | `def contar_parametros(modelo):` | Función auxiliar que replica `modelo.count_params()` de Keras para modelos PyTorch. |
| 50 | `total = 0` | Acumulador inicializado en cero. |
| 51 | `for parametro in modelo.parameters():` | Recorre cada tensor de pesos y sesgos del modelo PyTorch. |
| 52 | `total = total + parametro.numel()` | Suma el número total de escalares (`numel()` = *number of elements*) de cada tensor. |
| 53 | `return total` | Devuelve el conteo total de parámetros entrenables del modelo. |

### Conceptos y generalidades
- **Diferencia sutil Keras vs. PyTorch en la salida:** Keras pone `sigmoid`/`softmax` en la capa `Dense` y usa `binary_crossentropy` / `sparse_categorical_crossentropy`. PyTorch deja la salida **lineal (logits)** y usa `BCEWithLogitsLoss` / `CrossEntropyLoss` porque combinar log-sum-exp dentro de la pérdida evita desbordamientos numéricos.
- **¿Por qué PyTorch tiene ligeramente más parámetros en RNN y LSTM que Keras?** En PyTorch, `nn.RNN` y `nn.LSTM` tienen **dos vectores de sesgo** (`bias_ih` y `bias_hh`, uno para la entrada y otro para el estado oculto), mientras que Keras usa uno solo por compuerta: +64 parámetros en RNN simple (5 505 vs. 5 441 en Jena) y +256 en LSTM (21 825 vs. 21 569).
- **Por qué se usa `salidas_por_paso[:, -1, :]` y no `hn[-1]`:** ambos contienen exactamente el mismo vector para una RNN/LSTM/GRU unidireccional de una capa sin padding empaquetado, pero desempaquetar `salidas_por_paso, _` funciona **idéntico** para RNN, LSTM (donde el segundo retorno es `(h_n, c_n)`) y GRU sin escribir un `if` especial para LSTM.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos `batch_first=True` en `nn.RNN` / `nn.LSTM` / `nn.GRU`?** PyTorch espera por defecto `(pasos, lote, entradas)`. Como nuestros datos vienen en `(lote, pasos, entradas)`, interpretaría el tamaño de lote (128) como pasos de tiempo y los pasos (48 o 250) como ejemplos del lote: `salidas_por_paso[:, -1, :]` tendría tamaño `(pasos, 64)` en vez de `(lote, 64)` y la pérdida fallaría al comparar tamaños con `y_lote` (¡o peor aún, si `lote == pasos` entrenaría basura silenciosamente!).
- **¿Qué pasa si cambiamos `salidas_por_paso[:, -1, :]` por `salidas_por_paso[:, 0, :]`?** La red tomaría el estado del **primer** paso (en IMDB/ICBHI suele ser puro padding de ceros, y en Jena sería hace 48 horas): perdería todo lo leído después y la precisión se desplomaría.
- **¿Qué pasa si ponemos `return_sequences=True` en Keras sin añadir otra capa recurrente ni aplanar?** La salida de la capa recurrente sería 3D `(lote, pasos, 64)` en lugar de 2D `(lote, 64)`, y `Dense(salidas)` devolvería `(lote, pasos, salidas)`, lo que chocaría con `y` (1 valor por secuencia) al calcular la pérdida. En cambio, **sí** sería obligatorio poner `return_sequences=True` si quisiéramos **apilar una segunda capa recurrente** encima.
- **¿Qué pasa si ponemos `padding_idx=0` en `nn.Embedding` o `mask_zero=True` en `layers.Embedding`?** Con `padding_idx=0` el vector del token `0` (`<PAD>`) queda congelado en ceros y no recibe gradientes; con `mask_zero=True` Keras además propaga una máscara para que la RNN se salte los pasos de padding. Sin ellos, el modelo igualmente aprende un vector neutro para `0` (y al rellenar **al inicio**, los últimos pasos son palabras reales), aunque activarlos ahorra ruido en reseñas muy cortas.

---

## Celda de código #3 — Entrenamiento, lotes, métricas, predicción y gráficas comunes (Celda 6 del notebook)

**¿Qué hace esta celda en cristiano?**
Implementa toda la maquinaria reutilizable para los 3 datasets: compilar y entrenar en Keras (`entrenar_keras`), recorrer lotes en GPU y entrenar con bucle manual + recorte de gradiente + early stopping en PyTorch (`lotes_pytorch`, `entrenar_pytorch`), calcular métricas rápidas (`calcular_metrica`), predecir en PyTorch (`predecir_pytorch`), graficar curvas comparativas (`graficar_curvas`) y guardar historiales en CSV (`guardar_historiales`).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def entrenar_keras(modelo, tarea, X_train, y_train, X_val, y_val, epocas, pesos_clases=None):` | Función única para compilar y entrenar cualquier modelo Keras (regresión, binaria o multiclase). |
| 2 | `if tarea == "regresion":` | Caso Jena Climate (predecir temperatura continua). |
| 3 | `perdida, metricas = "mse", ["mae"]` | Usa Error Cuadrático Medio como [[funcion-de-perdida]] y Error Absoluto Medio como métrica legible. |
| 4 | `elif tarea == "binaria":` | Caso IMDB (reseña negativa=0 o positiva=1). |
| 5 | `perdida, metricas = "binary_crossentropy", ["accuracy"]` | Usa entropía cruzada binaria y exactitud (*accuracy*). |
| 6 | `else:` | Caso ICBHI (4 clases de sonido pulmonar, etiquetas enteras 0..3). |
| 7 | `perdida, metricas = "sparse_categorical_crossentropy", ["accuracy"]` | Usa entropía cruzada categórica *sparse* porque las etiquetas son enteros (`0, 1, 2, 3`) y no vectores one-hot. |
| 8 | `modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE, clipnorm=1.0),` | Configura Adam con `lr=0.001` y **recorte de gradiente** (`clipnorm=1.0`) para evitar gradientes explosivos en RNNs. |
| 9 | `loss=perdida, metrics=metricas)` | Completa `compile()` asignando la pérdida y métricas elegidas. |
| 10 | `parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA, restore_best_weights=True)` | Crea [[early-stopping]]: vigila `val_loss`, espera 5 épocas sin mejora y restaura los pesos de la mejor época. |
| 12 | `inicio = time.time()` | Marca la hora de inicio para medir cuánto tarda el entrenamiento. |
| 13 | `historial = modelo.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epocas,` | Lanza el entrenamiento pasando train y validación. |
| 14 | `batch_size=TAMANO_LOTE, class_weight=pesos_clases, callbacks=[parada], verbose=0)` | Usa lotes de 128, aplica `pesos_clases` si se pasan (solo ICBHI), activa early stopping y oculta barras de progreso (`verbose=0`). |
| 15 | `return historial.history, time.time() - inicio` | Devuelve el diccionario de curvas por época y la duración total en segundos. |
| 18 | `def lotes_pytorch(X, y, tamano, mezclar, generador=None):` | Generador ligero de mini-lotes en PyTorch para datos que ya caben completos en VRAM/RAM. |
| 19 | `# recorre los datos (ya en la GPU) por lotes, sin DataLoader` | Comentario: evita el costo de copiar lotes CPU→GPU en cada época como haría un `DataLoader` estándar. |
| 20 | `if mezclar:` | En entrenamiento, se baraja el orden de los ejemplos cada época. |
| 21 | `orden = torch.randperm(len(X), generator=generador).to(X.device)` | Crea una permutación aleatoria reproducible de índices `0..N-1` y la mueve al dispositivo de `X`. |
| 22 | `else:` | En validación, no hace falta barajar. |
| 23 | `orden = torch.arange(len(X), device=X.device)` | Crea índices ordenados `0, 1, ..., N-1` directamente en el dispositivo de `X`. |
| 24 | `for inicio in range(0, len(X), tamano):` | Avanza de `tamano` en `tamano` hasta recorrer todos los ejemplos. |
| 25 | `indices = orden[inicio:inicio + tamano]` | Extrae el bloque de índices del lote actual (el último lote puede ser más pequeño). |
| 26 | `yield X[indices], y[indices]` | Entrega el par `(X_lote, y_lote)` bajo demanda sin duplicar todo el dataset en memoria. |
| 29 | `def entrenar_pytorch(modelo, tarea, X_train, y_train, X_val, y_val, epocas, pesos_clases=None):` | Equivalente manual en PyTorch de `entrenar_keras`, replicando pérdida, recorte de gradiente y early stopping. |
| 30 | `modelo = modelo.to(dispositivo)` | Mueve todos los pesos del modelo a GPU (si hay) o CPU. |
| 31 | `X_train = torch.as_tensor(X_train).to(dispositivo)` | Convierte `X_train` (NumPy) a tensor PyTorch manteniendo su tipo (`float32` o `int64` en IMDB) y lo sube al dispositivo. |
| 32 | `X_val = torch.as_tensor(X_val).to(dispositivo)` | Igual para las entradas de validación. |
| 33 | `if tarea == "regresion" or tarea == "binaria":` | Tanto `MSELoss` como `BCEWithLogitsLoss` esperan objetivos en coma flotante (`float32`). |
| 34 | `y_train = torch.as_tensor(y_train, dtype=torch.float32).to(dispositivo)` | Convierte `y_train` a `float32` en el dispositivo. |
| 35 | `y_val = torch.as_tensor(y_val, dtype=torch.float32).to(dispositivo)` | Convierte `y_val` a `float32` en el dispositivo. |
| 36 | `else:` | En clasificación multiclase, `CrossEntropyLoss` exige enteros largos (`int64` / `torch.long`). |
| 37 | `y_train = torch.as_tensor(y_train, dtype=torch.long).to(dispositivo)` | Convierte etiquetas `0..3` de entrenamiento a `torch.long` en el dispositivo. |
| 38 | `y_val = torch.as_tensor(y_val, dtype=torch.long).to(dispositivo)` | Convierte etiquetas `0..3` de validación a `torch.long` en el dispositivo. |
| 40 | `if tarea == "regresion":` | Selecciona las funciones de pérdida según la tarea. |
| 41 | `perdida_train = nn.MSELoss()` | Error cuadrático medio para entrenamiento en Jena. |
| 42 | `perdida_val = nn.MSELoss()` | Error cuadrático medio para validación en Jena. |
| 43 | `elif tarea == "binaria":` | Caso IMDB. |
| 44 | `perdida_train = nn.BCEWithLogitsLoss()` | Aplica internamente sigmoide + entropía cruzada binaria sobre logits (más estable que `Sigmoid` + `BCELoss`). |
| 45 | `perdida_val = nn.BCEWithLogitsLoss()` | Misma pérdida para validación. |
| 46 | `else:` | Caso ICBHI (multiclase). |
| 47 | `pesos = None` | Por defecto no hay pesos por clase. |
| 48 | `if pesos_clases is not None:` | Si se pasó diccionario `{0: w0, 1: w1, ...}`... |
| 49 | `pesos = torch.tensor([pesos_clases[c] for c in sorted(pesos_clases)], dtype=torch.float32).to(dispositivo)` | ...lo convierte en tensor ordenado por clase `0, 1, 2, 3` en GPU/CPU. |
| 50 | `perdida_train = nn.CrossEntropyLoss(weight=pesos)` | Aplica `log_softmax` + entropía cruzada ponderada por clase durante el entrenamiento. |
| 51 | `perdida_val = nn.CrossEntropyLoss()` | Validación **sin pesos**, igual que Keras (donde `class_weight` solo afecta a `train`, nunca a `validation_data`). |
| 53 | `optimizador = torch.optim.Adam(modelo.parameters(), lr=TASA_APRENDIZAJE)` | Crea optimizador Adam sobre todos los parámetros del modelo con `lr=0.001`. |
| 54 | `generador = torch.Generator().manual_seed(SEMILLA)` | Generador aleatorio privado para que el barajado de lotes sea idéntico entre ejecuciones. |
| 55 | `nombre_metrica = "mae" if tarea == "regresion" else "accuracy"` | Nombre de la métrica secundaria para que coincida con las claves que produce Keras. |
| 56 | `historial = {"loss": [], nombre_metrica: [], "val_loss": [], "val_" + nombre_metrica: []}` | Diccionario con las mismas 4 listas que devuelve `historial.history` en Keras. |
| 57 | `mejor_perdida = float("inf")` | Guarda la menor `val_loss` vista hasta el momento; empieza en infinito para que la época 1 siempre mejore. |
| 58 | `mejores_pesos = None` | Aquí se guardará la copia de los pesos del modelo en su mejor época. |
| 59 | `epocas_sin_mejora = 0` | Contador de cuántas épocas seguidas no bajó `val_loss`. |
| 61 | `inicio = time.time()` | Inicia el cronómetro de entrenamiento. |
| 62 | `for epoca in range(epocas):` | Bucle principal de épocas. |
| 63 | `# --- entrenamiento` | Separador visual: comienza la fase de entrenamiento de la época. |
| 64 | `modelo.train()` | Activa el modo entrenamiento (enciende Dropout para regularizar). |
| 65 | `suma_perdida, suma_metrica, total = 0.0, 0.0, 0` | Inicializa acumuladores ponderados por número de ejemplos (exacto aunque el último lote sea más chico). |
| 66 | `for X_lote, y_lote in lotes_pytorch(X_train, y_train, TAMANO_LOTE, True, generador):` | Recorre el set de entrenamiento en mini-lotes barajados de 128. |
| 67 | `optimizador.zero_grad()` | Borra los gradientes acumulados del lote anterior (PyTorch los suma por defecto si no se limpian). |
| 68 | `salida = modelo(X_lote)` | Paso hacia adelante (*forward*): obtiene logits o predicciones de temperatura. |
| 69 | `if tarea != "multiclase":` | En regresión y binaria la salida tiene forma `(lote, 1)`, pero `y_lote` es 1D `(lote,)`. |
| 70 | `salida = salida.squeeze(1)` | Elimina esa dimensión extra de tamaño 1 para que `salida` y `y_lote` tengan exactamente forma `(lote,)`. |
| 71 | `perdida = perdida_train(salida, y_lote)` | Calcula el escalar de pérdida promedio del lote. |
| 72 | `perdida.backward()` | Retropropagación a través del tiempo (BPTT): calcula el gradiente de la pérdida respecto a cada peso. |
| 73 | `torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)` | **Recorte de gradiente** equivalente a `clipnorm=1.0` de Keras: escala todos los gradientes si su norma L2 supera 1.0. |
| 74 | `optimizador.step()` | Actualiza los pesos del modelo usando Adam y los gradientes recortados. |
| 75 | `suma_perdida = suma_perdida + perdida.item() * len(y_lote)` | Acumula la suma total de pérdida (`.item()` extrae el float sin grafo; multiplicar por `len(y_lote)` pondera bien el último lote). |
| 76 | `suma_metrica = suma_metrica + calcular_metrica(salida.detach(), y_lote, tarea)` | Acumula la suma de aciertos (o suma de errores absolutos); `.detach()` desconecta del grafo de gradientes. |
| 77 | `total = total + len(y_lote)` | Suma cuántos ejemplos se procesaron en la época. |
| 78 | `historial["loss"].append(suma_perdida / total)` | Guarda la pérdida promedio de entrenamiento de la época. |
| 79 | `historial[nombre_metrica].append(suma_metrica / total)` | Guarda el MAE o accuracy promedio de entrenamiento de la época. |
| 81 | `# --- validación` | Separador visual: comienza la evaluación sobre validación. |
| 82 | `modelo.eval()` | Pone el modelo en modo evaluación (apaga Dropout para predicciones deterministas). |
| 83 | `suma_perdida, suma_metrica, total = 0.0, 0.0, 0` | Reinicia los acumuladores para validación. |
| 84 | `with torch.no_grad():` | Desactiva el cálculo de gradientes: ahorra memoria y acelera la inferencia. |
| 85 | `for X_lote, y_lote in lotes_pytorch(X_val, y_val, 1000, False):` | Recorre validación en lotes grandes de 1000 sin barajar (no hay gradientes, así que caben lotes más grandes). |
| 86 | `salida = modelo(X_lote)` | Predice sobre el lote de validación. |
| 87 | `if tarea != "multiclase":` | Mismo ajuste de forma `(lote, 1) -> (lote,)` para regresión y binaria. |
| 88 | `salida = salida.squeeze(1)` | Quita la dimensión 1 sobrante. |
| 89 | `suma_perdida = suma_perdida + perdida_val(salida, y_lote).item() * len(y_lote)` | Acumula la pérdida de validación (sin pesos de clase en ICBHI). |
| 90 | `suma_metrica = suma_metrica + calcular_metrica(salida, y_lote, tarea)` | Acumula el MAE o aciertos de validación. |
| 91 | `total = total + len(y_lote)` | Cuenta ejemplos totales de validación. |
| 92 | `historial["val_loss"].append(suma_perdida / total)` | Registra la `val_loss` de esta época. |
| 93 | `historial["val_" + nombre_metrica].append(suma_metrica / total)` | Registra `val_mae` o `val_accuracy` de esta época. |
| 95 | `# --- early stopping` | Separador visual: lógica manual de parada temprana. |
| 96 | `if historial["val_loss"][-1] < mejor_perdida:` | Comprueba si la `val_loss` de la época recién terminada batió el récord anterior. |
| 97 | `mejor_perdida = historial["val_loss"][-1]` | Actualiza el récord de mejor `val_loss`. |
| 98 | `mejores_pesos = copy.deepcopy(modelo.state_dict())` | Hace una copia profunda independiente de los pesos actuales (sin `deepcopy`, seguirían mutando en las siguientes épocas). |
| 99 | `epocas_sin_mejora = 0` | Reinicia el contador de paciencia porque sí hubo mejora. |
| 100 | `else:` | Si la `val_loss` no mejoró... |
| 101 | `epocas_sin_mejora = epocas_sin_mejora + 1` | ...incrementa el contador de épocas estancadas. |
| 102 | `if epocas_sin_mejora >= PACIENCIA:` | Si ya lleva 5 épocas seguidas sin mejorar... |
| 103 | `break` | ...interrumpe el bucle de épocas para evitar [[sobreajuste]] y ahorrar tiempo. |
| 104 | `modelo.load_state_dict(mejores_pesos)` | Al salir del bucle (por early stopping o fin de épocas), restaura los pesos de la mejor época. |
| 105 | `return historial, time.time() - inicio` | Devuelve las curvas registradas y el tiempo total transcurrido. |
| 108 | `def calcular_metrica(salida, y, tarea):` | Calcula la métrica del lote devolviendo la **suma** (no la media) para promediar exacto al final de la época. |
| 109 | `# devuelve la SUMA del lote (se promedia al final de la época)` | Comentario explicando la convención del retorno. |
| 110 | `if tarea == "regresion":` | Caso Jena. |
| 111 | `return (salida - y).abs().sum().item()` | Suma de errores absolutos $\lvert \hat{y} - y \rvert$ del lote (al dividir por `total` dará el MAE). |
| 112 | `if tarea == "binaria":` | Caso IMDB. |
| 113 | `return ((salida > 0).float() == y).sum().item()` | Cuenta aciertos: como $\sigma(0) = 0.5$, un logit $>0$ equivale exactamente a probabilidad $>0.5$ sin gastar cómputo en `sigmoid`. |
| 114 | `return (salida.argmax(dim=1) == y).sum().item()` | En multiclase, toma el índice del logit más alto por fila (`dim=1`) y cuenta cuántos coinciden con `y`. |
| 117 | `def predecir_pytorch(modelo, X, tarea):` | Genera predicciones en formato NumPy para evaluar en test igual que `modelo.predict()` de Keras. |
| 118 | `modelo.eval()` | Apaga Dropout antes de predecir. |
| 119 | `X = torch.as_tensor(X)` | Convierte `X` a tensor (todavía en CPU para mover solo de a 1000 a GPU y no saturar VRAM). |
| 120 | `resultados = []` | Lista donde se irán guardando los bloques predichos. |
| 121 | `with torch.no_grad():` | Desactiva gradientes en inferencia. |
| 122 | `for inicio in range(0, len(X), 1000):` | Procesa los datos de test en tandas de 1000 ejemplos. |
| 123 | `salida = modelo(X[inicio:inicio + 1000].to(dispositivo))` | Sube el bloque a GPU/CPU y obtiene la salida cruda del modelo. |
| 124 | `if tarea == "binaria":` | En IMDB queremos probabilidades entre 0 y 1. |
| 125 | `salida = torch.sigmoid(salida).squeeze(1)` | Convierte logits a probabilidades con sigmoide y deja vector 1D. |
| 126 | `elif tarea == "multiclase":` | En ICBHI queremos vector de 4 probabilidades que sumen 1. |
| 127 | `salida = torch.softmax(salida, dim=1)` | Aplica softmax por fila (`dim=1`). |
| 128 | `else:` | En Jena (regresión) la salida ya es el valor predicho. |
| 129 | `salida = salida.squeeze(1)` | Convierte `(lote, 1)` a vector 1D `(lote,)`. |
| 130 | `resultados.append(salida.cpu().numpy())` | Baja el bloque a CPU, lo pasa a NumPy y lo añade a la lista. |
| 131 | `return np.concatenate(resultados)` | Une todos los bloques en un único arreglo NumPy con todas las predicciones. |
| 134 | `def graficar_curvas(historiales, nombre_metrica, titulo):` | Dibuja una rejilla 2×2 de [[curvas-de-aprendizaje]]: fila 0 = Keras, fila 1 = PyTorch; col 0 = pérdida, col 1 = métrica. |
| 135 | `# historiales: {(tipo, framework): historial}; una fila por framework` | Documenta la estructura del diccionario de entrada. |
| 136 | `figura, ejes = plt.subplots(2, 2, figsize=(14, 8))` | Crea figura con 2 filas y 2 columnas de subgráficas de 14×8 pulgadas. |
| 137 | `fila = 0` | Índice de fila actual (0 para Keras, 1 para PyTorch). |
| 138 | `for framework in ["Keras", "PyTorch"]:` | Recorre los dos frameworks. |
| 139 | `for tipo in TIPOS_RNN:` | Superpone RNN, LSTM y GRU en los mismos ejes para compararlos visualmente. |
| 140 | `historial = historiales[(tipo, framework)]` | Recupera las curvas del par `(modelo, framework)`. |
| 141 | `epocas = range(1, len(historial["loss"]) + 1)` | Crea eje X empezando en época 1 (puede variar entre modelos por early stopping). |
| 142 | `ejes[fila, 0].plot(epocas, historial["loss"], color=COLORES_MODELOS[tipo], linestyle="--", alpha=0.6)` | Traza pérdida de entrenamiento como línea discontinua semitransparente. |
| 143 | `ejes[fila, 0].plot(epocas, historial["val_loss"], color=COLORES_MODELOS[tipo], label=tipo)` | Traza pérdida de validación como línea continua y le pone etiqueta en la leyenda. |
| 144 | `ejes[fila, 1].plot(epocas, historial[nombre_metrica], color=COLORES_MODELOS[tipo], linestyle="--", alpha=0.6)` | Traza métrica (MAE o accuracy) de entrenamiento en línea discontinua. |
| 145 | `ejes[fila, 1].plot(epocas, historial["val_" + nombre_metrica], color=COLORES_MODELOS[tipo], label=tipo)` | Traza métrica de validación en línea continua. |
| 146 | `ejes[fila, 0].set_title(titulo + " — " + framework + " — pérdida (continua = validación, discontinua = entrenamiento)",` | Título explicativo de la subgráfica de pérdida. |
| 147 | `fontsize=9)` | Tamaño de letra reducido para que no se solape con la gráfica vecina. |
| 148 | `ejes[fila, 1].set_title(titulo + " — " + framework + " — " + nombre_metrica, fontsize=9)` | Título de la subgráfica de métrica. |
| 149 | `ejes[fila, 0].set_xlabel("Época")` | Etiqueta del eje X de la columna de pérdida. |
| 150 | `ejes[fila, 1].set_xlabel("Época")` | Etiqueta del eje X de la columna de métrica. |
| 151 | `ejes[fila, 0].legend()` | Muestra la leyenda (RNN / LSTM / GRU) en pérdida. |
| 152 | `ejes[fila, 1].legend()` | Muestra la leyenda en métrica. |
| 153 | `fila = fila + 1` | Pasa a la fila siguiente (PyTorch). |
| 154 | `plt.tight_layout()` | Ajusta márgenes automáticamente para que no se corten títulos ni ejes. |
| 155 | `plt.show()` | Renderiza la figura en el notebook. |
| 158 | `def guardar_historiales(historiales, nombre_dataset):` | Persiste todas las curvas de entrenamiento en archivos CSV en `DIR_SALIDAS`. |
| 159 | `for clave in historiales:` | Recorre cada clave `(tipo, framework)`. |
| 160 | `tipo, framework = clave` | Desempaqueta la tupla en nombre de arquitectura y framework. |
| 161 | `pd.DataFrame(historiales[clave]).to_csv(` | Convierte el diccionario de listas en `DataFrame` y lo escribe a disco como CSV. |
| 162 | `os.path.join(DIR_SALIDAS, "historial_" + nombre_dataset + "_" + tipo + "_" + framework + ".csv"),` | Construye el nombre único del archivo (ej. `historial_jena_GRU_PyTorch.csv`). |
| 163 | `index_label="epoca")` | Nombra la columna índice como `epoca` para que el CSV sea limpio y legible. |
| 166 | `resultados_globales = []` | Lista acumuladora global donde cada parte (A, B, C) añadirá sus filas de resultados de test para la tabla final. |

### Conceptos y generalidades
- **Paridad estricta Keras vs. PyTorch:** ambos usan Adam (`lr=0.001`), recorte de gradiente L2 a `1.0`, lotes de 128, early stopping sobre `val_loss` con paciencia 5 restaurando los mejores pesos, y validación **sin** `pesos_clases` en ICBHI. Así cualquier diferencia en resultados se debe al framework/inicialización y no a configuraciones desiguales.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos `clip_grad_norm_(..., 1.0)` y `clipnorm=1.0`?** En secuencias largas (como 250 pasos en IMDB o 157 en ICBHI), sobre todo en la **RNN simple**, el gradiente puede explotar: la pérdida salta bruscamente hacia arriba o se vuelve `NaN` y el entrenamiento se arruina.
- **¿Qué pasa si ponemos `torch.sigmoid` dentro de `forward()` y seguimos usando `BCEWithLogitsLoss()`?** Se aplicaría una **doble sigmoide** (`sigmoid(sigmoid(x))`): la salida quedaría atrapada entre $0.5$ y $0.731$ (nunca podría predecir probabilidades menores a $0.5$!), destruyendo el aprendizaje en IMDB.
- **¿Qué pasa si cambiamos `MSELoss()` por `CrossEntropyLoss()` en Jena (regresión)?** Fallaría inmediatamente con error de tipos/formas: `CrossEntropyLoss` exige enteros de clase (`torch.long`) y varias columnas de logits, mientras que Jena predice un único número real continuo (`float32`).
- **¿Qué pasa si olvidamos `optimizador.zero_grad()` en el bucle de PyTorch?** Los gradientes de cada lote se irían **sumando** a los de los lotes anteriores indefinidamente; los pasos de actualización se volverían gigantes y erráticos.
- **¿Qué pasa si quitamos `copy.deepcopy(...)` y escribimos `mejores_pesos = modelo.state_dict()`?** `state_dict()` devuelve referencias a los mismos tensores vivos del modelo; en las épocas siguientes se seguirían sobreescribiendo y al final restauraríamos los pesos **peores** (última época), anulando el early stopping.
- **¿Qué pasa si olvidamos `modelo.eval()` antes de validar/predecir?** El `Dropout(0.3)` seguiría apagando el 30 % de neuronas al azar durante la evaluación: la precisión bajaría y cada ejecución daría un número distinto.
- **¿Qué pasa si ponemos `PACIENCIA = 1` o `PACIENCIA = 20`?** Con `1`, cualquier pequeña fluctuación normal de `val_loss` detiene el entrenamiento demasiado pronto ([[subajuste]]). Con `20`, sigue entrenando muchas épocas inútiles en [[sobreajuste]] (desperdiciando tiempo de GPU), aunque `restore_best_weights` recuperaría la mejor época.

---

# Parte A — Serie de tiempo: Weather Jena

## Celda de código #4 — Descarga y carga del dataset Weather Jena (Celda 8 del notebook)

**¿Qué hace esta celda en cristiano?**
Descarga el archivo comprimido de la estación meteorológica de Jena (2009–2016), lo lee directamente con `pandas`, muestra sus dimensiones, los tipos de datos de cada columna y las primeras 5 filas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `ruta_zip = keras.utils.get_file(` | Descarga el dataset (o reutiliza la copia en caché si ya se descargó antes) y devuelve su ruta local. |
| 2 | `"jena_climate_2009_2016.csv.zip",` | Nombre con el que se guarda el archivo en caché. |
| 3 | `"https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",` | URL oficial alojada por TensorFlow con las 420 551 filas de clima cada 10 minutos. |
| 4 | `cache_dir=DIR_DATOS, cache_subdir="jena")` | Lo almacena dentro de `DIR_DATOS/jena` (disco temporal rápido en Colab). |
| 5 | `jena = pd.read_csv(ruta_zip)` | Lee el CSV directamente desde el `.zip` sin necesidad de descomprimirlo manualmente. |
| 7 | `print("Filas:", jena.shape[0], "\| columnas:", jena.shape[1])` | Imprime número total de filas (420 551) y columnas (15: fecha + 14 variables meteorológicas). |
| 8 | `print(jena.dtypes)` | Muestra el tipo de cada columna (`object` para la fecha como texto, `float64` para las 14 medidas). |
| 9 | `jena.head()` | Muestra en tabla bonita las primeras 5 filas para inspeccionar nombres, unidades y formato de fecha. |

### Conceptos y generalidades
- En [[series-de-tiempo]], la primera inspección siempre verifica tamaño, frecuencia de muestreo y tipos de variables ([[tipos-de-variables]]).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si no pasamos `cache_dir=DIR_DATOS`?** `keras.utils.get_file` descargaría en `~/.keras/datasets/` por defecto; funciona, pero rompe la organización centralizada en `DIR_DATOS`.

---

## Celda de código #5 — Inspección temporal, duplicados, nulos y estadísticas (Celda 9 del notebook)

**¿Qué hace esta celda en cristiano?**
Convierte la columna de fecha a tipo `datetime`, comprueba el rango temporal, verifica si todas las filas están separadas exactamente por 10 minutos, cuenta fechas duplicadas y `NaN`, y muestra el resumen estadístico (`describe`) de todas las variables.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `jena["Date Time"] = pd.to_datetime(jena["Date Time"], format="%d.%m.%Y %H:%M:%S")` | Parsea el texto `"01.01.2009 00:10:00"` a objeto de fecha-hora real (`datetime64`) usando formato día.mes.año. |
| 2 | `print("Desde", jena["Date Time"].min(), "hasta", jena["Date Time"].max())` | Muestra el inicio (01/01/2009) y fin (01/01/2017) de la serie temporal. |
| 4 | `diferencias = jena["Date Time"].diff().value_counts()` | Calcula el salto de tiempo entre cada fila y la anterior (`diff()`) y cuenta qué intervalos se repiten más. |
| 5 | `print("\nIntervalos entre filas más frecuentes:")` | Encabezado para los intervalos. |
| 6 | `print(diferencias.head(5))` | Imprime los 5 intervalos más comunes: revela que casi todos son 10 min, pero hay duplicados (0 min), saltos y retrocesos. |
| 7 | `print("\nFechas duplicadas:", jena["Date Time"].duplicated().sum())` | Cuenta cuántas marcas de tiempo aparecen repetidas (327 duplicados que habrá que limpiar). |
| 8 | `print("Valores NaN:", jena.isna().sum().sum())` | Suma total de valores `NaN` explícitos en toda la tabla (da 0, aunque luego veremos que hay faltantes **ocultos**). |
| 10 | `jena.describe().T.round(2)` | Resumen estadístico traspuesto (`.T`, una fila por variable) redondeado a 2 decimales: delata el mínimo `-9999` en viento. |

### Conceptos y generalidades
- Un dataset sin `NaN` no garantiza datos limpios: `describe()` sirve para cazar [[outliers]] y [[valores-faltantes]] disfrazados de códigos centinela (`-9999`), y `diff()` revela si la [[series-de-tiempo|serie de tiempo]] es irregular.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si omitimos `format="%d.%m.%Y %H:%M:%S"` en `pd.to_datetime`?** Pandas puede malinterpretar el formato europeo `DD.MM.YYYY` como formato estadounidense `MM.DD.YYYY` (intercambiando días y meses cuando el día ≤ 12) o lanzar un aviso/error y tardar mucho más en parsear 420 551 filas.
- **¿Qué pasa si confiamos solo en `isna().sum()` y no miramos `describe()`?** Nos quedaríamos con los `-9999` en viento: al estandarizar (Z-score), la desviación estándar saldría inflada a ~65 m/s y casi todas las velocidades normales de viento quedarían aplastadas cerca de 0, destruyendo esa señal.

---

## Celda de código #6 — Detección de valores centinela `-9999` (Celda 10 del notebook)

**¿Qué hace esta celda en cristiano?**
Recorre todas las columnas numéricas de Jena para detectar exactamente cuáles contienen el código de error del sensor `-9999` y cuántos casos tiene cada una.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `columnas_negativas = []` | Lista vacía donde se guardarán los nombres de columnas que contengan `-9999` (se reutilizará al limpiar). |
| 2 | `for columna in jena.columns[1:]:` | Recorre todas las columnas excepto la posición `0` (`Date Time`). |
| 3 | `cantidad = (jena[columna] == -9999).sum()` | Cuenta cuántas filas tienen exactamente el valor centinela `-9999` en esa columna. |
| 4 | `if cantidad > 0:` | Si encontró al menos un `-9999`... |
| 5 | `columnas_negativas.append(columna)` | ...guarda el nombre de la columna (`wv (m/s)` y `max. wv (m/s)`). |
| 6 | `print(columna, "-> valores -9999:", cantidad)` | Imprime cuántos valores erróneos se encontraron (18 en velocidad del viento, 20 en ráfaga máxima). |

### Conceptos y generalidades
- Detectar automáticamente `columnas_negativas` evita escribir nombres a mano y asegura limpieza sistemática de [[valores-faltantes]] codificados por sensores meteorológicos.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si chequeamos `< 0` en lugar de `== -9999`?** Cometeríamos un error grave en `T (degC)`, `Tdew (degC)` y `Tpot`, porque las temperaturas reales en Alemania en invierno **son legítimamente negativas** (hasta −20 °C).

---

## Celda de código #7 — Gráficas exploratorias de temperatura y viento (Celda 11 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja tres paneles apilados: la temperatura en los 8 años (mostrando el ciclo anual), un zoom de 10 días de julio 2015 (mostrando el ciclo diario) y la velocidad del viento (mostrando visualmente los picos imposibles de `-9999`).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(3, 1, figsize=(14, 9))` | Crea 3 gráficas apiladas verticalmente (3 filas, 1 columna). |
| 2 | `ejes[0].plot(jena["Date Time"], jena["T (degC)"], color=COLOR_AZUL, linewidth=0.3)` | Traza los 8 años completos de temperatura; `linewidth=0.3` evita que 420 000 puntos formen una mancha gruesa. |
| 3 | `ejes[0].set_title("Temperatura 2009–2016 (cada 10 min)")` | Título del panel superior (hace evidente la onda estacional invierno/verano). |
| 4 | `ejes[0].set_ylabel("°C")` | Etiqueta de unidades en el eje Y. |
| 6 | `diez_dias = jena[(jena["Date Time"] >= "2015-07-01") & (jena["Date Time"] < "2015-07-11")]` | Filtra un recorte de 10 días de verano para poder ver el detalle hora por hora. |
| 7 | `ejes[1].plot(diez_dias["Date Time"], diez_dias["T (degC)"], color=COLOR_AZUL)` | Dibuja esos 10 días: se ven claramente 10 picos diarios (tarde calurosa, madrugada fría). |
| 8 | `ejes[1].set_title("Temperatura — 10 días de julio 2015 (ciclo diario)")` | Título del panel central. |
| 9 | `ejes[1].set_ylabel("°C")` | Unidades del eje Y. |
| 11 | `ejes[2].plot(jena["Date Time"], jena["wv (m/s)"], color=COLOR_NARANJA, linewidth=0.3)` | Grafica la velocidad del viento sin limpiar: los 18 puntos en `-9999` aplastan toda la serie normal arriba en el 0. |
| 12 | `ejes[2].set_title("Velocidad del viento: los -9999 son valores faltantes codificados")` | Título explicativo del hallazgo visual. |
| 13 | `ejes[2].set_ylabel("m/s")` | Unidades del eje Y. |
| 14 | `plt.tight_layout()` | Evita solapamientos entre títulos y etiquetas. |
| 15 | `plt.show()` | Muestra las tres gráficas. |

### Conceptos y generalidades
- Estas gráficas justifican dos decisiones de ingeniería de características: agregar [[codificacion-ciclica]] diaria y anual (por los dos ciclos visibles) y reemplazar `-9999` en viento antes de escalar.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si solo miramos la gráfica de 8 años sin el zoom de 10 días?** Veríamos la estacionalidad anual, pero no apreciaríamos con claridad la oscilación diaria ni justificaríamos tan bien elegir una ventana de 48 horas (dos ciclos diarios completos).

---

## Celda de código #8 — Matriz de correlaciones entre variables de Jena (Celda 12 del notebook)

**¿Qué hace esta celda en cristiano?**
Calcula la matriz de correlación lineal de Pearson entre las 14 variables meteorológicas, la muestra como mapa de calor y ordena cuáles correlacionan más fuerte con la temperatura objetivo `T (degC)`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `correlaciones = jena.drop(columns=["Date Time"]).corr()` | Quita la fecha y calcula la [[correlacion-de-pearson]] entre todos los pares de variables numéricas. |
| 2 | `plt.figure(figsize=(9, 7))` | Crea una figura cuadrada suficientemente grande para leer 14 etiquetas. |
| 3 | `plt.imshow(correlaciones, cmap="coolwarm", vmin=-1, vmax=1)` | Dibuja la matriz con mapa divergente azul (−1) a rojo (+1) fijando extremos simétricos `[-1, 1]`. |
| 4 | `plt.colorbar()` | Añade la barra lateral de escala de colores. |
| 5 | `plt.xticks(range(len(correlaciones)), correlaciones.columns, rotation=90)` | Pone los nombres de las 14 variables en el eje X rotados 90° para que no se encimen. |
| 6 | `plt.yticks(range(len(correlaciones)), correlaciones.columns)` | Pone los mismos nombres en el eje Y. |
| 7 | `plt.title("Correlación entre variables de Jena")` | Título del mapa de calor. |
| 8 | `plt.tight_layout()` | Ajusta márgenes para que quepan las etiquetas verticales. |
| 9 | `plt.show()` | Muestra el mapa de calor. |
| 11 | `print("Correlación con la temperatura:")` | Encabezado de la lista ordenada. |
| 12 | `print(correlaciones["T (degC)"].sort_values(ascending=False).round(3))` | Lista las variables de mayor a menor correlación con la temperatura (destacan `Tpot`, `VPmax`, `Tdew`, `rho` negativa). |

### Conceptos y generalidades
- Confirma que hay múltiples sensores muy informativos sobre el estado térmico (temperatura potencial, presión de vapor, punto de rocío, densidad del aire), por lo que alimentar la RNN con **todas** las variables (multivariante) ayuda más que usar solo la temperatura.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si omitimos `vmin=-1, vmax=1` en `imshow`?** Matplotlib escalaría el mapa de colores entre el mínimo y máximo observado (p. ej. `-0.96` y `+1.0`), desplazando el blanco (correlación 0) y engañando al ojo.

---

## Celda de código #9 — Limpieza, vectores de viento, remuestreo horario y codificación cíclica (Celda 15 del notebook)

**¿Qué hace esta celda en cristiano?**
Corrige los `-9999` a `0.0`, transforma la velocidad y dirección del viento (en grados) en componentes cartesianas `(x, y)`, elimina fechas duplicadas, agrupa promediando por hora, rellena las horas sin datos por interpolación lineal y añade las 4 señales cíclicas (`hora sen/cos`, `año sen/cos`), pasando de 14 a 19 variables limpias.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `jena_limpio = jena.copy()` | Trabaja sobre una copia para no alterar el DataFrame original `jena`. |
| 2 | `for columna in columnas_negativas:` | Recorre las dos columnas de viento que tenían `-9999`. |
| 3 | `jena_limpio.loc[jena_limpio[columna] == -9999, columna] = 0.0` | Reemplaza los códigos de error `-9999` por `0.0 m/s` (valor físicamente válido, no existe viento negativo). |
| 5 | `radianes = jena_limpio["wd (deg)"] * np.pi / 180` | Convierte el ángulo de dirección del viento de grados (`0..360`) a radianes para poder aplicar `sin`/`cos`. |
| 6 | `jena_limpio["viento x"] = jena_limpio["wv (m/s)"] * np.cos(radianes)` | Componente horizontal (Este–Oeste) del vector viento. |
| 7 | `jena_limpio["viento y"] = jena_limpio["wv (m/s)"] * np.sin(radianes)` | Componente vertical (Norte–Sur) del vector viento. |
| 8 | `jena_limpio["viento max x"] = jena_limpio["max. wv (m/s)"] * np.cos(radianes)` | Componente `x` de la ráfaga máxima de viento. |
| 9 | `jena_limpio["viento max y"] = jena_limpio["max. wv (m/s)"] * np.sin(radianes)` | Componente `y` de la ráfaga máxima de viento. |
| 10 | `jena_limpio = jena_limpio.drop(columns=["wv (m/s)", "max. wv (m/s)", "wd (deg)"])` | Borra las 3 columnas polares originales (velocidad, ráfaga y ángulo) porque ya están representadas sin salto en 360°/0°. |
| 12 | `jena_limpio = jena_limpio.drop_duplicates(subset="Date Time").set_index("Date Time")` | Elimina las 327 fechas repetidas y fija `Date Time` como índice temporal del DataFrame. |
| 13 | `jena_horario = jena_limpio.resample("1h").mean()` | Remuestrea de cada 10 min a **1 fila por hora** promediando las ~6 mediciones de cada hora (reduce 6× el tamaño y alinea la rejilla). |
| 14 | `horas_vacias = jena_horario.isna().any(axis=1).sum()` | Cuenta cuántas horas quedaron completamente sin mediciones (`NaN`) tras el remuestreo. |
| 15 | `jena_horario = jena_horario.interpolate(method="linear")` | Rellena esas horas vacías trazando una línea recta entre la hora válida anterior y la siguiente. |
| 16 | `print("Filas horarias:", len(jena_horario), "\| horas sin medición (interpoladas):", horas_vacias)` | Informa cuántas filas horarias quedaron (~70 129) y cuántos huecos se interpolaron. |
| 18 | `segundos = jena_horario.index.map(pd.Timestamp.timestamp).to_numpy()` | Convierte cada fecha-hora a segundos transcurridos desde 1970 (tiempo Unix continuo). |
| 19 | `DIA = 24 * 60 * 60` | Duración exacta de un día en segundos (86 400 s). |
| 20 | `ANIO = 365.2425 * DIA` | Duración promedio de un año gregoriano en segundos (incluye años bisiestos). |
| 21 | `jena_horario["hora sen"] = np.sin(segundos * 2 * np.pi / DIA)` | Coordenada seno del ciclo diario (da una vuelta completa cada 24 h). |
| 22 | `jena_horario["hora cos"] = np.cos(segundos * 2 * np.pi / DIA)` | Coordenada coseno del ciclo diario; junto con el seno identifica cada hora de forma única y continua. |
| 23 | `jena_horario["año sen"] = np.sin(segundos * 2 * np.pi / ANIO)` | Coordenada seno del ciclo anual (estación del año). |
| 24 | `jena_horario["año cos"] = np.cos(segundos * 2 * np.pi / ANIO)` | Coordenada coseno del ciclo anual (31 de dic queda pegado al 1 de ene). |
| 26 | `print("Variables de entrada:", len(jena_horario.columns))` | Muestra el número final de características por paso temporal (19 variables). |
| 27 | `print(list(jena_horario.columns))` | Imprime la lista completa de las 19 columnas finales. |

### Conceptos y generalidades
- **[[codificacion-ciclica|Codificación cíclica]]:** tanto la dirección del viento (`0°`–`360°`) como la hora (`0`–`23`) y la época del año (`1`–`365`) viven en un círculo, no en una recta. El par `(sin, cos)` preserva la cercanía real en la frontera.
- **Por qué `resample("1h")`:** para predecir a 6 horas, 48 horas cada 10 min serían 288 pasos (muy costoso y ruidoso); promediar a 1 hora deja 48 pasos limpios con 6× menos cómputo y arregla automáticamente las irregularidades de 10/20/30 min.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si ponemos la hora como entero `0..23` y el mes como `1..12` en vez de `sin` y `cos`?** La red vería que las `23:00` y las `00:00` están a la **máxima distancia posible** (23 unidades de diferencia) aunque solo las separa 1 hora; igual entre diciembre (12) y enero (1). Además, si solo pusiéramos `sin` sin `cos`, dos horas distintas del día compartirían el mismo valor (p. ej. 03:00 y 09:00 tienen el mismo seno) y la red no sabría si está amaneciendo o anocheciendo.
- **¿Qué pasa si convertimos el viento a vector `(x, y)` *después* de hacer `resample("1h").mean()`?** Promediar ángulos directamente falla: el promedio de `359°` y `1°` (ambos viento del Norte) daría `180°` (viento del Sur, totalmente opuesto!). Por eso **primero** se pasa a `(x, y)` y **luego** se promedia por hora.
- **¿Qué pasa si NO interpolamos las horas vacías (`NaN`)?** Cualquier ventana que toque un `NaN` produciría `NaN` en las multiplicaciones de la RNN y contaminaría la pérdida y todos los pesos de la red a `NaN` en el primer lote.

---

## Celda de código #10 — División cronológica, Z-score sin fuga y ventanas deslizantes (Celda 16 del notebook)

**¿Qué hace esta celda en cristiano?**
Divide los 8 años cronológicamente en 70 % entrenamiento, 15 % validación y 15 % prueba, normaliza las 19 variables usando **solo** la media y desviación estándar de entrenamiento, y construye ventanas deslizantes de 48 horas (`X`) para predecir la temperatura 6 horas después (`y`).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `PASOS_ENTRADA = 48` | Cada secuencia de entrada mira hacia atrás 48 horas (2 días completos). |
| 2 | `HORIZONTE = 6` | Objetivo: predecir la temperatura `6` horas después del final de la ventana. |
| 3 | `COLUMNA_OBJETIVO = list(jena_horario.columns).index("T (degC)")` | Busca el índice numérico de la columna temperatura (`T (degC)`) dentro del arreglo NumPy. |
| 5 | `n_total = len(jena_horario)` | Número total de horas en la serie completa (~70 129). |
| 6 | `fin_train = int(n_total * 0.70)` | Índice de corte donde termina entrenamiento (primeros 70 % de los años). |
| 7 | `fin_val = int(n_total * 0.85)` | Índice de corte donde termina validación (siguiente 15 %); de ahí al final es prueba (último 15 %). |
| 8 | `valores = jena_horario.to_numpy().astype("float32")` | Convierte la tabla a matriz NumPy `float32` (la precisión estándar y más rápida en GPU para Deep Learning). |
| 10 | `media_jena = valores[:fin_train].mean(axis=0)` | Calcula la [[media]] de cada una de las 19 columnas **usando solo el tramo de entrenamiento** (evita [[fuga-de-informacion]]). |
| 11 | `desviacion_jena = valores[:fin_train].std(axis=0)` | Calcula la [[desviacion-estandar]] de cada columna **solo en entrenamiento**. |
| 12 | `valores_normalizados = (valores - media_jena) / desviacion_jena` | Aplica [[estandarizacion-z-score]] a toda la serie usando exclusivamente los parámetros de entrenamiento (equivalente a `fit` en train y `transform` en todo). |
| 15 | `def crear_ventanas(datos, inicio, fin):` | Genera todos los pares `(ventana_48h, temperatura_en_+6h)` contenidos estrictamente dentro del rango `[inicio, fin)`. |
| 16 | `X, y = [], []` | Listas acumuladoras de ventanas de entrada y temperaturas objetivo. |
| 17 | `for posicion in range(inicio, fin - PASOS_ENTRADA - HORIZONTE + 1):` | Desliza la ventana hora a hora sin pasarse jamás del índice `fin` (así ninguna ventana de train cruza a val, ni de val a prueba). |
| 18 | `X.append(datos[posicion:posicion + PASOS_ENTRADA])` | Recorta 48 horas consecutivas con sus 19 variables: matriz `(48, 19)`. |
| 19 | `y.append(datos[posicion + PASOS_ENTRADA + HORIZONTE - 1, COLUMNA_OBJETIVO])` | Toma la temperatura 6 horas después del último paso de `X` (el último paso de `X` es `posicion + 47`; sumarle `6` da `posicion + 53 = posicion + 48 + 6 - 1`). |
| 20 | `return np.array(X, dtype="float32"), np.array(y, dtype="float32")` | Empaqueta en tensores NumPy: `X` con forma `(N, 48, 19)` e `y` con forma `(N,)`. |
| 23 | `X_train_jena, y_train_jena = crear_ventanas(valores_normalizados, 0, fin_train)` | Construye las ventanas de entrenamiento (2009–2014). |
| 24 | `X_val_jena, y_val_jena = crear_ventanas(valores_normalizados, fin_train, fin_val)` | Construye las ventanas de validación (2014–2015). |
| 25 | `X_prueba_jena, y_prueba_jena = crear_ventanas(valores_normalizados, fin_val, n_total)` | Construye las ventanas de prueba (oct-2015 a dic-2016, 10 467 ventanas). |
| 27 | `fechas = jena_horario.index` | Guarda el índice de fechas para imprimir rangos y luego analizar el error por hora del día. |
| 28 | `print("Entrenamiento:", fechas[0].date(), "a", fechas[fin_train - 1].date(), "->", X_train_jena.shape)` | Imprime fechas exactas y forma 3D de train. |
| 29 | `print("Validación   :", fechas[fin_train].date(), "a", fechas[fin_val - 1].date(), "->", X_val_jena.shape)` | Imprime fechas exactas y forma 3D de validación. |
| 30 | `print("Prueba       :", fechas[fin_val].date(), "a", fechas[-1].date(), "->", X_prueba_jena.shape)` | Imprime fechas exactas y forma 3D de prueba. |
| 32 | `media_T = media_jena[COLUMNA_OBJETIVO]` | Guarda la media de la temperatura en °C para poder desnormalizar las predicciones luego. |
| 33 | `desviacion_T = desviacion_jena[COLUMNA_OBJETIVO]` | Guarda la desviación estándar de la temperatura en °C para desnormalizar. |
| 34 | `print("Temperatura de entrenamiento: media", round(float(media_T), 2), "°C, desviación", round(float(desviacion_T), 2), "°C")` | Muestra la referencia de temperatura media y dispersión del entrenamiento. |

### Conceptos y generalidades
- **Doble prevención de [[fuga-de-informacion]]:** (1) la partición es **cronológica** (futuro nunca entra en entrenamiento), y (2) la media/desviación se calculan **solo sobre `valores[:fin_train]`** ([[fit-y-transform]]).
- **Ojo al `- 1` en `posicion + PASOS_ENTRADA + HORIZONTE - 1`:** como `datos[posicion : posicion + 48]` incluye hasta `posicion + 47`, la hora "+1 después" es `posicion + 48`, y la hora "+6 después" es `posicion + 47 + 6 = posicion + 53 = posicion + 48 + 6 - 1`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si hacemos `train_test_split(..., shuffle=True)` sobre las ventanas de Jena?** Habría una **fuga temporal brutal**: las ventanas se solapan en 47 de sus 48 horas. La ventana que termina a las 14:00 podría caer en train y la de las 15:00 en test, así que el modelo "vería el futuro" y memorizaría días de prueba, dando un RMSE artificialmente bajo e inútil en producción.
- **¿Qué pasa si calculamos `media_jena` y `desviacion_jena` sobre todo `valores` antes de cortar en `fin_train`?** Habría [[fuga-de-informacion]] estadística: las condiciones climáticas de 2015–2016 influirían en el escalado del conjunto de entrenamiento.
- **¿Qué pasa si olvidamos el `- 1` en `posicion + PASOS_ENTRADA + HORIZONTE - 1`?** Estaríamos prediciendo a **7 horas** en vez de 6 horas (un error *off-by-one* clásico), y además en la última iteración del bucle lanzaría `IndexError` fuera de rango.

---

## Celda de código #11 — Línea base de persistencia en grados °C (Celda 18 del notebook)

**¿Qué hace esta celda en cristiano?**
Define la función `a_grados` para volver de Z-score a °C y evalúa el modelo más tonto posible (**persistencia**: "dentro de 6 horas hará exactamente la misma temperatura que ahora") para tener una vara de medir mínima.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def a_grados(valores_normalizados_T):` | Función inversa de la estandarización Z-score para la columna de temperatura. |
| 2 | `return valores_normalizados_T * desviacion_T + media_T` | Deshace $(T - \mu)/\sigma$ multiplicando por $\sigma$ y sumando $\mu$ para expresar errores en °C interpretables. |
| 5 | `prediccion_persistencia = a_grados(X_prueba_jena[:, -1, COLUMNA_OBJETIVO])` | Toma, para cada ventana de prueba, la temperatura del **último paso conocido** (`-1`, o sea "ahora mismo") y la pasa a °C. |
| 6 | `real_prueba_jena = a_grados(y_prueba_jena)` | Convierte las temperaturas reales objetivo (+6 h) del conjunto de prueba a °C. |
| 7 | `rmse_persistencia = np.sqrt(mean_squared_error(real_prueba_jena, prediccion_persistencia))` | Calcula el RMSE de persistencia en °C (~3.99 °C). |
| 8 | `mae_persistencia = mean_absolute_error(real_prueba_jena, prediccion_persistencia)` | Calcula el MAE de persistencia en °C (~2.99 °C). |
| 9 | `print("Persistencia en prueba -> RMSE:", round(rmse_persistencia, 3), "°C \| MAE:", round(mae_persistencia, 3), "°C")` | Muestra la referencia a batir: cualquier RNN debe quedar muy por debajo de 3.99 °C RMSE / 2.99 °C MAE. |

### Conceptos y generalidades
- En [[series-de-tiempo]] y [[regresion]], la **persistencia** es la línea base obligatoria: sin ella no sabes si un RMSE de 1.7 °C es excelente o mediocre (aquí demuestra que nuestras redes reducen el error a menos de la mitad respecto a 3.99 °C).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si evaluamos en unidades normalizadas sin `a_grados`?** El orden relativo entre modelos sería el mismo, pero nadie entendería intuitivamente qué significa "RMSE = 0.20 desviaciones estándar" frente a "RMSE = 1.63 °C".
- **¿Qué pasa si tomamos `X_prueba_jena[:, 0, COLUMNA_OBJETIVO]` en vez de `[:, -1, ...]`?** Estaríamos prediciendo con la temperatura de hace **48 horas** (2 días atrás, misma hora del día!). Curiosamente, a 6 horas podría ser incluso mejor o peor según la amplitud del ciclo diario, pero ya no sería "persistencia" (último valor observado).

---

## Celda de código #12 — Entrenamiento de los 6 modelos de Jena (Celda 20 del notebook)

**¿Qué hace esta celda en cristiano?**
Entrena los 3 tipos de red recurrente (`RNN`, `LSTM`, `GRU`) en Keras y en PyTorch sobre Jena Climate (6 modelos), reseteando semillas antes de cada uno, registrando historiales/modelos/tiempos y guardando las curvas en CSV.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `EPOCAS_JENA = 30` | Techo máximo de 30 épocas (el early stopping suele detener antes si `val_loss` deja de bajar). |
| 2 | `historiales_jena = {}` | Diccionario que guardará las curvas por clave `(tipo, framework)`. |
| 3 | `modelos_jena = {}` | Diccionario que guardará los 6 modelos ya entrenados. |
| 4 | `tiempos_jena = {}` | Diccionario que guardará los segundos de entrenamiento de cada modelo. |
| 6 | `for tipo in TIPOS_RNN:` | Itera sobre `"RNN"`, `"LSTM"` y `"GRU"`. |
| 7 | `keras.utils.set_random_seed(SEMILLA)` | Reinicia la semilla antes de cada modelo Keras para que cada arquitectura arranque en igualdad de condiciones. |
| 8 | `modelo = crear_modelo_keras(tipo, (PASOS_ENTRADA, X_train_jena.shape[2]), 1, None)` | Construye el modelo Keras: entrada `(48, 19)`, 1 salida y activación `None` (lineal para [[regresion]]). |
| 9 | `historial, tiempo = entrenar_keras(modelo, "regresion", X_train_jena, y_train_jena,` | Entrena en Keras con pérdida MSE, métrica MAE, Adam + `clipnorm=1.0` y early stopping. |
| 10 | `X_val_jena, y_val_jena, EPOCAS_JENA)` | Pasa los datos de validación y el tope de 30 épocas. |
| 11 | `historiales_jena[(tipo, "Keras")] = historial` | Almacena el historial Keras. |
| 12 | `modelos_jena[(tipo, "Keras")] = modelo` | Almacena el modelo Keras entrenado. |
| 13 | `tiempos_jena[(tipo, "Keras")] = tiempo` | Almacena el tiempo de entrenamiento Keras. |
| 14 | `print("Keras  ", tipo, "\| épocas:", len(historial["loss"]), "\| mejor val_loss:", round(min(historial["val_loss"]), 4),` | Imprime resumen de progreso: épocas ejecutadas y mejor `val_loss` (MSE normalizado). |
| 15 | `"\| parámetros:", modelo.count_params(), "\| tiempo:", round(tiempo, 1), "s")` | Imprime total de parámetros y segundos empleados en Keras. |
| 17 | `torch.manual_seed(SEMILLA)` | Reinicia la semilla de PyTorch antes de crear/entrenar la versión PyTorch. |
| 18 | `modelo = RedRecurrente(tipo, X_train_jena.shape[2], 1)` | Crea la red PyTorch con 19 variables de entrada por paso y 1 salida lineal. |
| 19 | `historial, tiempo = entrenar_pytorch(modelo, "regresion", X_train_jena, y_train_jena,` | Entrena en PyTorch con `MSELoss`, Adam, `clip_grad_norm_(1.0)` y early stopping manual. |
| 20 | `X_val_jena, y_val_jena, EPOCAS_JENA)` | Pasa validación y límite de 30 épocas. |
| 21 | `historiales_jena[(tipo, "PyTorch")] = historial` | Guarda historial PyTorch. |
| 22 | `modelos_jena[(tipo, "PyTorch")] = modelo` | Guarda modelo PyTorch. |
| 23 | `tiempos_jena[(tipo, "PyTorch")] = tiempo` | Guarda tiempo PyTorch. |
| 24 | `print("PyTorch", tipo, "\| épocas:", len(historial["loss"]), "\| mejor val_loss:", round(min(historial["val_loss"]), 4),` | Imprime resumen de la corrida PyTorch. |
| 25 | `"\| parámetros:", contar_parametros(modelo), "\| tiempo:", round(tiempo, 1), "s")` | Imprime parámetros y tiempo en PyTorch. |
| 27 | `guardar_historiales(historiales_jena, "jena")` | Exporta los 6 CSV de curvas de Jena a `DIR_SALIDAS`. |

### Conceptos y generalidades
- Aquí se observa por qué las **salidas de regresión llevan activación lineal (`None`)**: la temperatura normalizada puede ser negativa o mayor que 1 (desde aprox. −3.5 hasta +3.0).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si ponemos activación `"sigmoid"` o `"relu"` en `crear_modelo_keras(..., 1, "relu")` para Jena?** Con `"relu"` la red nunca podría predecir temperaturas normalizadas negativas (por debajo de la media ~9.3 °C, es decir, todo el invierno quedaría mal!). Con `"sigmoid"` solo podría predecir entre `0` y `1` (desastre total en regresión).

---

## Celda de código #13 — Curvas de aprendizaje de Jena (Celda 22 del notebook)

**¿Qué hace esta celda en cristiano?**
Llama a `graficar_curvas` para dibujar las curvas de pérdida (MSE) y MAE de entrenamiento vs. validación de los 6 modelos de Jena (Keras arriba, PyTorch abajo).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `graficar_curvas(historiales_jena, "mae", "Jena")` | Dibuja las 4 subgráficas de [[curvas-de-aprendizaje]] comparando RNN, LSTM y GRU en ambos frameworks para Jena. |

### Conceptos y generalidades
- Permite verificar visualmente si hay [[sobreajuste]] (pérdida de train sigue bajando mientras `val_loss` sube) y cuándo actuó el [[early-stopping]].

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si pasamos `"accuracy"` en vez de `"mae"` en Jena?** Lanza `KeyError: 'accuracy'` porque en tareas de regresión el historial solo registra `"loss"`, `"mae"`, `"val_loss"` y `"val_mae"`.

---

## Celda de código #14 — Evaluación en prueba y tabla resumen de Jena (Celda 23 del notebook)

**¿Qué hace esta celda en cristiano?**
Evalúa los 6 modelos entrenados sobre el conjunto de prueba de Jena (oct-2015 a dic-2016), convierte las predicciones a °C, calcula RMSE y MAE, guarda cada fila en `resultados_globales` y muestra la tabla comparativa junto a la línea base de persistencia.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `predicciones_jena = {}` | Diccionario que guardará las predicciones en °C de los 6 modelos para graficarlas luego. |
| 2 | `for tipo in TIPOS_RNN:` | Recorre RNN, LSTM y GRU. |
| 3 | `for framework in ["Keras", "PyTorch"]:` | Recorre Keras y PyTorch. |
| 4 | `modelo = modelos_jena[(tipo, framework)]` | Recupera el modelo entrenado correspondiente. |
| 5 | `if framework == "Keras":` | Rama de inferencia Keras. |
| 6 | `prediccion = modelo.predict(X_prueba_jena, batch_size=1000, verbose=0)[:, 0]` | Predice en bloques de 1000 y toma `[:, 0]` para pasar de forma `(N, 1)` a vector 1D `(N,)`. |
| 7 | `parametros = modelo.count_params()` | Cuenta los parámetros del modelo Keras. |
| 8 | `else:` | Rama de inferencia PyTorch. |
| 9 | `prediccion = predecir_pytorch(modelo, X_prueba_jena, "regresion")` | Predice en bloques de 1000 sin gradientes y ya devuelve vector 1D NumPy. |
| 10 | `parametros = contar_parametros(modelo)` | Cuenta los parámetros del modelo PyTorch. |
| 11 | `prediccion = a_grados(prediccion)` | Desnormaliza las predicciones de Z-score a grados Celsius (°C). |
| 12 | `predicciones_jena[(tipo, framework)] = prediccion` | Almacena la serie predicha en °C. |
| 13 | `resultados_globales.append({` | Añade un diccionario con las métricas del modelo a la tabla global de los 18 entrenamientos. |
| 14 | `"dataset": "Jena", "modelo": tipo, "framework": framework, "parámetros": parametros,` | Metadatos del experimento y conteo de parámetros. |
| 15 | `"épocas": len(historiales_jena[(tipo, framework)]["loss"]),` | Número de épocas reales que entrenó antes de parar. |
| 16 | `"tiempo (s)": round(tiempos_jena[(tipo, framework)], 1),` | Duración del entrenamiento redondeada a décimas de segundo. |
| 17 | `"métrica principal": "RMSE °C",` | Declara que en Jena la métrica principal es RMSE en °C ([[metricas-de-regresion]]). |
| 18 | `"valor": round(float(np.sqrt(mean_squared_error(real_prueba_jena, prediccion))), 3),` | Calcula la raíz del MSE en °C (penaliza más los errores grandes). |
| 19 | `"métrica secundaria": "MAE °C",` | Declara MAE en °C como métrica secundaria (error medio absoluto). |
| 20 | `"valor 2": round(float(mean_absolute_error(real_prueba_jena, prediccion)), 3),` | Calcula el MAE en °C redondeado a 3 decimales. |
| 21 | `})` | Cierra el diccionario añadido a `resultados_globales`. |
| 23 | `tabla_jena = pd.DataFrame([fila for fila in resultados_globales if fila["dataset"] == "Jena"])` | Filtra solo las 6 filas de Jena y arma un `DataFrame` resumen. |
| 24 | `print("Persistencia -> RMSE:", round(rmse_persistencia, 3), "°C \| MAE:", round(mae_persistencia, 3), "°C")` | Recuerda la referencia de persistencia justo encima de la tabla. |
| 25 | `tabla_jena` | Muestra la tabla bonita de los 6 resultados de Jena (donde gana GRU con ~1.61–1.63 °C RMSE). |

### Conceptos y generalidades
- **Por qué reportar RMSE y MAE juntos:** el MAE (~1.23–1.37 °C) dice cuánto nos equivocamos en promedio; el RMSE (~1.61–1.79 °C) siempre es mayor y delata si hubo errores puntuales grandes (p. ej. frentes fríos repentinos).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si olvidamos `[:, 0]` en `modelo.predict(...)` de Keras?** `prediccion` tendría forma `(10467, 1)` mientras que `real_prueba_jena` tiene `(10467,)`. En la celda siguiente, restar `prediccion - real_prueba_jena` haría *broadcasting* creando una matriz gigante de `(10467, 10467)` (~438 MB) o desbordando la RAM.

---

## Celda de código #15 — Análisis de errores de Jena: primera semana, histograma y error por hora (Celda 24 del notebook)

**¿Qué hace esta celda en cristiano?**
Grafica la primera semana del conjunto de prueba comparando temperatura real vs. predicciones Keras y persistencia, elige automáticamente el mejor modelo Keras de Jena para mostrar el histograma de sus errores (`predicción - real`), y calcula el MAE desglosado por hora del día (0..23).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(2, 1, figsize=(14, 8))` | Crea dos subgráficas apiladas verticalmente. |
| 2 | `semana = 24 * 7` | Constante de 168 horas (una semana completa). |
| 3 | `horas = range(semana)` | Eje X de `0` a `167` horas. |
| 4 | `ejes[0].plot(horas, real_prueba_jena[:semana], color="black", linewidth=2, label="Real")` | Dibuja la temperatura real de esa semana con línea negra gruesa de referencia. |
| 5 | `for tipo in TIPOS_RNN:` | Recorre RNN, LSTM y GRU. |
| 6 | `ejes[0].plot(horas, predicciones_jena[(tipo, "Keras")][:semana], color=COLORES_MODELOS[tipo], label=tipo + " (Keras)")` | Superpone la curva predicha a +6 h de cada arquitectura Keras. |
| 7 | `ejes[0].plot(horas, prediccion_persistencia[:semana], color="#bbbbbb", linestyle=":", label="Persistencia")` | Añade la curva de persistencia en gris punteado (se ve claramente desfasada 6 h respecto a la real!). |
| 8 | `ejes[0].set_title("Primera semana de prueba: temperatura real y predicha a 6 horas")` | Título del panel superior. |
| 9 | `ejes[0].set_xlabel("Hora")` | Etiqueta eje X. |
| 10 | `ejes[0].set_ylabel("°C")` | Etiqueta eje Y. |
| 11 | `ejes[0].legend(fontsize=8)` | Muestra la leyenda de las 5 curvas. |
| 13 | `mejor_tipo = TIPOS_RNN[0]` | Inicializa el mejor modelo Keras asumiendo el primero (`"RNN"`). |
| 14 | `for tipo in TIPOS_RNN:` | Busca cuál de los tres tuvo menor RMSE en prueba. |
| 15 | `if np.sqrt(mean_squared_error(real_prueba_jena, predicciones_jena[(tipo, "Keras")])) < np.sqrt(mean_squared_error(real_prueba_jena, predicciones_jena[(mejor_tipo, "Keras")])):` | Compara el RMSE del modelo actual contra el mejor encontrado hasta ahora. |
| 16 | `mejor_tipo = tipo` | Actualiza `mejor_tipo` si encontró un RMSE menor (resulta ser `"GRU"`). |
| 17 | `errores_jena = predicciones_jena[(mejor_tipo, "Keras")] - real_prueba_jena` | Calcula los residuos con signo (`predicho - real`) para detectar sesgos positivos o negativos. |
| 18 | `ejes[1].hist(errores_jena, bins=80, color=COLOR_AZUL)` | Dibuja el [[histograma-y-boxplot\|histograma]] de errores: idealmente una campana centrada en `0 °C`. |
| 19 | `ejes[1].set_title("Distribución del error (predicción − real), " + mejor_tipo + " Keras")` | Título indicando cuál modelo resultó ganador. |
| 20 | `ejes[1].set_xlabel("Error (°C)")` | Etiqueta eje X. |
| 21 | `plt.tight_layout()` | Ajusta márgenes. |
| 22 | `plt.show()` | Muestra la figura. |
| 24 | `hora_del_dia = fechas[fin_val + PASOS_ENTRADA + HORIZONTE - 1:][:len(errores_jena)].hour` | Alinea cada predicción de prueba con la **hora exacta del día (0–23)** a la que corresponde la temperatura objetivo. |
| 25 | `error_por_hora = pd.Series(np.abs(errores_jena)).groupby(np.array(hora_del_dia)).mean()` | Agrupa el error absoluto por hora del día y promedia: revela a qué horas es más difícil predecir (p. ej. mediodía/tarde por nubosidad y calentamiento solar). |
| 26 | `print("Error absoluto medio por hora del día (" + mejor_tipo + " Keras):")` | Encabezado del desglose horario. |
| 27 | `print(error_por_hora.round(2).to_dict())` | Imprime el diccionario `{hora: MAE_en_°C}` redondeado a 2 decimales. |

### Conceptos y generalidades
- **Diagnóstico de residuos:** si el histograma de `predicción - real` está centrado en 0 y es simétrico, el modelo no tiene sesgo sistemático; si estuviera corrido a la derecha, estaría sobreestimando la temperatura.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si en la línea 24 usamos `fechas[fin_val:][:len(errores_jena)].hour` sin sumar `PASOS_ENTRADA + HORIZONTE - 1`?** El horario quedaría desfasado 53 horas (5 horas de diferencia en el reloj del día!), y atribuiríamos el pico de error de la tarde a una hora falsa de la mañana.

---

# Parte B — Texto: IMDB Reviews

## Celda de código #16 — Descarga, extracción y lectura de reseñas IMDB (Celda 27 del notebook)

**¿Qué hace esta celda en cristiano?**
Descarga y descomprime el dataset original `aclImdb_v1.tar.gz` (Stanford), lee los 25 000 archivos `.txt` de entrenamiento y los 25 000 de prueba asignando `0` a `neg/` y `1` a `pos/`, y comprueba que las clases estén exactamente balanceadas (50 % / 50 %).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `ruta_tar = keras.utils.get_file("aclImdb_v1.tar.gz", "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz",` | Descarga el archivo oficial de 50 000 reseñas de cine en texto crudo (en vez de la versión ya pre-codificada de `keras.datasets.imdb`, para poder ver y limpiar el texto real). |
| 2 | `cache_dir=DIR_DATOS, cache_subdir="imdb")` | Guarda el `.tar.gz` en `DIR_DATOS/imdb`. |
| 3 | `carpeta_imdb = os.path.join(DIR_DATOS, "imdb", "aclImdb")` | Construye la ruta de la carpeta que resulta al descomprimir. |
| 4 | `if not os.path.exists(carpeta_imdb):` | Solo descomprime si no existe ya (evita repetir la extracción al re-ejecutar la celda). |
| 5 | `with tarfile.open(ruta_tar) as archivo:` | Abre el paquete `.tar.gz` de forma segura (se cierra solo al salir del `with`). |
| 6 | `archivo.extractall(os.path.join(DIR_DATOS, "imdb"), filter="data")` | Extrae todo en `DIR_DATOS/imdb`; `filter="data"` es el filtro seguro recomendado por Python 3.12+ contra rutas maliciosas. |
| 9 | `def leer_resenas(particion):` | Función que lee todos los `.txt` de `"train"` o `"test"` y devuelve listas de textos y arreglo de etiquetas. |
| 10 | `textos, etiquetas = [], []` | Listas vacías para acumular reseñas y sus clases. |
| 11 | `for etiqueta, carpeta in [(0, "neg"), (1, "pos")]:` | Asocia la carpeta `neg` a la clase `0` y la carpeta `pos` a la clase `1`. |
| 12 | `for ruta in sorted(glob.glob(os.path.join(carpeta_imdb, particion, carpeta, "*.txt"))):` | Lista todos los `.txt` en orden alfabético determinista (`sorted`) para mantener reproducibilidad entre sistemas operativos. |
| 13 | `with open(ruta, encoding="utf8") as f:` | Abre cada reseña en UTF-8 para no fallar con tildes o caracteres especiales. |
| 14 | `textos.append(f.read())` | Lee el texto completo del archivo y lo guarda en `textos`. |
| 15 | `etiquetas.append(etiqueta)` | Guarda la etiqueta correspondiente (`0` o `1`). |
| 16 | `return textos, np.array(etiquetas)` | Devuelve la lista de strings y un arreglo NumPy de etiquetas. |
| 19 | `textos_train_imdb, etiquetas_train_imdb = leer_resenas("train")` | Carga las 25 000 reseñas de entrenamiento (12 500 negativas seguidas de 12 500 positivas). |
| 20 | `textos_prueba_imdb, etiquetas_prueba_imdb = leer_resenas("test")` | Carga las 25 000 reseñas oficiales de prueba. |
| 21 | `print("Entrenamiento:", len(textos_train_imdb), "\| prueba:", len(textos_prueba_imdb))` | Confirma 25 000 y 25 000 reseñas. |
| 22 | `print("Clases entrenamiento (0 = negativa, 1 = positiva):", np.bincount(etiquetas_train_imdb))` | Cuenta cuántos `0` y cuántos `1` hay en train (`[12500, 12500]` → balance perfecto). |
| 23 | `print("Clases prueba:", np.bincount(etiquetas_prueba_imdb))` | Confirma el balance perfecto en test (`[12500, 12500]`). |

### Conceptos y generalidades
- Como las clases están 50/50 exacto, la *accuracy* es una [[metricas-de-clasificacion|métrica]] justa (a diferencia de ICBHI, donde el desbalance la vuelve engañosa).
- **Ojo al orden de lectura:** las primeras 12 500 reseñas de `textos_train_imdb` son todas negativas (`0`) y las últimas 12 500 son todas positivas (`1`). Por eso al sacar validación luego (Celda #20) se hace muestreo estratificado y NO un simple corte al final.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si sacamos validación tomando las últimas 5 000 reseñas (`X_completo_imdb[-5000:]`)?** ¡Desastre! Como las reseñas están ordenadas (primero 12 500 `neg`, luego 12 500 `pos`), el conjunto de validación tendría **100 % reseñas positivas y 0 % negativas**!
- **¿Qué pasa si quitamos `sorted(...)` en `glob.glob`?** El orden de los archivos dependería del sistema de archivos (Linux vs. Windows), haciendo que la selección aleatoria de validación cambie entre computadoras aun con la misma semilla.

---

## Celda de código #17 — Inspección de dos reseñas de ejemplo (Celda 28 del notebook)

**¿Qué hace esta celda en cristiano?**
Imprime los primeros 600 caracteres de una reseña negativa (índice `0`) y una positiva (índice `12500`) para ver con nuestros propios ojos el texto crudo (incluyendo etiquetas HTML `<br />` y puntuación).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `for indice in [0, 12500]:` | Elige la primera reseña negativa (`0`) y la primera positiva (`12500`). |
| 2 | `print("Etiqueta:", "positiva" if etiquetas_train_imdb[indice] == 1 else "negativa")` | Traduce `0`/`1` a texto legible. |
| 3 | `print(textos_train_imdb[indice][:600])` | Muestra los primeros 600 caracteres de la reseña sin saturar la pantalla. |
| 4 | `print("-" * 100)` | Imprime una línea divisoria de 100 guiones entre ambas reseñas. |

### Conceptos y generalidades
- Inspeccionar ejemplos crudos es clave en NLP: aquí saltan a la vista las etiquetas `<br />`, mayúsculas mezcladas y signos de puntuación que guiarán la función de limpieza.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si ponemos `for indice in [0, 1]:`?** Veríamos dos reseñas negativas y ninguna positiva porque las positivas recién empiezan en el índice `12500`.

---

## Celda de código #18 — Limpieza, tokenización y distribución de longitudes de IMDB (Celda 29 del notebook)

**¿Qué hace esta celda en cristiano?**
Define `limpiar_y_tokenizar`, aplica la tokenización a las 50 000 reseñas, mide cuántas contienen etiquetas HTML `<br />`, calcula estadísticas de longitud en palabras (media, mediana, percentil 90, mínimo, máximo) y grafica la distribución global y por clase marcando el corte elegido de 250 palabras.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def limpiar_y_tokenizar(texto):` | Convierte un string crudo en una lista limpia de tokens (palabras). |
| 2 | `texto = texto.lower().replace("<br />", " ")` | Pasa todo a minúsculas (para que `"Great"` y `"great"` sean la misma palabra) y sustituye saltos HTML `<br />` por un espacio. |
| 3 | `return re.findall(r"[a-z0-9']+", texto)` | Extrae todas las secuencias de letras, dígitos y apóstrofos (conservando contracciones como `"don't"` y descartando puntuación). |
| 6 | `tokens_train_imdb = []` | Lista que guardará la lista de palabras de cada reseña de entrenamiento. |
| 7 | `for texto in textos_train_imdb:` | Recorre las 25 000 reseñas de entrenamiento. |
| 8 | `tokens_train_imdb.append(limpiar_y_tokenizar(texto))` | Tokeniza cada reseña y la añade. |
| 9 | `tokens_prueba_imdb = []` | Lista para las reseñas de prueba. |
| 10 | `for texto in textos_prueba_imdb:` | Recorre las 25 000 reseñas de prueba. |
| 11 | `tokens_prueba_imdb.append(limpiar_y_tokenizar(texto))` | Aplica exactamente la misma limpieza y [[tokenizacion]] a test. |
| 13 | `largos = []` | Lista para guardar el número de palabras de cada reseña de entrenamiento. |
| 14 | `for tokens in tokens_train_imdb:` | Recorre las reseñas tokenizadas de train. |
| 15 | `largos.append(len(tokens))` | Guarda su longitud en tokens. |
| 16 | `largos = np.array(largos)` | Convierte a arreglo NumPy para calcular media, mediana y percentiles fácilmente. |
| 18 | `con_html = 0` | Contador de reseñas que contienen el ruido `<br />`. |
| 19 | `for texto in textos_train_imdb:` | Recorre los textos crudos originales de entrenamiento. |
| 20 | `if "<br />" in texto:` | Comprueba si aparece la etiqueta HTML. |
| 21 | `con_html = con_html + 1` | Incrementa el contador (resultan casi el 59 % de las reseñas!). |
| 23 | `print("Palabras por reseña -> media:", round(largos.mean(), 1), "\| mediana:", np.median(largos),` | Imprime media (234) y mediana (174) de longitud. |
| 24 | `"\| percentil 90:", np.percentile(largos, 90), "\| máximo:", largos.max(), "\| mínimo:", largos.min())` | Muestra percentil 90 (458), máximo (2473) y mínimo (10), evidenciando [[asimetria]] fuerte a la derecha. |
| 25 | `print("Reseñas con etiquetas HTML <br />:", con_html, "(", round(con_html / len(textos_train_imdb) * 100, 1), "% )")` | Reporta el porcentaje exacto de reseñas con HTML (58.7 %). |
| 27 | `plt.figure(figsize=(12, 4))` | Crea figura ancha para dos histogramas lado a lado. |
| 28 | `plt.subplot(1, 2, 1)` | Selecciona el panel izquierdo. |
| 29 | `plt.hist(largos, bins=80, color=COLOR_AZUL)` | Histograma general de longitudes en palabras. |
| 30 | `plt.axvline(250, color=COLOR_NARANJA, linestyle="--", label="Longitud elegida (250)")` | Traza línea vertical naranja en 250 palabras para mostrar dónde cae el truncado/padding. |
| 31 | `plt.title("Longitud de las reseñas (palabras)")` | Título del panel izquierdo. |
| 32 | `plt.xlabel("Palabras")` | Etiqueta eje X. |
| 33 | `plt.legend()` | Muestra leyenda de la línea de 250. |
| 34 | `plt.subplot(1, 2, 2)` | Selecciona el panel derecho. |
| 35 | `plt.hist(largos[etiquetas_train_imdb == 0], bins=60, alpha=0.6, color=COLOR_NARANJA, label="Negativas", range=(0, 1000))` | Histograma de longitudes de reseñas negativas (recortado a 1000 para ver bien el grueso). |
| 36 | `plt.hist(largos[etiquetas_train_imdb == 1], bins=60, alpha=0.6, color=COLOR_AZUL, label="Positivas", range=(0, 1000))` | Superpone en semitransparente las reseñas positivas: ambas curvas se solapan casi igual (la longitud no delata la clase). |
| 37 | `plt.title("Longitud por clase")` | Título del panel derecho. |
| 38 | `plt.xlabel("Palabras")` | Etiqueta eje X. |
| 39 | `plt.legend()` | Leyenda Negativas vs. Positivas. |
| 40 | `plt.tight_layout()` | Ajusta espacios. |
| 41 | `plt.show()` | Renderiza los dos histogramas. |

### Conceptos y generalidades
- **Por qué `LARGO_SECUENCIA = 250`:** la mediana es 174 palabras y la media 234. Elegir 250 cubre por completo casi dos tercios de las reseñas sin obligar a la RNN a procesar 2 473 pasos llenos de ceros (lo que haría lentísimo el entrenamiento y agravaría el [[gradiente-desvaneciente]]).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos el apóstrofo `'` de la regex (`r"[a-z0-9]+"`)?** Contracciones como `"don't"` o `"didn't"` se partirían en `["don", "t"]` y `["didn", "t"]`, perdiendo claridad en negaciones críticas para análisis de sentimiento (`"not good"`, `"didn't like"`).
- **¿Qué pasa si no reemplazamos `"<br />"` por espacio antes de la regex?** El token `"br"` aparecería decenas de miles de veces como una de las palabras más frecuentes del vocabulario, ocupando pasos temporales sin aportar nada de sentimiento.

---

## Celda de código #19 — Frecuencias de vocabulario y palabras más polarizadas (Celda 30 del notebook)

**¿Qué hace esta celda en cristiano?**
Cuenta las frecuencias de todas las palabras **solo en entrenamiento**, identifica cuántas aparecen en reseñas positivas vs. negativas y lista las 15 palabras más polarizadas de cada sentimiento.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `conteo_palabras = Counter()` | Contador total de apariciones de cada palabra en todo `train` (servirá luego para elegir el top 20 000 del vocabulario). |
| 2 | `conteo_positivas = Counter()` | Cuenta en cuántas reseñas **positivas** aparece cada palabra (frecuencia de documento, no repeticiones dentro de una misma reseña). |
| 3 | `conteo_negativas = Counter()` | Cuenta en cuántas reseñas **negativas** aparece cada palabra. |
| 4 | `for posicion in range(len(tokens_train_imdb)):` | Recorre las 25 000 reseñas de entrenamiento. |
| 5 | `conteo_palabras.update(tokens_train_imdb[posicion])` | Suma todas las ocurrencias de cada palabra en la reseña. |
| 6 | `if etiquetas_train_imdb[posicion] == 1:` | Si la reseña es positiva... |
| 7 | `conteo_positivas.update(set(tokens_train_imdb[posicion]))` | ...suma `1` por cada palabra única presente (`set(...)` evita que una reseña que repita `"great"` 10 veces infle el conteo). |
| 8 | `else:` | Si la reseña es negativa... |
| 9 | `conteo_negativas.update(set(tokens_train_imdb[posicion]))` | ...suma `1` por cada palabra única presente en `conteo_negativas`. |
| 11 | `print("Palabras distintas en entrenamiento:", len(conteo_palabras))` | Muestra el tamaño total del vocabulario bruto (87 171 palabras distintas). |
| 12 | `print("Las 20 más frecuentes:", conteo_palabras.most_common(20))` | Imprime las 20 palabras más comunes (casi todas *stopwords*: `the`, `and`, `a`, `of`). |
| 14 | `# palabras más "polarizadas" (aparecen en muchas reseñas y casi siempre en una sola clase)` | Explica el objetivo del filtro de polaridad. |
| 15 | `polaridad = []` | Lista de tuplas `(proporción_positiva, palabra, total_reseñas)`. |
| 16 | `for palabra in conteo_palabras:` | Recorre cada palabra distinta del entrenamiento. |
| 17 | `total = conteo_positivas[palabra] + conteo_negativas[palabra]` | Número total de reseñas donde apareció la palabra. |
| 18 | `if total >= 200:` | Filtra palabras raras (aparecer 1 vez en 1 reseña positiva daría 100 % pero sería puro ruido). |
| 19 | `polaridad.append((conteo_positivas[palabra] / total, palabra, total))` | Calcula qué fracción de sus apariciones ocurrió en reseñas positivas (`0.0` = siempre negativa, `1.0` = siempre positiva). |
| 20 | `polaridad.sort()` | Ordena de menor a mayor proporción positiva (primero las más negativas, al final las más positivas). |
| 21 | `print("\nMás asociadas a reseñas NEGATIVAS:", [p[1] for p in polaridad[:15]])` | Muestra las 15 más negativas (`waste`, `worst`, `awful`, `pointless`, `unfunny`…). |
| 22 | `print("Más asociadas a reseñas POSITIVAS:", [p[1] for p in polaridad[-15:]])` | Muestra las 15 más positivas (`superb`, `wonderful`, `refreshing`, `masterpiece`…). |

### Conceptos y generalidades
- Construir `conteo_palabras` **exclusivamente sobre `tokens_train_imdb`** es fundamental: si contáramos palabras en test cometeríamos [[fuga-de-informacion]] al decidir el vocabulario.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos `if total >= 200:`?** Las listas de palabras más positivas y negativas se llenarían de erratas o apellidos raros que salieron solo 1 vez en todo el dataset (100 % positivos o 0 % positivos por pura casualidad).

---

## Celda de código #20 — Vocabulario, codificación, padding al inicio y split estratificado de IMDB (Celda 33 del notebook)

**¿Qué hace esta celda en cristiano?**
Construye el diccionario con las 19 998 palabras más frecuentes (reservando `0 = <PAD>` y `1 = <OOV>`), transforma cada reseña en una secuencia fija de 250 enteros (truncando por el inicio y rellenando con ceros al inicio), separa 5 000 reseñas estratificadas para validación y verifica cobertura y decodificación de ejemplo.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `TAMANO_VOCABULARIO = 20000` | Tamaño total de la tabla de [[embeddings\|Embedding]] (`0..19999`): 2 tokens especiales + 19 998 palabras reales. |
| 2 | `LARGO_SECUENCIA = 250` | Longitud fija de cada reseña en tokens (pasos temporales de la RNN). |
| 3 | `DIMENSION_EMBEDDING = 64` | Cada entero de palabra se mapeará a un vector denso aprendible de 64 números. |
| 5 | `palabra_a_numero = {}` | Diccionario `palabra -> índice entero`. |
| 6 | `posicion = 2` | Empieza a asignar desde `2`, porque `0` es relleno (`<PAD>`) y `1` es palabra desconocida (`<OOV>`). |
| 7 | `for palabra, cantidad in conteo_palabras.most_common(TAMANO_VOCABULARIO - 2):` | Toma solo las 19 998 palabras más frecuentes del entrenamiento. |
| 8 | `palabra_a_numero[palabra] = posicion` | Asigna su ID único entre `2` y `19999`. |
| 9 | `posicion = posicion + 1` | Avanza al siguiente ID. |
| 12 | `def codificar_y_rellenar(lista_tokens):` | Convierte una lista de reseñas tokenizadas en matriz 2D `(N, 250)` lista para la capa `Embedding`. |
| 13 | `matriz = np.zeros((len(lista_tokens), LARGO_SECUENCIA), dtype="int64")` | Crea matriz inicializada en **ceros** (`<PAD>`); `int64` es el tipo exigido por `nn.Embedding` en PyTorch (y válido en Keras). |
| 14 | `for fila in range(len(lista_tokens)):` | Recorre cada reseña. |
| 15 | `numeros = []` | Lista temporal de IDs de esa reseña. |
| 16 | `for palabra in lista_tokens[fila]:` | Recorre cada palabra de la reseña. |
| 17 | `numeros.append(palabra_a_numero.get(palabra, 1))` | Busca el ID de la palabra; si no está en el top 20 000, devuelve `1` (`<OOV>`). |
| 18 | `numeros = numeros[-LARGO_SECUENCIA:]` | **Truncado por el inicio:** si tiene >250 palabras, conserva las **últimas 250** (donde suele estar la conclusión/veredicto de la reseña). |
| 19 | `matriz[fila, LARGO_SECUENCIA - len(numeros):] = numeros` | **Pre-padding (relleno al inicio):** pega los tokens al **extremo derecho**, dejando los ceros `0` a la izquierda para que los últimos pasos leídos sean palabras reales. |
| 20 | `return matriz` | Devuelve la matriz `(N, 250)` de enteros. |
| 23 | `X_completo_imdb = codificar_y_rellenar(tokens_train_imdb)` | Codifica las 25 000 reseñas de entrenamiento. |
| 24 | `X_prueba_imdb = codificar_y_rellenar(tokens_prueba_imdb)` | Codifica las 25 000 reseñas de prueba usando **el mismo diccionario de train**. |
| 25 | `y_prueba_imdb = etiquetas_prueba_imdb` | Renombra las etiquetas de prueba para homogeneidad con Jena e ICBHI. |
| 27 | `generador_numpy = np.random.RandomState(SEMILLA)` | Crea generador NumPy reproducible para separar validación sin depender del estado global. |
| 28 | `indices_val = []` | Acumulará los 5 000 índices elegidos para validación. |
| 29 | `for clase in [0, 1]:` | Recorre ambas clases para que validación sea **exactamente estratificada** (2 500 neg + 2 500 pos). |
| 30 | `posiciones = np.where(etiquetas_train_imdb == clase)[0]` | Obtiene todos los índices de esa clase. |
| 31 | `indices_val.extend(generador_numpy.choice(posiciones, 2500, replace=False))` | Elige 2 500 al azar sin repetición (`replace=False`). |
| 32 | `es_val = np.zeros(len(etiquetas_train_imdb), dtype=bool)` | Crea máscara booleana de tamaño 25 000 toda en `False`. |
| 33 | `es_val[indices_val] = True` | Marca en `True` las 5 000 posiciones de validación. |
| 34 | `X_train_imdb, y_train_imdb = X_completo_imdb[~es_val], etiquetas_train_imdb[~es_val]` | Asigna las 20 000 restantes (`~es_val`) a entrenamiento (10 000 neg + 10 000 pos). |
| 35 | `X_val_imdb, y_val_imdb = X_completo_imdb[es_val], etiquetas_train_imdb[es_val]` | Asigna las 5 000 marcadas a [[conjunto-de-validacion\|validación]]. |
| 37 | `desconocidas = 0` | Contador de palabras que cayeron en `<OOV>` en entrenamiento. |
| 38 | `total_palabras = 0` | Contador total de tokens en entrenamiento. |
| 39 | `for tokens in tokens_train_imdb:` | Recorre todas las reseñas de entrenamiento. |
| 40 | `for palabra in tokens:` | Recorre cada token. |
| 41 | `total_palabras = total_palabras + 1` | Suma al total de tokens. |
| 42 | `if palabra not in palabra_a_numero:` | Si la palabra quedó fuera del top 20 000... |
| 43 | `desconocidas = desconocidas + 1` | ...incrementa desconocidas. |
| 44 | `print("Cobertura del vocabulario (entrenamiento):", round(100 - desconocidas / total_palabras * 100, 2), "% de las palabras")` | Verifica cuánta proporción del texto real cubrimos con 20 000 palabras (más del 96 %!). |
| 45 | `print("Reseñas truncadas (más de", LARGO_SECUENCIA, "palabras):", round((largos > LARGO_SECUENCIA).mean() * 100, 1), "%")` | Informa qué porcentaje de reseñas excedían 250 palabras y fueron recortadas. |
| 46 | `print("Entrenamiento:", X_train_imdb.shape, "\| validación:", X_val_imdb.shape, "\| prueba:", X_prueba_imdb.shape)` | Confirma formas `(20000, 250)`, `(5000, 250)` y `(25000, 250)`. |
| 48 | `numero_a_palabra = {0: "<PAD>", 1: "<OOV>"}` | Crea el diccionario inverso para inspeccionar una secuencia codificada. |
| 49 | `for palabra in palabra_a_numero:` | Recorre el diccionario original. |
| 50 | `numero_a_palabra[palabra_a_numero[palabra]] = palabra` | Rellena `ID -> palabra`. |
| 51 | `print("\nEjemplo codificado (últimos 20 números):", X_train_imdb[0][-20:])` | Muestra los últimos 20 IDs de la primera reseña de entrenamiento. |
| 52 | `ultimas = []` | Lista para reconstruir el texto legible. |
| 53 | `for numero in X_train_imdb[0][-20:]:` | Traduce cada uno de esos 20 números de vuelta a palabra. |
| 54 | `ultimas.append(numero_a_palabra[numero])` | Añade la palabra decodificada. |
| 55 | `print("Decodificado:", " ".join(ultimas))` | Imprime el final de la reseña decodificado como verificación visual de que la codificación no está rota. |

### Conceptos y generalidades
- **[[padding-de-secuencias|Pre-padding vs. Post-padding]]:** como nuestra red solo usa el estado del **último paso** (`salidas_por_paso[:, -1, :]`) y no activamos enmascaramiento, el relleno **debe ir al inicio** (pre-padding). Así los ceros pasan primero y se disuelven, mientras la red termina leyendo las últimas palabras reales de la reseña justo antes de clasificar.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si rellenamos con ceros AL FINAL (*post-padding*: `matriz[fila, :len(numeros)] = numeros`) sin `mask_zero=True`?** En una reseña corta de 40 palabras, la RNN leería las 40 palabras y luego **210 pasos seguidos de ceros** (`<PAD>`). Al llegar al paso 250, especialmente la `SimpleRNN` habría olvidado por completo la reseña y su estado final sería prácticamente el vector del cero! La accuracy caería drásticamente.
- **¿Qué pasa si usamos `dtype="float32"` en vez de `dtype="int64"` para `matriz`?** PyTorch (`nn.Embedding`) lanzaría `RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int; but got FloatTensor` porque los embeddings indexan filas de una tabla y solo aceptan enteros.
- **¿Qué pasa si ponemos `TAMANO_VOCABULARIO = 87000` (todas las palabras)?** La capa `Embedding` pasaría de $20\,000 \times 64 = 1.28\text{ M}$ parámetros a $87\,000 \times 64 \approx 5.57\text{ M}$ parámetros, casi todos de palabras que salen 1 o 2 veces: la red memorizaría train ([[sobreajuste]] severo) sin mejorar nada en test.

---

## Celda de código #21 — Entrenamiento de los 6 modelos de IMDB (Celda 35 del notebook)

**¿Qué hace esta celda en cristiano?**
Entrena los 3 modelos recurrentes (`RNN`, `LSTM`, `GRU`) en Keras y en PyTorch sobre IMDB (clasificación binaria), con capa `Embedding(20000, 64)`, tope de 10 épocas y early stopping, guardando los historiales en CSV.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `EPOCAS_IMDB = 10` | Límite de 10 épocas: con >1.3 M de parámetros (casi todos en `Embedding`), IMDB empieza a sobreajustar en apenas 3–5 épocas. |
| 2 | `historiales_imdb = {}` | Diccionario de curvas de entrenamiento/validación de IMDB. |
| 3 | `modelos_imdb = {}` | Diccionario de los 6 modelos entrenados de IMDB. |
| 4 | `tiempos_imdb = {}` | Diccionario de tiempos de entrenamiento de IMDB. |
| 6 | `for tipo in TIPOS_RNN:` | Itera sobre `"RNN"`, `"LSTM"` y `"GRU"`. |
| 7 | `keras.utils.set_random_seed(SEMILLA)` | Resetea semillas antes del modelo Keras. |
| 8 | `modelo = crear_modelo_keras(tipo, (LARGO_SECUENCIA,), 1, "sigmoid", TAMANO_VOCABULARIO, DIMENSION_EMBEDDING)` | Crea modelo Keras: entrada 1D de `(250,)` enteros → `Embedding(20000, 64)` → capa recurrente(64) → `Dropout(0.3)` → `Dense(1, "sigmoid")`. |
| 9 | `historial, tiempo = entrenar_keras(modelo, "binaria", X_train_imdb, y_train_imdb, X_val_imdb, y_val_imdb, EPOCAS_IMDB)` | Entrena con `binary_crossentropy`, Adam + `clipnorm=1.0` y early stopping. |
| 10 | `historiales_imdb[(tipo, "Keras")] = historial` | Guarda historial Keras. |
| 11 | `modelos_imdb[(tipo, "Keras")] = modelo` | Guarda modelo Keras. |
| 12 | `tiempos_imdb[(tipo, "Keras")] = tiempo` | Guarda tiempo Keras. |
| 13 | `print("Keras  ", tipo, "\| épocas:", len(historial["loss"]), "\| mejor val_accuracy:", round(max(historial["val_accuracy"]), 4),` | Muestra épocas ejecutadas y mejor exactitud en validación. |
| 14 | `"\| parámetros:", modelo.count_params(), "\| tiempo:", round(tiempo, 1), "s")` | Muestra número de parámetros (~1.3 M) y segundos. |
| 16 | `torch.manual_seed(SEMILLA)` | Resetea semilla antes del modelo PyTorch. |
| 17 | `modelo = RedRecurrente(tipo, None, 1, TAMANO_VOCABULARIO, DIMENSION_EMBEDDING)` | Crea modelo PyTorch: `entradas=None` porque dentro de `__init__` se sobreescribe automáticamente a `DIMENSION_EMBEDDING=64`. |
| 18 | `historial, tiempo = entrenar_pytorch(modelo, "binaria", X_train_imdb, y_train_imdb, X_val_imdb, y_val_imdb, EPOCAS_IMDB)` | Entrena con `BCEWithLogitsLoss`, Adam, `clip_grad_norm_(1.0)` y early stopping. |
| 19 | `historiales_imdb[(tipo, "PyTorch")] = historial` | Guarda historial PyTorch. |
| 20 | `modelos_imdb[(tipo, "PyTorch")] = modelo` | Guarda modelo PyTorch. |
| 21 | `tiempos_imdb[(tipo, "PyTorch")] = tiempo` | Guarda tiempo PyTorch. |
| 22 | `print("PyTorch", tipo, "\| épocas:", len(historial["loss"]), "\| mejor val_accuracy:", round(max(historial["val_accuracy"]), 4),` | Muestra épocas y mejor `val_accuracy` de PyTorch. |
| 23 | `"\| parámetros:", contar_parametros(modelo), "\| tiempo:", round(tiempo, 1), "s")` | Muestra conteo de parámetros y tiempo PyTorch. |
| 25 | `guardar_historiales(historiales_imdb, "imdb")` | Guarda los 6 historiales CSV de IMDB en `DIR_SALIDAS`. |

### Conceptos y generalidades
- **Dónde están casi todos los parámetros en IMDB:** $20\,000 \times 64 = 1\,280\,000$ parámetros pertenecen **solo a la capa `Embedding`** (>97 % del total); la capa recurrente aporta apenas entre 8 000 (RNN) y 33 000 (LSTM). Por eso el [[sobreajuste]] es tan rápido y el `Dropout` + `EarlyStopping` son esenciales.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si usamos `SimpleRNN` en IMDB (250 pasos) comparado con `LSTM` y `GRU`?** Como 250 palabras es una secuencia muy larga, la `SimpleRNN` sufre [[gradiente-desvaneciente]] y le cuesta conectar pistas del principio con el final: queda en ~0.80–0.83 de accuracy, mientras `LSTM` y `GRU` suben claramente a ~0.856–0.858.
- **¿Qué pasa si en Keras pasamos `forma_entrada = (LARGO_SECUENCIA, 1)` en vez de `(LARGO_SECUENCIA,)`?** `layers.Embedding` devolvería un tensor **4D** `(lote, 250, 1, 64)` y la capa `SimpleRNN/LSTM/GRU` fallaría inmediatamente porque exige entrada **3D** `(lote, pasos, dimensiones)`.

---

## Celda de código #22 — Curvas de aprendizaje de IMDB (Celda 37 del notebook)

**¿Qué hace esta celda en cristiano?**
Grafica las curvas de pérdida y exactitud (*accuracy*) de entrenamiento y validación de los 6 modelos de IMDB.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `graficar_curvas(historiales_imdb, "accuracy", "IMDB")` | Dibuja las 4 subgráficas de [[curvas-de-aprendizaje]] para IMDB (se ve clarísimo cómo `loss` de train cae en picada mientras `val_loss` rebota por sobreajuste del `Embedding`). |

### Conceptos y generalidades
- En texto con embeddings entrenados desde cero, el patrón clásico de [[sobreajuste]] aparece en las épocas 2–4: `train_accuracy` roza el 95 % mientras `val_accuracy` se estanca en ~86 %.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si NO tuviéramos `EarlyStopping(restore_best_weights=True)` y entrenáramos las 10 épocas completas en IMDB?** Al final de la época 10 la red estaría memorizando frases de train y su `val_loss` sería mucho peor (predicciones sobreconfiadas equivocadas), reduciendo la calidad en prueba.

---

## Celda de código #23 — Evaluación en prueba y tabla resumen de IMDB (Celda 38 del notebook)

**¿Qué hace esta celda en cristiano?**
Obtiene las probabilidades de reseña positiva de los 6 modelos sobre las 25 000 reseñas de prueba, aplica el umbral `0.5`, calcula `accuracy` y `F1`, guarda todo en `resultados_globales` y muestra la tabla comparativa de IMDB.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `probabilidades_imdb = {}` | Guarda las probabilidades continuas `[0, 1]` de cada modelo en test para matrices de confusión y análisis de errores. |
| 2 | `for tipo in TIPOS_RNN:` | Recorre RNN, LSTM y GRU. |
| 3 | `for framework in ["Keras", "PyTorch"]:` | Recorre Keras y PyTorch. |
| 4 | `modelo = modelos_imdb[(tipo, framework)]` | Recupera el modelo entrenado. |
| 5 | `if framework == "Keras":` | Rama Keras. |
| 6 | `probabilidad = modelo.predict(X_prueba_imdb, batch_size=1000, verbose=0)[:, 0]` | Keras ya aplicó `sigmoid` en su última `Dense(1)`; `[:, 0]` deja vector 1D de 25 000 probabilidades. |
| 7 | `parametros = modelo.count_params()` | Cuenta parámetros Keras. |
| 8 | `else:` | Rama PyTorch. |
| 9 | `probabilidad = predecir_pytorch(modelo, X_prueba_imdb, "binaria")` | Aplica `torch.sigmoid` a los logits en lotes de 1000 y devuelve vector 1D NumPy. |
| 10 | `parametros = contar_parametros(modelo)` | Cuenta parámetros PyTorch. |
| 11 | `probabilidades_imdb[(tipo, framework)] = probabilidad` | Almacena el vector de probabilidades. |
| 12 | `prediccion = (probabilidad > 0.5).astype(int)` | Convierte probabilidades en clases binarias: `> 0.5` → `1` (positiva), `<= 0.5` → `0` (negativa). |
| 13 | `resultados_globales.append({` | Agrega la fila a la tabla global. |
| 14 | `"dataset": "IMDB", "modelo": tipo, "framework": framework, "parámetros": parametros,` | Metadatos y tamaño del modelo. |
| 15 | `"épocas": len(historiales_imdb[(tipo, framework)]["loss"]),` | Épocas efectivas antes de parar. |
| 16 | `"tiempo (s)": round(tiempos_imdb[(tipo, framework)], 1),` | Duración del entrenamiento en segundos. |
| 17 | `"métrica principal": "accuracy", "valor": round(accuracy_score(y_prueba_imdb, prediccion), 4),` | Calcula la exactitud global (métrica principal al estar balanceado 50/50). |
| 18 | `"métrica secundaria": "F1", "valor 2": round(f1_score(y_prueba_imdb, prediccion), 4),` | Calcula el F1-score de la clase positiva ([[metricas-de-clasificacion]]). |
| 19 | `})` | Cierra la fila añadida. |
| 21 | `tabla_imdb = pd.DataFrame([fila for fila in resultados_globales if fila["dataset"] == "IMDB"])` | Construye la tabla resumen filtrando IMDB. |
| 22 | `tabla_imdb` | Muestra la tabla final de IMDB (LSTM ~0.858 / GRU ~0.857 frente a RNN simple ~0.80–0.83). |

### Conceptos y generalidades
- Aquí se comprueba empíricamente la ventaja teórica de las compuertas de [[lstm|LSTM]] y [[gru|GRU]] sobre la [[red-neuronal-recurrente|RNN simple]] en secuencias largas (250 pasos).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si cambiamos el umbral `0.5` a `0.8`?** El modelo solo marcaría "positiva" cuando estuviera muy seguro: subiría la *precision* de positivas, pero bajaría mucho el *recall* (clasificaría muchas reseñas positivas moderadas como negativas) y empeoraría la *accuracy* global en un dataset balanceado.

---

## Celda de código #24 — Matrices de confusión y reporte de clasificación de IMDB (Celda 39 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja lado a lado las matrices de confusión de RNN, LSTM y GRU (Keras) en prueba, elige automáticamente el mejor modelo Keras de IMDB por accuracy e imprime su `classification_report` detallado.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(1, 3, figsize=(15, 4.5))` | Crea 3 paneles horizontales, uno para cada tipo de red recurrente. |
| 2 | `for posicion in range(3):` | Recorre las 3 columnas (`0`, `1`, `2`). |
| 3 | `tipo = TIPOS_RNN[posicion]` | Obtiene `"RNN"`, `"LSTM"` o `"GRU"`. |
| 4 | `ConfusionMatrixDisplay.from_predictions(y_prueba_imdb, (probabilidades_imdb[(tipo, "Keras")] > 0.5).astype(int),` | Calcula y dibuja la [[matriz-de-confusion]] comparando etiquetas reales vs. predichas. |
| 5 | `labels=[0, 1], display_labels=["Negativa", "Positiva"], cmap="Blues",` | Fija el orden de clases y sus nombres legibles con escala azul. |
| 6 | `ax=ejes[posicion], colorbar=False, values_format="d")` | Dibuja en el eje correspondiente, oculta barra de color y usa formato entero (`"d"`) para evitar notación científica como `1.1e+04`. |
| 7 | `ejes[posicion].set_title(tipo + " (Keras) — prueba")` | Título de cada matriz. |
| 8 | `plt.tight_layout()` | Ajusta márgenes. |
| 9 | `plt.show()` | Muestra las 3 matrices de confusión. |
| 11 | `mejor_tipo_imdb = TIPOS_RNN[0]` | Inicializa el ganador asumiendo `"RNN"`. |
| 12 | `for tipo in TIPOS_RNN:` | Busca cuál de los tres obtuvo la mayor accuracy en prueba. |
| 13 | `if accuracy_score(y_prueba_imdb, probabilidades_imdb[(tipo, "Keras")] > 0.5) > accuracy_score(y_prueba_imdb, probabilidades_imdb[(mejor_tipo_imdb, "Keras")] > 0.5):` | Compara accuracy actual vs. el mejor guardado. |
| 14 | `mejor_tipo_imdb = tipo` | Actualiza `mejor_tipo_imdb` (resulta `"LSTM"`). |
| 15 | `print("Mejor modelo Keras en IMDB:", mejor_tipo_imdb)` | Imprime el modelo ganador. |
| 16 | `print(classification_report(y_prueba_imdb, (probabilidades_imdb[(mejor_tipo_imdb, "Keras")] > 0.5).astype(int),` | Imprime precision, recall y F1 desglosados para Negativa y Positiva. |
| 17 | `target_names=["Negativa", "Positiva"], digits=3))` | Usa nombres legibles y 3 decimales de precisión. |

### Conceptos y generalidades
- Permite comprobar si el modelo tiene sesgo hacia falsos positivos o falsos negativos (p. ej. si tiende a predecir más positivas que negativas).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos `values_format="d"` en `ConfusionMatrixDisplay`?** Con 10 000+ ejemplos por celda, scikit-learn formatea los números en notación científica (`1.1e+04`), perdiendo los dígitos exactos.

---

## Celda de código #25 — Análisis de errores seguros y exactitud por longitud de reseña (Celda 40 del notebook)

**¿Qué hace esta celda en cristiano?**
Inspecciona los 4 errores en los que el mejor modelo de IMDB estuvo **más seguro y aun así falló** (para detectar sarcasmo, ironía o reseñas ambiguas) y mide la exactitud de RNN, LSTM y GRU según tramos de longitud de la reseña (para ver el impacto del truncado a 250 palabras y de la memoria larga).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# errores más "seguros" del mejor modelo (Keras)` | Comentario del primer análisis cualitativo. |
| 2 | `probabilidad = probabilidades_imdb[(mejor_tipo_imdb, "Keras")]` | Recupera las probabilidades del modelo ganador (`LSTM`). |
| 3 | `errores = np.where((probabilidad > 0.5).astype(int) != y_prueba_imdb)[0]` | Obtiene los índices de todas las reseñas de prueba donde la predicción fue incorrecta. |
| 4 | `seguridad = np.abs(probabilidad[errores] - 0.5)` | Mide la confianza errónea: cuanto más cerca de `0.0` o `1.0` (distancia máxima `0.5` al umbral), más convencido estaba al fallar. |
| 5 | `orden = errores[np.argsort(-seguridad)]` | Ordena los índices de error de mayor a menor confianza (el signo `-` invierte `argsort` a orden descendente). |
| 6 | `for indice in orden[:4]:` | Recorre los 4 fallos más estrepitosos. |
| 7 | `print("Real:", "positiva" if y_prueba_imdb[indice] == 1 else "negativa",` | Imprime la etiqueta verdadera. |
| 8 | `"\| P(positiva) =", round(float(probabilidad[indice]), 3))` | Muestra qué probabilidad dio el modelo (p. ej. `0.99` cuando era negativa!). |
| 9 | `print(textos_prueba_imdb[indice][:500].replace("<br />", " "))` | Imprime los primeros 500 caracteres limpios para leer por qué se confundió (sarcasmo, elogio seguido de crítica, etc.). |
| 10 | `print("-" * 100)` | Línea separadora. |
| 12 | `# exactitud según la longitud de la reseña` | Comentario del segundo análisis cuantitativo. |
| 13 | `largos_prueba = []` | Lista de longitudes (en tokens originales, antes de truncar) de cada reseña de prueba. |
| 14 | `for tokens in tokens_prueba_imdb:` | Recorre las 25 000 reseñas tokenizadas de test. |
| 15 | `largos_prueba.append(len(tokens))` | Guarda su longitud real. |
| 16 | `largos_prueba = np.array(largos_prueba)` | Convierte a arreglo NumPy para filtrar por rangos. |
| 17 | `grupos = [(0, 100), (100, 250), (250, 500), (500, 3000)]` | Define 4 cubetas de longitud: cortas, medianas (sin truncar), largas y muy largas (truncadas a 250). |
| 18 | `print("\nExactitud por longitud de la reseña (palabras):")` | Encabezado de la tabla impresa. |
| 19 | `for minimo, maximo in grupos:` | Recorre cada rango de longitud. |
| 20 | `mascara = (largos_prueba >= minimo) & (largos_prueba < maximo)` | Selecciona solo las reseñas cuya longitud cae en `[minimo, maximo)`. |
| 21 | `fila = str(minimo) + "-" + str(maximo) + ": "` | Empieza a construir el texto de la fila. |
| 22 | `for tipo in TIPOS_RNN:` | Calcula la exactitud en ese rango para RNN, LSTM y GRU. |
| 23 | `acierto = ((probabilidades_imdb[(tipo, "Keras")][mascara] > 0.5).astype(int) == y_prueba_imdb[mascara]).mean()` | Proporción de aciertos dentro de ese subconjunto de reseñas. |
| 24 | `fila = fila + tipo + " " + str(round(acierto, 3)) + "  "` | Concatena el resultado de esa arquitectura a la línea. |
| 25 | `print(fila, "(", mascara.sum(), "reseñas )")` | Imprime la línea con el conteo de reseñas de ese grupo (permite comprobar si RNN simple cae más que LSTM/GRU en reseñas largas). |

### Conceptos y generalidades
- El análisis de errores "más seguros" y por subgrupos es lo que separa un buen trabajo de ingeniería de un simple `accuracy = 0.858`: muestra **dónde** y **por qué** falla la arquitectura.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si en la línea 5 quitamos el signo menos (`np.argsort(seguridad)`)?** Mostraría los 4 errores **menos seguros** (probabilidad `0.501` o `0.499`, casos dudosos en la frontera), en vez de los fallos graves donde el modelo estaba casi 100 % convencido y se equivocó.

---

# Parte C — Sonido: Respiratory Sound Database (ICBHI 2017)

## Celda de código #26 — Descarga de ICBHI desde Kaggle y lectura de diagnósticos (Celda 43 del notebook)

**¿Qué hace esta celda en cristiano?**
Descarga la base de sonidos respiratorios ICBHI 2017 usando `kagglehub`, recolecta las 920 rutas `.wav` sin duplicados (el paquete de Kaggle repite carpetas anidadas) y carga la tabla `patient_diagnosis.csv` con el diagnóstico médico de los 126 pacientes.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `carpeta_icbhi = kagglehub.dataset_download("vbookshelf/respiratory-sound-database")` | Descarga (o reutiliza en caché) el dataset ICBHI de Kaggle usando las credenciales configuradas en Celda #1. |
| 2 | `rutas_wav = []` | Lista limpia con las rutas únicas de los 920 archivos de audio `.wav`. |
| 3 | `nombres_vistos = set()` | Conjunto para recordar qué nombres de archivo ya agregamos y filtrar copias duplicadas en subcarpetas del zip. |
| 4 | `for ruta in sorted(glob.glob(os.path.join(carpeta_icbhi, "**", "*.wav"), recursive=True)):` | Busca recursivamente todos los `.wav` en orden alfabético determinista. |
| 5 | `if os.path.basename(ruta) not in nombres_vistos:` | Si el nombre base del archivo (ej. `101_1b1_Al_sc_Meditron.wav`) aún no se vio... |
| 6 | `nombres_vistos.add(os.path.basename(ruta))` | ...lo registra como visto... |
| 7 | `rutas_wav.append(ruta)` | ...y agrega su ruta completa a `rutas_wav`. |
| 8 | `ruta_diagnosticos = glob.glob(os.path.join(carpeta_icbhi, "**", "patient_diagnosis.csv"), recursive=True)[0]` | Localiza el archivo CSV de diagnósticos dentro del árbol descomprimido y toma la primera coincidencia. |
| 9 | `print("Grabaciones .wav:", len(rutas_wav))` | Confirma que hay exactamente 920 grabaciones únicas. |
| 10 | `print("Ejemplo de nombre:", os.path.basename(rutas_wav[0]))` | Muestra el formato codificado del nombre (`paciente_registro_zona_modo_equipo.wav`). |
| 12 | `diagnosticos = pd.read_csv(ruta_diagnosticos, header=None, names=["paciente", "diagnostico"])` | Lee el CSV (que no trae fila de encabezados, por eso `header=None`) y nombra sus dos columnas. |
| 13 | `print("Pacientes:", len(diagnosticos))` | Confirma que son 126 pacientes distintos. |
| 14 | `print(diagnosticos["diagnostico"].value_counts())` | Muestra cuántos pacientes tienen cada enfermedad (destaca COPD / EPOC con 64 pacientes y Healthy con 26). |

### Conceptos y generalidades
- **Deduplicación con `nombres_vistos`:** en Kaggle, `vbookshelf/respiratory-sound-database` incluye dos copias de los mismos `.wav` en subcarpetas internas; sin ese `set()`, duplicaríamos el dataset entero y provocaríamos [[fuga-de-informacion]] masiva (el mismo audio en train y test!).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos el filtro `if os.path.basename(ruta) not in nombres_vistos:`?** Cargaríamos 1 840 archivos (el doble, todos repetidos!). Los ciclos se duplicarían y el tiempo de extracción de MFCC se duplicaría en vano.
- **¿Qué pasa si quitamos `header=None` al leer `patient_diagnosis.csv`?** Pandas usaría la fila del primer paciente (`101,URTI`) como nombres de las columnas, perdiendo al paciente 101 y haciendo fallar el `merge` posterior.

---

## Celda de código #27 — Lectura de anotaciones de los 6 898 ciclos y metadatos de audio (Celda 44 del notebook)

**¿Qué hace esta celda en cristiano?**
Recorre las 920 grabaciones, lee sus metadatos (frecuencia de muestreo y duración sin cargar toda la onda) y su archivo `.txt` pareado con los tiempos de cada ciclo respiratorio, codifica la combinación de crepitación/sibilancia en 4 clases (`0..3`), une con `diagnosticos` y muestra desbalance de clases, frecuencias heterogéneas y estadísticas de duración.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `NOMBRES_CLASES_ICBHI = ["Normal", "Crepitación", "Sibilancia", "Ambas"]` | Mapeo legible para los códigos de clase `0, 1, 2, 3`. |
| 3 | `filas_ciclos = []` | Lista de diccionarios (una fila por cada ciclo respiratorio anotado). |
| 4 | `frecuencias = []` | Lista para registrar la frecuencia de muestreo (Hz) de cada grabación. |
| 5 | `duraciones_grabacion = []` | Lista de duraciones totales (en segundos) de cada `.wav`. |
| 6 | `for ruta in rutas_wav:` | Recorre los 920 archivos de audio. |
| 7 | `nombre = os.path.basename(ruta)[:-4]` | Obtiene el nombre del archivo quitando los últimos 4 caracteres (`".wav"`). |
| 8 | `partes = nombre.split("_")` | Separa los 5 campos del nombre: `[paciente, registro, zona_pecho, modo, estetoscopio]`. |
| 9 | `informacion = soundfile.info(ruta)` | Lee solo la cabecera del `.wav` (instantáneo, sin decodificar millones de muestras). |
| 10 | `frecuencias.append(informacion.samplerate)` | Guarda la tasa de muestreo original (4 000, 10 000 o 44 100 Hz según el estetoscopio). |
| 11 | `duraciones_grabacion.append(informacion.duration)` | Guarda cuántos segundos dura esa grabación. |
| 12 | `anotaciones = np.loadtxt(ruta[:-4] + ".txt", ndmin=2)` | Lee el `.txt` homónimo (4 columnas: inicio, fin, crepitación 0/1, sibilancia 0/1); `ndmin=2` garantiza tabla 2D incluso si un archivo solo tuviera 1 ciclo. |
| 13 | `for inicio, fin, crepitacion, sibilancia in anotaciones:` | Recorre cada ciclo respiratorio anotado en esa grabación. |
| 14 | `filas_ciclos.append({` | Crea el registro del ciclo. |
| 15 | `"archivo": ruta, "paciente": int(partes[0]), "zona": partes[2], "equipo": partes[4],` | Guarda ruta del audio, ID entero del paciente (clave para [[division-por-grupos]]), zona pulmonar y estetoscopio. |
| 16 | `"inicio": inicio, "fin": fin, "duracion": fin - inicio,` | Guarda marca de inicio, fin y duración en segundos del ciclo. |
| 17 | `"clase": int(crepitacion) + 2 * int(sibilancia),` | Codificación binaria limpia a 4 clases: `0+0=0` (Normal), `1+0=1` (Crepitación), `0+2=2` (Sibilancia), `1+2=3` (Ambas). |
| 18 | `})` | Cierra el diccionario del ciclo. |
| 19 | `ciclos = pd.DataFrame(filas_ciclos)` | Convierte los 6 898 ciclos en un `DataFrame`. |
| 20 | `ciclos = ciclos.merge(diagnosticos, on="paciente")` | Añade la columna `diagnostico` a cada ciclo cruzando por el ID de `paciente`. |
| 22 | `print("Ciclos respiratorios anotados:", len(ciclos))` | Imprime el total de ejemplos (`6898`). |
| 23 | `print("\nCiclos por clase:")` | Encabezado de distribución de clases. |
| 24 | `conteo_clases_icbhi = ciclos["clase"].value_counts().sort_index()` | Cuenta ciclos por clase ordenados `0, 1, 2, 3`. |
| 25 | `for clase in range(4):` | Recorre las 4 clases. |
| 26 | `print(" ", NOMBRES_CLASES_ICBHI[clase], ":", conteo_clases_icbhi[clase],` | Imprime nombre y conteo absoluto de la clase. |
| 27 | `"(", round(conteo_clases_icbhi[clase] / len(ciclos) * 100, 1), "% )")` | Imprime porcentaje: delata [[desbalance-de-clases]] fuerte (52.8 % Normal vs. 7.3 % Ambas). |
| 28 | `print("\nFrecuencias de muestreo:", Counter(frecuencias))` | Muestra la mezcla de frecuencias originales (4 kHz, 10 kHz, 44.1 kHz) → justifica remuestrear todo a 4 000 Hz. |
| 29 | `print("Equipos:", ciclos["equipo"].value_counts().to_dict())` | Muestra la heterogeneidad de estetoscopios (AKGC417L domina con 63 %). |
| 30 | `print("Duración de grabaciones (s): mínima", round(min(duraciones_grabacion), 1), "\| máxima", round(max(duraciones_grabacion), 1))` | Muestra rango de duración de los `.wav` (7.9 s a 86 s). |
| 31 | `print("Duración de ciclos (s):")` | Encabezado de estadísticas de duración por ciclo. |
| 32 | `print(ciclos["duracion"].describe().round(2))` | Muestra mediana (2.5 s) y cuartil 75 % (3.4 s) → justifica elegir una ventana fija de `5.0 s`. |

### Conceptos y generalidades
- **Truco `int(crepitacion) + 2 * int(sibilancia)`:** convierte dos bits independientes `(crepitación, sibilancia)` en un único entero `0..3` para plantear una [[clasificacion]] multiclase limpia.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos `ndmin=2` de `np.loadtxt`?** Si un archivo `.txt` solo tiene una fila de anotación, `np.loadtxt` devolvería un arreglo 1D de 4 números en vez de 2D `(1, 4)`, y el bucle `for inicio, fin, crepitacion, sibilancia in anotaciones:` fallaría con `TypeError: cannot unpack non-iterable numpy.float64 object`.

---

## Celda de código #28 — Gráficas exploratorias de ICBHI: clases, duraciones y diagnósticos (Celda 45 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja 3 gráficas exploratorias lado a lado: barras del desbalance de las 4 clases, histograma de duración de ciclos con la línea de corte en 5 s, y barras apiladas cruzando diagnóstico del paciente vs. clase del ciclo (demostrando que los pacientes con EPOC concentran el 83.3 % de los ciclos).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(1, 3, figsize=(16, 4))` | Crea figura horizontal con 3 paneles. |
| 2 | `ejes[0].bar(NOMBRES_CLASES_ICBHI, conteo_clases_icbhi.values, color=COLOR_AZUL)` | Gráfica de barras del conteo por clase (evidencia visual del [[desbalance-de-clases]]). |
| 3 | `ejes[0].set_title("Ciclos por clase")` | Título del primer panel. |
| 4 | `ejes[1].hist(ciclos["duracion"], bins=60, color=COLOR_NARANJA)` | Histograma de duración de cada ciclo respiratorio en segundos. |
| 5 | `ejes[1].axvline(5, color="black", linestyle="--", label="Duración fija elegida (5 s)")` | Marca con línea vertical el corte de 5 s (cubre casi toda la campana sin arrastrar la cola extrema de 16 s). |
| 6 | `ejes[1].set_title("Duración de los ciclos (s)")` | Título del segundo panel. |
| 7 | `ejes[1].legend()` | Leyenda de la línea de 5 s. |
| 8 | `tabla_cruzada = pd.crosstab(ciclos["diagnostico"], ciclos["clase"])` | Tabla de contingencia: filas = enfermedad del paciente, columnas = clase `0..3` del ciclo. |
| 9 | `tabla_cruzada.columns = NOMBRES_CLASES_ICBHI` | Reemplaza `0, 1, 2, 3` por los nombres legibles en las columnas. |
| 10 | `tabla_cruzada.plot(kind="bar", stacked=True, ax=ejes[2])` | Grafica barras apiladas por diagnóstico directamente sobre el tercer panel (`ax=ejes[2]`). |
| 11 | `ejes[2].set_title("Clase de los ciclos según el diagnóstico del paciente")` | Título del tercer panel. |
| 12 | `plt.tight_layout()` | Ajusta márgenes para que quepan las etiquetas de diagnósticos. |
| 13 | `plt.show()` | Renderiza las 3 gráficas. |
| 14 | `print(tabla_cruzada)` | Imprime la tabla numérica exacta (confirma que casi todas las anomalías vienen de COPD). |
| 15 | `print("\nPorcentaje de ciclos de pacientes con EPOC (COPD):",` | Encabezado del dato clave. |
| 16 | `round((ciclos["diagnostico"] == "COPD").mean() * 100, 1), "%")` | Calcula el porcentaje de ciclos que pertenecen a pacientes con EPOC (83.3 %). |

### Conceptos y generalidades
- Esta tabla cruzada da la prueba irrefutable de por qué dividir por ciclos al azar sería trampa: la identidad/estetoscopio/enfermedad del paciente predice casi por sí sola la clase del ciclo, así que la evaluación real exige [[division-por-grupos|división por paciente]].

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si elegimos `DURACION_FIJA = 16.0` (el máximo) en vez de `5.0`?** Las secuencias pasarían de 157 a ~500 pasos de tiempo, donde más del 80 % de cada ciclo sería puro silencio vacío (ceros), triplicando el tiempo de cómputo y empeorando el aprendizaje de la RNN.

---

## Celda de código #29 — Ondas y espectrogramas de un ejemplo por clase (Celda 46 del notebook)

**¿Qué hace esta celda en cristiano?**
Fija la frecuencia estándar `FRECUENCIA = 4000` Hz y dibuja, para una muestra representativa (>2 s) de cada una de las 4 clases, su forma de onda en el tiempo (fila superior) y su espectrograma STFT en decibelios (fila inferior).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `FRECUENCIA = 4000` | Constante de muestreo común en Hz: por el teorema de Nyquist, 4 000 Hz captura frecuencias hasta 2 000 Hz, suficiente para sonidos pulmonares (crepitaciones y sibilancias). |
| 2 | `figura, ejes = plt.subplots(2, 4, figsize=(18, 6))` | Rejilla de 2 filas (onda arriba, espectrograma abajo) × 4 columnas (una por clase). |
| 3 | `for clase in range(4):` | Recorre Normal, Crepitación, Sibilancia y Ambas. |
| 4 | `fila = ciclos[(ciclos["clase"] == clase) & (ciclos["duracion"] > 2)].iloc[0]` | Toma el primer ciclo de esa clase que dure más de 2 segundos para que se aprecie bien. |
| 5 | `audio, _ = librosa.load(fila["archivo"], sr=FRECUENCIA, offset=fila["inicio"], duration=fila["duracion"])` | Carga solo ese fragmento de audio remuestreándolo automáticamente a 4 000 Hz. |
| 6 | `tiempo = np.arange(len(audio)) / FRECUENCIA` | Genera el eje de tiempo en segundos para cada muestra. |
| 7 | `ejes[0, clase].plot(tiempo, audio, color=COLOR_AZUL, linewidth=0.5)` | Dibuja la amplitud de la onda sonora en el tiempo. |
| 8 | `ejes[0, clase].set_title(NOMBRES_CLASES_ICBHI[clase] + " — onda (paciente " + str(fila["paciente"]) + ")")` | Título indicando clase y número de paciente. |
| 9 | `ejes[0, clase].set_xlabel("s")` | Etiqueta en segundos. |
| 10 | `espectro = librosa.amplitude_to_db(np.abs(librosa.stft(audio, n_fft=256, hop_length=64)), ref=np.max)` | Calcula la Transformada de Fourier de Tiempo Corto (`stft`, ventana 256, salto 64), toma su magnitud (`np.abs`) y la pasa a escala logarítmica en decibelios (`amplitude_to_db`). |
| 11 | `ejes[1, clase].imshow(espectro, origin="lower", aspect="auto", cmap="magma",` | Dibuja el espectrograma poniendo las frecuencias bajas abajo (`origin="lower"`). |
| 12 | `extent=[0, tiempo[-1], 0, FRECUENCIA / 2])` | Etiqueta los ejes con las unidades físicas reales: tiempo `[0, duración]` y frecuencia `[0, 2000 Hz]`. |
| 13 | `ejes[1, clase].set_title(NOMBRES_CLASES_ICBHI[clase] + " — espectrograma")` | Título del espectrograma. |
| 14 | `ejes[1, clase].set_ylabel("Hz")` | Unidades en hercios. |
| 15 | `plt.tight_layout()` | Ajusta márgenes. |
| 16 | `plt.show()` | Muestra la figura 2×4. |

### Conceptos y generalidades
- Ver onda y espectrograma deja claro por qué **no** metemos la onda cruda a una RNN (20 000 pasos por ciclo son inmanejables) y por qué representaciones tiempo-frecuencia como espectrograma y [[mfcc|MFCC]] son el estándar en audio.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si bajamos `FRECUENCIA = 500` Hz?** Por Nyquist solo podríamos representar hasta 250 Hz, perdiendo por completo las sibilancias (que pueden llegar a 400–1 600 Hz) y buena parte de las crepitaciones.
- **¿Qué pasa si olvidamos `origin="lower"` en `imshow`?** Las frecuencias graves (`0 Hz`) aparecerían arriba y las agudas (`2 000 Hz`) abajo, invirtiendo el espectrograma respecto a la convención acústica.

---

## Celda de código #30 — Segmentación a 5 s, extracción de MFCC y caché en disco (Celda 49 del notebook)

**¿Qué hace esta celda en cristiano?**
Si ya existe `icbhi_mfcc.npz` en `DIR_SALIDAS`, lo carga en un segundo; si no, recorre cada `.wav` una sola vez, recorta todos sus ciclos, los ajusta a 5 s (20 000 muestras con silencio al inicio), extrae 20 coeficientes MFCC cada 32 ms (`157 pasos × 20`), reordena según el índice original de `ciclos` y guarda el caché comprimido.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `DURACION_FIJA = 5.0` | Duración estándar en segundos a la que se normaliza cada ciclo respiratorio. |
| 2 | `MUESTRAS_FIJAS = int(DURACION_FIJA * FRECUENCIA)` | Número exacto de muestras de audio por ciclo (`5.0 * 4000 = 20 000`). |
| 3 | `N_MFCC = 20` | Cantidad de coeficientes [[mfcc\|MFCC]] extraídos por cada ventana temporal de 32 ms. |
| 4 | `ruta_cache = os.path.join(DIR_SALIDAS, "icbhi_mfcc.npz")` | Ruta del caché comprimido (en Drive si es Colab) para no esperar ~5 min cada vez que se re-ejecuta el notebook. |
| 6 | `if os.path.exists(ruta_cache):` | Comprueba si ya calculamos los MFCC anteriormente. |
| 7 | `cache = np.load(ruta_cache)` | Abre el archivo `.npz` guardado. |
| 8 | `X_icbhi = cache["X"]` | Recupera el tensor 3D `(6898, 157, 20)`. |
| 9 | `print("MFCC cargados de", ruta_cache)` | Avisa que se usó el caché instantáneo. |
| 10 | `else:` | Si es la primera ejecución, calcula todos los MFCC desde los `.wav`. |
| 11 | `inicio_reloj = time.time()` | Cronometra cuánto tarda el preprocesamiento de audio. |
| 12 | `secuencias = []` | Lista de pares `(indice_original, matriz_mfcc)` para preservar el orden exacto de `ciclos`. |
| 13 | `for archivo, grupo in ciclos.groupby("archivo", sort=False):` | Agrupa los ciclos por archivo `.wav` para cargar y remuestrear cada audio **una sola vez** (en vez de ~7 veces repetidas). |
| 14 | `audio_completo, _ = librosa.load(archivo, sr=FRECUENCIA)` | Carga el `.wav` entero remuestreado a 4 000 Hz. |
| 15 | `for indice, fila in grupo.iterrows():` | Recorre todos los ciclos anotados dentro de esa grabación. |
| 16 | `segmento = audio_completo[int(fila["inicio"] * FRECUENCIA):int(fila["fin"] * FRECUENCIA)]` | Corta la porción exacta de muestras del ciclo usando `tiempo_en_s * 4000`. |
| 17 | `segmento = segmento[:MUESTRAS_FIJAS]` | Si el ciclo dura >5 s, lo recorta a las primeras 20 000 muestras. |
| 18 | `relleno = np.zeros(MUESTRAS_FIJAS, dtype="float32")` | Crea un buffer de 5 s lleno de silencio (`0.0`). |
| 19 | `relleno[MUESTRAS_FIJAS - len(segmento):] = segmento` | **Silencio al inicio (pre-padding):** coloca el audio real al final para que los últimos pasos de la RNN contengan respiración real y no ceros. |
| 20 | `mfcc = librosa.feature.mfcc(y=relleno, sr=FRECUENCIA, n_mfcc=N_MFCC, n_fft=256, hop_length=128)` | Extrae 20 MFCC con ventana de 256 muestras (64 ms) avanzando cada 128 muestras (32 ms) → devuelve forma `(20, 157)`. |
| 21 | `secuencias.append((indice, mfcc.T))` | **Traspone** `.T` de `(20, 157)` a `(157, 20)` porque la RNN espera `(pasos_temporales, características)`. |
| 22 | `secuencias.sort(key=lambda par: par[0])` | Reordena la lista por `indice` original para asegurar alineación 1-a-1 con `ciclos["clase"]` y `ciclos["paciente"]`. |
| 23 | `lista_mfcc = []` | Lista limpia solo con las matrices MFCC ya ordenadas. |
| 24 | `for indice, mfcc in secuencias:` | Desempaqueta descartando el índice auxiliar. |
| 25 | `lista_mfcc.append(mfcc)` | Agrega la matriz `(157, 20)`. |
| 26 | `X_icbhi = np.array(lista_mfcc, dtype="float32")` | Apila los 6 898 ciclos en un tensor 3D `(6898, 157, 20)` en `float32`. |
| 27 | `np.savez_compressed(ruta_cache, X=X_icbhi)` | Guarda el tensor comprimido en disco/Drive para futuras ejecuciones. |
| 28 | `print("MFCC calculados en", round(time.time() - inicio_reloj, 1), "s")` | Imprime el tiempo total de extracción. |
| 30 | `y_icbhi = ciclos["clase"].to_numpy()` | Extrae el vector de etiquetas `0..3` de tamaño 6 898. |
| 31 | `print("Forma de los datos:", X_icbhi.shape, "(ciclos, pasos de tiempo, coeficientes MFCC)")` | Confirma `(6898, 157, 20)`. |

### Conceptos y generalidades
- **¿De dónde sale `157` pasos?** Con 20 000 muestras y `hop_length=128` (y `center=True` por defecto en `librosa`), $\lfloor 20\,000 / 128 \rfloor + 1 = 156 + 1 = 157$ tramas de 32 ms cada una.
- **Misma lógica de pre-padding que en IMDB:** silencio al principio → la RNN termina leyendo audio real en el paso 156.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si olvidamos `.T` en `mfcc.T`?** `librosa` devuelve `(n_mfcc, pasos) = (20, 157)`. Sin trasponer, la RNN interpretaría que hay solo **20 pasos de tiempo** y **157 características**, mezclando tiempo con frecuencia y haciendo fallar `RedRecurrente(tipo, N_MFCC, 4)` en PyTorch por incompatibilidad de dimensiones (`157 != 20`).
- **¿Qué pasa si subimos `N_MFCC = 40` o lo bajamos a `N_MFCC = 5`?** Con `5` perderíamos el detalle espectral fino necesario para distinguir crepitaciones de sibilancias ([[subajuste]]). Con `40`, los coeficientes altos capturan sobre todo ruido de alta frecuencia y aumentan parámetros en un dataset pequeño (4 800 ciclos de train), facilitando el [[sobreajuste]].
- **¿Qué pasa si ponemos silencio al FINAL (`relleno[:len(segmento)] = segmento`)?** Un ciclo típico de 2.5 s dejaría los últimos 2.5 s (~78 pasos seguidos) llenos de silencio absoluto; el estado final de la RNN reflejaría el silencio y olvidaría el sonido pulmonar.

---

## Celda de código #31 — División estratificada por paciente, Z-score sin fuga y pesos de clase (Celda 50 del notebook)

**¿Qué hace esta celda en cristiano?**
Reparte los 126 pacientes (no ciclos sueltos!) en entrenamiento (~70 %), validación (~15 %) y prueba (~15 %) mediante `StratifiedGroupKFold`, comprueba que haya **0 pacientes compartidos**, estandariza los 20 coeficientes MFCC usando solo entrenamiento, calcula pesos de clase suavizados con raíz cuadrada y muestra la tabla de distribución resultante.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# división por paciente, estratificada: StratifiedGroupKFold reparte grupos (pacientes) completos` | Comentario explicando por qué se usa este divisor especial. |
| 2 | `# intentando que cada parte tenga proporciones de clase parecidas` | Además de no partir pacientes, intenta equilibrar las 4 clases en cada partición. |
| 3 | `grupos_pacientes = ciclos["paciente"].to_numpy()` | Vector con el ID del paciente al que pertenece cada uno de los 6 898 ciclos. |
| 4 | `divisor = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEMILLA)` | Divide en 7 bloques de pacientes completos (~1/7 ≈ 14.3 % ≈ 15 % por bloque) de forma reproducible. |
| 5 | `indices_resto, indices_prueba = next(divisor.split(X_icbhi, y_icbhi, grupos_pacientes))` | Toma el primer fold como conjunto de **prueba** (~15 % de pacientes) y el resto (~85 %) para train+val. |
| 6 | `divisor = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEMILLA)` | Sobre el 85 % restante, divide en 6 bloques (`1/6` de `6/7` = `1/7` ≈ 15 % del total para **validación**, y `5/7` ≈ 70 % para **entrenamiento**). |
| 7 | `posiciones_train, posiciones_val = next(divisor.split(X_icbhi[indices_resto], y_icbhi[indices_resto],` | Ejecuta el segundo split solo sobre el subconjunto `indices_resto`. |
| 8 | `grupos_pacientes[indices_resto]))` | Pasa los IDs de paciente correspondientes al subconjunto `indices_resto`. |
| 9 | `indices_train = indices_resto[posiciones_train]` | Mapea las posiciones relativas dentro de `indices_resto` de vuelta a los índices globales de `ciclos`. |
| 10 | `indices_val = indices_resto[posiciones_val]` | Mapea las posiciones de validación de vuelta a índices globales. |
| 12 | `mascara_train = np.zeros(len(ciclos), dtype=bool)` | Crea máscara booleana vacía para train. |
| 13 | `mascara_val = np.zeros(len(ciclos), dtype=bool)` | Crea máscara booleana vacía para validación. |
| 14 | `mascara_prueba = np.zeros(len(ciclos), dtype=bool)` | Crea máscara booleana vacía para prueba (útil luego para filtrar `ciclos[mascara_prueba]` en el análisis por equipo). |
| 15 | `mascara_train[indices_train] = True` | Activa las filas de entrenamiento. |
| 16 | `mascara_val[indices_val] = True` | Activa las filas de validación. |
| 17 | `mascara_prueba[indices_prueba] = True` | Activa las filas de prueba. |
| 18 | `pacientes_train = set(grupos_pacientes[mascara_train])` | Conjunto de IDs de pacientes en train. |
| 19 | `pacientes_val = set(grupos_pacientes[mascara_val])` | Conjunto de IDs de pacientes en validación. |
| 20 | `pacientes_prueba = set(grupos_pacientes[mascara_prueba])` | Conjunto de IDs de pacientes en prueba. |
| 22 | `media_mfcc = X_icbhi[mascara_train].mean(axis=(0, 1))` | Calcula 1 media por cada uno de los 20 coeficientes MFCC promediando sobre todos los ciclos (`axis=0`) y pasos (`axis=1`) **solo de entrenamiento**. |
| 23 | `desviacion_mfcc = X_icbhi[mascara_train].std(axis=(0, 1))` | Calcula 1 desviación estándar por coeficiente MFCC **solo en entrenamiento** (forma `(20,)`). |
| 24 | `X_icbhi_normalizado = (X_icbhi - media_mfcc) / desviacion_mfcc` | Aplica [[estandarizacion-z-score]] por canal MFCC usando broadcasting sobre `(6898, 157, 20)`. |
| 26 | `X_train_icbhi, y_train_icbhi = X_icbhi_normalizado[mascara_train], y_icbhi[mascara_train]` | Separa `X` e `y` de entrenamiento. |
| 27 | `X_val_icbhi, y_val_icbhi = X_icbhi_normalizado[mascara_val], y_icbhi[mascara_val]` | Separa `X` e `y` de validación. |
| 28 | `X_prueba_icbhi, y_prueba_icbhi = X_icbhi_normalizado[mascara_prueba], y_icbhi[mascara_prueba]` | Separa `X` e `y` de prueba (18 pacientes, 905 ciclos). |
| 30 | `tabla_division = pd.DataFrame({` | Empieza una tabla resumen de auditoría de la división. |
| 31 | `"pacientes": [len(pacientes_train), len(pacientes_val), len(pacientes_prueba)],` | Columna con el número de pacientes únicos en cada partición. |
| 32 | `"ciclos": [mascara_train.sum(), mascara_val.sum(), mascara_prueba.sum()],` | Columna con el número de ciclos respiratorios en cada partición. |
| 33 | `}, index=["entrenamiento", "validación", "prueba"])` | Etiqueta las 3 filas de la tabla. |
| 34 | `for clase in range(4):` | Añade una columna por cada una de las 4 clases para comprobar que la estratificación funcionó bien. |
| 35 | `tabla_division[NOMBRES_CLASES_ICBHI[clase]] = [np.bincount(y_train_icbhi, minlength=4)[clase],` | Conteo de esa clase en train (`minlength=4` evita errores si alguna clase tuviera 0). |
| 36 | `np.bincount(y_val_icbhi, minlength=4)[clase],` | Conteo en validación. |
| 37 | `np.bincount(y_prueba_icbhi, minlength=4)[clase]]` | Conteo en prueba. |
| 38 | `print("Pacientes en común entre conjuntos:", len(pacientes_train & pacientes_prueba) + len(pacientes_train & pacientes_val))` | Prueba de fuego anti-fuga: la intersección (`&`) debe ser estrictamente **`0`**. |
| 40 | `conteo_train = np.bincount(y_train_icbhi, minlength=4)` | Cuenta cuántos ciclos de cada clase hay en entrenamiento. |
| 41 | `pesos_clases_icbhi = {}` | Diccionario `{clase: peso}` para compensar el [[desbalance-de-clases]] durante el entrenamiento. |
| 42 | `for clase in range(4):` | Calcula el peso de cada clase `0..3`. |
| 43 | `pesos_clases_icbhi[clase] = float(np.sqrt(len(y_train_icbhi) / (4 * conteo_train[clase])))` | Fórmula de [[pesos-de-clase]] `"balanced"` ($N / (K \cdot n_c)$) **suavizada con raíz cuadrada**: da más importancia a Sibilancia/Ambas sin exagerar tanto como para destruir la precisión en Normal. |
| 44 | `for clase in range(4):` | Imprime los 4 pesos calculados. |
| 45 | `print("Peso de", NOMBRES_CLASES_ICBHI[clase], ":", round(pesos_clases_icbhi[clase], 2))` | Muestra cada peso redondeado (ej. Normal ~0.69, Ambas ~1.8–1.9). |
| 46 | `tabla_division` | Muestra la tabla resumen de pacientes y ciclos por conjunto y clase. |

### Conceptos y generalidades
- **[[division-por-grupos|División por grupos (por paciente)]]:** en la ejecución 1 del proyecto (mencionada en `GUIA_DUMMIES.md`), dividir aleatoriamente por ciclos daba un F1 inflado porque la red reconocía la voz/estetoscopio/respiración del mismo paciente visto en train. Al separar por paciente con `StratifiedGroupKFold`, medimos la generalización **real** a pacientes nuevos (F1 macro ~0.24–0.29).
- **Por qué `axis=(0, 1)` en `mean` y `std`:** el coeficiente MFCC #0 (energía global) tiene valores alrededor de −400, mientras que los MFCC #1..#19 rondan −20..+20. Normalizar por coeficiente (`axis=(0, 1)`) pone los 20 canales en media 0 y desviación 1.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si dividimos ICBHI aleatoriamente por ciclos (`train_test_split(X_icbhi, y_icbhi, stratify=y_icbhi)`) en vez de por paciente?** Ocurre una **fuga por paciente**: dos ciclos respiratorios grabados con 3 segundos de diferencia al mismo paciente (con el mismo estetoscopio y enfermedad) caerían uno en train y otro en test. El modelo sacaría métricas infladas memorizando el timbre del paciente y del micrófono, pero fallaría con un paciente nuevo en el hospital.
- **¿Qué pasa si quitamos `pesos_clases_icbhi` (`pesos_clases=None`)?** Como "Normal" es el 53 % y "Ambas" apenas el 7 %, la red minimizaría la entropía cruzada prediciendo casi siempre "Normal" (y algo de "Crepitación"), logrando mayor *accuracy* engañosa (~0.56) pero **F1 macro pésimo** (cercano a 0.18, ignorando Sibilancia y Ambas).
- **¿Qué pasa si quitamos `np.sqrt(...)` y usamos el peso `"balanced"` puro ($N / (4 \cdot n_c)$)?** El peso de "Ambas" subiría de ~1.85 a ~3.4 (casi 5× mayor que Normal), provocando falsos positivos masivos de clases minoritarias y entrenamiento más inestable en un dataset tan pequeño.
- **¿Qué pasa si usamos `mean(axis=0)` en vez de `mean(axis=(0, 1))`?** Calcularía una media separada para cada paso de tiempo `0..156`, y en los primeros pasos (donde casi todos los ciclos son puro silencio de padding) la desviación estándar sería casi `0`, produciendo divisiones por cero (`NaN`/`inf`)!

---

## Celda de código #32 — Visualización de matrices MFCC normalizadas por clase (Celda 51 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja 4 mapas de calor con la matriz MFCC ya normalizada (trasponiéndola para ver el tiempo en el eje X y los 20 coeficientes en el eje Y) de un ejemplo de cada clase respiratoria.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(1, 4, figsize=(18, 3.5))` | Crea 4 paneles horizontales (uno por clase). |
| 2 | `for clase in range(4):` | Recorre las 4 clases `0..3`. |
| 3 | `indice = np.where(y_icbhi == clase)[0][0]` | Encuentra el índice del primer ciclo perteneciente a esa clase. |
| 4 | `ejes[clase].imshow(X_icbhi_normalizado[indice].T, origin="lower", aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)` | Dibuja los MFCC normalizados (`.T` vuelve a poner tiempo en X y coeficientes en Y); `vmin=-3, vmax=3` fija la escala de ±3 desviaciones estándar para comparar visualmente. |
| 5 | `ejes[clase].set_title(NOMBRES_CLASES_ICBHI[clase] + " — MFCC normalizados")` | Título del panel. |
| 6 | `ejes[clase].set_xlabel("Paso de tiempo (32 ms)")` | Etiqueta eje X (0..156; a la izquierda se nota claramente la banda plana del silencio de pre-padding!). |
| 7 | `ejes[clase].set_ylabel("Coeficiente")` | Etiqueta eje Y (coeficientes 0..19). |
| 8 | `plt.tight_layout()` | Ajusta espacios. |
| 9 | `plt.show()` | Muestra los 4 mapas MFCC. |

### Conceptos y generalidades
- Permite verificar visualmente que la normalización Z-score centró los valores en `[-3, +3]` y que el silencio inicial quedó a la izquierda mientras la señal real queda a la derecha (justo antes de leer el último paso en la RNN).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos `vmin=-3, vmax=3`?** Un único pico extremo (p. ej. un golpe de estetoscopio de `+12`) acapararía toda la paleta de colores haciendo que el resto de la imagen se vea plana y sin contraste.

---

## Celda de código #33 — Entrenamiento de los 6 modelos de ICBHI (Celda 53 del notebook)

**¿Qué hace esta celda en cristiano?**
Entrena los 3 modelos recurrentes (`RNN`, `LSTM`, `GRU`) en Keras y en PyTorch sobre ICBHI (clasificación multiclase de 4 clases) con tope de 40 épocas, aplicando `pesos_clases_icbhi` durante el entrenamiento y early stopping sobre `val_loss` sin pesos, y guarda los historiales en CSV.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `EPOCAS_ICBHI = 40` | Tope de 40 épocas (son solo ~4 800 ejemplos de train, cada época es muy rápida y necesita más pasadas para converger). |
| 2 | `historiales_icbhi = {}` | Diccionario de curvas de entrenamiento/validación de ICBHI. |
| 3 | `modelos_icbhi = {}` | Diccionario de los 6 modelos entrenados de ICBHI. |
| 4 | `tiempos_icbhi = {}` | Diccionario de tiempos de entrenamiento de ICBHI. |
| 6 | `for tipo in TIPOS_RNN:` | Itera sobre `"RNN"`, `"LSTM"` y `"GRU"`. |
| 7 | `keras.utils.set_random_seed(SEMILLA)` | Fija semillas antes del modelo Keras. |
| 8 | `modelo = crear_modelo_keras(tipo, X_train_icbhi.shape[1:], 4, "softmax")` | Crea modelo Keras: entrada `(157, 20)`, 4 neuronas de salida y activación `"softmax"` (4 probabilidades que suman 1). |
| 9 | `historial, tiempo = entrenar_keras(modelo, "multiclase", X_train_icbhi, y_train_icbhi, X_val_icbhi, y_val_icbhi,` | Entrena en Keras con `sparse_categorical_crossentropy`, Adam + `clipnorm=1.0` y early stopping. |
| 10 | `EPOCAS_ICBHI, pesos_clases_icbhi)` | Pasa el límite de 40 épocas y los [[pesos-de-clase]] suavizados. |
| 11 | `historiales_icbhi[(tipo, "Keras")] = historial` | Guarda historial Keras. |
| 12 | `modelos_icbhi[(tipo, "Keras")] = modelo` | Guarda modelo Keras. |
| 13 | `tiempos_icbhi[(tipo, "Keras")] = tiempo` | Guarda tiempo Keras. |
| 14 | `print("Keras  ", tipo, "\| épocas:", len(historial["loss"]), "\| mejor val_loss:", round(min(historial["val_loss"]), 4),` | Imprime épocas y mejor `val_loss` Keras. |
| 15 | `"\| parámetros:", modelo.count_params(), "\| tiempo:", round(tiempo, 1), "s")` | Imprime parámetros y tiempo Keras. |
| 17 | `torch.manual_seed(SEMILLA)` | Fija semilla antes del modelo PyTorch. |
| 18 | `modelo = RedRecurrente(tipo, N_MFCC, 4)` | Crea modelo PyTorch con `entradas = 20` (MFCC por paso) y `salidas = 4` (logits sin softmax). |
| 19 | `historial, tiempo = entrenar_pytorch(modelo, "multiclase", X_train_icbhi, y_train_icbhi, X_val_icbhi, y_val_icbhi,` | Entrena en PyTorch con `CrossEntropyLoss(weight=pesos)` en train y `CrossEntropyLoss()` sin pesos en val. |
| 20 | `EPOCAS_ICBHI, pesos_clases_icbhi)` | Pasa 40 épocas y el mismo diccionario de pesos por clase. |
| 21 | `historiales_icbhi[(tipo, "PyTorch")] = historial` | Guarda historial PyTorch. |
| 22 | `modelos_icbhi[(tipo, "PyTorch")] = modelo` | Guarda modelo PyTorch. |
| 23 | `tiempos_icbhi[(tipo, "PyTorch")] = tiempo` | Guarda tiempo PyTorch. |
| 24 | `print("PyTorch", tipo, "\| épocas:", len(historial["loss"]), "\| mejor val_loss:", round(min(historial["val_loss"]), 4),` | Imprime épocas y mejor `val_loss` PyTorch. |
| 25 | `"\| parámetros:", contar_parametros(modelo), "\| tiempo:", round(tiempo, 1), "s")` | Imprime parámetros y tiempo PyTorch. |
| 27 | `guardar_historiales(historiales_icbhi, "icbhi")` | Exporta los 6 CSV de curvas de ICBHI a `DIR_SALIDAS`. |

### Conceptos y generalidades
- **¿Por qué `"softmax"` en Keras y nada en PyTorch?** En Keras `sparse_categorical_crossentropy` (con `from_logits=False` por defecto) espera probabilidades ya pasadas por `softmax`. En PyTorch `nn.CrossEntropyLoss` incluye `log_softmax` adentro y exige logits crudos.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si en Keras ponemos `activacion_salida = "sigmoid"` en vez de `"softmax"` para ICBHI?** Las 4 salidas serían 4 probabilidades independientes que **no sumarían 1**, lo que es incorrecto para `sparse_categorical_crossentropy` (que asume distribución de probabilidad excluyente sobre las 4 clases).
- **¿Qué pasa si ponemos `nn.Softmax(dim=1)` en la salida de PyTorch y usamos `nn.CrossEntropyLoss()`?** Se aplicaría una **doble softmax**, aplastando las probabilidades entre sí, debilitando los gradientes y arruinando la convergencia.

---

## Celda de código #34 — Curvas de aprendizaje de ICBHI (Celda 55 del notebook)

**¿Qué hace esta celda en cristiano?**
Grafica las curvas de pérdida y accuracy de entrenamiento y validación de los 6 modelos de ICBHI.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `graficar_curvas(historiales_icbhi, "accuracy", "ICBHI")` | Dibuja la rejilla 2×2 de [[curvas-de-aprendizaje]] de ICBHI (muestra cómo `train` mejora rápido mientras `val` se estanca pronto porque los pacientes de validación nunca se vieron en entrenamiento). |

### Conceptos y generalidades
- La brecha grande entre train y validación refleja el reto real de generalizar entre distintos pacientes y distintos estetoscopios con apenas ~90 pacientes de entrenamiento.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si juzgamos ICBHI solo por la curva de `val_accuracy`?** Nos engañaríamos: predecir siempre `"Normal"` ya daría ~56 % de accuracy sin aprender absolutamente nada sobre crepitaciones o sibilancias; por eso en prueba la métrica principal es **F1 macro**.

---

## Celda de código #35 — Evaluación en prueba, línea base "siempre Normal" y tabla de ICBHI (Celda 56 del notebook)

**¿Qué hace esta celda en cristiano?**
Evalúa los 6 modelos en los 905 ciclos de los 18 pacientes de prueba, elige la clase más probable (`argmax`), calcula **F1 macro** (métrica principal) y *accuracy* (secundaria), los registra en `resultados_globales` y los compara contra la referencia trivial de predecir siempre `"Normal"`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `predicciones_icbhi = {}` | Diccionario que guardará las clases predichas (`0..3`) de cada modelo en test. |
| 2 | `for tipo in TIPOS_RNN:` | Recorre RNN, LSTM y GRU. |
| 3 | `for framework in ["Keras", "PyTorch"]:` | Recorre Keras y PyTorch. |
| 4 | `modelo = modelos_icbhi[(tipo, framework)]` | Recupera el modelo entrenado. |
| 5 | `if framework == "Keras":` | Rama Keras. |
| 6 | `probabilidades = modelo.predict(X_prueba_icbhi, batch_size=1000, verbose=0)` | Devuelve matriz `(905, 4)` con las 4 probabilidades softmax por ciclo. |
| 7 | `parametros = modelo.count_params()` | Cuenta parámetros Keras. |
| 8 | `else:` | Rama PyTorch. |
| 9 | `probabilidades = predecir_pytorch(modelo, X_prueba_icbhi, "multiclase")` | Aplica `softmax` sobre los logits en lotes y devuelve matriz `(905, 4)` NumPy. |
| 10 | `parametros = contar_parametros(modelo)` | Cuenta parámetros PyTorch. |
| 11 | `prediccion = probabilidades.argmax(axis=1)` | Elige la clase con mayor probabilidad en cada fila (`axis=1`) → vector 1D de enteros `0..3`. |
| 12 | `predicciones_icbhi[(tipo, framework)] = prediccion` | Almacena las predicciones para matrices de confusión y análisis por equipo. |
| 13 | `resultados_globales.append({` | Añade la fila de resultados a la lista global. |
| 14 | `"dataset": "ICBHI", "modelo": tipo, "framework": framework, "parámetros": parametros,` | Metadatos y parámetros. |
| 15 | `"épocas": len(historiales_icbhi[(tipo, framework)]["loss"]),` | Épocas efectivas antes de parar. |
| 16 | `"tiempo (s)": round(tiempos_icbhi[(tipo, framework)], 1),` | Tiempo de entrenamiento en segundos. |
| 17 | `"métrica principal": "F1 macro", "valor": round(f1_score(y_prueba_icbhi, prediccion, average="macro"), 4),` | Calcula el **F1 macro** (promedio sin ponderar del F1 de las 4 clases: da el mismo peso a "Ambas" que a "Normal"). |
| 18 | `"métrica secundaria": "accuracy", "valor 2": round(accuracy_score(y_prueba_icbhi, prediccion), 4),` | Calcula la exactitud global como referencia secundaria. |
| 19 | `})` | Cierra la fila añadida. |
| 21 | `tabla_icbhi = pd.DataFrame([fila for fila in resultados_globales if fila["dataset"] == "ICBHI"])` | Arma el `DataFrame` resumen de ICBHI. |
| 22 | `print("Referencia: predecir siempre 'Normal' -> accuracy", round((y_prueba_icbhi == 0).mean(), 4),` | Imprime la accuracy engañosa de predecir todo cero (`0.564`). |
| 23 | `"\| F1 macro", round(f1_score(y_prueba_icbhi, np.zeros_like(y_prueba_icbhi), average="macro"), 4))` | Imprime el F1 macro de ese modelo trivial (`0.180`): nuestros modelos lo superan claramente (0.24–0.29) aun teniendo menor accuracy! |
| 24 | `tabla_icbhi` | Muestra la tabla resumen de ICBHI. |

### Conceptos y generalidades
- **Paradoja del desbalance explicada con números:** predecir siempre `"Normal"` logra **0.564 de accuracy** (más alto que todas las redes, ~0.45–0.49!), pero su **F1 macro es 0.180** porque tiene F1 = `0.0` en las 3 clases patológicas. Nuestras redes con [[pesos-de-clase]] sacrifican algo de accuracy en Normal para detectar anomalías reales y suben F1 macro hasta **0.291**.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si usamos `average="weighted"` o `average="micro"` en `f1_score` en lugar de `average="macro"`?** Con `"micro"` el F1 es numéricamente idéntico a la *accuracy*, y con `"weighted"` domina la clase mayoritaria `"Normal"`: ocultarían si el modelo falla por completo en Sibilancia y Ambas.

---

## Celda de código #36 — Matrices de confusión (2×3) y reportes por clase de ICBHI (Celda 57 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja las 6 matrices de confusión de ICBHI (Keras arriba, PyTorch abajo; RNN, LSTM, GRU en columnas) e imprime el `classification_report` detallado de las 3 arquitecturas Keras.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(2, 3, figsize=(17, 10))` | Crea rejilla 2×3 para ver los 6 modelos de ICBHI a la vez. |
| 2 | `fila = 0` | Fila 0 = Keras, Fila 1 = PyTorch. |
| 3 | `for framework in ["Keras", "PyTorch"]:` | Recorre ambos frameworks. |
| 4 | `for posicion in range(3):` | Recorre las 3 columnas (`0, 1, 2`). |
| 5 | `tipo = TIPOS_RNN[posicion]` | Obtiene `"RNN"`, `"LSTM"` o `"GRU"`. |
| 6 | `ConfusionMatrixDisplay.from_predictions(y_prueba_icbhi, predicciones_icbhi[(tipo, framework)],` | Dibuja la [[matriz-de-confusion]] 4×4 de ese modelo. |
| 7 | `labels=[0, 1, 2, 3], display_labels=NOMBRES_CLASES_ICBHI, cmap="Blues",` | Fija explícitamente las 4 clases y sus nombres aunque alguna no hubiera sido predicha. |
| 8 | `ax=ejes[fila, posicion], colorbar=False, xticks_rotation=30)` | Ubica en la celda `(fila, posicion)`, oculta barra de color y rota 30° las etiquetas del eje X para que no se monten. |
| 9 | `ejes[fila, posicion].set_title(tipo + " (" + framework + ") — prueba")` | Título de la subgráfica. |
| 10 | `fila = fila + 1` | Pasa a la fila de PyTorch. |
| 11 | `plt.tight_layout()` | Ajusta espacios. |
| 12 | `plt.show()` | Renderiza las 6 matrices. |
| 14 | `for tipo in TIPOS_RNN:` | Recorre RNN, LSTM y GRU para el reporte textual Keras. |
| 15 | `print("=====", tipo, "(Keras) =====")` | Separador visual del reporte. |
| 16 | `print(classification_report(y_prueba_icbhi, predicciones_icbhi[(tipo, "Keras")],` | Imprime precision, recall, F1 y soporte de cada una de las 4 clases. |
| 17 | `labels=[0, 1, 2, 3], target_names=NOMBRES_CLASES_ICBHI, digits=3, zero_division=0))` | `zero_division=0` evita avisos `UndefinedMetricWarning` si un modelo no predice ni una sola vez una clase rara (como `"Ambas"`). |

### Conceptos y generalidades
- Ver la matriz 4×4 revela las confusiones clínicamente lógicas (p. ej. confundir `"Ambas"` con `"Crepitación"` o `"Sibilancia"`, o confundir sonidos débiles con `"Normal"`).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos `labels=[0, 1, 2, 3]` y un modelo nunca predice la clase `3` (Ambas) y tampoco hubiera clase `3` en un subconjunto?** `classification_report` lanzaría `ValueError` porque `target_names` tiene 4 elementos pero solo detectaría 3 clases presentes.

---

## Celda de código #37 — Análisis de rendimiento por estetoscopio y diagnóstico en ICBHI (Celda 58 del notebook)

**¿Qué hace esta celda en cristiano?**
Selecciona automáticamente el mejor de los 6 modelos de ICBHI según **F1 macro**, cruza sus aciertos en prueba con los metadatos de los ciclos y calcula el acierto medio agrupado por **equipo de grabación (estetoscopio)** y por **diagnóstico del paciente**.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# rendimiento según el equipo de grabación (mejor modelo por F1 macro)` | Explica el objetivo del análisis de error de dominio. |
| 2 | `filas_icbhi = [fila for fila in resultados_globales if fila["dataset"] == "ICBHI"]` | Filtra las 6 filas de ICBHI de la tabla global. |
| 3 | `mejor = max(filas_icbhi, key=lambda fila: fila["valor"])` | Selecciona el diccionario con el mayor `valor` (F1 macro, donde en prueba gana RNN PyTorch con 0.291). |
| 4 | `print("Mejor modelo:", mejor["modelo"], mejor["framework"], "\| F1 macro:", mejor["valor"])` | Anuncia cuál modelo se analiza. |
| 5 | `prediccion_mejor = predicciones_icbhi[(mejor["modelo"], mejor["framework"])]` | Recupera el vector de predicciones de ese modelo ganador. |
| 6 | `ciclos_prueba = ciclos[mascara_prueba].copy()` | Crea una copia del subconjunto de prueba de `ciclos` (con sus columnas `equipo` y `diagnostico`). |
| 7 | `ciclos_prueba["acierto"] = (prediccion_mejor == y_prueba_icbhi)` | Añade una columna booleana (`True`/`False`) indicando si el modelo acertó cada ciclo (en `mean()`, `True=1`, `False=0`). |
| 8 | `print(ciclos_prueba.groupby("equipo")["acierto"].agg(["mean", "count"]).round(3))` | Muestra exactitud promedio y número de ciclos por estetoscopio (evidencia el *domain shift* entre micrófonos). |
| 9 | `print(ciclos_prueba.groupby("diagnostico")["acierto"].agg(["mean", "count"]).round(3))` | Muestra exactitud y conteo por enfermedad del paciente (ej. sanos vs. COPD/URTI). |

### Conceptos y generalidades
- Este análisis confirma una conclusión clave de la práctica: en ICBHI, el cuello de botella **no** es si la celda es RNN, LSTM o GRU (las tres empatan en 0.24–0.29), sino la **heterogeneidad de estetoscopios, los pocos pacientes (126) y el dominio de COPD**.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si en la línea 3 usamos `min(...)` en vez de `max(...)`?** En Jena (RMSE) se busca `min` porque menor error es mejor, pero en ICBHI (F1 macro) se busca `max` porque mayor F1 es mejor: poner `min` analizaría al **peor** modelo en vez del mejor!

---

# Fase 5 — Análisis comparativo y guardado de modelos

## Celda de código #38 — Tabla global de los 18 experimentos y exportación a CSV (Celda 61 del notebook)

**¿Qué hace esta celda en cristiano?**
Convierte la lista acumulada `resultados_globales` (18 filas = 3 datasets × 3 arquitecturas × 2 frameworks) en un `DataFrame`, lo guarda en `DIR_SALIDAS/resultados_prueba.csv` y lo despliega en el notebook.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `tabla_resultados = pd.DataFrame(resultados_globales)` | Arma la tabla maestra de 18 filas con dataset, modelo, framework, parámetros, épocas, tiempo y métricas de prueba. |
| 2 | `tabla_resultados.to_csv(os.path.join(DIR_SALIDAS, "resultados_prueba.csv"), index=False)` | Guarda la tabla en CSV sin columna de índice numérico (lista para llevarla al informe LaTeX). |
| 3 | `tabla_resultados` | Muestra la tabla completa en pantalla. |

### Conceptos y generalidades
- Centralizar las métricas en un único CSV evita copiar números a mano en el informe y garantiza trazabilidad completa.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si re-ejecutamos solo la Celda #14 o #23 sin reiniciar `resultados_globales = []`?** Se añadirían filas duplicadas a `resultados_globales` (24 o 30 filas en vez de 18), lo que duplicaría también `resultados_prueba.csv` y rompería la gráfica de barras de la Celda #39 (porque `valores` tendría 6 elementos en vez de 3!).

---

## Celda de código #39 — Gráfica comparativa final (3 datasets × 3 RNN × 2 frameworks) y tiempos (Celda 62 del notebook)

**¿Qué hace esta celda en cristiano?**
Genera la gráfica comparativa de barras agrupadas (Keras vs. PyTorch para RNN, LSTM y GRU en Jena, IMDB e ICBHI), añade la línea de referencia de persistencia en Jena, guarda la figura en alta resolución (`comparacion_modelos.png`) y muestra una tabla pivote con los tiempos de entrenamiento por framework.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(1, 3, figsize=(17, 4.5))` | Crea 3 gráficas en fila horizontal (una por dataset). |
| 2 | `datasets_y_titulos = [("Jena", "RMSE en prueba (°C) — menor es mejor"),` | Define el primer dataset y aclara dirección deseada (↓). |
| 3 | `("IMDB", "Accuracy en prueba — mayor es mejor"),` | Define el segundo dataset y aclara dirección deseada (↑). |
| 4 | `("ICBHI", "F1 macro en prueba — mayor es mejor")]` | Define el tercer dataset y aclara dirección deseada (↑). |
| 5 | `posiciones = np.arange(3)` | Posiciones base `0, 1, 2` en el eje X para `"RNN"`, `"LSTM"` y `"GRU"`. |
| 6 | `for indice in range(3):` | Recorre los 3 datasets. |
| 7 | `dataset, titulo = datasets_y_titulos[indice]` | Desempaqueta nombre del dataset y subtítulo. |
| 8 | `for desplazamiento, framework, color in [(-0.2, "Keras", COLOR_AZUL), (0.2, "PyTorch", COLOR_NARANJA)]:` | Desplaza Keras `−0.2` a la izquierda y PyTorch `+0.2` a la derecha para que las barras de ancho `0.4` queden pegadas lado a lado sin solaparse. |
| 9 | `valores = []` | Lista con las 3 alturas de barra (RNN, LSTM, GRU) para ese dataset y framework. |
| 10 | `for tipo in TIPOS_RNN:` | Recorre las 3 arquitecturas en orden fijo. |
| 11 | `for fila in resultados_globales:` | Busca la fila correspondiente en `resultados_globales`. |
| 12 | `if fila["dataset"] == dataset and fila["modelo"] == tipo and fila["framework"] == framework:` | Filtra la coincidencia exacta `(dataset, modelo, framework)`. |
| 13 | `valores.append(fila["valor"])` | Añade su métrica principal (RMSE, accuracy o F1 macro). |
| 14 | `barras = ejes[indice].bar(posiciones + desplazamiento, valores, width=0.4, color=color, label=framework)` | Dibuja el grupo de 3 barras y guarda el contenedor para etiquetar sus valores encima. |
| 15 | `ejes[indice].bar_label(barras, fmt="%.3f", fontsize=8)` | Escribe el número exacto con 3 decimales sobre cada barra. |
| 16 | `if dataset == "Jena":` | Solo en el panel de Jena... |
| 17 | `ejes[indice].axhline(rmse_persistencia, color="black", linestyle=":", label="Persistencia")` | ...dibuja la línea horizontal punteada de persistencia (3.99 °C) para resaltar visualmente cuánto ganan las RNNs. |
| 18 | `ejes[indice].set_xticks(posiciones, TIPOS_RNN)` | Pone las etiquetas `"RNN"`, `"LSTM"`, `"GRU"` centradas debajo de cada par de barras. |
| 19 | `ejes[indice].set_title(dataset + ": " + titulo, fontsize=10)` | Título del panel. |
| 20 | `ejes[indice].legend(fontsize=8)` | Leyenda Keras / PyTorch (y Persistencia en Jena). |
| 21 | `plt.tight_layout()` | Ajusta márgenes. |
| 22 | `plt.savefig(os.path.join(DIR_SALIDAS, "comparacion_modelos.png"), dpi=150)` | Guarda la figura en `DIR_SALIDAS` a 150 DPI para incluirla directamente en el informe. |
| 23 | `plt.show()` | Muestra la figura en pantalla (siempre **después** de `savefig`, porque `show()` limpia el lienzo). |
| 25 | `tiempos = tabla_resultados.pivot_table(index=["dataset", "modelo"], columns="framework", values="tiempo (s)")` | Reorganiza la tabla poniendo `(dataset, modelo)` en filas y `Keras` vs. `PyTorch` en columnas para comparar velocidades. |
| 26 | `print("Tiempo de entrenamiento (s):")` | Encabezado de la tabla de tiempos. |
| 27 | `print(tiempos)` | Imprime la tabla comparativa de tiempos (PyTorch con lotes ya residentes en GPU suele ser bastante más rápido que Keras). |

### Conceptos y generalidades
- **Resumen global de los resultados:**
  - **Jena (48 pasos):** gana **GRU** (1.61–1.63 °C RMSE) por poco sobre LSTM (1.64–1.73 °C) y RNN simple (1.71–1.79 °C); todas aplastan a persistencia (3.99 °C).
  - **IMDB (250 pasos):** **LSTM ≈ GRU** (~0.856–0.858) le sacan una ventaja clara a **RNN simple** (~0.796–0.831) porque las compuertas vencen al [[gradiente-desvaneciente]].
  - **ICBHI (157 pasos, pocos pacientes):** empate técnico (~0.24–0.29 F1 macro) porque el límite lo ponen los datos (126 pacientes, desbalance y 4 estetoscopios), no la celda recurrente.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si ponemos `plt.show()` *antes* de `plt.savefig(...)`?** En muchos entornos `plt.show()` vacía la figura activa, haciendo que `comparacion_modelos.png` se guarde como una imagen **completamente en blanco**!

---

## Celda de código #40 — Guardado de los 18 modelos entrenados en disco/Drive (Celda 63 del notebook)

**¿Qué hace esta celda en cristiano?**
Recorre los 3 diccionarios de modelos (`modelos_jena`, `modelos_imdb`, `modelos_icbhi`), guarda los 9 modelos de Keras en formato nativo `.keras` y los 9 de PyTorch guardando su `state_dict()` en `.pt`, y lista todos los archivos generados en `DIR_SALIDAS`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `for dataset, modelos in [("jena", modelos_jena), ("imdb", modelos_imdb), ("icbhi", modelos_icbhi)]:` | Recorre los tres pares `(nombre_corto, diccionario_de_6_modelos)`. |
| 2 | `for tipo, framework in modelos:` | Desempaqueta cada clave `(arquitectura, framework)`. |
| 3 | `nombre = os.path.join(DIR_SALIDAS, "modelo_" + dataset + "_" + tipo + "_" + framework)` | Construye el prefijo de ruta sin extensión (ej. `salidas/modelo_imdb_LSTM_PyTorch`). |
| 4 | `if framework == "Keras":` | Rama de guardado Keras. |
| 5 | `modelos[(tipo, framework)].save(nombre + ".keras")` | Guarda arquitectura + pesos + estado del optimizador en un solo archivo estándar `.keras` (recargable con `keras.models.load_model()`). |
| 6 | `else:` | Rama de guardado PyTorch. |
| 7 | `torch.save(modelos[(tipo, framework)].state_dict(), nombre + ".pt")` | Guarda únicamente el diccionario de pesos (`state_dict`) en `.pt` (forma oficial y segura en PyTorch; para recargar se instancia `RedRecurrente(...)` y se llama a `load_state_dict`). |
| 8 | `print(sorted(os.listdir(DIR_SALIDAS)))` | Lista en orden alfabético todos los archivos de `DIR_SALIDAS` para verificar que están los 18 modelos, los 18 historiales CSV, el caché MFCC, la tabla y la gráfica. |

### Conceptos y generalidades
- **Por qué `state_dict()` en PyTorch y no `torch.save(modelo, ...)`:** guardar el objeto entero usa `pickle` acoplado al nombre exacto de la clase y ruta del módulo (se rompe fácilmente al mover código); guardar `state_dict()` solo almacena los tensores de pesos, que es portable y más seguro.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si cargamos uno de los `.pt` en otro script con `torch.load(...)` sin instanciar primero `RedRecurrente`?** Solo obtendríamos un `OrderedDict` de tensores de pesos (no un modelo ejecutable); hay que crear `m = RedRecurrente(...)` con los mismos hiperparámetros y hacer `m.load_state_dict(torch.load(..., weights_only=True))`.

---

## Cheat-sheet de defensa oral ("¿Qué pasaría si...?")

### Tabla resumen de cambios trampa que adoran los profesores

| Si cambiamos esto… | …por esto otro | Qué pasa exactamente (respuesta corta) |
|---|---|---|
| División cronológica en Jena | `train_test_split(..., shuffle=True)` | **Fuga temporal grave:** ventanas contiguas comparten 47 de 48 horas; train vería casi los mismos días que test y el RMSE sería falsamente optimista. |
| `hora sen/cos` y `año sen/cos` | Enteros `0..23` y `1..12` | Se rompe la continuidad circular: 23:00 y 00:00 (o dic y ene) quedan a distancia máxima. Usar solo `sin` sin `cos` también falla por ambigüedad (dos horas comparten seno). |
| `viento x, y` antes de `resample("1h")` | Promediar `wd (deg)` y luego convertir | Promediar `359°` y `1°` (Norte) da `180°` (Sur). Hay que descomponer en vector `(x, y)` **antes** de promediar. |
| `media`/`std` solo sobre `train` | `media`/`std` sobre todo el dataset | **Fuga de información** estadística (en Jena entra el clima futuro; en ICBHI entran pacientes de test). |
| `batch_first=True` en PyTorch RNN/LSTM/GRU | Omitirlo (`batch_first=False`) | PyTorch lee eje 0 como tiempo y eje 1 como lote: invierte `lote` y `pasos`, rompe las formas con `y_lote` o entrena basura si coinciden. |
| `salidas_por_paso[:, -1, :]` | `salidas_por_paso[:, 0, :]` | Toma el estado del **primer** paso (en IMDB/ICBHI suele ser padding `0`, en Jena hace 48 h) e ignora el resto de la secuencia. |
| `return_sequences=False` (Keras por defecto) | `return_sequences=True` (en capa única) | Devuelve 3D `(lote, pasos, 64)` en vez de 2D `(lote, 64)` y choca con `y`. Solo se pone `True` si apilas otra RNN encima o predices por paso. |
| `clipnorm=1.0` / `clip_grad_norm_(..., 1.0)` | Quitar recorte de gradiente | Riesgo de **gradiente explosivo** en secuencias largas (sobre todo en `SimpleRNN`), disparando la pérdida a picos o `NaN`. |
| `BCEWithLogitsLoss()` sobre logits | Poner `torch.sigmoid` en `forward()` + `BCEWithLogitsLoss()` | **Doble sigmoide:** las salidas quedan atrapadas en `(0.5, 0.731)`, la red jamás puede predecir clase 0 bien. |
| `Dense(1, activation=None)` en Jena | `Dense(1, activation="relu")` o `"sigmoid"` | En regresión Z-score hay temperaturas negativas y >1: `relu` corta todo el invierno a 0 y `sigmoid` encierra todo en `(0, 1)`. |
| Pre-padding (ceros/silencio **al inicio**) | Post-padding (ceros/silencio **al final**) sin máscara | La RNN termina leyendo decenas de ceros/silencio al final y olvida la reseña/respiración justo antes de tomar el estado `[:, -1, :]`. |
| `StratifiedGroupKFold` por `paciente` en ICBHI | Split aleatorio por ciclo | **Fuga por paciente:** ciclos hermanos del mismo paciente/estetoscopio caen en train y test, inflando F1 artificialmente sin generalizar a pacientes nuevos. |
| `pesos_clases_icbhi` (raíz de balanced) | Sin pesos (`None`) | Con 53 % Normal y 7 % Ambas, el modelo predice casi siempre Normal: sube *accuracy* engañosa (~0.56) pero hunde **F1 macro** (~0.18). |
| `mfcc.T` en ICBHI | Dejar `mfcc` sin trasponer | `librosa` entrega `(20, 157)` = `(features, pasos)`; la RNN exige `(157, 20)` = `(pasos, features)`. |
| `copy.deepcopy(modelo.state_dict())` | `modelo.state_dict()` a secas | Guarda referencias vivas que siguen mutando en épocas posteriores; al final restauraría los pesos de la **última** época en vez de la mejor. |

---

### 15 preguntas aleatorias de defensa oral (con respuesta lista para decir)

1. **¿Qué representa cada dimensión de `X_train_jena.shape`, `X_train_imdb.shape` y `X_train_icbhi.shape`?**
   > En Jena `(N, 48, 19)` es `(ventanas, 48 horas, 19 variables)`. En ICBHI `(N, 157, 20)` es `(ciclos, 157 pasos de 32 ms, 20 MFCC)`. En IMDB `X_train_imdb` es 2D `(20000, 250)` de índices enteros, y justo al entrar al `Embedding(20000, 64)` se vuelve 3D `(lote, 250 palabras, 64 dimensiones)`.

2. **¿Por qué en IMDB la LSTM y la GRU superan claramente a la RNN simple, mientras en Jena la diferencia es más chica y en ICBHI empatan?**
   > En IMDB las secuencias son largas (250 palabras) y la pista clave puede estar lejos del final, donde la RNN simple sufre [[gradiente-desvaneciente]] y las compuertas de LSTM/GRU brillan (~0.858 vs. ~0.80–0.83). En Jena 48 horas es más corto y la inercia reciente ayuda mucho, aunque GRU sigue ganando (1.61 °C vs. 1.71 °C). En ICBHI el cuello de botella son los datos (solo 126 pacientes, desbalance y 4 estetoscopios), no la memoria de la celda.

3. **¿Por qué PyTorch tiene 64 parámetros más que Keras en `SimpleRNN` y 256 más en `LSTM`?**
   > Porque en PyTorch `nn.RNN` y `nn.LSTM` incluyen dos vectores de sesgo separados por compuerta (`bias_ih` para la entrada y `bias_hh` para el estado oculto), mientras Keras usa un solo sesgo por compuerta: $+1 \times 64 = 64$ en RNN y $+4 \times 64 = 256$ en LSTM.

4. **¿Qué hace exactamente `salidas_por_paso, _ = self.recurrente(x)` y por qué ignoramos el segundo valor `_`?**
   > `salidas_por_paso` tiene el estado oculto de **todos** los pasos `(lote, pasos, 64)` y `_` es el estado final (`h_n` en RNN/GRU, pero una tupla `(h_n, c_n)` en LSTM). Al ignorar `_` y tomar `salidas_por_paso[:, -1, :]` obtenemos exactamente el último estado oculto con una sola línea compatible con las tres arquitecturas.

5. **En Jena, ¿por qué en `crear_ventanas` el objetivo usa `posicion + PASOS_ENTRADA + HORIZONTE - 1`?**
   > Porque el corte `datos[posicion : posicion + 48]` llega hasta el índice `posicion + 47` (ese es el instante actual "ahora"). Sumar un horizonte de 6 horas da `posicion + 47 + 6 = posicion + 53`, que es exactamente `posicion + 48 + 6 - 1`.

6. **¿Por qué medimos la línea base de persistencia en Jena y la de "siempre Normal" en ICBHI?**
   > Para saber si nuestras redes realmente aprenden algo útil: en Jena la persistencia da 3.99 °C RMSE y las RNNs lo bajan a 1.61 °C (reducción >59 %); en ICBHI "siempre Normal" da 0.564 de accuracy pero solo 0.180 de F1 macro, demostrando que las redes sí aprenden a detectar anomalías al subir F1 macro hasta 0.291.

7. **En IMDB, ¿por qué el vocabulario empieza asignando índices desde `2` y deja `0` y `1` libres?**
   > Porque `0` está reservado para el relleno `<PAD>` (usado por `np.zeros`) y `1` está reservado para `<OOV>` (cualquier palabra fuera de las 19 998 más frecuentes de entrenamiento, incluyendo palabras nuevas que solo aparezcan en test).

8. **¿Por qué tanto en IMDB como en ICBHI el relleno (ceros / silencio) se pone al INICIO y no al final?**
   > Porque la capa recurrente lee de izquierda a derecha y clasificamos usando únicamente el estado oculto del **último paso** (`[:, -1, :]`). Si pusiéramos ceros o silencio al final, la red terminaría procesando decenas de pasos vacíos que diluirían la información real antes de predecir.

9. **¿Por qué en IMDB hay más de 1.3 millones de parámetros si solo tenemos 64 neuronas recurrentes?**
   > Porque la matriz de `Embedding` tiene $20\,000 \text{ palabras} \times 64 \text{ dimensiones} = 1\,280\,000$ parámetros (>97 % del modelo). Eso también explica por qué IMDB sobreajusta en muy pocas épocas y necesita `Dropout(0.3)` y `EarlyStopping`.

10. **En `calcular_metrica` de PyTorch para tarea `"binaria"`, ¿por qué comparamos `salida > 0` en vez de `salida > 0.5`?**
    > Porque `RedRecurrente` devuelve **logits** sin sigmoide (la sigmoide va dentro de `BCEWithLogitsLoss`). Como $\sigma(0) = 0.5$, comprobar `logit > 0` equivale matemáticamente a `probabilidad > 0.5` sin gastar cómputo extra.

11. **En `entrenar_pytorch`, ¿por qué `perdida_train` usa `weight=pesos` en ICBHI pero `perdida_val` usa `nn.CrossEntropyLoss()` sin pesos?**
    > Para replicar exactamente el comportamiento de `class_weight` en Keras, que solo pondera los gradientes de entrenamiento pero evalúa `val_loss` sin pesos. Además así el criterio de early stopping es comparable entre ambos frameworks.

12. **¿Por qué en ICBHI remuestreamos todos los `.wav` a 4 000 Hz y usamos MFCC en vez de la onda cruda?**
    > Primero, las grabaciones vienen mezcladas a 4, 10 y 44.1 kHz según el estetoscopio, y los sonidos pulmonares viven por debajo de 2 kHz (Nyquist de 4 kHz). Segundo, 5 s de onda cruda a 4 kHz serían 20 000 pasos (intratables para una RNN); los 20 MFCC cada 32 ms comprimen el espectro en una secuencia manejable de `157 × 20`.

13. **¿Cómo funciona la doble llamada a `StratifiedGroupKFold` con `n_splits=7` y luego `n_splits=6` en ICBHI?**
    > El primer split separa `1/7` (~15 %) de los **pacientes completos** para prueba y deja `6/7` en `indices_resto`. El segundo split divide esos `6/7` en 6 bloques iguales: `1/6` de `6/7` es otro `1/7` (~15 % del total) para validación, y los `5/6` restantes (~70 % del total) quedan para entrenamiento, con 0 pacientes en común y proporciones de clase equilibradas.

14. **¿Por qué en `entrenar_pytorch` acumulamos `perdida.item() * len(y_lote)` y al final dividimos por `total` en vez de promediar las pérdidas de cada lote?**
    > Porque el último lote de la época suele tener menos de 128 ejemplos; si promediáramos lotes con igual peso, esos pocos ejemplos del final pesarían demasiado. Ponderar por `len(y_lote)` y dividir por `total` da la media exacta sobre todos los ejemplos.

15. **¿Por qué en Jena normalizamos con `axis=0` y en ICBHI con `axis=(0, 1)`?**
    > En Jena normalizamos antes de crear ventanas sobre la matriz 2D `(horas, 19)`, así que `axis=0` da 1 media y 1 desviación por variable. En ICBHI ya tenemos el tensor 3D `(ciclos, 157 pasos, 20 MFCC)`: promediar sobre `axis=(0, 1)` calcula 1 media y 1 desviación por cada uno de los 20 coeficientes MFCC a lo largo de todos los ciclos y pasos de entrenamiento (y evita dividir por cero en los pasos iniciales de silencio).
