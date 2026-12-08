---
titulo: Guía línea por línea del código — Práctica 7
tags: [practica, guia, codigo, defensa]
categoria: practica
practica: practica7
conceptos: [explicabilidad, grad-cam, gradientes-integrados, attention-rollout, lime, shap, tf-idf, arbol-de-decision, random-forest, xgboost, sesgo-y-equidad, roc-auc, batch-normalization, aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, train-test-split, conjunto-de-validacion, fuga-de-informacion, fit-y-transform, sobreajuste, pesos-de-clase, metricas-de-clasificacion, matriz-de-confusion, correlacion-de-pearson, histograma-y-boxplot, valores-faltantes, one-hot-encoding, estandarizacion-z-score, imagenes-como-datos, pipeline, series-de-tiempo, tokenizacion, padding-de-secuencias, tokenizacion-subword, column-transformer, red-neuronal, mlp, funciones-de-activacion, descenso-del-gradiente, optimizador-adam, funcion-de-perdida, epocas-y-lotes, curvas-de-aprendizaje, regularizacion-l2, dropout, early-stopping, cnn, convolucion, kernel-filtro, mapa-de-caracteristicas, max-pooling, padding-y-stride, aumento-de-datos, transfer-learning, red-neuronal-recurrente, lstm, gradiente-desvaneciente, embeddings, rnn-bidireccional, mecanismo-de-atencion, auto-atencion, transformer, mascaras-de-atencion, layer-norm-y-residuales, fine-tuning, pytorch, orden-de-ejes-nchw-nhwc]
---

# Guía línea por línea del código — Práctica 7 (Explicabilidad / XAI en 4 dominios)

Esta guía desmenuza **todas y cada una de las 48 celdas de código** del notebook de la Práctica 7 (*Explicabilidad de la IA en distintos dominios*: visión con **CIFAR-10**, series temporales con **ECG5000**, texto biomédico con **PubMed 20k RCT** y datos tabulares con **Adult Census Income**). Está diseñada para defender el código en un examen oral donde el profesor señala cualquier línea al azar y pregunta *"¿qué hace esto?"* y *"¿qué pasaría si ponemos X en vez de Y?"*.

---

## Mapa mental y generalidades (para dummies)

Antes de entrar al código, imagina que tienes un médico genial que acierta el 95 % de los diagnósticos, pero cuando le preguntas *"¿por qué crees que este paciente tiene arritmia?"*, te responde *"no sé, me dio la corazonada"*. En medicina, banca o justicia eso **no sirve**: un modelo puede acertar mucho en el laboratorio y fallar catastróficamente en la vida real porque aprendió un atajo tramposo (por ejemplo, reconocer barcos mirando el azul del mar, o negar créditos usando variables escondidas de sexo).

La **Explicabilidad (XAI, *eXplainable Artificial Intelligence*)** es el conjunto de técnicas para **abrir la caja negra** y ver en qué se fijó realmente el modelo.

### 1. El mapa de coordenadas de la Explicabilidad (XAI)

Toda técnica de explicabilidad se clasifica en tres ejes muy sencillos:

| Eje | Extremo A | Extremo B | Analogía cotidiana |
|---|---|---|---|
| **¿Cuándo se explica?** | **Interpretable por diseño (intrínseca)**: el propio modelo es transparente (ej. un árbol de decisión de profundidad 4, una regresión logística). | **Post-hoc (a posteriori)**: entrenas primero una caja negra (CNN, BiLSTM, BERT, XGBoost) y luego aplicas una lupa encima para explicarla (Grad-CAM, SHAP, LIME, Gradientes Integrados). | **Intrínseca** = receta de cocina escrita paso a paso. **Post-hoc** = probar un plato hecho por un chef secreto e intentar deducir qué ingredientes echó. |
| **¿A quién explica?** | **Local**: explica **una sola decisión concreta** (*"¿por qué a María le negaron >50K?"*, *"¿dónde miró la CNN en esta foto de perro?"*). | **Global**: resume cómo piensa el modelo en **todo el dataset** (*"en general, las variables que más pesan son estado civil, edad y educación"*). | **Local** = acta de un juicio individual. **Global** = estadística de todas las sentencias del año. |
| **¿Depende de la arquitectura?** | **Específica del modelo**: aprovecha la estructura interna (Grad-CAM usa mapas conv de CNN; TreeSHAP usa los cortes de los árboles; Atención/Rollout usa matrices Q-K-V de Transformers). | **Agnóstica al modelo**: trata al modelo como una caja cerrada a la que solo le pasas entradas y miras salidas (LIME, Oclusión, importancia por permutación, prueba de borrado). | **Específica** = radiografía hecha a medida de un órgano. **Agnóstica** = tocar distintos botones de una máquina misteriosa para ver qué pasa. |

### 2. Cómo funciona cada técnica de XAI usada en la Práctica 7

1. **Grad-CAM (Visión — CNN)**:
   - **Idea para dummies**: La última capa convolucional de una [[cnn]] produce un mazo de "mini-fotos" llamadas [[mapa-de-caracteristicas]] (aquí 128 mapas de 8×8 píxeles). Cada mapa se enciende con un concepto de alto nivel (un mapa detecta ruedas, otro orejas, otro alas). Grad-CAM pregunta: *"¿cuánto subiría la nota de la clase 'avión' si yo aumentara cada píxel de cada mapa?"* — eso es el **gradiente** $\partial y^c / \partial A^k$.
   - Promedia ese gradiente en los 8×8 píxeles para obtener **un peso $\alpha_k$ por mapa** (si $\alpha_k$ es grande, ese mapa es vital para decir "avión").
   - Combina los 128 mapas multiplicados por sus pesos $\sum_k \alpha_k A^k$, aplica **ReLU** (borra lo negativo porque solo queremos lo que suma *a favor* de esa clase) y agranda el mapa de calor de 8×8 a 32×32 (upsampling bilineal) para pegarlo sobre la foto original.
   - **Dos formas de implementarlo en PyTorch**:
     - *Forma de este notebook* (`mapas_y_logits` + `torch.autograd.grad`): si tú escribiste la CNN, haces que un método devuelva `(mapas, logits)` y le pides a PyTorch el gradiente de los puntajes respecto a `mapas`. ¡Limpísimo y sin fugas!
     - *Forma clásica con hooks* (para modelos preentrenados como ResNet que no quieres reescribir): engachas un `register_forward_hook` en la última conv para guardar `mapas` y un `register_full_backward_hook` para guardar `gradientes`. ¡Ojo! Al terminar siempre debes llamar `hook.remove()` o dejarás hooks acumulados fugando memoria en cada llamada.

2. **Mapa de saliencia / Mapa de gradientes (Visión — CNN)**:
   - **Idea para dummies**: En vez de mirar la última capa conv, calculas el gradiente del puntaje directamente respecto a **cada píxel de entrada** $\left|\partial y^c / \partial x\right|$. Te dice qué píxeles individuales, si los movieses un pelín, cambiarían más la predicción.
   - **Ventaja y pega**: Tiene resolución total (32×32), pero suele verse muy **ruidoso** (como estática de televisor viejo) porque los gradientes crudos oscilan mucho a nivel de píxel individual.

3. **Gradientes Integrados (Series temporales — ECG5000)**:
   - **Idea para dummies**: Imagina que quieres saber cuánto contribuyó cada instante de un electrocardiograma (latido) a que la BiLSTM diga "PVC". Mirar el gradiente solo en el latido final engaña (porque las neuronas pueden estar saturadas, como un acelerador ya pisado a fondo). Entonces inventas una **línea base neutra** (aquí: la línea plana de ceros, sin señal) y caminas en línea recta desde la línea plana hasta el latido real en $m$ pasos pequeños (p. ej. 64 o 200 pasos), midiendo el gradiente en cada paso, promediándolos y multiplicando por $(\text{latido} - \text{referencia})$.
   - **Propiedad mágica (Completitud)**: Si sumas las atribuciones de los 140 instantes, el resultado **es matemáticamente igual** a $\text{puntaje}(\text{latido}) - \text{puntaje}(\text{línea plana})$. En el notebook comprobamos esto numéricamente y cuadra al tercer decimal.

4. **Oclusión (Series temporales — ECG5000)**:
   - **Idea para dummies**: El método más intuitivo del mundo: pasas una "cinta adhesiva" (una ventana de 10 muestras puesta a 0) deslizándola por el electrocardiograma de izquierda a derecha. Si al tapar las muestras 40–50 la probabilidad de "arritmia" se desploma de 0.95 a 0.20, entonces esa ventana era crucial. Es agnóstico al modelo pero más lento porque exige decenas de pasadas *forward*.

5. **Atención `[CLS]` y *Attention Rollout* (Texto — BERT en PubMed)**:
   - **Atención `[CLS]` (última capa)**: BERT clasifica la frase leyendo el vector final del token especial `[CLS]`. Si miras la fila de `[CLS]` en la última capa de [[auto-atencion]], ves a qué palabras miró `[CLS]` al final (promediando las 4 cabezas).
   - **Problema**: Para la capa 4, la información ya rebotó y se mezcló entre palabras en las capas 1, 2 y 3 (como un teléfono descompuesto). Además, cada bloque Transformer tiene una **conexión residual** ($x + \text{Atención}(x)$, ver [[layer-norm-y-residuales]]): la mitad de la señal pasa directo sin mezclarse.
   - ***Attention Rollout***: Simula el flujo completo desde la capa 1 hasta la 4 multiplicando las matrices de atención de todas las capas, pero **sumando la matriz identidad $I$** en cada capa ($0.5\,A_l + 0.5\,I$) y renormalizando filas para representar el camino residual. Así sigues el rastro real de qué palabra original terminó alimentando a `[CLS]`.

6. **LIME (*Local Interpretable Model-agnostic Explanations*) (Texto y Tabular)**:
   - **Idea para dummies**: Quieres explicar por qué un modelo complejo (BERT o XGBoost) dio cierta respuesta para **un** ejemplo. LIME genera cientos o miles de "clones ligeramente rotos" de ese ejemplo (en texto, borrando palabras al azar; en tabular, perturbando valores alrededor de la persona), le pregunta al modelo original qué predice en cada clon, y ajusta una **regresión lineal sencilla** pesando más los clones parecidos al original. Los coeficientes de esa recta local te dicen qué empujó a favor y qué en contra.
   - **Ventaja y pega**: Funciona con *cualquier* modelo (caja negra total), pero es **lento** (hace cientos/miles de inferencias por ejemplo) y **estocástico** (si cambias la semilla o usas pocas muestras, la explicación puede variar ligeramente).

7. **SHAP (*SHapley Additive exPlanations*) (Tabular — XGBoost en Adult)**:
   - **Idea para dummies**: Viene de la **teoría de juegos cooperativos** (Lloyd Shapley, Premio Nobel). Imagina que un equipo de 12 jugadores (edad, educación, estado civil, sexo...) gana un premio (la diferencia entre la predicción de esta persona y la predicción promedio de todo el censo). ¿Cómo repartes el premio de forma 100 % justa? Calculas cuánto aporta cada jugador al entrar en **todas las coaliciones posibles** de los demás jugadores y promedias.
   - **TreeSHAP (`TreeExplainer`)**: Calcular todas las coaliciones sería exponencial ($2^{12}$ o $2^{100}$), imposible en general; pero para modelos de árboles (Random Forest, XGBoost) existe un algoritmo **exacto y rapidísimo** que explota la estructura del árbol.
   - **Propiedad de aditividad**: $\text{valor base} + \sum \text{SHAP}_j = \text{predicción exacta (en log-odds)}$.

8. **Contrafactuales y Equidad (*Fairness*) (Tabular — Adult)**:
   - **Contrafactual**: Pregunta *"¿qué pasaría si esta misma persona fuese exactamente igual en todo, pero cambiara solo un atributo (ej. mujer → hombre)?"*. Si la probabilidad de ganar >50K salta, el modelo depende directamente de ese atributo.
   - **Métricas de equidad**:
     - **Paridad demográfica**: que la *tasa de selección* (porcentaje al que el modelo predice `>50K`) sea igual en hombres y mujeres.
     - **Igualdad de oportunidades**: que el **TPR** (*True Positive Rate* o *recall*: de quienes realmente ganan `>50K`, a qué porcentaje el modelo se lo reconoce) sea igual en ambos grupos.
   - **Trampa clásica — "Ceguera al atributo" y variables proxy**: Si borras las columnas `sexo` y `raza` para hacer un modelo "ciego", **el sesgo NO desaparece**. ¿Por qué? Porque otras columnas como `relacion` (`Husband` / `Wife`), `estado_civil`, `ocupacion` y `horas_semana` actúan como **variables proxy** (chivatos) que delatan el sexo de la persona y permiten al modelo reconstruir casi el mismo sesgo por detrás.

9. **Prueba de borrado (*Deletion test* / Fidelidad) (Común a los 4 dominios)**:
   - **Idea para dummies**: ¿Cómo sabemos si una explicación es **fiel** al modelo y no un dibujo bonito que engaña al ojo humano? Aplicamos el test del ácido: cogemos lo que el método dice que es "más importante" (el top 10–20 % de píxeles, el top 10–20 % de instantes del ECG, las 3 palabras top o los 3 atributos top), lo **borramos** (lo sustituimos por un valor neutro: gris medio, línea plana 0, palabra eliminada o mediana/moda) y medimos **cuánto cae la probabilidad de la clase predicha**.
   - Luego repetimos borrando **la misma cantidad al azar**.
   - **Lectura**: Si la caída borrando lo que dice la explicación es **mucho mayor** que borrando al azar, la explicación es **fiel** (señaló cosas que el modelo de verdad usaba). Si la caída es igual o menor que al azar, la explicación es **humo / placebo**.

### 3. Conceptos técnicos clave usados en P7 (sin wikilink propio en el índice)

- **BatchNorm2d (`nn.BatchNorm2d`)**: Normaliza las activaciones de cada canal dentro de cada mini-lote para que tengan media ~0 y varianza ~1 (y luego aplica una escala $\gamma$ y desplazamiento $\beta$ aprendibles). Estabiliza y acelera mucho el entrenamiento de la CNN y evita que las activaciones se disparen o se apaguen. *Crucial*: en `train()` usa media/varianza del lote; en `eval()` usa medias/varianzas acumuladas.
- **Global Average Pooling (GAP)**: En vez de aplanar un tensor `(N, 128, 8, 8)` en 8 192 números y poner una capa densa gigantesca que sobreajusta, promedia cada mapa de 8×8 en **un solo número** (`mapas.mean(dim=(2, 3))`, equivalente a `nn.AdaptiveAvgPool2d(1)`), dejando un vector de solo 128 valores. Reduce drásticamente los parámetros y además hace que cada canal de `bloque3` sea directamente un "detector de concepto" ideal para Grad-CAM.
- **ROC-AUC**: Área bajo la curva ROC (que enfrenta la Tasa de Verdaderos Positivos TPR contra la Tasa de Falsos Positivos FPR moviendo el umbral de decisión de 0 a 1). Mide **qué tan bien ordena el modelo las probabilidades** (1.0 = separación perfecta, 0.5 = moneda al aire). Es inmune al umbral fijo 0.5 y al desbalance; en multiclase se calcula *One-vs-Rest* (`ovr`) y se promedia entre clases (`macro`).
- **TF-IDF (*Term Frequency – Inverse Document Frequency*)**: Convierte un texto en un vector de números donde cada palabra (o par de palabras = bigrama) recibe un peso alto si aparece mucho en esa frase (**TF**) pero es rara en el resto del corpus (**IDF**). Así palabras genéricas como *"the"* o *"patients"* pesan poco, y palabras diagnósticas como *"randomized"* o *"p < 0.05"* pesan mucho.
- **Árbol de decisión, Random Forest y XGBoost**:
  - **Árbol de decisión**: Hace preguntas encadenadas tipo *"¿estado_civil == casado? → ¿anios_educacion > 12?"*. Súper legible si es bajito (profundidad 4), pero si crece mucho sobreajusta.
  - **Random Forest (*bagging*)**: Entrena 300 árboles independientes en paralelo, cada uno con una muestra aleatoria de filas y columnas, y promedia sus votos. Reduce mucho la varianza y casi no sobreajusta.
  - **XGBoost (*gradient boosting*)**: Entrena árboles **en serie** (uno detrás de otro); cada árbol nuevo intenta corregir los errores residuales que dejaron los árboles anteriores, dando pasos pequeños (`learning_rate=0.05`). Es el rey clásico en datos tabulares, pero pierde transparencia y requiere SHAP para explicarse.
- **El detalle técnico de `torch.backends.cudnn.flags(enabled=False)`**: En GPU con CUDA, la implementación ultrarrápida de LSTM en la librería cuDNN de NVIDIA **prohíbe hacer `backward()` / `autograd.grad()` cuando el modelo está en modo `eval()`** (lanza `RuntimeError: cudnn RNN backward can only be called in training mode`). Al calcular Gradientes Integrados necesitamos que el modelo esté en `eval()` (para congelar el [[dropout]] y que las salidas sean deterministas), pero a la vez necesitamos gradientes respecto a la entrada. Desactivar cuDNN temporalmente con ese bloque `with` obliga a PyTorch a usar su implementación nativa en GPU que sí permite calcular gradientes en `eval()`.

---

# Bloque 0 — Configuración del entorno y piezas comunes

## Celda de código #1 — Imports, rutas, semillas y detección de dispositivo (Celda 3 del notebook)

**¿Qué hace esta celda en cristiano?**
Prepara toda la caja de herramientas del proyecto: crea las carpetas `datos/` y `salidas/`, lee la bandera de modo rápido (`PRACTICA7_PRUEBA`), importa las librerías de los cuatro dominios (PyTorch, Transformers, scikit-learn, XGBoost, SHAP y LIME), fija la semilla `42` para reproducibilidad y detecta si hay GPU disponible.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `import os` | Importa el módulo del sistema operativo para manejar rutas de carpetas y variables de entorno. |
| 2 | `import sys` | Importa utilidades del intérprete de Python (versión, sistema, rutas de módulos). |
| 3 | `import time` | Permite cronometrar cuánto tarda cada entrenamiento o cálculo de explicabilidad (`time.time()`). |
| 4 | `import copy` | Permite hacer copias profundas (`copy.deepcopy`) para guardar los mejores pesos de un modelo sin que se sobrescriban después. |
| 5 | `import re` | Módulo de expresiones regulares para manipulación de texto si hiciera falta. |
| 6 | `import zipfile` | Permite abrir archivos `.zip` (los usaremos para leer `ECG5000.zip` y `adult.zip` sin descomprimir manualmente). |
| 7 | `import urllib.request` | Permite descargar datasets de internet directamente desde Python si aún no están en disco. |
| 8 | `import warnings` | Permite silenciar advertencias molestas de librerías que ensucian la salida del notebook. |
| 10 | `MODO_PRUEBA = os.environ.get("PRACTICA7_PRUEBA") == "1"` | Comprueba si existe la variable de entorno `PRACTICA7_PRUEBA="1"`. Si es `True`, el notebook corre una versión mini (pocos datos y 1 época) para verificar que no hay errores antes del entrenamiento real. |
| 11 | `DIR_DATOS = "datos"` | Define el nombre de la carpeta donde se guardarán los datasets descargados. |
| 12 | `DIR_SALIDAS = "salidas"` | Define la carpeta donde se guardarán modelos entrenados (`.pt`), historiales (`.csv`) y gráficas (`.png`). |
| 13 | `os.makedirs(DIR_DATOS, exist_ok=True)` | Crea la carpeta `datos` si no existe; `exist_ok=True` evita que lance error si ya existe. |
| 14 | `os.makedirs(DIR_SALIDAS, exist_ok=True)` | Crea la carpeta `salidas` si no existe. |
| 15 | `os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"` | En Windows, Hugging Face suele soltar un aviso largo sobre enlaces simbólicos; esta variable lo apaga. |
| 16 | `warnings.filterwarnings("ignore", category=FutureWarning)` | Oculta avisos de cambios futuros (`FutureWarning`) de pandas/sklearn/SHAP para mantener la consola limpia. |
| 18 | `import numpy as np` | Librería base de cálculo numérico con arreglos multidimensionales. |
| 19 | `import pandas as pd` | Librería para tablas de datos (`DataFrame`), agrupaciones y CSV. |
| 20 | `import matplotlib.pyplot as plt` | Librería de gráficos (curvas, matrices de confusión, mapas de calor). |
| 22 | `import torch` | Framework [[pytorch]] para redes neuronales y diferenciación automática (`autograd`). |
| 23 | `from torch import nn` | Submódulo con bloques de redes neuronales (`Linear`, `Conv2d`, `LSTM`, `BatchNorm2d`, `CrossEntropyLoss`). |
| 24 | `import torch.nn.functional as F` | Funciones sin estado de PyTorch (`F.max_pool2d`, `F.pad`, `F.interpolate`, `F.cross_entropy`). |
| 25 | `import torchvision` | Paquete de visión de PyTorch; aquí se usa para descargar CIFAR-10 automáticamente. |
| 27 | `import transformers` | Librería de Hugging Face para modelos [[transformer]] preentrenados (BERT). |
| 28 | `from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup` | Importa el cargador automático de tokenizador, el modelo BERT con cabeza de clasificación y el planificador lineal de tasa de aprendizaje con calentamiento (*warmup*). |
| 30 | `import sklearn` | Librería `scikit-learn` para modelos clásicos, preprocesamiento y métricas. |
| 31 | `from sklearn.compose import ColumnTransformer` | Permite aplicar distintas transformaciones a columnas numéricas y categóricas ([[column-transformer]]). |
| 32 | `from sklearn.preprocessing import OneHotEncoder, StandardScaler` | Importa [[one-hot-encoding]] y [[estandarizacion-z-score]]. |
| 33 | `from sklearn.pipeline import Pipeline` | Permite encadenar preprocesamiento y modelo sin [[fuga-de-informacion]] ([[pipeline]]). |
| 34 | `from sklearn.model_selection import train_test_split` | Función para dividir datos en entrenamiento/validación/prueba ([[train-test-split]]). |
| 35 | `from sklearn.linear_model import LogisticRegression` | Modelo lineal interpretable de clasificación usado como línea base en ECG, PubMed y Adult. |
| 36 | `from sklearn.tree import DecisionTreeClassifier, plot_tree` | Árbol de decisión interpretable y su función para dibujarlo con reglas. |
| 37 | `from sklearn.ensemble import RandomForestClassifier` | Bosque aleatorio (ensamble de árboles en paralelo). |
| 38 | `from sklearn.feature_extraction.text import TfidfVectorizer` | Convierte frases en matrices numéricas TF-IDF de palabras y bigramas. |
| 39 | `from sklearn.inspection import permutation_importance` | Calcula la importancia de cada variable barajando sus valores y midiendo cuánto cae la métrica. |
| 40 | `from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, recall_score, precision_score,` | Importa métricas de evaluación de clasificación ([[metricas-de-clasificacion]]). |
| 41 | `                             confusion_matrix, ConfusionMatrixDisplay, classification_report, RocCurveDisplay)` | Continuación: importa matriz de confusión ([[matriz-de-confusion]]), reporte por clase y graficador de curva ROC. |
| 43 | `import xgboost` | Importa la librería XGBoost (Gradient Boosting sobre árboles). |
| 44 | `from xgboost import XGBClassifier` | Clasificador de XGBoost con API estilo scikit-learn. |
| 45 | `import shap` | Librería SHAP para valores de Shapley (`TreeExplainer`, gráficos `beeswarm` y `waterfall`). |
| 46 | `import lime` | Librería LIME para explicaciones locales agnósticas al modelo. |
| 47 | `from lime.lime_text import LimeTextExplainer` | Explicador LIME específico para texto (borrando palabras). |
| 48 | `from lime.lime_tabular import LimeTabularExplainer` | Explicador LIME específico para tablas (perturbando filas). |
| 50 | `COLOR_AZUL = "#2a78d6"` | Constante hexadecimal de color azul para mantener una paleta coherente en todos los gráficos. |
| 51 | `COLOR_NARANJA = "#eb6834"` | Constante hexadecimal de color naranja. |
| 52 | `COLOR_GRIS = "#7f7f7f"` | Constante hexadecimal de color gris (usado para referencias o azar). |
| 53 | `COLOR_VERDE = "#2ca02c"` | Constante hexadecimal de color verde. |
| 54 | `COLOR_ROJO = "#d62728"` | Constante hexadecimal de color rojo. |
| 55 | `SEMILLA = 42` | Semilla aleatoria fija para que particiones, inicializaciones y muestras sean reproducibles. |
| 56 | `np.random.seed(SEMILLA)` | Fija la semilla global de NumPy. |
| 57 | `torch.manual_seed(SEMILLA)` | Fija la semilla de PyTorch (CPU y, en versiones modernas, también ayuda a reproducibilidad base). |
| 59 | `print("PyTorch:", torch.__version__, "\| torchvision:", torchvision.__version__, "\| transformers:", transformers.__version__)` | Muestra en pantalla las versiones de los frameworks de deep learning (clave para reproducibilidad). |
| 60 | `print("scikit-learn:", sklearn.__version__, "\| XGBoost:", xgboost.__version__, "\| SHAP:", shap.__version__,` | Muestra versiones de las librerías tabulares y de XAI. |
| 61 | `      "\| LIME:", lime.__version__ if hasattr(lime, "__version__") else "instalado")` | Algunas versiones de `lime` no traen atributo `__version__`; `hasattr` evita un `AttributeError`. |
| 62 | `dispositivo = "cuda" if torch.cuda.is_available() else "cpu"` | Elige `"cuda"` (GPU NVIDIA) si está disponible y, si no, cae a `"cpu"`. |
| 63 | `if dispositivo == "cuda":` | Si hay GPU disponible... |
| 64 | `    print("Dispositivo: GPU", torch.cuda.get_device_name(0), "\| MODO_PRUEBA =", MODO_PRUEBA)` | Imprime el modelo exacto de la tarjeta gráfica y si estamos en modo prueba. |
| 65 | `else:` | Si no hay GPU... |
| 66 | `    print("Dispositivo: CPU con", torch.get_num_threads(), "hilos \| MODO_PRUEBA =", MODO_PRUEBA)` | Imprime cuántos hilos de CPU usará PyTorch y el estado de `MODO_PRUEBA`. |

### Conceptos y generalidades
- Reproducibilidad mediante semillas (`SEMILLA = 42`), portabilidad hardware (`cuda`/`cpu`) y modo *smoke test* (`MODO_PRUEBA`) para validar el pipeline completo en segundos antes de una ejecución larga.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `np.random.seed(SEMILLA)` y `torch.manual_seed(SEMILLA)`?**
   Cada vez que ejecutes el notebook cambiarían la inicialización de pesos, el barajado de lotes y los subconjuntos aleatorios (por ejemplo, las muestras de LIME o la selección de personas en SHAP), haciendo imposible comparar dos experimentos de forma justa.
2. **¿Qué pasa si ejecutamos con `PRACTICA7_PRUEBA=1` y presentamos esas métricas en el informe?**
   Sería un desastre: `MODO_PRUEBA=True` recorta datasets (3 000 fotos en CIFAR, 2 000 frases en BERT, 4 000 filas en Adult) y entrena solo 1 época. Sirve únicamente para verificar que el código no explota, nunca para sacar conclusiones científicas.

---

## Celda de código #2 — Utilidades comunes: métricas, entrenamiento PyTorch, gráficas y prueba de borrado (Celda 5 del notebook)

**¿Qué hace esta celda en cristiano?**
Define el "motor compartido" de toda la práctica: funciones para calcular `accuracy` + `F1 macro` + `ROC-AUC`, guardar resultados en una tabla global, predecir probabilidades por lotes, entrenar modelos PyTorch con *early stopping* y caché en disco, graficar curvas de aprendizaje y ejecutar la **prueba de borrado** común para medir la fidelidad de cualquier explicación.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `resultados = []` | Lista vacía donde cada modelo evaluado en prueba agregará un diccionario con sus métricas para la tabla final (Parte E). |
| 4 | `def metricas(y_real, probabilidades):` | Define la función estándar de evaluación a partir de etiquetas reales y la matriz de probabilidades `(N, C)`. |
| 5 | `    y_predicho = probabilidades.argmax(axis=1)` | Toma para cada ejemplo la clase con probabilidad más alta (`argmax` a lo largo de las columnas). |
| 6 | `    exactitud = accuracy_score(y_real, y_predicho)` | Calcula el porcentaje total de aciertos (`accuracy`). |
| 7 | `    f1 = f1_score(y_real, y_predicho, average="macro")` | Calcula el F1 de cada clase y hace el promedio simple (`macro`), dando igual peso a clases raras y frecuentes. |
| 8 | `    if probabilidades.shape[1] == 2:` | Comprueba si es clasificación binaria (2 columnas de probabilidad, como en Adult). |
| 9 | `        auc = roc_auc_score(y_real, probabilidades[:, 1])` | En binario, `roc_auc_score` espera solo la probabilidad de la clase positiva (columna 1). |
| 10 | `    else:` | Si hay más de 2 clases (CIFAR-10, ECG5000, PubMed)... |
| 11 | `        auc = roc_auc_score(y_real, probabilidades, multi_class="ovr", average="macro")` | Calcula una curva ROC de cada clase contra el resto (*One-vs-Rest*) y promedia sus áreas. |
| 12 | `    return exactitud, f1, auc` | Devuelve las tres métricas pedidas. |
| 15 | `def registrar(dominio, modelo, y_real, probabilidades, segundos):` | Función envoltorio que evalúa un modelo, guarda la fila en `resultados` e imprime un resumen. |
| 16 | `    exactitud, f1, auc = metricas(y_real, probabilidades)` | Llama a `metricas` para obtener los tres valores. |
| 17 | `    resultados.append({"dominio": dominio, "modelo": modelo, "accuracy": exactitud, "f1_macro": f1,` | Añade un diccionario a la lista global `resultados` con dominio, nombre y métricas. |
| 18 | `                       "roc_auc": auc, "minutos_entrenamiento": segundos / 60})` | Incluye el ROC-AUC y convierte los segundos a minutos. |
| 19 | `    print(modelo, "-> accuracy:", round(exactitud, 4), "\| F1 macro:", round(f1, 4), "\| ROC-AUC:", round(auc, 4))` | Imprime en consola un renglón limpio con 4 decimales. |
| 22 | `def predecir_probabilidades(modelo, X, tamano_lote=512):` | Obtiene probabilidades de un modelo PyTorch sobre un dataset entero por lotes (para no llenar la RAM/VRAM). |
| 23 | `    modelo.eval()` | Pone el modelo en modo evaluación: apaga [[dropout]] y fija las estadísticas de BatchNorm. |
| 24 | `    X = torch.as_tensor(X, dtype=torch.float32)` | Convierte el arreglo de NumPy en tensor `float32` de PyTorch sin copiar memoria si no hace falta. |
| 25 | `    partes = []` | Lista donde iremos acumulando las probabilidades de cada lote. |
| 26 | `    with torch.no_grad():` | Desactiva el cálculo de gradientes: ahorra mucha memoria y acelera la inferencia. |
| 27 | `        for inicio in range(0, len(X), tamano_lote):` | Recorre `X` en bloques de 512 ejemplos. |
| 28 | `            lote = X[inicio:inicio + tamano_lote].to(dispositivo)` | Extrae un lote y lo mueve a GPU (o CPU). |
| 29 | `            partes.append(torch.softmax(modelo(lote), dim=1).cpu())` | Pasa el lote por la red para obtener *logits*, aplica `softmax` por fila para convertirlos en probabilidades que suman 1 y baja el resultado a CPU. |
| 30 | `    return torch.cat(partes).numpy()` | Une todos los lotes verticalmente y devuelve un arreglo de NumPy `(N, C)`. |
| 33 | `def entrenar_pytorch(modelo, nombre, X_train, y_train, X_val, y_val, epocas, tasa_aprendizaje, tamano_lote,` | Define el bucle genérico de entrenamiento para redes PyTorch (usado por MLP, CNN y BiLSTM). |
| 34 | `                     paciencia=4, pesos_clase=None, aumentar=None, recorte_gradiente=None):` | Parámetros opcionales: paciencia de [[early-stopping]], [[pesos-de-clase]], función de [[aumento-de-datos]] y recorte de gradientes. |
| 35 | `    ruta_modelo = os.path.join(DIR_SALIDAS, "modelo_" + nombre + ".pt")` | Construye la ruta del archivo donde se guardarán los pesos aprendidos. |
| 36 | `    ruta_historial = os.path.join(DIR_SALIDAS, "historial_" + nombre + ".csv")` | Construye la ruta del CSV con la pérdida y exactitud de cada época. |
| 37 | `    if os.path.exists(ruta_modelo) and os.path.exists(ruta_historial):` | Sistema de caché: si el modelo ya se entrenó antes y ambos archivos existen en disco... |
| 38 | `        modelo.load_state_dict(torch.load(ruta_modelo, map_location="cpu"))` | Carga los pesos guardados mapeándolos primero a CPU (evita fallos si se entrenó en GPU y se abre en CPU). |
| 39 | `        historial = pd.read_csv(ruta_historial)` | Carga la tabla de métricas por época desde el CSV. |
| 40 | `        print("Modelo", nombre, "ya entrenado: se carga de", ruta_modelo)` | Avisa al usuario que se ahorró el reentrenamiento. |
| 41 | `        return modelo.to(dispositivo), historial` | Mueve el modelo al dispositivo actual y devuelve modelo + historial inmediatamente. |
| 42 | `    modelo = modelo.to(dispositivo)` | Si toca entrenar desde cero, mueve el modelo a GPU/CPU. |
| 44 | `    X_train = torch.as_tensor(X_train, dtype=torch.float32)` | Convierte las entradas de entrenamiento a tensor flotante. |
| 45 | `    y_train = torch.as_tensor(y_train, dtype=torch.long)` | Convierte las etiquetas a enteros de 64 bits (`long`), que es lo que exige `CrossEntropyLoss`. |
| 46 | `    X_val = torch.as_tensor(X_val, dtype=torch.float32)` | Convierte las entradas de validación a tensor flotante. |
| 47 | `    y_val = torch.as_tensor(y_val, dtype=torch.long)` | Convierte las etiquetas de validación a enteros `long`. |
| 48 | `    if pesos_clase is not None:` | Si el problema tiene [[desbalance-de-clases]] y pasamos pesos por clase... |
| 49 | `        pesos_clase = torch.as_tensor(pesos_clase, dtype=torch.float32).to(dispositivo)` | Convierte los pesos a tensor `float32` y los envía al mismo dispositivo que la pérdida. |
| 50 | `    funcion_perdida = nn.CrossEntropyLoss(weight=pesos_clase)` | Crea la [[funcion-de-perdida]] de entropía cruzada (combina `log_softmax` + pérdida negativa logarítmica, ponderando clases raras si hay `pesos_clase`). |
| 51 | `    optimizador = torch.optim.Adam(modelo.parameters(), lr=tasa_aprendizaje)` | Crea el [[optimizador-adam]] con la tasa de aprendizaje indicada. |
| 52 | `    generador = torch.Generator().manual_seed(SEMILLA)` | Crea un generador aleatorio local y reproducible para barajar los lotes en cada época. |
| 54 | `    filas = []` | Acumulará un diccionario con las métricas de cada época. |
| 55 | `    mejor_perdida = float("inf")` | Inicializa la mejor pérdida de validación en infinito para que la época 1 siempre mejore. |
| 56 | `    mejores_pesos = None` | Aquí guardaremos una copia de los pesos del modelo en su mejor época. |
| 57 | `    epocas_sin_mejora = 0` | Contador de cuántas épocas seguidas han pasado sin mejorar `val_loss`. |
| 58 | `    for epoca in range(1, epocas + 1):` | Bucle principal por cada época ([[epocas-y-lotes]]). |
| 59 | `        inicio = time.time()` | Marca la hora de inicio de esta época para medir su duración. |
| 60 | `        modelo.train()` | Activa modo entrenamiento (enciende Dropout y actualiza estadísticas de BatchNorm). |
| 61 | `        orden = torch.randperm(len(y_train), generator=generador)` | Genera una permutación aleatoria de índices para barajar los datos de entrenamiento en esta época. |
| 62 | `        suma_perdida = 0.0` | Acumulador de pérdida ponderada por tamaño de lote. |
| 63 | `        aciertos = 0` | Contador de predicciones correctas en entrenamiento. |
| 64 | `        for posicion in range(0, len(orden), tamano_lote):` | Recorre el entrenamiento en mini-lotes de tamaño `tamano_lote`. |
| 65 | `            indices = orden[posicion:posicion + tamano_lote]` | Selecciona los índices del mini-lote actual. |
| 66 | `            x = X_train[indices]` | Toma las entradas de este mini-lote (aún en CPU). |
| 67 | `            y = y_train[indices].to(dispositivo)` | Toma las etiquetas y las mueve a GPU/CPU. |
| 68 | `            if aumentar is not None:` | Si pasamos una función de aumento de datos (en CIFAR para la CNN)... |
| 69 | `                x = aumentar(x)` | Aplica volteo/recorte aleatorio al mini-lote al vuelo (solo en train, jamás en val). |
| 70 | `            x = x.to(dispositivo)` | Envía el mini-lote (ya aumentado si aplica) al dispositivo de cómputo. |
| 71 | `            optimizador.zero_grad()` | Borra los gradientes acumulados del lote anterior (si se olvida, se sumarían y todo se corrompe). |
| 72 | `            logits = modelo(x)` | Pasada *forward*: obtiene las puntuaciones crudas (*logits*) por clase. |
| 73 | `            perdida = funcion_perdida(logits, y)` | Calcula qué tan equivocada estuvo la red en este lote. |
| 74 | `            perdida.backward()` | Retropropagación: calcula el gradiente de la pérdida respecto a cada parámetro. |
| 75 | `            if recorte_gradiente is not None:` | Si activamos *gradient clipping* (vital en RNN/LSTM contra [[gradiente-desvaneciente]] / explosivo)... |
| 76 | `                nn.utils.clip_grad_norm_(modelo.parameters(), recorte_gradiente)` | Reescalar el vector global de gradientes si su norma supera `recorte_gradiente` (ej. 1.0). |
| 77 | `            optimizador.step()` | Actualiza todos los pesos usando los gradientes calculados ([[descenso-del-gradiente]]). |
| 78 | `            suma_perdida = suma_perdida + perdida.item() * len(y)` | Acumula la pérdida total del lote (multiplica por `len(y)` porque el último lote puede ser más pequeño). |
| 79 | `            aciertos = aciertos + (logits.argmax(dim=1) == y).sum().item()` | Cuenta cuántos aciertos hubo en este lote y los suma. |
| 81 | `        modelo.eval()` | Termina entrenamiento de la época; pasa a modo evaluación para medir en validación. |
| 82 | `        suma_val = 0.0` | Acumulador de pérdida en el [[conjunto-de-validacion]]. |
| 83 | `        aciertos_val = 0` | Acumulador de aciertos en validación. |
| 84 | `        with torch.no_grad():` | Desactiva autograd durante la validación para ahorrar memoria y tiempo. |
| 85 | `            for posicion in range(0, len(y_val), 1024):` | Evalúa la validación en lotes grandes de 1024. |
| 86 | `                logits = modelo(X_val[posicion:posicion + 1024].to(dispositivo))` | Calcula logits de validación sin aumento de datos. |
| 87 | `                y = y_val[posicion:posicion + 1024].to(dispositivo)` | Mueve las etiquetas de validación del lote al dispositivo. |
| 88 | `                suma_val = suma_val + funcion_perdida(logits, y).item() * len(y)` | Acumula la pérdida ponderada por el tamaño real del lote. |
| 89 | `                aciertos_val = aciertos_val + (logits.argmax(dim=1) == y).sum().item()` | Cuenta aciertos en este lote de validación. |
| 90 | `        fila = {"epoca": epoca, "loss": suma_perdida / len(y_train), "accuracy": aciertos / len(y_train),` | Construye el diccionario de resumen de la época (promedios exactos de train). |
| 91 | `                "val_loss": suma_val / len(y_val), "val_accuracy": aciertos_val / len(y_val),` | Añade pérdida y exactitud medias en validación. |
| 92 | `                "segundos": time.time() - inicio}` | Añade el tiempo en segundos que tardó la época. |
| 93 | `        filas.append(fila)` | Guarda la fila en la lista del historial. |
| 94 | `        print("Época", epoca, "\| loss", round(fila["loss"], 4), "\| acc", round(fila["accuracy"], 4),` | Imprime el progreso de entrenamiento de esta época. |
| 95 | `              "\| val_loss", round(fila["val_loss"], 4), "\| val_acc", round(fila["val_accuracy"], 4),` | Imprime las métricas de validación para vigilar [[sobreajuste]]. |
| 96 | `              "\|", round(fila["segundos"]), "s")` | Imprime los segundos empleados. |
| 97 | `        if fila["val_loss"] < mejor_perdida:` | ¿Esta época rompió el récord de menor pérdida en validación? |
| 98 | `            mejor_perdida = fila["val_loss"]` | Actualiza el récord. |
| 99 | `            mejores_pesos = copy.deepcopy(modelo.state_dict())` | Hace una copia independiente (profunda) de los pesos en memoria. |
| 100 | `            epocas_sin_mejora = 0` | Resetea a 0 el contador de paciencia. |
| 101 | `        else:` | Si la pérdida de validación NO mejoró... |
| 102 | `            epocas_sin_mejora = epocas_sin_mejora + 1` | Suma 1 época sin mejora. |
| 103 | `            if epocas_sin_mejora >= paciencia:` | Si ya alcanzamos el límite de paciencia... |
| 104 | `                print("Early stopping: la pérdida de validación no mejora hace", paciencia, "épocas")` | Avisa que detenemos el entrenamiento para evitar sobreajuste. |
| 105 | `                break` | Sale del bucle de épocas. |
| 106 | `    modelo.load_state_dict(mejores_pesos)` | Restaura los pesos de la **mejor** época (no los de la última, que ya podrían estar sobreajustados). |
| 107 | `    historial = pd.DataFrame(filas)` | Convierte el historial en un `DataFrame` de pandas. |
| 108 | `    torch.save(modelo.state_dict(), ruta_modelo)` | Guarda los mejores pesos en disco para futuras ejecuciones. |
| 109 | `    historial.to_csv(ruta_historial, index=False)` | Guarda el historial en CSV sin columna de índice extra. |
| 110 | `    return modelo, historial` | Devuelve el modelo ya restaurado y su tabla de historial. |
| 113 | `def graficar_historial(historiales, titulo):` | Grafica las [[curvas-de-aprendizaje]] (pérdida y accuracy) de uno o varios modelos. |
| 114 | `    # historiales: diccionario nombre -> DataFrame con loss, val_loss, accuracy, val_accuracy` | Comentario que documenta el formato esperado del argumento `historiales`. |
| 115 | `    figura, ejes = plt.subplots(1, 2, figsize=(13, 3.8))` | Crea una figura con 2 paneles lado a lado: izquierda pérdida, derecha accuracy. |
| 116 | `    colores = [COLOR_AZUL, COLOR_NARANJA, COLOR_VERDE, COLOR_ROJO]` | Paleta de colores para distinguir distintos modelos en el mismo gráfico. |
| 117 | `    posicion = 0` | Índice manual para ir rotando por la lista `colores`. |
| 118 | `    for nombre in historiales:` | Itera sobre cada modelo del diccionario. |
| 119 | `        historial = historiales[nombre]` | Extrae el DataFrame de ese modelo. |
| 120 | `        color = colores[posicion % len(colores)]` | Selecciona su color de forma cíclica (sin salir de rango). |
| 121 | `        ejes[0].plot(historial["epoca"], historial["loss"], color=color, linestyle="--", label=nombre + " train")` | Dibuja la pérdida de entrenamiento en línea discontinua (`--`). |
| 122 | `        ejes[0].plot(historial["epoca"], historial["val_loss"], color=color, label=nombre + " val")` | Dibuja la pérdida de validación en línea continua. |
| 123 | `        ejes[1].plot(historial["epoca"], historial["accuracy"], color=color, linestyle="--", label=nombre + " train")` | Dibuja el accuracy de entrenamiento en el panel derecho (`--`). |
| 124 | `        ejes[1].plot(historial["epoca"], historial["val_accuracy"], color=color, label=nombre + " val")` | Dibuja el accuracy de validación en línea continua. |
| 125 | `        posicion = posicion + 1` | Avanza al siguiente color. |
| 126 | `    ejes[0].set_title(titulo + " — pérdida")` | Título del panel de pérdida. |
| 127 | `    ejes[1].set_title(titulo + " — accuracy")` | Título del panel de accuracy. |
| 128 | `    for eje in ejes:` | Recorre ambos paneles para configuraciones comunes. |
| 129 | `        eje.set_xlabel("Época")` | Etiqueta del eje X. |
| 130 | `        eje.legend(fontsize=8)` | Muestra la leyenda con letra pequeña para no tapar las curvas. |
| 131 | `    plt.tight_layout()` | Ajusta automáticamente los márgenes para que nada se solape. |
| 132 | `    plt.show()` | Renderiza el gráfico en el notebook. |
| 135 | `def prueba_de_borrado(funcion_probabilidad, entradas, clases, importancias, borrar, fraccion, repeticiones_azar=3):` | Implementa el test común de **fidelidad** (prueba de borrado) válido para imágenes, series y tablas. |
| 136 | `    # funcion_probabilidad(entradas) -> probabilidades (N, clases)` | Documenta el contrato del callback que predice probabilidades. |
| 137 | `    # importancias: (N, elementos); borrar(entradas, mascara) pone en "neutro" los elementos con mascara True` | Documenta cómo llegan las importancias y qué hace la función `borrar`. |
| 138 | `    generador = np.random.RandomState(SEMILLA)` | Crea un generador aleatorio reproducible para el borrado al azar. |
| 139 | `    cantidad, elementos = importancias.shape` | Extrae cuántos ejemplos (`N`) y cuántos elementos explicables tiene cada ejemplo (píxeles, instantes o columnas). |
| 140 | `    a_borrar = max(1, int(round(elementos * fraccion)))` | Calcula cuántos elementos exactos borrar según `fraccion` (garantizando al menos 1). |
| 141 | `    filas = np.arange(cantidad)` | Arreglo `[0, 1, ..., N-1]` para indexar la clase de cada fila de golpe. |
| 142 | `    p_original = funcion_probabilidad(entradas)[filas, clases]` | Probabilidad original asignada por el modelo a la clase elegida en cada ejemplo antes de tocar nada. |
| 144 | `    orden = np.argsort(-importancias, axis=1)` | Ordena los índices de cada ejemplo de **mayor a menor** importancia (el signo `-` invierte `argsort`). |
| 145 | `    mascara = np.zeros((cantidad, elementos), dtype=bool)` | Crea una matriz booleana de ceros (`False`) que indicará qué borrar. |
| 146 | `    for i in range(cantidad):` | Para cada ejemplo `i`... |
| 147 | `        mascara[i, orden[i, :a_borrar]] = True` | Marca como `True` exactamente los `a_borrar` elementos más importantes según la explicación. |
| 148 | `    p_explicacion = funcion_probabilidad(borrar(entradas, mascara))[filas, clases]` | Borra esos elementos y vuelve a medir la probabilidad de la clase original. |
| 150 | `    caidas_azar = []` | Lista para guardar la caída media en cada repetición aleatoria. |
| 151 | `    for repeticion in range(repeticiones_azar):` | Repite 3 veces el borrado al azar para reducir el ruido de la suerte. |
| 152 | `        mascara_azar = np.zeros((cantidad, elementos), dtype=bool)` | Crea una máscara booleana vacía para esta repetición. |
| 153 | `        for i in range(cantidad):` | Para cada ejemplo `i`... |
| 154 | `            mascara_azar[i, generador.choice(elementos, a_borrar, replace=False)] = True` | Elige `a_borrar` posiciones totalmente al azar (sin repetir) y las marca `True`. |
| 155 | `        p_azar = funcion_probabilidad(borrar(entradas, mascara_azar))[filas, clases]` | Borra esas posiciones al azar y mide la nueva probabilidad. |
| 156 | `        caidas_azar.append((p_original - p_azar).mean())` | Guarda cuánto bajó en promedio la probabilidad al borrar al azar. |
| 157 | `    return {"p_original": p_original.mean(), "caida_explicacion": (p_original - p_explicacion).mean(),` | Devuelve un diccionario con la probabilidad inicial y la caída al seguir la explicación. |
| 158 | `            "caida_azar": float(np.mean(caidas_azar))}` | Incluye el promedio de las 3 repeticiones al azar. |
| 161 | `fidelidad = []` | Lista global donde los 4 dominios registrarán sus resultados de prueba de borrado para la tabla final (Parte E). |

### Conceptos y generalidades
- **[[metricas-de-clasificacion]]**: Combinar `accuracy`, `F1 macro` y `ROC-AUC` evita trampas cuando hay clases desbalanceadas (como en ECG5000 o Adult).
- **[[early-stopping]] con `deepcopy`**: En Python, `modelo.state_dict()` devuelve referencias a los tensores vivos del modelo; sin `copy.deepcopy`, en la siguiente época se sobrescribiría el "mejor" estado guardado.
- **Prueba de borrado (fidelidad)**: Es un experimento causal de intervención. Al pasar `borrar` como función (*callback*), el mismo algoritmo sirve para poner píxeles en gris, poner instantes de ECG a 0 o reemplazar columnas de una tabla por su mediana/moda.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en `entrenar_pytorch` (L99) quitamos `copy.deepcopy` y ponemos solo `mejores_pesos = modelo.state_dict()`?**
   ¡Bug silencioso! `state_dict()` apunta a los mismos tensores que `optimizador.step()` modifica in-place. Al final del entrenamiento, `mejores_pesos` tendría los pesos de la **última** época (ya sobreajustada) y no los de la mejor.
2. **¿Qué pasa si en `entrenar_pytorch` olvidamos `optimizador.zero_grad()` (L71)?**
   PyTorch **acumula** (suma) los gradientes de cada `backward()` por defecto. Los gradientes crecerían sin control lote tras lote y el modelo divergiría o aprendería fatal.
3. **¿Qué pasa si en `prueba_de_borrado` (L144) quitamos el signo menos (`np.argsort(importancias, axis=1)`)?**
   Borraríamos los elementos **menos** importantes en lugar de los más importantes. La caída con la explicación sería diminuta (incluso menor que al azar) y evaluaríamos lo contrario a lo que queremos (estaríamos midiendo si lo "irrelevante" realmente es irrelevante).
4. **¿Qué pasa si usamos `f1_score(..., average="micro")` en vez de `"macro"` (L7)?**
   En clasificación multiclase con una sola etiqueta por ejemplo, F1 micro es **matemáticamente idéntico al accuracy**. Perderíamos la capacidad de detectar que el modelo ignora clases raras como `UB` (0.5 %) en ECG5000.


---

# Parte A — Visión: CIFAR-10 con CNN y Grad-CAM

## Celda de código #3 — Carga de CIFAR-10 y visualización de ejemplos (Celda 7 del notebook)

**¿Qué hace esta celda en cristiano?**
Descarga (o lee si ya existe) el dataset CIFAR-10 (50 000 fotos de entrenamiento y 10 000 de prueba de 32×32 en color), muestra cuántas fotos hay de cada una de las 10 clases y dibuja una cuadrícula con 3 ejemplos reales por clase.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `cifar_train = torchvision.datasets.CIFAR10(root=DIR_DATOS, train=True, download=True)` | Descarga/carga la partición oficial de entrenamiento de CIFAR-10 dentro de `datos/`. |
| 2 | `cifar_prueba = torchvision.datasets.CIFAR10(root=DIR_DATOS, train=False, download=True)` | Descarga/carga las 10 000 imágenes oficiales de prueba. |
| 3 | `imagenes_train_todas = cifar_train.data` | Extrae el arreglo NumPy crudo de forma `(50000, 32, 32, 3)` con píxeles enteros `uint8` (0 a 255). |
| 4 | `y_train_todas = np.array(cifar_train.targets)` | Convierte la lista de etiquetas (enteros `0..9`) a un arreglo de NumPy. |
| 5 | `imagenes_prueba = cifar_prueba.data` | Extrae el arreglo de fotos de prueba `(10000, 32, 32, 3)`. |
| 6 | `y_prueba_cifar = np.array(cifar_prueba.targets)` | Convierte las etiquetas de prueba a arreglo NumPy. |
| 7 | `CLASES_CIFAR = ["avión", "auto", "pájaro", "gato", "ciervo", "perro", "rana", "caballo", "barco", "camión"]` | Nombres en español de las 10 clases, exactamente en el orden `0..9` de CIFAR-10. |
| 8 | `if MODO_PRUEBA:` | Si estamos en modo de prueba rápida... |
| 9 | `    imagenes_train_todas = imagenes_train_todas[:3000]` | Se queda solo con las primeras 3 000 imágenes de entrenamiento. |
| 10 | `    y_train_todas = y_train_todas[:3000]` | Recorta también las etiquetas de entrenamiento a 3 000. |
| 11 | `    imagenes_prueba = imagenes_prueba[:1000]` | Recorta el conjunto de prueba a 1 000 fotos. |
| 12 | `    y_prueba_cifar = y_prueba_cifar[:1000]` | Recorta las etiquetas de prueba a 1 000. |
| 14 | `print("Entrenamiento:", imagenes_train_todas.shape, "\| prueba:", imagenes_prueba.shape, "\| tipo:", imagenes_train_todas.dtype)` | Verifica en pantalla las dimensiones exactas y el tipo de dato (`uint8`). |
| 15 | `conteo = pd.Series(y_train_todas).value_counts().sort_index()` | Cuenta cuántas imágenes hay de cada clase y las ordena del 0 al 9. |
| 16 | `conteo.index = CLASES_CIFAR` | Sustituye los números `0..9` por los nombres legibles de las clases. |
| 17 | `print("Imágenes por clase (entrenamiento):")` | Encabezado informativo. |
| 18 | `print(conteo.to_string())` | Imprime la tabla de conteo (en modo completo: 5 000 exactas por clase, perfectamente balanceado). |
| 20 | `figura, ejes = plt.subplots(3, 10, figsize=(15, 5))` | Crea una rejilla de 3 filas × 10 columnas para ver 3 fotos de cada clase. |
| 21 | `for clase in range(10):` | Recorre las 10 clases (columnas de la rejilla). |
| 22 | `    posiciones = np.where(y_train_todas == clase)[0][:3]` | Encuentra los índices de las primeras 3 fotos que pertenecen a esa clase. |
| 23 | `    for fila in range(3):` | Recorre los 3 ejemplos (filas de la rejilla). |
| 24 | `        ejes[fila, clase].imshow(imagenes_train_todas[posiciones[fila]])` | Dibuja la imagen RGB de 32×32 en su casilla correspondiente. |
| 25 | `        ejes[fila, clase].axis("off")` | Quita los ejes con números de píxeles para que se vea limpio. |
| 26 | `    ejes[0, clase].set_title(CLASES_CIFAR[clase])` | Pone el nombre de la clase como título solo en la fila superior. |
| 27 | `plt.suptitle("Tres ejemplos de cada clase")` | Título general de toda la figura. |
| 28 | `plt.tight_layout()` | Ajusta espaciados. |
| 29 | `plt.show()` | Muestra la figura. |

### Conceptos y generalidades
- **[[imagenes-como-datos]]**: Una imagen RGB de 32×32 es un bloque 3D de `(32, 32, 3)` enteros entre 0 y 255. CIFAR-10 está balanceado (5 000 fotos por clase), a diferencia de ECG5000 o Adult.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué elegir CIFAR-10 y no MNIST para explicar con Grad-CAM?**
   En MNIST el fondo es siempre negro puro y solo hay un trazo blanco; Grad-CAM sobre dígitos triviales apenas distingue si la red usa pistas espurias de fondo. En CIFAR-10 hay **fondos naturales reales** (cielo azul en aviones, mar en barcos, pasto verde en ciervos/caballos), lo que permite investigar si la CNN hace trampa mirando el fondo.

---

## Celda de código #4 — Análisis exploratorio de sesgos de color en el fondo y estadísticas RGB (Celda 9 del notebook)

**¿Qué hace esta celda en cristiano?**
Investiga antes de entrenar si el **borde** (los 4 píxeles exteriores de cada foto, donde suele estar el fondo) ya delata la clase (por ejemplo, cielo/mar azul en aviones y barcos, pasto verde en ciervos), dibuja una tira con el color medio del borde de cada clase, y calcula la media y desviación estándar global de los canales R, G y B para normalizar después.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `filas_color = []` | Lista para guardar el resumen de color de cada una de las 10 clases. |
| 2 | `for clase in range(10):` | Itera sobre las 10 clases de CIFAR-10. |
| 3 | `    fotos = imagenes_train_todas[y_train_todas == clase].astype("float32") / 255` | Selecciona todas las fotos de esa clase y escala sus píxeles de `[0, 255]` a `[0, 1]`. |
| 4 | `    borde = np.concatenate([fotos[:, :4, :, :].reshape(len(fotos), -1, 3), fotos[:, -4:, :, :].reshape(len(fotos), -1, 3),` | Extrae las franjas superior (4 filas) e inferior (4 filas) de cada foto y las aplana en listas de píxeles RGB. |
| 5 | `                            fotos[:, :, :4, :].reshape(len(fotos), -1, 3), fotos[:, :, -4:, :].reshape(len(fotos), -1, 3)], axis=1)` | Extrae también las franjas izquierda y derecha (4 columnas) y concatena los 4 lados del borde. |
| 6 | `    centro = fotos[:, 8:24, 8:24, :].reshape(len(fotos), -1, 3)` | Extrae el cuadrado central de 16×16 píxeles (donde suele estar el objeto). |
| 7 | `    filas_color.append({"clase": CLASES_CIFAR[clase],` | Inicia el diccionario con el nombre de la clase. |
| 8 | `                        "R borde": borde[:, :, 0].mean(), "G borde": borde[:, :, 1].mean(), "B borde": borde[:, :, 2].mean(),` | Calcula el rojo, verde y azul promedio en los bordes de esa clase. |
| 9 | `                        "azul - rojo (borde)": (borde[:, :, 2] - borde[:, :, 0]).mean(),` | Mide qué tan "azulado" es el fondo (muy alto en avión y barco). |
| 10 | `                        "verde - azul (borde)": (borde[:, :, 1] - borde[:, :, 2]).mean(),` | Mide qué tan "verdoso" es el fondo (alto en ciervo, rana o caballo en pasto). |
| 11 | `                        "brillo centro": centro.mean()})` | Calcula la luminosidad promedio del centro de la imagen. |
| 12 | `colores_por_clase = pd.DataFrame(filas_color).set_index("clase")` | Convierte la lista a tabla indexada por nombre de clase. |
| 13 | `print(colores_por_clase.round(3).to_string())` | Imprime la tabla numérica redondeada a 3 decimales. |
| 15 | `figura, eje = plt.subplots(figsize=(10, 3.5))` | Crea una figura para pintar el color medio del borde de cada clase. |
| 16 | `for clase in range(10):` | Para cada una de las 10 clases... |
| 17 | `    eje.bar(clase, 1, color=(colores_por_clase.iloc[clase]["R borde"], colores_por_clase.iloc[clase]["G borde"],` | Dibuja una barra de altura 1 rellena con el color RGB exacto promedio del borde de esa clase. |
| 18 | `                             colores_por_clase.iloc[clase]["B borde"]))` | Completa la tupla `(R, G, B)` del color. |
| 19 | `eje.set_xticks(range(10))` | Coloca 10 marcas en el eje X. |
| 20 | `eje.set_xticklabels(CLASES_CIFAR)` | Etiqueta cada barra con el nombre de su clase. |
| 21 | `eje.set_yticks([])` | Oculta el eje Y porque todas las barras tienen altura 1 (solo importa el color). |
| 22 | `eje.set_title("Color medio del borde (fondo) de cada clase")` | Título descriptivo. |
| 23 | `plt.show()` | Muestra el gráfico. |
| 25 | `media_canal = imagenes_train_todas.reshape(-1, 3).mean(axis=0) / 255` | Calcula la [[media]] global de R, G y B en `[0, 1]` sobre todas las fotos de entrenamiento. |
| 26 | `desviacion_canal = imagenes_train_todas.reshape(-1, 3).std(axis=0) / 255` | Calcula la desviación estándar global de R, G y B en `[0, 1]`. |
| 27 | `print("Media por canal (R, G, B):", media_canal.round(3), "\| desviación:", desviacion_canal.round(3))` | Muestra ambas tripletas en consola. |

### Conceptos y generalidades
- **Atajos espurios (*shortcuts*)**: Explorar el color del fondo antes de entrenar formula una hipótesis científica que luego contrastaremos con Grad-CAM y la prueba de "tapar el centro".
- **Nota sutil de [[fuga-de-informacion]]**: `media_canal` y `desviacion_canal` se calculan aquí sobre `imagenes_train_todas` (que incluye el 10 % que luego será validación, pero nunca toca las 10 000 fotos de prueba). En rigor extremo se podrían calcular solo sobre `posiciones_train`, aunque con 45 000 vs 50 000 fotos la media cambia en menos de 0.001.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasaría si calculáramos `media_canal` y `desviacion_canal` incluyendo `imagenes_prueba`?**
   Cometeríamos [[fuga-de-informacion]]: estadísticas del examen final se filtrarían al preprocesamiento de entrenamiento. Siempre deben estimarse solo con entrenamiento.
2. **¿Por qué en L4–L5 las 4 esquinas de 4×4 se cuentan dos veces al concatenar filas y columnas del borde?**
   Es una aproximación rápida del borde exterior; las 4 esquinas son justamente los píxeles más "fondo puro" de la foto, así que darles doble peso no afecta la conclusión cualitativa (cielo/mar azul en aviones y barcos).

---

## Celda de código #5 — Preprocesamiento, estandarización NCHW y aumento de datos (Celda 12 del notebook)

**¿Qué hace esta celda en cristiano?**
Divide el entrenamiento de CIFAR-10 en 90 % entrenamiento / 10 % validación de forma estratificada, normaliza los píxeles por canal y reordena los ejes a formato PyTorch (`NCHW`), define el aumento de datos (volteo horizontal + recorte aleatorio con relleno reflejado) y muestra 6 ejemplos originales vs aumentados.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `posiciones_train, posiciones_val = train_test_split(np.arange(len(y_train_todas)), test_size=0.1,` | Separa índices en 90 % entrenamiento (45 000) y 10 % validación (5 000) ([[train-test-split]]). |
| 2 | `                                                    stratify=y_train_todas, random_state=SEMILLA)` | `stratify` garantiza exactamente la misma proporción de las 10 clases en train y val; `random_state` fija el reparto. |
| 5 | `def preparar_imagenes(imagenes):` | Función que deja cualquier bloque de imágenes listo para entrar a PyTorch. |
| 6 | `    x = imagenes.astype("float32") / 255` | Convierte de `uint8` (0–255) a `float32` en `[0, 1]`. |
| 7 | `    x = (x - media_canal.astype("float32")) / desviacion_canal.astype("float32")` | Aplica [[estandarizacion-z-score]] por canal: media ~0 y desviación ~1. Además el valor `0.0` equivale al "gris medio" del dataset, ideal para "borrar" píxeles en XAI. |
| 8 | `    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))` | Cambia el orden de ejes de `(N, H, W, C)` a `(N, C, H, W)` ([[orden-de-ejes-nchw-nhwc]]) y reordena la memoria para que sea contigua y rápida en PyTorch. |
| 11 | `X_train_cifar = preparar_imagenes(imagenes_train_todas[posiciones_train])` | Prepara las 45 000 fotos de entrenamiento. |
| 12 | `y_train_cifar = y_train_todas[posiciones_train]` | Extrae sus 45 000 etiquetas. |
| 13 | `X_val_cifar = preparar_imagenes(imagenes_train_todas[posiciones_val])` | Prepara las 5 000 fotos de validación. |
| 14 | `y_val_cifar = y_train_todas[posiciones_val]` | Extrae sus 5 000 etiquetas. |
| 15 | `X_prueba_cifar = preparar_imagenes(imagenes_prueba)` | Prepara las 10 000 fotos de prueba usando las **mismas** media y desviación de entrenamiento ([[fit-y-transform]]). |
| 16 | `print("Train:", X_train_cifar.shape, "\| val:", X_val_cifar.shape, "\| prueba:", X_prueba_cifar.shape)` | Confirma formas `(N, 3, 32, 32)` en pantalla. |
| 17 | `print("Media tras normalizar (debe ser ~0):", X_train_cifar.mean(axis=(0, 2, 3)).round(3),` | Chequeo de sanidad: la media de cada canal debe quedar muy cerca de 0. |
| 18 | `      "\| desviación (~1):", X_train_cifar.std(axis=(0, 2, 3)).round(3))` | Chequeo de sanidad: la desviación de cada canal debe quedar cerca de 1. |
| 21 | `def aumentar_imagenes(lote):` | Función de [[aumento-de-datos]] aplicada al vuelo sobre cada mini-lote de entrenamiento de la CNN. |
| 22 | `    # volteo horizontal en la mitad del lote y recorte aleatorio de 32x32 desde la foto con 4 píxeles de relleno` | Comentario explicando las dos transformaciones estándar de CIFAR-10. |
| 23 | `    lote = lote.clone()` | Clona el tensor para no modificar accidentalmente los datos originales en `X_train_cifar`. |
| 24 | `    voltear = torch.rand(len(lote)) < 0.5` | Lanza una moneda (50 % probabilidad) para cada foto del lote para decidir si se espeja horizontalmente. |
| 25 | `    lote[voltear] = lote[voltear].flip(3)` | Invierte el eje 3 (el ancho `W` en formato `NCHW`) de las fotos seleccionadas: espejo izquierda↔derecha. |
| 26 | `    con_relleno = F.pad(lote, (4, 4, 4, 4), mode="reflect")` | Añade un marco de 4 píxeles por cada lado (de 32×32 pasa a 40×40) reflejando los bordes para no meter marcos artificiales. |
| 27 | `    desplazamientos = torch.randint(0, 9, (len(lote), 2))` | Elige al azar la esquina superior izquierda `(fila, columna)` entre 0 y 8 inclusive para cada foto. |
| 28 | `    salida = torch.empty_like(lote)` | Reserva memoria vacía con la misma forma `(N, 3, 32, 32)` para guardar los recortes. |
| 29 | `    for i in range(len(lote)):` | Recorre cada imagen del lote. |
| 30 | `        fila = desplazamientos[i, 0]` | Coordenada vertical inicial del recorte. |
| 31 | `        columna = desplazamientos[i, 1]` | Coordenada horizontal inicial del recorte. |
| 32 | `        salida[i] = con_relleno[i, :, fila:fila + 32, columna:columna + 32]` | Recorta un parche de 32×32 ligeramente desplazado (simula que el objeto no siempre está centrado). |
| 33 | `    return salida` | Devuelve el lote aumentado. |
| 36 | `def mostrar_imagen_normalizada(x):` | Convierte una imagen normalizada `(3, 32, 32)` de vuelta a RGB `[0, 1]` para poder dibujarla con `imshow`. |
| 37 | `    # deshace la normalización para dibujar` | Comentario explicativo. |
| 38 | `    imagen = x.transpose(1, 2, 0) * desviacion_canal + media_canal` | Reordena `CHW -> HWC` y deshace el Z-score multiplicando por desviación y sumando la media. |
| 39 | `    return np.clip(imagen, 0, 1)` | Recorta cualquier exceso diminuto por redondeo flotante al intervalo `[0, 1]`. |
| 42 | `ejemplo = torch.as_tensor(X_train_cifar[:6])` | Toma las 6 primeras imágenes de entrenamiento para inspeccionar visualmente el aumento. |
| 43 | `aumentadas = aumentar_imagenes(ejemplo).numpy()` | Les aplica el aumento y convierte el resultado a NumPy. |
| 44 | `figura, ejes = plt.subplots(2, 6, figsize=(12, 4))` | Figura de 2 filas (arriba originales, abajo aumentadas) × 6 columnas. |
| 45 | `for i in range(6):` | Para cada una de las 6 imágenes... |
| 46 | `    ejes[0, i].imshow(mostrar_imagen_normalizada(X_train_cifar[i]))` | Dibuja la foto original desnormalizada arriba. |
| 47 | `    ejes[1, i].imshow(mostrar_imagen_normalizada(aumentadas[i]))` | Dibuja su versión aumentada abajo. |
| 48 | `    ejes[0, i].axis("off")` | Quita los ejes de la fila superior. |
| 49 | `    ejes[1, i].axis("off")` | Quita los ejes de la fila inferior. |
| 50 | `ejes[0, 0].set_title("Original", loc="left")` | Etiqueta la fila de arriba. |
| 51 | `ejes[1, 0].set_title("Aumentada", loc="left")` | Etiqueta la fila de abajo. |
| 52 | `plt.tight_layout()` | Ajusta márgenes. |
| 53 | `plt.show()` | Muestra la comparativa. |

### Conceptos y generalidades
- **[[orden-de-ejes-nchw-nhwc]]**: `matplotlib` usa `(H, W, C)`, pero `nn.Conv2d` de PyTorch exige `(N, C, H, W)`.
- **Por qué `0.0` tras Z-score es ideal para XAI**: Al estandarizar con media 0, cuando luego "borramos" píxeles poniéndolos a `0` en la prueba de borrado o de "tapar el centro", estamos pintando el **gris medio** del dataset y no negro puro (que podría parecer una sombra o un objeto oscuro).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si hacemos `flip(2)` en vez de `flip(3)` en L25?**
   En formato `(N, C, H, W)`, el eje 2 es la altura (`H`). Voltearías las fotos **cabeza abajo** (aviones y autos patas arriba con el cielo abajo), lo cual no ocurre en el conjunto de prueba y perjudicaría el entrenamiento.
2. **¿Qué pasa si aplicamos `aumentar_imagenes` también a `X_val_cifar` y `X_prueba_cifar`?**
   La evaluación se volvería ruidosa y artificial; el conjunto de validación/prueba debe medir el rendimiento en imágenes reales sin distorsionar.
3. **¿Qué pasa si en L26 usamos `mode="constant"` (relleno con ceros) en vez de `mode="reflect"`?**
   Aparecerían marcos grises artificiales de hasta 4 píxeles en los bordes durante entrenamiento; `reflect` evita introducir bordes falsos que la CNN podría aprender.

---

## Celda de código #6 — Definición de las arquitecturas CNN (con `mapas_y_logits`) y MLP (Celda 14 del notebook)

**¿Qué hace esta celda en cristiano?**
Construye los dos modelos de visión: una **CNN** de 3 bloques convolucionales con BatchNorm, ReLU, MaxPooling y Global Average Pooling (que además expone los 128 mapas de 8×8 de la última capa para Grad-CAM) y un **MLP** clásico que aplana la imagen como línea base. Luego cuenta y compara cuántos parámetros tiene cada uno.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def bloque_convolucional(entrada, salida):` | Fábrica de bloques tipo VGG: dos convoluciones 3×3 seguidas con BatchNorm y ReLU. |
| 2 | `    return nn.Sequential(` | Empaqueta las capas para que corran una tras otra. |
| 3 | `        nn.Conv2d(entrada, salida, kernel_size=3, padding=1), nn.BatchNorm2d(salida), nn.ReLU(),` | Primera [[convolucion]] 3×3 (`padding=1` mantiene alto y ancho intactos, ver [[padding-y-stride]]), normaliza activaciones con `BatchNorm2d` y aplica [[funciones-de-activacion]] `ReLU`. |
| 4 | `        nn.Conv2d(salida, salida, kernel_size=3, padding=1), nn.BatchNorm2d(salida), nn.ReLU())` | Segunda convolución 3×3 para refinar características y ampliar el campo receptivo, de nuevo con `BatchNorm2d` y `ReLU`. |
| 7 | `class CNNCifar(nn.Module):` | Define nuestra red convolucional ([[cnn]]) heredando de `nn.Module`. |
| 8 | `    def __init__(self):` | Constructor que crea todas las capas aprendibles. |
| 9 | `        super().__init__()` | Inicializa la maquinaria interna de PyTorch (registro de parámetros, `.to()`, `.eval()`). |
| 10 | `        self.bloque1 = bloque_convolucional(3, 32)` | Bloque 1: pasa de 3 canales RGB a 32 [[kernel-filtro]] (detectores de bordes y colores). |
| 11 | `        self.bloque2 = bloque_convolucional(32, 64)` | Bloque 2: combina bordes en texturas y partes simples (64 mapas). |
| 12 | `        self.bloque3 = bloque_convolucional(64, 128)` | Bloque 3: detecta partes semánticas de alto nivel (128 mapas de 8×8). Aquí mirará Grad-CAM. |
| 13 | `        self.dropout = nn.Dropout(0.3)` | Apaga aleatoriamente el 30 % de las neuronas del vector final en entrenamiento para reducir [[sobreajuste]] ([[dropout]]). |
| 14 | `        self.salida = nn.Linear(128, 10)` | Capa lineal final que convierte el vector de 128 características en 10 *logits* (uno por clase). |
| 16 | `    def mapas_y_logits(self, x):` | Método clave de explicabilidad: hace el *forward* y devuelve **tanto** los mapas espaciales como los logits. |
| 17 | `        x = F.max_pool2d(self.bloque1(x), 2)` | Pasa por bloque 1 y aplica [[max-pooling]] 2×2: la resolución baja de 32×32 a 16×16. |
| 18 | `        x = F.max_pool2d(self.bloque2(x), 2)` | Pasa por bloque 2 y max pooling 2×2: baja de 16×16 a 8×8. |
| 19 | `        mapas = self.bloque3(x)` | Pasa por bloque 3 SIN max pooling adicional: conservamos resolución 8×8 (`(N, 128, 8, 8)`) para que Grad-CAM no quede borroso en 4×4. |
| 20 | `        vector = mapas.mean(dim=(2, 3))` | **Global Average Pooling (GAP)**: promedia cada mapa de 8×8 en un único número, pasando de `(N, 128, 8, 8)` a `(N, 128)`. |
| 21 | `        return mapas, self.salida(self.dropout(vector))` | Devuelve los mapas espaciales y los 10 logits finales tras dropout y capa lineal. |
| 23 | `    def forward(self, x):` | Método estándar que llama PyTorch cuando haces `modelo(x)`. |
| 24 | `        mapas, logits = self.mapas_y_logits(x)` | Reutiliza `mapas_y_logits` para evitar código duplicado. |
| 25 | `        return logits` | Durante el entrenamiento y predicción normal devuelve solo los logits. |
| 28 | `class MLPCifar(nn.Module):` | Línea base [[mlp]] que ignora la geometría 2D de la imagen. |
| 29 | `    def __init__(self):` | Constructor del MLP. |
| 30 | `        super().__init__()` | Inicializa `nn.Module`. |
| 31 | `        self.red = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 512), nn.ReLU(), nn.Dropout(0.3),` | Aplana cada foto a un vector de 3 072 píxeles → 512 neuronas + ReLU + Dropout 30 %. |
| 32 | `                                 nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 10))` | 512 → 256 + ReLU + Dropout 30 % → 10 logits finales. |
| 34 | `    def forward(self, x):` | Pasada hacia adelante del MLP. |
| 35 | `        return self.red(x)` | Ejecuta toda la secuencia. |
| 38 | `def contar_parametros(modelo):` | Función auxiliar usada en los 4 dominios para saber el tamaño de cada red. |
| 39 | `    total = 0` | Inicializa contador. |
| 40 | `    for parametro in modelo.parameters():` | Recorre cada matriz de pesos y vector de sesgos del modelo. |
| 41 | `        total = total + parametro.numel()` | Suma el número de escalares (`numel`) de ese tensor. |
| 42 | `    return total` | Devuelve el total de parámetros entrenables. |
| 45 | `torch.manual_seed(SEMILLA)` | Fija la semilla justo antes de instanciar los modelos para garantizar pesos iniciales reproducibles. |
| 46 | `modelo_cnn = CNNCifar()` | Crea la instancia de la CNN (~288 K parámetros). |
| 47 | `modelo_mlp = MLPCifar()` | Crea la instancia del MLP (~1.7 M parámetros — ¡6 veces más pesado que la CNN y mucho menos preciso!). |
| 48 | `print("Parámetros CNN:", contar_parametros(modelo_cnn), "\| MLP:", contar_parametros(modelo_mlp))` | Muestra el contraste brutal de parámetros entre CNN (con pesos compartidos + GAP) y MLP. |

### Conceptos y generalidades
- **Global Average Pooling (`mapas.mean(dim=(2, 3))`)**: Equivalente a `nn.AdaptiveAvgPool2d(1)` seguido de `flatten`. Ahorra cientos de miles de parámetros respecto a `Flatten() + Linear(128*8*8, ...)` y vincula directamente cada canal de `bloque3` con las clases de salida.
- **BatchNorm2d**: Estabiliza las distribuciones internas capa a capa, permitiendo entrenar más rápido y con mayor tasa de aprendizaje.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `nn.BatchNorm2d` de `bloque_convolucional` (L3–L4)?**
   La CNN entrenaría bastante más lento, sería mucho más sensible a la tasa de aprendizaje `0.001` y probablemente alcanzaría menor *accuracy* y mayor brecha de sobreajuste en 30 épocas.
2. **¿Qué pasa si sustituimos `mapas.mean(dim=(2, 3))` (GAP / `AdaptiveAvgPool2d`) por `nn.Flatten()` + `nn.Linear(128 * 8 * 8, 10)`?**
   La capa final pasaría de `128 × 10 = 1 280` pesos a `8 192 × 10 = 81 920` pesos: sobreajustaría mucho más, perdería invarianza espacial (recordaría *en qué píxel exacto* estaba el objeto) y, para Grad-CAM, habría que seguir usando el gradiente sobre `mapas`, que sería menos uniforme espacialmente.
3. **¿Qué pasa si pusiéramos un tercer `max_pool2d` después de `bloque3`?**
   Los mapas de `bloque3` pasarían a ser de 4×4 en vez de 8×8. Al agrandar un mapa 4×4 a 32×32 en Grad-CAM, la explicación quedaría como manchas gigantes súper borrosas donde apenas distinguirías la cabeza de la cola del animal.

---

## Celda de código #7 — Entrenamiento de MLP y CNN en CIFAR-10 y curvas de aprendizaje (Celda 16 del notebook)

**¿Qué hace esta celda en cristiano?**
Entrena el MLP (sin aumento de datos) y la CNN (con aumento de datos) en CIFAR-10 usando `entrenar_pytorch`, suma sus tiempos totales y dibuja sus curvas de pérdida y exactitud lado a lado.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `EPOCAS_CIFAR = 1 if MODO_PRUEBA else 30` | En modo rápido corre 1 época; en ejecución real hasta 30 épocas (o menos si salta *early stopping*). |
| 2 | `modelo_mlp, historial_mlp = entrenar_pytorch(modelo_mlp, "cifar_MLP", X_train_cifar, y_train_cifar, X_val_cifar,` | Lanza (o carga de caché) el entrenamiento del MLP. |
| 3 | `                                             y_val_cifar, epocas=EPOCAS_CIFAR, tasa_aprendizaje=0.001, tamano_lote=128)` | Usa Adam con `lr=0.001`, lotes de 128 y sin aumento de datos. |
| 4 | `segundos_mlp = historial_mlp["segundos"].sum()` | Suma los segundos de todas las épocas del MLP (sirve igual si cargó el CSV de caché). |
| 5 | `modelo_cnn, historial_cnn = entrenar_pytorch(modelo_cnn, "cifar_CNN", X_train_cifar, y_train_cifar, X_val_cifar,` | Lanza (o carga de caché) el entrenamiento de la CNN. |
| 6 | `                                             y_val_cifar, epocas=EPOCAS_CIFAR, tasa_aprendizaje=0.001, tamano_lote=128,` | Mismos hiperparámetros base para comparación justa... |
| 7 | `                                             aumentar=aumentar_imagenes)` | ...excepto que a la CNN sí le pasamos el aumento de datos (volteo + recorte). |
| 8 | `segundos_cnn = historial_cnn["segundos"].sum()` | Tiempo total acumulado de entrenamiento de la CNN. |
| 9 | `print("Tiempo de entrenamiento -> MLP:", round(segundos_mlp / 60, 1), "min \| CNN:", round(segundos_cnn / 60, 1), "min")` | Imprime ambos tiempos en minutos con 1 decimal. |
| 10 | `graficar_historial({"MLP": historial_mlp, "CNN": historial_cnn}, "CIFAR-10")` | Dibuja las [[curvas-de-aprendizaje]] de ambos modelos en la misma figura para ver sobreajuste y convergencia. |

### Conceptos y generalidades
- **Por qué el MLP no lleva aumento de datos**: Un MLP asigna un peso independiente a cada coordenada `(fila, columna)`. Desplazar la foto 3 píxeles convierte el vector en algo totalmente distinto para el MLP y le cuesta incluso más converger, mientras que la CNN es equivariante a traslaciones gracias a sus filtros compartidos.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si subimos `tasa_aprendizaje` de `0.001` a `0.1` con Adam?**
   Adam con `lr=0.1` da pasos gigantescos: la pérdida oscilaría violentamente o se quedaría estancada en una exactitud cercana al azar (10 %).
2. **¿Qué pasa si quitamos `aumentar=aumentar_imagenes` a la CNN?**
   La pérdida de entrenamiento bajaría rapidísimo hacia 0, pero la pérdida de validación empezaría a subir pronto ([[sobreajuste]]), bajando el rendimiento final en prueba varios puntos porcentuales y favoreciendo que la CNN memorice fondos fijos.

---

## Celda de código #8 — Evaluación en prueba, reporte por clase y matriz de confusión de la CNN (Celda 17 del notebook)

**¿Qué hace esta celda en cristiano?**
Evalúa el MLP y la CNN en las 10 000 fotos oficiales de prueba (nunca vistas), registra sus métricas en la tabla global, imprime el desglose de precisión/recall/F1 por cada una de las 10 clases para la CNN y dibuja su matriz de confusión.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `probabilidades_mlp = predecir_probabilidades(modelo_mlp, X_prueba_cifar)` | Calcula las probabilidades predichas por el MLP en el conjunto de prueba `(10000, 10)`. |
| 2 | `probabilidades_cnn = predecir_probabilidades(modelo_cnn, X_prueba_cifar)` | Calcula las probabilidades predichas por la CNN en prueba `(10000, 10)`. |
| 3 | `registrar("Visión (CIFAR-10)", "MLP", y_prueba_cifar, probabilidades_mlp, segundos_mlp)` | Registra accuracy, F1 macro, ROC-AUC y tiempo del MLP. |
| 4 | `registrar("Visión (CIFAR-10)", "CNN", y_prueba_cifar, probabilidades_cnn, segundos_cnn)` | Registra las métricas de la CNN. |
| 5 | `prediccion_cnn = probabilidades_cnn.argmax(axis=1)` | Obtiene la clase ganadora (`0..9`) predicha por la CNN para cada foto de prueba. |
| 6 | `print()` | Imprime una línea en blanco para separar visualmente la salida. |
| 7 | `print(classification_report(y_prueba_cifar, prediccion_cnn, target_names=CLASES_CIFAR, digits=3))` | Muestra precisión, recall y F1 individual de cada clase (para ver qué animales/vehículos se confunden más, típicamente gato vs perro). |
| 9 | `figura, eje = plt.subplots(figsize=(7, 6))` | Crea el lienzo para la matriz de confusión. |
| 10 | `ConfusionMatrixDisplay(confusion_matrix(y_prueba_cifar, prediccion_cnn), display_labels=CLASES_CIFAR).plot(` | Construye y dibuja la [[matriz-de-confusion]] (filas = clase real, columnas = clase predicha). |
| 11 | `    ax=eje, cmap="Blues", colorbar=False, xticks_rotation=45)` | Usa mapa de color azul sin barra lateral y gira 45° las etiquetas del eje X para que no se monten. |
| 12 | `eje.set_title("CNN — matriz de confusión (prueba)")` | Título del gráfico. |
| 13 | `plt.tight_layout()` | Ajusta márgenes. |
| 14 | `plt.show()` | Muestra la matriz de confusión. |

### Conceptos y generalidades
- **[[matriz-de-confusion]]**: Permite ver no solo cuánto falla la CNN, sino *en qué* falla (por ejemplo, confusión simétrica entre `gato` y `perro`, o entre `auto` y `camión`, pero casi nunca entre `barco` y `gato`).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en `confusion_matrix(y_prueba_cifar, prediccion_cnn)` invertimos el orden de los argumentos?**
   La matriz saldría **transpuesta**: las filas pasarían a ser la predicción y las columnas la realidad, invirtiendo visualmente falsos positivos y falsos negativos y llevando a lecturas equivocadas en la defensa.


## Celda de código #9 — Grad-CAM, mapa de gradientes y visualización de aciertos (Celda 19 del notebook)

**¿Qué hace esta celda en cristiano?**
Implementa desde cero los dos explicadores de visión (**Grad-CAM** sobre los mapas de la última convolución y **Mapa de gradientes / saliencia** sobre los píxeles de entrada), elige el acierto con mayor confianza de cada una de las 10 clases y dibuja una tabla visual de 3 filas (foto original, Grad-CAM superpuesto y mapa de gradientes) guardándola en disco.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def grad_cam(modelo, imagenes, clases):` | Calcula el mapa de calor **Grad-CAM** para un lote de imágenes y una clase objetivo por cada imagen. |
| 2 | `    modelo.eval()` | Congela Dropout y BatchNorm (crucial para que la explicación sea determinista y use las estadísticas reales). |
| 3 | `    imagenes = torch.as_tensor(imagenes, dtype=torch.float32).to(dispositivo)` | Convierte las imágenes a tensor `float32` en GPU/CPU. |
| 4 | `    clases = torch.as_tensor(clases, dtype=torch.long).to(dispositivo)` | Convierte los índices de clase a explicar (puede ser la predicha o la real) a tensor `long`. |
| 5 | `    mapas, logits = modelo.mapas_y_logits(imagenes)` | Obtiene los 128 mapas de 8×8 del `bloque3` (`mapas`) y los 10 puntajes crudos (`logits`), manteniendo conectado el grafo de `autograd` entre ambos. |
| 6 | `    puntajes = logits[torch.arange(len(clases), device=dispositivo), clases]` | Extrae, para cada imagen `i`, el *logit* crudo $y^{c_i}$ de la clase `clases[i]` que queremos explicar (antes de softmax). |
| 7 | `    gradientes = torch.autograd.grad(puntajes.sum(), mapas)[0]` | Calcula $\partial y^c / \partial A^k$ para cada imagen a la vez. Sumar `puntajes` es un truco limpio de PyTorch porque la imagen `i` solo depende de `mapas[i]` (derivadas cruzadas = 0). Devuelve tensor `(N, 128, 8, 8)`. |
| 8 | `    pesos = gradientes.mean(dim=(2, 3), keepdim=True)` | Promedia el gradiente en los 8×8 píxeles espaciales para obtener un peso escalar $\alpha_k$ por cada uno de los 128 mapas (`(N, 128, 1, 1)`). |
| 9 | `    cam = torch.relu((pesos * mapas).sum(dim=1, keepdim=True))` | Multiplica cada mapa por su peso $\alpha_k$, suma los 128 mapas (`dim=1`) y aplica **ReLU** para quedarse solo con zonas que empujan *positivamente* hacia esa clase (`(N, 1, 8, 8)`). |
| 10 | `    cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)[:, 0]` | Agranda suavemente el mapa de calor de 8×8 a 32×32 mediante interpolación bilineal y quita el canal 1 redundante → `(N, 32, 32)`. |
| 11 | `    maximos = cam.flatten(1).max(dim=1).values.clamp(min=1e-8)` | Encuentra el valor máximo de cada mapa de calor individual y lo acota por abajo a `1e-8` para evitar división por cero si un mapa quedó todo en 0. |
| 12 | `    return (cam / maximos[:, None, None]).detach().cpu().numpy()` | Normaliza cada mapa al rango `[0, 1]`, lo desengancha del grafo, lo baja a CPU y lo devuelve como NumPy. |
| 15 | `def mapa_de_gradientes(modelo, imagenes, clases):` | Calcula el **mapa de saliencia** clásico (sensibilidad de la clase respecto a cada píxel de la foto). |
| 16 | `    modelo.eval()` | Pone la CNN en modo evaluación. |
| 17 | `    imagenes = torch.as_tensor(imagenes, dtype=torch.float32).to(dispositivo).requires_grad_(True)` | **Clave**: marca `.requires_grad_(True)` sobre las **imágenes de entrada** para que PyTorch permita diferenciar respecto a los píxeles. |
| 18 | `    logits = modelo(imagenes)` | Pasada *forward* normal para obtener los 10 *logits*. |
| 19 | `    puntajes = logits[torch.arange(len(clases), device=dispositivo), torch.as_tensor(clases).to(dispositivo)]` | Extrae el puntaje de la clase a explicar en cada imagen. |
| 20 | `    gradientes = torch.autograd.grad(puntajes.sum(), imagenes)[0]` | Calcula $\partial y^c / \partial x$ de forma `(N, 3, 32, 32)`. |
| 21 | `    mapa = gradientes.abs().max(dim=1).values` | Toma el valor absoluto y se queda con el máximo entre los 3 canales RGB en cada píxel `(N, 32, 32)` (fórmula clásica de Simonyan et al., 2013). |
| 22 | `    maximos = mapa.flatten(1).max(dim=1).values.clamp(min=1e-8)` | Máximo por imagen protegido contra cero. |
| 23 | `    return (mapa / maximos[:, None, None]).cpu().numpy()` | Normaliza a `[0, 1]` y devuelve el arreglo NumPy. |
| 26 | `# un acierto con confianza alta de cada clase` | Comentario de la selección de ejemplos. |
| 27 | `indices_aciertos = []` | Lista que guardará 10 índices (uno por clase). |
| 28 | `for clase in range(10):` | Itera de `avión` (0) a `camión` (9). |
| 29 | `    candidatos = np.where((y_prueba_cifar == clase) & (prediccion_cnn == clase))[0]` | Busca todas las fotos de prueba de esa clase que la CNN acertó. |
| 30 | `    mejor = candidatos[np.argsort(-probabilidades_cnn[candidatos, clase])][:1]` | Ordena los aciertos de mayor a menor confianza en esa clase y toma el top 1. |
| 31 | `    if len(mejor) == 0:` | Salvaguarda (útil en `MODO_PRUEBA` si con 1 época alguna clase no tuvo ningún acierto). |
| 32 | `        mejor = np.where(y_prueba_cifar == clase)[0][:1]` | En ese caso raro, toma la primera foto real de esa clase. |
| 33 | `    indices_aciertos.append(int(mejor[0]))` | Añade el índice entero elegido a la lista. |
| 34 | `indices_aciertos = np.array(indices_aciertos)` | Convierte la lista a arreglo de NumPy. |
| 35 | `cam_aciertos = grad_cam(modelo_cnn, X_prueba_cifar[indices_aciertos], prediccion_cnn[indices_aciertos])` | Calcula los 10 mapas Grad-CAM para esos aciertos. |
| 36 | `gradiente_aciertos = mapa_de_gradientes(modelo_cnn, X_prueba_cifar[indices_aciertos], prediccion_cnn[indices_aciertos])` | Calcula los 10 mapas de gradientes (saliencia) para compararlos visualmente. |
| 38 | `figura, ejes = plt.subplots(3, 10, figsize=(16, 5.4))` | Crea cuadrícula de 3 filas × 10 columnas. |
| 39 | `for i in range(10):` | Para cada una de las 10 fotos elegidas... |
| 40 | `    indice = indices_aciertos[i]` | Índice en `imagenes_prueba`. |
| 41 | `    ejes[0, i].imshow(imagenes_prueba[indice])` | Fila 0: foto original nítida (sin normalizar). |
| 42 | `    ejes[0, i].set_title(CLASES_CIFAR[prediccion_cnn[indice]] + "\n" + str(round(probabilidades_cnn[indice].max() * 100)) + " %",` | Pone como título la clase predicha y su confianza en porcentaje. |
| 43 | `                         fontsize=9)` | Tamaño de fuente del título. |
| 44 | `    ejes[1, i].imshow(imagenes_prueba[indice])` | Fila 1: primero dibuja la foto original de fondo... |
| 45 | `    ejes[1, i].imshow(cam_aciertos[i], cmap="jet", alpha=0.45)` | ...y encima superpone el mapa Grad-CAM semitransparente (`alpha=0.45`, rojo = máxima importancia, azul = nula). |
| 46 | `    ejes[2, i].imshow(gradiente_aciertos[i], cmap="gray")` | Fila 2: dibuja el mapa de gradientes en escala de grises (blanco = píxel más sensible). |
| 47 | `    for fila in range(3):` | Recorre las 3 filas de esa columna. |
| 48 | `        ejes[fila, i].axis("off")` | Quita los bordes y números de ejes. |
| 49 | `ejes[0, 0].text(-6, 16, "Foto", rotation=90, va="center")` | Escribe la etiqueta vertical "Foto" a la izquierda de la fila 0. |
| 50 | `ejes[1, 0].text(-6, 16, "Grad-CAM", rotation=90, va="center")` | Escribe la etiqueta vertical "Grad-CAM" a la izquierda de la fila 1. |
| 51 | `ejes[2, 0].text(-6, 16, "Gradientes", rotation=90, va="center")` | Escribe la etiqueta vertical "Gradientes" a la izquierda de la fila 2. |
| 52 | `plt.suptitle("CNN — aciertos: ¿dónde mira la red?")` | Título principal de la figura. |
| 53 | `plt.tight_layout()` | Ajusta márgenes. |
| 54 | `plt.savefig(os.path.join(DIR_SALIDAS, "gradcam_aciertos.png"), dpi=130, bbox_inches="tight")` | Guarda la imagen en alta resolución dentro de `salidas/`. |
| 55 | `plt.show()` | Muestra la figura en el notebook. |

### Conceptos y generalidades
- **Grad-CAM vs Hooks de PyTorch**: Aquí `CNNCifar` expone `mapas` directamente vía `mapas_y_logits`, por lo que basta `torch.autograd.grad(puntajes.sum(), mapas)[0]`. Si usáramos una ResNet preentrenada sin tocar su clase, usaríamos `capa.register_forward_hook(...)` para capturar las activaciones y `capa.register_full_backward_hook(...)` para capturar los gradientes, y **siempre** llamaríamos `h_fwd.remove()` y `h_bwd.remove()` al final.
- **Por qué se diferencia el *logit* crudo y no el `softmax`**: En el `softmax`, subir la probabilidad de una clase puede deberse a bajar el puntaje de otras clases, introduciendo gradientes cruzados confusos; diferenciar el *logit* $y^c$ aísla exactamente qué evidencia suma para la clase $c$.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `torch.relu(...)` en la línea 9 de `grad_cam`?**
   Aparecerían valores negativos en el mapa de calor, correspondientes a características que pertenecen a **otras clases** (evidencia en contra de la clase $c$). Al normalizar o pintar con `jet`, esas regiones distorsionarían la escala visual y ensuciarían la localización del objeto de interés.
2. **¿Qué pasa si calculamos Grad-CAM sobre `bloque1` (primera capa conv, 32×32) en lugar de `bloque3` (última capa conv, 8×8)?**
   El mapa tendría más resolución espacial (32×32), pero `bloque1` solo detecta **bordes simples, texturas y colores de bajo nivel**, no conceptos semánticos como "ala de avión" o "cabeza de perro". Verías iluminados todos los contornos y rayas del fondo en lugar del objeto que decidió la clase.
3. **Si implementáramos Grad-CAM con hooks (`register_forward_hook` / `register_full_backward_hook`) y olvidáramos llamar `hook.remove()`, ¿qué pasaría?**
   Cada llamada a `grad_cam` añadiría un hook nuevo que jamás se borra: se acumularían decenas o miles de hooks reteniendo referencias a tensores y grafos en GPU/RAM (**fuga de memoria** / *memory leak*) y ralentizando cada pasada *forward/backward*.
4. **¿Qué pasa si olvidamos `.requires_grad_(True)` en `mapa_de_gradientes` (L17)?**
   PyTorch lanzaría `RuntimeError: One of the differentiated Tensors does not require grad`, porque los tensores de entrada de datos, a diferencia de los pesos de las capas, tienen `requires_grad=False` por defecto.

---

## Celda de código #10 — Diagnóstico de errores con Grad-CAM: clase predicha vs clase real (Celda 21 del notebook)

**¿Qué hace esta celda en cristiano?**
Busca los 8 errores donde la CNN estaba **más segura pero equivocada** y dibuja para cada uno dos mapas Grad-CAM distintos: el de la clase que **predijo mal** (qué la engañó) y el de la clase **verdadera** (dónde habría tenido que mirar para acertar).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `errores = np.where(prediccion_cnn != y_prueba_cifar)[0]` | Obtiene los índices de todas las fotos de prueba donde la CNN falló. |
| 2 | `errores = errores[np.argsort(-probabilidades_cnn[errores].max(axis=1))][:8]` | Ordena esos errores de mayor a menor confianza máxima de la red y toma los 8 errores "más arrogantes". |
| 3 | `cam_predicha = grad_cam(modelo_cnn, X_prueba_cifar[errores], prediccion_cnn[errores])` | Calcula Grad-CAM pidiendo explicación de la clase **incorrecta** que ganó. |
| 4 | `cam_real = grad_cam(modelo_cnn, X_prueba_cifar[errores], y_prueba_cifar[errores])` | Calcula Grad-CAM sobre las **mismas fotos**, pero pidiendo explicación de la clase **correcta**. |
| 6 | `figura, ejes = plt.subplots(3, 8, figsize=(14, 5.6))` | Crea una rejilla de 3 filas × 8 columnas (foto original, CAM predicha, CAM real). |
| 7 | `for i in range(len(errores)):` | Recorre los 8 errores seleccionados. |
| 8 | `    indice = errores[i]` | Índice de la foto en el conjunto de prueba. |
| 9 | `    ejes[0, i].imshow(imagenes_prueba[indice])` | Fila 0: muestra la foto original. |
| 10 | `    ejes[0, i].set_title("real: " + CLASES_CIFAR[y_prueba_cifar[indice]], fontsize=9)` | Título superior con la etiqueta verdadera. |
| 11 | `    ejes[1, i].imshow(imagenes_prueba[indice])` | Fila 1: foto original de base. |
| 12 | `    ejes[1, i].imshow(cam_predicha[i], cmap="jet", alpha=0.45)` | Superpone el Grad-CAM de la clase equivocada. |
| 13 | `    ejes[1, i].set_title("dice: " + CLASES_CIFAR[prediccion_cnn[indice]] + " " +` | Título indicando qué predijo la CNN... |
| 14 | `                         str(round(probabilidades_cnn[indice].max() * 100)) + " %", fontsize=9)` | ...y con qué porcentaje de seguridad se equivocó. |
| 15 | `    ejes[2, i].imshow(imagenes_prueba[indice])` | Fila 2: foto original de base. |
| 16 | `    ejes[2, i].imshow(cam_real[i], cmap="jet", alpha=0.45)` | Superpone el Grad-CAM de la clase verdadera (contraste contrafactual visual). |
| 17 | `    ejes[2, i].set_title("CAM de " + CLASES_CIFAR[y_prueba_cifar[indice]], fontsize=9)` | Título de la fila inferior. |
| 18 | `    for fila in range(3):` | Recorre las 3 filas de esta columna. |
| 19 | `        ejes[fila, i].axis("off")` | Oculta los ejes. |
| 20 | `plt.suptitle("CNN — errores con más confianza: Grad-CAM de la clase predicha (medio) y de la real (abajo)")` | Título general. |
| 21 | `plt.tight_layout()` | Ajusta márgenes. |
| 22 | `plt.savefig(os.path.join(DIR_SALIDAS, "gradcam_errores.png"), dpi=130, bbox_inches="tight")` | Guarda la figura en `salidas/gradcam_errores.png`. |
| 23 | `plt.show()` | Muestra la figura. |

### Conceptos y generalidades
- **Discriminación por clase de Grad-CAM**: Una gran virtud de Grad-CAM frente a métodos sin clase (como la atención pura) es que permite preguntar *"¿por qué dijiste perro?"* y luego, en la **misma foto**, preguntar *"¿y qué ves de gato?"*. Si ambos mapas se fijan en lugares distintos, se entiende exactamente qué confundió a la red (p. ej. una foto con dos objetos o un fondo engañoso).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué elegir los errores con *mayor* confianza en vez de los de *menor* confianza (L2)?**
   En un error con confianza 35 % la red ya estaba dudando entre varias clases (foto ambigua o borrosa). En cambio, un error con 98 % de confianza revela **fallos graves del modelo**: atajos de fondo, confusiones sistemáticas o incluso etiquetas mal anotadas en el dataset.

---

## Celda de código #11 — Experimento de "tapar el centro vs tapar el borde" para medir sesgo de fondo (Celda 23 del notebook)

**¿Qué hace esta celda en cristiano?**
Diseña una prueba experimental súper ingeniosa: tapa con gris medio (`0`) exactamente **256 píxeles** (un cuarto de la foto) en el **centro** (ocultando el objeto) y, por separado, exactamente **256 píxeles** en el **borde** (ocultando el fondo), y compara cuánto cae el *recall* de cada una de las 10 clases. Así comprobamos cuantitativamente si la CNN se apoya en el contexto (cielo, agua, pasto).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `mascara_centro = np.zeros((32, 32), dtype=bool)` | Crea una matriz booleana 32×32 toda en `False`. |
| 2 | `mascara_centro[8:24, 8:24] = True` | Marca el cuadrado central de 16×16 (`16 × 16 = 256` píxeles) como `True`. |
| 3 | `# marco exterior con la misma cantidad de píxeles (256): un marco de 2 píxeles tiene 240, se completan 16 más` | Comentario clave: para que la comparación sea justa, ambas máscaras deben tapar **exactamente 256 píxeles**. |
| 4 | `mascara_borde = np.zeros((32, 32), dtype=bool)` | Crea la máscara del marco exterior toda en `False`. |
| 5 | `mascara_borde[:2, :] = True` | Tapa las 2 primeras filas (arriba). |
| 6 | `mascara_borde[-2:, :] = True` | Tapa las 2 últimas filas (abajo). |
| 7 | `mascara_borde[:, :2] = True` | Tapa las 2 primeras columnas (izquierda). |
| 8 | `mascara_borde[:, -2:] = True` | Tapa las 2 últimas columnas (derecha). Un marco de grosor 2 en 32×32 suma `32² - 28² = 240` píxeles. |
| 9 | `faltan = int(mascara_centro.sum() - mascara_borde.sum())` | Calcula cuántos píxeles faltan para empatar exactamente con 256 (`256 - 240 = 16`). |
| 10 | `mascara_borde[2, 2:2 + faltan] = True` | Marca 16 píxeles extra pegados al borde superior interior para igualar exactamente los 256 píxeles. |
| 11 | `print("Píxeles tapados -> centro:", mascara_centro.sum(), "\| borde:", mascara_borde.sum())` | Verifica en consola que ambos suman 256. |
| 13 | `X_sin_centro = X_prueba_cifar.copy()` | Copia las fotos de prueba normalizadas para no destruir el original. |
| 14 | `X_sin_centro[:, :, mascara_centro] = 0` | Pone a `0` (gris medio del dataset) los 3 canales de los 256 píxeles centrales en las 10 000 fotos. |
| 15 | `X_sin_borde = X_prueba_cifar.copy()` | Copia de nuevo las fotos de prueba. |
| 16 | `X_sin_borde[:, :, mascara_borde] = 0` | Pone a `0` (gris medio) los 256 píxeles del borde en todas las fotos. |
| 17 | `prediccion_sin_centro = predecir_probabilidades(modelo_cnn, X_sin_centro).argmax(axis=1)` | Predice las clases cuando el centro está tapado. |
| 18 | `prediccion_sin_borde = predecir_probabilidades(modelo_cnn, X_sin_borde).argmax(axis=1)` | Predice las clases cuando el borde está tapado. |
| 20 | `filas = []` | Lista para construir la tabla comparativa por clase. |
| 21 | `for clase in range(10):` | Recorre las 10 clases de CIFAR-10. |
| 22 | `    de_la_clase = y_prueba_cifar == clase` | Máscara booleana de las fotos que realmente pertenecen a esa clase. |
| 23 | `    filas.append({"clase": CLASES_CIFAR[clase],` | Añade el nombre de la clase. |
| 24 | `                  "foto completa": (prediccion_cnn[de_la_clase] == clase).mean(),` | Recall original (proporción de fotos de esa clase acertadas). |
| 25 | `                  "sin borde": (prediccion_sin_borde[de_la_clase] == clase).mean(),` | Recall cuando tapamos el fondo exterior. |
| 26 | `                  "sin centro": (prediccion_sin_centro[de_la_clase] == clase).mean()})` | Recall cuando tapamos el objeto central. Si sigue alto (p. ej. 40–60 % en barco/avión/auto), ¡el modelo usa mucho contexto/bordes! |
| 27 | `tapar = pd.DataFrame(filas).set_index("clase")` | Convierte la lista en DataFrame indexado por clase. |
| 28 | `print(tapar.round(3).to_string())` | Imprime la tabla numérica. |
| 29 | `print("\nCon el centro tapado, ¿qué predice la red? (porcentaje de todas las fotos)")` | Encabezado para detectar si el cuadrado gris induce un sesgo hacia una clase concreta. |
| 30 | `print((pd.Series(prediccion_sin_centro).map(lambda c: CLASES_CIFAR[c]).value_counts(normalize=True) * 100).round(1).to_string())` | Muestra la distribución porcentual de predicciones con el centro tapado (chequeo de control: si el modelo dijera "barco" al 60 % de *todas* las fotos grises, el alto recall de barco sería trampa). |
| 32 | `figura, eje = plt.subplots(figsize=(11, 3.8))` | Crea el lienzo para el gráfico de barras agrupadas. |
| 33 | `posiciones = np.arange(10)` | Coordenadas X `0..9` para las 10 clases. |
| 34 | `eje.bar(posiciones - 0.27, tapar["foto completa"], width=0.27, color=COLOR_GRIS, label="Foto completa")` | Barra izquierda (gris): recall completo. |
| 35 | `eje.bar(posiciones, tapar["sin borde"], width=0.27, color=COLOR_AZUL, label="Borde tapado")` | Barra central (azul): recall sin borde. |
| 36 | `eje.bar(posiciones + 0.27, tapar["sin centro"], width=0.27, color=COLOR_NARANJA, label="Centro tapado")` | Barra derecha (naranja): recall sin centro. |
| 37 | `eje.axhline(0.1, color="black", linestyle=":", label="Azar (10 %)")` | Línea horizontal punteada en 0.10 (lo que acertaría tirar un dado de 10 caras). |
| 38 | `eje.set_xticks(posiciones)` | Pone las marcas del eje X. |
| 39 | `eje.set_xticklabels(CLASES_CIFAR)` | Pone los nombres de las 10 clases. |
| 40 | `eje.set_ylabel("Recall de la clase")` | Etiqueta del eje Y. |
| 41 | `eje.set_title("CNN — recall por clase al tapar el centro o el borde de la foto")` | Título del gráfico. |
| 42 | `eje.legend(fontsize=8)` | Muestra la leyenda. |
| 43 | `plt.tight_layout()` | Ajusta márgenes. |
| 44 | `plt.savefig(os.path.join(DIR_SALIDAS, "cifar_tapar_centro.png"), dpi=130, bbox_inches="tight")` | Guarda la gráfica en `salidas/`. |
| 45 | `plt.show()` | Muestra la gráfica. |

### Conceptos y generalidades
- **Control experimental en XAI**: Igualar el número exacto de píxeles tapados (256 vs 256) y revisar la distribución global de predicciones (L30) evita falsas conclusiones; por ejemplo, distinguir entre *"la red reconoce barcos por el agua azul"* vs *"la red confunde un parche gris con un avión o camión"*.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en vez de poner `= 0` (gris medio tras Z-score) pusiéramos `= -10` o negro puro antes de normalizar?**
   Introducirías un parche de altísimo contraste fuera de distribución (como un bloque negro antinatural con bordes duros). Las convoluciones responderían fuertemente a los 4 bordes del cuadrado artificial en lugar de simplemente "quitar información".
2. **¿Por qué es tan importante la línea 30 (`value_counts` de `prediccion_sin_centro`)?**
   Imagina que el cuadrado gris central hace que la red prediga `avión` en el 50 % de todas las fotos. Entonces el recall de `avión` sin centro sería altísimo, pero no porque la red leyera el cielo sino porque el parche gris le parece un avión. La línea 30 descarta (o revela) ese sesgo artefactual.

---

## Celda de código #12 — Prueba de borrado (fidelidad) para Grad-CAM vs Mapa de gradientes (Celda 25 del notebook)

**¿Qué hace esta celda en cristiano?**
Pone a prueba la **fidelidad** de Grad-CAM y del mapa de gradientes sobre 1 000 fotos de prueba: borra (pone en gris medio) el 10 % y el 20 % de los píxeles que cada método señala como más importantes, mide cuánto cae la probabilidad de la clase predicha frente a borrar el mismo porcentaje al azar, y guarda los resultados en `fidelidad`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def borrar_pixeles(imagenes, mascara):` | Función de borrado específica para imágenes que pasaremos a `prueba_de_borrado`. |
| 2 | `    salida = imagenes.copy()` | Copia el bloque de imágenes `(N, 3, 32, 32)` para no alterar el original. |
| 3 | `    mascara_2d = mascara.reshape(len(imagenes), 32, 32)` | Reconstruye la máscara aplanada `(N, 1024)` de vuelta a 2D `(N, 32, 32)`. |
| 4 | `    for i in range(len(imagenes)):` | Recorre cada imagen de la muestra. |
| 5 | `        salida[i][:, mascara_2d[i]] = 0` | Pone a `0` (gris medio) los 3 canales RGB en todos los píxeles marcados `True`. |
| 6 | `    return salida` | Devuelve las imágenes modificadas. |
| 9 | `def probabilidades_cnn_funcion(imagenes):` | Envoltorio con firma simple `f(entradas) -> probabilidades` que espera `prueba_de_borrado`. |
| 10 | `    return predecir_probabilidades(modelo_cnn, imagenes)` | Llama al predictor por lotes de la CNN. |
| 13 | `muestra_borrado = np.random.RandomState(SEMILLA).choice(len(y_prueba_cifar), min(1000, len(y_prueba_cifar)), replace=False)` | Selecciona al azar (de forma reproducible) 1 000 índices del conjunto de prueba sin repetición. |
| 14 | `X_muestra = X_prueba_cifar[muestra_borrado]` | Extrae esas 1 000 fotos. |
| 15 | `clases_muestra = prediccion_cnn[muestra_borrado]` | Toma las clases **predichas** por la CNN (la fidelidad evalúa si la explicación refleja por qué el modelo predijo *lo que predijo*, acertara o fallara). |
| 16 | `importancia_cam = []` | Acumulará los mapas Grad-CAM calculados por lotes de 250 para no saturar VRAM. |
| 17 | `importancia_gradiente = []` | Acumulará los mapas de saliencia por lotes de 250. |
| 18 | `for inicio in range(0, len(X_muestra), 250):` | Avanza en bloques de 250 imágenes. |
| 19 | `    importancia_cam.append(grad_cam(modelo_cnn, X_muestra[inicio:inicio + 250], clases_muestra[inicio:inicio + 250]))` | Calcula Grad-CAM para este bloque. |
| 20 | `    importancia_gradiente.append(mapa_de_gradientes(modelo_cnn, X_muestra[inicio:inicio + 250], clases_muestra[inicio:inicio + 250]))` | Calcula el mapa de gradientes para este bloque. |
| 21 | `importancia_cam = np.concatenate(importancia_cam).reshape(len(X_muestra), -1)` | Une los bloques y aplana cada mapa 32×32 a un vector de 1 024 importancias `(1000, 1024)`. |
| 22 | `importancia_gradiente = np.concatenate(importancia_gradiente).reshape(len(X_muestra), -1)` | Lo mismo para el mapa de gradientes `(1000, 1024)`. |
| 24 | `for fraccion in [0.1, 0.2]:` | Evalúa dos niveles de borrado: 10 % (102 píxeles) y 20 % (205 píxeles). |
| 25 | `    for nombre_metodo, importancia in [("Grad-CAM", importancia_cam), ("Gradientes", importancia_gradiente)]:` | Evalúa ambos métodos de visión por separado. |
| 26 | `        # se suma un ruido minúsculo para desempatar los píxeles con el mismo valor (Grad-CAM tiene zonas planas)` | Comentario muy importante: tras el `ReLU` de Grad-CAM muchos píxeles valen exactamente `0.0`. |
| 27 | `        importancia_desempate = importancia + np.random.RandomState(SEMILLA).rand(*importancia.shape) * 1e-6` | Suma un ruido diminuto (`0.000001`) para que, si hay empates en 0, `argsort` no borre sistemáticamente la esquina superior izquierda (orden de lectura), sino al azar entre empatados. |
| 28 | `        r = prueba_de_borrado(probabilidades_cnn_funcion, X_muestra, clases_muestra, importancia_desempate,` | Ejecuta el test común de borrado y obtiene `p_original`, `caida_explicacion` y `caida_azar`. |
| 29 | `                              borrar_pixeles, fraccion)` | Pasa la función de borrado de píxeles y la fracción (0.1 o 0.2). |
| 30 | `        fidelidad.append({"dominio": "Visión (CIFAR-10)", "modelo": "CNN", "metodo": nombre_metodo,` | Registra la fila en la tabla global `fidelidad` para la Parte E. |
| 31 | `                          "fraccion_borrada": fraccion, **r})` | Desempaqueta las claves de `r` dentro del diccionario. |
| 32 | `        print(nombre_metodo, "\| borrando", int(fraccion * 100), "% de los píxeles -> p original",` | Imprime el encabezado del resultado. |
| 33 | `              round(r["p_original"], 3), "\| caída con la explicación", round(r["caida_explicacion"], 3),` | Imprime la probabilidad inicial y cuánto cayó siguiendo la explicación. |
| 34 | `              "\| caída al azar", round(r["caida_azar"], 3))` | Imprime la caída de referencia al borrar al azar. |

### Conceptos y generalidades
- **Evaluación de fidelidad vs estética visual**: Muchas veces el mapa de gradientes parece más "feo/ruidoso" al ojo humano que Grad-CAM, pero en la prueba de borrado puede provocar una caída comparable o incluso mayor porque señala píxeles puntuales a los que la CNN es localmente muy sensible (mientras Grad-CAM borra bloques contiguos de resolución 8×8).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué en L15 usamos `prediccion_cnn[muestra_borrado]` y no `y_prueba_cifar[muestra_borrado]`?**
   Porque estamos auditando la **fidelidad de la explicación respecto a la decisión del modelo**: si la CNN predijo "perro" (aunque la foto fuese un gato), queremos saber si borrar lo que Grad-CAM señaló para "perro" hace caer la confianza del modelo en "perro".
2. **¿Qué pasa si quitamos el ruido de desempate en L27 (`* 1e-6`)?**
   Cuando Grad-CAM tiene zonas amplias en 0 (por el `ReLU`), si hay empates `np.argsort` desempata por índice de fila/columna y empezaría a borrar píxeles pegados a la esquina superior izquierda `(0, 0)` en vez de elegir aleatoriamente entre los empatados, sesgando el resultado.


---

# Parte B — Series temporales: ECG5000 con BiLSTM + atención y gradientes integrados

## Celda de código #13 — Descarga, lectura y exploración básica de ECG5000 (Celda 28 del notebook)

**¿Qué hace esta celda en cristiano?**
Descarga `ECG5000.zip`, lee los archivos oficiales de entrenamiento (500 latidos) y prueba (4 500 latidos), los une en una sola matriz de 5 000 latidos × 140 instantes, pasa las clases de `1..5` a `0..4` y muestra el fortísimo desbalance de clases y que cada latido ya viene normalizado (media ~0, desviación ~1).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `ruta_ecg = os.path.join(DIR_DATOS, "ECG5000.zip")` | Construye la ruta local `datos/ECG5000.zip`. |
| 2 | `if not os.path.exists(ruta_ecg):` | Solo descarga si el zip no está guardado ya en disco. |
| 3 | `    urllib.request.urlretrieve("https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip", ruta_ecg)` | Descarga el dataset oficial de ECG5000 desde el repositorio UCR/aeon. |
| 4 | `partes_ecg = []` | Lista donde guardaremos los dos bloques (TRAIN y TEST) antes de juntarlos. |
| 5 | `with zipfile.ZipFile(ruta_ecg) as archivo:` | Abre el zip en modo lectura (se cierra automáticamente al salir del `with`). |
| 6 | `    for nombre in ["ECG5000_TRAIN.txt", "ECG5000_TEST.txt"]:` | Recorre los dos archivos de texto contenidos dentro del zip. |
| 7 | `        texto = archivo.read(nombre).decode("utf-8")` | Lee los bytes del archivo interno y los decodifica como texto UTF-8. |
| 8 | `        partes_ecg.append(np.array([linea.split() for linea in texto.strip().split("\n")], dtype="float32"))` | Divide en líneas, separa cada número por espacios y lo convierte a matriz `float32` donde la columna 0 es la clase y las 140 siguientes son el latido. |
| 9 | `ecg = np.concatenate(partes_ecg)` | Junta las 500 filas oficiales de train y las 4 500 de test en una sola tabla `(5000, 141)`. |
| 10 | `y_ecg = ecg[:, 0].astype(int) - 1` | Extrae la primera columna (etiquetas `1..5`) y resta 1 para dejarlas en `0..4` (requisito de `CrossEntropyLoss` en PyTorch). |
| 11 | `X_ecg = ecg[:, 1:]` | Extrae las 140 muestras temporales de cada latido `(5000, 140)`. |
| 12 | `CLASES_ECG = ["Normal", "R-on-T", "PVC", "SP", "UB"]` | Nombres clínicos de los 5 tipos de latido cardíaco (Normal + 4 tipos de arritmia/anomalía). |
| 13 | `print("Latidos:", X_ecg.shape[0], "\| largo de cada latido:", X_ecg.shape[1])` | Imprime `5000` latidos y `140` muestras por latido. |
| 14 | `print("Valores faltantes:", np.isnan(X_ecg).sum())` | Verifica que no haya `NaN` ([[valores-faltantes]] = 0). |
| 15 | `conteo_ecg = pd.Series(y_ecg).map(lambda c: CLASES_ECG[c]).value_counts()` | Traduce `0..4` a los nombres clínicos y cuenta cuántos latidos hay de cada tipo. |
| 16 | `print((pd.DataFrame({"latidos": conteo_ecg, "%": (conteo_ecg / len(y_ecg) * 100).round(1)})).to_string())` | Imprime la tabla de frecuencias y porcentajes (revela el gran [[desbalance-de-clases]]: Normal ~58 %, R-on-T ~35 %, mientras PVC ~1.9 % y UB apenas ~0.5 %). |
| 17 | `print("Media y desviación de cada latido (ya vienen normalizados):", X_ecg.mean(axis=1).mean().round(3),` | Comprueba que la media por latido ya es prácticamente 0. |
| 18 | `      X_ecg.std(axis=1).mean().round(3))` | Comprueba que la desviación estándar por latido ya es prácticamente 1. |

### Conceptos y generalidades
- **[[series-de-tiempo]] univariadas**: Cada ejemplo es una curva de 140 voltajes muestreados a lo largo de un ciclo cardíaco.
- **Por qué se juntan TRAIN + TEST antes de volver a dividir**: La partición oficial de UCR deja solo 500 latidos para entrenar (con apenas 2 latidos de la clase `UB`, imposible de aprender). Unirlos y hacer 70/15/15 estratificado da 3 500 latidos para entrenamiento y permite que todas las clases estén representadas en los 3 conjuntos.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos restar `1` en `y_ecg = ecg[:, 0].astype(int) - 1` (L10)?**
   PyTorch lanzaría inmediatamente `IndexError: Target 5 is out of bounds` en `CrossEntropyLoss`, porque con 5 clases las etiquetas válidas son obligatoriamente `0, 1, 2, 3, 4`.
2. **¿Qué habría pasado si usáramos la división oficial de UCR (500 train / 4 500 test)?**
   La clase `UB` tendría solo 2 ejemplos en entrenamiento (y 0 o 1 si además sacamos validación), por lo que ningún modelo podría aprenderla ni explicarla de forma fiable.

---

## Celda de código #14 — Visualización de los 5 tipos de latido y su latido medio (Celda 29 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja 5 gráficos lado a lado (uno por clase de latido): pinta en gris translúcido 25 latidos reales de cada clase y encima en rojo grueso su latido promedio, para ver a simple vista en qué partes del ciclo cardíaco (pico inicial, valle central, onda final) se diferencian las arritmias de un latido normal.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(1, 5, figsize=(17, 3.4), sharey=True)` | Crea 5 paneles en fila compartiendo la misma escala vertical (`sharey=True`) para comparar amplitudes justamente. |
| 2 | `tiempo = np.arange(X_ecg.shape[1])` | Vector `[0, 1, ..., 139]` que representa los 140 instantes del latido (también se reutilizará en celdas posteriores). |
| 3 | `for clase in range(5):` | Recorre las 5 clases de ECG. |
| 4 | `    latidos = X_ecg[y_ecg == clase]` | Filtra todos los latidos pertenecientes a esa clase. |
| 5 | `    for i in range(min(25, len(latidos))):` | Recorre hasta 25 ejemplos individuales (`min` protege si alguna clase tuviera menos de 25). |
| 6 | `        ejes[clase].plot(tiempo, latidos[i], color=COLOR_GRIS, alpha=0.25, linewidth=0.8)` | Dibuja cada latido individual muy finito y semitransparente para ver la variabilidad interna. |
| 7 | `    ejes[clase].plot(tiempo, latidos.mean(axis=0), color=COLOR_ROJO, linewidth=2, label="media")` | Dibuja encima la curva promedio en rojo fuerte para ver la morfología típica de esa clase. |
| 8 | `    ejes[clase].set_title(CLASES_ECG[clase] + " (" + str(len(latidos)) + ")")` | Pone en el título el nombre clínico y el total de latidos en el dataset. |
| 9 | `    ejes[clase].set_xlabel("Muestra")` | Etiqueta el eje horizontal (instante `0..139`). |
| 10 | `ejes[0].legend()` | Muestra la leyenda "media" solo en el primer panel para no repetirla 5 veces. |
| 11 | `plt.suptitle("ECG5000 — 25 latidos de cada clase y su latido medio")` | Título general de la figura. |
| 12 | `plt.tight_layout()` | Ajusta márgenes. |
| 13 | `plt.savefig(os.path.join(DIR_SALIDAS, "ecg_clases.png"), dpi=130, bbox_inches="tight")` | Guarda la gráfica en `salidas/ecg_clases.png`. |
| 14 | `plt.show()` | Muestra la figura. |

### Conceptos y generalidades
- **Visualización morfológica antes de XAI**: Ver dónde difiere el latido medio de `Normal` frente a `R-on-T`, `PVC`, `SP` y `UB` te permite juzgar después si las zonas iluminadas por Gradientes Integrados, Oclusión y Atención tienen **sentido fisiológico** real.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `sharey=True` en la línea 1?**
   Matplotlib reescalaría automáticamente cada uno de los 5 ejes Y por separado, haciéndote creer que un pico de amplitud 1.0 en una clase es igual de grande que uno de 3.5 en otra.

---

## Celda de código #15 — División estratificada 70/15/15 y cálculo de pesos de clase (Celda 32 del notebook)

**¿Qué hace esta celda en cristiano?**
Reparte los 5 000 latidos en 70 % entrenamiento, 15 % validación y 15 % prueba conservando la proporción de las 5 clases, imprime el conteo en cada partición y calcula los **pesos de clase inversos a la frecuencia** para que la función de pérdida penalice mucho más equivocarse en una arritmia rara (`UB`, `PVC`) que en un latido normal.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `indices_ecg = np.arange(len(y_ecg))` | Crea el vector de índices `0..4999`. |
| 2 | `indices_train_ecg, indices_resto = train_test_split(indices_ecg, test_size=0.3, stratify=y_ecg, random_state=SEMILLA)` | Separa 70 % entrenamiento (3 500) y 30 % resto (1 500) manteniendo exactamente las proporciones de cada clase. |
| 3 | `indices_val_ecg, indices_prueba_ecg = train_test_split(indices_resto, test_size=0.5, stratify=y_ecg[indices_resto],` | Parte el 30 % restante por la mitad: 15 % validación (750) y 15 % prueba (750), de nuevo estratificado. |
| 4 | `                                                       random_state=SEMILLA)` | Semilla fija para reproducibilidad. |
| 5 | `X_train_ecg = X_ecg[indices_train_ecg]` | Señales de entrenamiento `(3500, 140)`. |
| 6 | `y_train_ecg = y_ecg[indices_train_ecg]` | Etiquetas de entrenamiento. |
| 7 | `X_val_ecg = X_ecg[indices_val_ecg]` | Señales de validación `(750, 140)`. |
| 8 | `y_val_ecg = y_ecg[indices_val_ecg]` | Etiquetas de validación. |
| 9 | `X_prueba_ecg = X_ecg[indices_prueba_ecg]` | Señales de prueba `(750, 140)`. |
| 10 | `y_prueba_ecg = y_ecg[indices_prueba_ecg]` | Etiquetas de prueba. |
| 11 | `tabla_division = pd.DataFrame({"train": np.bincount(y_train_ecg, minlength=5), "val": np.bincount(y_val_ecg, minlength=5),` | Cuenta cuántos latidos de cada clase (`0..4`) quedaron en train y val (`minlength=5` garantiza siempre 5 filas). |
| 12 | `                               "prueba": np.bincount(y_prueba_ecg, minlength=5)}, index=CLASES_ECG)` | Añade el conteo de prueba y pone los nombres clínicos como índice. |
| 13 | `print(tabla_division.to_string())` | Muestra la tabla de distribución de clases por partición. |
| 15 | `conteo_train = np.bincount(y_train_ecg, minlength=5)` | Cuenta cuántas muestras por clase existen **solo en entrenamiento** (nunca mirar prueba). |
| 16 | `pesos_clase_ecg = len(y_train_ecg) / (5 * conteo_train)` | Fórmula estándar de pesos balanceados (`N / (K * n_k)`, igual que `class_weight="balanced"` de sklearn): las clases muy raras como `UB` reciben un peso altísimo y `Normal` un peso menor a 1. |
| 17 | `print("Pesos de clase:", dict(zip(CLASES_ECG, pesos_clase_ecg.round(2))))` | Imprime el peso asignado a cada clase. |

### Conceptos y generalidades
- **[[pesos-de-clase]] frente a [[desbalance-de-clases]]**: Sin pesos de clase, un modelo puede lograr >90 % de accuracy acertando `Normal` y `R-on-T` e ignorando casi por completo `PVC`, `SP` y `UB` (que son arritmias peligrosas). Ponderar la pérdida obliga al gradiente a prestarles atención.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `stratify=y_ecg` en L2–L3?**
   Con solo ~24 latidos `UB` en todo el dataset, por puro azar podrían caer 0 latidos `UB` en validación o en prueba, haciendo que `roc_auc_score` lance un error (no se puede calcular ROC-AUC de una clase ausente) o que no podamos evaluar la clase más rara.
2. **¿Qué pasa si calculamos `pesos_clase_ecg` usando `y_ecg` completo en vez de `y_train_ecg`?**
   Sería una pequeña [[fuga-de-informacion]] de las frecuencias del conjunto de prueba. Siempre se calculan solo con `train`.

---

## Celda de código #16 — Definición de la arquitectura `BiLSTMAtencion` (Celda 34 del notebook)

**¿Qué hace esta celda en cristiano?**
Construye la red principal para electrocardiogramas: una **LSTM bidireccional de 2 capas** que lee el latido de izquierda a derecha y de derecha a izquierda simultáneamente, seguida de una **capa de atención temporal** que asigna un peso (sumando 1) a cada uno de los 140 instantes para construir un vector resumen antes de clasificar en 5 clases.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `class BiLSTMAtencion(nn.Module):` | Define el modelo secuencial con módulo propio de atención interpretable. |
| 2 | `    def __init__(self, unidades=64, clases=5):` | Constructor: 64 neuronas ocultas por dirección (128 en total) y 5 clases de salida. |
| 3 | `        super().__init__()` | Inicializa la clase base `nn.Module`. |
| 4 | `        self.lstm = nn.LSTM(1, unidades, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)` | [[lstm]] bidireccional ([[rnn-bidireccional]]): entra 1 valor por paso temporal, 2 capas apiladas con 20 % de dropout entre la capa 1 y la 2; `batch_first=True` acepta `(N, T, F)`. Produce 128 salidas por paso (`64 adelante + 64 atrás`). |
| 5 | `        self.puntaje = nn.Sequential(nn.Linear(2 * unidades, 64), nn.Tanh(), nn.Linear(64, 1))` | Pequeña red de [[mecanismo-de-atencion]] aditiva (estilo Bahdanau): lee cada estado de 128 dimensiones y produce 1 puntaje escalar de "cuán importante es este instante". |
| 6 | `        self.dropout = nn.Dropout(0.3)` | Apaga el 30 % del vector resumen durante entrenamiento para regularizar. |
| 7 | `        self.salida = nn.Linear(2 * unidades, clases)` | Capa final que mapea el resumen de 128 dimensiones a los 5 logits de clase. |
| 9 | `    def logits_y_atencion(self, x):` | Método de explicabilidad: devuelve tanto los logits como los pesos de atención sobre los 140 instantes. |
| 10 | `        estados, _ = self.lstm(x.unsqueeze(-1))` | `x` entra con forma `(N, 140)`; `.unsqueeze(-1)` añade el eje de característica → `(N, 140, 1)`. La BiLSTM devuelve `estados` de forma `(N, 140, 128)` (descartamos `(h_n, c_n)` con `_`). |
| 11 | `        puntajes = self.puntaje(estados).squeeze(-1)` | Pasa los 140 estados por la red de atención → `(N, 140, 1)` y `.squeeze(-1)` quita el último 1 → `(N, 140)`. |
| 12 | `        atencion = torch.softmax(puntajes, dim=1)` | Aplica `softmax` a lo largo del tiempo (`dim=1`): convierte los 140 puntajes en pesos positivos que suman exactamente 1. |
| 13 | `        resumen = (atencion.unsqueeze(-1) * estados).sum(dim=1)` | Promedio ponderado en el tiempo: multiplica cada instante `(N, 140, 128)` por su peso de atención `(N, 140, 1)` y suma los 140 pasos → `(N, 128)`. |
| 14 | `        return self.salida(self.dropout(resumen)), atencion` | Devuelve `(logits, atencion)` con formas `(N, 5)` y `(N, 140)`. |
| 16 | `    def forward(self, x):` | Pasada estándar llamada por `entrenar_pytorch` y `predecir_probabilidades`. |
| 17 | `        logits, atencion = self.logits_y_atencion(x)` | Reutiliza el método anterior. |
| 18 | `        return logits` | Devuelve únicamente los 5 logits. |
| 21 | `torch.manual_seed(SEMILLA)` | Fija la semilla antes de inicializar la BiLSTM. |
| 22 | `modelo_lstm = BiLSTMAtencion()` | Crea la instancia del modelo. |
| 23 | `print("Parámetros BiLSTM + atención:", contar_parametros(modelo_lstm))` | Muestra el número total de parámetros (~142 K). |

### Conceptos y generalidades
- **¿Por qué bidireccional ([[rnn-bidireccional]]) en ECG?**: Al analizar un latido ya recortado entero, saber si un pico es una onda R normal o una arritmia depende tanto de lo que pasó *antes* como de lo que viene *después* (onda T).
- **Atención temporal como capa interpretable (¡con cautela!)**: En vez de usar solo el último estado `estados[:, -1, :]` (donde el inicio del latido ya se diluyó), la atención resume los instantes clave y nos regala un vector de 140 pesos. Más adelante pondremos a prueba si esos pesos de atención realmente son una explicación fiel.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos `.unsqueeze(-1)` en la línea 10 (`self.lstm(x)`)?**
   `x` tiene forma 2D `(N, 140)`, pero `nn.LSTM(..., input_size=1, batch_first=True)` espera 3D `(N, T, 1)`. PyTorch lanzaría un error de dimensiones esperando un tensor 3D con tamaño final 1.
2. **¿Qué pasa si hacemos `torch.softmax(puntajes, dim=0)` en vez de `dim=1` (L12)?**
   ¡Catástrofe silenciosa! `dim=0` normalizaría a través del **lote de pacientes** en vez de a través del **tiempo** de cada latido: la predicción de un paciente dependería de qué otros pacientes cayeron en su mismo lote.
3. **¿Qué pasa si ponemos `num_layers=1` manteniendo `dropout=0.2` en `nn.LSTM` (L4)?**
   El argumento `dropout` de `nn.LSTM` solo se aplica *entre* capas apiladas; con 1 sola capa PyTorch emite un `UserWarning` y el dropout no hace nada.

---

## Celda de código #17 — Entrenamiento de Regresión Logística, Random Forest y BiLSTM en ECG5000 (Celda 36 del notebook)

**¿Qué hace esta celda en cristiano?**
Entrena los tres modelos de series temporales sobre ECG5000: una **Regresión logística** balanceada (línea base lineal), un **Random Forest** balanceado de 300 árboles y la **BiLSTM + atención** con pesos de clase y recorte de gradientes (`clip_grad_norm = 1.0`), y dibuja las curvas de aprendizaje de la BiLSTM.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `inicio = time.time()` | Empieza a cronometrar la regresión logística. |
| 2 | `regresion_ecg = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)` | Crea regresión logística multiclase con pesos inversos a la frecuencia (`balanced`) y hasta 3 000 iteraciones para asegurar convergencia. |
| 3 | `regresion_ecg.fit(X_train_ecg, y_train_ecg)` | Entrena la regresión logística sobre los 140 valores del latido como si fueran 140 columnas. |
| 4 | `segundos_regresion_ecg = time.time() - inicio` | Guarda cuánto tardó en entrenar. |
| 5 | `inicio = time.time()` | Empieza a cronometrar el Random Forest. |
| 6 | `bosque_ecg = RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, n_jobs=-1,` | Crea un bosque de 300 árboles balanceados, exigiendo mínimo 2 latidos por hoja para frenar sobreajuste y usando todos los núcleos de CPU (`n_jobs=-1`). |
| 7 | `                                    random_state=SEMILLA)` | Fija la semilla del bosque. |
| 8 | `bosque_ecg.fit(X_train_ecg, y_train_ecg)` | Entrena el Random Forest. |
| 9 | `segundos_bosque_ecg = time.time() - inicio` | Guarda el tiempo de entrenamiento. |
| 11 | `EPOCAS_ECG = 1 if MODO_PRUEBA else 60` | 1 época en modo prueba; hasta 60 épocas en modo completo (frenará antes por *early stopping*). |
| 12 | `modelo_lstm, historial_lstm = entrenar_pytorch(modelo_lstm, "ecg_BiLSTM_atencion", X_train_ecg, y_train_ecg, X_val_ecg,` | Lanza (o carga de caché) el entrenamiento de la BiLSTM. |
| 13 | `                                               y_val_ecg, epocas=EPOCAS_ECG, tasa_aprendizaje=0.002, tamano_lote=64,` | Usa `lr=0.002` y lotes de 64 (más pequeños que en CIFAR porque hay solo 3 500 latidos). |
| 14 | `                                               paciencia=8, pesos_clase=pesos_clase_ecg, recorte_gradiente=1.0)` | Paciencia 8 (las pérdidas ponderadas oscilan más), pasa los `pesos_clase_ecg` y recorta gradientes a norma 1.0 contra explosión de gradientes. |
| 15 | `segundos_lstm = historial_lstm["segundos"].sum()` | Tiempo total de entrenamiento de la BiLSTM. |
| 16 | `graficar_historial({"BiLSTM + atención": historial_lstm}, "ECG5000")` | Dibuja las curvas de pérdida y accuracy de la BiLSTM. |

### Conceptos y generalidades
- **Por qué `recorte_gradiente=1.0` en la LSTM y no en la CNN**: En redes recurrentes ([[red-neuronal-recurrente]]), retropropagar a través de 140 pasos temporales multiplica Jacobianos 140 veces, lo que puede provocar **explosión de gradientes** ([[gradiente-desvaneciente]]). Recortar la norma global a 1.0 evita saltos catastróficos (`NaN`).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `pesos_clase=pesos_clase_ecg` en la BiLSTM y `class_weight="balanced"` en Regresión/RF?**
   El `accuracy` global incluso podría subir 1 o 2 puntos (porque acertaría casi todos los `Normal`), pero el **F1 macro** se desplomaría y el modelo dejaría pasar muchas arritmias raras (`PVC`, `SP`, `UB`) como si fueran normales.
2. **¿Qué pasa si quitamos `recorte_gradiente=1.0` en L14?**
   En algunas épocas la pérdida podría pegar picos violentos hacia arriba o divergir por explosión de gradientes al retropropagar 140 pasos hacia atrás.

---

## Celda de código #18 — Evaluación en ECG5000, auditoría clínica (anormal vs normal) y matrices de confusión (Celda 37 del notebook)

**¿Qué hace esta celda en cristiano?**
Evalúa los tres modelos en los 750 latidos de prueba, imprime el reporte por clase de la BiLSTM, hace una auditoría del **caso clínico crítico** (colapsando las 4 arritmias en "anormal" frente a "normal" para contar cuántos latidos peligrosos se escapan como normales) y dibuja las matrices de confusión de Random Forest y BiLSTM lado a lado.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `probabilidades_regresion_ecg = regresion_ecg.predict_proba(X_prueba_ecg)` | Probabilidades `(750, 5)` de la regresión logística en prueba. |
| 2 | `probabilidades_bosque_ecg = bosque_ecg.predict_proba(X_prueba_ecg)` | Probabilidades `(750, 5)` del Random Forest en prueba. |
| 3 | `probabilidades_lstm = predecir_probabilidades(modelo_lstm, X_prueba_ecg)` | Probabilidades `(750, 5)` de la BiLSTM + atención en prueba. |
| 4 | `registrar("Series (ECG5000)", "Regresión logística", y_prueba_ecg, probabilidades_regresion_ecg, segundos_regresion_ecg)` | Registra accuracy, F1 macro y ROC-AUC de la regresión logística. |
| 5 | `registrar("Series (ECG5000)", "Random Forest", y_prueba_ecg, probabilidades_bosque_ecg, segundos_bosque_ecg)` | Registra las métricas del Random Forest. |
| 6 | `registrar("Series (ECG5000)", "BiLSTM + atención", y_prueba_ecg, probabilidades_lstm, segundos_lstm)` | Registra las métricas de la BiLSTM. |
| 7 | `prediccion_lstm = probabilidades_lstm.argmax(axis=1)` | Clase predicha (`0..4`) por la BiLSTM para cada latido de prueba. |
| 8 | `print()` | Línea en blanco separadora. |
| 9 | `print(classification_report(y_prueba_ecg, prediccion_lstm, target_names=CLASES_ECG, digits=3, zero_division=0))` | Reporte detallado por clase (`zero_division=0` evita warnings si una clase rara como `UB` no recibe predicciones en modo prueba). |
| 11 | `# el caso crítico: ¿cuántos latidos anormales se dan por normales? (normal = 0 contra todo lo demás)` | Comentario de la métrica clínica de seguridad. |
| 12 | `print("Caso crítico — latido anormal (clases 2 a 5) contra normal:")` | Encabezado de la tabla de sensibilidad/especificidad clínica. |
| 13 | `for nombre, probabilidades in [("Regresión logística", probabilidades_regresion_ecg), ("Random Forest", probabilidades_bosque_ecg),` | Recorre los 3 modelos para compararlos bajo el mismo criterio clínico. |
| 14 | `                               ("BiLSTM + atención", probabilidades_lstm)]:` | Completa la lista de los 3 modelos. |
| 15 | `    anormal_real = y_prueba_ecg != 0` | Máscara binaria verdadera: `True` si es cualquier arritmia (`1..4`), `False` si es `Normal` (`0`). |
| 16 | `    anormal_predicho = probabilidades.argmax(axis=1) != 0` | Máscara binaria predicha: `True` si el modelo alerta de anomalía. |
| 17 | `    sensibilidad = recall_score(anormal_real, anormal_predicho)` | **Sensibilidad** (*recall* de anormales): de todos los latidos peligrosos reales, qué porcentaje detectó el monitor. |
| 18 | `    especificidad = recall_score(~anormal_real, ~anormal_predicho)` | **Especificidad** (*recall* de normales): de todos los latidos sanos reales, qué porcentaje dejó tranquilos sin falsa alarma. |
| 19 | `    auc_binario = roc_auc_score(anormal_real, 1 - probabilidades[:, 0])` | ROC-AUC binario usando `1 - P(Normal)` = probabilidad total de que el latido sea anormal. |
| 20 | `    print("  ", nombre.ljust(20), "sensibilidad", round(sensibilidad, 3), "\| especificidad", round(especificidad, 3),` | Imprime sensibilidad y especificidad alineadas. |
| 21 | `          "\| ROC-AUC", round(auc_binario, 4), "\| anormales dados por normales:", int((anormal_real & ~anormal_predicho).sum()),` | Imprime el ROC-AUC binario y el **conteo exacto de falsos normales** (los errores más peligrosos en cardiología). |
| 22 | `          "de", int(anormal_real.sum()))` | Imprime el total de latidos anormales en prueba como referencia. |
| 24 | `figura, ejes = plt.subplots(1, 2, figsize=(12, 4.6))` | Crea dos paneles lado a lado para las matrices de confusión. |
| 25 | `ConfusionMatrixDisplay(confusion_matrix(y_prueba_ecg, probabilidades_bosque_ecg.argmax(axis=1), labels=range(5)),` | Matriz de confusión 5×5 del Random Forest (`labels=range(5)` asegura siempre las 5 filas/columnas). |
| 26 | `                       display_labels=CLASES_ECG).plot(ax=ejes[0], cmap="Blues", colorbar=False)` | Dibuja la matriz del bosque en el panel izquierdo. |
| 27 | `ejes[0].set_title("Random Forest")` | Título izquierdo. |
| 28 | `ConfusionMatrixDisplay(confusion_matrix(y_prueba_ecg, prediccion_lstm, labels=range(5)),` | Matriz de confusión 5×5 de la BiLSTM + atención. |
| 29 | `                       display_labels=CLASES_ECG).plot(ax=ejes[1], cmap="Blues", colorbar=False)` | Dibuja la matriz de la BiLSTM en el panel derecho. |
| 30 | `ejes[1].set_title("BiLSTM + atención")` | Título derecho. |
| 31 | `plt.tight_layout()` | Ajusta márgenes. |
| 32 | `plt.show()` | Muestra las dos matrices. |

### Conceptos y generalidades
- **Asimetría de costos en medicina**: En un monitor cardíaco, dar una falsa alarma a un latido normal (falso positivo) molesta, pero dar por "Normal" un latido `PVC` o `R-on-T` (**falso negativo / falso normal**) puede costar una vida. Por eso miramos `sensibilidad`, `F1 macro`, `ROC-AUC` y el conteo explícito de falsos normales, no solo el `accuracy`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si juzgamos los modelos de ECG5000 mirando solo `accuracy` en lugar de `F1 macro`, `ROC-AUC` y falsos normales?**
   Un modelo mediocre que acierte bien `Normal` (58 %) y `R-on-T` (35 %) ya tiene ~93 % de accuracy aunque falle el 100 % de las arritmias `PVC`, `SP` y `UB`. El `accuracy` oculta completamente el fallo en las clases minoritarias.
2. **¿Por qué en L19 pasamos `1 - probabilidades[:, 0]` al `roc_auc_score` binario en vez de `probabilidades[:, 1]`?**
   Porque las clases `1, 2, 3, 4` son todas anormales. Como las probabilidades suman 1, la probabilidad de ser "cualquier anormal" es $P(1)+P(2)+P(3)+P(4) = 1 - P(0)$. Si pasáramos solo `probabilidades[:, 1]`, ignoraríamos las arritmias `PVC`, `SP` y `UB`.


## Celda de código #19 — Gradientes Integrados, Oclusión, Atención y verificación de completitud (Celda 39 del notebook)

**¿Qué hace esta celda en cristiano?**
Implementa los tres métodos de explicabilidad para la BiLSTM sobre electrocardiogramas (**Gradientes Integrados** desde la línea plana de ceros, **Oclusión** con ventana deslizante y **Atención** interna de la red) y comprueba numéricamente la propiedad matemática de **completitud** de Gradientes Integrados en 5 latidos.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def gradientes_integrados(modelo, senales, clases, pasos=64):` | Implementa *Integrated Gradients* (Sundararajan et al., 2017) con `pasos=64` por defecto para aproximar la integral. |
| 2 | `    modelo.eval()` | Congela el dropout de la BiLSTM para que cada paso de la integral evalúe exactamente la misma función determinista. |
| 3 | `    senales = torch.as_tensor(senales, dtype=torch.float32).to(dispositivo)` | Pasa los latidos a tensor `float32` en GPU/CPU `(N, 140)`. |
| 4 | `    clases = torch.as_tensor(clases, dtype=torch.long).to(dispositivo)` | Clases objetivo a explicar para cada latido `(N,)`. |
| 5 | `    referencia = torch.zeros_like(senales)` | Define la **línea base** $x'$ como la señal plana de ceros (en ECG ya normalizado, 0 = línea isoeléctrica sin latido). |
| 6 | `    suma_gradientes = torch.zeros_like(senales)` | Acumulador donde sumaremos los gradientes a lo largo del camino desde `referencia` hasta `senales`. |
| 7 | `    # en GPU, la LSTM de cuDNN no deja calcular gradientes en modo eval: se usa la versión sin cuDNN` | Comentario que explica la línea crítica siguiente. |
| 8 | `    with torch.backends.cudnn.flags(enabled=False):` | **¡Línea de oro para el oral!** Desactiva temporalmente el kernel cuDNN de NVIDIA para permitir `autograd.grad` sobre una `nn.LSTM` en modo `eval()` en GPU. |
| 9 | `        for paso in range(1, pasos + 1):` | Recorre los `m` pasos a lo largo de la recta que une `referencia` con `senales` ($\alpha = 1/m, 2/m, \dots, 1$). |
| 10 | `            punto = (referencia + paso / pasos * (senales - referencia)).requires_grad_(True)` | Crea el latido interpolado $x' + \alpha(x - x')$ y activa `.requires_grad_(True)` para poder derivar respecto a sus 140 instantes. |
| 11 | `            puntajes = modelo(punto)[torch.arange(len(clases), device=dispositivo), clases]` | Pasa el latido interpolado por la BiLSTM y extrae el *logit* de la clase objetivo para cada latido. |
| 12 | `            suma_gradientes = suma_gradientes + torch.autograd.grad(puntajes.sum(), punto)[0]` | Calcula el gradiente $\partial F_c / \partial \text{punto}$ en este punto intermedio y lo suma al acumulador. |
| 13 | `    return ((senales - referencia) * suma_gradientes / pasos).cpu().numpy()` | Aplica la fórmula de Gradientes Integrados: $(x - x') \cdot \frac{1}{m}\sum_{k=1}^m \nabla F_c(x_k)$, y devuelve NumPy `(N, 140)`. |
| 16 | `def oclusion(modelo, senales, clases, ventana=10, paso=2):` | Método agnóstico por oclusión: desliza una ventana de 10 muestras puesta a 0 avanzando de 2 en 2. |
| 17 | `    probabilidad_original = predecir_probabilidades(modelo, senales)[np.arange(len(clases)), clases]` | Mide la probabilidad original de la clase objetivo sin tapar nada. |
| 18 | `    importancia = np.zeros(senales.shape)` | Acumulador `(N, 140)` de la caída de probabilidad que causa tapar cada instante. |
| 19 | `    veces = np.zeros(senales.shape[1])` | Cuenta cuántas ventanas solapadas taparon cada instante (los bordes se tapan menos veces que el centro). |
| 20 | `    for inicio_ventana in range(0, senales.shape[1] - ventana + 1, paso):` | Desliza el inicio de la ventana `0, 2, 4, ..., 130` (66 posiciones). |
| 21 | `        tapadas = senales.copy()` | Copia los latidos para no modificar los originales. |
| 22 | `        tapadas[:, inicio_ventana:inicio_ventana + ventana] = 0` | Pone a 0 (línea plana) las 10 muestras dentro de la ventana actual. |
| 23 | `        caida = probabilidad_original - predecir_probabilidades(modelo, tapadas)[np.arange(len(clases)), clases]` | Mide cuánto cayó la probabilidad al tapar esa ventana (positivo = esa zona ayudaba a la clase; negativo = la perjudicaba). |
| 24 | `        importancia[:, inicio_ventana:inicio_ventana + ventana] += caida[:, None]` | Suma esa caída a los 10 instantes cubiertos por la ventana. |
| 25 | `        veces[inicio_ventana:inicio_ventana + ventana] += 1` | Suma 1 al contador de cobertura de esos 10 instantes. |
| 26 | `    return importancia / veces` | Divide por cuántas veces fue tapado cada instante para obtener la caída promedio justa por muestra. |
| 29 | `def atencion_lstm(modelo, senales):` | Extrae los pesos de atención propios de la capa `self.puntaje` de la BiLSTM. |
| 30 | `    modelo.eval()` | Pone el modelo en modo evaluación. |
| 31 | `    with torch.no_grad():` | No necesita gradientes (la atención sale directamente del *forward*). |
| 32 | `        logits, atencion = modelo.logits_y_atencion(torch.as_tensor(senales, dtype=torch.float32).to(dispositivo))` | Obtiene el vector de atención `(N, 140)` (suman 1 por latido). |
| 33 | `    return atencion.cpu().numpy()` | Devuelve la atención en NumPy. |
| 36 | `# comprobación de la completitud en 5 latidos` | Comentario de la prueba matemática del axioma de completitud. |
| 37 | `muestra = X_prueba_ecg[:5]` | Toma los 5 primeros latidos de prueba. |
| 38 | `clases_muestra = prediccion_lstm[:5]` | Toma sus clases predichas. |
| 39 | `atribuciones = gradientes_integrados(modelo_lstm, muestra, clases_muestra, pasos=200)` | Calcula Gradientes Integrados con 200 pasos para aproximar la integral con mucha precisión. |
| 40 | `modelo_lstm.eval()` | Asegura modo evaluación. |
| 41 | `with torch.no_grad():` | Sin gradientes para evaluar los dos extremos. |
| 42 | `    puntaje_latido = modelo_lstm(torch.as_tensor(muestra).to(dispositivo)).cpu()[np.arange(5), clases_muestra]` | Calcula $F_c(x)$ (el *logit* real del latido). |
| 43 | `    puntaje_referencia = modelo_lstm(torch.zeros(5, 140).to(dispositivo)).cpu()[np.arange(5), clases_muestra]` | Calcula $F_c(x')$ (el *logit* de la línea plana de ceros). |
| 44 | `print("Suma de atribuciones:          ", atribuciones.sum(axis=1).round(3))` | Imprime $\sum_{i=1}^{140} \text{IG}_i(x)$ para los 5 latidos. |
| 45 | `print("Puntaje(latido) - puntaje(ref):", (puntaje_latido - puntaje_referencia).numpy().round(3))` | Imprime $F_c(x) - F_c(x')$: ambos renglones deben coincidir casi al milímetro (comprobación de que el código de IG es correcto). |

### Conceptos y generalidades
- **Axioma de Completitud (Teorema Fundamental del Cálculo)**: $\sum_i \text{IG}_i(x) = F(x) - F(x')$. Verifica que ni un ápice del cambio de puntaje se "pierde" ni se "inventa" al repartir el crédito entre los 140 instantes.
- **Diferencia fundamental entre los 3 métodos**: **IG** y **Oclusión** dependen de la clase elegida y tienen signo (rojo = a favor, azul = en contra). La **Atención** solo tiene pesos positivos (suman 1) y es **independiente de la clase** que quieras preguntar.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `with torch.backends.cudnn.flags(enabled=False):` (L8) al correr en GPU?**
   PyTorch lanzará inmediatamente **`RuntimeError: cudnn RNN backward can only be called in training mode`**. Y si en lugar de desactivar cuDNN pusiéramos `modelo.train()`, el Dropout de la LSTM cambiaría de máscara aleatoria en cada uno de los 64 pasos de la integral, rompiendo la determinismo y la completitud!
2. **¿Qué pasa si bajamos `pasos` de `64` (o `200`) a `pasos=2` en `gradientes_integrados`?**
   La suma de Riemann con solo 2 rectángulos es una aproximación pésima de la integral continua a lo largo de una red altamente no lineal: las atribuciones saldrán muy ruidosas y la **comprobación de completitud (L44–L45) fallará visiblemente** (la suma de atribuciones ya no coincidirá con `puntaje(latido) - puntaje(ref)`).
3. **¿Qué pasa si cambiamos la línea base `referencia = torch.zeros_like(senales)` (L5) por otra señal (por ejemplo, el latido `Normal` medio)?**
   ¡Cambia el significado de la pregunta explicativa! Con línea base `0` (línea plana), IG responde *"¿qué instantes del latido importan respecto a no tener señal?"*. Con línea base = `latido Normal medio`, IG respondería la pregunta contrafactual *"¿qué diferencias de este latido respecto a un latido sano típico hacen que el modelo lo llame PVC?"* — y la suma cuadraría con $F(\text{latido}) - F(\text{normal medio})$.
4. **¿Por qué en `oclusion` (L26) dividimos por `veces`?**
   Con `ventana=10` y `paso=2`, una muestra del centro del latido queda cubierta por 5 ventanas distintas, mientras que la muestra `0` (el borde izquierdo) solo queda cubierta por 1 ventana. Sin dividir por `veces`, el centro parecería artificialmente 5 veces más importante que los extremos.

---

## Celda de código #20 — Visualización comparativa local en un acierto de cada clase de ECG (Celda 40 del notebook)

**¿Qué hace esta celda en cristiano?**
Elige el acierto de mayor confianza de cada una de las 5 clases de ECG y dibuja, en 5 columnas, el latido coloreado punto a punto con sus Gradientes Integrados arriba y una tira de 3 filas debajo comparando **Gradientes Integrados**, **Oclusión** y **Atención** en el mismo eje temporal.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# un ejemplo correcto de cada clase (el de mayor confianza)` | Comentario de la selección de los 5 latidos representativos. |
| 2 | `ejemplos_ecg = []` | Lista que guardará 5 índices (uno por clase). |
| 3 | `for clase in range(5):` | Recorre las 5 clases (`Normal` a `UB`). |
| 4 | `    candidatos = np.where((y_prueba_ecg == clase) & (prediccion_lstm == clase))[0]` | Busca latidos de prueba acertados de esa clase. |
| 5 | `    if len(candidatos) == 0:` | Respaldo por si en `MODO_PRUEBA` alguna clase rara no tuvo aciertos. |
| 6 | `        candidatos = np.where(y_prueba_ecg == clase)[0]` | En ese caso toma cualquier latido real de esa clase. |
| 7 | `    ejemplos_ecg.append(int(candidatos[np.argmax(probabilidades_lstm[candidatos, clase])]))` | Escoge el candidato con máxima probabilidad asignada a esa clase. |
| 8 | `ejemplos_ecg = np.array(ejemplos_ecg)` | Convierte a arreglo NumPy. |
| 9 | `ig_ejemplos = gradientes_integrados(modelo_lstm, X_prueba_ecg[ejemplos_ecg], prediccion_lstm[ejemplos_ecg])` | Calcula Gradientes Integrados para esos 5 latidos. |
| 10 | `oclusion_ejemplos = oclusion(modelo_lstm, X_prueba_ecg[ejemplos_ecg], prediccion_lstm[ejemplos_ecg])` | Calcula Oclusión para los mismos 5 latidos. |
| 11 | `atencion_ejemplos = atencion_lstm(modelo_lstm, X_prueba_ecg[ejemplos_ecg])` | Extrae los pesos de atención de la BiLSTM para esos 5 latidos. |
| 14 | `def dibujar_latido_explicado(eje_senal, eje_mapas, senal, ig, ocl, atencion, titulo):` | Función reutilizable (se volverá a usar en los falsos normales) que pinta un latido + sus 3 mapas. |
| 15 | `    limite = np.abs(ig).max() + 1e-8` | Calcula la máxima magnitud de IG para centrar el mapa de color `coolwarm` simétricamente en 0 (`-limite` a `+limite`). |
| 16 | `    eje_senal.plot(tiempo, senal, color="black", linewidth=0.8, zorder=1)` | Dibuja la curva del electrocardiograma en línea negra fina al fondo (`zorder=1`). |
| 17 | `    eje_senal.scatter(tiempo, senal, c=ig, cmap="coolwarm", vmin=-limite, vmax=limite, s=14, zorder=2)` | Pinta encima cada una de las 140 muestras como un punto de color: rojo = empuja a la clase, azul = empuja en contra, blanco = neutro. |
| 18 | `    eje_senal.set_title(titulo, fontsize=10)` | Pone el título con clase real, predicha y confianza. |
| 19 | `    eje_senal.set_xticks([])` | Quita los números del eje X del panel superior porque los comparte con el panel inferior. |
| 20 | `    mapas = np.vstack([ig / limite, ocl / (np.abs(ocl).max() + 1e-8), atencion / atencion.max()])` | Apila los 3 métodos normalizados a `[-1, 1]` (o `[0, 1]` en atención) en una matriz `(3, 140)` para compararlos visualmente. |
| 21 | `    eje_mapas.imshow(mapas, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)` | Dibuja la tira de calor de 3 filas × 140 columnas alineada exactamente con la curva de arriba. |
| 22 | `    eje_mapas.set_yticks([0, 1, 2])` | Fija 3 marcas en el eje vertical. |
| 23 | `    eje_mapas.set_yticklabels(["Grad. integr.", "Oclusión", "Atención"], fontsize=8)` | Etiqueta las 3 filas del mapa de calor. |
| 24 | `    eje_mapas.set_xlabel("Muestra")` | Etiqueta el eje X inferior. |
| 27 | `figura, ejes = plt.subplots(2, 5, figsize=(18, 5), gridspec_kw={"height_ratios": [3, 1.2]})` | Crea 2 filas × 5 columnas donde la fila superior (curva) es 2.5 veces más alta que la fila inferior (mapas). |
| 28 | `for i in range(5):` | Recorre las 5 clases. |
| 29 | `    indice = ejemplos_ecg[i]` | Índice en el conjunto de prueba. |
| 30 | `    titulo = "Real: " + CLASES_ECG[y_prueba_ecg[indice]] + " \| pred: " + CLASES_ECG[prediccion_lstm[indice]] + \` | Construye el título con clase real y predicha. |
| 31 | `             " (" + str(round(probabilidades_lstm[indice].max() * 100)) + " %)"` | Añade la probabilidad predicha en porcentaje. |
| 32 | `    dibujar_latido_explicado(ejes[0, i], ejes[1, i], X_prueba_ecg[indice], ig_ejemplos[i], oclusion_ejemplos[i],` | Llama a la función de dibujo para la columna `i`. |
| 33 | `                             atencion_ejemplos[i], titulo)` | Pasa la atención y el título. |
| 34 | `plt.suptitle("BiLSTM + atención — rojo = empuja hacia la clase predicha, azul = en contra")` | Título general explicando la convención de color. |
| 35 | `plt.tight_layout()` | Ajusta márgenes. |
| 36 | `plt.savefig(os.path.join(DIR_SALIDAS, "ecg_explicaciones.png"), dpi=130, bbox_inches="tight")` | Guarda la imagen en `salidas/ecg_explicaciones.png`. |
| 37 | `plt.show()` | Muestra la figura. |

### Conceptos y generalidades
- **Escala divergente centrada en cero (`vmin=-limite, vmax=limite` con `coolwarm`)**: Es fundamental en explicabilidad con signo (IG, Oclusión, LIME, SHAP) para que el `0` (ninguna contribución) siempre sea blanco neutro y no se desplace hacia rojo o azul.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué en la fila "Atención" de la tira de calor nunca aparece color azul, aunque use `cmap="coolwarm"` de `-1` a `1`?**
   Porque los pesos de atención salen de un `softmax`, así que son **siempre $\ge 0$** (solo van de blanco `0` a rojo `+1`). La atención solo indica *"cuánto miró"*, nunca si esa zona empujó *a favor* o *en contra* de la clase.

---

## Celda de código #21 — Explicación global de ECG: `|IG|`, Atención media e importancia del Random Forest (Celda 42 del notebook)

**¿Qué hace esta celda en cristiano?**
Calcula Gradientes Integrados y Atención sobre los **750 latidos de prueba**, promedia sus perfiles temporales por clase, los dibuja en 3 paneles alineados junto con la importancia por instante del **Random Forest**, y mide la correlación de Pearson entre los tres métodos para ver si distintos modelos y explicadores coinciden en qué instantes del ciclo cardíaco importan.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `ig_prueba = []` | Acumulador para calcular IG en todo el conjunto de prueba en bloques de 250. |
| 2 | `for inicio_lote in range(0, len(X_prueba_ecg), 250):` | Avanza de 250 en 250 latidos (3 lotes para los 750 de prueba). |
| 3 | `    ig_prueba.append(gradientes_integrados(modelo_lstm, X_prueba_ecg[inicio_lote:inicio_lote + 250],` | Calcula IG para el lote actual... |
| 4 | `                                           prediccion_lstm[inicio_lote:inicio_lote + 250], pasos=32))` | ...usando `pasos=32` (suficiente y el doble de rápido para 750 latidos). |
| 5 | `ig_prueba = np.concatenate(ig_prueba)` | Une los 3 bloques en una sola matriz `(750, 140)`. |
| 6 | `atencion_prueba = atencion_lstm(modelo_lstm, X_prueba_ecg)` | Calcula los pesos de atención de los 750 latidos `(750, 140)`. |
| 8 | `figura, ejes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)` | Crea 3 gráficos apilados verticalmente compartiendo el mismo eje X (`0..139`). |
| 9 | `colores_clase = [COLOR_GRIS, COLOR_ROJO, COLOR_NARANJA, COLOR_AZUL, COLOR_VERDE]` | Asigna un color fijo a cada una de las 5 clases de latido. |
| 10 | `for clase in range(5):` | Recorre las 5 clases. |
| 11 | `    de_la_clase = prediccion_lstm == clase` | Filtra los latidos predichos como esa clase. |
| 12 | `    if de_la_clase.sum() == 0:` | Si ninguna muestra se predijo como esa clase (caso extremo en `MODO_PRUEBA`)... |
| 13 | `        continue` | ...salta para evitar dividir por 0 en `.mean()`. |
| 14 | `    ejes[0].plot(tiempo, X_prueba_ecg[y_prueba_ecg == clase].mean(axis=0), color=colores_clase[clase], label=CLASES_ECG[clase])` | Panel 0: curva del latido real medio de esa clase. |
| 15 | `    ejes[1].plot(tiempo, np.abs(ig_prueba[de_la_clase]).mean(axis=0), color=colores_clase[clase], label=CLASES_ECG[clase])` | Panel 1: promedio de `|IG|` (magnitud absoluta para que valores positivos y negativos no se cancelen al promediar) por clase predicha. |
| 16 | `    ejes[2].plot(tiempo, atencion_prueba[de_la_clase].mean(axis=0), color=colores_clase[clase], label=CLASES_ECG[clase])` | Panel 2: perfil promedio de atención de la BiLSTM por clase predicha. |
| 17 | `eje_bosque = ejes[2].twinx()` | Crea un segundo eje vertical invisible a la derecha del panel 2 para superponer otra escala. |
| 18 | `eje_bosque.fill_between(tiempo, bosque_ecg.feature_importances_, color="black", alpha=0.12, label="Importancia RF")` | Dibuja en gris sombreado la importancia de cada uno de los 140 instantes según el **Random Forest** (modelo totalmente distinto). |
| 19 | `eje_bosque.set_yticks([])` | Oculta los números del eje derecho para no sobrecargar visualmente. |
| 20 | `ejes[0].set_title("Latido medio de cada clase")` | Título del panel superior. |
| 21 | `ejes[1].set_title("\|Gradientes integrados\| medio (BiLSTM), por clase predicha")` | Título del panel central. |
| 22 | `ejes[2].set_title("Atención media (BiLSTM) por clase predicha — sombreado: importancia por instante del Random Forest")` | Título del panel inferior. |
| 23 | `ejes[2].set_xlabel("Muestra")` | Etiqueta del eje X compartido. |
| 24 | `ejes[0].legend(fontsize=8, ncol=5)` | Leyenda horizontal de las 5 clases en el panel superior. |
| 25 | `plt.tight_layout()` | Ajusta márgenes. |
| 26 | `plt.savefig(os.path.join(DIR_SALIDAS, "ecg_importancia_global.png"), dpi=130, bbox_inches="tight")` | Guarda la figura en `salidas/`. |
| 27 | `plt.show()` | Muestra la figura. |
| 29 | `importancia_ig_media = np.abs(ig_prueba).mean(axis=0)` | Vector de 140 valores: importancia global promedio de cada instante según `|IG|`. |
| 30 | `print("Correlación (por instante) entre \|IG\| medio y importancia del Random Forest:",` | Encabezado de la primera [[correlacion-de-pearson]]. |
| 31 | `      round(np.corrcoef(importancia_ig_media, bosque_ecg.feature_importances_)[0, 1], 3))` | Mide si BiLSTM (`|IG|`) y Random Forest coinciden en qué instantes del latido miran. |
| 32 | `print("Correlación entre \|IG\| medio y atención media:", round(np.corrcoef(importancia_ig_media, atencion_prueba.mean(axis=0))[0, 1], 3))` | Mide cuánto coincide la atención interna de la BiLSTM con sus propios Gradientes Integrados (¡a menudo mucho menos de lo que uno esperaría!). |

### Conceptos y generalidades
- **Triangulación de explicaciones**: Pasar de explicaciones locales a una vista **global** (promediando `|IG|` en todo el conjunto de prueba) y compararla con un modelo diferente (Random Forest) aumenta la confianza científica: si dos familias de modelos miran la misma zona del complejo QRS/onda T, es señal fisiológica genuina y no un artefacto de una arquitectura.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en la línea 15 y 29 quitamos `np.abs(...)` y promediamos `ig_prueba.mean(axis=0)` con signo?**
   En un instante crucial donde unos latidos tienen voltaje positivo (+IG) y otros negativo (-IG), los signos opuestos se **cancelarían entre sí**, dando un promedio cercano a 0 que haría parecer irrelevante un instante importantísimo.
2. **¿Por qué puede salir baja la correlación entre `|IG|` y la `Atención` media (L32) siendo del *mismo* modelo?**
   Porque en una **BiLSTM**, el estado oculto $h_t$ en el instante $t$ ya **transporta información de otros instantes anteriores y posteriores** en su memoria celular. La capa de atención puede recoger la información en el instante $t=100$, aunque el dato crudo que originó esa información estuviera en el instante $t=60$ (que es lo que sí detectan los Gradientes Integrados y la Oclusión).

---

## Celda de código #22 — Auditoría de casos críticos: latidos anormales clasificados como normales (Celda 44 del notebook)

**¿Qué hace esta celda en cristiano?**
Encuentra todos los **falsos normales** (latidos realmente anormales que la BiLSTM clasificó como `Normal`), dibuja hasta 5 de ellos superpuestos al latido normal promedio (en línea punteada) con sus atribuciones hacia la **clase real** (para ver qué pistas de arritmia sí detectó el modelo pero no bastaron), e imprime las probabilidades exactas de cada caso.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `falsos_normales = np.where((y_prueba_ecg != 0) & (prediccion_lstm == 0))[0]` | Selecciona los índices de prueba donde la realidad era arritmia (`!= 0`) pero la BiLSTM dijo `Normal` (`== 0`). |
| 2 | `print("Latidos anormales clasificados como normales:", len(falsos_normales))` | Imprime el número total de estos errores críticos. |
| 3 | `mostrar = falsos_normales[:5]` | Toma hasta los 5 primeros para graficarlos sin saturar la figura. |
| 4 | `if len(mostrar) > 0:` | Salvaguarda: solo grafica si hubo al menos 1 falso normal. |
| 5 | `    ig_real = gradientes_integrados(modelo_lstm, X_prueba_ecg[mostrar], y_prueba_ecg[mostrar])` | Calcula IG respecto a la **clase real** (arritmia) para ver qué zonas empujaban hacia el diagnóstico correcto y cuáles en contra. |
| 6 | `    ocl_real = oclusion(modelo_lstm, X_prueba_ecg[mostrar], y_prueba_ecg[mostrar])` | Calcula oclusión respecto a la clase real. |
| 7 | `    atencion_mostrar = atencion_lstm(modelo_lstm, X_prueba_ecg[mostrar])` | Obtiene la atención de esos casos. |
| 8 | `    figura, ejes = plt.subplots(2, len(mostrar), figsize=(3.6 * len(mostrar), 4.6), squeeze=False,` | Crea la cuadrícula (`squeeze=False` garantiza que `ejes` siga siendo siempre 2D aunque `len(mostrar) == 1`). |
| 9 | `                                gridspec_kw={"height_ratios": [3, 1.2]})` | Misma proporción vertical que en la celda #20. |
| 10 | `    for i in range(len(mostrar)):` | Recorre los falsos normales a graficar. |
| 11 | `        indice = mostrar[i]` | Índice en el conjunto de prueba. |
| 12 | `        ejes[0, i].plot(tiempo, X_prueba_ecg[y_prueba_ecg == 0].mean(axis=0), color=COLOR_GRIS, linestyle="--",` | Dibuja de fondo el latido `Normal` medio en gris discontinuo para comparar visualmente qué tan parecido a un normal era este latido engañoso. |
| 13 | `                        linewidth=1, label="normal medio")` | Grosor fino y etiqueta para la leyenda. |
| 14 | `        titulo = "Real: " + CLASES_ECG[y_prueba_ecg[indice]] + " \| P(real) " + \` | Título con la arritmia verdadera... |
| 15 | `                 str(round(probabilidades_lstm[indice, y_prueba_ecg[indice]] * 100)) + " %"` | ...y cuánta probabilidad le dio la BiLSTM a esa clase real (p. ej. 42 %, casi en el borde). |
| 16 | `        dibujar_latido_explicado(ejes[0, i], ejes[1, i], X_prueba_ecg[indice], ig_real[i], ocl_real[i],` | Reutiliza la función de dibujo de la celda #20. |
| 17 | `                                 atencion_mostrar[i], titulo)` | Completa los argumentos. |
| 18 | `    ejes[0, 0].legend(fontsize=7)` | Muestra la leyenda "normal medio" en el primer panel. |
| 19 | `    plt.suptitle("Latidos anormales que el modelo dio por normales — atribución hacia la clase real")` | Título general. |
| 20 | `    plt.tight_layout()` | Ajusta márgenes. |
| 21 | `    plt.show()` | Muestra la figura. |
| 22 | `    for indice in falsos_normales:` | Imprime el detalle numérico de **todos** los falsos normales (aunque fueran más de 5). |
| 23 | `        print("  latido", indice, "\| real:", CLASES_ECG[y_prueba_ecg[indice]], "\| probabilidades:",` | Identifica el índice y la clase real. |
| 24 | `              dict(zip(CLASES_ECG, probabilidades_lstm[indice].round(2))))` | Muestra el diccionario completo con las 5 probabilidades redondeadas a 2 decimales (permite ver si el modelo dudó 48/52 o se equivocó con 99 %). |

### Conceptos y generalidades
- **Uso clínico de XAI para calibrar umbrales**: Si en la línea 24 vemos que muchos falsos normales tienen `P(Normal) ≈ 0.55` y `P(arritmia) ≈ 0.45`, en un entorno hospitalario bastaría con **bajar el umbral de alerta** (avisar siempre que `1 - P(Normal) > 0.25`) en lugar de usar `argmax`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `squeeze=False` en `plt.subplots` (L8) y la BiLSTM es tan buena que solo comete 1 falso normal?**
   Con `len(mostrar) == 1`, matplotlib devolvería `ejes` en forma 1D `(2,)` en vez de 2D `(2, 1)`, y al ejecutar `ejes[0, i]` en la línea 12 Python lanzaría `IndexError: too many indices for array`. `squeeze=False` blinda contra ese fallo.

---

## Celda de código #23 — Prueba de borrado (fidelidad) en ECG5000: IG vs Oclusión vs Atención (Celda 46 del notebook)

**¿Qué hace esta celda en cristiano?**
Ejecuta la prueba común de borrado sobre los 750 latidos de prueba de ECG5000: pone a 0 (línea plana) el 10 % y el 20 % de los instantes más importantes según **Gradientes Integrados**, **Oclusión** y **Atención**, compara cuánto desploman la probabilidad frente a borrar al azar, y guarda los resultados en la lista global `fidelidad`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def borrar_instantes(senales, mascara):` | Función de borrado específica para series temporales. |
| 2 | `    salida = senales.copy()` | Copia la matriz de latidos `(N, 140)`. |
| 3 | `    salida[mascara] = 0` | Pone en `0` (línea plana neutra) todos los instantes marcados `True` en la máscara booleana. |
| 4 | `    return salida` | Devuelve las señales borradas. |
| 7 | `def probabilidades_lstm_funcion(senales):` | Envoltorio de predicción con la firma esperada por `prueba_de_borrado`. |
| 8 | `    return predecir_probabilidades(modelo_lstm, senales)` | Calcula probabilidades con la BiLSTM. |
| 11 | `oclusion_prueba = oclusion(modelo_lstm, X_prueba_ecg, prediccion_lstm)` | Calcula la matriz de oclusión `(750, 140)` sobre todos los latidos de prueba (IG y atención ya se calcularon en la celda #21). |
| 12 | `for fraccion in [0.1, 0.2]:` | Prueba borrando 10 % (14 muestras) y 20 % (28 muestras) de cada latido. |
| 13 | `    for nombre_metodo, importancia in [("Gradientes integrados", ig_prueba), ("Oclusión", oclusion_prueba),` | Evalúa IG y Oclusión... |
| 14 | `                                       ("Atención", atencion_prueba)]:` | ...y también los pesos de Atención internos. |
| 15 | `        r = prueba_de_borrado(probabilidades_lstm_funcion, X_prueba_ecg, prediccion_lstm, importancia, borrar_instantes, fraccion)` | Mide la caída media de probabilidad siguiendo cada método contra 3 repeticiones al azar. |
| 16 | `        fidelidad.append({"dominio": "Series (ECG5000)", "modelo": "BiLSTM + atención", "metodo": nombre_metodo,` | Registra la fila en `fidelidad` para la tabla final de la Parte E. |
| 17 | `                          "fraccion_borrada": fraccion, **r})` | Agrega `fraccion_borrada`, `p_original`, `caida_explicacion` y `caida_azar`. |
| 18 | `        print(nombre_metodo.ljust(22), "\| borrando", int(fraccion * 100), "% -> caída con la explicación",` | Imprime el nombre alineado y el porcentaje borrado. |
| 19 | `              round(r["caida_explicacion"], 3), "\| al azar", round(r["caida_azar"], 3))` | Muestra el contraste directo explicación vs azar. |

### Conceptos y generalidades
- **¿Por qué aquí pasamos `ig_prueba` y `oclusion_prueba` CON signo (sin `np.abs`)?**
  Porque estamos preguntando cuánto cae la probabilidad de la clase **predicha**: los instantes con valor **positivo alto** son los que empujaban *a favor* de esa clase, así que borrarlos hace caer la probabilidad al máximo. Los instantes con valor **negativo** empujaban *en contra*; si usáramos `abs`, borraríamos instantes que estaban frenando la clase predicha y la probabilidad ¡subiría en vez de bajar!

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si aquí pasamos `np.abs(ig_prueba)` en lugar de `ig_prueba` con signo (L13)?**
   Al tomar valor absoluto, los instantes con IG muy negativo (evidencia *en contra* de la clase predicha) entrarían en el top 10–20 % a borrar. Al borrar evidencia en contra, la probabilidad de la clase predicha **aumenta** en vez de caer, subestimando artificialmente la fidelidad real de IG.
2. **¿Por qué suele ganar Oclusión en la prueba de borrado de ECG frente a Atención?**
   Por dos razones: primero, Oclusión mide literalmente el efecto de poner ventanas a 0 (muy alineado con el propio test de borrado); segundo, la **Atención** en una BiLSTM suele tener una fidelidad mucho menor porque el estado oculto mezcla información temporal de pasos distantes.


---

# Parte C — Texto especializado: PubMed 20k RCT con BERT, atención y LIME

## Celda de código #24 — Descarga, parseo de resúmenes y exploración de PubMed 20k RCT (Celda 49 del notebook)

**¿Qué hace esta celda en cristiano?**
Descarga los 3 archivos oficiales de PubMed 20k RCT (`train`, `dev`, `test`), escribe un lector que agrupa las frases por resumen anotando la **posición relativa** de cada frase dentro de su resumen, convierte las 5 secciones biomédicas a números `0..4` e imprime conteos, longitudes de frase y un ejemplo de cada clase.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def leer_pubmed(ruta):` | Función que lee el formato de texto plano de PubMed RCT (resúmenes separados por líneas `###ID` y líneas en blanco). |
| 2 | `    filas = []` | Lista que acumulará un diccionario por cada frase del archivo. |
| 3 | `    numero_resumen = -1` | Contador de resúmenes (arranca en `-1` para que el primer `###` lo pase a `0`). |
| 4 | `    frases_del_resumen = []` | Buffer temporal con las `(etiqueta, texto)` del resumen actual hasta saber cuántas frases tiene en total. |
| 5 | `    with open(ruta, encoding="utf-8") as archivo:` | Abre el archivo en UTF-8 para leer correctamente símbolos médicos. |
| 6 | `        for linea in archivo:` | Recorre el archivo línea por línea sin cargarlo todo de golpe. |
| 7 | `            linea = linea.rstrip("\n")` | Quita el salto de línea final conservando tabuladores internos. |
| 8 | `            if linea.startswith("###"):` | Marca el inicio de un nuevo resumen clínico (`###24293578`). |
| 9 | `                numero_resumen = numero_resumen + 1` | Incrementa el identificador de resumen. |
| 10 | `                frases_del_resumen = []` | Vacía el buffer para el nuevo resumen. |
| 11 | `            elif linea.strip() == "":` | Una línea vacía indica que terminó el resumen actual. |
| 12 | `                # fin del resumen: se agrega la posición de cada frase` | Comentario: recién ahora sabemos `total = len(frases_del_resumen)`. |
| 13 | `                total = len(frases_del_resumen)` | Número total de frases que tenía este resumen. |
| 14 | `                for posicion in range(total):` | Recorre cada frase del resumen con su número de línea `0..total-1`. |
| 15 | `                    etiqueta, texto = frases_del_resumen[posicion]` | Desempaqueta la sección y el texto de la frase. |
| 16 | `                    filas.append({"resumen": numero_resumen, "etiqueta": etiqueta, "texto": texto,` | Guarda el registro completo en `filas`. |
| 17 | `                                  "linea": posicion, "total_lineas": total})` | Añade la posición exacta y el largo total del resumen. |
| 18 | `                frases_del_resumen = []` | Limpia el buffer por seguridad. |
| 19 | `            else:` | Cualquier otra línea tiene formato `ETIQUETA<TAB>texto de la frase`. |
| 20 | `                partes = linea.split("\t")` | Divide por el tabulador en `[etiqueta, texto]`. |
| 21 | `                frases_del_resumen.append((partes[0], partes[1]))` | Añade el par al buffer del resumen actual. |
| 22 | `    return pd.DataFrame(filas)` | Devuelve todas las frases como un `DataFrame` de pandas. |
| 25 | `URL_PUBMED = "https://raw.githubusercontent.com/Franck-Dernoncourt/pubmed-rct/master/PubMed_20k_RCT_numbers_replaced_with_at_sign/"` | URL oficial de la versión donde todos los números ya fueron sustituidos por `@` (ej. `p < @.@`, `@ patients`), evitando que los modelos memoricen cifras exactas. |
| 26 | `pubmed = {}` | Diccionario que almacenará los DataFrames `"train"`, `"dev"` y `"test"`. |
| 27 | `for conjunto in ["train", "dev", "test"]:` | Recorre las 3 particiones oficiales (divididas **por resumen** completo, sin [[fuga-de-informacion]]). |
| 28 | `    ruta = os.path.join(DIR_DATOS, "pubmed_" + conjunto + ".txt")` | Ruta local del archivo en `datos/`. |
| 29 | `    if not os.path.exists(ruta):` | Si no está descargado todavía... |
| 30 | `        urllib.request.urlretrieve(URL_PUBMED + conjunto + ".txt", ruta)` | Lo descarga de GitHub. |
| 31 | `    pubmed[conjunto] = leer_pubmed(ruta)` | Parsea el archivo en un DataFrame. |
| 32 | `    print(conjunto, "-> resúmenes:", pubmed[conjunto]["resumen"].nunique(), "\| frases:", len(pubmed[conjunto]))` | Muestra cuántos resúmenes y frases tiene cada partición (~15k/2.5k/2.5k resúmenes; ~180k/30k/30k frases). |
| 34 | `CLASES_PUBMED = ["BACKGROUND", "OBJECTIVE", "METHODS", "RESULTS", "CONCLUSIONS"]` | Orden lógico natural de un artículo científico (de principio a fin del resumen). |
| 35 | `for conjunto in pubmed:` | Aplica columnas derivadas a `train`, `dev` y `test`. |
| 36 | `    pubmed[conjunto]["y"] = pubmed[conjunto]["etiqueta"].map({nombre: i for i, nombre in enumerate(CLASES_PUBMED)})` | Mapea cada nombre de sección a su entero `0..4`. |
| 37 | `    pubmed[conjunto]["palabras"] = pubmed[conjunto]["texto"].str.split().map(len)` | Cuenta cuántas palabras (separadas por espacios) tiene cada frase. |
| 38 | `    pubmed[conjunto]["posicion_relativa"] = pubmed[conjunto]["linea"] / (pubmed[conjunto]["total_lineas"] - 1).clip(lower=1)` | Posición normalizada de `0.0` (primera frase) a `1.0` (última frase); `.clip(lower=1)` evita dividir por 0 si algún resumen tuviera solo 1 frase. |
| 39 | `if MODO_PRUEBA:` | Si estamos en modo rápido... |
| 40 | `    for conjunto in pubmed:` | Para cada partición... |
| 41 | `        pubmed[conjunto] = pubmed[conjunto].sample(3000, random_state=SEMILLA).reset_index(drop=True)` | Toma una submuestra de 3 000 frases. |
| 43 | `entrenamiento_pubmed = pubmed["train"]` | Alias corto para el DataFrame de entrenamiento. |
| 44 | `conteo_pubmed = entrenamiento_pubmed["etiqueta"].value_counts().reindex(CLASES_PUBMED)` | Cuenta frases por clase respetando el orden lógico `BACKGROUND -> CONCLUSIONS`. |
| 45 | `print((pd.DataFrame({"frases": conteo_pubmed, "%": (conteo_pubmed / len(entrenamiento_pubmed) * 100).round(1)})).to_string())` | Imprime la tabla de frecuencias (METHODS y RESULTS dominan con ~33 % cada uno; OBJECTIVE es el más pequeño con ~7.7 %). |
| 46 | `print("\nPalabras por frase:")` | Encabezado de estadísticas de longitud. |
| 47 | `print(entrenamiento_pubmed.groupby("etiqueta")["palabras"].describe(percentiles=[0.5, 0.95]).reindex(CLASES_PUBMED).round(1).to_string())` | Muestra media, mediana, percentil 95 y máximo de palabras por sección (justifica luego elegir `LARGO_BERT = 64`). |
| 48 | `print("\nFrases por resumen:", entrenamiento_pubmed.groupby("resumen").size().describe().round(1).to_dict())` | Estadísticas de cuántas frases suele tener un resumen clínico (alrededor de 12). |
| 49 | `print("\nUn ejemplo de cada clase:")` | Encabezado de ejemplos legibles. |
| 50 | `for etiqueta in CLASES_PUBMED:` | Recorre las 5 secciones. |
| 51 | `    print(" ", etiqueta.ljust(12), entrenamiento_pubmed[entrenamiento_pubmed["etiqueta"] == etiqueta]["texto"].iloc[3][:150])` | Imprime los primeros 150 caracteres de un ejemplo real de cada sección. |

### Conceptos y generalidades
- **División por grupos ([[division-por-grupos]])**: PubMed viene partido por **resumen completo** (no por frases sueltas) para evitar que frases del mismo ensayo clínico (con los mismos fármacos y acrónimos) caigan a la vez en train y test.
- **Reemplazo de números por `@`**: Permite que los modelos aprendan patrones lingüísticos (`p < @.@`, `n = @`, `@ %`) en vez de memorizar cifras puntuales como `47.3`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si mezcláramos las 240 000 frases y hiciéramos un `train_test_split` aleatorio por frase en vez de respetar la división por resumen?**
   Habría [[fuga-de-informacion]]: frases del mismo ensayo clínico compartirían nombres raros de medicamentos y siglas entre train y test, inflando artificialmente las métricas.

---

## Celda de código #25 — Gráficos exploratorios de PubMed: frecuencias, longitudes y posición relativa (Celda 50 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja 3 gráficos lado a lado sobre el entrenamiento de PubMed: el número de frases por sección, un diagrama de caja de palabras por frase y un diagrama de caja de la **posición relativa** dentro del resumen (mostrando que `BACKGROUND`/`OBJECTIVE` casi siempre están al principio, `METHODS` en el primer tercio, `RESULTS` hacia el final y `CONCLUSIONS` al cierre).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(1, 3, figsize=(17, 4))` | Crea una figura con 3 paneles horizontales. |
| 2 | `ejes[0].bar(CLASES_PUBMED, conteo_pubmed.values, color=COLOR_AZUL)` | Panel 0: gráfico de barras con la cantidad de frases de cada sección. |
| 3 | `ejes[0].set_title("Frases por clase (entrenamiento)")` | Título del panel 0. |
| 4 | `ejes[0].tick_params(axis="x", rotation=25)` | Rota 25° los nombres de las clases para que no se pisen. |
| 5 | `datos_caja = []` | Lista de 5 series para construir el [[histograma-y-boxplot]] de longitudes. |
| 6 | `for etiqueta in CLASES_PUBMED:` | Recorre las 5 secciones en orden. |
| 7 | `    datos_caja.append(entrenamiento_pubmed[entrenamiento_pubmed["etiqueta"] == etiqueta]["palabras"])` | Agrega la serie de conteo de palabras de esa sección. |
| 8 | `ejes[1].boxplot(datos_caja, showfliers=False)` | Panel 1: dibuja los 5 boxplots ocultando puntos atípicos extremos (`showfliers=False`) para ver claramente las medianas y cuartiles. |
| 9 | `ejes[1].set_xticks(range(1, 6))` | Los boxplots de matplotlib se numeran del 1 al 5. |
| 10 | `ejes[1].set_xticklabels(CLASES_PUBMED, rotation=25)` | Etiqueta cada caja con su sección. |
| 11 | `ejes[1].set_title("Palabras por frase")` | Título del panel 1. |
| 12 | `datos_caja = []` | Reinicia la lista para el boxplot de posición relativa. |
| 13 | `for etiqueta in CLASES_PUBMED:` | Recorre las 5 secciones. |
| 14 | `    datos_caja.append(entrenamiento_pubmed[entrenamiento_pubmed["etiqueta"] == etiqueta]["posicion_relativa"])` | Agrega la posición relativa (`0.0` = inicio, `1.0` = final) de cada frase de esa sección. |
| 15 | `ejes[2].boxplot(datos_caja, showfliers=False)` | Panel 2: muestra visualmente la estructura secuencial rígida de los resúmenes médicos. |
| 16 | `ejes[2].set_xticks(range(1, 6))` | Posiciones `1..5` del eje X. |
| 17 | `ejes[2].set_xticklabels(CLASES_PUBMED, rotation=25)` | Etiquetas de clase rotadas. |
| 18 | `ejes[2].set_title("Posición relativa dentro del resumen (0 = primera frase)")` | Título del panel 2. |
| 19 | `plt.tight_layout()` | Ajusta márgenes. |
| 20 | `plt.show()` | Muestra la figura. |

### Conceptos y generalidades
- **[[histograma-y-boxplot]]**: El panel derecho anticipa una pregunta clave de auditoría de datos: si las secciones están tan ordenadas en el resumen, ¿cuánto se puede acertar sin siquiera leer el texto? Eso se mide en la celda siguiente.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `showfliers=True` en L8?**
   Unas pocas frases larguísimas de 150–250 palabras estirarían tanto el eje Y que las cajas principales (entre 15 y 35 palabras) quedarían aplastadas abajo y apenas se podrían comparar.

---

## Celda de código #26 — Línea base "solo posición" (sin leer el texto) (Celda 52 del notebook)

**¿Qué hace esta celda en cristiano?**
Entrena un árbol de decisión rápido que **solo mira en qué renglón está la frase** (`linea`, `total_lineas`, `posicion_relativa`) sin leer ni una sola palabra, para establecer cuánto aporta la pura estructura del documento como punto de referencia (análogo al experimento "solo hipótesis" de [[inferencia-textual]]).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `columnas_posicion = ["linea", "total_lineas", "posicion_relativa"]` | Define las 3 únicas variables numéricas de posición que verá este árbol "ciego al texto". |
| 2 | `arbol_posicion = DecisionTreeClassifier(max_depth=8, random_state=SEMILLA)` | Crea un árbol de decisión de profundidad máxima 8. |
| 3 | `arbol_posicion.fit(pubmed["train"][columnas_posicion], pubmed["train"]["y"])` | Entrena el árbol solo con la ubicación de cada frase en el entrenamiento. |
| 4 | `prediccion_posicion = arbol_posicion.predict(pubmed["test"][columnas_posicion])` | Predice la sección en el conjunto de prueba sin leer el texto. |
| 5 | `print("Solo posición (sin leer la frase) -> accuracy:", round(accuracy_score(pubmed["test"]["y"], prediccion_posicion), 4),` | Muestra cuánta exactitud se logra solo sabiendo el número de renglón (suele superar el 60 %!). |
| 6 | `      "\| F1 macro:", round(f1_score(pubmed["test"]["y"], prediccion_posicion, average="macro"), 4))` | Muestra también el F1 macro de esta línea base estructural. |

### Conceptos y generalidades
- **Diagnóstico de atajos estructurales**: Este experimento prueba dos cosas a la vez: (1) el orden del resumen lleva muchísima señal (~60 % accuracy sin leer), y (2) nuestros modelos de texto (TF-IDF y BERT) **NO reciben la posición**, así que todo lo que acierten (típicamente >80–85 %) viene puramente de comprender el lenguaje biomédico.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué incluimos esta línea base "solo posición" si luego NO le pasamos la posición a BERT?**
   Sirve como referencia de **dificultad real de la tarea** y como conexión directa con el problema de sesgos del dataset (como en SNLI): demuestra qué porcentaje de la tarea es "posición" y justifica por qué, si queremos auditar qué **palabras** usa BERT para distinguir `METHODS` de `RESULTS`, debemos obligar a BERT a leer solo el texto (si le diéramos el número de línea, podría ignorar el texto y apoyarse en el atajo de posición).

---

## Celda de código #27 — Vectorización TF-IDF y tokenización WordPiece para BERT (Celda 55 del notebook)

**¿Qué hace esta celda en cristiano?**
Prepara las dos representaciones del texto biomédico: (1) una matriz dispersa **TF-IDF** de unigramas y bigramas para la regresión logística, y (2) la **tokenización WordPiece** de `BERT mini` (revisando qué porcentaje de frases se truncan con largo 64, inspeccionando cómo parte términos médicos en subpalabras `##`, y codificando `train`, `dev` y `test` en `input_ids` y `attention_mask`).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `inicio = time.time()` | Marca un tiempo inicial (preparativo). |
| 2 | `vectorizador = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000)` | Configura **TF-IDF**: palabras sueltas y pares consecutivos (`ngram_range=(1, 2)`), ignorando términos muy raros (`min_df=3`), aplicando escala logarítmica a la frecuencia (`sublinear_tf=True`, es decir $1 + \log(\text{tf})$) y tope de 200 000 características. |
| 3 | `X_train_tfidf = vectorizador.fit_transform(pubmed["train"]["texto"])` | Aprende el vocabulario e IDF **solo en train** y transforma las frases de entrenamiento en matriz dispersa ([[fit-y-transform]]). |
| 4 | `X_prueba_tfidf = vectorizador.transform(pubmed["test"]["texto"])` | Transforma las frases de prueba con el vocabulario e IDF aprendidos en train (sin fuga). |
| 5 | `print("Vocabulario TF-IDF (uni + bigramas):", len(vectorizador.vocabulary_), "\| matriz:", X_train_tfidf.shape)` | Imprime tamaño del vocabulario y forma de la matriz dispersa. |
| 7 | `NOMBRE_BERT = "google/bert_uncased_L-4_H-256_A-4"` | Identificador de **BERT mini** en Hugging Face: 4 capas, dimensión oculta 256, 4 cabezas de atención, minúsculas (*uncased*). |
| 8 | `LARGO_BERT = 64` | Longitud máxima de secuencia en tokens ([[padding-de-secuencias]]). |
| 9 | `tokenizador_bert = AutoTokenizer.from_pretrained(NOMBRE_BERT)` | Descarga y carga el tokenizador **WordPiece** exacto con el que se preentrenó BERT mini ([[tokenizacion-subword]]). |
| 10 | `largos = []` | Lista para medir el largo real en piezas WordPiece de una muestra de 20 000 frases. |
| 11 | `for texto in pubmed["train"]["texto"].iloc[:20000]:` | Recorre las primeras 20 000 frases de entrenamiento. |
| 12 | `    largos.append(len(tokenizador_bert(texto)["input_ids"]))` | Guarda cuántos tokens (incluyendo `[CLS]` y `[SEP]`) genera cada frase. |
| 13 | `largos = np.array(largos)` | Convierte a arreglo NumPy para sacar estadísticas. |
| 14 | `print("Piezas por frase (con [CLS] y [SEP]): media", round(largos.mean(), 1), "\| percentil 95:", int(np.percentile(largos, 95)),` | Muestra media y percentil 95 de tokens por frase. |
| 15 | `      "\| máximo:", largos.max(), "\| % que se truncan con", LARGO_BERT, ":", round((largos > LARGO_BERT).mean() * 100, 2))` | Justifica con datos por qué `LARGO_BERT = 64` es adecuado (se trunca solo un pequeño porcentaje de frases largas). |
| 16 | `ejemplo = pubmed["train"]["texto"].iloc[2]` | Selecciona una frase de ejemplo para inspeccionar WordPiece. |
| 17 | `print("\nEjemplo:", ejemplo)` | Imprime la frase original. |
| 18 | `print("Piezas:", tokenizador_bert.convert_ids_to_tokens(tokenizador_bert(ejemplo)["input_ids"]))` | Muestra cómo BERT mini (entrenado en inglés general) trocea términos médicos raros en subpalabras con prefijo `##`. |
| 20 | `if MODO_PRUEBA:` | Decide cuántas frases usará BERT para entrenar según hardware y modo. |
| 21 | `    TAMANO_TRAIN_BERT = 2000` | En modo prueba: solo 2 000 frases. |
| 22 | `elif dispositivo == "cuda":` | Si hay GPU disponible... |
| 23 | `    TAMANO_TRAIN_BERT = len(pubmed["train"])` | Usa las 180 000 frases completas de entrenamiento. |
| 24 | `else:` | Si solo hay CPU... |
| 25 | `    TAMANO_TRAIN_BERT = 60000` | Usa una submuestra de 60 000 frases para que termine en un tiempo razonable. |
| 26 | `TAMANO_VAL_BERT = 500 if MODO_PRUEBA else 5000` | 5 000 frases de validación bastan para medir `val_loss` al final de cada época. |
| 27 | `train_bert = pubmed["train"].sample(TAMANO_TRAIN_BERT, random_state=SEMILLA)` | Extrae la muestra de entrenamiento para BERT. |
| 28 | `val_bert = pubmed["dev"].sample(TAMANO_VAL_BERT, random_state=SEMILLA)` | Extrae la muestra de validación para BERT. |
| 31 | `def codificar_textos(textos):` | Convierte una lista de frases en matrices NumPy `input_ids` y `attention_mask` listas para BERT. |
| 32 | `    codificado = tokenizador_bert(list(textos), padding="max_length", truncation=True, max_length=LARGO_BERT,` | Aplica tokenización con relleno hasta 64 y truncado si excede 64. |
| 33 | `                                  return_tensors="np")` | Devuelve arreglos NumPy directamente. |
| 34 | `    return codificado["input_ids"], codificado["attention_mask"]` | Devuelve los IDs numéricos y la máscara de atención (`1` = token real, `0` = relleno `[PAD]`, ver [[mascaras-de-atencion]]). |
| 37 | `ids_train_bert, mascara_train_bert = codificar_textos(train_bert["texto"])` | Tokeniza entrenamiento. |
| 38 | `ids_val_bert, mascara_val_bert = codificar_textos(val_bert["texto"])` | Tokeniza validación. |
| 39 | `ids_prueba_bert, mascara_prueba_bert = codificar_textos(pubmed["test"]["texto"])` | Tokeniza todo el conjunto oficial de prueba (~30 000 frases). |
| 40 | `print("\nBERT -> train:", ids_train_bert.shape, "\| val:", ids_val_bert.shape, "\| prueba:", ids_prueba_bert.shape)` | Confirma las formas `(N, 64)` en consola. |

### Conceptos y generalidades
- **[[tokenizacion-subword]] en dominio biomédico**: Como `BERT mini` se preentrenó con Wikipedia y libros generales (no con PubMedBERT), palabras como `"arthroplasty"` o `"randomized"` pueden partirse en varias piezas `##`. Esto hará imprescindible reagrupar subpalabras a palabras enteras con `word_ids()` cuando comparemos Atención, Rollout y LIME en la celda #32.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `ngram_range=(1, 1)` en `TfidfVectorizer` (L2) quitando los bigramas?**
   Perderíamos frases clave de dos palabras como `"p <"`, `"confidence interval"`, `"clinical trial"`, `"our results"` o `"significantly higher"`, bajando el desempeño de la regresión logística y empobreciendo su interpretación global.
2. **¿Qué pasa si bajamos `LARGO_BERT` de `64` a `16`?**
   Se truncaría la gran mayoría de las frases biomédicas (que promedian ~25–30 piezas), cortando los resultados y conclusiones clave que suelen aparecer en la segunda mitad de la oración.

---

## Celda de código #28 — Línea base transparente: TF-IDF + Regresión logística y palabras más influyentes (Celda 57 del notebook)

**¿Qué hace esta celda en cristiano?**
Entrena una regresión logística sobre los vectores TF-IDF, la evalúa y registra en prueba, e imprime los **12 términos/bigramas con coeficiente más alto** para cada una de las 5 secciones (explicación intrínseca global inmediata).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `inicio = time.time()` | Inicia cronómetro. |
| 2 | `regresion_texto = LogisticRegression(max_iter=2000, C=4.0)` | Crea regresión logística multiclase con regularización L2 moderadamente ligera (`C=4.0`, inverso de la fuerza de [[regularizacion-l2]]). |
| 3 | `regresion_texto.fit(X_train_tfidf, pubmed["train"]["y"])` | Ajusta los pesos sobre las 180 000 frases TF-IDF en pocos segundos. |
| 4 | `segundos_regresion_texto = time.time() - inicio` | Guarda tiempo de entrenamiento. |
| 5 | `probabilidades_regresion_texto = regresion_texto.predict_proba(X_prueba_tfidf)` | Obtiene probabilidades `(30135, 5)` en prueba. |
| 6 | `registrar("Texto (PubMed RCT)", "TF-IDF + reg. logística", pubmed["test"]["y"].to_numpy(), probabilidades_regresion_texto,` | Registra accuracy, F1 macro y ROC-AUC en `resultados`. |
| 7 | `          segundos_regresion_texto)` | Pasa el tiempo de entrenamiento. |
| 9 | `palabras_tfidf = vectorizador.get_feature_names_out()` | Recupera el arreglo de nombres de los ~200 000 unigramas y bigramas en el mismo orden que las columnas de `coef_`. |
| 10 | `print("\nPalabras / bigramas con más peso para cada sección (coeficientes de la regresión):")` | Encabezado de la explicación intrínseca global. |
| 11 | `for clase in range(5):` | Recorre las 5 secciones biomédicas. |
| 12 | `    mejores = np.argsort(-regresion_texto.coef_[clase])[:12]` | Ordena los coeficientes de la clase de mayor a menor y toma el top 12. |
| 13 | `    print(" ", CLASES_PUBMED[clase].ljust(12), ", ".join(palabras_tfidf[mejores]))` | Imprime las 12 palabras/bigramas más diagnósticos (p. ej. `aim`, `objective` en OBJECTIVE; `randomized`, `allocated` en METHODS; `conclude`, `suggest` en CONCLUSIONS). |

### Conceptos y generalidades
- **Explicabilidad intrínseca de modelos lineales**: En TF-IDF + Regresión logística no hace falta ningún algoritmo post-hoc para explicar el modelo: cada peso $w_{c,j}$ dice literalmente cuánto suma al *logit* de la sección $c$ encontrar la palabra $j$.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `C=4.0` por `C=0.01` en `LogisticRegression` (L2)?**
   Como `C = 1 / λ`, bajar `C` multiplica por 400 la penalización L2: aplastaría casi todos los coeficientes de palabras específicas hacia 0 ([[subajuste]]), bajando el rendimiento y borrando términos técnicos útiles.

---

## Celda de código #29 — Carga de BERT mini con `attn_implementation="eager"` (Celda 58 del notebook)

**¿Qué hace esta celda en cristiano?**
Descarga los pesos preentrenados de `BERT mini`, le acopla una nueva cabeza de clasificación de 5 clases sobre el token `[CLS]` y **fuerza la implementación de atención `"eager"`** para que Hugging Face nos permita extraer las matrices de atención de las 4 capas × 4 cabezas después.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `torch.manual_seed(SEMILLA)` | Fija la semilla para que la inicialización aleatoria de la nueva capa lineal de clasificación (`256 -> 5`) sea reproducible. |
| 2 | `modelo_bert = AutoModelForSequenceClassification.from_pretrained(NOMBRE_BERT, num_labels=5, attn_implementation="eager")` | Carga el [[transformer]] preentrenado con 5 salidas y **`attn_implementation="eager"`** (atención explícita paso a paso, obligatoria para poder leer `output_attentions=True`). |
| 3 | `modelo_bert = modelo_bert.to(dispositivo)` | Mueve el modelo a GPU o CPU. |
| 4 | `print("Parámetros BERT mini:", contar_parametros(modelo_bert))` | Imprime sus ~11 millones de parámetros. |

### Conceptos y generalidades
- **[[transfer-learning]] y [[fine-tuning]]**: Los pesos del cuerpo de BERT vienen ya preentrenados con millones de textos en inglés; solo la cabeza final `classifier (256 → 5)` nace aleatoria y se entrena junto con un ajuste fino suave de todo el modelo.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `attn_implementation="eager"` en la línea 2?**
   ¡Pregunta clásica de examen! En PyTorch 2.x + `transformers` modernos, por defecto Hugging Face usa **`sdpa`** (*Scaled Dot-Product Attention* fusionada / FlashAttention), que por eficiencia **no materializa ni devuelve la matriz $T \times T$ de pesos de atención**. Al pedir `output_attentions=True` en la celda #32, lanzaría un aviso/error o devolvería `None` en `salida.attentions`, rompiendo por completo tanto la visualización de atención como el *Attention Rollout*!

---

## Celda de código #30 — Fine-tuning de BERT mini con recorte dinámico por lote y warmup lineal (Celda 60 del notebook)

**¿Qué hace esta celda en cristiano?**
Define `recortar_lote` (para no malgastar cómputo procesando ceros `[PAD]` innecesarios), `evaluar_bert` y `entrenar_bert` (con `AdamW`, calentamiento lineal del 10 %, recorte de gradientes y caché en disco), realiza el *fine-tuning* de BERT mini durante 2 épocas y dibuja sus curvas de aprendizaje.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def recortar_lote(ids, mascara):` | Optimización clave (*dynamic padding*): recorta el relleno sobrante de cada mini-lote al largo de su frase más larga. |
| 2 | `    largo = int(mascara.sum(dim=1).max())` | Calcula cuántos tokens reales tiene la frase más larga dentro de este lote (si la más larga tiene 35 tokens en vez de 64, ¡ahorra casi la mitad del tiempo!). |
| 3 | `    return ids[:, :largo], mascara[:, :largo]` | Recorta las columnas de ambos tensores a `:largo`. |
| 6 | `def evaluar_bert(modelo, ids, mascara, tamano_lote=256):` | Calcula probabilidades `(N, 5)` con BERT por lotes grandes sin gradientes. |
| 7 | `    modelo.eval()` | Apaga el dropout interno del Transformer. |
| 8 | `    ids = torch.as_tensor(ids, dtype=torch.long)` | Convierte `input_ids` a tensor de enteros largos (índices de [[embeddings]]). |
| 9 | `    mascara = torch.as_tensor(mascara, dtype=torch.long)` | Convierte `attention_mask` a tensor entero. |
| 10 | `    partes = []` | Lista para acumular lotes de probabilidades. |
| 11 | `    with torch.no_grad():` | Desactiva `autograd`. |
| 12 | `        for inicio_lote in range(0, len(ids), tamano_lote):` | Recorre el dataset de 256 en 256 frases. |
| 13 | `            ids_lote, mascara_lote = recortar_lote(ids[inicio_lote:inicio_lote + tamano_lote],` | Recorta el lote al máximo largo real de ese bloque. |
| 14 | `                                                   mascara[inicio_lote:inicio_lote + tamano_lote])` | Pasa la máscara correspondiente. |
| 15 | `            logits = modelo(input_ids=ids_lote.to(dispositivo), attention_mask=mascara_lote.to(dispositivo)).logits` | Pasada *forward* de Hugging Face y extracción del atributo `.logits` `(B, 5)`. |
| 16 | `            partes.append(torch.softmax(logits, dim=1).cpu())` | Aplica softmax por fila y baja a CPU. |
| 17 | `    return torch.cat(partes).numpy()` | Une todos los lotes y devuelve NumPy `(N, 5)`. |
| 20 | `def entrenar_bert(modelo, nombre, epocas, tasa_aprendizaje, tamano_lote):` | Bucle de *fine-tuning* de BERT con sistema de caché en `salidas/`. |
| 21 | `    ruta_modelo = os.path.join(DIR_SALIDAS, "modelo_" + nombre + ".pt")` | Ruta del checkpoint de pesos. |
| 22 | `    ruta_historial = os.path.join(DIR_SALIDAS, "historial_" + nombre + ".csv")` | Ruta del CSV de historial. |
| 23 | `    if os.path.exists(ruta_modelo) and os.path.exists(ruta_historial):` | Si ya se entrenó antes... |
| 24 | `        modelo.load_state_dict(torch.load(ruta_modelo, map_location="cpu"))` | Carga los pesos desde disco sin volver a entrenar. |
| 25 | `        print("Modelo", nombre, "ya entrenado: se carga de", ruta_modelo)` | Informa del uso de caché. |
| 26 | `        return modelo.to(dispositivo), pd.read_csv(ruta_historial)` | Devuelve modelo y DataFrame del historial. |
| 27 | `    ids = torch.as_tensor(ids_train_bert, dtype=torch.long)` | Convierte `input_ids` de entrenamiento a tensor `long`. |
| 28 | `    mascara = torch.as_tensor(mascara_train_bert, dtype=torch.long)` | Convierte `attention_mask` de entrenamiento a tensor `long`. |
| 29 | `    y = torch.as_tensor(train_bert["y"].to_numpy(), dtype=torch.long)` | Convierte etiquetas `0..4` a tensor `long`. |
| 30 | `    modelo = modelo.to(dispositivo)` | Mueve BERT al dispositivo. |
| 31 | `    optimizador = torch.optim.AdamW(modelo.parameters(), lr=tasa_aprendizaje, weight_decay=0.01)` | `AdamW` desacopla el *weight decay* ([[regularizacion-l2]]) del paso adaptativo de Adam — estándar de oro para Transformers. |
| 32 | `    pasos_totales = epocas * ((len(y) + tamano_lote - 1) // tamano_lote)` | Número exacto de actualizaciones de pesos en todo el entrenamiento (división techo). |
| 33 | `    planificador = get_linear_schedule_with_warmup(optimizador, int(0.1 * pasos_totales), pasos_totales)` | Sube suavemente el `lr` de `0` hasta `1e-4` en el primer 10 % de pasos (*warmup*, para no destruir pesos preentrenados al inicio) y luego lo baja linealmente hasta `0`. |
| 34 | `    generador = torch.Generator().manual_seed(SEMILLA)` | Generador reproducible para barajar lotes. |
| 35 | `    filas = []` | Acumulador del historial. |
| 36 | `    mejor_perdida = float("inf")` | Récord de menor pérdida de validación. |
| 37 | `    mejores_pesos = None` | Copia de los mejores pesos. |
| 38 | `    for epoca in range(1, epocas + 1):` | Recorre las épocas (2 en modo completo). |
| 39 | `        inicio_epoca = time.time()` | Cronómetro de la época. |
| 40 | `        modelo.train()` | Activa dropout de BERT. |
| 41 | `        orden = torch.randperm(len(y), generator=generador)` | Baraja el orden de las frases. |
| 42 | `        suma_perdida = 0.0` | Acumulador de pérdida de entrenamiento. |
| 43 | `        aciertos = 0` | Contador de aciertos de entrenamiento. |
| 44 | `        for numero_lote, posicion in enumerate(range(0, len(y), tamano_lote)):` | Itera en mini-lotes de 32 frases, numerando cada lote para imprimir progreso. |
| 45 | `            indices = orden[posicion:posicion + tamano_lote]` | Índices del lote actual. |
| 46 | `            ids_lote, mascara_lote = recortar_lote(ids[indices], mascara[indices])` | Recorta padding sobrante en este lote. |
| 47 | `            y_lote = y[indices].to(dispositivo)` | Mueve etiquetas al dispositivo. |
| 48 | `            logits = modelo(input_ids=ids_lote.to(dispositivo), attention_mask=mascara_lote.to(dispositivo)).logits` | Pasada *forward* de BERT. |
| 49 | `            perdida = F.cross_entropy(logits, y_lote)` | Entropía cruzada sobre las 5 secciones. |
| 50 | `            optimizador.zero_grad()` | Limpia gradientes anteriores. |
| 51 | `            perdida.backward()` | Calcula gradientes en todo el Transformer. |
| 52 | `            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)` | Recorta la norma global de gradientes a 1.0 para estabilizar el *fine-tuning*. |
| 53 | `            optimizador.step()` | Actualiza los pesos con `AdamW`. |
| 54 | `            planificador.step()` | Actualiza la tasa de aprendizaje (¡se llama **por lote**, no por época!). |
| 55 | `            suma_perdida = suma_perdida + perdida.item() * len(indices)` | Acumula pérdida ponderada. |
| 56 | `            aciertos = aciertos + (logits.argmax(dim=1) == y_lote).sum().item()` | Acumula aciertos. |
| 57 | `            if numero_lote % 400 == 0:` | Cada 400 lotes imprime un latido de vida para saber que avanza. |
| 58 | `                print("   lote", numero_lote, "\| pérdida", round(perdida.item(), 4), "\|", round(time.time() - inicio_epoca), "s")` | Muestra pérdida instantánea y segundos transcurridos. |
| 59 | `        probabilidades_val = evaluar_bert(modelo, ids_val_bert, mascara_val_bert)` | Evalúa las 5 000 frases de validación al terminar la época. |
| 60 | `        y_val = val_bert["y"].to_numpy()` | Etiquetas reales de validación. |
| 61 | `        perdida_val = -np.log(probabilidades_val[np.arange(len(y_val)), y_val] + 1e-9).mean()` | Calcula exactamente la entropía cruzada media en validación (`-mean(log p_real)`, con `+ 1e-9` contra `log(0)`). |
| 62 | `        fila = {"epoca": epoca, "loss": suma_perdida / len(y), "accuracy": aciertos / len(y), "val_loss": perdida_val,` | Construye el resumen de la época. |
| 63 | `                "val_accuracy": (probabilidades_val.argmax(axis=1) == y_val).mean(), "segundos": time.time() - inicio_epoca}` | Añade accuracy de validación y duración. |
| 64 | `        filas.append(fila)` | Añade la fila al historial. |
| 65 | `        print("Época", epoca, "\| loss", round(fila["loss"], 4), "\| acc", round(fila["accuracy"], 4), "\| val_loss",` | Imprime las métricas de entrenamiento... |
| 66 | `              round(fila["val_loss"], 4), "\| val_acc", round(fila["val_accuracy"], 4), "\|", round(fila["segundos"]), "s")` | ...y de validación. |
| 67 | `        if perdida_val < mejor_perdida:` | Si esta época mejora la validación... |
| 68 | `            mejor_perdida = perdida_val` | Actualiza récord. |
| 69 | `            mejores_pesos = copy.deepcopy(modelo.state_dict())` | Guarda copia profunda de los pesos. |
| 70 | `    modelo.load_state_dict(mejores_pesos)` | Restaura el mejor checkpoint. |
| 71 | `    historial = pd.DataFrame(filas)` | Convierte historial a DataFrame. |
| 72 | `    torch.save(modelo.state_dict(), ruta_modelo)` | Guarda el modelo en disco. |
| 73 | `    historial.to_csv(ruta_historial, index=False)` | Guarda el CSV de historial. |
| 74 | `    return modelo, historial` | Devuelve modelo entrenado e historial. |
| 77 | `EPOCAS_BERT = 1 if MODO_PRUEBA else 2` | 1 época en modo prueba, 2 en modo real (en *fine-tuning* de BERT sobre 180k frases, 2–3 épocas bastan y más sobreajustan). |
| 78 | `modelo_bert, historial_bert = entrenar_bert(modelo_bert, "pubmed_BERT_mini", EPOCAS_BERT, 1e-4, 32)` | Ejecuta (o carga de caché) el *fine-tuning* con `lr=1e-4` y lotes de 32. |
| 79 | `segundos_bert = historial_bert["segundos"].sum()` | Tiempo total de entrenamiento de BERT. |
| 80 | `graficar_historial({"BERT mini": historial_bert}, "PubMed 20k RCT")` | Grafica las curvas de aprendizaje. |

### Conceptos y generalidades
- **Complejidad cuadrática de la [[auto-atencion]] ($O(T^2)$)**: Gracias a `recortar_lote`, si un lote tiene frases cortas de 32 tokens en vez de 64, la matriz de atención es $32^2 = 1\,024$ en vez de $64^2 = 4\,096$ — ¡4 veces menos cálculo en atención!

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si llamamos `planificador.step()` (L54) una vez por *época* en vez de una vez por *lote*?**
   `pasos_totales` se calculó en número de lotes (ej. ~11 250 pasos). Si llamaras `planificador.step()` solo 2 veces (una por época), el `lr` se quedaría atascado casi en `0.0000001` durante todo el entrenamiento y BERT no aprendería prácticamente nada!
2. **¿Qué pasa si entrenamos BERT mini con `lr = 0.01` (como una CNN) en vez de `1e-4`?**
   Destruiríamos las representaciones lingüísticas preentrenadas (*catastrophic forgetting*): la pérdida se dispararía y BERT se colapsaría prediciendo siempre la clase mayoritaria.

---

## Celda de código #31 — Evaluación de BERT mini y comparación de matrices de confusión con TF-IDF (Celda 61 del notebook)

**¿Qué hace esta celda en cristiano?**
Evalúa `BERT mini` en las ~30 000 frases oficiales de prueba de PubMed, registra sus métricas en `resultados`, imprime su reporte por sección y dibuja las matrices de confusión de **TF-IDF + Regresión logística** y **BERT mini** lado a lado.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `probabilidades_bert = evaluar_bert(modelo_bert, ids_prueba_bert, mascara_prueba_bert)` | Obtiene las probabilidades `(30135, 5)` de BERT mini en prueba. |
| 2 | `y_prueba_pubmed = pubmed["test"]["y"].to_numpy()` | Extrae las etiquetas verdaderas `0..4` de prueba. |
| 3 | `registrar("Texto (PubMed RCT)", "BERT mini (fine-tuning)", y_prueba_pubmed, probabilidades_bert, segundos_bert)` | Registra accuracy, F1 macro, ROC-AUC y tiempo de BERT mini. |
| 4 | `prediccion_bert = probabilidades_bert.argmax(axis=1)` | Clase predicha por BERT para cada frase de prueba. |
| 5 | `print()` | Línea en blanco separadora. |
| 6 | `print(classification_report(y_prueba_pubmed, prediccion_bert, target_names=CLASES_PUBMED, digits=3))` | Muestra precisión, recall y F1 por sección (suele verse que `BACKGROUND` y `OBJECTIVE` son las más difíciles de separar entre sí). |
| 8 | `figura, ejes = plt.subplots(1, 2, figsize=(13, 5))` | Dos paneles lado a lado para comparar ambos modelos de texto. |
| 9 | `ConfusionMatrixDisplay(confusion_matrix(y_prueba_pubmed, probabilidades_regresion_texto.argmax(axis=1)),` | Matriz de confusión de TF-IDF + Regresión logística. |
| 10 | `                       display_labels=CLASES_PUBMED).plot(ax=ejes[0], cmap="Blues", colorbar=False, xticks_rotation=30)` | Dibuja la matriz izquierda con etiquetas rotadas 30°. |
| 11 | `ejes[0].set_title("TF-IDF + regresión logística")` | Título izquierdo. |
| 12 | `ConfusionMatrixDisplay(confusion_matrix(y_prueba_pubmed, prediccion_bert), display_labels=CLASES_PUBMED).plot(` | Matriz de confusión de BERT mini. |
| 13 | `    ax=ejes[1], cmap="Blues", colorbar=False, xticks_rotation=30)` | Dibuja la matriz derecha. |
| 14 | `ejes[1].set_title("BERT mini")` | Título derecho. |
| 15 | `plt.tight_layout()` | Ajusta márgenes. |
| 16 | `plt.savefig(os.path.join(DIR_SALIDAS, "pubmed_confusion.png"), dpi=130, bbox_inches="tight")` | Guarda la figura en `salidas/pubmed_confusion.png`. |
| 17 | `plt.show()` | Muestra la figura. |

### Conceptos y generalidades
- **Confusión semántica real**: Incluso un humano a veces duda entre una frase de `BACKGROUND` que cierra planteando la pregunta y una frase de `OBJECTIVE`, o entre un resultado interpretado (`RESULTS`) y una conclusión (`CONCLUSIONS`). La matriz de confusión refleja exactamente esas fronteras difusas.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué BERT mini supera a TF-IDF + Regresión logística en PubMed aun teniendo que partir palabras médicas raras?**
   Porque TF-IDF es una "bolsa de palabras" (ignora la sintaxis larga y el contexto: `"was not significant"` vs `"was significant"`), mientras que la [[auto-atencion]] de BERT combina toda la estructura gramatical y el tiempo verbal de la frase (pasado en `METHODS`/`RESULTS`, presente en `BACKGROUND`/`CONCLUSIONS`).


## Celda de código #32 — Atención `[CLS]`, *Attention Rollout*, LIME por palabra y comparación visual (Celda 63 del notebook)

**¿Qué hace esta celda en cristiano?**
Construye la maquinaria completa de explicabilidad de texto alineando las piezas WordPiece (`##`) de BERT con palabras enteras: calcula **Atención `[CLS]` de la última capa**, ***Attention Rollout*** (a través de las 4 capas sumando la identidad residual) y **LIME** (perturbando palabras), y dibuja mapas de calor comparativos para 5 aciertos (uno por sección) y 2 errores con alta confianza.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def palabras_de_bert(texto):` | Reconstruye exactamente la lista de palabras que ve BERT (minúsculas, signos separados, uniendo subpalabras `##`) para que Atención, Rollout y LIME hablen sobre **exactamente las mismas palabras**. |
| 2 | `    # divide la frase como la ve BERT: minúsculas, signos separados (las piezas ## quedan unidas a su palabra)` | Comentario explicando el propósito de esta normalización común. |
| 3 | `    codificado = tokenizador_bert(texto, truncation=True, max_length=LARGO_BERT)` | Tokeniza la frase igual que en entrenamiento (respetando el truncado a 64). |
| 4 | `    piezas = tokenizador_bert.convert_ids_to_tokens(codificado["input_ids"])` | Convierte los IDs numéricos a cadenas como `["[CLS]", "rand", "##om", "##ized", ...]`. |
| 5 | `    palabras = []` | Lista que acumulará las palabras reconstruidas. |
| 6 | `    for pieza in piezas[1:-1]:` | Recorre todas las piezas saltándose `[CLS]` (índice 0) y `[SEP]` (último índice). |
| 7 | `        if pieza.startswith("##") and len(palabras) > 0:` | Si es una continuación subword (`##om`, `##ized`)... |
| 8 | `            palabras[-1] = palabras[-1] + pieza[2:]` | ...la pega sin los `##` a la palabra anterior → `"randomized"`. |
| 9 | `        else:` | Si es inicio de palabra nueva o signo de puntuación... |
| 10 | `            palabras.append(pieza)` | ...la agrega como elemento nuevo. |
| 11 | `    return palabras` | Devuelve la lista limpia de palabras. |
| 14 | `def probabilidades_bert_textos(textos):` | Función envoltorio `lista_de_textos -> probabilidades (N, 5)` que requiere LIME y la prueba de borrado. |
| 15 | `    textos = list(textos)` | Asegura que la entrada sea una lista estándar de cadenas. |
| 16 | `    codificado = tokenizador_bert(textos, padding=True, truncation=True, max_length=LARGO_BERT, return_tensors="np")` | Tokeniza todas las variantes con padding dinámico al máximo del lote. |
| 17 | `    return evaluar_bert(modelo_bert, codificado["input_ids"], codificado["attention_mask"])` | Ejecuta BERT en lotes y devuelve la matriz de probabilidades `(N, 5)`. |
| 20 | `def atencion_por_palabra(texto):` | Calcula Atención `[CLS]` última capa, *Attention Rollout* (ambas agregadas por palabra) y el tensor completo de las 16 cabezas. |
| 21 | `    # texto = palabras separadas por espacio (salida de palabras_de_bert); devuelve atención última capa y rollout` | Documenta el contrato de entrada y salida. |
| 22 | `    codificado = tokenizador_bert(texto, truncation=True, max_length=LARGO_BERT, return_tensors="pt")` | Tokeniza la frase en tensores PyTorch conservando el mapeo `word_ids` del tokenizador rápido (*FastTokenizer*). |
| 23 | `    modelo_bert.eval()` | Pone BERT en modo evaluación. |
| 24 | `    with torch.no_grad():` | No necesita gradientes. |
| 25 | `        salida = modelo_bert(input_ids=codificado["input_ids"].to(dispositivo),` | Llama a BERT pasando los tokens... |
| 26 | `                             attention_mask=codificado["attention_mask"].to(dispositivo), output_attentions=True)` | ...y pide `output_attentions=True` (funciona gracias a `attn_implementation="eager"` de la celda #29!). |
| 27 | `    atenciones = torch.stack(salida.attentions)[:, 0].cpu()` | Apila las 4 capas y quita el eje batch `0`: queda tensor `(4 capas, 4 cabezas, T, T)`. |
| 28 | `    ultima = atenciones[-1].mean(dim=0)[0]` | **Atención última capa**: capa `-1`, promedia las 4 cabezas (`dim=0`), y toma la fila `0` correspondiente al token `[CLS]` → vector de largo `T`. |
| 29 | `    largo = atenciones.shape[-1]` | Número total de tokens `T` (incluyendo `[CLS]` y `[SEP]`). |
| 30 | `    identidad = torch.eye(largo)` | Matriz identidad $I$ de tamaño $T \times T$ que modela las **conexiones residuales** ([[layer-norm-y-residuales]]). |
| 31 | `    rollout = identidad` | Inicializa el flujo acumulado en $I$ antes de la capa 1. |
| 32 | `    for capa in range(atenciones.shape[0]):` | Recorre las 4 capas de BERT de abajo hacia arriba (`0, 1, 2, 3`). |
| 33 | `        matriz = 0.5 * atenciones[capa].mean(dim=0) + 0.5 * identidad` | Promedia las 4 cabezas de esa capa y mezcla 50 % atención + 50 % identidad residual ($0.5 A_l + 0.5 I$). |
| 34 | `        matriz = matriz / matriz.sum(dim=-1, keepdim=True)` | Renormaliza cada fila para que siga sumando 1 (matriz estocástica de flujo de información). |
| 35 | `        rollout = matriz @ rollout` | Multiplicación matricial: propaga la atención de la capa actual sobre el flujo acumulado de las capas anteriores. |
| 36 | `    rollout = rollout[0]` | Toma la fila `0` (`[CLS]`): cuánto flujo total llegó desde cada token inicial hasta `[CLS]` al salir de la capa 4. |
| 37 | `    ids_palabra = codificado.word_ids(0)` | Lista de longitud `T` que dice a qué índice de palabra (`0, 1, 2...` o `None` para `[CLS]`/`[SEP]`) pertenece cada pieza WordPiece. |
| 38 | `    cantidad_palabras = max([i for i in ids_palabra if i is not None]) + 1` | Calcula cuántas palabras enteras tiene la frase. |
| 39 | `    atencion_palabra = np.zeros(cantidad_palabras)` | Arreglo para sumar la atención de las subpalabras que componen cada palabra. |
| 40 | `    rollout_palabra = np.zeros(cantidad_palabras)` | Arreglo para sumar el rollout de las subpalabras de cada palabra. |
| 41 | `    for posicion in range(len(ids_palabra)):` | Recorre cada posición token `0..T-1`. |
| 42 | `        if ids_palabra[posicion] is not None:` | Ignora `[CLS]` y `[SEP]` (`None`). |
| 43 | `            atencion_palabra[ids_palabra[posicion]] += ultima[posicion].item()` | Suma la atención de esta pieza a su palabra padre. |
| 44 | `            rollout_palabra[ids_palabra[posicion]] += rollout[posicion].item()` | Suma el rollout de esta pieza a su palabra padre. |
| 45 | `    return atencion_palabra, rollout_palabra, atenciones.numpy()` | Devuelve los dos vectores alineados por palabra más el bloque completo `(4, 4, T, T)`. |
| 48 | `explicador_lime_texto = LimeTextExplainer(class_names=CLASES_PUBMED, split_expression=r"\s+", bow=False, random_state=SEMILLA)` | Crea LIME para texto: parte estrictamente por espacios (`r"\s+"`) y usa **`bow=False`** (posicional: si una palabra aparece dos veces en la frase, trata cada aparición como un elemento independiente, coincidiendo 1-a-1 con `atencion_palabra`). |
| 51 | `def lime_por_palabra(texto, clase, muestras):` | Calcula el vector de pesos LIME para cada posición de palabra de `texto` respecto a `clase`. |
| 52 | `    # split por espacios y bow=False: cada posición es una palabra (las mismas que las de BERT)` | Comentario explicando por qué `as_map()` devuelve índices posicionales exactos. |
| 53 | `    explicacion = explicador_lime_texto.explain_instance(texto, probabilidades_bert_textos, labels=[clase],` | Genera `muestras` variantes de la frase quitando palabras al azar, consulta a BERT y ajusta una regresión lineal local para `clase`. |
| 54 | `                                                         num_features=len(texto.split()), num_samples=muestras)` | Pide pesos para **todas** las palabras de la frase (`num_features = largo`). |
| 55 | `    pesos = np.zeros(len(texto.split()))` | Vector inicializado a cero del mismo largo que la frase. |
| 56 | `    for posicion, peso in explicacion.as_map()[clase]:` | Recorre los pares `(índice_palabra, peso_lineal)` de la explicación LIME. |
| 57 | `        pesos[posicion] = peso` | Coloca cada peso en su posición exacta (positivo = empuja hacia `clase`, negativo = en contra). |
| 58 | `    return pesos` | Devuelve el vector de pesos LIME. |
| 61 | `# ejemplos: un acierto de cada clase y dos errores` | Comentario de selección de 7 frases cortas (≤ 22 palabras para que se lean bien en el eje X). |
| 62 | `ejemplos_texto = []` | Lista de índices de prueba a graficar. |
| 63 | `for clase in range(5):` | Busca un acierto corto de cada una de las 5 secciones. |
| 64 | `    candidatos = np.where((y_prueba_pubmed == clase) & (prediccion_bert == clase) & (pubmed["test"]["palabras"].to_numpy() <= 22))[0]` | Filtra frases acertadas de esa clase con como máximo 22 palabras. |
| 65 | `    if len(candidatos) == 0:` | Respaldo defensivo (útil en `MODO_PRUEBA` con 1 época): si esa clase no tuvo ningún acierto corto... |
| 66 | `        candidatos = np.where((y_prueba_pubmed == clase) & (pubmed["test"]["palabras"].to_numpy() <= 22))[0]` | ...busca cualquier frase corta de esa clase aunque el modelo haya fallado. |
| 67 | `    if len(candidatos) == 0:` | Segundo respaldo: si aun así no hubiera frases ≤ 22 palabras de esa clase... |
| 68 | `        candidatos = np.where(y_prueba_pubmed == clase)[0]` | ...toma cualquier frase real de esa clase para evitar un `IndexError`. |
| 69 | `    ejemplos_texto.append(int(candidatos[0]))` | Toma el primer candidato disponible. |
| 70 | `errores_texto = np.where((y_prueba_pubmed != prediccion_bert) & (pubmed["test"]["palabras"].to_numpy() <= 22))[0]` | Filtra errores cortos de BERT. |
| 71 | `errores_texto = errores_texto[np.argsort(-probabilidades_bert[errores_texto].max(axis=1))][:2]` | Escoge los 2 errores cortos donde BERT estaba más seguro. |
| 72 | `ejemplos_texto = ejemplos_texto + [int(i) for i in errores_texto]` | Concatena los 5 aciertos + 2 errores = 7 frases. |
| 74 | `figura, ejes = plt.subplots(len(ejemplos_texto), 1, figsize=(16, 2.1 * len(ejemplos_texto)))` | Crea 7 paneles apilados verticalmente. |
| 75 | `for fila in range(len(ejemplos_texto)):` | Recorre las 7 frases. |
| 76 | `    indice = ejemplos_texto[fila]` | Índice en el conjunto de prueba. |
| 77 | `    palabras = palabras_de_bert(pubmed["test"]["texto"].iloc[indice])` | Reconstruye las palabras exactas de BERT. |
| 78 | `    texto = " ".join(palabras)` | Une las palabras con espacios simples (entrada común para Atención, Rollout y LIME). |
| 79 | `    clase = int(prediccion_bert[indice])` | Clase predicha por BERT para explicar. |
| 80 | `    atencion_palabra, rollout_palabra, _ = atencion_por_palabra(texto)` | Calcula Atención `[CLS]` y Rollout. |
| 81 | `    pesos_lime = lime_por_palabra(texto, clase, muestras=1000)` | Calcula LIME con 1 000 perturbaciones (alta estabilidad para la figura). |
| 82 | `    matriz = np.vstack([atencion_palabra / atencion_palabra.max(), rollout_palabra / rollout_palabra.max(),` | Normaliza Atención y Rollout a `[0, 1]`... |
| 83 | `                        pesos_lime / (np.abs(pesos_lime).max() + 1e-8)])` | ...y LIME a `[-1, 1]` para apilar las 3 explicaciones en una matriz `(3, num_palabras)`. |
| 84 | `    ejes[fila].imshow(matriz, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)` | Dibuja la tira de calor de 3 filas (rojo = a favor, azul = en contra). |
| 85 | `    ejes[fila].set_yticks([0, 1, 2])` | 3 marcas verticales. |
| 86 | `    ejes[fila].set_yticklabels(["Atención [CLS]", "Rollout", "LIME"], fontsize=8)` | Nombres de los 3 métodos. |
| 87 | `    ejes[fila].set_xticks(range(len(palabras)))` | Una marca horizontal por palabra. |
| 88 | `    ejes[fila].set_xticklabels(palabras, rotation=50, ha="right", fontsize=8)` | Escribe las palabras reales inclinadas 50° debajo del mapa de calor. |
| 89 | `    tipo = "ACIERTO" if clase == y_prueba_pubmed[indice] else "ERROR"` | Etiqueta si BERT acertó o falló esta frase. |
| 90 | `    ejes[fila].set_title(tipo + " — real: " + CLASES_PUBMED[y_prueba_pubmed[indice]] + " \| predicho: " +` | Construye el título con estado, clase real y predicha... |
| 91 | `                         CLASES_PUBMED[clase] + " (" + str(round(probabilidades_bert[indice].max() * 100)) + " %)",` | ...y porcentaje de confianza. |
| 92 | `                         fontsize=10, loc="left")` | Alinea el título a la izquierda. |
| 93 | `plt.suptitle("BERT mini — importancia de cada palabra (rojo = a favor de la clase predicha, azul = en contra)", y=1.0)` | Título global de la figura. |
| 94 | `plt.tight_layout()` | Ajusta márgenes. |
| 95 | `plt.savefig(os.path.join(DIR_SALIDAS, "pubmed_explicaciones.png"), dpi=130, bbox_inches="tight")` | Guarda la imagen en `salidas/pubmed_explicaciones.png`. |
| 96 | `plt.show()` | Muestra la figura. |

### Conceptos y generalidades
- **Alineación subword → palabra (`word_ids`)**: Sin `codificado.word_ids(0)`, una palabra médica partida en 3 subpalabras tendría 3 columnas en BERT y 1 en LIME, imposibilitando compararlos o ponerlos en la misma cuadrícula. Sumar las atenciones de las subpiezas conserva la masa de probabilidad total de la palabra.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en *Attention Rollout* (L33) quitamos `+ 0.5 * identidad` y multiplicamos directamente `atenciones[capa].mean(dim=0)`?**
   Estarías ignorando las **conexiones residuales** del Transformer ($h_{l+1} = h_l + \text{Attn}(h_l)$). Sin la matriz identidad $I$, tras multiplicar 4 matrices de atención sin residuo el producto colapsa muy rápido hacia una distribución casi plana o dominada por tokens "vertedero" como `[SEP]` y el punto final `.`.
2. **¿Qué pasa si ponemos `bow=True` (valor por defecto) en `LimeTextExplainer` (L48)?**
   LIME trataría las palabras como bolsa de palabras (agrupando apariciones repetidas como `"the"` o `"@"` en una sola característica), de modo que `explicacion.as_map()` devolvería IDs de vocabulario y **no** posiciones de palabra `0..len(palabras)-1`, rompiendo `pesos[posicion] = peso` en la línea 57!
3. **¿Qué diferencia hay entre mirar solo `ultima` (L28) frente a `rollout` (L35)?**
   La última capa solo muestra a qué posiciones miró `[CLS]` al final (a menudo mira mucho a `[SEP]` o a signos donde se acumuló información); `rollout` rastrea el camino a través de las 4 capas para ver qué **palabras de entrada** alimentaron esos vectores.

---

## Celda de código #33 — Radiografía de las 16 cabezas de atención de BERT mini (Celda 65 del notebook)

**¿Qué hace esta celda en cristiano?**
Toma una de las frases de ejemplo (`ejemplos_texto[2]`, clase `METHODS`) y dibuja una cuadrícula 4×4 con las **16 matrices de atención $T \times T$** (4 capas × 4 cabezas) para observar cómo se especializa cada cabeza (diagonales = mirar a la misma palabra o vecina; columnas verticales oscuras = cabezas "vertedero" mirando siempre a `[SEP]` o al punto).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `indice = ejemplos_texto[2]` | Escoge el tercer ejemplo (la frase de `METHODS`). |
| 2 | `texto = " ".join(palabras_de_bert(pubmed["test"]["texto"].iloc[indice]))` | Reconstruye el texto normalizado como lo ve BERT. |
| 3 | `_, _, atenciones = atencion_por_palabra(texto)` | Extrae el tensor completo `atenciones` de forma `(4, 4, T, T)`, ignorando los dos vectores por palabra con `_`. |
| 4 | `piezas = tokenizador_bert.convert_ids_to_tokens(tokenizador_bert(texto, truncation=True, max_length=LARGO_BERT)["input_ids"])` | Obtiene la lista exacta de `T` tokens (incluyendo `[CLS]`, subpalabras `##` y `[SEP]`) para etiquetar filas y columnas. |
| 5 | `figura, ejes = plt.subplots(4, 4, figsize=(15, 15))` | Cuadrícula de 4 filas (capas) × 4 columnas (cabezas). |
| 6 | `for capa in range(4):` | Itera de la capa 1 (`0`) a la capa 4 (`3`). |
| 7 | `    for cabeza in range(4):` | Itera por las 4 cabezas de [[auto-atencion]] dentro de esa capa. |
| 8 | `        ejes[capa, cabeza].imshow(atenciones[capa, cabeza], cmap="Blues", vmin=0)` | Pinta la matriz $T \times T$: cada fila suma 1; azul oscuro = atención alta de la pieza-fila hacia la pieza-columna. |
| 9 | `        ejes[capa, cabeza].set_title("Capa " + str(capa + 1) + ", cabeza " + str(cabeza + 1), fontsize=9)` | Título numerado del 1 al 4. |
| 10 | `        ejes[capa, cabeza].set_xticks(range(len(piezas)))` | Una marca por token en el eje X. |
| 11 | `        ejes[capa, cabeza].set_yticks(range(len(piezas)))` | Una marca por token en el eje Y. |
| 12 | `        ejes[capa, cabeza].set_xticklabels(piezas if capa == 3 else [], rotation=90, fontsize=6)` | Muestra los nombres de tokens abajo solo en la última fila (`capa == 3`) para no abarrotar la cuadrícula. |
| 13 | `        ejes[capa, cabeza].set_yticklabels(piezas if cabeza == 0 else [], fontsize=6)` | Muestra los nombres de tokens a la izquierda solo en la primera columna (`cabeza == 0`). |
| 14 | `plt.suptitle("Atención de las 16 cabezas — " + texto[:90])` | Título general con el comienzo de la frase. |
| 15 | `plt.tight_layout()` | Ajusta márgenes. |
| 16 | `plt.show()` | Muestra la cuadrícula 4×4. |

### Conceptos y generalidades
- **Atención multi-cabeza ([[auto-atencion]])**: Este gráfico hace tangible por qué promediar cabezas a ciegas puede diluir señal: unas cabezas aprenden sintaxis local (mirar a la palabra siguiente/anterior), otras atienden a palabras clave de dominio y otras actúan como "no-op" volcando atención en `[SEP]` cuando no tienen nada que aportar.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué significa ver una franja vertical azul muy oscura en la última columna (`[SEP]`) de varias cabezas?**
   Es un fenómeno famoso en BERT (Clark et al., 2019): como el `softmax` obliga a que cada fila sume 1, cuando una cabeza no encuentra ninguna palabra relevante a la que atender, "aparca" su peso sobrante en el token neutro `[SEP]` (o en el punto final). Por eso ver mucho peso en `[SEP]` **no** significa que `[SEP]` sea semánticamente importante.

---

## Celda de código #34 — Prueba de borrado en PubMed: "¿Atención es explicación?" (Celda 67 del notebook)

**¿Qué hace esta celda en cristiano?**
Pone a prueba el famoso debate *"Attention is not explanation"* (Jain y Wallace, 2019) sobre 150 frases reales de PubMed: borra las **3 palabras** top según **Atención `[CLS]`**, **Rollout**, **LIME** y **Azar**, mide cuánto cae la probabilidad de BERT en cada caso y guarda los resultados en `fidelidad`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `CANTIDAD_FIDELIDAD_TEXTO = 30 if MODO_PRUEBA else 150` | 30 frases en modo prueba, 150 en ejecución real (LIME hace 300 inferencias de BERT por frase, así que 150 es un buen equilibrio velocidad/precisión). |
| 2 | `muestra_texto = np.random.RandomState(SEMILLA).choice(len(y_prueba_pubmed), CANTIDAD_FIDELIDAD_TEXTO, replace=False)` | Selecciona 150 frases de prueba al azar de forma reproducible. |
| 3 | `caidas_texto = {"Atención [CLS]": [], "Rollout": [], "LIME": [], "Azar": []}` | Diccionario que acumulará las caídas de probabilidad de cada método. |
| 4 | `probabilidad_original_texto = []` | Lista con la probabilidad original antes de borrar palabras. |
| 5 | `generador_texto = np.random.RandomState(SEMILLA)` | Generador reproducible para elegir 3 palabras al azar. |
| 6 | `inicio = time.time()` | Cronometra el experimento completo. |
| 7 | `for indice in muestra_texto:` | Recorre las 150 frases seleccionadas. |
| 8 | `    palabras = palabras_de_bert(pubmed["test"]["texto"].iloc[indice])` | Extrae la lista de palabras de la frase. |
| 9 | `    if len(palabras) < 6:` | Si una frase es diminuta (menos de 6 palabras, borrar 3 sería borrar más de la mitad)... |
| 10 | `        continue` | ...la salta para mantener la prueba comparable. |
| 11 | `    texto = " ".join(palabras)` | Une las palabras con espacios. |
| 12 | `    probabilidades_original = probabilidades_bert_textos([texto])[0]` | Mide las 5 probabilidades originales de BERT sobre la frase intacta. |
| 13 | `    clase = int(probabilidades_original.argmax())` | Toma la clase predicha por BERT. |
| 14 | `    atencion_palabra, rollout_palabra, _ = atencion_por_palabra(texto)` | Calcula importancias por Atención `[CLS]` y Rollout. |
| 15 | `    importancias = {"Atención [CLS]": atencion_palabra, "Rollout": rollout_palabra,` | Agrupa las 4 listas de importancias en un diccionario... |
| 16 | `                    "LIME": lime_por_palabra(texto, clase, muestras=300),` | ...calculando LIME con 300 muestras para agilizar el bucle de 150 frases... |
| 17 | `                    "Azar": generador_texto.rand(len(palabras))}` | ...y asignando puntuaciones aleatorias uniformes para la línea base "Azar". |
| 18 | `    variantes = []` | Construirá las 4 frases modificadas (una por método) para evaluarlas juntas en un solo mini-lote de BERT. |
| 19 | `    for metodo in importancias:` | Recorre los 4 métodos en orden. |
| 20 | `        quitar = set(np.argsort(-importancias[metodo])[:3])` | Encuentra los índices de las **3 palabras** con puntuación más alta según ese método. |
| 21 | `        variantes.append(" ".join([palabras[i] for i in range(len(palabras)) if i not in quitar]))` | Reconstruye la frase omitiendo esas 3 palabras. |
| 22 | `    probabilidades_variantes = probabilidades_bert_textos(variantes)[:, clase]` | Pasa las 4 frases borradas de golpe por BERT y toma la probabilidad resultante de `clase`. |
| 23 | `    for posicion, metodo in enumerate(importancias):` | Recorre los 4 métodos. |
| 24 | `        caidas_texto[metodo].append(probabilidades_original[clase] - probabilidades_variantes[posicion])` | Registra cuánto bajó la probabilidad de la clase predicha al quitar las 3 palabras de cada método. |
| 25 | `    probabilidad_original_texto.append(probabilidades_original[clase])` | Guarda la probabilidad original de esta frase. |
| 26 | `print("Frases evaluadas:", len(probabilidad_original_texto), "\| tiempo:", round(time.time() - inicio), "s")` | Imprime cuántas frases pasaron el filtro `>= 6` palabras y el tiempo total. |
| 27 | `for metodo in caidas_texto:` | Recorre los 4 métodos para mostrar y registrar sus resultados. |
| 28 | `    print(metodo.ljust(15), "-> caída media de la probabilidad al quitar 3 palabras:", round(np.mean(caidas_texto[metodo]), 3))` | Imprime la caída promedio de cada método. |
| 29 | `    if metodo != "Azar":` | Registra los 3 métodos explicativos en `fidelidad` (usando `"Azar"` como columna `caida_azar`). |
| 30 | `        fidelidad.append({"dominio": "Texto (PubMed RCT)", "modelo": "BERT mini", "metodo": metodo,` | Crea el registro para la tabla global de la Parte E. |
| 31 | `                          "fraccion_borrada": "3 palabras", "p_original": np.mean(probabilidad_original_texto),` | Incluye descripción y probabilidad base. |
| 32 | `                          "caida_explicacion": np.mean(caidas_texto[metodo]), "caida_azar": np.mean(caidas_texto["Azar"])})` | Incluye caída del método y caída al azar. |

### Conceptos y generalidades
- **Por qué en PubMed no llamamos a `prueba_de_borrado` de la celda #2**: Porque cada frase tiene un número **distinto** de palabras (en imágenes todas son 1 024 píxeles y en ECG todas son 140 muestras), así que no se pueden apilar en una matriz rectangular `(N, elementos)`. Esta celda implementa exactamente la misma lógica adaptada a textos de longitud variable.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué resultado suele dar esta celda y qué demuestra sobre el debate *"Attention is not explanation"*?**
   Típicamente **LIME** produce una caída de probabilidad drásticamente mayor (muchas veces más que el azar), mientras que **Atención `[CLS]`** y **Rollout** producen caídas mucho menores (a veces apenas por encima del azar). Eso demuestra experimentalmente que la atención cruda muestra **por dónde fluye/se mezcla la información**, pero no garantiza señalar las palabras causalmente decisivas para la clasificación.
2. **¿Qué pasa si bajamos `muestras=300` de LIME (L16) a `muestras=20`?**
   Con solo 20 frases perturbadas para ajustar una regresión lineal sobre 15–30 palabras, el modelo lineal local queda sobreparametrizado/inestable: los pesos de LIME saldrían ruidosos y su caída en la prueba de borrado empeoraría notablemente.

---

# Parte D — Tabular: Adult Census Income con árboles, XGBoost y SHAP

## Celda de código #35 — Descarga, limpieza inicial y exploración de Adult Census Income (Celda 70 del notebook)

**¿Qué hace esta celda en cristiano?**
Descarga `adult.zip` de UCI, lee los archivos oficiales `adult.data` (entrenamiento) y `adult.test` (prueba, saltándose su cabecera rara y quitando el punto final de `">50K."`), convierte `"? "` en `NaN` para contar valores faltantes, crea la etiqueta binaria `y` (`1` si gana `>50K`, `0` si no) e inspecciona las primeras filas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `COLUMNAS_ADULT = ["edad", "clase_trabajo", "fnlwgt", "educacion", "anios_educacion", "estado_civil", "ocupacion",` | Nombres en español de las primeras 7 columnas del censo de 1994 (el archivo original no trae fila de encabezados). |
| 2 | `                  "relacion", "raza", "sexo", "ganancia_capital", "perdida_capital", "horas_semana", "pais", "ingreso"]` | Completa las 15 columnas (14 atributos + la etiqueta `ingreso`). |
| 3 | `ruta_adult = os.path.join(DIR_DATOS, "adult.zip")` | Ruta local `datos/adult.zip`. |
| 4 | `if not os.path.exists(ruta_adult):` | Descarga solo si no existe ya en disco. |
| 5 | `    urllib.request.urlretrieve("https://archive.ics.uci.edu/static/public/2/adult.zip", ruta_adult)` | Descarga el zip oficial del repositorio UCI. |
| 6 | `with zipfile.ZipFile(ruta_adult) as archivo:` | Abre el zip en modo lectura. |
| 7 | `    adult_train = pd.read_csv(archivo.open("adult.data"), names=COLUMNAS_ADULT, skipinitialspace=True, na_values="?")` | Lee el entrenamiento: `skipinitialspace=True` quita los espacios que el CSV trae tras cada coma (`", Male"` → `"Male"`), y `na_values="?"` convierte los signos `?` en `NaN` reales. |
| 8 | `    adult_prueba = pd.read_csv(archivo.open("adult.test"), names=COLUMNAS_ADULT, skipinitialspace=True, na_values="?",` | Lee el archivo de prueba con las mismas reglas... |
| 9 | `                               skiprows=1)` | ...saltándose la primera línea basura `"|1x3 Cross validator"` que trae el archivo oficial `adult.test`. |
| 10 | `adult_train = adult_train.dropna(subset=["ingreso"])` | Elimina cualquier línea vacía al final del archivo donde `ingreso` quedase `NaN`. |
| 11 | `adult_prueba = adult_prueba.dropna(subset=["ingreso"])` | Lo mismo para el conjunto de prueba. |
| 12 | `for tabla in [adult_train, adult_prueba]:` | Procesa ambos DataFrames con la misma lógica. |
| 13 | `    tabla["y"] = (tabla["ingreso"].str.replace(".", "", regex=False) == ">50K").astype(int)` | **Trampa clásica de Adult**: en `adult.test` la etiqueta trae un punto al final (`">50K."`, `"<=50K."`); `.str.replace(".", "", regex=False)` limpia ese punto antes de comparar con `">50K"` y pasar `True/False` a `1/0`. |
| 14 | `print("Entrenamiento:", adult_train.shape, "\| prueba:", adult_prueba.shape)` | Imprime tamaños: ~32 561 filas de train y ~16 281 de prueba. |
| 15 | `print("Proporción con ingreso > 50K -> train:", round(adult_train["y"].mean(), 3), "\| prueba:", round(adult_prueba["y"].mean(), 3))` | Muestra el desbalance moderado (~24 % gana >50K, ~76 % gana ≤50K en ambos conjuntos). |
| 16 | `print("\nValores faltantes (train):")` | Encabezado de conteo de `NaN`. |
| 17 | `print(adult_train.isna().sum()[adult_train.isna().sum() > 0].to_string())` | Lista solo las columnas que tienen faltantes (`clase_trabajo`, `ocupacion`, `pais`). |
| 18 | `adult_train.head()` | Muestra las primeras 5 filas como tabla bonita en Jupyter. |

### Conceptos y generalidades
- **Limpieza defensiva de datasets reales**: Detalles aparentemente pequeños como `skipinitialspace=True`, `skiprows=1` y el punto final en `">50K."` son errores reales famosos del dataset Adult.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos `.str.replace(".", "", regex=False)` en la línea 13?**
   En `adult_prueba`, **todas** las filas tendrían `">50K." != ">50K"`, ¡dejando `y_prueba_adult` lleno de puros ceros (`0 %` de clase positiva)! Cualquier evaluación en prueba sería totalmente inválida o lanzaría error en `roc_auc_score`.
2. **¿Qué pasa si olvidamos `regex=False` en `.str.replace(".", "")`?**
   En expresiones regulares, el punto `.` significa **"cualquier carácter"**! Borraría la cadena entera dejándola vacía `""`, y de nuevo todos los `y` serían `0`!

---

## Celda de código #36 — Exploración de redundancias, distribuciones y sesgos demográficos en Adult (Celda 71 del notebook)

**¿Qué hace esta celda en cristiano?**
Comprueba que `educacion` y `anios_educacion` son redundantes 1-a-1, dibuja 6 gráficos exploratorios (edad, horas, educación, sexo, raza y estado civil frente a `>50K`) e imprime las tasas reales de `>50K` por sexo y raza más la **tabla cruzada de `relacion` contra `sexo`** (que delata de inmediato el enorme proxy `Husband`/`Wife`).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `print(adult_train.describe().round(1).to_string())` | Estadísticas descriptivas (media, min, cuartiles, max) de todas las columnas numéricas. |
| 2 | `print("\n¿educacion y anios_educacion dicen lo mismo? Valores distintos de anios_educacion por cada nivel educativo:",` | Comprueba si cada nivel de texto (`Bachelors`, `HS-grad`, etc.) corresponde a un único número de años. |
| 3 | `      adult_train.groupby("educacion")["anios_educacion"].nunique().max())` | Imprime `1`: confirmación exacta de duplicidad 1-a-1, justificando eliminar la columna textual `educacion`. |
| 5 | `figura, ejes = plt.subplots(2, 3, figsize=(17, 8))` | Cuadrícula de 2 filas × 3 columnas (6 gráficos). |
| 6 | `for clase, color, nombre in [(0, COLOR_AZUL, "<= 50K"), (1, COLOR_NARANJA, "> 50K")]:` | Superpone los histogramas de las dos clases de ingreso. |
| 7 | `    ejes[0, 0].hist(adult_train[adult_train["y"] == clase]["edad"], bins=40, alpha=0.6, color=color, label=nombre, density=True)` | Panel `(0, 0)`: distribución normalizada (`density=True`) de `edad` para ≤50K vs >50K. |
| 8 | `    ejes[0, 1].hist(adult_train[adult_train["y"] == clase]["horas_semana"], bins=40, alpha=0.6, color=color, label=nombre, density=True)` | Panel `(0, 1)`: distribución normalizada de `horas_semana`. |
| 9 | `ejes[0, 0].set_title("Edad")` | Título del primer panel. |
| 10 | `ejes[0, 1].set_title("Horas por semana")` | Título del segundo panel. |
| 11 | `ejes[0, 0].legend()` | Leyenda de colores `<= 50K` / `> 50K`. |
| 12 | `tasa_educacion = adult_train.groupby("anios_educacion")["y"].mean()` | Calcula la proporción de personas con >50K para cada cantidad de años de estudio. |
| 13 | `ejes[0, 2].bar(tasa_educacion.index, tasa_educacion.values, color=COLOR_AZUL)` | Panel `(0, 2)`: barras mostrando cómo sube fuertemente el ingreso con más educación. |
| 14 | `ejes[0, 2].set_title("% con > 50K según años de educación")` | Título del tercer panel. |
| 15 | `for eje, columna in [(ejes[1, 0], "sexo"), (ejes[1, 1], "raza"), (ejes[1, 2], "estado_civil")]:` | Recorre las 3 columnas categóricas clave para la fila inferior. |
| 16 | `    tasa = adult_train.groupby(columna)["y"].mean().sort_values()` | Tasa de >50K por categoría, ordenada de menor a mayor. |
| 17 | `    eje.barh(tasa.index, tasa.values, color=COLOR_NARANJA)` | Gráfico de barras horizontales (más legible para textos largos). |
| 18 | `    eje.set_title("% con > 50K según " + columna)` | Título dinámico con el nombre de la columna. |
| 19 | `plt.tight_layout()` | Ajusta márgenes. |
| 20 | `plt.show()` | Muestra los 6 paneles. |
| 22 | `print("Proporción con > 50K por sexo:", adult_train.groupby("sexo")["y"].mean().round(3).to_dict())` | Muestra la brecha histórica de los datos de 1994 (~30.6 % hombres vs ~10.9 % mujeres ganan >50K). |
| 23 | `print("Cantidad por sexo:", adult_train["sexo"].value_counts().to_dict())` | Muestra que además hay aproximadamente el doble de hombres que de mujeres en la muestra. |
| 24 | `print("Proporción con > 50K por raza:", adult_train.groupby("raza")["y"].mean().round(3).to_dict())` | Muestra las diferencias por raza en el censo de 1994. |
| 25 | `print("\nRelación (rol en el hogar) contra sexo:")` | Encabezado de la tabla de contingencia clave para entender el sesgo oculto. |
| 26 | `print(pd.crosstab(adult_train["relacion"], adult_train["sexo"]).to_string())` | **Tabla reveladora**: `Husband` es 99.99 % hombres y `Wife` es 99.9 % mujeres — ¡`relacion` es un chivato casi perfecto de `sexo` aunque borres la columna `sexo`! |

### Conceptos y generalidades
- **Sesgo histórico en los datos**: El modelo no "nace machista", sino que **aprende y amplifica** las desigualdades grabadas en las etiquetas históricas del censo de EE. UU. de 1994 (donde hombres tienen casi 3× más probabilidad de superar 50K que mujeres).
- **Por qué se usa `density=True` en L7–L8**: Como hay 3 veces más gente con `<= 50K` que con `> 50K`, sin `density=True` la barra azul aplastaría visualmente a la naranja; normalizar el área de cada histograma a 1 permite comparar la forma de ambas distribuciones.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si dejamos `educacion` y `anios_educacion` juntas al entrenar y luego calculamos SHAP o importancia por permutación?**
   Dos variables 100 % redundantes se **reparten el crédito entre sí** (colinealidad): parecería que cada una importa la mitad, y en importancia por permutación barajar `anios_educacion` casi no bajaría el ROC-AUC porque el árbol seguiría leyendo exactamente la misma información desde `educacion`!

---

## Celda de código #37 — Preprocesamiento de Adult: imputación, split estratificado, One-Hot y mapeo a columnas originales (Celda 74 del notebook)

**¿Qué hace esta celda en cristiano?**
Selecciona las 5 columnas numéricas y 7 categóricas (descartando `fnlwgt` y `educacion`), imputa los faltantes categóricos como `"Desconocido"`, separa un 15 % de validación estratificada del entrenamiento (para el *early stopping* de XGBoost), aplica **One-Hot Encoding** ajustado solo en entrenamiento, y construye el vector `columna_original` para poder reagrupar las ~100 columnas one-hot de vuelta a los 12 atributos humanos al calcular SHAP y LIME.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `NUMERICAS_ADULT = ["edad", "anios_educacion", "ganancia_capital", "perdida_capital", "horas_semana"]` | Lista de las 5 variables numéricas válidas (excluye `fnlwgt` porque es un peso estadístico del censo, no un atributo personal). |
| 2 | `CATEGORICAS_ADULT = ["clase_trabajo", "estado_civil", "ocupacion", "relacion", "raza", "sexo", "pais"]` | Lista de las 7 variables categóricas (excluye `educacion` por ser duplicado exacto de `anios_educacion`). |
| 5 | `def preparar_adult(tabla):` | Limpia e imputa faltantes sin modificar el DataFrame original. |
| 6 | `    tabla = tabla.copy()` | Copia defensiva. |
| 7 | `    for columna in CATEGORICAS_ADULT:` | Recorre las 7 columnas de texto. |
| 8 | `        tabla[columna] = tabla[columna].fillna("Desconocido")` | Convierte los `NaN` (`?`) en una categoría propia `"Desconocido"`, conservando la información de que el dato faltaba ([[valores-faltantes]]). |
| 9 | `    return tabla[NUMERICAS_ADULT + CATEGORICAS_ADULT]` | Devuelve solo las 12 columnas elegidas en orden fijo (primero las 5 numéricas, luego las 7 categóricas). |
| 12 | `atributos_train_completo = preparar_adult(adult_train)` | Prepara todo el entrenamiento oficial. |
| 13 | `atributos_prueba_adult = preparar_adult(adult_prueba)` | Prepara todo el conjunto oficial de prueba. |
| 14 | `y_train_completo = adult_train["y"].to_numpy()` | Etiquetas binarias de entrenamiento completo. |
| 15 | `y_prueba_adult = adult_prueba["y"].to_numpy()` | Etiquetas binarias de prueba. |
| 16 | `atributos_train_adult, atributos_val_adult, y_train_adult, y_val_adult = train_test_split(` | Separa el entrenamiento oficial en 85 % entrenamiento efectivo y 15 % [[conjunto-de-validacion]]. |
| 17 | `    atributos_train_completo, y_train_completo, test_size=0.15, stratify=y_train_completo, random_state=SEMILLA)` | Estratificado por `y` y reproducible. |
| 18 | `if MODO_PRUEBA:` | Si estamos en modo prueba rápida... |
| 19 | `    atributos_train_adult = atributos_train_adult.iloc[:4000]` | Recorta el entrenamiento a 4 000 filas. |
| 20 | `    y_train_adult = y_train_adult[:4000]` | Recorta sus etiquetas a 4 000. |
| 22 | `transformador_arboles = ColumnTransformer([("numericas", "passthrough", NUMERICAS_ADULT),` | [[column-transformer]]: deja las 5 numéricas intactas (`"passthrough"`, los árboles no necesitan escalado)... |
| 23 | `                                           ("categoricas", OneHotEncoder(handle_unknown="ignore", sparse_output=False),` | ...y aplica [[one-hot-encoding]] denso (`sparse_output=False`) ignorando categorías nunca vistas en prueba (`handle_unknown="ignore"`). |
| 24 | `                                            CATEGORICAS_ADULT)], verbose_feature_names_out=False)` | `verbose_feature_names_out=False` evita prefijos feos como `categoricas__sexo_Male` y deja nombres limpios `sexo_Male`. |
| 25 | `transformador_arboles.fit(atributos_train_adult)` | Aprende las categorías **solo en train** (sin [[fuga-de-informacion]]). |
| 26 | `nombres_columnas = list(transformador_arboles.get_feature_names_out())` | Lista de nombres de las ~100 columnas resultantes (las 5 numéricas + todas las dummies one-hot). |
| 27 | `X_train_adult = pd.DataFrame(transformador_arboles.transform(atributos_train_adult), columns=nombres_columnas)` | Transforma train y lo envuelve en DataFrame con nombres legibles (clave para SHAP y XGBoost). |
| 28 | `X_val_adult = pd.DataFrame(transformador_arboles.transform(atributos_val_adult), columns=nombres_columnas)` | Transforma validación. |
| 29 | `X_prueba_adult = pd.DataFrame(transformador_arboles.transform(atributos_prueba_adult), columns=nombres_columnas)` | Transforma prueba. |
| 30 | `print("Columnas tras one-hot:", len(nombres_columnas), "\| train:", X_train_adult.shape, "\| val:", X_val_adult.shape,` | Imprime dimensiones resultantes. |
| 31 | `      "\| prueba:", X_prueba_adult.shape)` | Completa el resumen de formas. |
| 32 | `print("Ejemplo de columnas:", nombres_columnas[:8], "...")` | Muestra las primeras 8 columnas como comprobación. |
| 34 | `# a qué atributo original pertenece cada columna one-hot (para sumar sus valores SHAP)` | Comentario clave: SHAP es **aditivo**, así que el SHAP total de `pais` es la suma exacta de los SHAP de `pais_Mexico`, `pais_USA`, etc.! |
| 35 | `columna_original = []` | Lista paralela a `nombres_columnas` que guarda el nombre del atributo padre de cada columna. |
| 36 | `for nombre in nombres_columnas:` | Recorre cada columna transformada. |
| 37 | `    if nombre in NUMERICAS_ADULT:` | Si es una de las 5 numéricas... |
| 38 | `        columna_original.append(nombre)` | ...su atributo padre es ella misma. |
| 39 | `    else:` | Si es una columna one-hot (como `ocupacion_Exec-managerial`)... |
| 40 | `        for categorica in CATEGORICAS_ADULT:` | ...busca cuál de las 7 categóricas coincide con su prefijo... |
| 41 | `            if nombre.startswith(categorica + "_"):` | ...comprobando `"ocupacion_"`. |
| 42 | `                columna_original.append(categorica)` | Registra `"ocupacion"` como padre. |
| 43 | `                break` | Sale del bucle interno al encontrarla. |
| 44 | `columna_original = np.array(columna_original)` | Convierte a arreglo NumPy para usarlo directamente en `.groupby(columna_original)`. |

### Conceptos y generalidades
- **Aditividad de SHAP al reagrupar One-Hot**: Gracias a que los valores de Shapley son aditivos, sumar los valores SHAP de las 42 columnas `pais_*` produce exactamente el impacto neto del atributo `pais` sobre la predicción de esa persona, sin perder la comprobación de aditividad.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `handle_unknown="ignore"` en `OneHotEncoder` (L23)?**
   Si aparece un país de nacimiento en `adult_prueba` que no estaba en `atributos_train_adult` (por ejemplo, `Holand-Netherlands` tiene solo 1 persona en todo el dataset!), `transformador_arboles.transform(...)` lanzaría un `ValueError: Found unknown categories` y pararía el notebook.
2. **¿Por qué NO escalamos las columnas numéricas en `transformador_arboles`?**
   Porque los árboles (Árbol de decisión, Random Forest, XGBoost) hacen cortes de tipo `edad > 35`: son totalmente invariantes a transformaciones monótonas como el Z-score, y mantener los valores reales (`edad = 42`, `horas = 40`) hace que tanto las reglas del `plot_tree` como los gráficos de SHAP sean 100 % legibles en unidades humanas. Solo escalamos las 5 numéricas dentro del `Pipeline` de la Regresión logística (siguiente celda).

---

## Celda de código #38 — Definición de los 4 modelos tabulares (Regresión logística, Árbol, Random Forest, XGBoost) (Celda 76 del notebook)

**¿Qué hace esta celda en cristiano?**
Instancia en un diccionario los cuatro modelos del dominio tabular, ordenados de más simple/transparente a más potente/caja negra: **Regresión logística** (con `StandardScaler` solo para las 5 numéricas dentro de un `Pipeline`), **Árbol de decisión** (profundidad 4), **Random Forest** (300 árboles) y **XGBoost** (hasta 2 000 árboles con *early stopping*).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `modelos_adult = {` | Diccionario que agrupa los 4 clasificadores bajo un nombre legible. |
| 2 | `    "Regresión logística": Pipeline([("escala", ColumnTransformer([("numericas", StandardScaler(), list(range(len(NUMERICAS_ADULT))))],` | [[pipeline]] que aplica [[estandarizacion-z-score]] solo a los índices `0..4` (las 5 numéricas) para que `ganancia_capital` (hasta 99 999) no aplaste a `anios_educacion` (1–16)... |
| 3 | `                                                                  remainder="passthrough")),` | ...dejando intactas las columnas binarias `0/1` del one-hot (`remainder="passthrough"`). |
| 4 | `                                     ("modelo", LogisticRegression(max_iter=3000, C=1.0))]),` | Modelo lineal con regularización L2 estándar y 3 000 iteraciones máximas. |
| 5 | `    "Árbol de decisión": DecisionTreeClassifier(max_depth=4, random_state=SEMILLA),` | Árbol de profundidad máxima 4 (máximo $2^4 = 16$ hojas): **100 % interpretable por diseño** en un solo dibujo. |
| 6 | `    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEMILLA),` | 300 árboles independientes en paralelo (`min_samples_leaf=5` frena sobreajuste en hojas pequeñas). |
| 7 | `    "XGBoost": XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,` | Gradient boosting secuencial: hasta 2 000 árboles poco profundos (`max_depth=5`), pasos pequeños (`0.05`), muestreando 80 % de filas y 80 % de columnas por árbol para regularizar. |
| 8 | `                             early_stopping_rounds=50, eval_metric="logloss", n_jobs=-1, random_state=SEMILLA),` | Para automáticamente si el `logloss` de validación no mejora en 50 rondas seguidas y restaura el mejor árbol. |
| 9 | `}` | Cierra el diccionario de modelos. |

### Conceptos y generalidades
- **Frontera precisión vs interpretabilidad**: En Adult vemos el clásico compromiso de XAI: el árbol de profundidad 4 se lee en 10 segundos pero tiene menor ROC-AUC; XGBoost logra el mejor ROC-AUC (~0.92+) a costa de sumar cientos de árboles, por lo que necesitamos SHAP para explicarlo.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si subimos `max_depth=4` del `DecisionTreeClassifier` (L5) a `max_depth=None` (sin límite)?**
   El árbol crecería con miles de nodos memorizando el entrenamiento ([[sobreajuste]]), empeoraría en prueba y **perdería totalmente su interpretabilidad**: sería imposible dibujarlo ni leer sus reglas.
2. **¿Qué pasa si quitamos `StandardScaler` del `Pipeline` de la Regresión logística (L2)?**
   Columnas con valores de hasta `99 999` (`ganancia_capital`) frente a `0/1` harían que la optimización tarde mucho más en converger y que la penalización L2 (`C=1.0`) castigue de forma totalmente desigual a las variables según su escala.

---

## Celda de código #39 — Entrenamiento, evaluación, curvas ROC y matriz de confusión en Adult (Celda 78 del notebook)

**¿Qué hace esta celda en cristiano?**
Entrena los 4 modelos de Adult (pasando el conjunto de validación a XGBoost para su *early stopping*), registra sus métricas en `resultados`, dibuja las 4 **curvas ROC** superpuestas en el panel izquierdo y la matriz de confusión de **XGBoost** en el panel derecho.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `probabilidades_adult = {}` | Diccionario que guardará las matrices de probabilidad `(16281, 2)` de cada modelo en prueba. |
| 2 | `for nombre in modelos_adult:` | Recorre los 4 modelos. |
| 3 | `    inicio = time.time()` | Inicia cronómetro. |
| 4 | `    if nombre == "XGBoost":` | Caso especial XGBoost: aprovecha validación para *early stopping* y conserva nombres de columnas del DataFrame. |
| 5 | `        modelos_adult[nombre].fit(X_train_adult, y_train_adult, eval_set=[(X_val_adult, y_val_adult)], verbose=False)` | Entrena pasando `(X_val_adult, y_val_adult)` sin imprimir 500 líneas de log (`verbose=False`). |
| 6 | `        print("XGBoost: mejor ronda", modelos_adult[nombre].best_iteration, "de 2000")` | Muestra en qué árbol exacto se detuvo el *early stopping*. |
| 7 | `    else:` | Para Regresión logística, Árbol y Random Forest... |
| 8 | `        modelos_adult[nombre].fit(X_train_adult.to_numpy(), y_train_adult)` | Entrena con matriz NumPy (evita warnings de sklearn con índices enteros en `ColumnTransformer`). |
| 9 | `    segundos = time.time() - inicio` | Guarda tiempo de entrenamiento. |
| 10 | `    probabilidades_adult[nombre] = modelos_adult[nombre].predict_proba(X_prueba_adult.to_numpy() if nombre != "XGBoost" else X_prueba_adult)` | Predice probabilidades en prueba respetando el mismo tipo (DataFrame para XGBoost, NumPy para el resto). |
| 11 | `    registrar("Tabular (Adult)", nombre, y_prueba_adult, probabilidades_adult[nombre], segundos)` | Registra accuracy, F1 macro, ROC-AUC y tiempo en `resultados`. |
| 13 | `figura, ejes = plt.subplots(1, 2, figsize=(14, 5))` | Crea 2 paneles lado a lado: izquierda ROC, derecha matriz de confusión. |
| 14 | `for nombre in probabilidades_adult:` | Superpone las 4 curvas ROC en el mismo gráfico. |
| 15 | `    RocCurveDisplay.from_predictions(y_prueba_adult, probabilidades_adult[nombre][:, 1], name=nombre, ax=ejes[0])` | Dibuja TPR vs FPR usando la probabilidad de la clase positiva `>50K` (columna 1) y añade el AUC automáticamente en la leyenda. |
| 16 | `ejes[0].plot([0, 1], [0, 1], color="black", linestyle=":")` | Dibuja la diagonal punteada del clasificador aleatorio (AUC = 0.50). |
| 17 | `ejes[0].set_title("Curvas ROC (prueba)")` | Título del panel izquierdo. |
| 18 | `ConfusionMatrixDisplay(confusion_matrix(y_prueba_adult, probabilidades_adult["XGBoost"].argmax(axis=1)),` | Construye la matriz de confusión de XGBoost en prueba. |
| 19 | `                       display_labels=["<= 50K", "> 50K"]).plot(ax=ejes[1], cmap="Blues", colorbar=False)` | La dibuja en el panel derecho. |
| 20 | `ejes[1].set_title("XGBoost — matriz de confusión")` | Título derecho. |
| 21 | `plt.tight_layout()` | Ajusta márgenes. |
| 22 | `plt.show()` | Muestra la figura. |

### Conceptos y generalidades
- **Lectura de la Curva ROC**: Cuanto más pegada esté una curva a la esquina superior izquierda `(FPR=0, TPR=1)`, mejor ordena el modelo a las personas de mayor ingreso por encima de las de menor ingreso para cualquier umbral posible.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si pasamos `eval_set=[(X_prueba_adult, y_prueba_adult)]` al `fit` de XGBoost en L5?**
   Estaríamos usando el **conjunto de prueba** para elegir el número óptimo de árboles (`early_stopping_rounds`), cometiendo [[fuga-de-informacion]] y sobreestimando el rendimiento real. Por eso separamos `X_val_adult` antes!

---

## Celda de código #40 — Interpretabilidad clásica: dibujo del Árbol, importancia por impureza (RF) y por permutación (XGBoost) (Celda 80 del notebook)

**¿Qué hace esta celda en cristiano?**
Muestra tres técnicas globales clásicas antes de pasar a SHAP: (1) dibuja entero el **árbol de decisión de profundidad 4** con sus reglas humanas, (2) calcula la **importancia por reducción de impureza (Gini)** del Random Forest agrupada por atributo original y (3) calcula la **importancia por permutación** sobre XGBoost midiendo cuánto cae el ROC-AUC al barajar cada columna en prueba.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, eje = plt.subplots(figsize=(22, 8))` | Lienzo ancho para que todas las cajas del árbol de profundidad 4 se lean nítidamente. |
| 2 | `plot_tree(modelos_adult["Árbol de decisión"], feature_names=nombres_columnas, class_names=["<=50K", ">50K"],` | Dibuja las reglas reales del árbol (ej. `estado_civil_Married-civ-spouse <= 0.5`, `ganancia_capital <= 5119`). |
| 3 | `          filled=True, rounded=True, fontsize=8, impurity=False, proportion=True, ax=eje)` | Colorea nodos según clase mayoritaria (`filled=True`), muestra proporciones en vez de conteos crudos y oculta el índice Gini técnico (`impurity=False`) para mayor legibilidad. |
| 4 | `eje.set_title("Árbol de decisión de profundidad 4")` | Título del diagrama. |
| 5 | `plt.show()` | Muestra el árbol completo. |
| 7 | `importancia_impureza = pd.Series(modelos_adult["Random Forest"].feature_importances_, index=nombres_columnas)` | Extrae la importancia por reducción media de impureza (MDI / Gini) de cada columna one-hot en el Random Forest. |
| 8 | `importancia_impureza = importancia_impureza.groupby(columna_original).sum().sort_values()` | Suma las importancias de las dummies que pertenecen al mismo atributo original (ej. todas las `ocupacion_*`) y las ordena de menor a mayor. |
| 9 | `muestra_permutacion = np.random.RandomState(SEMILLA).choice(len(X_prueba_adult), 3000, replace=False)` | Selecciona 3 000 personas de prueba para calcular importancia por permutación rápido y sin tocar entrenamiento. |
| 10 | `permutacion = permutation_importance(modelos_adult["XGBoost"], X_prueba_adult.iloc[muestra_permutacion],` | Baraja una columna a la vez en esas 3 000 filas de prueba y mide cuánto empeora XGBoost. |
| 11 | `                                     y_prueba_adult[muestra_permutacion], scoring="roc_auc", n_repeats=5,` | Usa `roc_auc` como métrica y repite el barajado 5 veces por columna para promediar el ruido aleatorio. |
| 12 | `                                     random_state=SEMILLA, n_jobs=1)` | Semilla fija y `n_jobs=1` (XGBoost ya paraleliza internamente con `n_jobs=-1`, evitar doble paralelismo previene conflictos). |
| 13 | `importancia_permutacion = pd.Series(permutacion.importances_mean, index=nombres_columnas).groupby(columna_original).sum()` | Agrupa la caída media de ROC-AUC de cada dummy de vuelta a su atributo original. |
| 15 | `figura, ejes = plt.subplots(1, 2, figsize=(14, 4.5))` | Dos paneles lado a lado para comparar ambos rankings globales. |
| 16 | `ejes[0].barh(importancia_impureza.index, importancia_impureza.values, color=COLOR_AZUL)` | Panel izquierdo: barras horizontales de importancia por impureza (RF). |
| 17 | `ejes[0].set_title("Random Forest — importancia por impureza")` | Título izquierdo. |
| 18 | `orden_permutacion = importancia_permutacion.sort_values()` | Ordena de menor a mayor la importancia por permutación. |
| 19 | `ejes[1].barh(orden_permutacion.index, orden_permutacion.values, color=COLOR_NARANJA)` | Panel derecho: barras horizontales de importancia por permutación (XGBoost). |
| 20 | `ejes[1].set_title("XGBoost — importancia por permutación (caída del ROC-AUC)")` | Título derecho. |
| 21 | `plt.tight_layout()` | Ajusta márgenes. |
| 22 | `plt.show()` | Muestra la comparativa. |

### Conceptos y generalidades
- **Importancia por impureza (MDI) vs Importancia por permutación vs SHAP**:
  - **Impureza (MDI)**: Se calcula durante el **entrenamiento** (rápida, pero sesgada a favor de variables numéricas continuas o con muchas categorías porque ofrecen más puntos de corte, e incluso puede darle importancia a una columna de ruido puro si sobreajusta).
  - **Permutación**: Se calcula en **prueba** (mide impacto real en generalización; si una variable es ruido puro, barajarla da importancia ~0), pero puede subestimar variables correlacionadas y **no da dirección ni explicación local** (no dice si subir la edad sube o baja el ingreso).
  - **SHAP** (celda siguiente): Resuelve ambas limitaciones dando atribuciones locales exactas, con signo y aditivas.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si calculamos `permutation_importance` sobre `X_train_adult` en lugar de `X_prueba_adult`?**
   Mediríamos qué columnas usó el modelo para **memorizar el entrenamiento**, no cuáles realmente ayudan a generalizar en datos nuevos. Una variable que solo causó sobreajuste parecería importantísima en `train` cuando en `test` su importancia real es 0 o negativa.
2. **¿Qué diferencia práctica hay entre la importancia por ganancia/impureza de árboles y SHAP?**
   La importancia por impureza/ganancia solo da un número positivo global sin signo (no sabes si tener más educación sube o baja la probabilidad, ni qué pasó con una persona concreta) y es inconsistente cuando un modelo cambia para depender más de una variable. SHAP da un valor **por cada persona y cada variable**, con **signo**, garantiza aditividad exacta y además al promediar `|SHAP|` produce un ranking global teóricamente consistente.


## Celda de código #41 — Cálculo exacto de valores SHAP (`TreeExplainer`), comprobación de aditividad y agrupación por atributo (Celda 82 del notebook)

**¿Qué hace esta celda en cristiano?**
Crea un `shap.TreeExplainer` sobre XGBoost, calcula los valores SHAP exactos de 3 000 personas de prueba, **verifica numéricamente la aditividad** ($\text{valor base} + \sum \text{SHAP} = \text{margen en log-odds}$ con error cercano a $10^{-6}$), reagrupa las ~100 columnas one-hot en los 12 atributos originales sumando sus valores SHAP e imprime el ranking global de `|SHAP|` medio.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `explicador_shap = shap.TreeExplainer(modelos_adult["XGBoost"])` | Crea el explicador **exacto y ultrarrápido** para ensambles de árboles (TreeSHAP). |
| 2 | `muestra_shap = np.random.RandomState(SEMILLA).choice(len(X_prueba_adult), 3000 if not MODO_PRUEBA else 500, replace=False)` | Elige 3 000 personas de prueba al azar (500 en modo prueba) de forma reproducible. |
| 3 | `X_shap = X_prueba_adult.iloc[muestra_shap].reset_index(drop=True)` | Extrae esas 3 000 filas one-hot y reinicia su índice `0..2999` para alinear limpiamente con `valores_shap`. |
| 4 | `valores_shap = explicador_shap(X_shap)` | Calcula el objeto `Explanation` de SHAP: contiene `.values` `(3000, ~100)`, `.base_values` `(3000,)` y `.data`. |
| 5 | `margen = modelos_adult["XGBoost"].predict(X_shap, output_margin=True)` | Pide a XGBoost la predicción cruda en **log-odds** (antes de la sigmoide), que es el espacio donde suma TreeSHAP. |
| 6 | `print("Comprobación (aditividad): máxima diferencia entre base + suma de SHAP y la predicción en log-odds:",` | Encabezado de la verificación matemática de la propiedad de eficiencia/aditividad de Shapley. |
| 7 | `      np.abs(valores_shap.base_values + valores_shap.values.sum(axis=1) - margen).max())` | Calcula el mayor error absoluto en las 3 000 personas: sale ~`1e-6` (solo redondeo `float32`), demostrando que SHAP es **exacto**. |
| 9 | `# SHAP agrupado por atributo original` | Comentario del paso de agregación de columnas one-hot. |
| 10 | `shap_por_atributo = pd.DataFrame(valores_shap.values, columns=nombres_columnas).T.groupby(columna_original).sum().T` | Transpone a `(columnas, personas)`, agrupa por atributo padre (`columna_original`), **suma** los SHAP de las dummies del mismo atributo (válido por aditividad) y vuelve a transponer → `(3000, 12)`. |
| 11 | `datos_por_atributo = atributos_prueba_adult.iloc[muestra_shap].reset_index(drop=True)` | Guarda los valores originales legibles (sin one-hot: `"Female"`, `"Married-civ-spouse"`, etc.) de esas mismas 3 000 personas. |
| 12 | `orden_atributos = shap_por_atributo.abs().mean().sort_values(ascending=False).index` | Ordena los 12 atributos originales de mayor a menor `|SHAP|` promedio. |
| 13 | `print("\n\|SHAP\| medio por atributo (log-odds):")` | Encabezado del ranking global SHAP. |
| 14 | `print(shap_por_atributo.abs().mean().sort_values(ascending=False).round(3).to_string())` | Imprime la tabla de importancia global en unidades de log-odds (típicamente encabezada por `estado_civil`, `edad`, `anios_educacion`, `ganancia_capital` y `ocupacion`). |

### Conceptos y generalidades
- **Log-odds (margen)**: Si la probabilidad es $p$, el log-odds es $\log\frac{p}{1-p}$. Un margen de `0` equivale a $p = 0.50$; valores positivos empujan hacia `>50K`, valores negativos hacia `<=50K`. En ese espacio los árboles de XGBoost son puramente aditivos y por eso TreeSHAP es exacto.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si usáramos `shap.KernelExplainer` en vez de `shap.TreeExplainer` (L1)?**
   `KernelExplainer` es agnóstico al modelo (estima valores de Shapley muestreando coaliciones por regresión ponderada, parecido a LIME): tardaría **horas** en lugar de segundos para 3 000 personas con ~100 columnas y además sería **aproximado y con ruido muestral**, perdiendo la exactitud al sexto decimal de `TreeExplainer`.
2. **¿Por qué en L5 comparamos con `output_margin=True` y no con `predict_proba(X_shap)[:, 1]`?**
   Porque la sigmoide $\sigma(z)$ que convierte log-odds en probabilidad no es lineal: `TreeExplainer` por defecto reparte el margen `z` (en log-odds). Comparar `base_values + sum(SHAP)` contra `predict_proba` no cuadraría porque están en escalas distintas.

---

## Celda de código #42 — Gráficos globales SHAP: *Beeswarm* y diagramas de dependencia coloreados por sexo (Celda 83 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja el icónico gráfico ***beeswarm*** ("enjambre de abejas") de SHAP con las 15 columnas más influyentes (donde cada punto es una persona, el eje X es el impacto SHAP y el color es el valor de la variable), y tres gráficos de **dependencia** (`edad`, `anios_educacion`, `horas_semana` vs su valor SHAP) coloreados por sexo para detectar relaciones no lineales e interacciones.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `plt.figure()` | Inicia una nueva figura de matplotlib para el beeswarm. |
| 2 | `shap.plots.beeswarm(valores_shap, max_display=15, show=False)` | Dibuja el resumen global SHAP de las 15 columnas top (`show=False` permite añadir título y guardarlo antes de mostrarlo). Rojo = valor alto de la variable, azul = valor bajo; derecha = empuja a `>50K`, izquierda = a `<=50K`. |
| 3 | `plt.title("SHAP — 15 columnas más influyentes (cada punto es una persona)")` | Título explicativo. |
| 4 | `plt.tight_layout()` | Ajusta márgenes. |
| 5 | `plt.savefig(os.path.join(DIR_SALIDAS, "shap_beeswarm.png"), dpi=130, bbox_inches="tight")` | Guarda la imagen en `salidas/shap_beeswarm.png`. |
| 6 | `plt.show()` | Muestra el beeswarm. |
| 8 | `figura, ejes = plt.subplots(1, 3, figsize=(17, 4.2))` | Crea 3 paneles horizontales para los diagramas de dependencia. |
| 9 | `for eje, columna in zip(ejes, ["edad", "anios_educacion", "horas_semana"]):` | Itera sobre los 3 atributos numéricos más interpretables. |
| 10 | `    puntos = eje.scatter(datos_por_atributo[columna], shap_por_atributo[columna], s=6, alpha=0.5,` | Dibuja una nube de puntos: eje X = valor real (ej. edad `17..90`), eje Y = contribución SHAP en log-odds de esa variable. |
| 11 | `                         c=(datos_por_atributo["sexo"] == "Female").astype(int), cmap="coolwarm")` | Colorea en rojo a las mujeres (`1`) y en azul a los hombres (`0`) para ver si, a igual edad/educación/horas, existen efectos de interacción por sexo. |
| 12 | `    eje.axhline(0, color="black", linewidth=0.8)` | Línea de referencia en `SHAP = 0` (encima suma hacia `>50K`, debajo resta). |
| 13 | `    eje.set_xlabel(columna)` | Etiqueta del eje horizontal. |
| 14 | `    eje.set_ylabel("SHAP de " + columna)` | Etiqueta del eje vertical. |
| 15 | `    eje.set_title("Dependencia: " + columna + " (rojo = mujer)")` | Título de cada panel. |
| 16 | `plt.tight_layout()` | Ajusta márgenes. |
| 17 | `plt.show()` | Muestra los 3 gráficos de dependencia. |

### Conceptos y generalidades
- **No linealidad e interacciones visibles**: En `edad`, el gráfico de dependencia suele mostrar una **U invertida**: ser muy joven (<28) penaliza fuertemente, entre 35–55 suma positivamente, y tras la jubilación (>65) vuelve a bajar. Además, la dispersión vertical para un mismo valor de X revela **interacciones** (por ejemplo, trabajar 45 horas suma distinto según ocupación, estado civil o sexo).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué nos dice la dispersión vertical en un punto fijo de `edad = 45` en el gráfico de dependencia?**
   Si el modelo fuera lineal (como una regresión logística), todos los puntos con `edad = 45` tendrían exactamente el **mismo** valor SHAP (formarían una curva perfecta sin grosor). Que haya una nube vertical en `edad = 45` demuestra que XGBoost capturó **interacciones** entre la edad y otras variables (como educación, estado civil o sexo).

---

## Celda de código #43 — Explicación individual en cascada (*Waterfall*) y prueba contrafactual de sexo (Celda 85 del notebook)

**¿Qué hace esta celda en cristiano?**
Busca un **caso crítico individual** (una mujer de prueba que **sí** gana `>50K`, con alta educación, pero a la que XGBoost le niega `>50K`), dibuja su gráfico **SHAP en cascada (*waterfall*)** mostrando paso a paso qué atributos le sumaron y cuáles le restaron, y hace una prueba **contrafactual**: clona exactamente a la misma persona cambiando solo `sexo` (de `Female` a `Male` y `Wife` a `Husband` si aplica) y vuelve a preguntar a XGBoost su probabilidad.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `probabilidad_shap = modelos_adult["XGBoost"].predict_proba(X_shap)[:, 1]` | Probabilidad predicha de `>50K` para las 3 000 personas de la muestra SHAP. |
| 2 | `y_shap = y_prueba_adult[muestra_shap]` | Etiquetas reales (`0` o `1`) de esas 3 000 personas. |
| 3 | `candidatos = np.where((y_shap == 1) & (probabilidad_shap < 0.5) & (datos_por_atributo["sexo"] == "Female").to_numpy())[0]` | Busca falsos negativos en mujeres: ganan `>50K` en la realidad (`y_shap == 1`), pero XGBoost las rechaza (`< 0.5`). |
| 4 | `persona = int(candidatos[np.argmax(datos_por_atributo.iloc[candidatos]["anios_educacion"].to_numpy() * 1.0 + probabilidad_shap[candidatos])])` | Elige dentro de esas candidatas una mujer con mucha educación y cerca del umbral 0.5 (caso fronterizo muy ilustrativo de "crédito injustamente negado"). |
| 5 | `print("Persona elegida (real > 50K, probabilidad predicha", round(probabilidad_shap[persona], 3), "):")` | Muestra la probabilidad original asignada por XGBoost. |
| 6 | `print(datos_por_atributo.iloc[persona].to_string())` | Imprime el perfil completo legible de esta persona (edad, educación, ocupación, relación, sexo, horas...). |
| 8 | `explicacion_persona = shap.Explanation(values=shap_por_atributo.iloc[persona][orden_atributos].to_numpy(),` | Construye un objeto `shap.Explanation` limpio ya agrupado por los 12 atributos originales... |
| 9 | `                                       base_values=float(valores_shap.base_values[persona]),` | ...con el valor base $E[f(X)]$ (en log-odds)... |
| 10 | `                                       data=datos_por_atributo.iloc[persona][orden_atributos].to_numpy(),` | ...los valores reales humanos (para mostrarlos a la izquierda de cada barra)... |
| 11 | `                                       feature_names=list(orden_atributos))` | ...y los nombres de los 12 atributos. |
| 12 | `plt.figure()` | Inicia figura para la cascada. |
| 13 | `shap.plots.waterfall(explicacion_persona, max_display=12, show=False)` | Dibuja el diagrama de cascada: parte de $E[f(X)]$ abajo y va sumando flechas rojas (hacia `>50K`) y azules (hacia `<=50K`) hasta llegar al margen final $f(x)$ arriba. |
| 14 | `plt.title("SHAP — por qué el modelo no le da > 50K (log-odds)")` | Título explicativo. |
| 15 | `plt.tight_layout()` | Ajusta márgenes. |
| 16 | `plt.savefig(os.path.join(DIR_SALIDAS, "shap_cascada.png"), dpi=130, bbox_inches="tight")` | Guarda la cascada en `salidas/shap_cascada.png`. |
| 17 | `plt.show()` | Muestra la cascada. |
| 19 | `# contrafactual: la misma persona con otro sexo (y el rol en el hogar coherente)` | Comentario de la intervención contrafactual coherente. |
| 20 | `persona_cambiada = datos_por_atributo.iloc[[persona]].copy()` | Clona en un DataFrame de 1 fila el perfil de esa persona. |
| 21 | `persona_cambiada["sexo"] = "Male"` | Intervención contrafactual: cambia únicamente su sexo a `"Male"`. |
| 22 | `if persona_cambiada["relacion"].iloc[0] == "Wife":` | Mantiene la coherencia lógica del censo: un hombre no puede aparecer como `"Wife"` (combinación casi inexistente en 1994)... |
| 23 | `    persona_cambiada["relacion"] = "Husband"` | ...así que si era `"Wife"` la actualiza coherentemente a `"Husband"`. |
| 24 | `probabilidad_cambiada = modelos_adult["XGBoost"].predict_proba(` | Pasa el clon contrafactual por el mismo `transformador_arboles` y por XGBoost... |
| 25 | `    pd.DataFrame(transformador_arboles.transform(persona_cambiada), columns=nombres_columnas))[0, 1]` | ...y extrae la nueva probabilidad de `>50K`. |
| 26 | `print("Probabilidad de > 50K -> tal cual:", round(probabilidad_shap[persona], 3), "\| misma persona como hombre:",` | Imprime la probabilidad original vs la contrafactual. |
| 27 | `      round(probabilidad_cambiada, 3))` | Muestra si el cambio de sexo (a igualdad de edad, estudios, ocupación y horas) sube o incluso voltea la decisión. |

### Conceptos y generalidades
- **Explicación contrafactual**: Es la explicación más cercana a cómo razonan los humanos y las leyes (como el derecho a explicación del GDPR): *"¿qué tendría que cambiar mínimamente en esta persona para que el modelo cambie su decisión?"*.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué en L22–L23 cambiamos `"Wife"` a `"Husband"` al cambiar `"Female"` a `"Male"`?**
   Porque si dejaras `sexo = "Male"` junto con `relacion = "Wife"`, crearías una combinación casi inexistente en los datos de entrenamiento (fuera de distribución), donde el modelo seguiría recibiendo la pista fuerte de `relacion_Wife` en vez de evaluar un contrafactual realista.

---

## Celda de código #44 — LIME tabular sobre la misma persona y comparación directa con SHAP (Celda 86 del notebook)

**¿Qué hace esta celda en cristiano?**
Configura `LimeTabularExplainer` sobre los datos de entrenamiento one-hot, explica con 5 000 perturbaciones a la **misma persona** de la celda anterior, e imprime las 10 condiciones más influyentes según LIME justo encima de las 10 columnas one-hot con mayor `|SHAP|` para comparar si ambos métodos coinciden.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `indices_categoricas = list(range(len(NUMERICAS_ADULT), len(nombres_columnas)))` | Lista con los índices de todas las columnas one-hot (`5..99`) para avisar a LIME que son binarias categóricas y no continuas. |
| 2 | `explicador_lime_tabla = LimeTabularExplainer(X_train_adult.to_numpy(), feature_names=nombres_columnas,` | Crea el explicador LIME tabular pasándole la distribución de entrenamiento (de aquí saca medias, desviaciones, cuartiles y frecuencias para generar clones sintéticos). |
| 3 | `                                             class_names=["<=50K", ">50K"], categorical_features=indices_categoricas,` | Indica nombres de clases y qué columnas son categóricas (para muestrear `0`/`1` en vez de ruido gaussiano continuo). |
| 4 | `                                             discretize_continuous=True, random_state=SEMILLA)` | Parte las variables numéricas en cuartiles legibles (ej. `anios_educacion > 12.00`) y fija la semilla para reproducibilidad. |
| 7 | `def probabilidades_xgb(matriz):` | Envoltorio porque LIME pasa matrices NumPy puras, pero nuestro XGBoost se entrenó con DataFrame con nombres de columnas. |
| 8 | `    return modelos_adult["XGBoost"].predict_proba(pd.DataFrame(matriz, columns=nombres_columnas))` | Reenvuelve la matriz en un DataFrame con `nombres_columnas` y devuelve las probabilidades `(N, 2)`. |
| 11 | `explicacion_lime = explicador_lime_tabla.explain_instance(X_shap.iloc[persona].to_numpy(), probabilidades_xgb,` | Genera 5 000 personas sintéticas parecidas a `persona`, las evalúa con XGBoost y ajusta un modelo lineal local ponderado por distancia. |
| 12 | `                                                          num_features=10, num_samples=5000)` | Pide las 10 condiciones más fuertes. |
| 13 | `print("LIME — 10 condiciones con más peso hacia '> 50K' (positivo) o '<= 50K' (negativo):")` | Encabezado de la salida de LIME. |
| 14 | `for condicion, peso in explicacion_lime.as_list():` | Recorre los 10 pares `(regla_legible, peso_lineal)` devueltos por LIME. |
| 15 | `    print("  ", condicion.ljust(45), round(peso, 3))` | Imprime cada regla alineada junto a su peso con signo. |
| 16 | `print("\nSHAP — las mismas columnas one-hot para esta persona:")` | Encabezado para contrastar directamente con SHAP sin agrupar. |
| 17 | `shap_persona = pd.Series(valores_shap.values[persona], index=nombres_columnas)` | Serie con los valores SHAP de las ~100 columnas one-hot para esa persona. |
| 18 | `print(shap_persona[shap_persona.abs().sort_values(ascending=False).index[:10]].round(3).to_string())` | Imprime las 10 columnas one-hot con mayor magnitud `|SHAP|` (conservando su signo). |

### Conceptos y generalidades
- **LIME vs SHAP en tabular**: LIME produce reglas discretizadas muy intuitivas (`37.00 < edad <= 48.00`), pero depende de la semilla, del ancho del kernel y del muestreo aleatorio (si perturbas columnas independientemente, puedes crear combinaciones imposibles como `edad = 18` y `ocupacion = ejecutivo`). `TreeSHAP` es determinista, exacto y respeta la estructura real de los árboles.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ejecutamos LIME dos veces cambiando `random_state` (o sin fijarlo) y bajando `num_samples` a 200?**
   Los pesos y hasta el orden del top 10 de LIME **cambiarían entre ejecuciones** (problema clásico de **inestabilidad de LIME**), mientras que `TreeSHAP` devuelve exactamente el mismo número hasta el último decimal siempre.
2. **¿Qué pasa si olvidamos pasar `categorical_features=indices_categoricas` (L3)?**
   LIME trataría las columnas one-hot (`0` y `1`) como variables continuas y generaría perturbaciones con valores sin sentido como `sexo_Female = 0.73` o `-0.41`, produciendo reglas confusas y menos fieles.

---

## Celda de código #45 — Auditoría de equidad por sexo, XGBoost "ciego" (sin sexo ni raza) y detección de variables proxy con SHAP (Celda 88 del notebook)

**¿Qué hace esta celda en cristiano?**
Mide las métricas de **equidad** por sexo (`tasa real`, `tasa de selección`, `TPR`, `FPR`, `precisión`, `accuracy`) de XGBoost, entrena un segundo **XGBoost "ciego"** eliminando por completo todas las columnas `sexo_*` y `raza_*`, comprueba que **el sesgo casi no desaparece**, usa SHAP sobre ambos modelos para demostrar **exactamente por qué variables proxy (`relacion`, `estado_civil`, `ocupacion`, `horas_semana`) se sigue colando el sexo**, y dibuja la comparativa en barras.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def metricas_por_grupo(y_real, probabilidad, grupos):` | Calcula una tabla completa de desempeño y equidad desagregada por grupo demográfico (`Male` vs `Female`). |
| 2 | `    filas = []` | Lista de filas (una por grupo). |
| 3 | `    for grupo in sorted(set(grupos)):` | Recorre cada grupo en orden alfabético (`Female`, `Male`). |
| 4 | `        del_grupo = grupos == grupo` | Máscara booleana de las personas pertenecientes a ese grupo. |
| 5 | `        prediccion = (probabilidad[del_grupo] >= 0.5).astype(int)` | Decisiones binarias del modelo con umbral estándar `0.5`. |
| 6 | `        real = y_real[del_grupo]` | Etiquetas verdaderas de ese grupo. |
| 7 | `        filas.append({"grupo": grupo, "personas": int(del_grupo.sum()), "tasa real": real.mean(),` | Guarda tamaño del grupo y proporción real con `>50K`. |
| 8 | `                      "tasa de selección": prediccion.mean(), "TPR": recall_score(real, prediccion),` | **Tasa de selección** (mide *paridad demográfica*) y **TPR** (mide *igualdad de oportunidades*). |
| 9 | `                      "FPR": ((prediccion == 1) & (real == 0)).sum() / max(1, (real == 0).sum()),` | **FPR** (tasa de falsos positivos: a cuántos que NO ganan `>50K` se lo otorga por error). |
| 10 | `                      "precisión": precision_score(real, prediccion, zero_division=0),` | Precisión dentro de ese grupo. |
| 11 | `                      "accuracy": accuracy_score(real, prediccion)})` | Exactitud dentro de ese grupo. |
| 12 | `    return pd.DataFrame(filas).set_index("grupo")` | Devuelve la tabla de equidad indexada por grupo. |
| 15 | `sexo_prueba = atributos_prueba_adult["sexo"].to_numpy()` | Extrae el atributo protegido `sexo` de las 16 281 personas de prueba. |
| 16 | `equidad_xgb = metricas_por_grupo(y_prueba_adult, probabilidades_adult["XGBoost"][:, 1], sexo_prueba)` | Evalúa las métricas por sexo del XGBoost completo. |
| 17 | `print("XGBoost con todas las columnas:")` | Encabezado. |
| 18 | `print(equidad_xgb.round(3).to_string())` | Muestra las brechas de tasa de selección, TPR y FPR entre hombres y mujeres. |
| 20 | `columnas_ciegas = [c for c in nombres_columnas if not (c.startswith("sexo_") or c.startswith("raza_"))]` | Elimina **todas** las columnas one-hot de `sexo` y `raza` para probar la estrategia ingenua de "ceguera al atributo" (*fairness through unawareness*). |
| 21 | `modelo_ciego = XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,` | Crea un segundo XGBoost con exactamente los mismos hiperparámetros... |
| 22 | `                             early_stopping_rounds=50, eval_metric="logloss", n_jobs=-1, random_state=SEMILLA)` | ...para que la única diferencia sea la eliminación de `sexo` y `raza`. |
| 23 | `modelo_ciego.fit(X_train_adult[columnas_ciegas], y_train_adult, eval_set=[(X_val_adult[columnas_ciegas], y_val_adult)], verbose=False)` | Entrena el modelo "ciego" sin `sexo` ni `raza`. |
| 24 | `probabilidad_ciego = modelo_ciego.predict_proba(X_prueba_adult[columnas_ciegas])[:, 1]` | Predice probabilidades en prueba con el modelo ciego. |
| 25 | `equidad_ciego = metricas_por_grupo(y_prueba_adult, probabilidad_ciego, sexo_prueba)` | Mide la equidad del modelo ciego desagregada por el sexo real de las personas. |
| 26 | `print("\nXGBoost 'ciego' (sin sexo ni raza) -> ROC-AUC:", round(roc_auc_score(y_prueba_adult, probabilidad_ciego), 4))` | Comprueba que el ROC-AUC apenas cambia (a veces ni en el tercer decimal!). |
| 27 | `print(equidad_ciego.round(3).to_string())` | **Hallazgo central**: ¡la tasa de selección, el TPR y el FPR por sexo quedan casi idénticos al modelo original! |
| 29 | `# ¿por dónde se cuela el sexo? SHAP del modelo ciego, por sexo` | Comentario de la autopsia con SHAP para descubrir a los "chivatos" (proxies). |
| 30 | `valores_shap_ciego = shap.TreeExplainer(modelo_ciego)(X_shap[columnas_ciegas])` | Calcula TreeSHAP exacto sobre el modelo ciego. |
| 31 | `columna_original_ciega = np.array([columna_original[nombres_columnas.index(c)] for c in columnas_ciegas])` | Mapeo de las columnas restantes a sus atributos originales (10 atributos, sin sexo ni raza). |
| 32 | `shap_ciego_atributo = pd.DataFrame(valores_shap_ciego.values, columns=columnas_ciegas).T.groupby(columna_original_ciega).sum().T` | Agrupa los valores SHAP del modelo ciego por atributo original. |
| 33 | `es_mujer = (datos_por_atributo["sexo"] == "Female").to_numpy()` | Máscara booleana de mujeres en la muestra SHAP. |
| 34 | `comparacion_sexo = pd.DataFrame({` | Construye una tabla comparativa del SHAP promedio recibido por hombres vs mujeres en ambos modelos: |
| 35 | `    "SHAP medio hombres (con sexo)": shap_por_atributo[~es_mujer].mean(),` | Cuánto suma en promedio cada atributo a los hombres en el modelo original. |
| 36 | `    "SHAP medio mujeres (con sexo)": shap_por_atributo[es_mujer].mean(),` | Cuánto suma en promedio cada atributo a las mujeres en el modelo original. |
| 37 | `    "SHAP medio hombres (ciego)": shap_ciego_atributo[~es_mujer].mean(),` | Lo mismo en el modelo ciego. |
| 38 | `    "SHAP medio mujeres (ciego)": shap_ciego_atributo[es_mujer].mean()})` | Lo mismo para mujeres en el modelo ciego. |
| 39 | `comparacion_sexo["brecha (con sexo)"] = comparacion_sexo.iloc[:, 0] - comparacion_sexo.iloc[:, 1]` | Brecha (hombres − mujeres) del aporte de cada atributo en el modelo original. |
| 40 | `comparacion_sexo["brecha (ciego)"] = comparacion_sexo.iloc[:, 2] - comparacion_sexo.iloc[:, 3]` | Brecha en el modelo ciego: verás cómo sube la brecha absorbida por `relacion` (`Husband`/`Wife`), `estado_civil`, `ocupacion` y `horas_semana`! |
| 41 | `print("\nSHAP medio por atributo según el sexo de la persona (log-odds; brecha = hombres - mujeres):")` | Encabezado de la tabla forense de proxies. |
| 42 | `print(comparacion_sexo.sort_values("brecha (con sexo)", ascending=False).round(3).to_string())` | Imprime la tabla ordenada de mayor a menor brecha. |
| 44 | `figura, ejes = plt.subplots(1, 2, figsize=(14, 4.2))` | Dos gráficos de barras lado a lado (izquierda XGBoost normal, derecha XGBoost ciego). |
| 45 | `metricas_mostrar = ["tasa real", "tasa de selección", "TPR", "FPR"]` | Las 4 métricas clave de equidad a visualizar. |
| 46 | `posiciones = np.arange(len(metricas_mostrar))` | Coordenadas X `0..3`. |
| 47 | `for desplazamiento, (tabla, titulo) in zip([0, 1], [(equidad_xgb, "XGBoost"), (equidad_ciego, "XGBoost sin sexo ni raza")]):` | Recorre ambos paneles. |
| 48 | `    ejes[desplazamiento].bar(posiciones - 0.2, tabla.loc["Male", metricas_mostrar], width=0.4, color=COLOR_AZUL, label="Hombres")` | Barras azules de hombres. |
| 49 | `    ejes[desplazamiento].bar(posiciones + 0.2, tabla.loc["Female", metricas_mostrar], width=0.4, color=COLOR_NARANJA, label="Mujeres")` | Barras naranjas de mujeres. |
| 50 | `    ejes[desplazamiento].set_xticks(posiciones)` | Pone las 4 marcas en X. |
| 51 | `    ejes[desplazamiento].set_xticklabels(metricas_mostrar)` | Etiqueta las 4 métricas. |
| 52 | `    ejes[desplazamiento].set_title(titulo)` | Título del panel. |
| 53 | `    ejes[desplazamiento].legend()` | Leyenda Hombres/Mujeres. |
| 54 | `plt.tight_layout()` | Ajusta márgenes. |
| 55 | `plt.savefig(os.path.join(DIR_SALIDAS, "adult_sesgo_sexo.png"), dpi=130, bbox_inches="tight")` | Guarda la gráfica en `salidas/adult_sesgo_sexo.png`. |
| 56 | `plt.show()` | Muestra las dos gráficas casi gemelas. |

### Conceptos y generalidades
- **Falacia de la "ceguera al atributo" (*Fairness through unawareness*)**: Es una de las lecciones más importantes de toda la asignatura. Quitar `sexo` y `raza` **NO elimina el sesgo**, y a veces incluso empeora la auditoría porque oculta el problema debajo de **variables proxy** (`relacion`, `estado_civil`, `ocupacion`, `horas_semana`, código postal en otros datasets). Para mitigar sesgos de verdad hacen falta intervenciones de equidad explícitas (reponderación, restricciones durante el entrenamiento o ajuste de umbrales por grupo) y auditorías continuas con SHAP.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si simplemente borramos `sexo` y `raza` de los datos para "hacer el modelo justo"? ¿Desaparece el sesgo?**
   **NO.** Como demuestra esta celda, tanto el ROC-AUC como la brecha de `tasa de selección`, `TPR` y `FPR` entre hombres y mujeres permanecen prácticamente iguales. La tabla SHAP demuestra que el peso que antes tenía `sexo` se redistribuye hacia sus **variables proxy** (sobre todo `relacion` —donde `Husband`/`Wife` delatan el sexo al 99.9 %—, `estado_civil`, `horas_semana` y `ocupacion`).
2. **¿Qué diferencia hay entre *paridad demográfica* e *igualdad de oportunidades* en esta tabla?**
   - **Paridad demográfica** exige la misma `tasa de selección` en hombres y mujeres (que a igual % de hombres y mujeres se les prediga `>50K`).
   - **Igualdad de oportunidades** exige el mismo `TPR` (de las personas que **realmente** ganan `>50K`, que el modelo se lo reconozca al mismo % de mujeres que de hombres). Cuando las tasas reales difieren mucho (30 % vs 11 %), es matemáticamente imposible satisfacer a la vez todas las definiciones de equidad (Teorema de Imposibilidad de Kleinberg / Chouldechova).

---

## Celda de código #46 — Prueba de borrado (fidelidad) en Adult: SHAP vs LIME (Celda 90 del notebook)

**¿Qué hace esta celda en cristiano?**
Compara la fidelidad de **SHAP** frente a **LIME** en 300 personas de prueba: reemplaza los **3 atributos originales** más importantes de cada persona por su valor "típico" (mediana de entrenamiento en numéricas, moda de entrenamiento en categóricas) y mide cuánto cae la probabilidad de la clase predicha frente a reemplazar 3 atributos al azar.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `valores_tipicos = {}` | Diccionario que guardará el valor "neutro / típico" de cada uno de los 12 atributos originales. |
| 2 | `for columna in NUMERICAS_ADULT:` | Para cada atributo numérico... |
| 3 | `    valores_tipicos[columna] = atributos_train_adult[columna].median()` | ...toma la **mediana** de entrenamiento (robusta frente a [[outliers]] como `ganancia_capital = 99999`). |
| 4 | `for columna in CATEGORICAS_ADULT:` | Para cada atributo categórico... |
| 5 | `    valores_tipicos[columna] = atributos_train_adult[columna].mode()[0]` | ...toma la **moda** (categoría más frecuente) de entrenamiento. |
| 6 | `atributos_lista = NUMERICAS_ADULT + CATEGORICAS_ADULT` | Lista fija con el orden de los 12 atributos originales. |
| 7 | `CANTIDAD_FIDELIDAD_TABLA = 50 if MODO_PRUEBA else 300` | 50 personas en modo prueba, 300 en ejecución real. |
| 8 | `personas_fidelidad = np.arange(CANTIDAD_FIDELIDAD_TABLA)` | Toma las primeras 300 personas de `X_shap` (que ya venían barajadas aleatoriamente). |
| 9 | `tabla_personas = datos_por_atributo.iloc[personas_fidelidad].reset_index(drop=True)` | DataFrame con los 12 atributos originales de esas 300 personas. |
| 10 | `clase_personas = (probabilidad_shap[personas_fidelidad] >= 0.5).astype(int)` | Clase predicha (`0` o `1`) por XGBoost para cada persona. |
| 11 | `signo = np.where(clase_personas == 1, 1.0, -1.0)` | **Truco vital de signo**: SHAP y LIME dan valores positivos para `>50K` (clase 1). Si el modelo predijo `<=50K` (clase 0), lo que empuja *a favor* de la clase predicha tiene valor **negativo**, así que multiplicamos por `-1.0` para que "más grande = empuja más hacia la clase predicha"! |
| 13 | `importancia_shap_tabla = shap_por_atributo.iloc[personas_fidelidad][atributos_lista].to_numpy() * signo[:, None]` | Matriz `(300, 12)` de importancias SHAP orientadas hacia la clase predicha de cada persona. |
| 14 | `importancia_lime_tabla = np.zeros((len(personas_fidelidad), len(atributos_lista)))` | Matriz `(300, 12)` inicializada a ceros para llenar con LIME agrupado por atributo original. |
| 15 | `inicio = time.time()` | Cronometra cuánto tarda LIME en 300 personas. |
| 16 | `for fila in range(len(personas_fidelidad)):` | Recorre las 300 personas una por una. |
| 17 | `    explicacion = explicador_lime_tabla.explain_instance(X_shap.iloc[personas_fidelidad[fila]].to_numpy(), probabilidades_xgb,` | Calcula LIME para esa persona pidiendo todas las columnas one-hot... |
| 18 | `                                                         num_features=len(nombres_columnas), num_samples=1000)` | ...con 1 000 muestras locales. |
| 19 | `    for columna, peso in explicacion.as_map()[1]:` | Recorre los `(índice_columna_onehot, peso_hacia_clase_1)` de LIME. |
| 20 | `        posicion = atributos_lista.index(columna_original[columna])` | Encuentra a cuál de los 12 atributos originales pertenece esa columna one-hot. |
| 21 | `        importancia_lime_tabla[fila, posicion] += peso * signo[fila]` | Suma el peso orientado hacia la clase predicha en su atributo padre. |
| 22 | `print("LIME en", len(personas_fidelidad), "personas:", round(time.time() - inicio), "s")` | Imprime cuánto tardó LIME (contraste con TreeSHAP, que hizo 3 000 personas en ~1 segundo!). |
| 25 | `def borrar_atributos(tabla, mascara):` | Función de borrado tabular para `prueba_de_borrado`. |
| 26 | `    salida = tabla.copy()` | Copia el DataFrame de 300 personas. |
| 27 | `    for posicion, columna in enumerate(atributos_lista):` | Recorre cada uno de los 12 atributos. |
| 28 | `        salida.loc[mascara[:, posicion], columna] = valores_tipicos[columna]` | En todas las personas donde esa columna esté marcada `True`, reemplaza su valor por la mediana/moda típica. |
| 29 | `    return salida` | Devuelve la tabla con los 3 atributos "borrados". |
| 32 | `def probabilidades_xgb_tabla(tabla):` | Callback que recibe la tabla legible de 12 atributos, le aplica el one-hot y devuelve probabilidades de XGBoost. |
| 33 | `    return modelos_adult["XGBoost"].predict_proba(pd.DataFrame(transformador_arboles.transform(tabla), columns=nombres_columnas))` | Transforma y predice de golpe. |
| 36 | `for nombre_metodo, importancia in [("SHAP", importancia_shap_tabla), ("LIME", importancia_lime_tabla)]:` | Evalúa SHAP y LIME bajo exactamente las mismas condiciones. |
| 37 | `    r = prueba_de_borrado(probabilidades_xgb_tabla, tabla_personas, clase_personas, importancia, borrar_atributos, 3 / 12)` | Borra exactamente `3 / 12` = 3 de los 12 atributos por persona y compara contra 3 atributos al azar. |
| 38 | `    fidelidad.append({"dominio": "Tabular (Adult)", "modelo": "XGBoost", "metodo": nombre_metodo,` | Registra la fila en `fidelidad` para la Parte E. |
| 39 | `                      "fraccion_borrada": "3 atributos", **r})` | Guarda los resultados numéricos. |
| 40 | `    print(nombre_metodo, "-> caída al reemplazar los 3 atributos más importantes:", round(r["caida_explicacion"], 3),` | Imprime la caída guiada por la explicación... |
| 41 | `          "\| 3 al azar:", round(r["caida_azar"], 3))` | ...y la caída de referencia al azar. |

### Conceptos y generalidades
- **Borrado realista en datos tabulares**: No puedes poner `edad = 0` o `anios_educacion = 0` para "borrar" una columna porque un bebé de 0 años trabajando 0 horas es un dato absurdo fuera de distribución. Reemplazar por la **mediana/moda de entrenamiento** simula "no conocer ese dato de la persona".

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos multiplicar por `signo[:, None]` en la línea 13 y `signo[fila]` en la línea 21?**
   Como ~76 % de las personas tienen predicción `<=50K` (clase 0), sin el cambio de signo estarías borrando para ese 76 % los atributos que empujaban hacia `>50K` (en contra de su clase predicha `0`), haciendo que la probabilidad de `<=50K` **subiera** en vez de caer — y SHAP parecería ¡peor que el azar por culpa de un bug de signo!

---

# Parte E — Análisis de resultados: los cuatro dominios juntos

## Celda de código #47 — Tabla y gráfico comparativo del desempeño de todos los modelos en los 4 dominios (Celda 93 del notebook)

**¿Qué hace esta celda en cristiano?**
Reúne en un solo DataFrame todos los modelos evaluados a lo largo del notebook (Visión, Series, Texto y Tabular), exporta `salidas/resultados_prueba.csv`, imprime la tabla completa y dibuja 4 gráficos de barras agrupadas lado a lado comparando **Accuracy**, **F1 macro** y **ROC-AUC** en cada dominio.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `tabla_resultados = pd.DataFrame(resultados)` | Convierte la lista global `resultados` (alimentada por todas las llamadas a `registrar(...)`) en un DataFrame. |
| 2 | `tabla_resultados.to_csv(os.path.join(DIR_SALIDAS, "resultados_prueba.csv"), index=False)` | Exporta la tabla resumen a CSV en `salidas/`. |
| 3 | `print(tabla_resultados.round(4).to_string(index=False))` | Imprime la tabla completa con 4 decimales y sin índice numérico extra. |
| 5 | `figura, ejes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)` | Crea 4 paneles horizontales (uno por dominio) compartiendo el mismo eje Y (`0` a `1.05`). |
| 6 | `for eje, dominio in zip(ejes, tabla_resultados["dominio"].unique()):` | Empareja cada panel con cada dominio único en orden de aparición. |
| 7 | `    del_dominio = tabla_resultados[tabla_resultados["dominio"] == dominio]` | Filtra solo los modelos de ese dominio. |
| 8 | `    posiciones = np.arange(len(del_dominio))` | Coordenadas X `0..M-1` para los modelos de ese panel. |
| 9 | `    eje.bar(posiciones - 0.27, del_dominio["accuracy"], width=0.27, color=COLOR_AZUL, label="Accuracy")` | Barra izquierda (azul): Accuracy. |
| 10 | `    eje.bar(posiciones, del_dominio["f1_macro"], width=0.27, color=COLOR_NARANJA, label="F1 macro")` | Barra central (naranja): F1 macro (resalta enseguida el desbalance en ECG y Adult!). |
| 11 | `    eje.bar(posiciones + 0.27, del_dominio["roc_auc"], width=0.27, color=COLOR_VERDE, label="ROC-AUC")` | Barra derecha (verde): ROC-AUC. |
| 12 | `    eje.set_xticks(posiciones)` | Fija marcas en X. |
| 13 | `    eje.set_xticklabels(del_dominio["modelo"], rotation=25, ha="right", fontsize=8)` | Pone los nombres de los modelos rotados 25° para que no se solapen. |
| 14 | `    eje.set_title(dominio)` | Título del dominio. |
| 15 | `    eje.set_ylim(0, 1.05)` | Rango vertical ligeramente por encima de 1.0 para que las barras altas no toquen el techo. |
| 16 | `ejes[0].legend(fontsize=8)` | Leyenda única en el primer panel. |
| 17 | `plt.tight_layout()` | Ajusta márgenes. |
| 18 | `plt.savefig(os.path.join(DIR_SALIDAS, "comparacion_modelos.png"), dpi=130, bbox_inches="tight")` | Guarda la figura en `salidas/comparacion_modelos.png`. |
| 19 | `plt.show()` | Muestra la figura. |

### Conceptos y generalidades
- **Visión panorámica de los 4 dominios**: Muestra en un solo vistazo cómo elegir la arquitectura adecuada a la estructura del dato (CNN en imágenes, BiLSTM en series, BERT en texto, XGBoost en tablas) mejora consistentemente las tres métricas frente a las líneas base, y a la vez hace visible el desbalance (donde `accuracy` y `ROC-AUC` superan 0.90 pero `F1 macro` baja en ECG y Adult).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en el panel de ECG o Adult ves `ROC-AUC = 0.95` pero `F1 macro = 0.72`?**
   Significa que el modelo **ordena muy bien** las probabilidades (separa bien las clases en el ranking), pero debido al [[desbalance-de-clases]] y al umbral fijo `argmax` / `0.5`, sigue fallando en algunas clases minoritarias (`UB`, `PVC` o `>50K`). Ajustar umbrales o los pesos de clase podría subir F1 sin siquiera cambiar de modelo.

---

## Celda de código #48 — Tabla y gráfico final de fidelidad de todas las explicaciones (Prueba de borrado común) (Celda 95 del notebook)

**¿Qué hace esta celda en cristiano?**
Consolida todas las pruebas de borrado de los 4 dominios en una sola tabla, calcula el cociente **`veces_mejor_que_azar`** (`caida_explicacion / caida_azar`), guarda `salidas/fidelidad_explicaciones.csv` y dibuja un gráfico de barras comparando directamente cuánto cae la probabilidad al borrar lo que marca cada método de XAI (azul) frente a borrar al azar (gris).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `tabla_fidelidad = pd.DataFrame(fidelidad)` | Convierte la lista global `fidelidad` de los 4 dominios en un DataFrame. |
| 2 | `tabla_fidelidad["veces_mejor_que_azar"] = tabla_fidelidad["caida_explicacion"] / tabla_fidelidad["caida_azar"].clip(lower=1e-3)` | Calcula el ratio de eficiencia explicativa: cuántas veces más cae la probabilidad siguiendo la explicación que eligiendo al azar (`.clip(lower=1e-3)` evita divisiones explosivas si la caída al azar fuese casi 0). |
| 3 | `tabla_fidelidad.to_csv(os.path.join(DIR_SALIDAS, "fidelidad_explicaciones.csv"), index=False)` | Exporta la tabla de fidelidad a CSV en `salidas/`. |
| 4 | `print(tabla_fidelidad.round(3).to_string(index=False))` | Imprime la tabla completa redondeada a 3 decimales. |
| 6 | `# una barra por método (en visión y ECG se usa el borrado del 20 %)` | Comentario del filtro para que cada método aparezca una sola vez en la gráfica resumen. |
| 7 | `mostrar_fidelidad = tabla_fidelidad[tabla_fidelidad["fraccion_borrada"].astype(str).isin(["0.2", "3 palabras", "3 atributos"])]` | Filtra el borrado al 20 % para CIFAR-10 y ECG5000, "3 palabras" para PubMed y "3 atributos" para Adult. |
| 8 | `figura, eje = plt.subplots(figsize=(13, 4))` | Crea una figura ancha para los ~9 métodos de los 4 dominios. |
| 9 | `etiquetas = []` | Lista que acumulará las etiquetas de dos líneas `"Dominio\nMétodo"` para el eje X. |
| 10 | `for posicion, (_, fila) in enumerate(mostrar_fidelidad.iterrows()):` | Recorre cada fila filtrada con su posición `0, 1, 2...`. |
| 11 | `    eje.bar(posicion - 0.2, fila["caida_explicacion"], width=0.4, color=COLOR_AZUL, label="Borrando lo que marca el método" if posicion == 0 else None)` | Barra azul: caída guiada por la explicación (añade `label` solo en `posicion == 0` para no duplicar la leyenda 9 veces). |
| 12 | `    eje.bar(posicion + 0.2, fila["caida_azar"], width=0.4, color=COLOR_GRIS, label="Borrando al azar" if posicion == 0 else None)` | Barra gris: caída de control borrando al azar. |
| 13 | `    etiquetas.append(fila["dominio"].split(" (")[1].rstrip(")") + "\n" + fila["metodo"])` | Extrae el nombre corto del dataset dentro de paréntesis (ej. `"CIFAR-10"`, `"ECG5000"`, `"PubMed RCT"`, `"Adult"`) y le agrega el nombre del método debajo. |
| 14 | `eje.set_xticks(range(len(etiquetas)))` | Marca las posiciones en X. |
| 15 | `eje.set_xticklabels(etiquetas, fontsize=8)` | Coloca las etiquetas de dos líneas. |
| 16 | `eje.set_ylabel("Caída de la probabilidad")` | Etiqueta vertical. |
| 17 | `eje.set_title("Prueba de borrado: ¿la explicación señala lo que el modelo realmente usa?")` | Título principal de la evaluación de fidelidad. |
| 18 | `eje.legend()` | Muestra la leyenda azul vs gris. |
| 19 | `plt.tight_layout()` | Ajusta márgenes. |
| 20 | `plt.savefig(os.path.join(DIR_SALIDAS, "fidelidad_explicaciones.png"), dpi=130, bbox_inches="tight")` | Guarda el gráfico final en `salidas/fidelidad_explicaciones.png`. |
| 21 | `plt.show()` | Muestra el gráfico final. |

### Conceptos y generalidades
- **Cierre metodológico de la Práctica 7**: No basta con generar mapas bonitos; esta celda demuestra con un protocolo cuantitativo común qué explicaciones realmente reflejan el mecanismo interno del modelo (**SHAP, LIME, Oclusión, Gradientes Integrados, Grad-CAM/Gradientes**) y cuáles son mucho más débiles o engañosas como explicación causal (**Atención cruda en BiLSTM y BERT**).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué significa si la barra azul ("borrando lo que marca el método") queda igual o más baja que la barra gris ("borrando al azar"), es decir `veces_mejor_que_azar <= 1.0`?**
   Significa que **la explicación NO es fiel al modelo — es puro humo / placebo**. Aunque el mapa de calor parezca convincente al ojo humano, quitar los elementos que esa explicación señaló afecta al modelo igual (o menos) que tapar cosas a ciegas, así que NO podemos confiar en ella para auditar decisiones críticas.

---

# Cheat-sheet de defensa oral ("¿Qué pasaría si...?")

## Tabla resumen de los 4 dominios y sus técnicas de XAI

| Dominio | Dataset | Modelo principal | Técnicas XAI usadas | Tipo de XAI | Hallazgo clave para mencionar en el oral |
|---|---|---|---|---|---|
| **Visión** | CIFAR-10 (32×32 RGB, 10 clases) | CNN (3 bloques conv + BatchNorm + GAP) vs MLP | **Grad-CAM**, Mapa de gradientes, Prueba "tapar centro vs borde", Prueba de borrado | Post-hoc, local, específica (Grad-CAM) / gradiente | Grad-CAM localiza semántica en `bloque3` (8×8); tapar el centro demuestra cuánto contexto de fondo (cielo/agua) aprovechan clases como barco y avión. |
| **Series temporales** | ECG5000 (5 000 latidos × 140 muestras, 5 clases muy desbalanceadas) | BiLSTM + atención (con `pesos_clase` y `clip_grad_norm`) vs RF y Reg. Log. | **Gradientes Integrados** (completitud), **Oclusión**, **Atención**, Importancia RF, Auditoría de falsos normales, Borrado | Post-hoc, local + global, gradiente + agnóstica + atención | `cudnn.flags(enabled=False)` es obligatorio para IG en GPU en `eval()`; IG cumple completitud exacta; la atención temporal de la BiLSTM no siempre coincide con IG/Oclusión porque el estado oculto arrastra memoria. |
| **Texto biomédico** | PubMed 20k RCT (5 secciones, dividido por resumen) | BERT mini (`attn_implementation="eager"`) vs TF-IDF + Reg. Log. vs "solo posición" | **Atención `[CLS]`**, ***Attention Rollout*** (con `+ 0.5 I`), **LIME** (`bow=False`), 16 cabezas, Borrado | Post-hoc, local, específica (atención) + agnóstica (LIME) | `attn_implementation="eager"` es imprescindible para obtener matrices de atención; en borrado de 3 palabras, **LIME supera ampliamente a Atención y Rollout** (*"Attention is not explanation"*). |
| **Tabular** | Adult Census Income (14 atributos, `>50K` vs `<=50K`) | XGBoost vs Random Forest, Árbol prof. 4, Reg. Log. | Árbol (`plot_tree`), Impureza RF, Permutación, **TreeSHAP** (beeswarm, dependencia, waterfall), **LIME**, **Contrafactual**, **Equidad + Modelo ciego**, Borrado | Intrínseca (Árbol/LogReg) + Post-hoc local/global (TreeSHAP exacto, LIME) | TreeSHAP cumple aditividad exacta en log-odds y es órdenes de magnitud más rápido y estable que LIME; **quitar `sexo` y `raza` NO elimina el sesgo** porque se cuela por variables proxy (`relacion`, `estado_civil`, `ocupacion`, `horas_semana`). |

---

## 20 preguntas rápidas de defensa oral (con respuesta lista para decir)

1. **¿Diferencia entre explicabilidad intrínseca y post-hoc?**
   *Intrínseca* = el modelo ya es transparente por diseño (árbol de profundidad 4, regresión logística con TF-IDF). *Post-hoc* = entrenas una caja negra (CNN, BiLSTM, BERT, XGBoost) y aplicas una técnica encima para explicarla (Grad-CAM, IG, LIME, SHAP).

2. **¿Por qué usamos `torch.relu` al final de Grad-CAM?**
   Para quedarnos solo con los píxeles cuya combinación ponderada de mapas suma **positivamente** hacia la clase objetivo. Sin `ReLU`, entrarían valores negativos de características pertenecientes a *otras* clases y ensuciarían el mapa de calor.

3. **¿Qué pasa si enganchamos Grad-CAM en el primer bloque convolucional (`bloque1`) en vez del último (`bloque3`)?**
   Veríamos alta resolución espacial (32×32) pero solo **bordes, líneas y colores de bajo nivel**, sin semántica del objeto. La última capa conv (`bloque3`, 8×8) tiene el mejor compromiso entre conceptos semánticos de alto nivel y localización espacial.

4. **Si implementaras Grad-CAM con hooks en una ResNet preentrenada y olvidaras llamar `hook.remove()`, ¿qué pasaría?**
   Los hooks se quedarían registrados acumulándose en cada llamada, reteniendo tensores en memoria (**fuga de memoria / memory leak**) y ralentizando cada ejecución futura.

5. **¿Para qué sirve `mapas.mean(dim=(2, 3))` (Global Average Pooling) en `CNNCifar`?**
   Resume cada uno de los 128 mapas de 8×8 en un único número promedio (igual que `AdaptiveAvgPool2d(1)`). Reduce drásticamente los parámetros respecto a `Flatten()`, frena el sobreajuste y asocia directamente cada canal con las clases.

6. **¿Por qué la estandarización Z-score en CIFAR-10 nos ayuda luego en la prueba de borrado y de "tapar el centro"?**
   Porque tras Z-score el valor `0.0` corresponde exactamente al **gris medio** del dataset, mucho más neutro que poner negro puro (`0` antes de normalizar), que crearía bordes artificiales de alto contraste.

7. **En ECG5000, ¿por qué juntamos TRAIN y TEST oficiales y volvimos a dividir 70/15/15 estratificado?**
   Porque la partición oficial de UCR deja solo 500 latidos para entrenar y apenas 2 latidos de la clase `UB`. Con 70/15/15 estratificado garantizamos las 5 clases en train, val y test y suficientes ejemplos para entrenar y evaluar.

8. **¿Qué pasa si en ECG5000 quitamos `with torch.backends.cudnn.flags(enabled=False):` al calcular Gradientes Integrados en GPU?**
   PyTorch lanza **`RuntimeError: cudnn RNN backward can only be called in training mode`**, porque cuDNN prohíbe calcular gradientes en una LSTM puesta en `.eval()`. Y no podemos ponerla en `.train()` porque el Dropout arruinaría el determinismo y la completitud de la integral.

9. **¿Qué es la propiedad de *completitud* de Gradientes Integrados y qué pasa si bajamos `pasos` de 64 a 2?**
   La completitud dice que $\sum_i \text{IG}_i(x) = F_c(x) - F_c(x')$ (la suma de atribuciones iguala el cambio de puntaje desde la línea base). Con solo `pasos=2`, la aproximación de Riemann de la integral es malísima y la comprobación de completitud falla claramente.

10. **En ECG5000, ¿por qué miramos F1 macro, ROC-AUC y conteo de "falsos normales" en vez de solo `accuracy`?**
    Por el gran desbalance (58 % `Normal`, 0.5 % `UB`) y la asimetría clínica: un modelo que ignore las arritmias raras tendría >90 % de accuracy pero dejaría pasar latidos potencialmente mortales como normales.

11. **¿Qué pasa en PubMed si olvidamos `attn_implementation="eager"` al cargar `modelo_bert`?**
    Hugging Face usaría `sdpa` por defecto, que no materializa las matrices de atención $T \times T$; al pedir `output_attentions=True` devolvería `None` o fallaría, rompiendo tanto la atención `[CLS]` como el *Attention Rollout*.

12. **¿Por qué en *Attention Rollout* sumamos `0.5 * identidad` a cada capa de atención?**
    Para modelar las **conexiones residuales** del Transformer ($h_{l+1} = h_l + \text{Attn}(h_l)$): en cada capa parte de la información sigue recto por el residuo. Sin sumar $I$, la multiplicación de capas ignora el camino residual y colapsa rápidamente.

13. **¿Por qué incluimos la línea base "solo posición" en PubMed si BERT no recibe el número de línea?**
    Para cuantificar cuánto se puede acertar sin leer ni una palabra (~60 % solo con el orden del resumen) y demostrar que el rendimiento alto de TF-IDF y BERT (~80–85 %) viene genuinamente del texto y no de atajos posicionales.

14. **¿Por qué en `LimeTextExplainer` pusimos `bow=False` y alineamos BERT con `word_ids`?**
    Porque WordPiece parte palabras médicas en subpiezas `##`, y `bow=True` agrupa palabras repetidas. Al usar `palabras_de_bert`, `word_ids` y `bow=False`, Atención, Rollout y LIME operan exactamente sobre las mismas posiciones de palabra 1-a-1.

15. **¿Qué demuestra la prueba de borrado de 3 palabras en PubMed respecto a Atención vs LIME?**
    Que borrar las palabras que marca **LIME** desploma mucho más la probabilidad de BERT que borrar las más atendidas por Atención `[CLS]` o Rollout — confirmando experimentalmente el debate *"Attention is not explanation"*.

16. **¿Qué diferencia hay entre `TreeExplainer` (TreeSHAP) y `KernelExplainer` o LIME en Adult?**
    `TreeExplainer` aprovecha la estructura de los árboles para calcular valores de Shapley **exactos** (aditividad al $10^{-6}$), deterministas y en ~1 segundo para miles de personas; `KernelExplainer` y LIME son aproximaciones por muestreo mucho más lentas y con ruido estocástico.

17. **¿Por qué pudimos sumar los valores SHAP de las columnas one-hot para volver a los 12 atributos originales?**
    Por la propiedad matemática de **aditividad** de SHAP: el impacto total de `ocupacion` en log-odds es exactamente la suma de los valores SHAP de todas las columnas dummy `ocupacion_*`.

18. **Si eliminamos `sexo` y `raza` para entrenar un XGBoost "ciego", ¿desaparece la discriminación por sexo?**
    **No.** Tanto el ROC-AUC como las brechas de tasa de selección y TPR entre hombres y mujeres casi no cambian, porque el sexo se cuela por **variables proxy** fuertemente correlacionadas (`relacion` con `Husband`/`Wife`, `estado_civil`, `ocupacion` y `horas_semana`), como probamos con la tabla SHAP del modelo ciego.

19. **¿Qué diferencia hay entre *paridad demográfica* e *igualdad de oportunidades*?**
    *Paridad demográfica* = misma tasa de selección (predicciones positivas) en todos los grupos. *Igualdad de oportunidades* = mismo **TPR** (de quienes realmente merecen la clase positiva `>50K`, reconocer al mismo porcentaje en hombres y mujeres).

20. **En la prueba de borrado común (Parte E), ¿qué significa si la caída guiada por la explicación es igual o menor que la caída al azar?**
    Que la explicación **no es fiel**: señaló píxeles, instantes, palabras o columnas que el modelo en realidad no necesitaba para su decisión (una explicación "placebo"). Una explicación fiel debe producir una caída varias veces mayor que el azar (`veces_mejor_que_azar >> 1`).
