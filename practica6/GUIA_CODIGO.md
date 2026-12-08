---
titulo: Guía línea por línea del código — Práctica 6
tags: [practica, guia, codigo, defensa]
categoria: practica
practica: practica6
conceptos: [seq2seq, mecanismo-de-atencion, auto-atencion, transformer, codificacion-posicional, tokenizacion-subword, mascaras-de-atencion, teacher-forcing, decodificacion-voraz, bleu, inferencia-textual, rnn-bidireccional, fine-tuning, layer-norm-y-residuales, tokenizacion, padding-de-secuencias, embeddings, red-neuronal-recurrente, lstm, gru, gradiente-desvaneciente, transfer-learning, clasificacion, train-test-split, conjunto-de-validacion, fuga-de-informacion, dropout, funcion-de-perdida, optimizador-adam, epocas-y-lotes, early-stopping, pytorch, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, regularizacion-l2, correlacion-de-pearson, fit-y-transform, division-por-grupos]
---

# Guía línea por línea del código — Práctica 6 (Seq2Seq y Transformers con PyTorch)

> Complemento técnico y de defensa oral de [[practica6/GUIA_DUMMIES|Guía general de la Práctica 6]]. Aquí se explica **absolutamente cada línea no vacía** de las **34 celdas de código** del notebook `practica6_seq2seq_transformers.ipynb`, junto con las preguntas trampa más probables de un examen oral (*"¿qué hace esta línea?"* y *"¿qué pasaría si cambiamos esto por aquello?"*).

---

## Mapa mental y generalidades (para dummies)

Antes de entrar a mirar línea por línea, ten claras estas **10 ideas maestras**. Si dominas esto, podrás defender cualquier bloque del notebook sin memorizar código de memoria:

1. **[[seq2seq|Seq2Seq]] sin atención vs. con [[mecanismo-de-atencion|atención Bahdanau]]:**
   - **Sin atención (el cuello de botella):** un codificador [[gru|GRU]] lee toda la frase en inglés palabra por palabra y al final mete todo el significado en **un único vector de 256 números** (`ultimo_estado`). Luego el decodificador GRU intenta escribir toda la frase en español partiendo solo de ese resumen. En frases cortas funciona decentemente; en frases largas (15+ palabras) el resumen colapsa y el BLEU se desploma a 7.1.
   - **Con atención Bahdanau (mirar el apunte en cada paso):** en vez de tirar los estados intermedios del codificador, los guardamos **todos** (uno por cada token inglés). A cada paso que el decodificador va a escribir una palabra española, pregunta a todas las palabras inglesas *"¿cuál me sirve ahora?"* (`puntajes = v·tanh(Wq·s + Wk·h)`), convierte esos puntajes en probabilidades con `softmax`, saca un promedio ponderado (`contexto`) y decide la siguiente palabra española. El cuello de botella desaparece.
2. **[[teacher-forcing|Teacher forcing]] vs. [[decodificacion-voraz|decodificación autorregresiva / voraz]] (`[BOS]`, `[EOS]`, `[PAD]`):**
   - **Durante el entrenamiento (teacher forcing):** ya tenemos la traducción correcta en español. Si la frase es `"ve ."`, le damos al decodificador como entrada `[[BOS], "ve", "."]` y le pedimos que en esas mismas posiciones prediga `["ve", ".", [EOS]]`. Así aprende **en paralelo** todos los pasos de una vez y un error en la palabra 1 no arruina el resto de la frase durante el entrenamiento.
   - **Durante la inferencia (decodificación voraz / greedy):** en el examen real **no tenemos la traducción correcta**. Empezamos pasándole solo `[BOS]`, el modelo predice la pieza más probable (`argmax`), se la pegamos a la entrada (`[[BOS], pieza1]`), volvemos a preguntar, y repetimos paso a paso hasta que el modelo escupa `[EOS]` o llegue al límite de 32 piezas. `[PAD]` (ID `0`) solo sirve para rellenar filas cortas hasta igualar el largo de la matriz.
3. **Por qué nació el [[transformer|Transformer]] (paralelización + [[auto-atencion|auto-atención multi-cabeza Q, K, V]]):**
   - Las RNN ([[lstm|LSTM]]/[[gru|GRU]]) son **secuenciales**: para calcular el estado de la palabra 10 tienen que haber calculado el 1, 2, …, 9. Eso impide paralelizar la secuencia y dificulta conectar palabras muy lejanas ([[gradiente-desvaneciente|gradiente desvaneciente]]).
   - El Transformer elimina por completo la recurrencia y procesa **todas las palabras a la vez** mediante **auto-atención**: cada token genera tres vectores — **Query (`Q`)** (*"¿qué busco?"*), **Key (`K`)** (*"¿qué ofrezco?"*) y **Value (`V`)** (*"¿qué contenido paso?"*) — y calcula compatibilidad entre todos los pares de tokens en una multiplicación de matrices. Hacerlo **multi-cabeza** (4 cabezas de 64 dimensiones = 256) permite que una cabeza mire concordancia de género/número, otra mire el verbo principal, otra mire la negación, etc., en paralelo.
4. **[[codificacion-posicional|Codificación posicional]] con senos/cosenos y el bug real de `sqrt(d)` en PyTorch:**
   - Como la auto-atención mira todas las palabras a la vez sin orden, un Transformer sin codificación posicional es una simple **"bolsa de palabras"**: *"el perro muerde al hombre"* y *"el hombre muerde al perro"* darían exactamente lo mismo.
   - Por eso se **suma** al [[embeddings|embedding]] una huella sinusoidal única para cada posición (senos en columnas pares, cosenos en impares, con frecuencias distintas).
   - **El bug famoso de esta práctica:** en el paper original se multiplica el embedding por $\sqrt{d}$ ($\sqrt{256}=16$) suponiendo que los pesos arrancan con desviación $1/\sqrt{d}$ (así `embedding * √d` tiene desviación ~1, igual que los senos/cosenos en `[-1, 1]`). Pero PyTorch inicializa `nn.Embedding` con desviación `1.0`. Al multiplicar por 16, el embedding queda en `±16` y **aplasta** a la codificación posicional (`±1`): el modelo deja de ver el orden. Solución: `nn.init.normal_(..., std=d**-0.5)`.
5. **Pre-LN vs. Post-LN y [[layer-norm-y-residuales|conexiones residuales]]:**
   - Cada subcapa del bloque Transformer tiene una **autopista residual** (`x = x + dropout(subcapa(norma(x)))`) que deja pasar el gradiente limpio desde la salida hasta las primeras capas.
   - En **Pre-LN** (usado aquí, igual que GPT-2/modernos) la `LayerNorm` se aplica **antes** de la atención y de la red *feed-forward* (y se añade una `LayerNorm` final tras el último bloque). Frente al **Post-LN** del paper de 2017 (`norma(x + subcapa(x))`), Pre-LN entrena estable sin necesitar *warmup* delicado.
6. **[[mascaras-de-atencion|Máscaras de atención]] (padding mask vs. causal mask):**
   - **Máscara de relleno (`key_padding_mask`):** evita que los tokens reales presten atención a los ceros de `[PAD]`. **¡Ojo con la convención de PyTorch!** En `nn.MultiheadAttention`, `True` significa *"IGNÓRALO"* (por eso pasamos `~mascara`).
   - **Máscara causal (`attn_mask` triangular superior):** usada **solo en la auto-atención del decodificador** de traducción. Pone `True` encima de la diagonal (`diagonal=1`) para prohibir que la posición `i` mire las posiciones `i+1, i+2, ...`. Sin ella, durante el entrenamiento con *teacher forcing*, el decodificador simplemente copiaría la respuesta del futuro (trampa) y al traducir de verdad se caería a pedazos.
7. **[[tokenizacion-subword|Tokenización subword (BPE y WordPiece)]]:**
   - Un vocabulario por palabras completas explota en español por las conjugaciones (*habla, hablo, hablamos, hablaríamos…*) y deja muchas palabras como `[UNK]`.
   - **BPE** (usado en Tatoeba con `Metaspace`, donde el espacio se vuelve `▁`) y **WordPiece** (usado en SNLI y BERT, donde las continuaciones llevan `##`) parten las palabras raras en piezas frecuentes (`▁hablar` + `ía` + `mos`). Vocabulario fijo (8k / 10k), casi cero `[UNK]` y captura morfología.
8. **[[bleu|BLEU y chrF]] en traducción:**
   - **BLEU** mide coincidencia de n-gramas (1 a 4 palabras) entre la traducción generada y **todas** las referencias válidas de esa frase (con penalización por frases demasiado cortas).
   - **chrF** hace lo mismo a nivel de **caracteres**, por lo que es más justo con el español cuando solo falla una letra de una conjugación (*"hablaba"* vs. *"hablaban"*).
9. **[[inferencia-textual|Inferencia textual (SNLI)]] y sesgo de anotación:**
   - Dado un par `(premisa, hipótesis)`, hay que clasificar en 3 clases equilibradas: **Implicación (0)**, **Neutral (1)** o **Contradicción (2)**.
   - Un problema célebre de SNLI son los **artefactos de anotación**: solo leyendo la hipótesis (sin ver la premisa), una simple regresión logística acierta **62.6%** (frente al 34.3% de la clase mayoritaria), porque palabras como *"nobody"* o *"sleeping"* delatan contradicción. Por eso un buen modelo debe superar holgadamente ese 62.6%.
10. **[[fine-tuning|Fine-tuning]] de BERT en SNLI (`token_type_ids` y `lr` pequeño):**
    - Un Transformer encoder entrenado desde cero (4 capas, $d=256$, 4 cabezas) alcanza ~70.6% en SNLI. **BERT mini** (`google/bert_uncased_L-4_H-256_A-4`) tiene **exactamente la misma arquitectura** (4 capas, 256, 4 cabezas), pero ya fue preentrenado por Google leyendo millones de frases (Wikipedia + libros).
    - Recibe los pares como `[CLS] premisa [SEP] hipótesis [SEP]`, usa **embeddings de segmento (`token_type_ids`: 0 para premisa, 1 para hipótesis)** para saber dónde termina una y empieza la otra, clasifica desde el vector de `[CLS]` y se reentrena con **`lr` pequeño (`1e-4` con warmup lineal y solo 2 épocas con `AdamW`)** para adaptar el conocimiento lingüístico sin destruirlo (**olvido catastrófico**).

---

## Celda de código #1 — Configuración del entorno, rutas e importaciones (Celda 3 del notebook)

### ¿Qué hace esta celda en cristiano?
Importa todas las librerías estándar, de ciencia de datos, de [[pytorch|PyTorch]] y de Hugging Face necesarias para toda la práctica. Además detecta si estamos corriendo en Google Colab o en local, crea las carpetas de datos y salidas, fija las semillas aleatorias para reproducibilidad y muestra qué hardware (GPU o CPU) y versiones de paquetes estamos usando.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `import os` | Importa el módulo de sistema operativo para manejar rutas de carpetas, crear directorios y leer variables de entorno. |
| 2 | `import sys` | Permite inspeccionar el entorno de Python en ejecución (por ejemplo, qué módulos están cargados y qué ejecutable de Python se usa). |
| 3 | `import time` | Sirve para cronometrar cuánto tarda cada época y el entrenamiento total de cada modelo. |
| 4 | `import copy` | Permite hacer copias profundas (`copy.deepcopy`) de los mejores pesos del modelo durante el *early stopping* para que no se sobreescriban. |
| 5 | `import re` | Expresiones regulares: se usa para limpiar nombres de archivo y para trocear texto en palabras/puntuación durante la exploración. |
| 6 | `import zipfile` | Permite abrir y leer el archivo comprimido `spa-eng.zip` de Tatoeba directamente sin descomprimirlo a mano. |
| 7 | `import unicodedata` | Normaliza texto Unicode (forma NFC) para que caracteres acentuados como `á` tengan siempre una única representación binaria. |
| 8 | `import subprocess` | Permite ejecutar comandos externos del sistema (aquí, lanzar `pip install` dentro de Colab). |
| 9 | `from collections import Counter` | Diccionario especializado para contar frecuencias de palabras en los corpus Tatoeba y SNLI. |
| 11 | `EN_COLAB = "google.colab" in sys.modules` | Comprueba si el notebook se está ejecutando en Google Colab mirando si el módulo `google.colab` está cargado en memoria. |
| 12 | `if EN_COLAB:` | Abre el bloque de configuración exclusivo para Google Colab. |
| 13 | `    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sacrebleu"], check=True)` | Instala silenciosamente (`-q`) la librería `sacrebleu` (que no viene preinstalada en Colab) usando el mismo intérprete Python del notebook; `check=True` lanza error si falla. |
| 14 | `    from google.colab import drive` | Importa la utilidad de Colab para conectar Google Drive. |
| 15 | `    drive.mount("/content/drive")` | Monta tu Google Drive en `/content/drive` para guardar los pesos entrenados de forma permanente (porque el disco local de Colab se borra al cerrarse la sesión). |
| 16 | `    DIR_DATOS = "/content/datos"` | Define la carpeta para descargar datasets en el disco local rápido (aunque temporal) de la máquina de Colab. |
| 17 | `    DIR_SALIDAS = "/content/drive/MyDrive/practica6/salidas"` | Define la carpeta de salidas dentro de Drive para no perder modelos ni gráficas si Colab corta la sesión. |
| 18 | `else:` | Rama que se ejecuta cuando corremos en nuestra propia PC (local). |
| 19 | `    DIR_DATOS = "datos"` | En local guarda los datasets descargados en la subcarpeta `datos/`. |
| 20 | `    DIR_SALIDAS = "salidas"` | En local guarda pesos, CSVs, tokenizadores y figuras en `salidas/`. |
| 21 | `os.makedirs(DIR_DATOS, exist_ok=True)` | Crea la carpeta de datos si no existe (`exist_ok=True` evita error si ya estaba creada). |
| 22 | `os.makedirs(DIR_SALIDAS, exist_ok=True)` | Crea la carpeta de salidas si no existe. |
| 23 | `MODO_PRUEBA = os.environ.get("PRACTICA6_PRUEBA") == "1"` | Activa un "modo humo" ultrarrápido (pocos datos y 1 época) si la variable de entorno `PRACTICA6_PRUEBA` vale `"1"`, ideal para verificar que todo el código corre sin esperar 5 horas. |
| 24 | `os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"` | Silencia el aviso inofensivo de Hugging Face en Windows cuando el usuario no tiene permisos para crear enlaces simbólicos en la caché. |
| 26 | `import urllib.request` | Módulo estándar para descargar archivos desde una URL (descargará `spa-eng.zip`). |
| 27 | `import numpy as np` | Librería base de cálculo numérico con arreglos multidimensionales. |
| 28 | `import pandas as pd` | Librería de tablas (`DataFrame`) para explorar datasets, guardar historiales y armar tablas comparativas. |
| 29 | `import matplotlib.pyplot as plt` | Librería para dibujar histogramas, curvas de aprendizaje, matrices de confusión y mapas de atención. |
| 31 | `import torch` | Importa el framework principal de Deep Learning usado en la práctica ([[pytorch]]). |
| 32 | `from torch import nn` | Importa el submódulo de capas y funciones de pérdida de redes neuronales de PyTorch (`Linear`, `GRU`, `MultiheadAttention`, `CrossEntropyLoss`, etc.). |
| 34 | `from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers, processors` | Importa los bloques de la librería rápida en Rust de Hugging Face para entrenar desde cero nuestros tokenizadores BPE y WordPiece ([[tokenizacion-subword]]). |
| 35 | `import sacrebleu` | Importa la implementación estándar reproducible de las métricas [[bleu|BLEU y chrF]]. |
| 36 | `import datasets` | Librería de Hugging Face Datasets para descargar el corpus SNLI en una línea. |
| 37 | `import transformers` | Librería de Hugging Face Transformers para acceder a modelos preentrenados como BERT. |
| 38 | `from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup` | Importa el cargador automático del tokenizador de BERT, el modelo de clasificación con cabeza lineal de 3 clases, y el planificador de tasa de aprendizaje con *warmup* lineal. |
| 40 | `from sklearn.feature_extraction.text import CountVectorizer` | Convierte texto en matriz bolsa de palabras (n-gramas) para el modelo base "solo hipótesis" en SNLI. |
| 41 | `from sklearn.linear_model import LogisticRegression` | Clasificador lineal clásico de scikit-learn para la línea base "solo hipótesis". |
| 42 | `from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay` | Herramientas de evaluación para SNLI: exactitud, F1 macro, reporte por clase y gráfico de matriz de confusión ([[metricas-de-clasificacion]], [[matriz-de-confusion]]). |
| 44 | `COLOR_AZUL = "#2a78d6"` | Constante hexadecimal de color azul para mantener una paleta consistente en todas las gráficas. |
| 45 | `COLOR_NARANJA = "#eb6834"` | Constante de color naranja (usada principalmente para el Transformer desde cero y español/hipótesis). |
| 46 | `COLOR_GRIS = "#7f7f7f"` | Constante de color gris (usada para los modelos RNN base: Seq2Seq sin atención y BiLSTM). |
| 47 | `COLOR_VERDE = "#2ca02c"` | Constante de color verde (usada para BERT preentrenado y la clase Implicación). |
| 48 | `SEMILLA = 42` | Semilla aleatoria global para que las divisiones, mezclas e inicializaciones sean reproducibles. |
| 49 | `np.random.seed(SEMILLA)` | Fija la semilla del generador aleatorio global de NumPy. |
| 50 | `torch.manual_seed(SEMILLA)` | Fija la semilla del generador aleatorio de PyTorch (CPU y GPU). |
| 52 | `dispositivo = "cuda" if torch.cuda.is_available() else "cpu"` | Elige automáticamente la tarjeta gráfica NVIDIA (`"cuda"`) si está disponible; si no, corre en `"cpu"`. |
| 53 | `print("PyTorch:", torch.__version__, "\| tokenizers:", __import__("tokenizers").__version__,` | Primera línea del `print` que imprime las versiones de PyTorch y `tokenizers` (usa `__import__` porque antes solo importamos submódulos de `tokenizers`, no el paquete raíz). |
| 54 | `      "\| transformers:", transformers.__version__, "\| datasets:", datasets.__version__,` | Continúa imprimiendo las versiones de `transformers` y `datasets` para dejar constancia del entorno. |
| 55 | `      "\| sacrebleu:", sacrebleu.__version__)` | Imprime la versión de `sacrebleu` y cierra el `print`. |
| 56 | `if dispositivo == "cuda":` | Comprueba si se detectó una GPU. |
| 57 | `    print("Dispositivo: GPU", torch.cuda.get_device_name(0))` | Si hay GPU, imprime el nombre exacto de la tarjeta gráfica 0 (por ejemplo, Tesla T4). |
| 58 | `else:` | Si no hay GPU... |
| 59 | `    print("Dispositivo: CPU con", torch.get_num_threads(), "hilos")` | Imprime cuántos hilos de procesador usará PyTorch para paralelizar multiplicaciones de matrices en CPU. |

### Conceptos y generalidades
- **Reproducibilidad:** fijar `SEMILLA = 42` en NumPy y PyTorch permite que los experimentos sean repetibles.
- **Separación de rutas Colab vs. local:** los datos descargables pueden ir al disco efímero (`/content/datos`), pero los pesos entrenados que costaron horas van a almacenamiento persistente (`Drive` o `salidas/`).
- **Modo prueba (`PRACTICA6_PRUEBA=1`):** buena práctica de ingeniería de ML; probar todo el pipeline de extremo a extremo en 4 minutos antes de lanzar una corrida de 5 horas evita descubrir un error tipográfico en la última celda.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si borramos `torch.manual_seed(SEMILLA)`?** Los pesos iniciales de las capas y el orden de los lotes cambiarían en cada corrida; las métricas finales variarían ligeramente (p. ej. ±0.5 BLEU o ±0.3% accuracy) y sería más difícil comparar justo un cambio de arquitectura.
- **¿Qué pasa si en Colab guardamos `DIR_SALIDAS` en `/content/salidas` en vez de `/content/drive/...`?** Todo entrenaría bien mientras la sesión siga viva, pero al desconectarse Colab (por límite de tiempo o inactividad) perderíamos todos los `.pt` y `.csv` y habría que reentrenar desde cero.
- **¿Qué pasa si cambiamos `dispositivo` a `"cpu"` teniendo GPU?** El código funcionaría exactamente igual (PyTorch es agnóstico al dispositivo), pero el entrenamiento sería ~10–30 veces más lento.

---

## Celda de código #2 — Piezas comunes del Transformer: posición, bloques encoder/decoder y conteo de parámetros (Celda 5 del notebook)

### ¿Qué hace esta celda en cristiano?
Construye desde cero los ladrillos fundamentales del [[transformer|Transformer]] que luego se reutilizarán tanto en traducción (Tatoeba) como en inferencia textual (SNLI): la [[codificacion-posicional|codificación posicional]] sinusoidal, la capa de embeddings con escala corregida y soporte opcional de segmentos, el bloque codificador (Pre-LN + auto-atención + FFN), el bloque decodificador (añadiendo máscara causal y atención cruzada) y una función auxiliar para contar parámetros.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `PACIENCIA = 2` | Número máximo de épocas consecutivas sin mejorar `val_loss` antes de detener el entrenamiento ([[early-stopping]]). |
| 2 | `TASA_DROPOUT = 0.1` | Probabilidad estándar de apagar neuronas al azar durante el entrenamiento en los bloques Transformer ([[dropout]]), igual que en Vaswani et al. (2017). |
| 5 | `def codificacion_posicional(largo, dimension):` | Define la función que calcula la matriz fija de ondas sinusoidales para inyectar noción de orden a secuencias de hasta `largo` tokens y vectores de tamaño `dimension`. |
| 6 | `    # matriz (largo, dimension): seno en columnas pares y coseno en impares, con longitudes de onda crecientes` | Comentario que resume la regla de construcción de la matriz posicional. |
| 7 | `    matriz = np.zeros((largo, dimension), dtype="float32")` | Crea una matriz de ceros de forma `(largo, dimension)` en flotantes de 32 bits (el tipo estándar de PyTorch). |
| 8 | `    for posicion in range(largo):` | Recorre cada posición posible de la frase (`0, 1, 2, ..., largo-1`). |
| 9 | `        for i in range(0, dimension, 2):` | Recorre las columnas de dos en dos (`0, 2, 4, ...`) porque cada pareja de columnas comparte la misma frecuencia (una usa seno y la otra coseno). |
| 10 | `            angulo = posicion / (10000 ** (i / dimension))` | Fórmula original de Vaswani et al.: divide la posición por una longitud de onda que crece geométricamente desde `1` (alta frecuencia, distingue tokens vecinos) hasta `10000` (baja frecuencia, distingue principio vs. final de frase). |
| 11 | `            matriz[posicion, i] = np.sin(angulo)` | Guarda el seno del ángulo en la columna par `i`. |
| 12 | `            matriz[posicion, i + 1] = np.cos(angulo)` | Guarda el coseno del ángulo en la columna impar `i + 1`. |
| 13 | `    return matriz` | Devuelve la matriz `(largo, dimension)` con valores siempre entre `-1` y `+1`. |
| 16 | `class EmbeddingPosicionalTorch(nn.Module):` | Define el módulo de entrada del Transformer que combina significado del token + posición (+ segmento opcional). |
| 17 | `    def __init__(self, tamano_vocabulario, dimension, largo_maximo, con_segmentos=False):` | Constructor: recibe tamaño del vocabulario, dimensión `d_model`, largo máximo de secuencia y si se usan segmentos (activo en SNLI para distinguir premisa de hipótesis). |
| 18 | `        super().__init__()` | Inicializa la clase base `nn.Module` (obligatorio en PyTorch para registrar capas y parámetros). |
| 19 | `        self.dimension = dimension` | Guarda `d_model` como atributo para usarlo luego al escalar por $\sqrt{d}$. |
| 20 | `        self.embedding = nn.Embedding(tamano_vocabulario, dimension)` | Tabla entrenable que traduce cada ID entero de token a un vector denso de `dimension` números ([[embeddings]]). |
| 21 | `        # PyTorch inicia los embeddings con desviación 1; al multiplicar por raíz(d) = 16 taparían la codificación` | Comentario que documenta el famoso bug encontrado en Colab al comparar PyTorch contra Keras. |
| 22 | `        # posicional. Con desviación 1/raíz(d) (como en el Transformer original) quedan en la misma escala que ella` | Continuación del comentario explicando el porqué de la reinicialización en la línea 23. |
| 23 | `        nn.init.normal_(self.embedding.weight, mean=0.0, std=dimension ** -0.5)` | **Línea salvavidas del bug:** reinicializa los embeddings con media 0 y desviación $1/\sqrt{d}$ (en vez de `1.0` por defecto en PyTorch) para que al multiplicarlos por $\sqrt{d}$ en `forward` tengan escala ~1 y no tapen la codificación posicional. |
| 24 | `        self.register_buffer("posiciones", torch.tensor(codificacion_posicional(largo_maximo, dimension)))` | Guarda la matriz posicional como *buffer* del módulo: se mueve automáticamente a GPU con `.to(dispositivo)` y se guarda en `state_dict()`, pero **no se entrena** (no tiene gradiente). |
| 25 | `        self.segmentos = None` | Por defecto no hay embeddings de segmento (Tatoeba tiene una sola secuencia por entrada). |
| 26 | `        if con_segmentos:` | Si el modelo necesita distinguir dos frases concatenadas (como premisa y hipótesis en SNLI)... |
| 27 | `            self.segmentos = nn.Embedding(2, dimension)` | Crea una mini-tabla entrenable de solo 2 filas: vector para segmento `0` (premisa) y vector para segmento `1` (hipótesis). |
| 29 | `    def forward(self, tokens, segmentos=None):` | Paso hacia adelante: recibe enteros de forma `(lote, largo)` y opcionalmente `segmentos` de igual forma. |
| 30 | `        x = self.embedding(tokens) * np.sqrt(self.dimension)` | Busca los vectores de cada token y los escala por $\sqrt{d}$ (siguiendo Vaswani et al.); gracias a la línea 23, su desviación queda en ~1.0. |
| 31 | `        x = x + self.posiciones[None, :tokens.shape[1], :]` | Suma la codificación posicional recortada al largo actual del lote (`:tokens.shape[1]`); `None` añade dimensión de lote (`(1, L, d)`) para hacer *broadcasting* sobre todas las frases del lote. |
| 32 | `        if self.segmentos is not None:` | Comprueba si este módulo tiene embeddings de segmento activados. |
| 33 | `            x = x + self.segmentos(segmentos)` | Suma el vector de segmento (0 o 1) a cada token para que el modelo sepa a qué frase pertenece cada palabra. |
| 34 | `        return x` | Devuelve el tensor listo de forma `(lote, largo, dimension)`. |
| 37 | `class BloqueCodificadorTorch(nn.Module):` | Define una capa completa del **Encoder** del Transformer (Pre-LN). |
| 38 | `    def __init__(self, dimension, cabezas, dimension_ff):` | Constructor: dimensión del modelo `d`, número de cabezas de atención y dimensión oculta de la red *feed-forward*. |
| 39 | `        super().__init__()` | Inicializa `nn.Module`. |
| 40 | `        self.norma1 = nn.LayerNorm(dimension, eps=1e-6)` | Primera normalización por capa ([[layer-norm-y-residuales]]), aplicada **antes** de la auto-atención (`eps=1e-6` evita división por cero). |
| 41 | `        self.atencion = nn.MultiheadAttention(dimension, cabezas, dropout=TASA_DROPOUT, batch_first=True)` | Capa oficial de auto-atención multi-cabeza de PyTorch; `batch_first=True` indica formato `(lote, largo, dimension)` en lugar del formato antiguo `(largo, lote, dimension)`. |
| 42 | `        self.norma2 = nn.LayerNorm(dimension, eps=1e-6)` | Segunda `LayerNorm`, aplicada antes de la red *feed-forward*. |
| 43 | `        self.ff1 = nn.Linear(dimension, dimension_ff)` | Primera capa densa del FFN: expande cada token de `256` a `512` dimensiones para combinar características no linealmente. |
| 44 | `        self.ff2 = nn.Linear(dimension_ff, dimension)` | Segunda capa densa del FFN: proyecta de vuelta de `512` a `256` para poder sumarla residualmente a `x`. |
| 45 | `        self.dropout = nn.Dropout(TASA_DROPOUT)` | Capa de Dropout aplicada a la salida de cada subcapa antes de la suma residual. |
| 47 | `    def forward(self, x, mascara):` | Recibe la secuencia `x` `(lote, S, d)` y `mascara` booleana `(lote, S)` donde `True` = token real y `False` = relleno. |
| 48 | `        h = self.norma1(x)` | Normaliza `x` antes de entrar a la atención (arquitectura **Pre-LN**). |
| 49 | `        h, _ = self.atencion(h, h, h, key_padding_mask=~mascara, need_weights=False)` | **Auto-atención:** `Q=h`, `K=h`, `V=h` (todos miran a todos). Se niega la máscara (`~mascara`) porque PyTorch interpreta `True` como *"ignorar relleno"*. `need_weights=False` permite usar la implementación rápida (*scaled dot-product attention* optimizado) sin materializar los mapas de pesos. |
| 50 | `        x = x + self.dropout(h)` | **Primera conexión residual:** suma el resultado de la atención (con dropout) al `x` original sin normalizar. |
| 51 | `        h = self.ff2(torch.relu(self.ff1(self.norma2(x))))` | Normaliza `x`, pasa por `ff1` → activación `ReLU` → `ff2` (se aplica independientemente a cada posición). |
| 52 | `        return x + self.dropout(h)` | **Segunda conexión residual:** suma el FFN (con dropout) y devuelve el tensor `(lote, S, d)`. |
| 55 | `class BloqueDecodificadorTorch(nn.Module):` | Define una capa completa del **Decoder** del Transformer (para traducción). Tiene **tres** subcapas: auto-atención causal, atención cruzada al encoder y FFN. |
| 56 | `    def __init__(self, dimension, cabezas, dimension_ff):` | Constructor con los mismos hiperparámetros de dimensión, cabezas y tamaño oculto FFN. |
| 57 | `        super().__init__()` | Inicializa `nn.Module`. |
| 58 | `        self.norma1 = nn.LayerNorm(dimension, eps=1e-6)` | `LayerNorm` previa a la auto-atención causal del destino. |
| 59 | `        self.auto_atencion = nn.MultiheadAttention(dimension, cabezas, dropout=TASA_DROPOUT, batch_first=True)` | Auto-atención sobre las palabras ya generadas en español. |
| 60 | `        self.norma2 = nn.LayerNorm(dimension, eps=1e-6)` | `LayerNorm` previa a la atención cruzada. |
| 61 | `        self.atencion_cruzada = nn.MultiheadAttention(dimension, cabezas, dropout=TASA_DROPOUT, batch_first=True)` | Atención cruzada donde el español (Query) consulta al inglés codificado (Key y Value). |
| 62 | `        self.norma3 = nn.LayerNorm(dimension, eps=1e-6)` | `LayerNorm` previa al FFN. |
| 63 | `        self.ff1 = nn.Linear(dimension, dimension_ff)` | Expansión lineal `256 → 512`. |
| 64 | `        self.ff2 = nn.Linear(dimension_ff, dimension)` | Contracción lineal `512 → 256`. |
| 65 | `        self.dropout = nn.Dropout(TASA_DROPOUT)` | Dropout para las tres subcapas. |
| 66 | `        self.pesos_atencion = None` | Atributo donde se guardarán los últimos pesos de atención cruzada para poder dibujar los mapas de calor en la Celda #17. |
| 68 | `    def forward(self, x, salida_codificador, mascara_fuente):` | Recibe `x` (destino español `(lote, T, d)`), `salida_codificador` (inglés `(lote, S, d)`) y `mascara_fuente` (`(lote, S)` con `True` en tokens ingleses reales). |
| 69 | `        pasos = x.shape[1]` | Obtiene la longitud `T` actual de la secuencia destino en este lote (puede ser menor que 32 por recorte dinámico o en decodificación paso a paso). |
| 70 | `        futuro = torch.triu(torch.ones(pasos, pasos, dtype=torch.bool, device=x.device), diagonal=1)` | **Máscara causal:** construye una matriz cuadrada `T×T` con `True` estrictamente encima de la diagonal principal (`diagonal=1`). En PyTorch `True` = posición prohibida (el token `i` no puede ver `i+1...T-1`). Se crea en el mismo `device` que `x`. |
| 71 | `        h = self.norma1(x)` | Pre-LN antes de la auto-atención causal. |
| 72 | `        h, _ = self.auto_atencion(h, h, h, attn_mask=futuro, need_weights=False)` | Auto-atención enmascarada del decodificador: cada palabra española solo puede atenderse a sí misma y a las anteriores. |
| 73 | `        x = x + self.dropout(h)` | Primera suma residual. |
| 74 | `        h = self.norma2(x)` | Pre-LN antes de mirar al inglés. |
| 75 | `        h, pesos = self.atencion_cruzada(h, salida_codificador, salida_codificador, key_padding_mask=~mascara_fuente)` | **Atención cruzada:** `Q = h` (español), `K = salida_codificador` (inglés), `V = salida_codificador` (inglés), ignorando el relleno inglés (`~mascara_fuente`). Aquí sí se devuelven `pesos` (promedio de las cabezas, forma `(lote, T, S)`). |
| 76 | `        self.pesos_atencion = pesos.detach()` | Guarda los pesos desconectados del grafo de gradientes (`.detach()`) para no retener memoria de backpropagation y poder graficarlos después. |
| 77 | `        x = x + self.dropout(h)` | Segunda suma residual. |
| 78 | `        h = self.ff2(torch.relu(self.ff1(self.norma3(x))))` | Tercera subcapa: Pre-LN → `ff1` → `ReLU` → `ff2`. |
| 79 | `        return x + self.dropout(h)` | Tercera suma residual y salida `(lote, T, d)`. |
| 82 | `def contar_parametros(modelo):` | Función auxiliar para saber cuántos pesos numéricos tiene cualquier red de PyTorch. |
| 83 | `    total = 0` | Inicializa el acumulador en 0. |
| 84 | `    for parametro in modelo.parameters():` | Recorre cada tensor de parámetros entrenables (matrices de pesos y sesgos) del modelo. |
| 85 | `        total = total + parametro.numel()` | Suma el número total de elementos (`numel()`) de ese tensor. |
| 86 | `    return total` | Devuelve el conteo total de parámetros (ej. 10.1 millones en el Transformer). |

### Conceptos y generalidades
- [[codificacion-posicional]]: por qué senos y cosenos de frecuencias distintas permiten distinguir posiciones absolutas y relativas sin añadir parámetros entrenables.
- [[auto-atencion]]: en el encoder `Q=K=V=h` (auto-atención); en la atención cruzada del decoder `Q=h_destino` y `K=V=salida_codificador`.
- [[mascaras-de-atencion]]: la convención de PyTorch (`True` = bloquear/ignorar) es la fuente #1 de bugs si no se pone `~mascara` y `diagonal=1`.
- [[layer-norm-y-residuales]]: el patrón Pre-LN (`x + subcapa(LN(x))`) mantiene una ruta directa de identidad para el gradiente.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos `nn.init.normal_(self.embedding.weight, mean=0.0, std=dimension ** -0.5)` manteniendo `* np.sqrt(self.dimension)`?** Es el bug real que ocurrió en Colab: los embeddings arrancan en `±16` mientras la codificación posicional está en `±1`. El contenido tapa completamente la posición y `val_loss` empeora gravemente (de ~1.61 a ~2.26).
- **¿Qué pasa si quitamos `x = x + self.posiciones[...]`?** El Transformer se vuelve **invariante a permutaciones** (una bolsa de palabras): no sabría distinguir *"tom loves mary"* de *"mary loves tom"*, destruyendo la traducción y empeorando la inferencia textual.
- **¿Qué pasa si quitamos `attn_mask=futuro` en `BloqueDecodificadorTorch`?** Durante el entrenamiento con *teacher forcing*, la posición `i` miraría directamente a la posición `i+1` (la respuesta correcta que tiene al lado): la pérdida de entrenamiento bajaría rapidísimo haciendo **trampa**, pero en inferencia (cuando el futuro no existe) el modelo sería inútil y sacaría un BLEU pésimo.
- **¿Qué pasa si quitamos `key_padding_mask=~mascara` (o olvidamos el `~`)?** Si la quitamos, los tokens reales desperdician probabilidad de atención mirando ceros de `[PAD]`. Si olvidamos el `~`, ¡invertimos la máscara!: ignoraríamos las palabras reales y solo miraríamos el relleno (fallo catastrófico o `NaN` cuando no hay relleno).
- **¿Qué pasa si cambiamos `Pre-LN` por `Post-LN` (`x = self.norma1(x + self.dropout(h))`)?** Sin un *warmup* cuidadoso de la tasa de aprendizaje, los gradientes en las capas iniciales se vuelven inestables al principio del entrenamiento y el Transformer converge peor o diverge.
- **¿Qué pasa si quitamos las conexiones residuales (`x = self.dropout(h)` en vez de `x = x + self.dropout(h)`)?** Al apilar 3–4 bloques, los gradientes se degradan severamente y las representaciones pierden la identidad de cada token; el modelo apenas aprende.
- **¿Qué pasa si ponemos `cabezas = 5` cuando `dimension = 256`?** PyTorch lanza inmediatamente `AssertionError: embed_dim must be divisible by num_heads`, porque `256` debe repartirse exactamente en `cabezas` subespacios iguales (`256 / 4 = 64`).
- **¿Qué pasa si guardamos `self.pesos_atencion = pesos` SIN `.detach()`?** El tensor `pesos` seguiría atado al grafo computacional de PyTorch tras el lote, provocando una fuga de memoria RAM/VRAM.
- **¿Qué pasa si no usamos `register_buffer` para `posiciones` y la guardamos como `self.posiciones = torch.tensor(...)`?** Cuando hagamos `modelo.to("cuda")`, `self.posiciones` se quedaría en CPU y PyTorch lanzaría un error de dispositivos mezclados (`Expected all tensors to be on the same device`).

---

## Celda de código #3 — Recorte dinámico de relleno, bucle de entrenamiento, gráficas y checkpointing (Celda 6 del notebook)

### ¿Qué hace esta celda en cristiano?
Define toda la infraestructura compartida de entrenamiento y persistencia en PyTorch: `largo_real` y `lotes_pytorch` (que recortan el relleno sobrante de cada lote para ir 2–3× más rápido), `perdida_y_aciertos`, el bucle `entrenar_pytorch` con [[optimizador-adam|Adam]], recorte del gradiente y [[early-stopping|early stopping]], `graficar_curvas` para visualizar entrenamiento vs. validación, y las funciones `guardar_entrenado` / `cargar_entrenado` para reanudar sin reentrenar si se corta la sesión.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def largo_real(tensor):` | Define una función que calcula cuál es la longitud útil (sin contar columnas que son 100% relleno `[PAD]=0`) de un lote de secuencias. |
| 2 | `    # posición del último token distinto de 0 (relleno) en todo el lote, + 1` | Comentario explicativo del objetivo de `largo_real`. |
| 3 | `    columnas_usadas = (tensor != 0).any(dim=0).nonzero()` | Mira qué elementos no son `0`, colapsa por filas (`any(dim=0)`) para saber qué columnas tienen al menos un token real en alguna frase del lote, y obtiene los índices de esas columnas (`nonzero()`). |
| 4 | `    if len(columnas_usadas) == 0:` | Caso borde defensivo: si todo el lote fuera ceros (imposible en datos normales, pero seguro protegerse)... |
| 5 | `        return 1` | Devuelve longitud mínima `1` para evitar tensores vacíos de ancho 0. |
| 6 | `    return int(columnas_usadas[-1]) + 1` | Toma el índice de la última columna con contenido real y le suma `1` (porque en Python el *slicing* `[:, :n]` excluye `n`). |
| 9 | `def lotes_pytorch(entradas, y, tamano, mezclar, generador=None, recortar="no"):` | Generador de mini-lotes: recibe una lista de tensores de entrada (p. ej. `[fuente, destino_entrada]` o `[tokens, segmentos]`), las etiquetas `y`, el tamaño de lote, si barajar o no, un generador aleatorio y el modo de recorte dinámico. |
| 10 | `    # recorre los datos (ya en el dispositivo) por lotes; "entradas" es una lista de tensores (p. ej. fuente y destino)` | Comentario sobre el formato esperado de `entradas`. |
| 11 | `    # recortar: "traduccion" -> fuente y destino se recortan cada uno a su largo real` | Comentario: en traducción, inglés y español tienen largos independientes. |
| 12 | `    #           "clasificacion" -> todas las entradas se recortan al largo real de la primera (los ids)` | Comentario: en SNLI/BERT, `ids`, `segmentos` y `attention_mask` deben cortarse exactamente en el mismo punto. |
| 13 | `    if mezclar:` | En entrenamiento barajamos los ejemplos en cada época; en validación no hace falta. |
| 14 | `        orden = torch.randperm(len(y), generator=generador).to(y.device)` | Crea una permutación aleatoria reproducible de los índices `0..N-1` y la coloca en el mismo dispositivo (CPU/GPU) que `y`. |
| 15 | `    else:` | Rama sin barajar (validación/evaluación). |
| 16 | `        orden = torch.arange(len(y), device=y.device)` | Índices secuenciales `0, 1, 2, ..., N-1` ya en el dispositivo de `y`. |
| 17 | `    for inicio in range(0, len(y), tamano):` | Avanza de `tamano` en `tamano` hasta cubrir todo el dataset. |
| 18 | `        indices = orden[inicio:inicio + tamano]` | Extrae el bloque de índices correspondiente a este mini-lote. |
| 19 | `        lote = []` | Lista que acumulará cada tensor de entrada indexado para este lote. |
| 20 | `        for tensor in entradas:` | Recorre cada tensor de entrada (1 en BiLSTM, 2 en traducción/Transformer SNLI, 3 en BERT). |
| 21 | `            lote.append(tensor[indices])` | Selecciona las filas correspondientes al lote actual. |
| 22 | `        y_lote = y[indices]` | Selecciona las etiquetas objetivo de este lote. |
| 23 | `        if recortar == "traduccion":` | Si estamos en Tatoeba... |
| 24 | `            lote[0] = lote[0][:, :largo_real(lote[0])]` | Recorta el relleno sobrante de la frase fuente (inglés) al máximo real de este lote. |
| 25 | `            largo_destino = largo_real(y_lote)` | Calcula el largo real del destino usando `y_lote` (que termina en `[EOS]` y tiene el mismo largo real que `lote[1]` que empieza con `[BOS]`). |
| 26 | `            lote[1] = lote[1][:, :largo_destino]` | Recorta la entrada del decodificador (`[BOS] + es`) exactamente a `largo_destino`. |
| 27 | `            y_lote = y_lote[:, :largo_destino]` | Recorta el objetivo del decodificador (`es + [EOS]`) al mismo `largo_destino` para que coincidan las posiciones. |
| 28 | `        elif recortar == "clasificacion":` | Si estamos en SNLI (BiLSTM, Transformer o BERT)... |
| 29 | `            largo = largo_real(lote[0])` | Calcula el largo real a partir de `lote[0]` (los `input_ids`, donde `0` es `[PAD]`). |
| 30 | `            for posicion in range(len(lote)):` | Recorre todas las entradas del lote (`ids`, `segmentos`, `attention_mask`). |
| 31 | `                lote[posicion] = lote[posicion][:, :largo]` | Recorta cada una a exactamente `largo` columnas. |
| 32 | `        yield lote, y_lote` | Entrega el mini-lote bajo demanda (`yield` convierte la función en generador, ahorrando memoria). |
| 35 | `def perdida_y_aciertos(logits, y, tarea, funcion_perdida):` | Unifica el cálculo de pérdida y aciertos tanto para traducción (secuencia de tokens) como para clasificación (una clase por par). |
| 36 | `    # devuelve la pérdida media del lote, los aciertos y cuántos elementos cuentan` | Comentario de la firma de retorno. |
| 37 | `    if tarea == "traduccion":` | En traducción `logits` tiene forma `(lote, T, vocab_es)` y `y` tiene forma `(lote, T)`. |
| 38 | `        perdida = funcion_perdida(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))` | Aplana `(lote, T)` en una sola dimensión `lote*T` porque `CrossEntropyLoss` espera `(N, clases)` y `(N,)` (y gracias a `ignore_index=0`, ignora los `[PAD]`). |
| 39 | `        mascara = y != 0` | Máscara booleana de las posiciones reales (no relleno) para calcular la exactitud sin hacer trampa contando aciertos sobre `[PAD]`. |
| 40 | `        aciertos = ((logits.argmax(dim=-1) == y) & mascara).sum().item()` | Elige la pieza con mayor logit en cada paso (`argmax(dim=-1)`), verifica si coincide con `y` **y** no es relleno, y cuenta cuántos aciertos hubo en Python (`int`). |
| 41 | `        return perdida, aciertos, mascara.sum().item()` | Devuelve pérdida media, número de tokens acertados y número total de tokens reales del lote. |
| 42 | `    perdida = funcion_perdida(logits, y)` | Rama de clasificación (SNLI): `logits` es `(lote, 3)` y `y` es `(lote,)`; se pasa directo a `CrossEntropyLoss`. |
| 43 | `    return perdida, (logits.argmax(dim=1) == y).sum().item(), len(y)` | Devuelve pérdida, pares bien clasificados y cantidad de pares en el lote. |
| 46 | `def entrenar_pytorch(modelo, tarea, entradas_train, y_train, entradas_val, y_val, epocas, tasa_aprendizaje, tamano_lote):` | Bucle genérico de entrenamiento usado por los 3 modelos de Tatoeba + BiLSTM y Transformer de SNLI. |
| 47 | `    modelo = modelo.to(dispositivo)` | Mueve todos los pesos y buffers del modelo a GPU o CPU. |
| 48 | `    tensores_train = []` | Lista para alojar los tensores de entrenamiento convertidos desde NumPy. |
| 49 | `    for arreglo in entradas_train:` | Recorre cada matriz de entrada de entrenamiento. |
| 50 | `        tensores_train.append(torch.as_tensor(arreglo, dtype=torch.long).to(dispositivo))` | Convierte a enteros de 64 bits (`torch.long`, obligatorio para `nn.Embedding`) y los mueve al dispositivo. |
| 51 | `    tensores_val = []` | Igual para validación. |
| 52 | `    for arreglo in entradas_val:` | Recorre entradas de validación. |
| 53 | `        tensores_val.append(torch.as_tensor(arreglo, dtype=torch.long).to(dispositivo))` | Convierte a `torch.long` en el dispositivo. |
| 54 | `    y_train = torch.as_tensor(y_train, dtype=torch.long).to(dispositivo)` | Convierte las etiquetas de entrenamiento a `torch.long` (obligatorio para `CrossEntropyLoss`). |
| 55 | `    y_val = torch.as_tensor(y_val, dtype=torch.long).to(dispositivo)` | Convierte las etiquetas de validación a `torch.long`. |
| 57 | `    if tarea == "traduccion":` | Distingue la configuración de la pérdida según la tarea. |
| 58 | `        funcion_perdida = nn.CrossEntropyLoss(ignore_index=0)` | **Crítico en traducción:** `ignore_index=0` hace que los tokens `[PAD]` no contribuyan ni a la pérdida ni a los gradientes. |
| 59 | `    else:` | En SNLI las clases válidas son `0, 1, 2` (aquí `0` es *Implicación*, ¡no relleno!). |
| 60 | `        funcion_perdida = nn.CrossEntropyLoss()` | Entropía cruzada estándar sobre las 3 clases (sin ignorar el 0). |
| 61 | `    optimizador = torch.optim.Adam(modelo.parameters(), lr=tasa_aprendizaje)` | Crea el optimizador [[optimizador-adam|Adam]] sobre todos los parámetros entrenables del modelo. |
| 62 | `    generador = torch.Generator().manual_seed(SEMILLA)` | Generador local con semilla fija para que el barajado de lotes sea idéntico entre corridas. |
| 63 | `    historial = {"loss": [], "exactitud": [], "val_loss": [], "val_exactitud": []}` | Diccionario donde se guardará la evolución por época para dibujar [[curvas-de-aprendizaje|curvas de aprendizaje]]. |
| 64 | `    mejor_perdida = float("inf")` | Inicializa la mejor pérdida de validación en infinito para garantizar que la época 1 siempre sea guardada. |
| 65 | `    mejores_pesos = None` | Almacenará la copia de los mejores pesos del modelo. |
| 66 | `    epocas_sin_mejora = 0` | Contador de épocas consecutivas sin bajar `val_loss` para el *early stopping*. |
| 68 | `    inicio = time.time()` | Marca el instante de inicio para medir tiempo total de entrenamiento. |
| 69 | `    for epoca in range(epocas):` | Recorre las épocas desde `0` hasta `epocas - 1`. |
| 70 | `        # --- entrenamiento` | Separador visual de la fase de entrenamiento. |
| 71 | `        modelo.train()` | Activa el modo entrenamiento: enciende `Dropout` (apaga neuronas al azar). |
| 72 | `        suma_perdida, suma_aciertos, total = 0.0, 0, 0` | Reinicia los acumuladores ponderados de la época. |
| 73 | `        for lote, y_lote in lotes_pytorch(tensores_train, y_train, tamano_lote, True, generador, tarea):` | Itera los mini-lotes de entrenamiento barajados y con recorte dinámico del relleno. |
| 74 | `            optimizador.zero_grad()` | Limpia los gradientes del paso anterior (en PyTorch se acumulan por defecto). |
| 75 | `            logits = modelo(*lote)` | Paso hacia adelante: `*lote` desempaqueta la lista como argumentos posicionales (`modelo(fuente, destino)` o `modelo(tokens)`). |
| 76 | `            perdida, aciertos, cantidad = perdida_y_aciertos(logits, y_lote, tarea, funcion_perdida)` | Calcula la pérdida diferenciable y las métricas del lote. |
| 77 | `            perdida.backward()` | Retropropagación (*backpropagation*): calcula $\partial \text{loss} / \partial w$ para cada peso. |
| 78 | `            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)` | **Recorte del gradiente:** si la norma L2 global del gradiente supera `1.0`, la reescala a `1.0` para evitar el [[gradiente-desvaneciente|gradiente explosivo]] típico en RNNs y Transformers. |
| 79 | `            optimizador.step()` | Actualiza todos los pesos del modelo usando el paso calculado por Adam. |
| 80 | `            suma_perdida = suma_perdida + perdida.item() * cantidad` | Acumula la pérdida ponderada por el número real de elementos (`cantidad`), porque el último lote o lotes con distinto largo real tienen distinta cantidad de tokens. |
| 81 | `            suma_aciertos = suma_aciertos + aciertos` | Acumula el total de aciertos en la época. |
| 82 | `            total = total + cantidad` | Acumula el denominador real (tokens no-PAD o ejemplos totales). |
| 83 | `        historial["loss"].append(suma_perdida / total)` | Registra la pérdida media exacta de la época en entrenamiento. |
| 84 | `        historial["exactitud"].append(suma_aciertos / total)` | Registra la exactitud media de la época en entrenamiento. |
| 86 | `        # --- validación` | Separador de la fase de validación. |
| 87 | `        modelo.eval()` | Activa el modo evaluación: apaga `Dropout` para medir de forma determinista y sin ruido. |
| 88 | `        suma_perdida, suma_aciertos, total = 0.0, 0, 0` | Reinicia acumuladores para validación. |
| 89 | `        with torch.no_grad():` | Desactiva el cálculo de gradientes: usa mucha menos memoria y va más rápido. |
| 90 | `            for lote, y_lote in lotes_pytorch(tensores_val, y_val, 512, False, None, tarea):` | Evalúa validación en lotes más grandes (`512`, sin barajar) aprovechando que no se guardan gradientes. |
| 91 | `                logits = modelo(*lote)` | Predicción del modelo sobre el lote de validación. |
| 92 | `                perdida, aciertos, cantidad = perdida_y_aciertos(logits, y_lote, tarea, funcion_perdida)` | Calcula pérdida y aciertos en validación. |
| 93 | `                suma_perdida = suma_perdida + perdida.item() * cantidad` | Acumula pérdida ponderada. |
| 94 | `                suma_aciertos = suma_aciertos + aciertos` | Acumula aciertos. |
| 95 | `                total = total + cantidad` | Acumula total de tokens/ejemplos. |
| 96 | `        historial["val_loss"].append(suma_perdida / total)` | Guarda `val_loss` de la época. |
| 97 | `        historial["val_exactitud"].append(suma_aciertos / total)` | Guarda `val_exactitud` de la época. |
| 98 | `        print("Época", epoca + 1, "- loss:", round(historial["loss"][-1], 4), "- exactitud:",` | Imprime el número de época (1-indexado), la pérdida de entrenamiento... |
| 99 | `              round(historial["exactitud"][-1], 4), "- val_loss:", round(historial["val_loss"][-1], 4),` | ...la exactitud de entrenamiento y la pérdida de validación... |
| 100 | `              "- val_exactitud:", round(historial["val_exactitud"][-1], 4),` | ...la exactitud de validación... |
| 101 | `              "-", round(time.time() - inicio), "s")` | ...y los segundos acumulados desde el inicio del entrenamiento. |
| 103 | `        # --- early stopping` | Separador del bloque de parada temprana. |
| 104 | `        if historial["val_loss"][-1] < mejor_perdida:` | Comprueba si esta época logró un nuevo récord de `val_loss` más bajo. |
| 105 | `            mejor_perdida = historial["val_loss"][-1]` | Actualiza el mejor récord. |
| 106 | `            mejores_pesos = copy.deepcopy(modelo.state_dict())` | Hace una copia profunda independiente de los pesos ganadores (sin `deepcopy`, los tensores mutarían en la siguiente época). |
| 107 | `            epocas_sin_mejora = 0` | Reinicia el contador de paciencia. |
| 108 | `        else:` | Si la pérdida de validación no mejoró (estancamiento o [[sobreajuste]])... |
| 109 | `            epocas_sin_mejora = epocas_sin_mejora + 1` | Incrementa el contador de épocas sin mejora. |
| 110 | `            if epocas_sin_mejora >= PACIENCIA:` | Si ya acumuló `PACIENCIA` (2) épocas seguidas sin mejorar... |
| 111 | `                break` | Detiene el bucle de épocas inmediatamente para ahorrar tiempo y evitar sobreajuste. |
| 112 | `    modelo.load_state_dict(mejores_pesos)` | Restaura en el modelo los pesos de la **mejor época** (no los de la última, que ya podía estar sobreajustada). |
| 113 | `    return historial, time.time() - inicio` | Devuelve el diccionario de curvas y el tiempo total transcurrido en segundos. |
| 116 | `def graficar_curvas(historiales, nombres_modelos, colores, titulo):` | Función reutilizable para dibujar las curvas de pérdida y exactitud (train discontinua, val continua) de todos los modelos de un dataset. |
| 117 | `    # historiales: {(modelo, framework): historial}; una fila por framework presente` | Comentario del formato del diccionario (heredado de la P5, preparado para 1 o más frameworks). |
| 118 | `    frameworks = []` | Lista de frameworks distintos presentes en `historiales`. |
| 119 | `    for modelo, framework in historiales:` | Recorre las claves `(modelo, framework)`. |
| 120 | `        if framework not in frameworks:` | Evita duplicados manteniendo el orden de aparición. |
| 121 | `            frameworks.append(framework)` | Agrega el framework (aquí solo `"PyTorch"`). |
| 122 | `    figura, ejes = plt.subplots(len(frameworks), 2, figsize=(14, 4 * len(frameworks)), squeeze=False)` | Crea una cuadrícula de 1 fila × 2 columnas (pérdida izquierda, exactitud derecha); `squeeze=False` garantiza que `ejes` siempre sea 2D (`ejes[fila, col]`) aunque haya solo 1 fila. |
| 123 | `    for fila in range(len(frameworks)):` | Recorre cada fila/framework. |
| 124 | `        framework = frameworks[fila]` | Toma el nombre del framework de esa fila. |
| 125 | `        for nombre in nombres_modelos:` | Recorre los modelos en el orden deseado. |
| 126 | `            if (nombre, framework) not in historiales:` | Si un modelo todavía no se entrenó, lo salta sin dar error. |
| 127 | `                continue` | Pasa al siguiente modelo. |
| 128 | `            historial = historiales[(nombre, framework)]` | Extrae el historial de ese modelo. |
| 129 | `            epocas = range(1, len(historial["loss"]) + 1)` | Eje X con números de época `1, 2, ..., E`. |
| 130 | `            ejes[fila, 0].plot(epocas, historial["loss"], color=colores[nombre], linestyle="--", alpha=0.6)` | Dibuja la pérdida de entrenamiento en línea discontinua semitransparente. |
| 131 | `            ejes[fila, 0].plot(epocas, historial["val_loss"], color=colores[nombre], marker="o", label=nombre)` | Dibuja la pérdida de validación en línea sólida con puntos y etiqueta en la leyenda. |
| 132 | `            ejes[fila, 1].plot(epocas, historial["exactitud"], color=colores[nombre], linestyle="--", alpha=0.6)` | Dibuja la exactitud de entrenamiento en línea discontinua. |
| 133 | `            ejes[fila, 1].plot(epocas, historial["val_exactitud"], color=colores[nombre], marker="o", label=nombre)` | Dibuja la exactitud de validación en línea sólida con puntos. |
| 134 | `        ejes[fila, 0].set_title(titulo + " — " + framework + " — pérdida (continua = validación, discontinua = entrenamiento)",` | Título del panel izquierdo explicando qué significa cada trazo. |
| 135 | `                                fontsize=9)` | Tamaño de fuente compacto para que quepa entero el título. |
| 136 | `        ejes[fila, 1].set_title(titulo + " — " + framework + " — exactitud", fontsize=9)` | Título del panel derecho. |
| 137 | `        for columna in range(2):` | Configura los dos paneles por igual. |
| 138 | `            ejes[fila, columna].set_xlabel("Época")` | Etiqueta del eje X. |
| 139 | `            ejes[fila, columna].legend()` | Muestra la leyenda con el color de cada modelo. |
| 140 | `    plt.tight_layout()` | Ajusta márgenes para que no se solapen títulos ni ejes. |
| 141 | `    plt.show()` | Renderiza la figura en el notebook. |
| 144 | `# ---------------------------------------------------------------- guardar y retomar` | Encabezado de sección para el sistema de checkpoints. |
| 145 | `# Cada modelo entrenado se guarda en salidas/ (pesos + historial + tiempo). Si la ejecución se corta, al volver a` | Comentario explicando por qué existe este sistema (clave en corridas de 5 horas). |
| 146 | `# ejecutar todo, los modelos ya guardados se cargan en vez de entrenarse otra vez.` | Continuación del comentario. |
| 147 | `def ruta_modelo(dataset, nombre, framework):` | Genera una ruta de archivo segura (sin espacios ni símbolos raros como `+`) para guardar un modelo. |
| 148 | `    nombre_archivo = re.sub(r"[^A-Za-z0-9áéíóúñ]+", "_", nombre).strip("_")` | Reemplaza espacios, signos `+`, etc., por guiones bajos (`"Seq2Seq + atención"` → `"Seq2Seq_atención"`). |
| 149 | `    return os.path.join(DIR_SALIDAS, "modelo_" + dataset + "_" + nombre_archivo + "_" + framework)` | Construye la ruta base sin extensión dentro de `DIR_SALIDAS`. |
| 152 | `def ruta_historial(dataset, nombre, framework):` | Construye la ruta del CSV del historial a partir de `ruta_modelo`. |
| 153 | `    return ruta_modelo(dataset, nombre, framework).replace("modelo_", "historial_") + ".csv"` | Cambia el prefijo `modelo_` por `historial_` y añade `.csv`. |
| 156 | `def ya_entrenado(dataset, nombre, framework):` | Comprueba si un modelo ya terminó de entrenarse y guardarse antes. |
| 157 | `    if MODO_PRUEBA:` | En modo prueba rápida nunca cargamos los pesos reales de `salidas/` (queremos probar el bucle de entrenamiento). |
| 158 | `        return False` | Fuerza a entrenar siempre en modo prueba. |
| 159 | `    return os.path.exists(ruta_modelo(dataset, nombre, framework) + ".pt") and \` | Verifica que exista el archivo de pesos `.pt`... |
| 160 | `        os.path.exists(ruta_historial(dataset, nombre, framework))` | ...y también su CSV de historial (si se cortó a medias y falta uno, lo reentrena). |
| 163 | `def guardar_entrenado(modelo, dataset, nombre, framework, historial, tiempo):` | Guarda pesos, curvas y tiempo de entrenamiento en disco. |
| 164 | `    torch.save(modelo.state_dict(), ruta_modelo(dataset, nombre, framework) + ".pt")` | Serializa el `state_dict` (diccionario de tensores de pesos) a un archivo `.pt`. |
| 165 | `    tabla = pd.DataFrame(historial)` | Convierte el historial en un DataFrame (una fila por época). |
| 166 | `    tabla["tiempo_total_s"] = tiempo` | Añade una columna con el tiempo total de entrenamiento para recuperarlo después. |
| 167 | `    tabla.to_csv(ruta_historial(dataset, nombre, framework), index_label="epoca")` | Escribe la tabla a disco en formato CSV. |
| 170 | `def cargar_entrenado(modelo, dataset, nombre, framework):` | Carga un modelo previamente guardado desde `salidas/`. |
| 171 | `    modelo.load_state_dict(torch.load(ruta_modelo(dataset, nombre, framework) + ".pt", map_location=dispositivo))` | Lee los pesos del archivo `.pt` mapeándolos al dispositivo actual (`map_location` permite cargar en CPU un modelo entrenado en GPU y viceversa) y los inyecta en `modelo`. |
| 172 | `    modelo.to(dispositivo)` | Asegura que el modelo completo (incluidos buffers) esté en el dispositivo activo. |
| 173 | `    tabla = pd.read_csv(ruta_historial(dataset, nombre, framework))` | Lee el CSV del historial. |
| 174 | `    historial = {}` | Reconstruye el diccionario de listas. |
| 175 | `    for columna in ["loss", "exactitud", "val_loss", "val_exactitud"]:` | Recorre las 4 series guardadas. |
| 176 | `        historial[columna] = list(tabla[columna])` | Convierte la columna de pandas a lista de Python. |
| 177 | `    print("Cargado de salidas/ (ya estaba entrenado):", nombre, framework)` | Avisa en pantalla que se reutilizó el checkpoint guardado. |
| 178 | `    return historial, float(tabla["tiempo_total_s"].iloc[0])` | Devuelve el historial y el tiempo total original en segundos. |
| 181 | `resultados_globales = []      # una fila por (dataset, modelo)` | Lista global donde las Partes A y B irán añadiendo diccionarios de métricas para armar la tabla final comparativa. |

### Conceptos y generalidades
- **Recorte dinámico del relleno ([[padding-de-secuencias]]):** aunque las matrices estén rellenadas a 32 o 64, recortar cada mini-lote al máximo real de sus frases reduce drásticamente el cómputo de la auto-atención ($O(L^2)$) y de la GRU/LSTM ($O(L)$) **sin alterar en nada el resultado matemático**.
- **Recorte del gradiente (`clip_grad_norm_`):** estabiliza el descenso del gradiente ante explosiones puntuales de derivada.
- **[[early-stopping]] con `deepcopy`:** detiene el entrenamiento antes de que el modelo memorice ruido y restaura el mejor punto de generalización.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos `ignore_index=0` en `nn.CrossEntropyLoss(ignore_index=0)` para traducción?** Como ~70% de la matriz destino son ceros `[PAD]`, el modelo aprende que prediciendo `[PAD]` saca una pérdida bajísima y una exactitud inflada, y la calidad real de traducción se arruina.
- **¿Qué pasa si ponemos `ignore_index=0` también en SNLI (`tarea == "clasificacion"`)?** ¡Desastre total! En SNLI la clase `0` es **Implicación** (un tercio de todo el dataset). Ignorarla haría que el modelo jamás aprendiera a predecir Implicación (accuracy tope ~66%).
- **¿Qué pasa si quitamos el recorte dinámico (`recortar="no"`)?** El resultado matemático y las métricas finales serían **exactamente idénticos** (porque las máscaras y `pack_padded_sequence` ya ignoran el relleno), pero el entrenamiento en CPU tardaría **2 a 3 veces más** procesando columnas llenas de ceros.
- **¿Qué pasa si olvidamos `optimizador.zero_grad()`?** Los gradientes de todos los lotes se irían sumando indefinidamente, haciendo que el paso de actualización sea enorme e inestable y la pérdida diverja.
- **¿Qué pasa si quitamos `copy.deepcopy(...)` y hacemos `mejores_pesos = modelo.state_dict()`?** `state_dict()` devuelve referencias vivas a los tensores del modelo: en las siguientes épocas se sobreescribirían y al restaurar al final terminaríamos con los pesos de la **última** época sobreajustada en vez de la mejor.
- **¿Qué pasa si olvidamos `modelo.eval()` y `with torch.no_grad():` en validación?** Sin `modelo.eval()`, el `Dropout` seguiría apagando neuronas al azar y `val_loss` saldría artificialmente peor y ruidosa. Sin `torch.no_grad()`, PyTorch construiría el grafo de derivadas gastando mucha más RAM/VRAM y tiempo innecesariamente.
- **¿Qué pasa si quitamos `map_location=dispositivo` en `torch.load`?** Si el archivo `.pt` se entrenó en GPU (Colab) y lo cargas en una PC sin CUDA, PyTorch lanzará un `RuntimeError` intentando asignar tensores a una GPU inexistente.

---

## Celda de código #4 — Descarga y carga del corpus paralelo Tatoeba (`spa-eng.zip`) (Celda 8 del notebook)

### ¿Qué hace esta celda en cristiano?
Descarga el archivo comprimido `spa-eng.zip` (inglés–español de Tatoeba/Anki) si aún no está en `datos/`, lee el archivo `spa.txt` dentro del ZIP línea por línea separando por tabulador, aplica recorte si está activo `MODO_PRUEBA`, construye el `DataFrame` y revisa duplicados y frases inglesas que admiten múltiples traducciones válidas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `ruta_zip = os.path.join(DIR_DATOS, "spa-eng.zip")` | Arma la ruta local donde se guardará (o buscará) el archivo `spa-eng.zip`. |
| 2 | `if not os.path.exists(ruta_zip):` | Comprueba si ya fue descargado antes para no bajarlo de nuevo cada vez que se corre el notebook. |
| 3 | `    urllib.request.urlretrieve("http://storage.googleapis.com/download.tensorflow.org/data/spa-eng.zip", ruta_zip)` | Descarga el corpus oficial inglés–español publicado por TensorFlow directamente a `ruta_zip`. |
| 4 | `with zipfile.ZipFile(ruta_zip) as archivo:` | Abre el ZIP de forma segura (se cierra automáticamente al salir del `with`). |
| 5 | `    nombre_txt = [nombre for nombre in archivo.namelist() if nombre.endswith("spa.txt")][0]` | Busca dentro del ZIP el archivo cuyo nombre termina en `spa.txt` (sin depender de la carpeta interna del ZIP). |
| 6 | `    lineas = archivo.read(nombre_txt).decode("utf-8").strip().split("\n")` | Lee los bytes, los decodifica como texto UTF-8 (para conservar `ñ`, `á`, `¿`, `¡`), quita saltos sobrantes al inicio/final y parte en una lista de líneas. |
| 8 | `pares = []` | Lista vacía para acumular tuplas `(frase_ingles, frase_espanol)`. |
| 9 | `for linea in lineas:` | Recorre cada línea del archivo (~118 964 líneas). |
| 10 | `    partes = linea.split("\t")` | Divide la línea por el carácter tabulador (`\t`), ya que el formato es `inglés<TAB>español`. |
| 11 | `    pares.append((partes[0], partes[1]))` | Toma las dos primeras columnas (inglés y español) ignorando metadatos si los hubiera. |
| 12 | `if MODO_PRUEBA:` | Si estamos en modo de prueba rápida... |
| 13 | `    generador_prueba = np.random.RandomState(SEMILLA)` | Crea un generador aleatorio reproducible local. |
| 14 | `    pares = [pares[i] for i in sorted(generador_prueba.choice(len(pares), 4000, replace=False))]` | Elige 4 000 pares al azar sin reemplazo (manteniendo su orden original con `sorted` para que el gráfico de orden del archivo siga teniendo sentido). |
| 16 | `tatoeba = pd.DataFrame(pares, columns=["ingles", "espanol"])` | Crea la tabla `tatoeba` con dos columnas legibles. |
| 17 | `print("Pares:", len(tatoeba))` | Imprime la cantidad total de pares cargados (118 964 en modo completo). |
| 18 | `print("Pares repetidos exactamente:", tatoeba.duplicated().sum())` | Cuenta cuántas filas `(ingles, espanol)` son idénticas al 100% antes de normalizar. |
| 19 | `print("Frases en inglés distintas:", tatoeba["ingles"].nunique(), "\| en español distintas:", tatoeba["espanol"].nunique())` | Compara cuántas frases únicas hay en cada idioma: al haber menos en inglés que total de pares, descubrimos que una frase inglesa tiene varias traducciones. |
| 20 | `traducciones_por_frase = tatoeba.groupby("ingles")["espanol"].nunique()` | Agrupa por frase inglesa y cuenta cuántas traducciones distintas al español tiene cada una. |
| 21 | `print("Frases en inglés con más de una traducción:", (traducciones_por_frase > 1).sum(),` | Imprime cuántas frases inglesas tienen 2 o más traducciones válidas (12 448). |
| 22 | `      "\| máximo de traducciones de una frase:", traducciones_por_frase.max())` | Muestra el récord máximo de traducciones para una misma frase inglesa (hasta 24). |
| 23 | `print(traducciones_por_frase.sort_values().tail(3))` | Muestra las 3 frases inglesas con mayor número de traducciones (por ejemplo, *"I could kill you."* por tú/usted/vosotros/lo/la...). |
| 24 | `tatoeba.sample(10, random_state=SEMILLA)` | Muestra una muestra aleatoria de 10 pares para inspeccionar visualmente el estilo del corpus. |

### Conceptos y generalidades
- **Traducción uno-a-muchos:** una frase inglesa (*"I could kill you."*) puede traducirse correctamente de muchas maneras en español (tú/usted/vos, masculino/femenino). Esto justifica dos decisiones críticas que vienen después: hacer el **split por frase inglesa** ([[division-por-grupos]], evitando [[fuga-de-informacion]]) y evaluar [[bleu|BLEU]] contra **todas** las referencias válidas.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si en `MODO_PRUEBA` tomáramos los primeros `4000` pares (`pares[:4000]`) en vez de una muestra aleatoria?** Como `spa.txt` viene ordenado de frases más cortas a más largas (Celda #5), los primeros 4 000 pares serían solo frases de 1–2 palabras (*"Go."*, *"Hi."*), lo que daría una prueba completamente sesgada.
- **¿Qué pasa si decodificamos como `"ascii"` en lugar de `"utf-8"`?** Fallaría con `UnicodeDecodeError` en la primera frase española que tenga tilde (`á`, `é`), `ñ`, `¿` o `¡`.

---

## Celda de código #5 — Exploración de longitudes, correlación y orden del archivo Tatoeba (Celda 9 del notebook)

### ¿Qué hace esta celda en cristiano?
Cuenta las palabras de cada frase en inglés y español, imprime estadísticas y la [[correlacion-de-pearson|correlación de Pearson]] entre ambas longitudes, y dibuja 3 gráficos clave: el histograma de longitudes, el mapa 2D inglés vs. español y la media móvil a lo largo del archivo (revelando que el archivo viene ordenado de frases cortas a largas). Al final muestra las 3 frases más largas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def contar_palabras(texto):` | Función sencilla para estimar el largo en palabras separadas por espacios. |
| 2 | `    return len(texto.split())` | Divide por espacios en blanco y cuenta los trozos resultantes. |
| 5 | `tatoeba["palabras_en"] = tatoeba["ingles"].map(contar_palabras)` | Crea la columna con el número de palabras de cada frase en inglés. |
| 6 | `tatoeba["palabras_es"] = tatoeba["espanol"].map(contar_palabras)` | Crea la columna con el número de palabras de cada frase en español. |
| 7 | `print(tatoeba[["palabras_en", "palabras_es"]].describe(percentiles=[0.5, 0.9, 0.99]).round(2))` | Muestra media, desviación estándar, mediana, percentil 90, percentil 99 y máximo (vemos que 99% tiene ≤ 15 palabras, aunque el máximo roza 50). |
| 8 | `print("Correlación de longitudes inglés-español:", round(tatoeba["palabras_en"].corr(tatoeba["palabras_es"]), 3))` | Calcula la [[correlacion-de-pearson|correlación de Pearson]] entre largo en inglés y español (~0.86, confirmando alineación natural). |
| 10 | `figura, ejes = plt.subplots(1, 3, figsize=(17, 4))` | Prepara una fila con 3 subgráficos anchos. |
| 11 | `ejes[0].hist(tatoeba["palabras_en"], bins=range(0, 50), color=COLOR_AZUL, alpha=0.7, label="Inglés")` | Dibuja el [[histograma-y-boxplot|histograma]] de longitudes en inglés con barras de ancho 1 palabra. |
| 12 | `ejes[0].hist(tatoeba["palabras_es"], bins=range(0, 50), color=COLOR_NARANJA, alpha=0.7, label="Español")` | Superpone el histograma de longitudes en español (`alpha=0.7` da transparencia para ver ambos). |
| 13 | `ejes[0].set_title("Longitud de las frases (palabras)")` | Título del primer panel. |
| 14 | `ejes[0].set_xlabel("Palabras")` | Etiqueta del eje X. |
| 15 | `ejes[0].legend()` | Leyenda azul/naranja. |
| 16 | `ejes[1].hist2d(tatoeba["palabras_en"], tatoeba["palabras_es"], bins=[range(0, 30), range(0, 30)], cmap="Blues", cmin=1)` | Histograma 2D (mapa de densidad) de palabras en inglés vs. español; `cmin=1` deja en blanco las celdas con 0 pares. |
| 17 | `ejes[1].plot([0, 30], [0, 30], color="black", linestyle=":")` | Dibuja la diagonal `y = x` punteada como referencia de igual longitud entre ambos idiomas. |
| 18 | `ejes[1].set_title("Longitud inglés vs. español")` | Título del segundo panel. |
| 19 | `ejes[1].set_xlabel("Palabras en inglés")` | Etiqueta X. |
| 20 | `ejes[1].set_ylabel("Palabras en español")` | Etiqueta Y. |
| 21 | `# en qué orden se escribió el corpus: Tatoeba/Anki viene ordenado de frase corta a larga` | Comentario señalando el hallazgo crítico del tercer panel. |
| 22 | `ejes[2].plot(tatoeba["palabras_en"].rolling(500).mean().to_numpy(), color=COLOR_AZUL)` | Calcula y grafica la media móvil de los últimos 500 pares a lo largo del archivo: sube monótonamente de ~2 palabras al principio a ~15+ al final. |
| 23 | `ejes[2].set_title("Longitud media (inglés) a lo largo del archivo")` | Título del tercer panel. |
| 24 | `ejes[2].set_xlabel("Número de línea")` | Etiqueta X (índice de fila en `spa.txt`). |
| 25 | `plt.tight_layout()` | Ajusta espaciado entre los 3 gráficos. |
| 26 | `plt.show()` | Muestra la figura. |
| 28 | `print("\nFrases más largas:")` | Encabezado para inspeccionar los [[outliers|valores atípicos]] de longitud. |
| 29 | `for indice in tatoeba["palabras_en"].nlargest(3).index:` | Toma los índices de las 3 frases inglesas más largas del dataset. |
| 30 | `    print(" EN:", tatoeba.loc[indice, "ingles"][:200])` | Imprime los primeros 200 caracteres de la frase en inglés. |
| 31 | `    print(" ES:", tatoeba.loc[indice, "espanol"][:200])` | Imprime los primeros 200 caracteres de su traducción en español. |

### Conceptos y generalidades
- **Por qué mirar el orden del archivo:** el tercer gráfico demuestra que `spa.txt` NO está barajado; las frases cortas están al principio y las largas al final. Por eso en el split (Celda #7) es **obligatorio barajar** antes de partir 80/10/10.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si hiciéramos el split train/val/prueba tomando el primer 80% de filas del archivo sin barajar?** Entrenaríamos solo con frases cortas y evaluaríamos en validación/prueba solo con las frases más largas y complejas del corpus (cambio de distribución brutal que haría parecer que todos los modelos fallan).

---

## Celda de código #6 — Análisis de vocabulario, cola larga y conjugaciones en español (Celda 10 del notebook)

### ¿Qué hace esta celda en cristiano?
Cuenta cuántas palabras distintas tiene cada idioma en Tatoeba, qué porcentaje son palabras raras que aparecen una sola vez (*hapax legomena*), cuántas palabras hacen falta para cubrir el 95% del texto y cómo se dispersan las conjugaciones del verbo *"hablar"* en español. Todo esto justifica empíricamente por qué necesitamos [[tokenizacion-subword|tokenización subword (BPE)]].

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def palabras_minusculas(texto):` | Función auxiliar reutilizada también en SNLI para trocear texto en palabras y signos de puntuación en minúsculas. |
| 2 | `    return re.findall(r"\w+\|[^\w\s]", texto.lower())` | Expresión regular que extrae secuencias alfanuméricas (`\w+`) o signos de puntuación sueltos (`[^\w\s]`), ignorando espacios y pasando a minúsculas. |
| 5 | `conteo_en = Counter()` | Contador vacío para frecuencias de palabras en inglés. |
| 6 | `conteo_es = Counter()` | Contador vacío para frecuencias de palabras en español. |
| 7 | `for posicion in range(len(tatoeba)):` | Recorre todos los pares del corpus. |
| 8 | `    conteo_en.update(palabras_minusculas(tatoeba["ingles"].iloc[posicion]))` | Suma al contador inglés todas las palabras/signos de esa frase. |
| 9 | `    conteo_es.update(palabras_minusculas(tatoeba["espanol"].iloc[posicion]))` | Suma al contador español todas las palabras/signos de esa frase. |
| 11 | `for nombre, conteo in [("Inglés", conteo_en), ("Español", conteo_es)]:` | Analiza ambos idiomas con el mismo bloque. |
| 12 | `    una_vez = 0` | Contador de palabras que solo aparecen 1 vez en todo el dataset. |
| 13 | `    for palabra in conteo:` | Recorre el vocabulario único del idioma. |
| 14 | `        if conteo[palabra] == 1:` | Comprueba si esa palabra apareció exactamente una vez. |
| 15 | `            una_vez = una_vez + 1` | Incrementa el conteo de palabras únicas (*cola larga*). |
| 16 | `    print(nombre, "-> palabras distintas:", len(conteo), "\| aparecen una sola vez:", una_vez,` | Imprime el tamaño total del vocabulario por palabra (~13k EN vs ~26k ES) y cuántas salen solo 1 vez. |
| 17 | `          "(", round(una_vez / len(conteo) * 100, 1), "% )")` | Muestra el porcentaje de palabras de frecuencia 1 (casi la mitad del vocabulario español!). |
| 18 | `    print("   20 más frecuentes:", [p for p, c in conteo.most_common(20)])` | Imprime los 20 tokens más comunes (artículos, preposiciones, puntos, pronombres). |
| 20 | `# ¿cuántas palabras distintas hacen falta para cubrir el 95 % del texto?` | Comentario de la segunda métrica (ley de Zipf). |
| 21 | `for nombre, conteo in [("Inglés", conteo_en), ("Español", conteo_es)]:` | Recorre de nuevo inglés y español. |
| 22 | `    total = sum(conteo.values())` | Número total de ocurrencias de palabras en todo el corpus de ese idioma. |
| 23 | `    acumulado = 0` | Ocurrencias acumuladas conforme añadimos las palabras más frecuentes. |
| 24 | `    necesarias = 0` | Cuántas palabras distintas hemos añadido hasta ahora. |
| 25 | `    for palabra, cantidad in conteo.most_common():` | Recorre las palabras ordenadas de más frecuente a menos frecuente. |
| 26 | `        acumulado = acumulado + cantidad` | Suma las apariciones de esta palabra. |
| 27 | `        necesarias = necesarias + 1` | Suma 1 al tamaño del vocabulario necesario. |
| 28 | `        if acumulado / total >= 0.95:` | En cuanto cubrimos el 95% de todas las apariciones del texto... |
| 29 | `            break` | Detiene el bucle. |
| 30 | `    print(nombre, "-> palabras necesarias para cubrir el 95 % del texto:", necesarias)` | Muestra el contraste: inglés necesita ~2 061 palabras, mientras español necesita ~5 544 (más del doble por su riqueza morfológica). |
| 32 | `ejemplos_flexion = ["habla", "hablo", "hablamos", "hablaron", "hablaba", "hablará"]` | Lista de 6 conjugaciones del mismo verbo *"hablar"*. |
| 33 | `print("\nFormas del verbo 'hablar' en español:", {palabra: conteo_es[palabra] for palabra in ejemplos_flexion})` | Muestra cuántas veces aparece cada forma: en un vocabulario por palabras completas, el modelo tendría que aprender un embedding independiente para cada conjugación y vería muchas muy pocas veces. |

### Conceptos y generalidades
- **Morfología rica y cola larga:** en español el vocabulario por palabras es el doble que en inglés (26k vs 13k) y ~45% de las palabras salen solo una vez. Con [[tokenizacion|tokenización]] por palabras tendríamos matrices de embedding gigantescas o miles de `[UNK]`. Por eso pasamos a [[tokenizacion-subword|BPE]].

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si usáramos tokenización por palabras completas con vocabulario de 8 000 en vez de BPE de 8 000?** En inglés cubriríamos bien el texto, pero en español miles de conjugaciones verbales raras (p. ej. *"hablaríamos"*, *"supermercado"*) se convertirían en `[UNK]` y el modelo nunca podría generarlas correctamente al traducir.

---

## Celda de código #7 — Normalización Unicode, deduplicación y split por frase inglesa (Celda 13 del notebook)

### ¿Qué hace esta celda en cristiano?
Limpia las frases (normalización Unicode NFC, minúsculas, espacios simples), elimina los pares duplicados que aparezcan tras esa limpieza y realiza la división 80% entrenamiento / 10% validación / 10% prueba **agrupando por frase inglesa única**, para evitar [[fuga-de-informacion|fuga de información]] entre train y prueba.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def normalizar(texto):` | Función de limpieza uniforme para ambos idiomas. |
| 2 | `    texto = unicodedata.normalize("NFC", texto).lower()` | Convierte secuencias Unicode equivalentes a forma compuesta estándar NFC (`a` + `´` → `á` en un solo carácter) y pasa todo a minúsculas. |
| 3 | `    return " ".join(texto.split())` | Colapsa espacios dobles, tabuladores o espacios al borde en un único espacio simple entre palabras. |
| 6 | `tatoeba["en"] = tatoeba["ingles"].map(normalizar)` | Aplica la normalización a la columna inglesa y la guarda en `"en"`. |
| 7 | `tatoeba["es"] = tatoeba["espanol"].map(normalizar)` | Aplica la normalización a la columna española y la guarda en `"es"`. |
| 8 | `antes = len(tatoeba)` | Guarda el conteo previo para reportar cuántos duplicados exactos surgieron tras pasar a minúsculas/NFC. |
| 9 | `tatoeba = tatoeba.drop_duplicates(subset=["en", "es"]).reset_index(drop=True)` | Elimina pares `(en, es)` repetidos tras normalizar y renumera el índice `0..N-1`. |
| 10 | `print("Pares tras normalizar y quitar repetidos:", len(tatoeba), "(se quitaron", antes - len(tatoeba), ")")` | Imprime cuántos pares quedaron y cuántos duplicados se eliminaron. |
| 12 | `# división por frase en inglés: todas las traducciones de una frase quedan en el mismo conjunto` | Comentario clave sobre [[division-por-grupos|división por grupos]]. |
| 13 | `frases_en = np.array(list(tatoeba["en"].unique()), dtype=object)` | Extrae el listado de frases inglesas **únicas** como arreglo de objetos Python (strings). |
| 14 | `generador_numpy = np.random.RandomState(SEMILLA)` | Crea generador reproducible para barajar las frases únicas. |
| 15 | `generador_numpy.shuffle(frases_en)` | Mezcla las frases inglesas *in-place* (indispensable porque `spa.txt` venía ordenado de cortas a largas). |
| 16 | `fin_train = int(len(frases_en) * 0.8)` | Índice de corte del 80% para entrenamiento. |
| 17 | `fin_val = int(len(frases_en) * 0.9)` | Índice de corte del siguiente 10% (80%–90%) para validación; el 10% restante será prueba. |
| 18 | `conjunto_de_frase = {}` | Diccionario que mapeará cada frase inglesa única a `"train"`, `"val"` o `"prueba"`. |
| 19 | `for posicion in range(len(frases_en)):` | Recorre las frases ya barajadas. |
| 20 | `    if posicion < fin_train:` | Primer 80% → entrenamiento. |
| 21 | `        conjunto_de_frase[frases_en[posicion]] = "train"` | Asigna la etiqueta `"train"`. |
| 22 | `    elif posicion < fin_val:` | Siguiente 10% → validación. |
| 23 | `        conjunto_de_frase[frases_en[posicion]] = "val"` | Asigna `"val"`. |
| 24 | `    else:` | Último 10% → prueba. |
| 25 | `        conjunto_de_frase[frases_en[posicion]] = "prueba"` | Asigna `"prueba"`. |
| 26 | `tatoeba["conjunto"] = tatoeba["en"].map(conjunto_de_frase)` | Asigna el conjunto a cada fila del DataFrame: así **todas** las traducciones de una misma frase inglesa caen juntas en el mismo split. |
| 27 | `print(tatoeba["conjunto"].value_counts())` | Imprime cuántos pares (filas) quedaron en `train`, `val` y `prueba`. |

### Conceptos y generalidades
- **[[division-por-grupos]] y [[fuga-de-informacion]]:** idéntica idea a dividir por paciente en medicina; aquí el "grupo" es la frase en inglés.
- **Normalización NFC:** evita que dos `"á"` visualmente idénticas tengan códigos Unicode distintos y rompan los tokens o duplicados.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si hacemos un `train_test_split` aleatorio por filas en vez de por frase inglesa única?** Como 12 448 frases tienen múltiples traducciones, la frase *"i'm tired."* aparecería en `train` con *"estoy cansado."* y en `prueba` con *"estoy cansada."*. El modelo memorizaría la frase inglesa y el BLEU de prueba saldría artificialmente inflado por **fuga de datos**.
- **¿Qué pasa si no pasamos a minúsculas (`.lower()`)?** `"The"` y `"the"` ocuparían dos espacios distintos en el vocabulario y tendrían embeddings separados, desperdiciando capacidad en un corpus de ~100k frases.

---

## Celda de código #8 — Entrenamiento de tokenizadores subword BPE (Celda 14 del notebook)

### ¿Qué hace esta celda en cristiano?
Entrena dos [[tokenizacion-subword|tokenizadores BPE]] independientes (uno para inglés y otro para español) de 8 000 piezas cada uno usando **exclusivamente** el conjunto de entrenamiento, reservando los IDs `0, 1, 2, 3` para `[PAD]`, `[UNK]`, `[BOS]` y `[EOS]`, y mostrando ejemplos de cómo divide palabras compuestas y verbos conjugados.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `TAMANO_VOCABULARIO_TRADUCCION = 1000 if MODO_PRUEBA else 8000` | Fija el tamaño del vocabulario BPE por idioma: 8 000 piezas en modo real (1 000 en modo prueba). |
| 2 | `ESPECIALES = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]` | Lista ordenada de los 4 tokens especiales; su posición en esta lista define sus IDs numéricos. |
| 3 | `ID_PAD, ID_UNK, ID_BOS, ID_EOS = 0, 1, 2, 3` | Constantes enteras para referenciar sin "números mágicos" el relleno (`0`), desconocido (`1`), inicio de frase (`2`) y fin de frase (`3`). |
| 6 | `def entrenar_tokenizador_bpe(textos, tamano_vocabulario):` | Función que crea y entrena un tokenizador BPE con la librería `tokenizers` de Hugging Face. |
| 7 | `    tokenizador = Tokenizer(models.BPE(unk_token="[UNK]"))` | Inicializa el modelo BPE (*Byte-Pair Encoding*) indicando que cualquier carácter nunca visto se mapee a `[UNK]`. |
| 8 | `    tokenizador.pre_tokenizer = pre_tokenizers.Metaspace()` | Sustituye cada espacio por el carácter especial `▁` pegado al inicio de la palabra siguiente (`" voy"` → `"▁voy"`), igual que SentencePiece, para conservar fronteras exactas de palabra. |
| 9 | `    tokenizador.decoder = decoders.Metaspace()` | Configura el decodificador inverso: al volver de piezas a texto humano, pega los subwords y convierte `▁` de vuelta a espacio. |
| 10 | `    entrenador = trainers.BpeTrainer(vocab_size=tamano_vocabulario, special_tokens=ESPECIALES, min_frequency=2)` | Define el algoritmo de entrenamiento: parte de caracteres individuales y fusiona iterativamente el par adyacente más frecuente hasta llegar a `tamano_vocabulario` piezas (solo fusiona pares que aparezcan al menos 2 veces). |
| 11 | `    tokenizador.train_from_iterator(textos, entrenador)` | Ejecuta el entrenamiento del BPE recorriendo las frases proporcionadas. |
| 12 | `    return tokenizador` | Devuelve el tokenizador listo para codificar y decodificar. |
| 15 | `tatoeba_train = tatoeba[tatoeba["conjunto"] == "train"]` | Filtra **exclusivamente** las filas de entrenamiento (nunca `val` ni `prueba`, respetando [[fit-y-transform]] sin fuga). |
| 16 | `tokenizador_en = entrenar_tokenizador_bpe(list(tatoeba_train["en"]), TAMANO_VOCABULARIO_TRADUCCION)` | Entrena el tokenizador BPE del idioma fuente (inglés). |
| 17 | `tokenizador_es = entrenar_tokenizador_bpe(list(tatoeba_train["es"]), TAMANO_VOCABULARIO_TRADUCCION)` | Entrena el tokenizador BPE del idioma destino (español). |
| 18 | `print("Vocabulario BPE inglés:", tokenizador_en.get_vocab_size(), "\| español:", tokenizador_es.get_vocab_size())` | Confirma el tamaño final de ambos vocabularios (8 000 cada uno). |
| 19 | `print("IDs especiales:", [tokenizador_es.token_to_id(t) for t in ESPECIALES])` | Verifica que `[PAD]=0`, `[UNK]=1`, `[BOS]=2`, `[EOS]=3` efectivamente recibieron esos IDs. |
| 21 | `for frase in ["i'm going to the supermarket tomorrow.", "they didn't understand the question."]:` | Prueba el tokenizador inglés con dos frases de ejemplo. |
| 22 | `    print("\nEN:", frase, "->", tokenizador_en.encode(frase).tokens)` | Imprime las piezas subword resultantes en inglés. |
| 23 | `for frase in ["mañana voy a ir al supermercado.", "ellos no entendieron la pregunta.", "hablaríamos con ustedes."]:` | Prueba el tokenizador español con palabras compuestas y verbos conjugados. |
| 24 | `    print("ES:", frase, "->", tokenizador_es.encode(frase).tokens)` | Muestra cómo parte `"hablaríamos"` en `['▁hablar', 'ía', 'mos']`: raíz + desinencia aprendidas automáticamente. |

### Conceptos y generalidades
- **[[tokenizacion-subword]] (BPE) y `Metaspace`:** equilibra vocabulario compacto (8k en vez de 26k) con secuencias cortas (~1.1–1.2 piezas por palabra), sin perder reversibilidad gracias al símbolo `▁`.
- **[[fit-y-transform]]:** el tokenizador se ajusta solo con `train`; luego se aplica a `val` y `prueba`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si entrenamos el BPE con `tatoeba` completo (incluyendo `prueba`)?** Habría [[fuga-de-informacion|fuga de información]] leve: palabras exclusivas del conjunto de prueba entrarían en las fusiones del vocabulario.
- **¿Qué pasa si omitimos `decoders.Metaspace()`?** Al llamar `tokenizador_es.decode(ids)` en la Celda #14, las traducciones saldrían llenas de símbolos `▁` pegados (`"▁voy▁al▁supermercado."`) y el puntaje BLEU se desplomaría porque los tokens ya no coincidirían con el español real.
- **¿Qué pasa si cambiamos el orden de `ESPECIALES` poniendo `"[BOS]"` primero en vez de `"[PAD]"`?** Entonces `ID_PAD` dejaría de ser `0`, rompiendo `np.zeros(...)`, `mascara = fuente != 0` y `CrossEntropyLoss(ignore_index=0)` en todo el resto del notebook.

---

## Celda de código #9 — Conteo de piezas, filtrado por largo máximo y preparación de teacher forcing (Celda 15 del notebook)

### ¿Qué hace esta celda en cristiano?
Codifica todo el corpus a listas de IDs BPE, inspecciona la distribución de longitudes en piezas, descarta el diminuto 0.06% de pares que superan `LARGO_MAXIMO = 32`, y construye las tres matrices numéricas por split (`fuente`, `destino_entrada` con `[BOS]` al inicio y `destino_salida` con `[EOS]` al final) listas para entrenar con [[teacher-forcing|teacher forcing]].

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `largos_en = []` | Lista para guardar cuántas piezas BPE tiene cada frase inglesa. |
| 2 | `largos_es = []` | Lista para guardar cuántas piezas BPE tendrá cada frase española (incluyendo `[BOS]` o `[EOS]`). |
| 3 | `ids_en = []` | Lista de secuencias de IDs enteros en inglés. |
| 4 | `ids_es = []` | Lista de secuencias de IDs enteros en español. |
| 5 | `for codificado in tokenizador_en.encode_batch(list(tatoeba["en"])):` | Codifica en bloque (en paralelo en Rust, rapidísimo) todas las frases inglesas. |
| 6 | `    ids_en.append(codificado.ids)` | Guarda la lista de enteros de cada frase inglesa. |
| 7 | `    largos_en.append(len(codificado.ids))` | Guarda su longitud en piezas. |
| 8 | `for codificado in tokenizador_es.encode_batch(list(tatoeba["es"])):` | Codifica en bloque todas las frases españolas. |
| 9 | `    ids_es.append(codificado.ids)` | Guarda los IDs en español. |
| 10 | `    largos_es.append(len(codificado.ids) + 1)` | Suma `+1` al largo español porque `destino_entrada` llevará `[BOS]` delante y `destino_salida` llevará `[EOS]` detrás. |
| 11 | `tatoeba["piezas_en"] = largos_en` | Añade columna de piezas inglesas al DataFrame. |
| 12 | `tatoeba["piezas_es"] = largos_es` | Añade columna de piezas españolas al DataFrame. |
| 13 | `print("Piezas BPE por frase:")` | Encabezado de estadísticas. |
| 14 | `print(tatoeba[["piezas_en", "piezas_es"]].describe(percentiles=[0.5, 0.9, 0.99, 0.999]).round(2))` | Imprime percentiles hasta 99.9% para elegir un `LARGO_MAXIMO` justificado con datos. |
| 15 | `print("Piezas por palabra -> inglés:", round(tatoeba["piezas_en"].sum() / tatoeba["palabras_en"].sum(), 2),` | Calcula la fertilidad del tokenizador inglés (~1.08 piezas por palabra: casi 1 a 1). |
| 16 | `      "\| español:", round((tatoeba["piezas_es"] - 1).sum() / tatoeba["palabras_es"].sum(), 2))` | Calcula la fertilidad en español restando el token especial (~1.18 piezas por palabra). |
| 18 | `LARGO_MAXIMO = 32` | Fija el tope máximo de longitud de secuencia en 32 piezas (cubre el 99.94% del dataset). |
| 19 | `cabe = (tatoeba["piezas_en"] <= LARGO_MAXIMO) & (tatoeba["piezas_es"] <= LARGO_MAXIMO)` | Máscara booleana de los pares que caben íntegros en 32 piezas en ambos idiomas (evita truncar traducciones a mitad de frase). |
| 20 | `print("\nPares que superan", LARGO_MAXIMO, "piezas (se descartan):", (~cabe).sum(),` | Imprime cuántos pares extremos se descartan (~69 de 118k). |
| 21 | `      "(", round((~cabe).mean() * 100, 2), "% )")` | Imprime el porcentaje descartado (~0.06%). |
| 24 | `def rellenar(lista_ids, prefijo, sufijo):` | Empaqueta una lista de secuencias de largo variable en una matriz rectangular fija con [[padding-de-secuencias|padding al final]]. |
| 25 | `    matriz = np.zeros((len(lista_ids), LARGO_MAXIMO), dtype="int64")` | Crea matriz llena de `0` (`[PAD]`) de forma `(N, 32)` en enteros de 64 bits. |
| 26 | `    for fila in range(len(lista_ids)):` | Recorre cada frase. |
| 27 | `        secuencia = prefijo + lista_ids[fila] + sufijo` | Pega el prefijo opcional (`[ID_BOS]`) y el sufijo opcional (`[ID_EOS]`). |
| 28 | `        matriz[fila, :len(secuencia)] = secuencia` | Copia los tokens al principio de la fila, dejando los ceros de `[PAD]` al final (*post-padding*). |
| 29 | `    return matriz` | Devuelve la matriz lista para PyTorch. |
| 32 | `datos_traduccion = {}` | Diccionario que guardará las matrices separadas por `"train"`, `"val"` y `"prueba"`. |
| 33 | `for conjunto in ["train", "val", "prueba"]:` | Procesa los tres splits con exactamente la misma lógica. |
| 34 | `    posiciones = np.where((tatoeba["conjunto"] == conjunto) & cabe)[0]` | Obtiene los índices numéricos de las filas que pertenecen a ese split **y** caben en 32 piezas. |
| 35 | `    fuente = rellenar([ids_en[i] for i in posiciones], [], [])` | Matriz de entrada del encoder (inglés sin `[BOS]` ni `[EOS]`). |
| 36 | `    destino_entrada = rellenar([ids_es[i] for i in posiciones], [ID_BOS], [])` | **Entrada del decoder (teacher forcing):** `[BOS], y_1, y_2, ..., y_n, [PAD]...` |
| 37 | `    destino_salida = rellenar([ids_es[i] for i in posiciones], [], [ID_EOS])` | **Objetivo del decoder:** `y_1, y_2, ..., y_n, [EOS], [PAD]...` (exactamente desplazado 1 paso a la izquierda respecto a `destino_entrada`). |
| 38 | `    datos_traduccion[conjunto] = (fuente, destino_entrada, destino_salida, posiciones)` | Guarda la tupla completa incluyendo `posiciones` para poder rastrear luego los textos originales. |
| 39 | `    print(conjunto, "-> fuente", fuente.shape, "\| destino", destino_entrada.shape)` | Imprime las dimensiones de las matrices creadas para cada conjunto. |
| 41 | `fuente, destino_entrada, destino_salida, _ = datos_traduccion["train"]` | Extrae las matrices de entrenamiento para mostrar un ejemplo concreto. |
| 42 | `print("\nEjemplo:", tatoeba.loc[datos_traduccion["train"][3][0], ["en", "es"]].tolist())` | Muestra el texto real en inglés y español del primer par de entrenamiento. |
| 43 | `print("fuente          :", fuente[0][:14])` | Imprime los primeros 14 IDs del inglés. |
| 44 | `print("destino entrada :", destino_entrada[0][:14], "<- empieza con [BOS]=2")` | Muestra visualmente cómo arranca en `2` (`[BOS]`). |
| 45 | `print("destino salida  :", destino_salida[0][:14], "<- el mismo corrido un paso, termina con [EOS]=3")` | Muestra cómo está corrido un paso y termina en `3` (`[EOS]`), haciendo obvio qué predice cada posición. |

### Conceptos y generalidades
- **[[teacher-forcing]] alineado por desplazamiento:** si `destino_entrada` es `[[BOS], ve, .]` y `destino_salida` es `[ve, ., [EOS]]`, en la posición `t` el decodificador ve los tokens reales hasta `t` y aprende a predecir el token `t+1`.
- **Padding al final (*post-padding*) vs. al inicio:** en la Práctica 5 se rellenaba al inicio porque una RNN sin `pack_padded_sequence` tomaba el último paso; aquí usamos explícitamente `pack_padded_sequence` (en GRU) y máscaras de relleno (en atención/Transformer), así que rellenar al final es más limpio y permite el recorte dinámico `[:, :largo_real]`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si NO corremos un paso `destino_salida` y entrenamos con `destino_entrada == destino_salida`?** El decodificador aprendería la función identidad trivial (copiar la palabra actual en vez de predecir la siguiente): sacaría 99.9% de exactitud en entrenamiento y en inferencia repetiría `[BOS]` o la misma palabra infinitamente.
- **¿Qué pasa si en vez de descartar el 0.06% de frases > 32 piezas las truncáramos a la mitad?** En traducción, truncar una frase española a la mitad le quitaría el `[EOS]` y dejaría la mitad del significado inglés sin equivalente en español, enseñándole al modelo traducciones incompletas y a no terminar con `[EOS]`.
- **¿Qué pasa si rellenamos al principio (pre-padding) manteniendo `largo_real` y `destino[:, 0] = ID_BOS`?** Se romperían tanto `largo_real` (el último token no-cero sería siempre la columna 31, anulando la aceleración) como la convención de que `[BOS]` va en la posición `0`.

---

## Celda de código #10 — Referencias múltiples de prueba y visualización de máscaras (Celda 16 del notebook)

### ¿Qué hace esta celda en cristiano?
Prepara el conjunto de prueba de traducción para `sacrebleu` agrupando **todas** las traducciones españolas válidas de cada frase inglesa única (para evaluar justamente sin castigar sinónimos válidos). En la segunda mitad dibuja un diagrama visual de las dos [[mascaras-de-atencion|máscaras de atención]]: la máscara de padding (6 frases reales) y la máscara causal triangular inferior del decodificador.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# referencias de prueba: cada frase inglesa distinta se traduce una vez y se compara con TODAS sus traducciones` | Comentario que resume el objetivo de la primera mitad. |
| 2 | `posiciones_prueba = datos_traduccion["prueba"][3]` | Recupera los índices del DataFrame `tatoeba` correspondientes a los pares de prueba válidos (≤ 32 piezas). |
| 3 | `referencias_de_frase = {}` | Diccionario `frase_en -> [trad_es_1, trad_es_2, ...]`. |
| 4 | `orden_frases = []` | Lista ordenada de frases inglesas únicas de prueba (garantiza correspondencia 1 a 1 con las filas de `X_prueba_fuente`). |
| 5 | `for posicion in posiciones_prueba:` | Recorre cada par del conjunto de prueba. |
| 6 | `    frase = tatoeba["en"].iloc[posicion]` | Toma la frase en inglés. |
| 7 | `    if frase not in referencias_de_frase:` | Si es la primera vez que vemos esta frase inglesa... |
| 8 | `        referencias_de_frase[frase] = []` | Crea su lista vacía de traducciones válidas. |
| 9 | `        orden_frases.append(frase)` | La registra en el orden de traducción. |
| 10 | `    referencias_de_frase[frase].append(tatoeba["es"].iloc[posicion])` | Añade esta traducción española válida a la lista de referencias de esa frase. |
| 12 | `X_prueba_fuente = rellenar([tokenizador_en.encode(frase).ids for frase in orden_frases], [], [])` | Tokeniza y rellena a 32 las frases inglesas **únicas** de prueba: así cada frase se traduce una sola vez. |
| 13 | `maximo_referencias = 0` | Variable para encontrar cuál es el máximo número de referencias que tiene alguna frase en prueba. |
| 14 | `for frase in orden_frases:` | Recorre las frases únicas. |
| 15 | `    maximo_referencias = max(maximo_referencias, len(referencias_de_frase[frase]))` | Actualiza el máximo de referencias. |
| 16 | `referencias_prueba = []` | Lista de listas con el formato exacto que exige `sacrebleu`: `M` listas (una por "traductor/columna"), cada una de largo `N_frases`. |
| 17 | `for columna in range(maximo_referencias):` | Construye cada "columna" de referencias `0..maximo_referencias-1`. |
| 18 | `    lista = []` | Lista de referencias de la columna actual. |
| 19 | `    for frase in orden_frases:` | Para cada frase inglesa... |
| 20 | `        referencias = referencias_de_frase[frase]` | Toma todas sus referencias españolas. |
| 21 | `        lista.append(referencias[columna] if columna < len(referencias) else referencias[0])` | Si tiene referencia en esa columna la usa; si tiene menos referencias que el máximo, repite la primera (`referencias[0]`), porque en `sacrebleu` repetir una referencia idéntica no cambia el conteo máximo de n-gramas ni el puntaje BLEU. |
| 22 | `    referencias_prueba.append(lista)` | Agrega esta columna al listado de referencias. |
| 23 | `palabras_fuente_prueba = np.array([contar_palabras(frase) for frase in orden_frases])` | Guarda la longitud en palabras de cada frase inglesa de prueba para el gráfico posterior de BLEU por longitud (Celda #15). |
| 24 | `print("Frases de prueba a traducir:", len(orden_frases), "\| máximo de referencias por frase:", maximo_referencias)` | Informa cuántas frases únicas se traducirán (~10 286) y el máximo de referencias por frase. |
| 26 | `# máscaras de un lote pequeño, para ver qué recibe la atención` | Comentario para la visualización pedagógica. |
| 27 | `mascara_padding = datos_traduccion["train"][0][:6] != 0` | Toma las primeras 6 frases de entrenamiento y crea matriz booleana `(6, 32)` con `True` en tokens reales y `False` en `[PAD]`. |
| 28 | `pasos = 10` | Tamaño de ejemplo `10×10` para dibujar la máscara causal. |
| 29 | `mascara_causal = np.tril(np.ones((pasos, pasos), dtype=bool))` | Matriz triangular inferior (`tril`) de unos: `True` (azul) = permitido ver (posiciones `0..i`); `False` (blanco) = futuro prohibido. |
| 30 | `figura, ejes = plt.subplots(1, 2, figsize=(13, 3.5))` | Figura de dos paneles lado a lado. |
| 31 | `ejes[0].imshow(mascara_padding, cmap="Blues", aspect="auto")` | Dibuja la máscara de relleno: azul = palabra real, blanco = relleno. |
| 32 | `ejes[0].set_title("Máscara de padding (6 frases): azul = token real")` | Título del panel izquierdo. |
| 33 | `ejes[0].set_xlabel("Posición")` | Eje X: posición `0..31`. |
| 34 | `ejes[0].set_ylabel("Frase")` | Eje Y: índice de frase `0..5`. |
| 35 | `ejes[1].imshow(mascara_causal, cmap="Blues")` | Dibuja el triángulo inferior de la máscara causal. |
| 36 | `ejes[1].set_title("Máscara causal del decoder: la fila i solo ve hasta la columna i")` | Título del panel derecho explicando la regla causal. |
| 37 | `ejes[1].set_xlabel("Posición que se mira")` | Eje X: columnas (Keys). |
| 38 | `ejes[1].set_ylabel("Posición que predice")` | Eje Y: filas (Queries). |
| 39 | `plt.tight_layout()` | Ajusta márgenes. |
| 40 | `plt.show()` | Muestra la figura. |

### Conceptos y generalidades
- **[[bleu]] con múltiples referencias:** si el modelo traduce *"i'm tired."* como *"estoy cansada."* y solo comparáramos contra *"estoy cansado."*, BLEU lo penalizaría injustamente. Al pasarle todas las referencias válidas en `referencias_prueba`, BLEU toma la mejor coincidencia disponible.
- **¡Ojo con `tril` vs `triu`!** Aquí graficamos `np.tril` (azul = lo que **SÍ** se ve) porque es intuitivo para humanos; dentro del código de PyTorch (Celda #2 línea 70) se usa `torch.triu(..., diagonal=1)` porque PyTorch espera `True` en lo que **NO** se debe ver.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si evaluáramos BLEU solo contra una única referencia por frase en vez de todas?** El BLEU de los 3 modelos bajaría artificialmente varios puntos porque muchas traducciones correctas en español (distinto género, tuteo/ustedeo) contarían como errores.
- **¿Qué pasa si en la línea 21 rellenáramos las columnas faltantes con cadena vacía `""` en vez de `referencias[0]`?** ¡Cuidado! En `sacrebleu`, una referencia vacía `""` alteraría el cálculo de la longitud de referencia más cercana (*brevity penalty*) o sería tratada como una referencia de 0 palabras, distorsionando el BLEU. Repetir `referencias[0]` es la forma estándar y neutra en `sacrebleu`.

---

## Celda de código #11 — Definición de las 3 arquitecturas de traducción: Seq2Seq, Bahdanau y Transformer (Celda 18 del notebook)

### ¿Qué hace esta celda en cristiano?
Define los hiperparámetros de traducción y las clases de los tres modelos que compiten en Tatoeba: `Seq2SeqTorch(con_atencion=False)` ([[seq2seq|Seq2Seq]] [[gru|GRU]] clásico con cuello de botella), `Seq2SeqTorch(con_atencion=True)` (añadiendo [[mecanismo-de-atencion|atención aditiva de Bahdanau]] vectorizada) y `TransformerTorch` ([[transformer|Transformer]] encoder–decoder de 3+3 capas y 4 cabezas). Finalmente imprime los parámetros de cada uno.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `DIMENSION_TRADUCCION = 256` | Dimensión compartida `d_model` (embedding y estado oculto) de los tres modelos para que la comparación sea justa. |
| 2 | `CABEZAS = 4` | Número de cabezas de atención del Transformer (`256 / 4 = 64` dimensiones por cabeza). |
| 3 | `CAPAS_TRADUCCION = 3` | Número de bloques apilados en el encoder (3) y en el decoder (3) del Transformer. |
| 4 | `DIMENSION_FF_TRADUCCION = 512` | Dimensión oculta intermedia de la red *feed-forward* dentro de cada bloque Transformer. |
| 5 | `VOCAB_EN = tokenizador_en.get_vocab_size()` | Tamaño del vocabulario inglés (`8000` en modo real). |
| 6 | `VOCAB_ES = tokenizador_es.get_vocab_size()` | Tamaño del vocabulario español (`8000` en modo real). |
| 7 | `MODELOS_TRADUCCION = ["Seq2Seq", "Seq2Seq + atención", "Transformer"]` | Lista ordenada de nombres de los 3 modelos de la Parte A. |
| 8 | `COLORES_TRADUCCION = {"Seq2Seq": COLOR_GRIS, "Seq2Seq + atención": COLOR_AZUL, "Transformer": COLOR_NARANJA}` | Mapa de colores consistente para todas las gráficas de Tatoeba. |
| 11 | `class Seq2SeqTorch(nn.Module):` | Clase única que implementa tanto Seq2Seq sin atención como Seq2Seq + atención Bahdanau según la bandera `con_atencion`. |
| 12 | `    def __init__(self, con_atencion):` | Constructor que recibe `True` o `False`. |
| 13 | `        super().__init__()` | Inicializa `nn.Module`. |
| 14 | `        self.con_atencion = con_atencion` | Guarda si este modelo usará atención. |
| 15 | `        self.embedding_fuente = nn.Embedding(VOCAB_EN, DIMENSION_TRADUCCION)` | Embeddings de entrada para tokens en inglés (`8000 × 256` ≈ 2.05 M parámetros). |
| 16 | `        self.codificador = nn.GRU(DIMENSION_TRADUCCION, DIMENSION_TRADUCCION, batch_first=True)` | Red recurrente [[gru|GRU]] que lee la frase inglesa y produce estados ocultos de 256 dimensiones. |
| 17 | `        self.embedding_destino = nn.Embedding(VOCAB_ES, DIMENSION_TRADUCCION)` | Embeddings de entrada para los tokens españoles que entran al decodificador (`8000 × 256`). |
| 18 | `        self.decodificador = nn.GRU(DIMENSION_TRADUCCION, DIMENSION_TRADUCCION, batch_first=True)` | Red GRU que genera la secuencia en español partiendo del último estado del codificador. |
| 19 | `        if con_atencion:` | Solo si la atención Bahdanau está activada crea las 4 capas adicionales (+0.26 M parámetros, apenas +4%). |
| 20 | `            self.W_q = nn.Linear(DIMENSION_TRADUCCION, DIMENSION_TRADUCCION, bias=False)` | Proyección lineal $W_q$ sobre el estado del decodificador (consulta / *query*). |
| 21 | `            self.W_k = nn.Linear(DIMENSION_TRADUCCION, DIMENSION_TRADUCCION, bias=False)` | Proyección lineal $W_k$ sobre los estados del codificador (claves / *keys*). |
| 22 | `            self.v = nn.Linear(DIMENSION_TRADUCCION, 1, bias=False)` | Vector de puntuación $v$ que reduce el vector `tanh(Wq·s + Wk·h)` de 256 números a un único puntaje escalar de compatibilidad. |
| 23 | `            self.combinar = nn.Linear(2 * DIMENSION_TRADUCCION, DIMENSION_TRADUCCION)` | Capa que fusiona la concatenación `[estado_decodificador (256), contexto (256)]` (512 números) de vuelta a 256. |
| 24 | `        self.salida = nn.Linear(DIMENSION_TRADUCCION, VOCAB_ES)` | Capa clasificadora final que produce los 8 000 logits sobre el vocabulario español en cada paso. |
| 25 | `        self.pesos_atencion = None` | Almacén para guardar el último mapa de atención y graficarlo luego. |
| 27 | `    def forward(self, fuente, destino):` | Paso hacia adelante: `fuente` `(lote, S)` en inglés, `destino` `(lote, T)` en español (`[BOS] + ...`). |
| 28 | `        mascara_fuente = fuente != 0` | Máscara booleana `(lote, S)` con `True` en tokens ingleses reales y `False` en `[PAD]`. |
| 29 | `        largos = mascara_fuente.sum(dim=1).cpu()` | Cuenta cuántos tokens reales tiene cada frase inglesa del lote y lo pasa a CPU (requisito de `pack_padded_sequence` en PyTorch). |
| 30 | `        # pack_padded_sequence: la GRU se detiene en el último token real de cada frase (ignora el relleno)` | Comentario que explica por qué se empaqueta la secuencia antes de pasarla a la GRU. |
| 31 | `        empaquetado = nn.utils.rnn.pack_padded_sequence(self.embedding_fuente(fuente), largos, batch_first=True,` | Empaqueta las secuencias eliminando físicamente los pasos de relleno para que la GRU se detenga exactamente en la última palabra real de cada frase... |
| 32 | `                                                        enforce_sorted=False)` | ...`enforce_sorted=False` evita tener que ordenar manualmente el lote de la frase más larga a la más corta. |
| 33 | `        estados_codificador, ultimo_estado = self.codificador(empaquetado)` | La GRU lee el inglés: `estados_codificador` tiene el estado de cada palabra; `ultimo_estado` `(1, lote, 256)` es el estado final real (el famoso cuello de botella si no hay atención). |
| 34 | `        estados_codificador, _ = nn.utils.rnn.pad_packed_sequence(estados_codificador, batch_first=True,` | Desempaqueta de nuevo los estados de cada palabra inglesa a un tensor rectangular `(lote, S, 256)` para poder calcular atención sobre ellos... |
| 35 | `                                                                  total_length=fuente.shape[1])` | ...garantizando que el ancho `S` coincida exactamente con `mascara_fuente.shape[1]`. |
| 36 | `        salida_decodificador, _ = self.decodificador(self.embedding_destino(destino), ultimo_estado)` | La GRU decodificadora procesa toda la secuencia `destino` de golpe en C++/CUDA inicializada con `ultimo_estado`, dando `(lote, T, 256)`. |
| 37 | `        if self.con_atencion:` | Si es el modelo con atención, mejora `salida_decodificador` consultando todos los `estados_codificador`. |
| 38 | `            consulta = self.W_q(salida_decodificador)[:, :, None, :]` | Proyecta las `T` salidas del decoder y añade un eje unitario → forma `(lote, T, 1, 256)` para hacer *broadcasting*. |
| 39 | `            claves = self.W_k(estados_codificador)[:, None, :, :]` | Proyecta los `S` estados del encoder y añade eje unitario → forma `(lote, 1, S, 256)`. |
| 40 | `            puntajes = self.v(torch.tanh(consulta + claves)).squeeze(-1)` | **Fórmula aditiva de Bahdanau:** `consulta + claves` suma cada paso `t` con cada palabra `s` `(lote, T, S, 256)`, pasa por `tanh` y por `v`, y `squeeze(-1)` deja los puntajes `(lote, T, S)`. |
| 41 | `            puntajes = puntajes.masked_fill(~mascara_fuente[:, None, :], -1e9)` | Pone `-1 000 000 000` en las posiciones inglesas que son `[PAD]` (`~mascara_fuente`) para que `softmax` les asigne probabilidad `0.0`. |
| 42 | `            pesos = torch.softmax(puntajes, dim=-1)` | Convierte los puntajes sobre el eje `S` (`dim=-1`) en pesos de atención que suman `1.0` para cada paso `t` del decodificador. |
| 43 | `            self.pesos_atencion = pesos.detach()` | Guarda los pesos `(lote, T, S)` desconectados del grafo para dibujar los mapas de alineación. |
| 44 | `            contexto = torch.bmm(pesos, estados_codificador)` | Multiplicación de matrices por lote (`(lote, T, S) @ (lote, S, 256)` → `(lote, T, 256)`): vector de contexto = suma ponderada de las palabras inglesas relevantes para cada paso `t`. |
| 45 | `            salida_decodificador = torch.tanh(self.combinar(torch.cat([salida_decodificador, contexto], dim=-1)))` | Concatena el estado del decoder y el contexto `(lote, T, 512)`, los combina linealmente a `256` y aplica `tanh` (estilo Luong con puntuación Bahdanau). |
| 46 | `        return self.salida(salida_decodificador)` | Proyecta `(lote, T, 256)` → `(lote, T, VOCAB_ES)`: logits para predecir la siguiente pieza española en cada paso. |
| 49 | `class TransformerTorch(nn.Module):` | Implementa el [[transformer|Transformer]] encoder–decoder completo para traducción usando los bloques de la Celda #2. |
| 50 | `    def __init__(self):` | Constructor del Transformer traductor. |
| 51 | `        super().__init__()` | Inicializa `nn.Module`. |
| 52 | `        self.embedding_fuente = EmbeddingPosicionalTorch(VOCAB_EN, DIMENSION_TRADUCCION, LARGO_MAXIMO)` | Embedding + codificación posicional sinusoidal para inglés (sin segmentos). |
| 53 | `        self.embedding_destino = EmbeddingPosicionalTorch(VOCAB_ES, DIMENSION_TRADUCCION, LARGO_MAXIMO)` | Embedding + codificación posicional sinusoidal para español. |
| 54 | `        self.codificador = nn.ModuleList()` | Lista registrada de PyTorch para alojar los 3 bloques del encoder (una lista Python normal NO registraría sus parámetros!). |
| 55 | `        self.decodificador = nn.ModuleList()` | `ModuleList` para alojar los 3 bloques del decoder. |
| 56 | `        for capa in range(CAPAS_TRADUCCION):` | Apila `3` capas de encoder y `3` capas de decoder. |
| 57 | `            self.codificador.append(BloqueCodificadorTorch(DIMENSION_TRADUCCION, CABEZAS, DIMENSION_FF_TRADUCCION))` | Añade un bloque codificador (256, 4 cabezas, FF 512). |
| 58 | `            self.decodificador.append(BloqueDecodificadorTorch(DIMENSION_TRADUCCION, CABEZAS, DIMENSION_FF_TRADUCCION))` | Añade un bloque decodificador (auto-atención causal + atención cruzada + FF 512). |
| 59 | `        self.norma_codificador = nn.LayerNorm(DIMENSION_TRADUCCION, eps=1e-6)` | `LayerNorm` final del encoder (imprescindible en arquitectura Pre-LN porque el último bloque termina en una suma residual sin normalizar). |
| 60 | `        self.norma_decodificador = nn.LayerNorm(DIMENSION_TRADUCCION, eps=1e-6)` | `LayerNorm` final del decoder antes de la proyección lineal de salida. |
| 61 | `        self.dropout = nn.Dropout(TASA_DROPOUT)` | Dropout aplicado sobre los embeddings posicionales de entrada (igual que en Vaswani et al.). |
| 62 | `        self.salida = nn.Linear(DIMENSION_TRADUCCION, VOCAB_ES)` | Proyección final `(lote, T, 256)` → `(lote, T, 8000)` para predecir cada pieza española. |
| 64 | `    def forward(self, fuente, destino):` | Paso hacia adelante paralelo sobre toda la frase fuente y toda la frase destino. |
| 65 | `        mascara_fuente = fuente != 0` | Máscara booleana `(lote, S)` de tokens reales en inglés. |
| 66 | `        x = self.dropout(self.embedding_fuente(fuente))` | Convierte IDs ingleses en embeddings escalados + posición sinusoidal + dropout. |
| 67 | `        for bloque in self.codificador:` | Pasa secuencialmente por los 3 bloques del encoder. |
| 68 | `            x = bloque(x, mascara_fuente)` | Cada bloque enriquece cada token inglés con el contexto de toda la frase inglesa. |
| 69 | `        salida_codificador = self.norma_codificador(x)` | Normaliza la representación final del encoder que servirá de `K` y `V` para todos los bloques del decoder. |
| 70 | `        y = self.dropout(self.embedding_destino(destino))` | Embeddings escalados + posición sinusoidal + dropout para la entrada destino (`[BOS] + es`). |
| 71 | `        for bloque in self.decodificador:` | Pasa por los 3 bloques del decoder. |
| 72 | `            y = bloque(y, salida_codificador, mascara_fuente)` | Cada bloque aplica auto-atención causal sobre `y`, atención cruzada hacia `salida_codificador` y FFN. |
| 73 | `        return self.salida(self.norma_decodificador(y))` | Normaliza `y` y proyecta a logits sobre `VOCAB_ES`. |
| 76 | `def crear_modelo_traduccion(nombre):` | Fábrica sencilla para instanciar cualquiera de los 3 modelos por su nombre. |
| 77 | `    if nombre == "Transformer":` | Si pide `"Transformer"`... |
| 78 | `        return TransformerTorch()` | Devuelve un `TransformerTorch`. |
| 79 | `    return Seq2SeqTorch(nombre == "Seq2Seq + atención")` | Devuelve `Seq2SeqTorch(True)` o `Seq2SeqTorch(False)`. |
| 82 | `for nombre in MODELOS_TRADUCCION:` | Recorre los 3 modelos. |
| 83 | `    print(nombre, "-> parámetros:", contar_parametros(crear_modelo_traduccion(nombre)))` | Imprime el tamaño de cada red: 6.94 M (Seq2Seq), 7.20 M (+ atención) y 10.1 M (Transformer). |

### Conceptos y generalidades
- **Por qué `pack_padded_sequence` es vital en `Seq2SeqTorch`:** sin él, una frase corta de 4 palabras rellenada con 28 ceros haría que la GRU procesara 28 pasos de `[PAD]` después del final, contaminando `ultimo_estado` y degradando el resumen de entrada.
- **Atención Bahdanau vectorizada (estilo Luong):** al usar la salida de la GRU del decodificador en vez de alimentar el contexto de vuelta a la entrada de la GRU paso a paso, toda la matriz de atención `(lote, T, S)` se calcula de golpe sin bucles Python, acelerando el entrenamiento enormemente.
- **Por qué `nn.ModuleList` y no una lista `[]` de Python:** si guardaras los bloques en una lista Python corriente, `modelo.parameters()` y `modelo.to(dispositivo)` NO verían sus pesos y los bloques ¡nunca se entrenarían!

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si usamos una `BiGRU` o `BiLSTM` en el DECODIFICADOR de traducción (`bidirectional=True`)?** ¡Imposible en traducción real! Una RNN bidireccional necesita leer la secuencia destino de derecha a izquierda (el futuro). En entrenamiento haría trampa mirando las palabras futuras (como un Transformer sin máscara causal), y en inferencia no podemos leer hacia atrás palabras en español que todavía no hemos generado. *(En cambio, en el **codificador** sí se podría usar BiGRU porque la frase inglesa completa sí se conoce de antemano).*
- **¿Qué pasa si quitamos `pack_padded_sequence` en `Seq2SeqTorch`?** En frases cortas, `ultimo_estado` habría leído decenas de tokens `[PAD]` al final en vez de detenerse en el punto final de la frase inglesa, degradando gravemente sobre todo al Seq2Seq sin atención.
- **¿Qué pasa si quitamos `puntajes.masked_fill(~mascara_fuente[:, None, :], -1e9)` en la atención Bahdanau?** El `softmax` repartiría parte de la probabilidad de atención a los vectores de `[PAD]` del codificador, ensuciando el vector de contexto.
- **¿Qué pasa si ponemos `0` en vez de `-1e9` en `masked_fill`?** ¡Error clásico de examen! `exp(0) = 1`, NO cero. Poner `0` antes del `softmax` les daría un peso positivo enorme a los `[PAD]`; hay que poner un número muy negativo (`-1e9` o `-inf`) porque $e^{-10^9} \approx 0$.
- **¿Qué pasa si cambiamos `nn.ModuleList()` por una lista normal `[]` en `TransformerTorch`?** PyTorch no registraría los bloques: `contar_parametros` solo contaría embeddings y `salida`, y los bloques quedarían congelados con pesos aleatorios (o darían error de dispositivo en GPU).

---

## Celda de código #12 — Entrenamiento y checkpointing de los 3 modelos de traducción (Celda 20 del notebook)

### ¿Qué hace esta celda en cristiano?
Entrena secuencialmente los tres modelos de Tatoeba (`Seq2Seq`, `Seq2Seq + atención` y `Transformer`) hasta 15 épocas con lotes de 256 y *early stopping* (paciencia 2), o los carga desde `salidas/` si ya estaban entrenados. Usa `lr=0.0005` para el Transformer (más sensible a pasos grandes) y `lr=0.001` para las GRU.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `EPOCAS_TRADUCCION = 1 if MODO_PRUEBA else 15` | Límite máximo de épocas: 15 en la corrida real (con *early stopping*, suelen parar entre la 10 y la 12), o 1 en prueba rápida. |
| 2 | `TAMANO_LOTE_TRADUCCION = 256` | Tamaño de mini-lote ([[epocas-y-lotes]]): 256 pares por paso de gradiente, equilibrando velocidad en CPU/GPU y estabilidad. |
| 3 | `historiales_traduccion = {}` | Diccionario `{(modelo, "PyTorch"): historial}` para graficar las curvas de Tatoeba. |
| 4 | `modelos_traduccion = {}` | Diccionario `{nombre: objeto_modelo}` que guarda los 3 modelos ya entrenados (o cargados) en memoria. |
| 5 | `tiempos_traduccion = {}` | Diccionario `{nombre: segundos}` con el tiempo total de entrenamiento de cada modelo. |
| 7 | `fuente_train, entrada_train, salida_train, _ = datos_traduccion["train"]` | Desempaqueta las matrices de entrenamiento (`fuente`, `[BOS]+es`, `es+[EOS]`), descartando `posiciones` con `_`. |
| 8 | `fuente_val, entrada_val, salida_val, _ = datos_traduccion["val"]` | Desempaqueta las matrices de validación ([[conjunto-de-validacion]]). |
| 9 | `for nombre in MODELOS_TRADUCCION:` | Recorre `"Seq2Seq"`, `"Seq2Seq + atención"` y `"Transformer"`. |
| 10 | `    tasa = 0.0005 if nombre == "Transformer" else 0.001` | Fija una tasa de aprendizaje a la mitad para el Transformer (`5e-4`) respecto a las GRU (`1e-3`), porque las capas de atención multi-cabeza son más sensibles a saltos grandes. |
| 11 | `    print("=====", nombre, "=====")` | Separador visual en la salida del notebook. |
| 12 | `    torch.manual_seed(SEMILLA)` | Reinicia la semilla antes de instanciar cada modelo para que su inicialización sea reproducible independientemente del orden. |
| 13 | `    modelo = crear_modelo_traduccion(nombre)` | Instancia el modelo vacío con pesos aleatorios. |
| 14 | `    if ya_entrenado("tatoeba", nombre, "PyTorch"):` | Comprueba si ya existe `.pt` y `.csv` guardados en `salidas/`. |
| 15 | `        historial, tiempo = cargar_entrenado(modelo, "tatoeba", nombre, "PyTorch")` | Si ya existe, carga los pesos y el historial al instante sin volver a gastar ~1–1.5 h entrenando. |
| 16 | `    else:` | Si todavía no estaba guardado... |
| 17 | `        historial, tiempo = entrenar_pytorch(modelo, "traduccion", [fuente_train, entrada_train], salida_train,` | Lanza el bucle de entrenamiento pasando `[fuente_train, entrada_train]` como lista de 2 entradas y `salida_train` como objetivo... |
| 18 | `                                             [fuente_val, entrada_val], salida_val, EPOCAS_TRADUCCION, tasa,` | ...junto con validación, número de épocas y tasa de aprendizaje... |
| 19 | `                                             TAMANO_LOTE_TRADUCCION)` | ...y tamaño de lote `256`. |
| 20 | `        guardar_entrenado(modelo, "tatoeba", nombre, "PyTorch", historial, tiempo)` | Guarda inmediatamente el modelo terminado en `salidas/` para que un corte posterior no haga perder el trabajo. |
| 21 | `    historiales_traduccion[(nombre, "PyTorch")] = historial` | Registra el historial bajo la clave tupla `(nombre, "PyTorch")` esperada por `graficar_curvas`. |
| 22 | `    modelos_traduccion[nombre] = modelo` | Guarda la referencia al modelo entrenado para traducir el conjunto de prueba en la Celda #14. |
| 23 | `    tiempos_traduccion[nombre] = tiempo` | Guarda el tiempo total en segundos. |
| 24 | `    print("->", nombre, "\| épocas:", len(historial["loss"]), "\| mejor val_loss:",` | Imprime el resumen del entrenamiento: cuántas épocas corrió antes del *early stopping*... |
| 25 | `          round(min(historial["val_loss"]), 4), "\| tiempo:", round(tiempo / 60, 1), "min\n")` | ...la mejor `val_loss` alcanzada (2.52 → 2.07 → 1.67) y los minutos tardados. |

### Conceptos y generalidades
- **Tasa de aprendizaje diferenciada:** los Transformers suelen requerir un `lr` menor (o *warmup*) que una GRU de 1 capa para no saturar los `softmax` de atención al inicio.
- **Checkpointing por modelo:** guardar justo al terminar cada modelo hace la corrida resiliente a cortes de Colab o reinicios de la PC.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si entrenamos el `Transformer` con `lr = 0.01`?** Los pesos de Q, K y V darían saltos enormes, los puntajes antes del `softmax` se saturarían en extremos (`0` y `1`), el gradiente se anularía o oscilaría y `val_loss` se quedaría estancada muy arriba.
- **¿Qué pasa si quitamos `torch.manual_seed(SEMILLA)` dentro del bucle?** Cambiar el orden de `MODELOS_TRADUCCION` o saltarse un modelo ya cargado alteraría el estado del generador aleatorio de PyTorch para los modelos siguientes.

---

## Celda de código #13 — Curvas de aprendizaje de Tatoeba (Celda 21 del notebook)

### ¿Qué hace esta celda en cristiano?
Llama a la función auxiliar `graficar_curvas` (Celda #3) para mostrar lado a lado la evolución de la pérdida y exactitud por token (entrenamiento vs. validación) de los 3 modelos de traducción.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `graficar_curvas(historiales_traduccion, MODELOS_TRADUCCION, COLORES_TRADUCCION, "Tatoeba")` | Dibuja las [[curvas-de-aprendizaje|curvas de aprendizaje]] de Tatoeba comparando Seq2Seq (gris), Seq2Seq + atención (azul) y Transformer (naranja); se observa claramente el salto de `val_loss` de 2.52 → 2.07 → 1.67 y dónde actúa el *early stopping*. |

### Conceptos y generalidades
- **[[curvas-de-aprendizaje]] y [[sobreajuste]]:** cuando la línea discontinua (`train loss`) sigue bajando pero la continua (`val_loss`) deja de bajar o sube, el modelo empieza a memorizar el entrenamiento y el *early stopping* frena la corrida.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si solo miráramos la curva de `exactitud` de entrenamiento (con *teacher forcing*) para elegir el mejor modelo?** Nos engañaríamos doblemente: primero por sobreajuste al train, y segundo porque la exactitud token-a-token con *teacher forcing* no mide la generación real autorregresiva (para eso existe [[bleu|BLEU]] en la siguiente celda).

---

## Celda de código #14 — Decodificación voraz (*greedy*) y evaluación BLEU / chrF en prueba (Celda 23 del notebook)

### ¿Qué hace esta celda en cristiano?
Implementa la traducción real de frases nuevas mediante [[decodificacion-voraz|decodificación voraz (greedy)]] por lotes de 500 frases: arranca con `[BOS]` y va prediciendo pieza por pieza hasta generar `[EOS]` o alcanzar 32 piezas. Luego traduce las ~10 286 frases inglesas únicas del conjunto de prueba con los 3 modelos, calcula [[bleu|BLEU y chrF]] con `sacrebleu` y muestra la tabla comparativa.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def ultimo_paso_argmax(modelo, fuente, destino):` | Función auxiliar que consulta al modelo y devuelve únicamente la pieza española más probable para el **último** paso recién generado de cada frase del lote. |
| 2 | `    # pieza más probable en la última posición del destino` | Comentario descriptivo. |
| 3 | `    with torch.no_grad():` | Desactiva gradientes durante la inferencia para ahorrar memoria y acelerar. |
| 4 | `        logits = modelo(torch.as_tensor(fuente).to(dispositivo), torch.as_tensor(destino).to(dispositivo))` | Convierte los arreglos NumPy a tensores en el dispositivo y ejecuta el paso `forward`, devolviendo logits `(lote, paso+1, VOCAB_ES)`. |
| 5 | `        return logits[:, -1, :].argmax(dim=-1).cpu().numpy()` | Toma solo la última columna (`-1`, la predicción nueva), elige el ID de pieza con mayor puntaje (`argmax`, decisión *greedy*) y lo devuelve a NumPy en CPU. |
| 8 | `def traducir_voraz(modelo, X_fuente, tamano_lote=500):` | Traduce todo un conjunto de frases inglesas en lotes de 500 en paralelo usando el mismo algoritmo para GRU y Transformer. |
| 9 | `    modelo.eval()` | Apaga el `Dropout` (imprescindible para que las traducciones sean deterministas y de máxima calidad). |
| 10 | `    traducciones = []` | Lista que acumulará las traducciones decodificadas como strings en español. |
| 11 | `    for inicio in range(0, len(X_fuente), tamano_lote):` | Recorre el conjunto de prueba de 500 en 500 frases. |
| 12 | `        fuente = X_fuente[inicio:inicio + tamano_lote]` | Extrae el lote actual de frases inglesas `(B, 32)`. |
| 13 | `        largo_fuente = max(1, int((fuente != 0).sum(axis=1).max()))` | Calcula la longitud real máxima de las frases inglesas en este lote. |
| 14 | `        fuente = fuente[:, :largo_fuente]` | Recorta las columnas de `[PAD]` sobrantes del inglés para acelerar los 32 pasos del bucle siguiente. |
| 15 | `        destino = np.zeros((len(fuente), LARGO_MAXIMO + 1), dtype="int64")` | Crea matriz destino `(B, 33)` llena de `0` (`[PAD]`): columna 0 para `[BOS]` y hasta 32 piezas generadas. |
| 16 | `        destino[:, 0] = ID_BOS` | Inicializa todas las frases del lote con el token de arranque `[BOS]=2` en la posición 0. |
| 17 | `        terminada = np.zeros(len(fuente), dtype=bool)` | Vector booleano que marca qué frases del lote ya emitieron `[EOS]` y ya terminaron de traducirse. |
| 18 | `        for paso in range(LARGO_MAXIMO):` | Bucle autorregresivo: genera una nueva pieza española en cada iteración (máximo 32). |
| 19 | `            siguiente = ultimo_paso_argmax(modelo, fuente, destino[:, :paso + 1])` | Pasa todo lo generado hasta el paso actual (`destino[:, :paso + 1]`) y pide el siguiente token más probable para cada una de las 500 frases. |
| 20 | `            siguiente[terminada] = ID_PAD` | A las frases que ya habían sacado `[EOS]` en un paso anterior las fuerza a escribir `[PAD]` (evita que sigan inventando basura). |
| 21 | `            destino[:, paso + 1] = siguiente` | Escribe la pieza elegida en la siguiente columna de `destino`, que servirá de entrada en la próxima vuelta. |
| 22 | `            terminada = terminada \| (siguiente == ID_EOS)` | Actualiza qué frases han terminado: o ya estaban terminadas o acaban de emitir `[EOS]=3`. |
| 23 | `            if terminada.all():` | Si las 500 frases del lote ya emitieron `[EOS]`... |
| 24 | `                break` | ...corta el bucle antes de llegar a 32 pasos (ahorra mucho tiempo en lotes cortos). |
| 25 | `        for fila in destino:` | Recorre cada secuencia generada en el lote para convertir IDs a texto español. |
| 26 | `            ids = []` | Lista temporal de IDs válidos de esta traducción. |
| 27 | `            for numero in fila[1:]:` | Empieza en `fila[1:]` para saltarse el `[BOS]` inicial de la posición 0. |
| 28 | `                if numero == ID_EOS or numero == ID_PAD:` | En cuanto llega al fin de frase `[EOS]` o a un `[PAD]`... |
| 29 | `                    break` | ...deja de leer tokens de esa frase. |
| 30 | `                ids.append(int(numero))` | Añade el ID entero a la lista. |
| 31 | `            traducciones.append(tokenizador_es.decode(ids))` | Reconstruye el texto español pegando subwords y convirtiendo `▁` en espacios mediante `decoders.Metaspace()`. |
| 32 | `    return traducciones` | Devuelve la lista completa de frases traducidas en español. |
| 35 | `def bleu_y_chrf(hipotesis, referencias):` | Wrapper que calcula las dos métricas de traducción de `sacrebleu`. |
| 36 | `    return (sacrebleu.corpus_bleu(hipotesis, referencias).score,` | Calcula el puntaje **BLEU** a nivel de corpus completo (escala 0–100) contra todas las referencias... |
| 37 | `            sacrebleu.corpus_chrf(hipotesis, referencias).score)` | ...y el puntaje **chrF** (n-gramas de caracteres, escala 0–100). |
| 40 | `traducciones_prueba = {}` | Diccionario que guardará las listas de traducciones de prueba de cada uno de los 3 modelos. |
| 41 | `for nombre in MODELOS_TRADUCCION:` | Evalúa los 3 modelos de Tatoeba. |
| 42 | `    modelo = modelos_traduccion[nombre]` | Obtiene el modelo ya entrenado/cargado. |
| 43 | `    inicio = time.time()` | Cronometra cuánto tarda la inferencia sobre todo el conjunto de prueba. |
| 44 | `    traducciones_prueba[nombre] = traducir_voraz(modelo, X_prueba_fuente)` | Genera las ~10 286 traducciones de prueba. |
| 45 | `    bleu, chrf = bleu_y_chrf(traducciones_prueba[nombre], referencias_prueba)` | Calcula BLEU y chrF contra las referencias múltiples. |
| 46 | `    resultados_globales.append({` | Añade la fila de resultados de este modelo a la lista global del notebook. |
| 47 | `        "dataset": "Tatoeba", "modelo": nombre, "parámetros": contar_parametros(modelo),` | Registra dataset, nombre y conteo de parámetros. |
| 48 | `        "épocas": len(historiales_traduccion[(nombre, "PyTorch")]["loss"]),` | Registra cuántas épocas corrió. |
| 49 | `        "tiempo (min)": round(tiempos_traduccion[nombre] / 60, 1),` | Registra tiempo de entrenamiento en minutos. |
| 50 | `        "métrica principal": "BLEU", "valor": round(bleu, 2),` | Registra BLEU como métrica principal (21.1 → 34.3 → 42.7). |
| 51 | `        "métrica secundaria": "chrF", "valor 2": round(chrf, 2),` | Registra chrF como métrica secundaria (41.7 → 56.2 → 62.6). |
| 52 | `    })` | Cierra el diccionario. |
| 53 | `    print(nombre, "-> BLEU", round(bleu, 2), "\| chrF", round(chrf, 2),` | Imprime las métricas obtenidas... |
| 54 | `          "\| traducción de la prueba en", round(time.time() - inicio, 1), "s")` | ...y cuántos segundos tomó traducir toda la prueba. |
| 56 | `tabla_traduccion = pd.DataFrame([fila for fila in resultados_globales if fila["dataset"] == "Tatoeba"])` | Construye una tabla pandas solo con los resultados de Tatoeba. |
| 57 | `tabla_traduccion` | Muestra la tabla formateada al final de la celda. |

### Conceptos y generalidades
- **[[decodificacion-voraz]] vs. [[teacher-forcing]]:** en entrenamiento el modelo siempre recibe las palabras correctas anteriores; en inferencia consume sus **propias** predicciones anteriores. Si comete un error en la palabra 2, ese error se arrastra (*exposure bias*) y puede causar repeticiones en bucle.
- **Búsqueda en haz (*beam search*) como alternativa:** en vez de quedarnos solo con el `argmax` (1 camino), *beam search* mantiene los $k$ (ej. 4–5) prefijos más probables en paralelo y elige el de mayor probabilidad global, mejorando típicamente +1–2 puntos BLEU y reduciendo repeticiones.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si intentamos usar *teacher forcing* en inferencia/prueba?** Es **conceptualmente imposible** en el mundo real (no conocemos la traducción correcta de una frase nueva), y si pasáramos la referencia real de prueba para "traducir", estaríamos haciendo trampa y midiendo predicción de siguiente token, no traducción.
- **¿Qué pasa si olvidamos `modelo.eval()` en `traducir_voraz`?** El `Dropout` apagaría 10% de las neuronas al azar en cada paso, produciendo traducciones ruidosas, peores e irreproducibles.
- **¿Qué pasa si quitamos `if numero == ID_EOS or numero == ID_PAD: break` al decodificar?** Si no cortamos al ver `[EOS]`, se intentarían decodificar tokens sobrantes tras el fin de frase; y si el modelo nunca emitiera `[EOS]`, el límite `range(LARGO_MAXIMO)` evita un bucle infinito.
- **¿Qué pasa si reemplazamos `argmax` (voraz) por *beam search* (k=4)?** Las traducciones serían más fluidas y evitarían bucles repetitivos (como *"el reporte para el reporte para..."*), subiendo algo el BLEU, a costa de multiplicar ~4× el tiempo de inferencia.
- **¿Por qué esta implementación es más lenta que un decodificador de producción?** Porque en cada paso `paso` vuelve a recalcular el encoder sobre `fuente` y todo el prefijo `destino[:, :paso+1]` en vez de cachear `salida_codificador` y los `KV-cache` del decoder; se hizo así por claridad didáctica para que una sola función sirva igual para GRU y Transformer.

---

## Celda de código #15 — BLEU según la longitud de la frase en inglés (Celda 24 del notebook)

### ¿Qué hace esta celda en cristiano?
Segmenta el conjunto de prueba en 5 cubetas de longitud (`1–4`, `5–7`, `8–10`, `11–14` y `15+` palabras), calcula el BLEU de cada modelo dentro de cada cubeta y grafica el resultado en `salidas/bleu_por_longitud.png`. Es la demostración empírica del **cuello de botella** del Seq2Seq sin atención (su BLEU cae a 7.1 en frases largas, mientras atención sube a 22.4 y Transformer a 27.1).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# BLEU según la longitud de la frase de entrada: ¿quién pierde el contexto en frases largas?` | Comentario con la pregunta científica que responde esta celda. |
| 2 | `GRUPOS_LARGO = [(1, 4), (5, 7), (8, 10), (11, 14), (15, 100)]` | Define los 5 rangos inclusivos de número de palabras inglesas. |
| 3 | `filas_largo = []` | Acumulador de filas para la tabla resumen por longitud. |
| 4 | `for minimo, maximo in GRUPOS_LARGO:` | Recorre cada rango `(minimo, maximo)`. |
| 5 | `    seleccion = np.where((palabras_fuente_prueba >= minimo) & (palabras_fuente_prueba <= maximo))[0]` | Encuentra los índices de las frases de prueba cuya longitud cae en este rango. |
| 6 | `    if len(seleccion) == 0:` | Protección (útil en `MODO_PRUEBA` si alguna cubeta quedara vacía). |
| 7 | `        continue` | Salta la cubeta vacía para evitar error en `sacrebleu`. |
| 8 | `    fila = {"palabras": str(minimo) + "–" + str(maximo), "frases": len(seleccion)}` | Inicia el diccionario de la fila con la etiqueta del rango y cuántas frases hay en él. |
| 9 | `    for nombre in MODELOS_TRADUCCION:` | Calcula el BLEU de cada uno de los 3 modelos en este subconjunto. |
| 10 | `        hipotesis = [traducciones_prueba[nombre][i] for i in seleccion]` | Toma las traducciones generadas por el modelo solo para los índices seleccionados. |
| 11 | `        referencias = []` | Reconstruye el formato multi-referencia filtrado a esos mismos índices. |
| 12 | `        for columna in referencias_prueba:` | Recorre cada columna de referencias. |
| 13 | `            referencias.append([columna[i] for i in seleccion])` | Filtra esa columna a los índices `seleccion`. |
| 14 | `        fila[nombre] = round(sacrebleu.corpus_bleu(hipotesis, referencias).score, 1)` | Calcula y redondea el BLEU de este modelo en este rango de longitud. |
| 15 | `    filas_largo.append(fila)` | Añade la fila completa. |
| 16 | `tabla_largo = pd.DataFrame(filas_largo)` | Convierte a tabla pandas. |
| 17 | `print(tabla_largo.to_string(index=False))` | Imprime la tabla limpia en texto plano sin columna de índice. |
| 19 | `figura, eje = plt.subplots(figsize=(10, 4.5))` | Crea una figura panorámica. |
| 20 | `for nombre in MODELOS_TRADUCCION:` | Dibuja una línea por modelo. |
| 21 | `    eje.plot(tabla_largo["palabras"], tabla_largo[nombre], color=COLORES_TRADUCCION[nombre], marker="o", label=nombre)` | Grafica rango de palabras en X vs. BLEU en Y con puntos circulares. |
| 22 | `eje.set_title("BLEU en prueba según la longitud de la frase en inglés")` | Título del gráfico. |
| 23 | `eje.set_xlabel("Palabras de la frase de entrada")` | Etiqueta X. |
| 24 | `eje.set_ylabel("BLEU")` | Etiqueta Y. |
| 25 | `eje.legend(fontsize=8)` | Muestra la leyenda. |
| 26 | `plt.tight_layout()` | Ajusta márgenes. |
| 27 | `plt.savefig(os.path.join(DIR_SALIDAS, "bleu_por_longitud.png"), dpi=150)` | Guarda la figura en alta resolución (`150 dpi`) para incluirla en el informe PDF. |
| 28 | `plt.show()` | Muestra la figura en pantalla. |

### Conceptos y generalidades
- **Evaluación estratificada:** un promedio global puede esconder dónde falla una arquitectura. Partir por longitud demuestra exactamente por qué Bahdanau et al. (2015) inventaron la atención: el Seq2Seq sin atención cae de 29.6 a 7.1 (−76% relativo) al pasar de 1–4 a 15+ palabras.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Por qué no promediamos `sentence_bleu` frase por frase en vez de usar `corpus_bleu`?** BLEU está definido estadísticamente a nivel de **corpus** (sumando n-gramas coincidentes antes de tomar la media geométrica); en frases cortas de 3 palabras no existe ningún 4-grama, así que `sentence_bleu` sin suavizado daría `0` masivamente y sesgaría los números.

---

## Celda de código #16 — Inspección cualitativa de traducciones (cortas vs. largas) (Celda 25 del notebook)

### ¿Qué hace esta celda en cristiano?
Elige al azar 4 frases cortas (≤ 6 palabras) y 4 frases largas (≥ 12 palabras) del conjunto de prueba e imprime lado a lado el inglés original, hasta 3 referencias humanas y las traducciones generadas por los 3 modelos, para analizar errores concretos con nuestros propios ojos.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# ejemplos de traducción: algunas cortas y algunas largas` | Comentario descriptivo. |
| 2 | `generador_ejemplos = np.random.RandomState(7)` | Generador local con semilla fija `7` para que siempre muestre los mismos 8 ejemplos reproducibles. |
| 3 | `cortas = np.where(palabras_fuente_prueba <= 6)[0]` | Índices de frases inglesas cortas (hasta 6 palabras). |
| 4 | `largas = np.where(palabras_fuente_prueba >= 12)[0]` | Índices de frases inglesas largas (12 o más palabras). |
| 5 | `elegidas = list(generador_ejemplos.choice(cortas, 4, replace=False)) + \` | Selecciona 4 frases cortas sin repetir... |
| 6 | `    list(generador_ejemplos.choice(largas, min(4, len(largas)), replace=False))` | ...y hasta 4 frases largas (`min` protege si en `MODO_PRUEBA` hubiera menos de 4 largas). |
| 7 | `for i in elegidas:` | Recorre los 8 índices elegidos. |
| 8 | `    print("EN          :", orden_frases[i])` | Imprime la frase original en inglés. |
| 9 | `    print("Referencia  :", " \| ".join(referencias_de_frase[orden_frases[i]][:3]))` | Muestra hasta 3 traducciones humanas de referencia separadas por `\|`. |
| 10 | `    for nombre in MODELOS_TRADUCCION:` | Recorre los 3 modelos. |
| 11 | `        print(("%-19s" % nombre) + ":", traducciones_prueba[nombre][i])` | Imprime el nombre alineado a 19 caracteres a la izquierda seguido de su traducción generada. |
| 12 | `    print("-" * 110)` | Línea divisoria visual entre ejemplos. |

### Conceptos y generalidades
- **Análisis de errores cualitativo:** las métricas (BLEU/chrF) dicen *cuánto* mejora un modelo, pero leer ejemplos concretos revela *cómo* falla (frases inventadas en Seq2Seq, repeticiones voraces en Transformer, o traducciones buenas que BLEU castiga).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si elegimos ejemplos "a dedo" buscando solo los mejores del Transformer?** Sería *cherry-picking* (sesgo de selección). Usar un `RandomState(7)` sobre cortas y largas garantiza una muestra honesta donde se ven tanto los aciertos como los fallos reales.

---

## Celda de código #17 — Mapas de atención: alineación inglés–español (Bahdanau vs. Transformer) (Celda 26 del notebook)

### ¿Qué hace esta celda en cristiano?
Traduce una frase inglesa larga de ejemplo con `Seq2Seq + atención` y con `Transformer`, ejecuta un paso `forward` con la traducción generada para capturar los pesos internos `pesos_atencion`, y dibuja los mapas de calor lado a lado en `salidas/mapas_atencion.png` mostrando a qué pieza inglesa miró cada modelo al escribir cada pieza española.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# mapas de atención: a qué piezas de la frase inglesa mira el decoder al generar cada pieza en español` | Comentario del propósito de interpretabilidad. |
| 2 | `def mapa_atencion(nombre, frase):` | Extrae la matriz de pesos de atención `(T, S)` y las etiquetas de ambos ejes para un modelo y una frase dada. |
| 3 | `    modelo = modelos_traduccion[nombre]` | Recupera el modelo pedido (`"Seq2Seq + atención"` o `"Transformer"`). |
| 4 | `    fuente = np.array([tokenizador_en.encode(frase).ids])` | Tokeniza la frase inglesa y la envuelve en un lote de tamaño `1` → forma `(1, S)`. |
| 5 | `    traduccion = traducir_voraz(modelo, fuente)[0]` | Traduce la frase con decodificación voraz para obtener la salida real del modelo. |
| 6 | `    ids_traduccion = tokenizador_es.encode(traduccion).ids` | Vuelve a convertir esa traducción a IDs BPE en español. |
| 7 | `    destino = np.array([[ID_BOS] + ids_traduccion])` | Construye la entrada del decoder `[BOS] + traduccion` de forma `(1, T)` para reproducir exactamente cada paso. |
| 8 | `    with torch.no_grad():` | Sin gradientes (solo inspección). |
| 9 | `        modelo(torch.as_tensor(fuente).to(dispositivo), torch.as_tensor(destino).to(dispositivo))` | Ejecuta un `forward` completo para poblar `pesos_atencion` dentro del modelo. |
| 10 | `    if nombre == "Transformer":` | En el Transformer hay 3 bloques decodificadores, cada uno con su propia atención cruzada. |
| 11 | `        pesos = modelo.decodificador[-1].pesos_atencion[0]` | Toma la atención cruzada del **último bloque** (`[-1]`) y del único ejemplo del lote (`[0]`); `MultiheadAttention` devuelve ya el promedio de las 4 cabezas. |
| 12 | `    else:` | En `Seq2Seq + atención` hay una única matriz de atención Bahdanau. |
| 13 | `        pesos = modelo.pesos_atencion[0]` | Extrae el mapa `(T, S)` del único ejemplo del lote. |
| 14 | `    etiquetas_fuente = tokenizador_en.encode(frase).tokens` | Lista de textos de cada pieza BPE inglesa (para el eje X). |
| 15 | `    etiquetas_destino = ["[BOS]→"] + tokenizador_es.encode(traduccion).tokens` | Lista de etiquetas del eje Y (la fila 0 es el paso donde entra `[BOS]` para predecir la 1.ª palabra española). |
| 16 | `    return pesos.cpu().numpy(), etiquetas_fuente, etiquetas_destino, traduccion` | Devuelve la matriz en NumPy CPU, las etiquetas de ambos ejes y la traducción en texto. |
| 19 | `frase_ejemplo = "i don't think that tom will be able to finish the report by tomorrow."` | Frase larga de prueba con estructura interesante (negación, futuro, subordinada) ya en minúsculas como espera el tokenizador. |
| 20 | `figura, ejes = plt.subplots(1, 2, figsize=(17, 7))` | Crea dos paneles grandes lado a lado. |
| 21 | `for posicion, nombre in enumerate(["Seq2Seq + atención", "Transformer"]):` | Recorre los dos modelos con atención (el Seq2Seq sin atención no tiene mapa que graficar). |
| 22 | `    pesos, etiquetas_fuente, etiquetas_destino, traduccion = mapa_atencion(nombre, frase_ejemplo)` | Obtiene matriz de pesos y etiquetas. |
| 23 | `    ejes[posicion].imshow(pesos, cmap="viridis", aspect="auto")` | Dibuja el mapa de calor: amarillo brillante = mucha atención (peso cercano a 1), morado oscuro = peso cercano a 0. |
| 24 | `    ejes[posicion].set_xticks(range(len(etiquetas_fuente)), etiquetas_fuente, rotation=90)` | Coloca cada pieza inglesa en el eje X rotada 90° para que no se solapen. |
| 25 | `    ejes[posicion].set_yticks(range(len(etiquetas_destino)), etiquetas_destino)` | Coloca cada paso del decoder español en el eje Y. |
| 26 | `    ejes[posicion].set_title(nombre + "\n→ " + traduccion, fontsize=9)` | Muestra el nombre del modelo y la traducción que generó encima de su mapa. |
| 27 | `    ejes[posicion].set_xlabel("Pieza de la frase en inglés (fuente)")` | Etiqueta X. |
| 28 | `    ejes[posicion].set_ylabel("Pieza generada en español (fila = paso del decoder)")` | Etiqueta Y. |
| 29 | `plt.tight_layout()` | Ajusta márgenes. |
| 30 | `plt.savefig(os.path.join(DIR_SALIDAS, "mapas_atencion.png"), dpi=150)` | Guarda la imagen para el informe. |
| 31 | `plt.show()` | Muestra los mapas en el notebook. |

### Conceptos y generalidades
- **Alineación emergente sin supervisión:** nadie le dio al modelo un diccionario bilingüe ni etiquetas de alineación; aun así, `Seq2Seq + atención` dibuja una diagonal amarilla nítida (`don't↔no`, `able↔podrá`, `finish↔terminar`, `report↔informe`).
- **Por qué el mapa del Transformer se ve más "difuso":** porque estamos mirando solo el promedio de 4 cabezas de la **última** capa (en el Transformer la alineación léxica suele concentrarse en capas intermedias o en 1 cabeza específica, mientras otras cabezas recogen contexto global).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si llamáramos a `mapa_atencion("Seq2Seq", frase_ejemplo)`?** Fallaría con `TypeError` al intentar indexar `modelo.pesos_atencion[0]`, porque el Seq2Seq sin atención deja `self.pesos_atencion = None` (solo pasa un vector final, no atiende por palabra).
- **¿Qué pasa si graficáramos `modelo.decodificador[0].pesos_atencion` (capa 1) o las 4 cabezas por separado (`average_attn_weights=False`)?** Veríamos que algunas cabezas individuales sí trazan diagonales mucho más nítidas que el promedio de las 4 cabezas de la última capa.

---

## Celda de código #18 — Descarga de SNLI, limpieza de etiqueta `-1`, submuestra y verificación de fuga (Celda 29 del notebook)

### ¿Qué hace esta celda en cristiano?
Descarga el corpus oficial de [[inferencia-textual|inferencia textual]] **SNLI** desde Hugging Face, elimina los pares con etiqueta `-1` (sin consenso entre anotadores), toma una submuestra reproducible de 100 000 pares de entrenamiento (para que sea viable en CPU/T4 manteniendo el 100% de validación y prueba oficiales), verifica que casi no haya premisas compartidas entre train y prueba, y muestra un ejemplo real de una premisa con sus hipótesis.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `snli = datasets.load_dataset("stanfordnlp/snli")` | Descarga (o carga de caché local) las 3 particiones oficiales de SNLI (`train`, `validation`, `test`) en una línea. |
| 2 | `NOMBRES_CLASES_SNLI = ["Implicación", "Neutral", "Contradicción"]` | Mapeo legible de los enteros `0`, `1`, `2` del dataset (`entailment`, `neutral`, `contradiction`). |
| 3 | `TAMANO_TRAIN_SNLI = 100000` | Define el tamaño de la submuestra de entrenamiento (de 550k originales a 100k, suficiente para entrenar modelos de 3–11 M parámetros sin tardar días en CPU). |
| 4 | `print(snli)` | Imprime el resumen de columnas (`premise`, `hypothesis`, `label`) y número de filas de cada partición descargada. |
| 6 | `tablas_snli = {}` | Diccionario que guardará los 3 DataFrames limpios: `"train"`, `"val"` y `"prueba"`. |
| 7 | `for particion, nombre in [("train", "train"), ("validation", "val"), ("test", "prueba")]:` | Recorre las 3 particiones oficiales renombrándolas al español interno del notebook. |
| 8 | `    tabla = snli[particion].to_pandas()` | Convierte la partición de Hugging Face a un `DataFrame` de pandas. |
| 9 | `    sin_etiqueta = (tabla["label"] == -1).sum()` | Cuenta cuántos pares tienen etiqueta `-1` (los anotadores humanos no llegaron a mayoría sobre la relación lógica). |
| 10 | `    tabla = tabla[tabla["label"] != -1].reset_index(drop=True)` | Descarta esos pares sin consenso (`-1`) y reinicia el índice. |
| 11 | `    print(nombre, "-> pares:", len(tabla), "\| sin etiqueta de consenso (descartados):", sin_etiqueta,` | Imprime el total de pares válidos, cuántos `-1` se eliminaron... |
| 12 | `          "\| por clase:", np.bincount(tabla["label"], minlength=3))` | ...y el conteo exacto por clase (confirmando que las 3 clases están perfectamente balanceadas ~33% cada una). |
| 13 | `    if MODO_PRUEBA:` | En modo de prueba rápida recorta todas las particiones. |
| 14 | `        tabla = tabla.sample(min(len(tabla), 4000 if nombre == "train" else 800), random_state=SEMILLA).reset_index(drop=True)` | Toma 4 000 pares en train y 800 en val/prueba de forma reproducible. |
| 15 | `    elif nombre == "train":` | En modo real, solo submuestrea `train` (dejando `val` y `prueba` completos con ~9 800 pares cada uno para que la evaluación sea 100% comparable con la literatura). |
| 16 | `        # submuestra aleatoria de entrenamiento: con los 550 k pares cada modelo tarda > 20 min en la T4 gratis` | Comentario justificando el submuestreo por presupuesto de cómputo. |
| 17 | `        tabla = tabla.sample(TAMANO_TRAIN_SNLI, random_state=SEMILLA).reset_index(drop=True)` | Selecciona 100 000 pares aleatorios reproducibles de entrenamiento. |
| 18 | `        print("   -> se usa una submuestra aleatoria de", TAMANO_TRAIN_SNLI, "pares:", np.bincount(tabla["label"], minlength=3))` | Verifica que la submuestra sigue perfectamente balanceada (~33.3k por clase). |
| 19 | `    tablas_snli[nombre] = tabla` | Guarda la tabla procesada en el diccionario. |
| 21 | `snli_train = tablas_snli["train"]` | Atajo para referenciar el entrenamiento en la exploración. |
| 22 | `print("\nPremisas distintas en entrenamiento:", snli_train["premise"].nunique(),` | Imprime cuántas fotos/premisas únicas hay en los 100k pares... |
| 23 | `      "-> hipótesis por premisa:", round(len(snli_train) / snli_train["premise"].nunique(), 2))` | ...y el promedio de hipótesis asociadas a cada premisa (~1.39). |
| 24 | `premisas_compartidas = set(snli_train["premise"]) & set(tablas_snli["prueba"]["premise"])` | Intersección de conjuntos para auditar posible [[fuga-de-informacion|fuga de datos]] entre train y prueba. |
| 25 | `print("Premisas de prueba que también están en entrenamiento:", len(premisas_compartidas))` | Confirma que casi ninguna premisa de prueba aparece en train (apenas ~8 por casualidad): la división oficial de SNLI está bien separada por foto/premisa. |
| 27 | `premisa_ejemplo = snli_train["premise"].iloc[0]` | Toma la primera premisa de entrenamiento para ilustrar la tarea. |
| 28 | `print("\nPremisa:", premisa_ejemplo)` | Imprime la premisa (pie de foto de Flickr30k). |
| 29 | `for indice, fila in snli_train[snli_train["premise"] == premisa_ejemplo].iterrows():` | Busca todas las hipótesis asociadas a esa misma premisa. |
| 30 | `    print("  ", NOMBRES_CLASES_SNLI[fila["label"]], "->", fila["hypothesis"])` | Imprime cada hipótesis junto a su etiqueta humana (`Implicación`, `Neutral` o `Contradicción`). |

### Conceptos y generalidades
- **Etiqueta `-1` en SNLI:** son ejemplos ambiguos donde los 5 anotadores de Stanford no llegaron a un acuerdo de al menos 3 votos. Dejarlos rompería `CrossEntropyLoss` (que solo acepta clases `0, 1, 2`).
- **Validación y prueba intactas:** aunque submuestreamos `train` por tiempo, `val` y `prueba` se dejan completos (~9.8k pares) para tener estimaciones precisas y comparables.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si olvidamos filtrar `tabla["label"] != -1`?** PyTorch lanzaría inmediatamente un `IndexError: Target -1 is out of bounds` al calcular `nn.CrossEntropyLoss()` (porque solo existen 3 salidas: índices 0, 1 y 2).
- **¿Qué pasa si submuestreamos también `prueba` a 500 ejemplos?** El margen de error estadístico de la accuracy subiría mucho (±4% en vez de ±0.9%) y sería difícil distinguir diferencias reales entre BiLSTM, Transformer y BERT.

---

## Celda de código #19 — Longitudes, solapamiento léxico y balance de clases en SNLI (Celda 30 del notebook)

### ¿Qué hace esta celda en cristiano?
Analiza las longitudes de premisas e hipótesis, calcula qué fracción de palabras de la hipótesis aparece literalmente en la premisa (`solapamiento`) y dibuja 3 gráficos: barras de balance de clases, histogramas de longitudes y distribución de solapamiento por clase (descubriendo una pista superficial clara: *Implicación* suele tener mucho mayor solapamiento léxico que *Neutral* o *Contradicción*).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `for nombre_columna in ["premise", "hypothesis"]:` | Recorre ambas columnas de texto. |
| 2 | `    snli_train["palabras_" + nombre_columna] = snli_train[nombre_columna].map(contar_palabras)` | Cuenta palabras de cada premisa y cada hipótesis reutilizando `contar_palabras` de la Celda #5. |
| 3 | `print(snli_train[["palabras_premise", "palabras_hypothesis"]].describe(percentiles=[0.5, 0.9, 0.99]).round(2))` | Muestra estadísticas de longitud: premisas ~13 palabras (descripciones de fotos), hipótesis ~7 palabras. |
| 4 | `print("\nLargo medio de la hipótesis por clase (palabras):")` | Encabezado para comprobar si la longitud de la hipótesis delata la clase. |
| 5 | `print(snli_train.groupby("label")["palabras_hypothesis"].mean().rename(dict(enumerate(NOMBRES_CLASES_SNLI))).round(2))` | Muestra el largo medio por clase: *Implicación* es más corta (~6.6 palabras) que *Neutral* (~8.3), porque para hacer algo neutral la gente inventa detalles extra. |
| 8 | `def solapamiento(premisa, hipotesis):` | Mide qué porcentaje de palabras de la hipótesis fueron copiadas/reutilizadas directamente de la premisa. |
| 9 | `    # fracción de palabras de la hipótesis que también aparecen en la premisa` | Comentario explicativo. |
| 10 | `    palabras_premisa = set(palabras_minusculas(premisa))` | Conjunto (*set*) de palabras únicas en minúsculas de la premisa para búsqueda en $O(1)$. |
| 11 | `    palabras_hipotesis = palabras_minusculas(hipotesis)` | Lista de palabras/tokens de la hipótesis. |
| 12 | `    comunes = 0` | Contador de palabras compartidas. |
| 13 | `    for palabra in palabras_hipotesis:` | Recorre cada palabra de la hipótesis. |
| 14 | `        if palabra in palabras_premisa:` | Si esa palabra también aparece en la premisa... |
| 15 | `            comunes = comunes + 1` | ...suma 1 al contador. |
| 16 | `    return comunes / max(1, len(palabras_hipotesis))` | Divide entre el total de palabras de la hipótesis (`max(1, ...)` evita división por cero en hipótesis vacías). |
| 19 | `solapamientos = []` | Lista para guardar el solapamiento de los 100k pares de entrenamiento. |
| 20 | `for posicion in range(len(snli_train)):` | Recorre todas las filas de `snli_train`. |
| 21 | `    solapamientos.append(solapamiento(snli_train["premise"].iloc[posicion], snli_train["hypothesis"].iloc[posicion]))` | Calcula el solapamiento del par actual. |
| 22 | `snli_train["solapamiento"] = solapamientos` | Lo guarda como columna del DataFrame. |
| 24 | `figura, ejes = plt.subplots(1, 3, figsize=(17, 4))` | Prepara 3 paneles en una fila. |
| 25 | `ejes[0].bar(NOMBRES_CLASES_SNLI, np.bincount(snli_train["label"], minlength=3), color=[COLOR_VERDE, COLOR_GRIS, COLOR_NARANJA])` | Gráfico de barras confirmando equilibrio total entre Implicación (verde), Neutral (gris) y Contradicción (naranja). |
| 26 | `ejes[0].set_title("Pares de entrenamiento por clase")` | Título del panel 0. |
| 27 | `ejes[1].hist(snli_train["palabras_premise"], bins=range(0, 50), color=COLOR_AZUL, alpha=0.7, label="Premisa")` | Histograma de longitudes de premisas. |
| 28 | `ejes[1].hist(snli_train["palabras_hypothesis"], bins=range(0, 50), color=COLOR_NARANJA, alpha=0.7, label="Hipótesis")` | Histograma de longitudes de hipótesis superpuesto. |
| 29 | `ejes[1].set_title("Longitud (palabras)")` | Título del panel 1. |
| 30 | `ejes[1].legend()` | Leyenda azul/naranja. |
| 31 | `for clase, color in [(0, COLOR_VERDE), (1, COLOR_GRIS), (2, COLOR_NARANJA)]:` | Recorre las 3 clases con sus colores. |
| 32 | `    ejes[2].hist(snli_train.loc[snli_train["label"] == clase, "solapamiento"], bins=20, alpha=0.5, color=color,` | Dibuja el histograma de densidad (`density=True`) del solapamiento léxico para cada clase... |
| 33 | `                 label=NOMBRES_CLASES_SNLI[clase], density=True)` | ...mostrando el pico verde (Implicación) pegado a `0.8–1.0`. |
| 34 | `ejes[2].set_title("Fracción de palabras de la hipótesis presentes en la premisa")` | Título del panel 2. |
| 35 | `ejes[2].legend()` | Leyenda de clases. |
| 36 | `plt.tight_layout()` | Ajusta márgenes. |
| 37 | `plt.show()` | Renderiza los 3 paneles. |
| 38 | `print("Solapamiento medio por clase:")` | Encabezado del resumen numérico. |
| 39 | `print(snli_train.groupby("label")["solapamiento"].mean().rename(dict(enumerate(NOMBRES_CLASES_SNLI))).round(3))` | Muestra numéricamente que *Implicación* comparte muchas más palabras con la premisa que las otras dos clases. |

### Conceptos y generalidades
- **Atajos heurísticos en [[inferencia-textual|NLI]]:** un modelo perezoso puede acertar muchos casos solo mirando si las palabras de la hipótesis aparecen en la premisa (solapamiento alto → Implicación), pero fallará en casos difíciles como *"Un perro persigue a un gato"* vs. *"Un gato persigue a un perro"* (100% solapamiento, pero ¡Contradicción!).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Por qué usamos `density=True` en el tercer histograma?** Normaliza el área de cada histograma a `1.0`, haciendo comparables las formas de las tres distribuciones incluso si los tamaños de clase no fueran idénticos.

---

## Celda de código #20 — Vocabulario SNLI y palabras de la hipótesis delatoras por clase (Celda 31 del notebook)

### ¿Qué hace esta celda en cristiano?
Cuenta el vocabulario total de SNLI y descubre cuáles son las palabras de la **hipótesis** que aparecen de forma desproporcionada en una sola clase (por ejemplo, `"nobody"`, `"sleeping"`, `"no"` aparecen casi siempre en *Contradicción*, o `"tall"`, `"friends"` en *Neutral*), exponiendo los famosos **artefactos de anotación** de SNLI.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# vocabulario y palabras de la HIPÓTESIS más asociadas a cada clase` | Comentario del análisis de sesgo de anotación. |
| 2 | `conteo_snli = Counter()` | Contador global de palabras (premisas + hipótesis). |
| 3 | `documentos_por_clase = [Counter(), Counter(), Counter()]` | Tres contadores (uno por clase `0, 1, 2`) que cuentan en cuántas hipótesis distintas de esa clase aparece cada palabra. |
| 4 | `for posicion in range(len(snli_train)):` | Recorre todos los pares de entrenamiento. |
| 5 | `    palabras_premisa = palabras_minusculas(snli_train["premise"].iloc[posicion])` | Extrae palabras de la premisa. |
| 6 | `    palabras_hipotesis = palabras_minusculas(snli_train["hypothesis"].iloc[posicion])` | Extrae palabras de la hipótesis. |
| 7 | `    conteo_snli.update(palabras_premisa)` | Acumula en el vocabulario global. |
| 8 | `    conteo_snli.update(palabras_hipotesis)` | Acumula también las de la hipótesis. |
| 9 | `    documentos_por_clase[snli_train["label"].iloc[posicion]].update(set(palabras_hipotesis))` | Suma +1 por cada palabra **única** (`set`) presente en esta hipótesis al contador de su clase (frecuencia de documento, evita que repetir una palabra en la misma frase cuente doble). |
| 10 | `print("Palabras distintas (premisas + hipótesis):", len(conteo_snli))` | Imprime el tamaño del vocabulario por palabras de SNLI. |
| 11 | `print("Las 20 más frecuentes:", [p for p, c in conteo_snli.most_common(20)])` | Muestra las 20 palabras más comunes (muchas relacionadas con descripciones de fotos: `a`, `in`, `man`, `woman`, `wearing`...). |
| 13 | `total_por_clase = np.bincount(snli_train["label"], minlength=3)` | Conteo total de pares por clase. |
| 14 | `for clase in range(3):` | Analiza cada clase (`Implicación`, `Neutral`, `Contradicción`). |
| 15 | `    asociadas = []` | Lista de tuplas `(proporcion, palabra)` para rankear palabras delatoras. |
| 16 | `    for palabra in documentos_por_clase[clase]:` | Recorre las palabras vistas en hipótesis de esa clase. |
| 17 | `        total = documentos_por_clase[0][palabra] + documentos_por_clase[1][palabra] + documentos_por_clase[2][palabra]` | Total de hipótesis (entre las 3 clases) que contienen esa palabra. |
| 18 | `        if total >= (20 if MODO_PRUEBA else 500):` | Exige que la palabra sea suficientemente frecuente (≥ 500 apariciones) para filtrar coincidencias estadísticas de palabras rarísimas. |
| 19 | `            proporcion = documentos_por_clase[clase][palabra] / total` | Calcula $P(\text{clase} \mid \text{palabra en hipótesis})$: si fuera neutra debería valer ~0.33; valores de `0.70–0.90` delatan artefacto de anotación! |
| 20 | `            asociadas.append((proporcion, palabra))` | Guarda la tupla para ordenar. |
| 21 | `    asociadas.sort(reverse=True)` | Ordena de mayor a menor proporción. |
| 22 | `    print("\nHipótesis de clase", NOMBRES_CLASES_SNLI[clase], "- palabras más asociadas:")` | Encabezado por clase. |
| 23 | `    print("  ", [(palabra, round(proporcion, 2)) for proporcion, palabra in asociadas[:12]])` | Imprime el Top-12 de palabras pista de cada clase (p. ej. `nobody`, `sleeping`, `empty`, `cat` en Contradicción; `outdoors`, `animal`, `human` en Implicación). |

### Conceptos y generalidades
- **Artefactos de anotación ([[inferencia-textual]]):** como los anotadores de SNLI escribían rápido miles de hipótesis para fotos de personas en la calle, cuando les pedían una *Contradicción* ponían sistemáticamente *"nobody"*, *"sleeping"*, *"cat"* o *"empty"*. Esta celda destapa ese sesgo antes de entrenar ningún modelo.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos el filtro `if total >= 500`?** La lista se llenaría de palabras raras que aparecieron solo 1 o 2 veces y que casualmente cayeron el 100% (`1.0`) en una clase, ocultando los verdaderos patrones sistemáticos del dataset.

---

## Celda de código #21 — Línea base "solo hipótesis" con Regresión Logística (Celda 33 del notebook)

### ¿Qué hace esta celda en cristiano?
Entrena una simple Regresión Logística sobre unigramas y bigramas **únicamente de la hipótesis** (sin mirar jamás la premisa!) y la compara con la clase mayoritaria (34.3%). El resultado (~62.6%) marca el **listón real mínimo** que cualquier red neuronal debe superar ampliamente para demostrar que de verdad está comparando premisa e hipótesis.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `vectorizador = CountVectorizer(ngram_range=(1, 2), min_df=3, binary=True)` | Crea un vectorizador bolsa de palabras de 1 y 2 palabras consecutivas (`ngram_range=(1, 2)`), ignorando términos con menos de 3 apariciones (`min_df=3`) y marcando presencia/ausencia (`binary=True`). |
| 2 | `X_hipotesis_train = vectorizador.fit_transform(snli_train["hypothesis"])` | Aprende el vocabulario de n-gramas solo en train y construye la matriz dispersa de hipótesis de entrenamiento ([[fit-y-transform]]). |
| 3 | `X_hipotesis_prueba = vectorizador.transform(tablas_snli["prueba"]["hypothesis"])` | Transforma las hipótesis de prueba usando exactamente el vocabulario aprendido en train (sin `fit`). |
| 4 | `solo_hipotesis = LogisticRegression(max_iter=1000)` | Instancia un clasificador lineal clásico con hasta 1 000 iteraciones de optimización para asegurar convergencia. |
| 5 | `solo_hipotesis.fit(X_hipotesis_train, snli_train["label"])` | Entrena la regresión logística intentando predecir la relación lógica **a ciegas**, viendo solo la hipótesis. |
| 6 | `prediccion_solo_hipotesis = solo_hipotesis.predict(X_hipotesis_prueba)` | Predice las clases sobre el conjunto de prueba (se guarda también para el análisis de errores de la Celda #30). |
| 7 | `y_prueba_snli = tablas_snli["prueba"]["label"].to_numpy()` | Extrae las etiquetas reales de prueba como arreglo NumPy. |
| 8 | `exactitud_solo_hipotesis = accuracy_score(y_prueba_snli, prediccion_solo_hipotesis)` | Calcula la exactitud de la trampa "solo hipótesis" (~0.626 = 62.6%). |
| 9 | `exactitud_mayoritaria = (y_prueba_snli == np.bincount(snli_train["label"]).argmax()).mean()` | Calcula la exactitud de predecir siempre la clase más frecuente en train (~0.343 = 34.3%). |
| 10 | `print("Accuracy en prueba -> clase mayoritaria:", round(exactitud_mayoritaria, 4),` | Imprime la referencia aleatoria/mayoritaria... |
| 11 | `      "\| solo hipótesis (regresión logística):", round(exactitud_solo_hipotesis, 4))` | ...al lado del 62.6% de "solo hipótesis": un hallazgo potente que explica por qué un BiLSTM con 65.7% apenas supera este atajo por 3 puntos! |

### Conceptos y generalidades
- **Línea base diagnóstica:** en un problema de 3 clases equilibradas uno pensaría que 65.7% (BiLSTM) es "el doble que el azar (33%)". Pero al medir la línea base "solo hipótesis" (62.6%), descubrimos que el listón real no es 34% sino 63%, haciendo brillar mucho más el salto del Transformer (70.6%) y de BERT (~82–84%).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si llamamos `vectorizador.fit_transform` también sobre `prueba` en la línea 3?** Cometeríamos dos errores graves: [[fuga-de-informacion]] y además cambiaría el número y orden de las columnas, provocando un `ValueError` en `solo_hipotesis.predict(...)` porque las características ya no coincidirían con los pesos aprendidos en train.

---

## Celda de código #22 — Tokenizador subword WordPiece para SNLI con `[CLS]`, `[SEP]` y segmentos (Celda 36 del notebook)

### ¿Qué hace esta celda en cristiano?
Entrena un [[tokenizacion-subword|tokenizador WordPiece]] al estilo de BERT (10 000 piezas, minúsculas, `##` en continuaciones) sobre las premisas e hipótesis de entrenamiento, configura la plantilla de pares `[CLS] premisa [SEP] hipótesis [SEP]` que genera automáticamente los IDs de segmento (`0` para premisa, `1` para hipótesis) y analiza las longitudes para justificar `LARGO_SNLI = 64`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `TAMANO_VOCABULARIO_SNLI = 2000 if MODO_PRUEBA else 10000` | Vocabulario de 10 000 piezas WordPiece para BiLSTM y Transformer desde cero (BERT usará su propio vocabulario preentrenado de 30 522). |
| 2 | `ESPECIALES_SNLI = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]` | Tokens especiales estilo BERT: `[PAD]=0`, `[UNK]=1`, `[CLS]=2` (token clasificador al inicio), `[SEP]=3` (separador entre premisa e hipótesis). |
| 4 | `tokenizador_snli = Tokenizer(models.WordPiece(unk_token="[UNK]"))` | Crea un tokenizador basado en el algoritmo **WordPiece** (el de BERT). |
| 5 | `tokenizador_snli.normalizer = normalizers.BertNormalizer(lowercase=True)` | Normalizador idéntico a BERT *uncased*: pasa a minúsculas, limpia caracteres de control y acentos/espacios raros. |
| 6 | `tokenizador_snli.pre_tokenizer = pre_tokenizers.BertPreTokenizer()` | Divide inicialmente por espacios y separa cada signo de puntuación como un token propio (p. ej. `"snowdrift."` → `["snowdrift", "."]`). |
| 7 | `tokenizador_snli.decoder = decoders.WordPiece()` | Decodificador inverso que quita los prefijos `##` al reconstruir palabras. |
| 8 | `entrenador = trainers.WordPieceTrainer(vocab_size=TAMANO_VOCABULARIO_SNLI, special_tokens=ESPECIALES_SNLI)` | Entrenador WordPiece que construye las 10 000 piezas maximizando la verosimilitud del corpus de entrenamiento. |
| 9 | `tokenizador_snli.train_from_iterator(list(snli_train["premise"]) + list(snli_train["hypothesis"]), entrenador)` | Entrena el tokenizador solo sobre las frases del split de entrenamiento (premisas + hipótesis). |
| 10 | `id_cls = tokenizador_snli.token_to_id("[CLS]")` | Obtiene el ID entero asignado a `[CLS]` (`2`). |
| 11 | `id_sep = tokenizador_snli.token_to_id("[SEP]")` | Obtiene el ID entero asignado a `[SEP]` (`3`). |
| 12 | `tokenizador_snli.post_processor = processors.TemplateProcessing(` | Configura cómo se envuelve automáticamente cada texto o par de textos tras tokenizarlo... |
| 13 | `    single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",` | ...para un par `(A, B)`, construye `[CLS] A [SEP]` con segmento `0` (por defecto) y `B [SEP]` con segmento `:1` (`type_ids = 1`). |
| 14 | `    special_tokens=[("[CLS]", id_cls), ("[SEP]", id_sep)])` | Indica los IDs de `[CLS]` y `[SEP]` que debe insertar la plantilla. |
| 15 | `print("Vocabulario WordPiece:", tokenizador_snli.get_vocab_size())` | Confirma el tamaño final del vocabulario (10 000). |
| 17 | `ejemplo = tokenizador_snli.encode("Two dogs are wrestling in the snowdrift.", "Puppies play outside.")` | Codifica un par de ejemplo (nota la palabra rara `"snowdrift"` que se partirá en subwords con `##`). |
| 18 | `print("Piezas   :", ejemplo.tokens)` | Imprime los tokens resultantes incluyendo `[CLS]`, `[SEP]` y subwords `##`. |
| 19 | `print("IDs      :", ejemplo.ids)` | Imprime sus IDs numéricos. |
| 20 | `print("Segmentos:", ejemplo.type_ids)` | Imprime la máscara de segmentos: `0, 0, ..., 0, 1, 1, ..., 1` (distingue premisa de hipótesis). |
| 22 | `# largo de los pares sin truncar, para elegir LARGO_SNLI` | Comentario del análisis de longitudes antes de activar truncado/padding. |
| 23 | `largos_snli = []` | Lista para guardar el número de piezas de cada par `(premisa, hipótesis)`. |
| 24 | `for codificado in tokenizador_snli.encode_batch(list(zip(snli_train["premise"], snli_train["hypothesis"]))):` | Codifica en bloque todos los pares de entrenamiento sin truncar aún. |
| 25 | `    largos_snli.append(len(codificado.ids))` | Registra el largo total de cada par. |
| 26 | `largos_snli = np.array(largos_snli)` | Convierte a arreglo NumPy para calcular percentiles. |
| 27 | `print("\nPiezas por par -> media:", round(largos_snli.mean(), 1), "\| percentil 99:", np.percentile(largos_snli, 99),` | Muestra media (~26) y percentil 99 (~50)... |
| 28 | `      "\| máximo:", largos_snli.max())` | ...y el máximo absoluto (alguna descripción de foto rarísima muy larga). |
| 29 | `LARGO_SNLI = 64` | Elige `64` piezas como longitud fija: cubre más del 99.8% de los pares sin desperdiciar cómputo. |
| 30 | `print("Pares truncados con LARGO_SNLI =", LARGO_SNLI, ":", (largos_snli > LARGO_SNLI).sum(),` | Cuenta cuántos pares exceden 64 piezas... |
| 31 | `      "(", round((largos_snli > LARGO_SNLI).mean() * 100, 3), "% )")` | ...y su porcentaje diminuto (< 0.2%). |

### Conceptos y generalidades
- **¿Por qué `[CLS]` y `[SEP]`?** En un Transformer encoder, el token `[CLS]` en la posición `0` no significa ninguna palabra concreta: actúa como un "buzón en blanco" que, tras 4 capas de auto-atención mirando tanto la premisa como la hipótesis, resume la relación entre ambas para alimentar a la capa lineal de 3 clases. `[SEP]` marca la frontera exacta entre las dos frases.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si quitamos `:1` en `pair="[CLS] $A [SEP] $B:1 [SEP]:1"`?** Entonces todos los `type_ids` serían `0`, y el embedding de segmentos del Transformer (y de BERT) no distinguiría qué tokens pertenecen a la premisa y cuáles a la hipótesis, confiando únicamente en el token `[SEP]` (peor desempeño en NLI).
- **¿Qué pasa si ponemos `LARGO_SNLI = 20`?** Truncaríamos más de la mitad de los pares cortando gran parte de la hipótesis (que va al final!), haciendo imposible evaluar si implica o contradice a la premisa.

---

## Celda de código #23 — Truncado, padding a 64 y codificación de SNLI (Celda 37 del notebook)

### ¿Qué hace esta celda en cristiano?
Activa truncado y [[padding-de-secuencias|padding]] automáticos a `LARGO_SNLI = 64` en `tokenizador_snli`, codifica los tres splits (`train`, `val`, `prueba`) devolviendo las matrices de IDs (`X`), segmentos (`S`) y etiquetas (`y`), e imprime un ejemplo concreto con sus IDs, segmentos y máscara de relleno.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `tokenizador_snli.enable_truncation(max_length=LARGO_SNLI)` | Activa truncado automático a máximo 64 tokens (para pares, trunca primero la frase más larga conservando `[CLS]` y `[SEP]`). |
| 2 | `tokenizador_snli.enable_padding(length=LARGO_SNLI, pad_id=0, pad_token="[PAD]")` | Activa relleno al final con `0` (`[PAD]`) hasta completar exactamente 64 columnas en todos los pares. |
| 5 | `def codificar_snli(tabla):` | Función auxiliar que convierte un DataFrame de SNLI en las tres matrices NumPy `(ids, segmentos, etiquetas)`. |
| 6 | `    ids = []` | Lista de secuencias de IDs de largo 64. |
| 7 | `    segmentos = []` | Lista de secuencias de `type_ids` (`0` premisa, `1` hipótesis, `0` en padding) de largo 64. |
| 8 | `    for codificado in tokenizador_snli.encode_batch(list(zip(tabla["premise"], tabla["hypothesis"]))):` | Codifica en paralelo todos los pares `(premisa, hipótesis)` de la tabla. |
| 9 | `        ids.append(codificado.ids)` | Añade los 64 IDs del par. |
| 10 | `        segmentos.append(codificado.type_ids)` | Añade los 64 IDs de segmento del par. |
| 11 | `    return np.array(ids, dtype="int64"), np.array(segmentos, dtype="int64"), tabla["label"].to_numpy()` | Devuelve las tres matrices en `int64` listas para PyTorch. |
| 14 | `X_train_snli, S_train_snli, y_train_snli = codificar_snli(tablas_snli["train"])` | Codifica el conjunto de entrenamiento (100k × 64). |
| 15 | `X_val_snli, S_val_snli, y_val_snli = codificar_snli(tablas_snli["val"])` | Codifica validación (~9.8k × 64). |
| 16 | `X_prueba_snli, S_prueba_snli, y_prueba_snli = codificar_snli(tablas_snli["prueba"])` | Codifica prueba (~9.8k × 64). |
| 17 | `print("Entrenamiento:", X_train_snli.shape, "\| validación:", X_val_snli.shape, "\| prueba:", X_prueba_snli.shape)` | Confirma las dimensiones `(N, 64)` de los tres splits. |
| 18 | `print("Ejemplo (primeras 24 posiciones):")` | Encabezado de inspección visual. |
| 19 | `print(" ids      ", X_train_snli[0][:24])` | Muestra los primeros 24 IDs del primer par (empieza con `[CLS]=2`, lleva `[SEP]=3` en medio y al final, luego ceros `[PAD]`). |
| 20 | `print(" segmentos", S_train_snli[0][:24])` | Muestra el cambio de `0` (premisa) a `1` (hipótesis) y de vuelta a `0` en el relleno. |
| 21 | `print(" máscara  ", (X_train_snli[0][:24] != 0).astype(int))` | Muestra `1` donde hay token real y `0` donde hay `[PAD]`. |

### Conceptos y generalidades
- **Coherencia entre IDs, segmentos y máscara:** las tres secuencias tienen exactamente la misma longitud (`64`) y luego en `lotes_pytorch(..., recortar="clasificacion")` las tres se recortan al mismo `largo_real(lote[0])`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si ponemos `pad_id=1` en `enable_padding` en vez de `pad_id=0`?** Se romperían `mascara = tokens != 0` en el Transformer, `(tokens != 0).sum(dim=1)` en la BiLSTM y `largo_real` en `lotes_pytorch`, porque todo el código asume que el relleno es `0`.

---

## Celda de código #24 — Modelos SNLI desde cero: `BiLSTMTorch` y `TransformerClasificadorTorch` (Celda 39 del notebook)

### ¿Qué hace esta celda en cristiano?
Define los dos modelos que se entrenarán desde cero en SNLI: una [[rnn-bidireccional|BiLSTM]] (referencia recurrente que lee la secuencia concatenada de izquierda a derecha y al revés, uniendo ambos últimos estados para clasificar) y un [[transformer|Transformer]] solo-codificador de 4 capas con embeddings de segmento que clasifica tomando el vector de la posición `[CLS]` (posición `0`), exactamente con las mismas dimensiones que BERT mini (`L=4, H=256, A=4`).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `DIMENSION_SNLI = 256` | Dimensión oculta `H=256` (elegida igual que BERT mini `L-4_H-256_A-4` para comparar en igualdad de condiciones). |
| 2 | `CAPAS_SNLI = 4` | Número de bloques codificadores `L=4` (igual que BERT mini). |
| 3 | `DIMENSION_FF_SNLI = 512` | Tamaño oculto de la red *feed-forward* dentro de cada bloque Transformer. |
| 4 | `VOCAB_SNLI = tokenizador_snli.get_vocab_size()` | Tamaño del vocabulario WordPiece propio (`10 000`). |
| 5 | `MODELOS_SNLI = ["BiLSTM", "Transformer", "BERT preentrenado"]` | Lista ordenada de los 3 modelos que compiten en la Parte B. |
| 6 | `COLORES_SNLI = {"BiLSTM": COLOR_GRIS, "Transformer": COLOR_NARANJA, "BERT preentrenado": COLOR_VERDE}` | Paleta de colores consistente para SNLI. |
| 9 | `class BiLSTMTorch(nn.Module):` | Define la referencia recurrente [[rnn-bidireccional|LSTM bidireccional]] para clasificar pares premisa+hipótesis. |
| 10 | `    def __init__(self):` | Constructor de la BiLSTM. |
| 11 | `        super().__init__()` | Inicializa `nn.Module`. |
| 12 | `        self.embedding = nn.Embedding(VOCAB_SNLI, DIMENSION_SNLI)` | Tabla de embeddings `10 000 × 256` (~2.56 M parámetros). |
| 13 | `        self.lstm = nn.LSTM(DIMENSION_SNLI, DIMENSION_SNLI, batch_first=True, bidirectional=True)` | Crea dos [[lstm|LSTM]] en paralelo: una lee `[CLS] premisa [SEP] hipótesis [SEP]` hacia adelante (256 dims) y otra hacia atrás (256 dims). |
| 14 | `        self.dropout = nn.Dropout(0.3)` | Dropout más fuerte (`0.3`) antes de la cabeza clasificadora para frenar el [[sobreajuste]] de la RNN. |
| 15 | `        self.salida = nn.Linear(2 * DIMENSION_SNLI, 3)` | Capa lineal que recibe la concatenación de ambas direcciones (`256 + 256 = 512`) y saca 3 logits (`Implicación`, `Neutral`, `Contradicción`). |
| 17 | `    def forward(self, tokens):` | Paso hacia adelante: solo necesita `tokens` (la BiLSTM lee el `[SEP]` como separador y no usa `segmentos`). |
| 18 | `        largos = (tokens != 0).sum(dim=1).cpu()` | Longitud real (sin `[PAD]`) de cada par en el lote, en CPU para `pack_padded_sequence`. |
| 19 | `        empaquetado = nn.utils.rnn.pack_padded_sequence(self.embedding(tokens), largos, batch_first=True,` | Empaqueta las secuencias para que ninguna de las dos direcciones lea relleno `[PAD]`... |
| 20 | `                                                        enforce_sorted=False)` | ...sin obligar a ordenar el lote por longitud. |
| 21 | `        _, (ultimo_estado, _) = self.lstm(empaquetado)` | Ejecuta la BiLSTM; ignora los estados intermedios y la memoria de celda `c_n`, quedándose con `ultimo_estado` (`h_n`) de forma `(2, lote, 256)` (índice `0` = final hacia adelante, índice `1` = final hacia atrás). |
| 22 | `        resumen = torch.cat([ultimo_estado[0], ultimo_estado[1]], dim=1)` | Concatena ambos resúmenes direccionales → vector `(lote, 512)`. |
| 23 | `        return self.salida(self.dropout(resumen))` | Aplica dropout y proyecta a 3 logits. |
| 26 | `class TransformerClasificadorTorch(nn.Module):` | Define el [[transformer|Transformer]] **solo-encoder** entrenado desde cero en SNLI (arquitectura hermana de BERT mini). |
| 27 | `    def __init__(self):` | Constructor del clasificador Transformer. |
| 28 | `        super().__init__()` | Inicializa `nn.Module`. |
| 29 | `        self.embedding = EmbeddingPosicionalTorch(VOCAB_SNLI, DIMENSION_SNLI, LARGO_SNLI, con_segmentos=True)` | Reutiliza la capa de la Celda #2 activando `con_segmentos=True` para sumar también el embedding de premisa (`0`) vs. hipótesis (`1`). |
| 30 | `        self.bloques = nn.ModuleList()` | Lista registrada de los 4 bloques codificadores. |
| 31 | `        for capa in range(CAPAS_SNLI):` | Apila 4 capas (`CAPAS_SNLI = 4`). |
| 32 | `            self.bloques.append(BloqueCodificadorTorch(DIMENSION_SNLI, CABEZAS, DIMENSION_FF_SNLI))` | Añade cada bloque encoder (Pre-LN + auto-atención 4 cabezas + FFN 512). Nota: **NO** hay máscara causal porque aquí vemos toda la premisa y toda la hipótesis a la vez! |
| 33 | `        self.norma = nn.LayerNorm(DIMENSION_SNLI, eps=1e-6)` | `LayerNorm` final obligatoria en Pre-LN. |
| 34 | `        self.dropout = nn.Dropout(TASA_DROPOUT)` | Dropout `0.1` en la entrada y antes de la capa final. |
| 35 | `        self.salida = nn.Linear(DIMENSION_SNLI, 3)` | Cabeza de clasificación que mapea el vector `[CLS]` (`256`) a 3 clases. |
| 37 | `    def forward(self, tokens, segmentos):` | Recibe `tokens` `(lote, L)` y `segmentos` `(lote, L)`. |
| 38 | `        mascara = tokens != 0` | Máscara booleana de tokens reales (`True` = real, `False` = `[PAD]`). |
| 39 | `        x = self.dropout(self.embedding(tokens, segmentos))` | Combina embedding escalado + posición sinusoidal + segmento + dropout. |
| 40 | `        for bloque in self.bloques:` | Recorre los 4 bloques de auto-atención bidireccional (cada palabra de la premisa mira directamente a cada palabra de la hipótesis y al `[CLS]`). |
| 41 | `            x = bloque(x, mascara)` | Actualiza las representaciones contextuales ignorando `[PAD]`. |
| 42 | `        x = self.norma(x)` | Normaliza las salidas finales. |
| 43 | `        return self.salida(self.dropout(x[:, 0, :]))` | Extrae únicamente la posición `0` (`[CLS]`, forma `(lote, 256)`), aplica dropout y devuelve los 3 logits. |
| 46 | `print("BiLSTM -> parámetros:", contar_parametros(BiLSTMTorch()))` | Imprime el total de parámetros de la BiLSTM (~3.6 M). |
| 47 | `print("Transformer -> parámetros:", contar_parametros(TransformerClasificadorTorch()))` | Imprime el total de parámetros del Transformer desde cero (~4.7 M). |

### Conceptos y generalidades
- **Por qué en SNLI el Transformer vence fácilmente a la BiLSTM (70.6% vs 65.7%):** en la BiLSTM toda la premisa y toda la hipótesis pasan por una cadena secuencial y se comprimen al final en 512 números. En el Transformer, la auto-atención compara **directamente en 1 salto** cada palabra de la hipótesis (*"sleeping"*) con cada palabra de la premisa (*"running"*) y vuelca la conclusión en `[CLS]`.
- **Por qué aquí SÍ es bidireccional (sin máscara causal):** en clasificación/NLI ya tenemos toda la entrada completa desde el inicio; no estamos generando texto paso a paso hacia el futuro.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si en `TransformerClasificadorTorch` pusiéramos `x[:, -1, :]` en vez de `x[:, 0, :]`?** ¡Error garrafal! Debido al *post-padding*, la posición `-1` casi siempre es un token `[PAD]` (cero) al final de la frase (distinta en cada fila), mientras que la posición `0` es **siempre** el token `[CLS]`.
- **¿Qué pasa si en `BiLSTMTorch` usamos `bidirectional=False` (LSTM unidireccional)?** Al leer primero la premisa y luego la hipótesis en un solo sentido, al llegar al final habría olvidado parcialmente detalles del inicio de la premisa; además `self.salida` fallaría por dimensiones (espera `2 * 256 = 512`, no `256`).
- **¿Qué pasa si en `TransformerClasificadorTorch` agregáramos una máscara causal (como en GPT)?** Entonces los tokens de la premisa no podrían ver la hipótesis, y peor aún: el token `[CLS]` en la posición `0` **solo podría mirarse a sí mismo** y sería completamente ciego a toda la frase! El modelo se quedaría en ~34% (azar puro).
- **¿Qué pasa si ponemos `con_segmentos=False` en `TransformerClasificadorTorch`?** El modelo seguiría funcionando porque `[SEP]` marca dónde se separan las frases, pero perdería una señal explícita en cada token sobre si pertenece a la premisa o a la hipótesis, empeorando ligeramente la convergencia y la precisión.

---

## Celda de código #25 — Entrenamiento de BiLSTM y Transformer desde cero en SNLI (Celda 41 del notebook)

### ¿Qué hace esta celda en cristiano?
Entrena (o carga de `salidas/` si ya estaban guardados) los dos modelos entrenados desde cero sobre SNLI (`BiLSTM` y `Transformer`), usando hasta 10 épocas, lotes de 256, `lr=0.001` para BiLSTM y `lr=0.0005` para Transformer, reutilizando exactamente la misma función `entrenar_pytorch(..., tarea="clasificacion")` de la Celda #3.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `EPOCAS_SNLI = 1 if MODO_PRUEBA else 10` | Máximo de 10 épocas (en la práctica el *early stopping* para a BiLSTM en ~5 y a Transformer en ~6). |
| 2 | `TAMANO_LOTE_SNLI = 256` | Lotes de 256 pares premisa–hipótesis por actualización de gradiente. |
| 3 | `historiales_snli = {}` | Diccionario `{(modelo, "PyTorch"): historial}` para las curvas de SNLI. |
| 4 | `modelos_snli = {}` | Diccionario `{nombre: modelo}` que guardará BiLSTM, Transformer y luego BERT. |
| 5 | `tiempos_snli = {}` | Diccionario `{nombre: segundos}` con los tiempos de entrenamiento de SNLI. |
| 7 | `for nombre in ["BiLSTM", "Transformer"]:` | Recorre los dos modelos entrenados desde cero (BERT tiene su propio bucle en la Celda #26 por usar `AdamW`, *warmup* y precisión mixta). |
| 8 | `    tasa = 0.0005 if nombre == "Transformer" else 0.001` | Misma regla de estabilidad que en Tatoeba: tasa menor para el Transformer. |
| 9 | `    if nombre == "BiLSTM":` | La BiLSTM solo recibe los IDs de tokens (1 tensor). |
| 10 | `        entradas_train, entradas_val = [X_train_snli], [X_val_snli]` | Listas de 1 tensor para `BiLSTMTorch.forward(tokens)`. |
| 11 | `    else:` | El Transformer recibe tanto los IDs como los segmentos (2 tensores). |
| 12 | `        entradas_train, entradas_val = [X_train_snli, S_train_snli], [X_val_snli, S_val_snli]` | Listas de 2 tensores para `TransformerClasificadorTorch.forward(tokens, segmentos)`. |
| 13 | `    print("=====", nombre, "=====")` | Separador visual en la salida. |
| 14 | `    torch.manual_seed(SEMILLA)` | Fija la semilla antes de inicializar los pesos de cada modelo. |
| 15 | `    modelo = BiLSTMTorch() if nombre == "BiLSTM" else TransformerClasificadorTorch()` | Instancia el modelo correspondiente. |
| 16 | `    if ya_entrenado("snli", nombre, "PyTorch"):` | Comprueba si ya existe checkpoint guardado en `salidas/`. |
| 17 | `        historial, tiempo = cargar_entrenado(modelo, "snli", nombre, "PyTorch")` | Carga los pesos `.pt` y el historial `.csv` sin reentrenar. |
| 18 | `    else:` | Si no existía checkpoint... |
| 19 | `        historial, tiempo = entrenar_pytorch(modelo, "clasificacion", entradas_train, y_train_snli, entradas_val,` | Llama al bucle común indicando `tarea="clasificacion"` (CrossEntropy estándar sin `ignore_index=0`, recorte dinámico sincronizado)... |
| 20 | `                                             y_val_snli, EPOCAS_SNLI, tasa, TAMANO_LOTE_SNLI)` | ...pasando validación, épocas, tasa y tamaño de lote. |
| 21 | `        guardar_entrenado(modelo, "snli", nombre, "PyTorch", historial, tiempo)` | Guarda inmediatamente el modelo terminado en `salidas/`. |
| 22 | `    historiales_snli[(nombre, "PyTorch")] = historial` | Registra el historial para las gráficas. |
| 23 | `    modelos_snli[nombre] = modelo` | Guarda el modelo en memoria para predecir en prueba. |
| 24 | `    tiempos_snli[nombre] = tiempo` | Guarda el tiempo de entrenamiento. |
| 25 | `    print("->", nombre, "\| épocas:", len(historial["loss"]), "\| mejor val_exactitud:",` | Imprime épocas entrenadas y mejor exactitud de validación... |
| 26 | `          round(max(historial["val_exactitud"]), 4), "\| tiempo:", round(tiempo / 60, 1), "min\n")` | ...junto con los minutos totales. |

### Conceptos y generalidades
- **Reutilización limpia del bucle de entrenamiento:** gracias a que `lotes_pytorch` acepta una lista genérica `entradas` y `entrenar_pytorch` desempaqueta `modelo(*lote)`, exactamente el mismo código entrena modelos de 1 entrada (BiLSTM) y de 2 entradas (Transformer y traducción).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si al Transformer le pasamos `[X_train_snli]` sin `S_train_snli`?** Fallaría inmediatamente con `TypeError: forward() missing 1 required positional argument: 'segmentos'`.

---

## Celda de código #26 — Fine-tuning de BERT mini preentrenado (`AdamW`, warmup lineal y precisión mixta AMP) (Celda 43 del notebook)

### ¿Qué hace esta celda en cristiano?
Descarga **BERT mini** (`google/bert_uncased_L-4_H-256_A-4`: exactamente 4 capas, $d=256$ y 4 cabezas, igual que nuestro Transformer desde cero, pero preentrenado por Google en millones de frases) y su tokenizador oficial, lo envuelve en `BertClasificador` con cabeza lineal de 3 clases y realiza [[fine-tuning|fine-tuning]] durante solo 2 épocas con `AdamW`, *warmup* lineal del 10%, `lr=0.0001` y precisión mixta automática (AMP) si hay GPU.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `NOMBRE_BERT = "google/bert_uncased_L-4_H-256_A-4"` | Identificador en Hugging Face Hub de **BERT mini** (Turc et al., 2019): 4 capas (`L-4`), dimensión 256 (`H-256`), 4 cabezas (`A-4`), en minúsculas (`uncased`). |
| 2 | `EPOCAS_BERT = 1 if MODO_PRUEBA else 2` | Solo **2 épocas** son suficientes en [[fine-tuning|fine-tuning]]: como los pesos ya saben inglés, más épocas suelen provocar [[sobreajuste]] rápido. |
| 3 | `TAMANO_LOTE_BERT = 128` | Lote más pequeño (`128` vs `256`) porque BERT da mejores pasos de fine-tuning con más actualizaciones por época y consume más memoria por su vocabulario de 30.5k. |
| 4 | `tokenizador_bert = AutoTokenizer.from_pretrained(NOMBRE_BERT)` | Descarga el tokenizador WordPiece **exacto** con el que Google preentrenó este BERT (vocabulario de 30 522 piezas; ¡obligatorio usar el suyo, no el nuestro de 10k!). |
| 7 | `def codificar_bert(tabla):` | Función que codifica pares `(premisa, hipótesis)` con el tokenizador oficial de BERT. |
| 8 | `    codificado = tokenizador_bert(list(tabla["premise"]), list(tabla["hypothesis"]), padding="max_length",` | Tokeniza los pares añadiendo `[CLS] premisa [SEP] hipótesis [SEP]`, rellenando hasta `max_length`... |
| 9 | `                                  truncation=True, max_length=LARGO_SNLI, return_tensors="np")` | ...truncando si excede `64` y devolviendo arreglos NumPy. |
| 10 | `    return [codificado["input_ids"], codificado["token_type_ids"], codificado["attention_mask"]]` | Devuelve las **3** matrices que espera BERT: IDs de tokens, IDs de segmento (`0` premisa / `1` hipótesis) y máscara de atención (`1` real / `0` relleno). |
| 13 | `entradas_bert = {}` | Diccionario que almacenará las 3 matrices por cada split. |
| 14 | `for conjunto in ["train", "val", "prueba"]:` | Recorre los tres splits de SNLI. |
| 15 | `    entradas_bert[conjunto] = codificar_bert(tablas_snli[conjunto])` | Codifica cada split con el tokenizador de BERT. |
| 16 | `print("Piezas BERT del ejemplo:", tokenizador_bert.convert_ids_to_tokens(entradas_bert["train"][0][0][:20]))` | Muestra las primeras 20 piezas WordPiece del primer par para verificar `[CLS]`, `[SEP]` y subwords `##`. |
| 19 | `class BertClasificador(nn.Module):` | Envoltorio ligero sobre el modelo de Hugging Face para que tenga exactamente la misma interfaz (`devuelve solo logits`) que BiLSTM y Transformer. |
| 20 | `    # envoltorio para usar las mismas funciones que los demás modelos: devuelve solo los logits` | Comentario explicando por qué existe esta clase envoltorio. |
| 21 | `    def __init__(self):` | Constructor del clasificador BERT. |
| 22 | `        super().__init__()` | Inicializa `nn.Module`. |
| 23 | `        self.bert = AutoModelForSequenceClassification.from_pretrained(NOMBRE_BERT, num_labels=3)` | Carga todos los pesos preentrenados del encoder BERT y le acopla encima una nueva cabeza lineal aleatoria `256 → 3` para clasificar las 3 clases de SNLI. |
| 25 | `    def forward(self, ids, segmentos, mascara):` | Recibe los 3 tensores del lote (en el mismo orden devuelto por `codificar_bert`). |
| 26 | `        return self.bert(input_ids=ids, token_type_ids=segmentos, attention_mask=mascara).logits` | Llama a BERT y extrae solo `.logits` `(lote, 3)` (Hugging Face devuelve un objeto contenedor `SequenceClassifierOutput`). |
| 29 | `def entrenar_bert(modelo, entradas_train, y_train, entradas_val, y_val):` | Bucle especializado de [[fine-tuning]] para BERT: incorpora `AdamW`, *warmup* lineal y precisión mixta automática (AMP en GPU). |
| 30 | `    modelo = modelo.to(dispositivo)` | Mueve BERT a GPU o CPU. |
| 31 | `    tensores_train = [torch.as_tensor(arreglo).to(dispositivo) for arreglo in entradas_train]` | Convierte `[ids, segmentos, mascara]` de entrenamiento a tensores en el dispositivo. |
| 32 | `    tensores_val = [torch.as_tensor(arreglo).to(dispositivo) for arreglo in entradas_val]` | Igual para validación. |
| 33 | `    y_train = torch.as_tensor(y_train, dtype=torch.long).to(dispositivo)` | Etiquetas de entrenamiento en `torch.long`. |
| 34 | `    y_val = torch.as_tensor(y_val, dtype=torch.long).to(dispositivo)` | Etiquetas de validación en `torch.long`. |
| 35 | `    usar_amp = dispositivo == "cuda"` | Activa precisión mixta (`float16`) solo si hay GPU NVIDIA (en CPU `float16` no acelera). |
| 36 | `    escalador = torch.amp.GradScaler("cuda", enabled=usar_amp)` | Escalador de pérdida para AMP: evita que los gradientes pequeños en `float16` se redondeen a cero (*underflow*); si `usar_amp=False`, no hace nada. |
| 37 | `    optimizador = torch.optim.AdamW(modelo.parameters(), lr=0.0001, weight_decay=0.01)` | **AdamW** (Adam con [[regularizacion-l2|decaimiento de pesos desacoplado]] `0.01`) y tasa pequeña **`1e-4`** (BERT mini al ser más pequeño tolera `1e-4`, mientras BERT-base usa `2e-5`/`3e-5`), estándar para fine-tuning de BERT. |
| 38 | `    pasos_totales = EPOCAS_BERT * ((len(y_train) + TAMANO_LOTE_BERT - 1) // TAMANO_LOTE_BERT)` | Calcula el número exacto de pasos de optimizador (división entera redondeando hacia arriba × 2 épocas). |
| 39 | `    programador = get_linear_schedule_with_warmup(optimizador, int(0.1 * pasos_totales), pasos_totales)` | **Planificador de tasa de aprendizaje:** sube `lr` linealmente de `0` a `1e-4` durante el primer **10%** de los pasos (*warmup*, para que la cabeza aleatoria inicial no rompa los pesos preentrenados de BERT) y luego la baja linealmente hasta `0` al final de la época 2. |
| 40 | `    funcion_perdida = nn.CrossEntropyLoss()` | Entropía cruzada estándar sobre las 3 clases. |
| 41 | `    generador = torch.Generator().manual_seed(SEMILLA)` | Generador reproducible para barajar los lotes. |
| 42 | `    historial = {"loss": [], "exactitud": [], "val_loss": [], "val_exactitud": []}` | Diccionario de métricas por época. |
| 43 | `    mejor_perdida = float("inf")` | Récord de mejor `val_loss`. |
| 44 | `    mejores_pesos = None` | Copia de los mejores pesos. |
| 46 | `    inicio = time.time()` | Inicio del cronómetro. |
| 47 | `    for epoca in range(EPOCAS_BERT):` | Bucle sobre las 2 épocas de fine-tuning. |
| 48 | `        modelo.train()` | Activa `Dropout` dentro de BERT. |
| 49 | `        suma_perdida, suma_aciertos, total = 0.0, 0, 0` | Reinicia acumuladores de la época. |
| 50 | `        for lote, y_lote in lotes_pytorch(tensores_train, y_train, TAMANO_LOTE_BERT, True, generador, "clasificacion"):` | Itera lotes de 128 recortando dinámicamente `[ids, segmentos, mascara]` al largo real de `ids` (`lote[0]`). |
| 51 | `            optimizador.zero_grad()` | Limpia gradientes previos. |
| 52 | `            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=usar_amp):` | Contexto de precisión mixta: en GPU ejecuta multiplicaciones de matrices en `float16` (2× más rápido) manteniendo operaciones sensibles en `float32`. |
| 53 | `                logits = modelo(*lote)` | Paso `forward` de BERT (`ids, segmentos, mascara`) → `(lote, 3)`. |
| 54 | `                perdida = funcion_perdida(logits, y_lote)` | Calcula la pérdida del lote. |
| 55 | `            escalador.scale(perdida).backward()` | Escala la pérdida (si hay AMP) y ejecuta *backpropagation*. |
| 56 | `            escalador.unscale_(optimizador)` | Desescala los gradientes antes de recortarlos para que el umbral `1.0` esté en la escala real. |
| 57 | `            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)` | Recorta la norma global del gradiente a `1.0` para estabilidad. |
| 58 | `            escalador.step(optimizador)` | Aplica el paso de `AdamW` (solo si no hubo `NaN`/`Inf` por precisión `float16`). |
| 59 | `            escalador.update()` | Ajusta dinámicamente el factor de escala de AMP para el siguiente lote. |
| 60 | `            programador.step()` | **Importante:** avanza el planificador de *warmup*/decaimiento **en cada lote** (no una vez por época!). |
| 61 | `            suma_perdida = suma_perdida + perdida.item() * len(y_lote)` | Acumula pérdida ponderada por tamaño del lote. |
| 62 | `            suma_aciertos = suma_aciertos + (logits.argmax(dim=1) == y_lote).sum().item()` | Acumula aciertos del lote. |
| 63 | `            total = total + len(y_lote)` | Acumula cantidad de pares procesados. |
| 64 | `        historial["loss"].append(suma_perdida / total)` | Guarda pérdida media de entrenamiento de la época. |
| 65 | `        historial["exactitud"].append(suma_aciertos / total)` | Guarda exactitud de entrenamiento de la época. |
| 67 | `        modelo.eval()` | Apaga `Dropout` para evaluar validación. |
| 68 | `        suma_perdida, suma_aciertos, total = 0.0, 0, 0` | Reinicia acumuladores de validación. |
| 69 | `        with torch.no_grad():` | Desactiva gradientes en validación. |
| 70 | `            for lote, y_lote in lotes_pytorch(tensores_val, y_val, 512, False, None, "clasificacion"):` | Evalúa validación en lotes de 512 con recorte dinámico. |
| 71 | `                logits = modelo(*lote).float()` | Obtiene logits y asegura `float32` (`.float()`) por si se usó AMP. |
| 72 | `                suma_perdida = suma_perdida + funcion_perdida(logits, y_lote).item() * len(y_lote)` | Acumula pérdida de validación. |
| 73 | `                suma_aciertos = suma_aciertos + (logits.argmax(dim=1) == y_lote).sum().item()` | Acumula aciertos de validación. |
| 74 | `                total = total + len(y_lote)` | Acumula total de ejemplos. |
| 75 | `        historial["val_loss"].append(suma_perdida / total)` | Registra `val_loss`. |
| 76 | `        historial["val_exactitud"].append(suma_aciertos / total)` | Registra `val_exactitud`. |
| 77 | `        print("Época", epoca + 1, "- loss:", round(historial["loss"][-1], 4), "- exactitud:",` | Imprime el progreso de la época... |
| 78 | `              round(historial["exactitud"][-1], 4), "- val_loss:", round(historial["val_loss"][-1], 4),` | ...pérdida y exactitud de entrenamiento y validación... |
| 79 | `              "- val_exactitud:", round(historial["val_exactitud"][-1], 4), "-", round(time.time() - inicio), "s")` | ...y segundos transcurridos. |
| 80 | `        if historial["val_loss"][-1] < mejor_perdida:` | Si esta época superó el mejor `val_loss`... |
| 81 | `            mejor_perdida = historial["val_loss"][-1]` | ...actualiza el récord... |
| 82 | `            mejores_pesos = copy.deepcopy(modelo.state_dict())` | ...y guarda copia profunda de los mejores pesos. |
| 83 | `    modelo.load_state_dict(mejores_pesos)` | Restaura la mejor época encontrada. |
| 84 | `    return historial, time.time() - inicio` | Devuelve historial y tiempo total. |
| 87 | `torch.manual_seed(SEMILLA)` | Fija la semilla (afecta la inicialización de la nueva cabeza lineal de 3 clases). |
| 88 | `bert = BertClasificador()` | Descarga/instancia BERT mini con cabeza de 3 clases. |
| 89 | `print("Parámetros BERT mini:", contar_parametros(bert))` | Imprime sus parámetros (~11.2 M: la arquitectura de bloques es idéntica a nuestro Transformer de 4.7 M, la diferencia está casi toda en el vocabulario de 30.5k vs 10k). |
| 90 | `if ya_entrenado("snli", "BERT preentrenado", "PyTorch"):` | Revisa si ya está entrenado en `salidas/`. |
| 91 | `    historial, tiempo = cargar_entrenado(bert, "snli", "BERT preentrenado", "PyTorch")` | Si ya existe, lo carga directo. |
| 92 | `else:` | Si no existe... |
| 93 | `    historial, tiempo = entrenar_bert(bert, entradas_bert["train"], y_train_snli, entradas_bert["val"], y_val_snli)` | ...ejecuta el fine-tuning de 2 épocas (~25 min en CPU)... |
| 94 | `    guardar_entrenado(bert, "snli", "BERT preentrenado", "PyTorch", historial, tiempo)` | ...y guarda pesos e historial en `salidas/`. |
| 95 | `historiales_snli[("BERT preentrenado", "PyTorch")] = historial` | Añade su historial a `historiales_snli`. |
| 96 | `modelos_snli["BERT preentrenado"] = bert` | Guarda el modelo para evaluación. |
| 97 | `tiempos_snli["BERT preentrenado"] = tiempo` | Guarda el tiempo de entrenamiento. |

### Conceptos y generalidades
- **[[transfer-learning]] y [[fine-tuning]]:** nuestro Transformer desde cero y BERT mini tienen **exactamente el mismo esqueleto** (`4 capas, 256 dims, 4 cabezas`), pero BERT salta de **70.6% a ~83% (+12 puntos!) en apenas 2 épocas y un tercio del tiempo**. Esa diferencia es 100% el valor del **preentrenamiento lingüístico** (*Masked Language Modeling* sobre Wikipedia y libros): BERT ya sabe que *"dog"* y *"puppy"* se relacionan, que *"sleeping"* contradice a *"running"* y que *"outdoors"* implica estar fuera de casa.
- **Convención de `attention_mask` en Hugging Face vs. PyTorch:** en Hugging Face `1` = token real y `0` = relleno (justo lo contrario de `key_padding_mask` en `nn.MultiheadAttention`, donde `True` = ignorar).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si hacemos fine-tuning de BERT con `lr = 1e-3` (o `1e-2`) en vez de `1e-4` / `2e-5`–`3e-5`?** **Olvido catastrófico (*catastrophic forgetting*):** al principio la cabeza clasificadora de 3 clases es aleatoria y produce gradientes enormes; multiplicados por un `lr` alto destruyen en los primeros lotes los pesos preentrenados finamente calibrados de BERT, haciendo que colapse al azar (~33%) o rinda peor que un modelo desde cero.
- **¿Qué pasa si le pasáramos a BERT los IDs generados por nuestro `tokenizador_snli` en vez de `tokenizador_bert`?** ¡Catástrofe silenciosa! El ID `512` en nuestro vocabulario puede ser `"dog"`, mientras que en la tabla de embeddings preentrenada de BERT el ID `512` es un token completamente distinto (o `[unused]`). BERT recibiría "ensalada de palabras" sin sentido.
- **¿Qué pasa si quitamos `token_type_ids=segmentos` en `self.bert(...)`?** BERT no sabría explícitamente qué tokens pertenecen a la premisa y cuáles a la hipótesis (aunque todavía vería `[SEP]`), empeorando su rendimiento en inferencia textual.
- **¿Qué pasa si llamamos `programador.step()` una vez por época (fuera del bucle de lotes) en vez de en cada lote?** Como `pasos_totales` se calculó en número de **lotes** (~1 564), llamar `step()` solo 2 veces dejaría el `lr` atrapado al inicio del *warmup* casi en `0` (`~1e-6`) durante las 2 épocas y BERT casi no aprendería!
- **¿Qué pasa si entrenamos BERT durante 15 épocas sin *early stopping*?** En la época 3–4 empezaría a memorizar SNLI (`train_acc → 99%`) mientras `val_loss` sube y la generalización empeora.

---

## Celda de código #27 — Curvas de aprendizaje de SNLI (Celda 44 del notebook)

### ¿Qué hace esta celda en cristiano?
Dibuja lado a lado las [[curvas-de-aprendizaje|curvas de pérdida y exactitud]] de los tres modelos de SNLI (`BiLSTM`, `Transformer` desde cero y `BERT preentrenado`), haciendo visualmente obvio cómo BERT arranca ya en la época 1 muy por encima de donde terminan los otros dos tras 5–6 épocas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `graficar_curvas(historiales_snli, MODELOS_SNLI, COLORES_SNLI, "SNLI")` | Llama a la función de la Celda #3 para comparar las curvas de BiLSTM (gris), Transformer (naranja) y BERT (verde) en SNLI. |

### Conceptos y generalidades
- **Diagnóstico visual del preentrenamiento:** la curva verde de BERT apenas tiene 2 puntos (2 épocas) y ya domina la gráfica con una `val_exactitud` > 0.80, mientras BiLSTM y Transformer necesitan 5–6 épocas para rozar 0.66 y 0.71 y luego sobreajustan.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Por qué la línea verde de BERT parece más corta en el eje X?** Porque BERT solo entrenó 2 épocas (`EPOCAS_BERT = 2`), mientras BiLSTM y Transformer corrieron 5–6 épocas antes de disparar el *early stopping*.

---

## Celda de código #28 — Predicción por lotes y métricas en prueba de SNLI (Celda 45 del notebook)

### ¿Qué hace esta celda en cristiano?
Define `predecir_clases` para inferir en lotes de 1 024 pares sin gradientes, evalúa los 3 modelos entrenados sobre el conjunto de prueba oficial de SNLI (~9 824 pares), registra su `accuracy` y `F1 macro` en `resultados_globales` y muestra la tabla comparativa junto a las dos líneas base (clase mayoritaria y "solo hipótesis").

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def predecir_clases(modelo, entradas):` | Función genérica de inferencia para cualquier clasificador SNLI (1, 2 o 3 tensores de entrada). |
| 2 | `    modelo.eval()` | Desactiva `Dropout` para predecir de forma determinista. |
| 3 | `    tensores = [torch.as_tensor(arreglo) for arreglo in entradas]` | Envuelve los arreglos NumPy como tensores (todavía en CPU para no llenar VRAM de golpe). |
| 4 | `    predicciones = []` | Lista para acumular las predicciones de cada lote. |
| 5 | `    with torch.no_grad():` | Desactiva autograd para velocidad y ahorro de memoria. |
| 6 | `        for inicio in range(0, len(tensores[0]), 1024):` | Procesa de 1 024 en 1 024 pares. |
| 7 | `            lote = [tensor[inicio:inicio + 1024].to(dispositivo) for tensor in tensores]` | Sube solo el lote actual al dispositivo (GPU/CPU). |
| 8 | `            predicciones.append(modelo(*lote).argmax(dim=1).cpu().numpy())` | Ejecuta el modelo, toma la clase con mayor logit (`argmax(dim=1)` → `0`, `1` o `2`) y la devuelve a NumPy CPU. |
| 9 | `    return np.concatenate(predicciones)` | Une los bloques en un solo vector 1D de predicciones `(N_prueba,)`. |
| 12 | `predicciones_snli = {}` | Diccionario `{nombre_modelo: vector_predicciones}` reutilizado en las Celdas #29, #30 y #31. |
| 13 | `for nombre in modelos_snli:` | Recorre `"BiLSTM"`, `"Transformer"` y `"BERT preentrenado"`. |
| 14 | `    if nombre == "BiLSTM":` | Selecciona las entradas que corresponden a la arquitectura actual... |
| 15 | `        entradas = [X_prueba_snli]` | ...solo IDs para BiLSTM. |
| 16 | `    elif nombre == "Transformer":` | Para el Transformer desde cero... |
| 17 | `        entradas = [X_prueba_snli, S_prueba_snli]` | ...IDs + segmentos. |
| 18 | `    else:` | Para BERT preentrenado... |
| 19 | `        entradas = entradas_bert["prueba"]` | ...los 3 tensores de `tokenizador_bert` (`input_ids`, `token_type_ids`, `attention_mask`). |
| 20 | `    modelo = modelos_snli[nombre]` | Toma el modelo entrenado. |
| 21 | `    prediccion = predecir_clases(modelo, entradas)` | Obtiene las clases predichas sobre prueba. |
| 22 | `    predicciones_snli[nombre] = prediccion` | Guarda el vector de predicciones. |
| 23 | `    resultados_globales.append({` | Añade el registro del modelo a la tabla global del notebook. |
| 24 | `        "dataset": "SNLI", "modelo": nombre, "parámetros": contar_parametros(modelo),` | Dataset, nombre y parámetros. |
| 25 | `        "épocas": len(historiales_snli[(nombre, "PyTorch")]["loss"]),` | Épocas corridas. |
| 26 | `        "tiempo (min)": round(tiempos_snli[nombre] / 60, 1),` | Tiempo de entrenamiento en minutos. |
| 27 | `        "métrica principal": "accuracy", "valor": round(accuracy_score(y_prueba_snli, prediccion), 4),` | Exactitud global en prueba ([[metricas-de-clasificacion]]). |
| 28 | `        "métrica secundaria": "F1 macro", "valor 2": round(f1_score(y_prueba_snli, prediccion, average="macro"), 4),` | Promedio no ponderado del F1 de las 3 clases (`average="macro"`). |
| 29 | `    })` | Cierra el diccionario. |
| 31 | `tabla_snli = pd.DataFrame([fila for fila in resultados_globales if fila["dataset"] == "SNLI"])` | Filtra las filas de SNLI en un DataFrame. |
| 32 | `print("Referencias -> clase mayoritaria:", round(exactitud_mayoritaria, 4), "\| solo hipótesis:",` | Recuerda las dos referencias para contextualizar el salto real... |
| 33 | `      round(exactitud_solo_hipotesis, 4))` | ...34.3% (azar/mayoría) y 62.6% (solo hipótesis). |
| 34 | `tabla_snli` | Muestra la tabla final de SNLI. |

### Conceptos y generalidades
- **¿Por qué `accuracy` y `F1 macro` dan casi idénticos en SNLI?** Porque las 3 clases están perfectamente balanceadas (~33.3% cada una) y ningún modelo colapsa en una sola clase; reportar ambos verifica que no hay sesgo oculto hacia una etiqueta.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si metiéramos todo `X_prueba_snli` (~9 824 pares) de golpe sin dividir en lotes de 1 024?** En una GPU con memoria limitada (o en CPU por las matrices de atención $64 \times 64$ en 4 capas × 4 cabezas) podría disparar un pico de RAM/VRAM (`OutOfMemoryError`).

---

## Celda de código #29 — Matrices de confusión y reporte de clasificación de SNLI (Celda 46 del notebook)

### ¿Qué hace esta celda en cristiano?
Dibuja las tres [[matriz-de-confusion|matrices de confusión]] lado a lado (`salidas/snli_confusion.png`) e imprime el `classification_report` detallado (precisión, recall y F1 para *Implicación*, *Neutral* y *Contradicción*) de cada modelo sobre el conjunto de prueba.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(1, 3, figsize=(17, 4.8))` | Crea una fila con 3 subgráficos (uno por modelo SNLI). |
| 2 | `for posicion in range(len(MODELOS_SNLI)):` | Recorre los índices `0, 1, 2`. |
| 3 | `    nombre = MODELOS_SNLI[posicion]` | Obtiene el nombre del modelo correspondiente. |
| 4 | `    ConfusionMatrixDisplay.from_predictions(y_prueba_snli, predicciones_snli[nombre], labels=[0, 1, 2],` | Construye y dibuja la matriz de confusión 3×3 fijando el orden de etiquetas `[0, 1, 2]`... |
| 5 | `                                            display_labels=NOMBRES_CLASES_SNLI, cmap="Blues", ax=ejes[posicion],` | ...etiquetando filas/columnas en español en el eje correspondiente... |
| 6 | `                                            colorbar=False, values_format="d")` | ...sin barra de color repetida y formateando los conteos como enteros (`"d"`, sin notación científica `2.5e+03`). |
| 7 | `    ejes[posicion].set_title(nombre + " — prueba")` | Título de cada matriz. |
| 8 | `plt.tight_layout()` | Ajusta márgenes. |
| 9 | `plt.savefig(os.path.join(DIR_SALIDAS, "snli_confusion.png"), dpi=150)` | Guarda la figura en `salidas/` para el informe. |
| 10 | `plt.show()` | Muestra las 3 matrices. |
| 12 | `for nombre in MODELOS_SNLI:` | Recorre los 3 modelos para el reporte tabular. |
| 13 | `    print("=====", nombre, "=====")` | Separador visual. |
| 14 | `    print(classification_report(y_prueba_snli, predicciones_snli[nombre], target_names=NOMBRES_CLASES_SNLI, digits=3))` | Imprime precisión, recall, F1 y soporte de cada clase con 3 decimales. |

### Conceptos y generalidades
- **Lectura típica en SNLI:** la mayor confusión suele ocurrir con *Neutral* (a menudo un límite sutil entre implicación estricta y suposición razonable), mientras *Implicación* y *Contradicción* se distinguen más limpiamente conforme subimos a BERT.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si omitimos `values_format="d"`?** Matplotlib/sklearn muestra números mayores de 1 000 en notación científica (`2.8e+03`), mucho menos legible en un informe.

---

## Celda de código #30 — Análisis de errores por grupos en SNLI (negación, solapamiento, longitud y "solo hipótesis") (Celda 47 del notebook)

### ¿Qué hace esta celda en cristiano?
Descompone la exactitud de los 3 modelos de SNLI en 4 dimensiones diagnósticas del conjunto de prueba: pares con negación en la hipótesis, pares con solapamiento léxico alto (≥ 80%), cubetas de longitud en piezas, y (la prueba de fuego) **pares donde el atajo "solo hipótesis" acierta vs. donde falla** — demostrando quién realmente entiende la relación premisa–hipótesis y quién solo explota pistas superficiales.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# ¿dónde falla cada modelo? exactitud según grupos de pares de prueba` | Comentario del propósito diagnóstico de esta celda. |
| 2 | `snli_prueba = tablas_snli["prueba"].copy()` | Crea una copia del DataFrame de prueba para añadir columnas de análisis sin alterar el original. |
| 3 | `PALABRAS_NEGACION = {"not", "no", "nobody", "never", "nothing", "none", "nowhere"}` | Conjunto de palabras explícitas de negación en inglés (muy asociadas a contradicciones en SNLI). |
| 6 | `def tiene_negacion(texto):` | Detector sencillo de negaciones en una hipótesis. |
| 7 | `    texto = texto.lower()` | Pasa la hipótesis a minúsculas. |
| 8 | `    if "n't" in texto:` | Detecta contracciones negativas como `don't`, `isn't`, `aren't`, `can't`. |
| 9 | `        return True` | Si contiene `n't`, devuelve `True`. |
| 10 | `    for palabra in palabras_minusculas(texto):` | Recorre las palabras individuales de la hipótesis. |
| 11 | `        if palabra in PALABRAS_NEGACION:` | Comprueba si alguna pertenece al conjunto de negaciones. |
| 12 | `            return True` | Si aparece, devuelve `True`. |
| 13 | `    return False` | Si no encontró ninguna negación, devuelve `False`. |
| 16 | `snli_prueba["negacion"] = snli_prueba["hypothesis"].map(tiene_negacion)` | Marca `True/False` si la hipótesis contiene negación. |
| 17 | `snli_prueba["piezas"] = (X_prueba_snli != 0).sum(axis=1)` | Cuenta cuántas piezas reales (sin `[PAD]`) tiene cada par de prueba. |
| 18 | `solapamientos = []` | Lista para almacenar el solapamiento léxico de cada par de prueba. |
| 19 | `for posicion in range(len(snli_prueba)):` | Recorre el conjunto de prueba. |
| 20 | `    solapamientos.append(solapamiento(snli_prueba["premise"].iloc[posicion], snli_prueba["hypothesis"].iloc[posicion]))` | Reutiliza la función `solapamiento` de la Celda #19. |
| 21 | `snli_prueba["solapamiento alto"] = np.array(solapamientos) >= 0.8` | Etiqueta como `True` los pares donde al menos el 80% de las palabras de la hipótesis aparecen en la premisa. |
| 22 | `snli_prueba["largo"] = pd.cut(snli_prueba["piezas"], [0, 20, 30, 40, 200], labels=["≤20", "21–30", "31–40", ">40"])` | Agrupa las longitudes en 4 intervalos categóricos legibles. |
| 23 | `snli_prueba["solo hipótesis acierta"] = prediccion_solo_hipotesis == y_prueba_snli` | Columna booleana clave: `True` en pares "fáciles con atajo" (donde la regresión logística sin premisa acertó) y `False` en pares "difíciles" que **exigen** leer la premisa. |
| 25 | `for nombre in MODELOS_SNLI:` | Recorre BiLSTM, Transformer y BERT. |
| 26 | `    snli_prueba[nombre] = predicciones_snli[nombre] == y_prueba_snli` | Guarda `True/False` indicando si ese modelo acertó cada ejemplo (el promedio de booleanos es exactamente la accuracy!). |
| 27 | `for agrupador in ["negacion", "solapamiento alto", "largo", "solo hipótesis acierta"]:` | Itera los 4 criterios de diagnóstico. |
| 28 | `    tabla = snli_prueba.groupby(agrupador, observed=True)[MODELOS_SNLI].mean().round(3)` | Calcula la accuracy media de los 3 modelos dentro de cada subgrupo (`observed=True` evita avisos de pandas en columnas categóricas). |
| 29 | `    tabla["pares"] = snli_prueba.groupby(agrupador, observed=True).size()` | Añade el número de ejemplos de cada subgrupo para saber su peso estadístico. |
| 30 | `    print(tabla.to_string(), "\n")` | Imprime la tabla limpia en consola. |
| 31 | `print("Contradicciones entre las hipótesis con negación:",` | Imprime qué porcentaje de las hipótesis con negación son realmente Contradicción (~75–80%)... |
| 32 | `      round((snli_prueba.loc[snli_prueba["negacion"], "label"] == 2).mean(), 3))` | ...explicando por qué casi todos los modelos suben su accuracy cuando hay negación (aunque a veces caen en falsas contradicciones cuando la premisa también negaba algo). |

### Conceptos y generalidades
- **Diagnóstico de atajos vs. razonamiento real ([[inferencia-textual]]):** en el grupo `solo hipótesis acierta == False` (los pares difíciles donde los artefactos de anotación engañan), la BiLSTM se desploma mientras BERT mantiene una ventaja enorme, demostrando que BERT realmente está cruzando el significado de la premisa con la hipótesis.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Por qué usamos `snli_prueba = tablas_snli["prueba"].copy()` en vez de `snli_prueba = tablas_snli["prueba"]`?** Sin `.copy()`, añadir columnas como `"negacion"` o `"BERT preentrenado"` mutaría directamente el DataFrame guardado dentro de `tablas_snli["prueba"]`.

---

## Celda de código #31 — Inspección cualitativa: dónde BERT vence a BiLSTM y dónde falla BERT (Celda 48 del notebook)

### ¿Qué hace esta celda en cristiano?
Cuantifica los desacuerdos entre `BERT preentrenado` y `BiLSTM` en prueba (cuántos pares acierta solo BERT, cuántos solo BiLSTM y cuántos ninguno) e imprime 4 ejemplos aleatorios reproducibles de cada caso interesante ("BERT acierta, BiLSTM falla" y "BERT falla") para leerlos manualmente.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# errores en los que BERT acierta y la BiLSTM falla, y errores de BERT` | Comentario del análisis cualitativo comparativo. |
| 2 | `acierta_bert = snli_prueba["BERT preentrenado"]` | Serie booleana de aciertos de BERT sobre el conjunto de prueba. |
| 3 | `acierta_bilstm = snli_prueba["BiLSTM"]` | Serie booleana de aciertos de BiLSTM sobre prueba. |
| 4 | `print("Pares que solo BERT acierta:", int((acierta_bert & ~acierta_bilstm).sum()),` | Cuenta cuántos ejemplos difíciles rescató BERT donde BiLSTM falló (muchos más que al revés!)... |
| 5 | `      "\| que solo la BiLSTM acierta:", int((~acierta_bert & acierta_bilstm).sum()),` | ...cuántos acertó solo BiLSTM... |
| 6 | `      "\| que ninguno acierta:", int((~acierta_bert & ~acierta_bilstm).sum()))` | ...y cuántos fallaron ambos (a menudo casos ambiguos o de sentido común muy fino). |
| 7 | `for titulo, mascara in [("BERT acierta, BiLSTM falla", acierta_bert & ~acierta_bilstm),` | Recorre dos categorías de ejemplos a inspeccionar: la ventaja de BERT... |
| 8 | `                        ("BERT falla", ~acierta_bert)]:` | ...y los propios errores residuales de BERT. |
| 9 | `    print("\n=====", titulo, "=====")` | Encabezado de sección. |
| 10 | `    for indice in snli_prueba[mascara].sample(4, random_state=SEMILLA).index:` | Toma 4 índices aleatorios reproducibles dentro de cada máscara. |
| 11 | `        fila = snli_prueba.loc[indice]` | Recupera la fila completa del par. |
| 12 | `        print("P:", fila["premise"])` | Imprime la premisa. |
| 13 | `        print("H:", fila["hypothesis"])` | Imprime la hipótesis. |
| 14 | `        print("   real:", NOMBRES_CLASES_SNLI[fila["label"]], "\| BiLSTM:",` | Imprime la etiqueta humana real... |
| 15 | `              NOMBRES_CLASES_SNLI[predicciones_snli["BiLSTM"][indice]], "\| BERT:",` | ...la predicción de la BiLSTM... |
| 16 | `              NOMBRES_CLASES_SNLI[predicciones_snli["BERT preentrenado"][indice]])` | ...y la predicción de BERT. |

### Conceptos y generalidades
- **Valor del conocimiento del mundo preentrenado:** al leer los ejemplos de `"BERT acierta, BiLSTM falla"` suelen aparecer sinónimos y relaciones semánticas que aparecen poco en 100k pares de SNLI (p. ej. *"guitar"* → *"musical instrument"*, *"snow"* → *"winter"*) que BERT ya conocía de Wikipedia.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si en `MODO_PRUEBA` algún grupo tuviera menos de 4 ejemplos?** `.sample(4)` lanzaría `ValueError: Cannot take a larger sample than population`; en modo real (~9.8k pares) siempre hay cientos o miles en ambos grupos.

---

## Celda de código #32 — Tabla global de resultados y exportación a CSV (Celda 51 del notebook)

### ¿Qué hace esta celda en cristiano?
Consolida en un único `DataFrame` los resultados de los **6 modelos** (3 de Tatoeba + 3 de SNLI), lo guarda permanentemente en `salidas/resultados_prueba.csv` y lo muestra en pantalla.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `tabla_resultados = pd.DataFrame(resultados_globales)` | Convierte la lista global de 6 diccionarios (3 de la Celda #14 y 3 de la Celda #28) en una tabla pandas consolidada. |
| 2 | `tabla_resultados.to_csv(os.path.join(DIR_SALIDAS, "resultados_prueba.csv"), index=False)` | Exporta la tabla completa a `salidas/resultados_prueba.csv` sin columna de índice para auditoría y para el informe LaTeX. |
| 3 | `tabla_resultados` | Muestra la tabla resumen final de toda la práctica en el notebook. |

### Conceptos y generalidades
- **Trazabilidad de experimentos:** exportar las métricas finales a CSV asegura que las tablas del informe PDF coincidan exactamente con la última corrida ejecutada del notebook.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si reejecutamos la Celda #14 o #28 dos veces seguidas sin reiniciar `resultados_globales`?** Se añadirían filas duplicadas a `resultados_globales` y aparecerían modelos repetidos en `resultados_prueba.csv` y en la gráfica de la Celda #33.

---

## Celda de código #33 — Gráfica comparativa final: BLEU, accuracy y tiempos (Celda 52 del notebook)

### ¿Qué hace esta celda en cristiano?
Genera la figura resumen de toda la práctica (`salidas/comparacion_modelos.png`) con tres paneles lado a lado: (1) BLEU en prueba de Tatoeba, (2) accuracy en prueba de SNLI con líneas punteadas de referencia (*Solo hipótesis* y *Clase mayoritaria*), y (3) barras horizontales con el tiempo de entrenamiento en minutos de los 6 modelos.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(1, 3, figsize=(18, 4.8))` | Crea una figura panorámica de 3 paneles en una fila. |
| 2 | `for indice, (dataset, nombres, titulo) in enumerate([("Tatoeba", MODELOS_TRADUCCION, "Tatoeba: BLEU en prueba (↑)"),` | Recorre los dos datasets para dibujar los paneles 0 (Tatoeba)... |
| 3 | `                                                     ("SNLI", MODELOS_SNLI, "SNLI: accuracy en prueba (↑)")]):` | ...y 1 (SNLI) con exactamente el mismo código. |
| 4 | `    valores = []` | Lista para recolectar la métrica principal de cada modelo en el orden correcto. |
| 5 | `    colores = []` | Lista con el color asignado a cada barra. |
| 6 | `    for nombre in nombres:` | Recorre los 3 modelos del dataset actual. |
| 7 | `        for fila in resultados_globales:` | Busca en `resultados_globales` la fila correspondiente... |
| 8 | `            if fila["dataset"] == dataset and fila["modelo"] == nombre:` | ...filtrando por dataset y nombre exacto del modelo. |
| 9 | `                valores.append(fila["valor"])` | Añade su métrica principal (BLEU en Tatoeba, accuracy en SNLI). |
| 10 | `        colores.append(COLORES_TRADUCCION[nombre] if dataset == "Tatoeba" else COLORES_SNLI[nombre])` | Toma su color coherente del mapa de colores. |
| 11 | `    barras = ejes[indice].bar(nombres, valores, color=colores)` | Dibuja el gráfico de barras verticales y guarda el contenedor `barras` para poner etiquetas encima. |
| 12 | `    ejes[indice].bar_label(barras, fmt="%.3g", fontsize=9)` | Escribe el número exacto encima de cada barra con 3 cifras significativas (`21.1`, `34.3`, `42.7`, `0.657`, etc.). |
| 13 | `    if dataset == "SNLI":` | En el panel de SNLI añade contexto visual con las dos líneas base. |
| 14 | `        ejes[indice].axhline(exactitud_solo_hipotesis, color="black", linestyle=":", label="Solo hipótesis")` | Línea horizontal punteada negra en ~0.626: muestra visualmente cuán cerca queda BiLSTM del atajo sin premisa. |
| 15 | `        ejes[indice].axhline(exactitud_mayoritaria, color="#bbbbbb", linestyle=":", label="Clase mayoritaria")` | Línea punteada gris clara en ~0.343 (azar/clase mayoritaria). |
| 16 | `        ejes[indice].legend(fontsize=8)` | Muestra la leyenda de las dos líneas de referencia. |
| 17 | `    ejes[indice].set_title(titulo, fontsize=10)` | Pone el título del panel. |
| 19 | `etiquetas_tiempo = []` | Lista de etiquetas `"Dataset · Modelo"` para el tercer panel. |
| 20 | `for posicion in range(len(tabla_resultados)):` | Recorre las 6 filas de `tabla_resultados`. |
| 21 | `    etiquetas_tiempo.append(tabla_resultados["dataset"].iloc[posicion] + " · " + tabla_resultados["modelo"].iloc[posicion])` | Construye cada etiqueta combinada (ej. `"Tatoeba · Transformer"`). |
| 22 | `ejes[2].barh(etiquetas_tiempo, tabla_resultados["tiempo (min)"], color=COLOR_AZUL)` | Dibuja barras horizontales con los minutos de entrenamiento de cada uno de los 6 modelos. |
| 23 | `ejes[2].set_title("Tiempo de entrenamiento (min) en " + ("GPU" if dispositivo == "cuda" else "CPU"), fontsize=10)` | Indica explícitamente en el título si los tiempos fueron medidos en GPU o en CPU. |
| 24 | `plt.tight_layout()` | Ajusta márgenes para evitar solapamientos. |
| 25 | `plt.savefig(os.path.join(DIR_SALIDAS, "comparacion_modelos.png"), dpi=150)` | Guarda la figura en `salidas/` para incluirla en el informe. |
| 26 | `plt.show()` | Muestra la figura en el notebook. |

### Conceptos y generalidades
- **Resumen visual de las 3 generaciones:** de un vistazo se aprecia la progresión **RNN → Atención → Transformer → Transformer preentrenado** tanto en calidad como en costo computacional (en CPU el Transformer desde cero tarda más que las GRU/BiLSTM por las multiplicaciones de atención sobre 3–4 capas, pero BERT mini preentrenado tarda menos que el Transformer desde cero —25 min vs 70 min— porque solo necesita 2 épocas!).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Por qué en el panel de tiempos el Transformer tarda más que la GRU en CPU, si en teoría los Transformers son "más paralelizables"?** Porque las frases de Tatoeba son cortas (~7 piezas) y en CPU con 12 hilos el costo extra de 3+3 capas con atención multi-cabeza + FFN (10.1 M parámetros) pesa más que el cuello de botella secuencial de 1 capa GRU (6.9 M); en GPU con secuencias largas (512+ tokens), la ventaja paralela del Transformer frente a RNNs sí se vuelve abrumadora.

---

## Celda de código #34 — Guardado de los 3 tokenizadores en JSON y verificación de `salidas/` (Celda 53 del notebook)

### ¿Qué hace esta celda en cristiano?
Guarda en `salidas/` los 3 tokenizadores entrenados desde cero (`tokenizador_bpe_en.json`, `tokenizador_bpe_es.json` y `tokenizador_wordpiece_snli.json`) para que cualquier modelo `.pt` guardado sea 100% reutilizable en el futuro, y lista alfabéticamente todos los artefactos generados en `salidas/`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# los pesos de cada modelo ya se guardaron al entrenarlo; faltan los tokenizadores` | Comentario recordando que un modelo de NLP es inútil sin su vocabulario/tokenizador exacto. |
| 2 | `tokenizador_en.save(os.path.join(DIR_SALIDAS, "tokenizador_bpe_en.json"))` | Serializa el tokenizador BPE inglés completo (vocabulario, reglas de fusión, `Metaspace`) a JSON. |
| 3 | `tokenizador_es.save(os.path.join(DIR_SALIDAS, "tokenizador_bpe_es.json"))` | Serializa el tokenizador BPE español a JSON. |
| 4 | `tokenizador_snli.save(os.path.join(DIR_SALIDAS, "tokenizador_wordpiece_snli.json"))` | Serializa el tokenizador WordPiece de SNLI (incluidos normalizador, `TemplateProcessing`, truncado y padding) a JSON. |
| 5 | `print(sorted(os.listdir(DIR_SALIDAS)))` | Imprime la lista ordenada de todos los archivos producidos (`.pt`, `.csv`, `.json`, `.png`) confirmando que no falta ningún entregable. |

### Conceptos y generalidades
- **Empaquetado completo de modelos de NLP:** guardar solo el `.pt` no basta; sin el `.json` del tokenizador exacto (mismo mapeo `pieza ↔ ID`), los pesos del `nn.Embedding` y de la capa de salida no sabrían a qué subword corresponde cada índice.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
- **¿Qué pasa si borramos los `.json` y mañana entrenamos de nuevo el BPE con un dataset ligeramente distinto para cargar el `.pt` viejo?** Los IDs de las palabras cambiarían y el modelo traduciría completo galimatías porque sus pesos esperarían el mapeo antiguo.

---

## Cheat-sheet de defensa oral ("¿Qué pasaría si...?")

### Tabla resumen de cambios y consecuencias (para tener a un vistazo)

| Cambio en el código | Consecuencia inmediata | Por qué ocurre |
|---|---|---|
| Quitar `attn_mask=futuro` (máscara causal) en el decoder Transformer | Pérdida de entrenamiento cae rapidísimo, **BLEU en prueba se desploma** | Hace trampa mirando el token futuro con *teacher forcing*; en inferencia el futuro no existe |
| Quitar `key_padding_mask=~mascara` | Baja calidad y atención desperdiciada en `[PAD]` | `softmax` reparte peso hacia vectores de relleno `0` |
| Olvidar la negación `~` en `key_padding_mask=mascara` | **Fallo catastrófico / `NaN`** | PyTorch interpreta `True` = *ignorar*; sin `~` ignora las palabras reales y solo mira `[PAD]` |
| Poner `0` en vez de `-1e9` en `masked_fill` de Bahdanau | El relleno recibe peso positivo alto | $e^0 = 1$, mientras $e^{-10^9} \approx 0$ tras `softmax` |
| Quitar `ignore_index=0` en `CrossEntropyLoss` (Tatoeba) | El modelo aprende a escupir `[PAD]` | ~70% de la matriz destino son ceros; predecir `0` baja artificialmente la pérdida |
| Poner `ignore_index=0` en SNLI | **Fallo grave (~66% tope)** | En SNLI `0` es la clase **Implicación**, ¡no es relleno! |
| Quitar `codificacion_posicional` | Transformer se vuelve bolsa de palabras | La auto-atención es invariante al orden: no distingue *"perro muerde hombre"* de *"hombre muerde perro"* |
| Quitar `nn.init.normal_(..., std=d**-0.5)` manteniendo `* sqrt(d)` | **Bug real de la P6:** `val_loss` empeora de ~1.61 a ~2.26 | `nn.Embedding` arranca en `±1`; `×16` lo lleva a `±16` y tapa por completo la posición (`±1`) |
| Cambiar Pre-LN por Post-LN sin warmup | Entrenamiento inestable o peor convergencia | Post-LN tiene gradientes grandes al inicio; Pre-LN mantiene una autopista residual limpia |
| Quitar conexiones residuales (`x + ...`) | El modelo apenas aprende | Los gradientes se degradan al cruzar 3–4 bloques y se pierde la identidad de cada token |
| Poner `cabezas = 5` con `dimension = 256` | **`AssertionError` inmediato** | `embed_dim` (256) debe ser divisible exactamente por `num_heads` |
| Usar `BiLSTM` / `BiGRU` en el **decoder** de traducción | **Imposible en inferencia** | Leer hacia atrás requiere conocer palabras españolas que todavía no se han generado |
| Usar *teacher forcing* en inferencia | **Imposible en producción** | En una frase nueva no existe la traducción humana de referencia |
| Usar `lr = 1e-3` en fine-tuning de BERT | **Olvido catastrófico** (colapsa o rinde pésimo) | Gradientes iniciales de la cabeza aleatoria destruyen los pesos preentrenados de Google |
| Usar `tokenizador_snli` con BERT preentrenado | **Ensalada de palabras** (accuracy ~33%) | Cada ID apunta a una fila totalmente distinta en la tabla de embeddings preentrenada de BERT |
| Quitar el recorte dinámico (`recortar="no"`) | **Mismo resultado exacto**, pero **2–3× más lento** | Se desperdicia cómputo en columnas 100% llenas de `[PAD]` que luego se enmascaran |
| Hacer split aleatorio por filas en Tatoeba | **Fuga de datos** (BLEU falsamente alto) | 12 448 frases inglesas tienen múltiples traducciones; la misma frase caería en train y prueba |
| No filtrar `label == -1` en SNLI | **`IndexError` en `CrossEntropyLoss`** | Las etiquetas válidas son solo `0, 1, 2`; `-1` indica falta de consenso humano |
| Clasificar en `x[:, -1, :]` en vez de `x[:, 0, :]` en Transformer SNLI | **Fallo severo** | Con *post-padding*, la última posición casi siempre es `[PAD]`, mientras `0` es siempre `[CLS]` |
| Usar lista Python `[]` en vez de `nn.ModuleList()` | Los bloques **no se entrenan** | PyTorch no registra sus parámetros en `.parameters()` ni los mueve con `.to(dispositivo)` |

---

### 20 preguntas aleatorias de defensa oral (con respuestas cortas listas para decir)

1. **Profesor: ¿Por qué el Seq2Seq sin atención se desploma en frases largas (BLEU 7.1 en 15+ palabras) y cómo lo arregla Bahdanau?**
   > Porque el encoder GRU tiene que comprimir toda la frase inglesa en **un solo vector de 256 números** (`ultimo_estado`), creando un cuello de botella. Con atención Bahdanau guardamos el estado de **cada** palabra inglesa y, en cada paso del decoder, calculamos un promedio ponderado (`contexto`) mirando las palabras inglesas relevantes para la palabra española que toca escribir (el BLEU en 15+ sube de 7.1 a 22.4).

2. **Profesor: Explícame qué hace la línea `nn.init.normal_(self.embedding.weight, mean=0.0, std=dimension ** -0.5)` en `EmbeddingPosicionalTorch`.**
   > Corrige un bug real que nos salió al pasar el Transformer de Keras a PyTorch: PyTorch inicializa `nn.Embedding` con desviación `1`, y al multiplicar por $\sqrt{256}=16$ (como dice el paper original) los embeddings quedan en `±16`, aplastando la codificación posicional que está en `[-1, 1]`. Inicializando con desviación $1/\sqrt{d}$ hacemos que `embedding * √d` tenga escala `~1` y conviva en igualdad con la posición.

3. **Profesor: ¿Por qué en `BloqueCodificadorTorch` pasamos `key_padding_mask=~mascara` con el símbolo `~`?**
   > Porque nuestra `mascara = fuente != 0` tiene `True` en las palabras reales y `False` en `[PAD]`, pero `nn.MultiheadAttention` de PyTorch usa la convención contraria: `True` significa *"ignora esta posición"*. Sin el `~`, ignoraríamos las palabras reales y atenderíamos solo al relleno.

4. **Profesor: ¿Qué diferencia hay entre la máscara de relleno y la máscara causal, y dónde va cada una?**
   > La **máscara de relleno** bloquea los `[PAD]` y va en el encoder y en la atención cruzada. La **máscara causal** (`torch.triu(..., diagonal=1)`) bloquea las posiciones futuras y va **solo en la auto-atención del decoder** de traducción, para impedir que al entrenar con *teacher forcing* el modelo haga trampa mirando la respuesta siguiente.

5. **Profesor: ¿Por qué el Transformer de SNLI NO lleva máscara causal?**
   > Porque SNLI es clasificación de un par completo `(premisa, hipótesis)`: las dos frases ya existen enteras desde el principio y queremos atención **bidireccional** para que cada palabra de la premisa mire a cada palabra de la hipótesis y el token `[CLS]` en la posición `0` pueda ver todo el par.

6. **Profesor: ¿Por qué usamos `pack_padded_sequence` en `Seq2SeqTorch` y `BiLSTMTorch`?**
   > Como rellenamos al final (*post-padding*), sin `pack_padded_sequence` la GRU/LSTM seguiría leyendo ceros de `[PAD]` después de terminada la frase, corrompiendo `ultimo_estado`. Empaquetando, la RNN se detiene exactamente en el último token real de cada frase del lote.

7. **Profesor: ¿Cuál es la diferencia entre `destino_entrada` y `destino_salida` en Tatoeba?**
   > Es el esquema de **teacher forcing**: si la traducción es `"ve ."`, `destino_entrada` es `[[BOS], "ve", "."]` y `destino_salida` es `["ve", ".", [EOS]]`, corrido exactamente un paso. Así, en cada posición `t`, el decoder recibe los tokens reales hasta `t` y aprende a predecir `t+1`.

8. **Profesor: ¿Qué hace `largo_real` dentro de `lotes_pytorch` y afecta a las métricas?**
   > Busca la última columna del lote que tiene al menos un token distinto de `0` y recorta el relleno sobrante de ese mini-lote. Como las máscaras y `pack_padded_sequence` ya ignoraban los ceros, **no cambia absolutamente nada del resultado matemático**, pero acelera el entrenamiento 2–3×.

9. **Profesor: ¿Por qué elegimos BPE/WordPiece en vez de vocabulario por palabras completas?**
   > En Tatoeba el español tiene el doble de palabras distintas que el inglés (26k vs 13k) y casi la mitad aparecen una sola vez por las conjugaciones verbales (*habla, hablamos, hablaríamos…*). Subword mantiene un vocabulario fijo compacto (8k/10k), parte palabras raras en raíz + desinencia (`▁hablar` + `ía` + `mos`) y elimina casi por completo los `[UNK]`.

10. **Profesor: ¿Qué hace `pre_tokenizers.Metaspace()` en el BPE de Tatoeba?**
    > Sustituye cada espacio por el símbolo `▁` pegado al inicio de la palabra siguiente (`"▁hablar"`). Así el tokenizador recuerda dónde empiezan las palabras y `decoders.Metaspace()` puede reconstruir los espacios exactos al traducir de vuelta a texto.

11. **Profesor: ¿Por qué dividimos Tatoeba por frase inglesa única en vez de un split aleatorio de filas?**
    > Porque 12 448 frases inglesas tienen varias traducciones válidas (hasta 24). Si dividiéramos por filas, la misma frase inglesa caería en `train` y en `prueba` con dos traducciones distintas, causando **fuga de información** e inflando falsamente el BLEU.

12. **Profesor: ¿Por qué `referencias_prueba` repite `referencias[0]` cuando una frase tiene menos traducciones que el máximo?**
    > `sacrebleu` exige que todas las listas de referencias tengan la misma longitud (`N_frases`). En BLEU el conteo de n-gramas usa el máximo sobre las referencias, así que repetir una referencia ya presente (`referencias[0]`) es matemáticamente neutro, a diferencia de rellenar con `""` que rompería la penalización por longitud.

13. **Profesor: ¿Qué diferencia hay entre BLEU y chrF?**
    > BLEU compara n-gramas de **palabras** (1 a 4) y castiga igual cambiar una letra de una conjugación que inventarse otra palabra. chrF compara n-gramas de **caracteres**, por lo que da crédito parcial a errores morfológicos menores (*"hablaba"* vs *"hablaban"*), siendo más informativo en español.

14. **Profesor: ¿Por qué el mapa de atención de `Seq2Seq + atención` se ve como una diagonal limpia y el del Transformer más difuso?**
    > Porque `Seq2Seq + atención` tiene una única capa y una única cabeza de atención, así que concentra toda la alineación palabra-a-palabra ahí. En el Transformer graficamos solo el **promedio de 4 cabezas del último bloque**, y la alineación se reparte entre capas y cabezas especializadas.

15. **Profesor: ¿Qué demuestra la línea base "solo hipótesis" en SNLI (62.6%)?**
    > Que SNLI tiene fuertes **artefactos de anotación**: palabras en la hipótesis como *"nobody"* o *"sleeping"* delatan *Contradicción* sin mirar la premisa. Por eso 62.6% es el listón real a batir (no el 34.3% del azar), evidenciando que la BiLSTM (65.7%) apenas supera ese atajo, mientras Transformer (70.6%) y BERT (~83%) sí razonan sobre el par.

16. **Profesor: ¿Para qué sirven `token_type_ids` (segmentos) y `[CLS]` en Transformer SNLI y BERT?**
    > `token_type_ids` vale `0` en la premisa y `1` en la hipótesis, sumando un embedding entrenable que dice explícitamente de qué frase viene cada token. `[CLS]` en la posición `0` agrega mediante auto-atención el resumen global de la relación entre ambas frases y alimenta la capa lineal `256 → 3`.

17. **Profesor: ¿Por qué BERT mini arrasa al Transformer desde cero en SNLI si tienen exactamente 4 capas, $d=256$ y 4 cabezas?**
    > Porque el esqueleto es idéntico, pero BERT mini viene **preentrenado** por Google sobre millones de frases de libros y Wikipedia (*Masked Language Modeling*). Ya conoce sinónimos, relaciones semánticas y sentido común, mientras nuestro Transformer solo vio 100k pares de pies de foto.

18. **Profesor: ¿Por qué entrenamos BERT con `AdamW`, `lr = 1e-4`, *warmup* lineal del 10% y solo 2 épocas?**
    > En *fine-tuning* queremos adaptar con cuidado pesos preentrenados, no destruirlos. El *warmup* protege esos pesos al principio mientras la cabeza lineal aleatoria de 3 clases se estabiliza; la tasa baja y el decaimiento lineal evitan el **olvido catastrófico**, y 2 épocas bastan antes de sobreajustar.

19. **Profesor: ¿Qué hace `torch.amp.GradScaler` junto con `torch.autocast` en `entrenar_bert`?**
    > En GPU activan precisión mixta (`float16`), acelerando el cómputo ~2×. Como los gradientes muy pequeños pueden redondearse a cero en `float16`, `GradScaler` multiplica la pérdida antes de `.backward()`, desescala antes de `clip_grad_norm_` (`unscale_`) y omite el paso si detecta desbordamiento. En CPU quedan desactivados automáticamente (`enabled=False`).

20. **Profesor: ¿Por qué en `BloqueDecodificadorTorch` usamos Pre-LN (`x + subcapa(norma(x))`) y luego añadimos `self.norma_decodificador` al final de `TransformerTorch`?**
    > Pre-LN deja una ruta residual directa sin normalizaciones en medio, lo que estabiliza el gradiente sin necesitar un *warmup* delicado. Como el último bloque termina en una suma residual `x + dropout(h)` sin normalizar, se coloca una `LayerNorm` final antes de la capa `salida` para mantener controladas las magnitudes de los logits.
