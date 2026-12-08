---
titulo: Guía línea por línea del código — Práctica 4
tags: [practica, guia, codigo, defensa]
categoria: practica
practica: practica4
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, imagenes-como-datos, orden-de-ejes-nchw-nhwc, normalizacion-min-max, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, media, desviacion-estandar, histograma-y-boxplot, transfer-learning, convolucion, kernel-filtro, mapa-de-caracteristicas, max-pooling, padding-y-stride, funciones-de-activacion, cnn, red-neuronal, mlp, dropout, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, tensorflow-keras, pytorch, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste, validacion-cruzada, early-stopping, aumento-de-datos, pesos-de-clase]
---

# Guía línea por línea del código — Práctica 4 (CNN en TensorFlow/Keras y PyTorch con CIFAR-10 y SVHN)

> Esta guía explica **cada una de las 37 celdas de código** del notebook `practica4_cnn_cifar10_svhn.ipynb`, línea por línea, pensada para una **defensa oral** en la que el profesor puede señalar cualquier línea al azar y preguntar *"¿qué hace esto?"* o *"¿qué pasaría si cambiamos X por Y?"*.
>
> Para la visión general de la práctica, los resultados comentados y la guía de ejecución, revisa [[practica4/GUIA_DUMMIES|Guía general de la Práctica 4]]. Los fundamentos de Keras `Sequential`, PyTorch `nn.Module` y métricas generales también están conectados con [[practica3/GUIA_DUMMIES|Guía general de la Práctica 3]].

---

## Mapa mental y generalidades (para dummies)

Antes de entrar al detalle de cada línea, ten grabadas estas 6 ideas clave. Si las dominas, el 90 % de las preguntas del examen oral salen solas.

### 1. Imágenes a color: NHWC vs NCHW (`transpose` y `ascontiguousarray`)
Una imagen a color de 32×32 píxeles no es una tabla plana, sino un **cubo de 3 capas superpuestas** (Rojo, Verde, Azul: RGB) donde cada número entero (`uint8`) va de `0` (apagado) a `255` (máxima intensidad): en total $32 \times 32 \times 3 = 3\,072$ números por imagen (ver [[imagenes-como-datos]]).

Cuando juntamos $N$ imágenes en un tensor 4D, cada librería espera los ejes en un orden distinto (ver [[orden-de-ejes-nchw-nhwc]]):
- **NHWC** = `(N, Alto, Ancho, Canales)` → `(N, 32, 32, 3)`. Lo usan **TensorFlow / Keras**, **Matplotlib** (`plt.imshow`) y **CIFAR-10** al cargarse.
- **NCHW** = `(N, Canales, Alto, Ancho)` → `(N, 3, 32, 32)`. Lo usa **PyTorch** (`nn.Conv2d`) y así viene **SVHN** originalmente desde `torchvision`.

Por eso verás dos permutaciones clave en el notebook:
- Al cargar SVHN: `.transpose(0, 2, 3, 1)` pasa de `(N, C, H, W)` a `(N, H, W, C)` para unificarlo con CIFAR-10, graficarlo y pasarlo a Keras.
- Al preparar datos para PyTorch: `.transpose(0, 3, 1, 2)` pasa de `(N, H, W, C)` a `(N, C, H, W)`.
- Siempre envolvemos con `np.ascontiguousarray(...)` porque `.transpose()` solo cambia las "etiquetas de salto" (*strides*) sin reordenar los bytes en RAM; PyTorch y las operaciones vectorizadas son mucho más rápidas (y evitan errores de vista no contigua) cuando los bytes están realmente ordenados de corrido en memoria.

### 2. ¿Cómo funciona una convolución 2D?
En vez de conectar cada píxel con todas las neuronas, una capa de [[convolucion|convolución 2D]] desliza pequeños filtros ([[kernel-filtro|kernels]], aquí de `3×3`) por toda la imagen como si fueran una lupa que busca patrones locales (bordes verticales, horizontales, manchas de color, texturas):
- **Canales de entrada vs canales de salida (filtros):**
  - Un **solo filtro** en una capa con $C_{\text{in}}$ canales de entrada tiene tamaño $K \times K \times C_{\text{in}}$ (NO es 2D, atraviesa TODOS los canales de entrada a la vez y suma el resultado en un único número por posición) más **1 sesgo** (*bias*).
  - Si la capa tiene $F$ filtros (`out_channels = F`), produce **$F$ [[mapa-de-caracteristicas|mapas de características]]** apilados en la dimensión de canales.
  - **Fórmula exacta de parámetros de una capa convolucional:**
    $$\text{Parámetros} = (K_h \times K_w \times C_{\text{in}} + 1) \times F$$
    Ejemplo de nuestra `Conv1` ($3\times 3$, 3 canales RGB, 32 filtros): $(3 \times 3 \times 3 + 1) \times 32 = 28 \times 32 = 896$ parámetros.
- **Fórmula del tamaño espacial de salida** (ver [[padding-y-stride]]):
  $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - K}{S} \right\rfloor + 1$$
  donde $H_{\text{in}}$ es el alto de entrada, $P$ el *padding* (relleno de ceros en los bordes), $K$ el tamaño del kernel y $S$ el *stride* (salto).
  - Con `padding="valid"` ($P=0$), $K=3$, $S=1$: $32 \to (32 + 0 - 3)/1 + 1 = 30$ (se pierde 1 píxel por cada borde).
  - Con `padding="same"` ($P=1$ para $K=3$), $S=1$: $32 \to (32 + 2 - 3)/1 + 1 = 32$ (se conserva el tamaño exacto).

### 3. ¿Qué hace `MaxPool2d` (`MaxPooling2D`)?
El [[max-pooling]] divide cada mapa de características en cuadrículas de $2\times 2$ (con paso `stride=2`, sin solaparse) y se queda únicamente con el **valor máximo** de cada cuadrícula:
- **Reduce alto y ancho a la mitad** ($32 \to 16 \to 8 \to 4$), dividiendo por 4 la cantidad de números y el cómputo de la siguiente capa.
- **No tiene pesos aprendibles** (0 parámetros).
- Aporta **invarianza a pequeños desplazamientos**: si un borde se mueve 1 píxel a la derecha, sigue cayendo en el mismo bloque $2\times 2$ y el máximo no cambia.

### 4. Flujo exacto de dimensiones y parámetros de nuestra CNN (356 810 parámetros)
| Capa | Operación | Salida Keras (NHWC) | Salida PyTorch (NCHW) | Parámetros |
|---|---|---|---|---|
| Entrada | Imagen normalizada $[0, 1]$ | `(32, 32, 3)` | `(3, 32, 32)` | 0 |
| Bloque 1 | `Conv 3×3 (32, same) + ReLU` → `MaxPool 2×2` → `Dropout(0.25)` | `(16, 16, 32)` | `(32, 16, 16)` | $(3\cdot 3\cdot 3 + 1)\cdot 32 = 896$ |
| Bloque 2 | `Conv 3×3 (64, same) + ReLU` → `MaxPool 2×2` → `Dropout(0.25)` | `(8, 8, 64)` | `(64, 8, 8)` | $(3\cdot 3\cdot 32 + 1)\cdot 64 = 18\,496$ |
| Bloque 3 | `Conv 3×3 (128, same) + ReLU` → `MaxPool 2×2` → `Dropout(0.25)` | `(4, 4, 128)` | `(128, 4, 4)` | $(3\cdot 3\cdot 64 + 1)\cdot 128 = 73\,856$ |
| Aplanado | `Flatten()` | `(2048,)` | `(2048,)` | 0 |
| Densa | `Dense/Linear(128) + ReLU` → `Dropout(0.5)` | `(128,)` | `(128,)` | $(2048 + 1)\cdot 128 = 262\,272$ |
| Salida | `Dense/Linear(10)` (+ Softmax en Keras / logits en PyTorch) | `(10,)` | `(10,)` | $(128 + 1)\cdot 10 = 1\,290$ |
| **Total** | | | | **356 810** |

### 5. ¿Por qué una CNN aplasta a una MLP (DNN densa) en imágenes?
1. **Conserva la estructura 2D:** una [[mlp|MLP]] aplana la imagen desde el inicio (`32×32×3 → 3072`), destruyendo qué píxel es vecino de cuál. La [[cnn|CNN]] procesa vecindarios locales 2D.
2. **Pesos compartidos e invarianza a traslación:** el mismo filtro 3×3 recorre toda la imagen; si aprende a detectar la rueda de un auto arriba a la izquierda, también la detecta abajo a la derecha sin aprender pesos nuevos.
3. **Menos parámetros y mejor generalización:** en el experimento de la sección 4.5, la DNN densa tiene **820 874 parámetros** (más del doble) y apenas logra **41.5 %** en CIFAR-10, mientras que la CNN propuesta con **356 810 parámetros** alcanza **74.2 %** en validación (+33 puntos con menos de la mitad de pesos).

### 6. Contraste CIFAR-10 vs SVHN y Keras vs PyTorch
- **CIFAR-10 vs SVHN:** ambos tienen imágenes RGB `32×32×3` y 10 clases. CIFAR-10 está perfectamente **balanceado** (5 000 por clase), tiene objetos complejos en fondos variados (más difícil: ~74–75 % accuracy). SVHN tiene **desbalance ~3:1** (el dígito `1` es 18.9 % y el `9` solo 6.4 %, por la ley de Benford), dígitos vecinos que distraen y menor contraste, pero reconocer formas de dígitos es más fácil (~91–92 % accuracy); por el desbalance hay que vigilar el **F1 macro**, no solo la accuracy.
- **Keras vs PyTorch:** en Keras (`Sequential`) todo es más declarativo (`fit`, `evaluate`, `predict`, NHWC, `padding="same"`, `softmax` en la última capa + `categorical_crossentropy` con etiquetas one-hot). En PyTorch (`nn.Module`) controlas manualmente cada paso (`zero_grad` → `forward` → `loss` → `backward` → `step`, `train()`/`eval()`, `torch.no_grad()`, NCHW, `padding=1`, logits crudos + `nn.CrossEntropyLoss` con etiquetas enteras `long`).

---

## Celda de código #1 — Imports, configuración, semillas y versiones (Celda 2 del notebook)

**¿Qué hace esta celda en cristiano?**
Importa todas las librerías necesarias para análisis de datos, gráficas, deep learning ([[tensorflow-keras|TensorFlow/Keras]] y [[pytorch|PyTorch]]) y métricas de evaluación; silencia los avisos informativos de TensorFlow, crea la carpeta `salidas/`, fija los colores y la semilla aleatoria `42` para que los experimentos sean reproducibles, e imprime las versiones y núcleos de CPU disponibles.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `import os` | Importa el módulo estándar `os` para interactuar con el sistema operativo (variables de entorno, crear carpetas, listar archivos). |
| 2 | `import time` | Importa `time` para cronometrar cuántos segundos tarda el entrenamiento y la evaluación de cada modelo. |
| 4 | `os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"     # oculta mensajes informativos de TensorFlow` | Configura la variable de entorno **antes** de importar TensorFlow para que C++ oculte mensajes `INFO` (`0`) y `WARNING` (`1`), mostrando solo `ERROR` (`2`) y `FATAL` (`3`). Mantiene el notebook limpio. |
| 6 | `import numpy as np` | Importa NumPy con el alias `np` para manipular tensores/arreglos numéricos (imágenes, promedios, convolución manual, índices). |
| 7 | `import pandas as pd` | Importa Pandas como `pd` para armar tablas comparativas (`DataFrame`) y guardar CSVs en `salidas/`. |
| 8 | `import matplotlib.pyplot as plt` | Importa Matplotlib (`pyplot`) como `plt` para dibujar imágenes, histogramas, curvas de aprendizaje y matrices de confusión. |
| 10 | `import tensorflow as tf` | Importa TensorFlow; aquí lo usamos tanto para `tf.nn.conv2d`/`tf.nn.max_pool` (Fase 2) como base de Keras (Fase 3–4). |
| 11 | `from tensorflow import keras` | Importa la API de alto nivel Keras dentro de TensorFlow (`Sequential`, `Model`, `Input`, `optimizers`, `utils`). |
| 12 | `from tensorflow.keras import layers` | Importa el catálogo de capas de Keras (`Conv2D`, `MaxPooling2D`, `Dropout`, `Flatten`, `Dense`). |
| 14 | `import torch` | Importa PyTorch para tensores, autograd, guardado de pesos y control de hilos/semillas. |
| 15 | `from torch import nn` | Importa el submódulo `nn` de PyTorch con los bloques de redes neuronales (`Module`, `Conv2d`, `MaxPool2d`, `Linear`, `CrossEntropyLoss`). |
| 16 | `from torch.utils.data import TensorDataset, DataLoader` | Importa `TensorDataset` (empaqueta `(X, y)`) y `DataLoader` (entrega mini-lotes mezclados en cada época). |
| 17 | `from torchvision import datasets` | Importa los descargadores oficiales de datasets de visión (`CIFAR10` y `SVHN`), evitando escribir código manual para leer binarios o `.mat`. |
| 19 | `from sklearn.model_selection import train_test_split` | Importa la función para dividir entrenamiento en `train` + `val` de forma estratificada ([[train-test-split]]). |
| 20 | `from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,` | Primera línea de importación de métricas escalares de clasificación (exactitud, precisión, recall y F1; ver [[metricas-de-clasificacion]]). |
| 21 | `                             classification_report, confusion_matrix, ConfusionMatrixDisplay)` | Segunda línea: importa el reporte detallado por clase, la matriz de confusión numérica y su visualizador gráfico ([[matriz-de-confusion]]). |
| 23 | `os.makedirs("salidas", exist_ok=True)` | Crea la carpeta `salidas` en el directorio actual para guardar modelos y CSVs; `exist_ok=True` evita que falle si ya existía. |
| 25 | `COLOR_AZUL = "#2a78d6"` | Constante hexadecimal de color azul usada consistentemente para entrenamiento y CIFAR-10 en todas las gráficas. |
| 26 | `COLOR_NARANJA = "#eb6834"` | Constante hexadecimal naranja usada para validación/prueba y SVHN en las gráficas. |
| 27 | `SEMILLA = 42` | Constante entera con la semilla fija para hacer reproducibles divisiones de datos, pesos iniciales y orden de lotes. |
| 29 | `keras.utils.set_random_seed(SEMILLA)   # semillas de Python, NumPy y TensorFlow` | Fija de un solo golpe las semillas de `random` (Python), `np.random` (NumPy) y `tf.random` (TensorFlow). |
| 30 | `torch.manual_seed(SEMILLA)` | Fija la semilla del generador aleatorio de PyTorch en CPU (necesario porque `keras.utils.set_random_seed` no toca PyTorch). |
| 32 | `print("TensorFlow:", tf.__version__, "\| Keras:", keras.__version__, "\| PyTorch:", torch.__version__)` | Imprime las versiones exactas de las tres librerías para documentar el entorno de ejecución. |
| 33 | `print("Hilos de CPU para PyTorch:", torch.get_num_threads())` | Muestra cuántos hilos de CPU usará PyTorch para paralelizar operaciones matriciales/convolucionales (por ejemplo, 12 núcleos). |

### Conceptos y generalidades
- **Reproducibilidad:** fijar semillas hace que dos ejecuciones inicien con los mismos pesos y reciban los mismos lotes, permitiendo comparar cambios de arquitectura de forma justa.
- **Nota sobre `oneDNN`:** a diferencia de la Práctica 3, aquí **no** ponemos `os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"`. En una CNN hay muchísimas convoluciones y oneDNN (biblioteca de optimización de CPU de Intel) las acelera drásticamente; el único costo son diferencias diminutas (en el 4.º decimal) por el orden de redondeo en punto flotante.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"` *después* de `import tensorflow as tf`?**
   No surte efecto: el motor C++ de TensorFlow lee esa variable en el instante en que se importa el módulo, así que seguirían saliendo todos los mensajes informativos y warnings de CPU/oneDNN.
2. **¿Qué pasa si añadimos `os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"` como en la Práctica 3?**
   Los resultados de TensorFlow se volverían ligeramente más deterministas bit a bit, pero el entrenamiento de las CNN en CPU sería notablemente más lento porque se desactivan las primitivas convolucionales vectorizadas (AVX/oneDNN).
3. **¿Qué pasa si quitamos `exist_ok=True` en `os.makedirs("salidas", exist_ok=True)`?**
   La primera vez funcionaría, pero al re-ejecutar el notebook lanzaría un `FileExistsError` y detendría la celda.
4. **¿Qué pasa si no fijamos `SEMILLA` o solo fijamos la de Keras y no `torch.manual_seed(SEMILLA)`?**
   Cada corrida en PyTorch arrancaría con pesos aleatorios diferentes y el resultado cambiaría ligeramente en cada ejecución, haciendo menos reproducible la comparación entre frameworks y experimentos.

---

## Celda de código #2 — Carga de CIFAR-10 y SVHN y adaptación de ejes (Celda 4 del notebook)

**¿Qué hace esta celda en cristiano?**
Descarga (o lee de la carpeta `datos/`) las particiones oficiales de entrenamiento y prueba de **CIFAR-10** y **SVHN** usando `torchvision.datasets`, convierte las etiquetas en arreglos de NumPy y reorganiza las imágenes de SVHN del formato PyTorch `(N, 3, 32, 32)` al formato estándar de imagen `(N, 32, 32, 3)` para que ambos datasets queden exactamente iguales.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `cifar_entrenamiento = datasets.CIFAR10(root="datos", train=True, download=True)` | Carga el conjunto oficial de entrenamiento de CIFAR-10 (50 000 imágenes) desde `datos/`; si no existe localmente, lo descarga automáticamente. |
| 2 | `cifar_prueba = datasets.CIFAR10(root="datos", train=False, download=True)` | Carga el conjunto oficial de prueba de CIFAR-10 (10 000 imágenes). `train=False` pide el bloque de test reservado. |
| 4 | `imagenes_cifar = cifar_entrenamiento.data                       # ya viene (N, 32, 32, 3)` | Extrae el arreglo NumPy con los píxeles de entrenamiento de CIFAR-10; `torchvision` ya lo guarda internamente como `(50000, 32, 32, 3)` en `uint8`. |
| 5 | `etiquetas_cifar = np.array(cifar_entrenamiento.targets)` | Convierte `.targets` (que en `CIFAR10` es una lista de Python) en un `np.ndarray` para poder indexar con máscaras, usar `np.bincount`, etc. |
| 6 | `imagenes_cifar_prueba = cifar_prueba.data` | Extrae el arreglo NumPy `(10000, 32, 32, 3)` de las imágenes de prueba de CIFAR-10. |
| 7 | `etiquetas_cifar_prueba = np.array(cifar_prueba.targets)` | Convierte la lista de etiquetas de prueba de CIFAR-10 en un arreglo NumPy 1D de longitud 10 000. |
| 9 | `clases_cifar = ["Avión", "Automóvil", "Pájaro", "Gato", "Ciervo",` | Define la lista de nombres en español para las clases 0 a 4 de CIFAR-10, en el orden oficial del dataset. |
| 10 | `                "Perro", "Rana", "Caballo", "Barco", "Camión"]` | Completa la lista con las clases 5 a 9 de CIFAR-10 (usada en gráficas, reportes y matrices de confusión). |
| 12 | `svhn_entrenamiento = datasets.SVHN(root="datos", split="train", download=True)` | Carga la partición de entrenamiento de SVHN (73 257 imágenes) desde `datos/train_32x32.mat` (requiere `scipy` internamente). Nota que SVHN usa `split="train"` en lugar de `train=True`. |
| 13 | `svhn_prueba = datasets.SVHN(root="datos", split="test", download=True)` | Carga la partición oficial de prueba de SVHN (26 032 imágenes) desde `datos/test_32x32.mat`. |
| 15 | `# SVHN viene (N, 3, 32, 32): se pasa a (N, 32, 32, 3) como CIFAR` | Comentario guía: recuerda por qué la siguiente línea permuta los ejes de SVHN de NCHW a NHWC para igualarlo a CIFAR-10. |
| 16 | `imagenes_svhn = np.ascontiguousarray(svhn_entrenamiento.data.transpose(0, 2, 3, 1))` | `svhn_entrenamiento.data` viene como `(N, 3, 32, 32)` (NCHW). `.transpose(0, 2, 3, 1)` mueve el eje de canales (índice 1) al final → `(N, 32, 32, 3)` (NHWC). `np.ascontiguousarray` reordena físicamente la memoria RAM para que las operaciones posteriores sean rápidas y seguras. |
| 17 | `etiquetas_svhn = np.array(svhn_entrenamiento.labels)` | Convierte las etiquetas de SVHN (aquí el atributo se llama `.labels`, no `.targets`) a arreglo NumPy. `torchvision` ya corrige el dígito `0` (en el `.mat` original venía como `10`). |
| 18 | `imagenes_svhn_prueba = np.ascontiguousarray(svhn_prueba.data.transpose(0, 2, 3, 1))` | Hace exactamente la misma conversión NCHW → NHWC + copia contigua en RAM para las imágenes de prueba de SVHN. |
| 19 | `etiquetas_svhn_prueba = np.array(svhn_prueba.labels)` | Convierte las etiquetas de prueba de SVHN en un arreglo NumPy 1D de longitud 26 032. |
| 21 | `clases_svhn = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]` | Lista de strings con el nombre de cada clase de SVHN (los 10 dígitos decimales) para títulos y reportes. |

### Conceptos y generalidades
- **[[imagenes-como-datos]]** y **[[orden-de-ejes-nchw-nhwc]]**: incluso dentro de la misma librería (`torchvision`), `CIFAR10.data` guarda NHWC `(N, 32, 32, 3)` mientras `SVHN.data` guarda NCHW `(N, 3, 32, 32)`. Unificarlos desde el principio permite reutilizar **exactamente las mismas funciones** de EDA, visualización y preprocesamiento para los dos datasets.
- **Inconsistencias de API en `torchvision`**: `CIFAR10` usa `train=True/False` y `.targets`, mientras que `SVHN` usa `split="train"/"test"/"extra"` y `.labels`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos `.transpose(0, 2, 3, 1)` en `imagenes_svhn`?**
   `imagenes_svhn` quedaría `(73257, 3, 32, 32)`. Al intentar graficar con `plt.imshow(imagenes[indice])` explotaría con `TypeError: Invalid shape (3, 32, 32) for image data`, y Keras fallaría porque espera `(32, 32, 3)`.
2. **¿Qué pasa si usamos `.reshape(-1, 32, 32, 3)` en lugar de `.transpose(0, 2, 3, 1)`?**
   ¡Desastre silencioso! `reshape` NO mueve los canales al final; simplemente lee todos los píxeles rojos seguidos, luego los verdes y luego los azules y los parte en grupos de 3, destruyendo por completo la imagen (se vería como ruido con bandas repetidas 3 veces) y la CNN no aprendería nada útil.
3. **¿Qué pasa si quitamos `np.ascontiguousarray(...)`?**
   Todo seguiría teniendo la misma `shape`, pero el arreglo sería una vista no contigua (*non-contiguous view*). Algunas funciones rápidas en C/NumPy o PyTorch irían más lentas o lanzarían errores si luego intentaras usar `.view()` o `.tobytes()` sin copia contigua.
4. **¿Qué pasa si en SVHN usamos `split="extra"` en vez de `split="train"`?**
   `split="extra"` tiene más de 531 000 imágenes adicionales (~1.3 GB). Multiplicaría por 7 el tiempo de entrenamiento en CPU y desbordaría la memoria/tiempo razonable de la práctica.

---

## Celda de código #3 — Descripción de dimensiones, tipos y memoria (Celda 6 del notebook)

**¿Qué hace esta celda en cristiano?**
Define una función `describir` que funciona como una "radiografía rápida" de cualquier dataset de imágenes: imprime las formas de entrenamiento y prueba, el tipo de dato (`uint8`), las clases únicas presentes, el rango mínimo-máximo de píxeles (`0` a `255`) y cuántos megabytes ocupa en RAM. Luego la ejecuta para CIFAR-10 y SVHN.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def describir(nombre, imagenes, etiquetas, imagenes_prueba, etiquetas_prueba):` | Declara una función reutilizable para no copiar y pegar el mismo bloque de `print` dos veces (principio DRY). |
| 2 | `    print("=====", nombre, "=====")` | Imprime un encabezado visual para separar la ficha técnica de cada dataset. |
| 3 | `    print("Entrenamiento:", imagenes.shape, "\| tipo:", imagenes.dtype)` | Muestra las dimensiones `(N, 32, 32, 3)` y el tipo de cada píxel (`uint8`: entero sin signo de 8 bits, 1 byte por valor). |
| 4 | `    print("Prueba       :", imagenes_prueba.shape)` | Muestra la cantidad y dimensiones de las imágenes de prueba (10 000 en CIFAR-10, 26 032 en SVHN). |
| 5 | `    print("Etiquetas    :", etiquetas.shape, "\| tipo:", etiquetas.dtype, "\| valores:", np.unique(etiquetas))` | Verifica que las etiquetas sean 1D, enteros y exactamente `[0 1 2 3 4 5 6 7 8 9]` (comprueba que SVHN no trae la etiqueta `10` para el cero). |
| 6 | `    print("Píxel mínimo:", imagenes.min(), "\| máximo:", imagenes.max())` | Confirma que los píxeles están sin normalizar en el rango `[0, 255]`, justificando dividir por `255.0` en la Fase 3. |
| 7 | `    print("Memoria (entrenamiento, uint8):", round(imagenes.nbytes / 1e6, 1), "MB")` | Calcula el tamaño real del arreglo en megabytes (`nbytes` devuelve el total de bytes ocupados; dividido entre `1e6` da MB decimales). |
| 8 | `    print()` | Imprime una línea en blanco para dejar aire entre los reportes de los dos datasets. |
| 11 | `describir("CIFAR-10", imagenes_cifar, etiquetas_cifar, imagenes_cifar_prueba, etiquetas_cifar_prueba)` | Ejecuta la radiografía sobre CIFAR-10 (`(50000, 32, 32, 3)`, ~153.6 MB en `uint8`). |
| 12 | `describir("SVHN", imagenes_svhn, etiquetas_svhn, imagenes_svhn_prueba, etiquetas_svhn_prueba)` | Ejecuta la radiografía sobre SVHN (`(73257, 32, 32, 3)`, ~225.0 MB en `uint8`). |

### Conceptos y generalidades
- **[[imagenes-como-datos]]**: en `uint8`, 1 píxel de 1 canal ocupa 1 byte. Al convertir luego a `float32` (4 bytes), la memoria se **cuadriplica** (225 MB en `uint8` pasan a ~900 MB en `float32`, más otra copia NCHW para PyTorch → ~1.8 GB). Revisar `nbytes` desde la EDA evita quedarse sin RAM más adelante.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si convertimos los datos a `float64` (por defecto en Python/NumPy si divides `uint8 / 255.0` sin `.astype("float32")`)?**
   Cada número ocuparía 8 bytes en vez de 1 byte (`uint8`) o 4 bytes (`float32`): SVHN en RAM pasaría de 225 MB a **1.8 GB** por copia, y los entrenamientos serían más lentos sin ganar precisión útil.
2. **¿Qué pasa si `np.unique(etiquetas)` hubiera mostrado `[1, 2, ..., 10]` en SVHN (como viene en el archivo `.mat` original sin `torchvision`)?**
   `to_categorical(y, 10)` y `nn.CrossEntropyLoss()` explotarían con `IndexError: Target 10 is out of bounds`, porque las clases deben indexarse de `0` a `C - 1` (`0..9`).

---

## Celda de código #4 — Visualización de 3 ejemplos por clase (Celda 8 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja una cuadrícula de 3 filas × 10 columnas para CIFAR-10 y otra para SVHN, mostrando 3 imágenes reales de cada una de las 10 clases. Sirve para inspeccionar visualmente qué tan difíciles son los datos antes de entrenar nada.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def mostrar_ejemplos(imagenes, etiquetas, nombres_clases, titulo, cantidad_por_clase=3):` | Define la función de visualización; `cantidad_por_clase=3` es un parámetro opcional con valor por defecto de 3 ejemplos por columna. |
| 2 | `    plt.figure(figsize=(12, 1.4 * cantidad_por_clase + 0.6))` | Crea el lienzo con ancho 12 pulgadas y alto proporcional al número de filas (`1.4 * 3 + 0.6 = 4.8`) más un margen para el título general. |
| 3 | `    for clase in range(10):` | Recorre cada una de las 10 clases (columnas `0` a `9`). |
| 4 | `        posiciones_clase = np.where(etiquetas == clase)[0]` | Busca todos los índices del dataset donde la etiqueta coincide con `clase`. `np.where` devuelve una tupla `(indices,)` y `[0]` extrae el arreglo 1D de índices. |
| 5 | `        for fila in range(cantidad_por_clase):` | Recorre las `3` filas para tomar 3 ejemplos distintos de esa misma clase. |
| 6 | `            indice = posiciones_clase[fila]` | Selecciona el `fila`-ésimo ejemplo perteneciente a esa clase (0, 1 o 2). |
| 7 | `            plt.subplot(cantidad_por_clase, 10, fila * 10 + clase + 1)` | Activa la casilla correspondiente en la malla de `3×10`. En Matplotlib los subplots se numeran desde `1` leyendo fila por fila, por eso `fila * 10 + clase + 1`. |
| 8 | `            plt.imshow(imagenes[indice])` | Muestra la imagen RGB `(32, 32, 3)` tal cual (Matplotlib interpreta `uint8` en `[0, 255]` directamente como color RGB). |
| 9 | `            plt.axis("off")` | Oculta los ejes y números `0..31` de cada miniatura para que la cuadrícula quede limpia y legible. |
| 10 | `            if fila == 0:` | Comprueba si estamos en la fila superior de la cuadrícula. |
| 11 | `                plt.title(str(clase) + " " + nombres_clases[clase], fontsize=9)` | Pone el nombre de la clase (ej. `"0 Avión"`) solo encima de la primera fila como encabezado de columna. |
| 12 | `    plt.suptitle(titulo)` | Agrega el título principal centrado en la parte superior de toda la figura. |
| 13 | `    plt.tight_layout()` | Ajusta automáticamente los márgenes para que títulos e imágenes no se encimen. |
| 14 | `    plt.show()` | Renderiza la figura completa en la salida de la celda. |
| 17 | `mostrar_ejemplos(imagenes_cifar, etiquetas_cifar, clases_cifar, "CIFAR-10 — tres ejemplos por clase")` | Genera la cuadrícula de 30 imágenes de ejemplo para CIFAR-10. |
| 18 | `mostrar_ejemplos(imagenes_svhn, etiquetas_svhn, clases_svhn, "SVHN — tres ejemplos por clase")` | Genera la cuadrícula de 30 imágenes de ejemplo para SVHN. |

### Conceptos y generalidades
- **Inspección visual en EDA:** mirar las imágenes reales revela detalles que ninguna tabla numérica muestra: en CIFAR-10 a 32×32 cuesta distinguir gatos de perros o ciervos de caballos; en SVHN aparecen **dígitos vecinos** a los lados (la etiqueta solo corresponde al dígito del centro) y hay fotos con dígitos claros sobre fondo oscuro y viceversa.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos el `[0]` en `np.where(etiquetas == clase)[0]`?**
   `posiciones_clase` sería una tupla de longitud 1 que contiene todo el arreglo adentro; entonces `posiciones_clase[0]` devolvería *todos* los índices en vez de uno, y `posiciones_clase[1]` lanzaría `IndexError: tuple index out of range`.
2. **¿Qué pasa si olvidamos el `+ 1` en `plt.subplot(cantidad_por_clase, 10, fila * 10 + clase + 1)`?**
   En el primer bucle (`fila=0, clase=0`), el índice sería `0`, y Matplotlib lanza `ValueError: num must be an integer with 1 <= num <= 30`, porque la numeración de `subplot` empieza en 1, no en 0.

---

## Celda de código #5 — Conteo y tabla de distribución de clases (Celda 10 del notebook)

**¿Qué hace esta celda en cristiano?**
Cuenta cuántas imágenes hay de cada clase (0 a 9) tanto en entrenamiento como en prueba para ambos datasets, arma una tabla comparativa con el porcentaje de cada dígito en SVHN y calcula la razón de desbalance entre la clase más frecuente y la menos frecuente en SVHN (~2.98×).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `conteo_cifar = np.bincount(etiquetas_cifar)` | Cuenta cuántas veces aparece cada entero `0..9` en el entrenamiento de CIFAR-10 (da `[5000, 5000, ..., 5000]`). |
| 2 | `conteo_cifar_prueba = np.bincount(etiquetas_cifar_prueba)` | Cuenta las apariciones de cada clase en la prueba de CIFAR-10 (`[1000, 1000, ..., 1000]`). |
| 3 | `conteo_svhn = np.bincount(etiquetas_svhn)` | Cuenta las apariciones de cada dígito `0..9` en el entrenamiento de SVHN (el `1` llega a 13 861, el `9` cae a 4 659). |
| 4 | `conteo_svhn_prueba = np.bincount(etiquetas_svhn_prueba)` | Cuenta las apariciones de cada dígito en la prueba de SVHN (mantiene una proporción casi idéntica al entrenamiento). |
| 6 | `tabla_clases = pd.DataFrame({` | Inicia la creación de una tabla (`DataFrame`) de 10 filas (una por clase) comparando CIFAR-10 y SVHN lado a lado. |
| 7 | `    "CIFAR-10 clase": clases_cifar,` | Columna con el nombre de cada clase de CIFAR-10. |
| 8 | `    "CIFAR train": conteo_cifar,` | Columna con el conteo de entrenamiento de CIFAR-10. |
| 9 | `    "CIFAR test": conteo_cifar_prueba,` | Columna con el conteo de prueba de CIFAR-10. |
| 10 | `    "SVHN dígito": clases_svhn,` | Columna con el dígito de SVHN (`"0"` a `"9"`). |
| 11 | `    "SVHN train": conteo_svhn,` | Columna con el conteo de entrenamiento de SVHN. |
| 12 | `    "SVHN test": conteo_svhn_prueba,` | Columna con el conteo de prueba de SVHN. |
| 13 | `    "SVHN % train": (conteo_svhn / len(etiquetas_svhn) * 100).round(2),` | Calcula el porcentaje que representa cada dígito sobre el total de 73 257 imágenes de SVHN, redondeado a 2 decimales. |
| 14 | `})` | Cierra el diccionario y termina de construir el `DataFrame`. |
| 15 | `print("SVHN: clase más frecuente / menos frecuente =", round(conteo_svhn.max() / conteo_svhn.min(), 2))` | Calcula el índice de desbalance (`13861 / 4659 ≈ 2.98`): el dígito `1` aparece casi 3 veces más que el `9`. |
| 16 | `tabla_clases` | Al ser la última expresión de la celda, Jupyter la muestra renderizada como tabla HTML bonita. |

### Conceptos y generalidades
- **[[desbalance-de-clases]]**: CIFAR-10 es perfectamente balanceado (10 % por clase), mientras que SVHN tiene desbalance natural ~3:1 (por la ley de Benford en números de casas: los números empiezan mucho más por `1`, `2`, `3` que por `8` o `9`).
- **Implicación directa en evaluación:** en SVHN, la *accuracy* global está dominada por los dígitos frecuentes (`1`, `2`, `3`). Por eso en la Fase 4 reportamos **F1 macro** (todas las clases pesan igual, 1/10 cada una) además de accuracy y F1 weighted.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si evaluamos SVHN *solo* mirando `accuracy`?**
   Podríamos tener un modelo mediocre en el dígito `9` o `0` (las clases minoritarias) y casi no notarlo en la accuracy global porque el `1` y el `2` pesan más del triple. El `F1 macro` delata inmediatamente si una clase minoritaria falla.
2. **¿Por qué aquí no aplicamos [[pesos-de-clase]] (`class_weight`) en SVHN aunque esté desbalanceado?**
   Porque un desbalance de 3:1 es **moderado** (la clase más chica igual tiene 4 659 ejemplos, muchísimos para una CNN) y la partición de prueba tiene la misma proporción. De hecho, los resultados muestran que el recall macro (0.909) queda muy cerca de la accuracy (0.918).

---

## Celda de código #6 — Gráficas de barras de distribución de clases (Celda 11 del notebook)

**¿Qué hace esta celda en cristiano?**
Grafica dos diagramas de barras lado a lado (CIFAR-10 a la izquierda, SVHN a la derecha) comparando la cantidad de imágenes de entrenamiento (azul) y de prueba (naranja) por cada clase, haciendo visualmente evidente el equilibrio perfecto de CIFAR-10 frente a la "escalera descendente" de SVHN.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `posiciones = np.arange(10)` | Crea el arreglo `[0, 1, 2, ..., 9]` que servirá de coordenadas X centrales para las 10 clases. |
| 2 | `figura, ejes = plt.subplots(1, 2, figsize=(14, 4))` | Crea una figura con 1 fila y 2 subgráficas (`ejes[0]` para CIFAR-10, `ejes[1]` para SVHN) de 14×4 pulgadas. |
| 4 | `ejes[0].bar(posiciones - 0.2, conteo_cifar, width=0.4, color=COLOR_AZUL, label="Entrenamiento")` | Dibuja las barras azules de entrenamiento desplazadas `-0.2` a la izquierda con ancho `0.4` para que quepan al lado de las de prueba. |
| 5 | `ejes[0].bar(posiciones + 0.2, conteo_cifar_prueba, width=0.4, color=COLOR_NARANJA, label="Prueba")` | Dibuja las barras naranjas de prueba desplazadas `+0.2` a la derecha (`0.4` de ancho hace que queden pegadas sin superponerse). |
| 6 | `ejes[0].set_xticks(posiciones, clases_cifar, rotation=30)` | Coloca los nombres de las clases en el eje X rotados 30° para que palabras largas como "Automóvil" no choquen entre sí. |
| 7 | `ejes[0].set_title("CIFAR-10 — distribución de clases")` | Título de la subgráfica izquierda. |
| 8 | `ejes[0].set_ylabel("Cantidad de imágenes")` | Etiqueta del eje vertical compartida conceptualmente por ambas gráficas. |
| 9 | `ejes[0].legend()` | Muestra la leyenda diferenciando Entrenamiento (azul) y Prueba (naranja). |
| 11 | `ejes[1].bar(posiciones - 0.2, conteo_svhn, width=0.4, color=COLOR_AZUL, label="Entrenamiento")` | Dibuja las barras de entrenamiento de SVHN en la subgráfica derecha. |
| 12 | `ejes[1].bar(posiciones + 0.2, conteo_svhn_prueba, width=0.4, color=COLOR_NARANJA, label="Prueba")` | Dibuja las barras de prueba de SVHN pegadas a la derecha de cada clase. |
| 13 | `ejes[1].set_xticks(posiciones, clases_svhn)` | Etiqueta el eje X con `"0"` a `"9"` (como son 1 carácter, no necesitan rotación). |
| 14 | `ejes[1].set_title("SVHN — distribución de clases")` | Título de la subgráfica derecha. |
| 15 | `ejes[1].set_xlabel("Dígito")` | Etiqueta del eje horizontal derecho. |
| 16 | `ejes[1].legend()` | Leyenda de la subgráfica derecha. |
| 18 | `plt.tight_layout()` | Ajusta espaciados para que no se corten las etiquetas rotadas. |
| 19 | `plt.show()` | Renderiza ambas gráficas de barras. |

### Conceptos y generalidades
- **Barras agrupadas (`posiciones - 0.2` y `posiciones + 0.2` con `width=0.4`):** como los centros se separan `0.4` y cada barra mide `0.4` de ancho, quedan exactamente hombro con hombro formando un par por cada clase, dejando `0.2` de espacio libre hasta la clase vecina.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `posiciones` (sin `-0.2` y `+0.2`) en ambas llamadas a `.bar()`?**
   Las barras de prueba quedarían **dibujadas encima** de las de entrenamiento, tapando visualmente la parte baja de las barras azules (y pareciendo barras apiladas falsas).

---

## Celda de código #7 — Estadísticas e histogramas de intensidad por canal RGB (Celda 14 del notebook)

**¿Qué hace esta celda en cristiano?**
Calcula la [[media]] y la [[desviacion-estandar|desviación estándar]] de los píxeles por separado para los canales Rojo, Verde y Azul en CIFAR-10 y SVHN, arma una tabla resumen y dibuja el [[histograma-y-boxplot|histograma]] de frecuencias de valores `0–255` para cada canal en ambos datasets.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `nombres_canales = ["Rojo", "Verde", "Azul"]` | Nombres en español de los 3 canales de color en el orden estándar RGB (`0=Rojo, 1=Verde, 2=Azul`). |
| 2 | `colores_canales = ["#c0392b", "#27ae60", "#2a78d6"]` | Colores hexadecimales (rojo, verde, azul) para que cada línea del histograma corresponda visualmente a su canal. |
| 4 | `filas_canales = []` | Lista vacía que irá acumulando diccionarios (una fila por combinación dataset × canal = 6 filas). |
| 5 | `for nombre, imagenes in [("CIFAR-10", imagenes_cifar), ("SVHN", imagenes_svhn)]:` | Itera sobre los dos datasets como pares `(nombre, tensor_imagenes)`. |
| 6 | `    for canal in range(3):` | Recorre los índices de canal `0` (R), `1` (G) y `2` (B). |
| 7 | `        valores = imagenes[:, :, :, canal]` | Extrae un corte 3D con **todos** los píxeles de ese canal a través de todas las imágenes (`(N, 32, 32)`). |
| 8 | `        filas_canales.append({` | Agrega una nueva fila de resumen al listado. |
| 9 | `            "dataset": nombre,` | Guarda a qué dataset pertenece esta fila. |
| 10 | `            "canal": nombres_canales[canal],` | Guarda el nombre legible del canal (`"Rojo"`, `"Verde"` o `"Azul"`). |
| 11 | `            "media": round(valores.mean(), 1),` | Calcula la intensidad promedio de todos los píxeles de ese canal (en escala 0–255) redondeada a 1 decimal. |
| 12 | `            "desviación": round(valores.std(), 1),` | Calcula la desviación estándar (qué tan dispersos/contrastados son los valores en ese canal). |
| 13 | `        })` | Cierra el diccionario de la fila. |
| 14 | `tabla_canales = pd.DataFrame(filas_canales)` | Convierte la lista de 6 diccionarios en una tabla Pandas. |
| 16 | `figura, ejes = plt.subplots(1, 2, figsize=(14, 4))` | Prepara 2 subgráficas lado a lado (una para CIFAR-10 y otra para SVHN). |
| 17 | `posicion = 0` | Contador manual (`0` para la izquierda, `1` para la derecha) que indica en qué eje dibujar. |
| 18 | `for nombre, imagenes in [("CIFAR-10", imagenes_cifar), ("SVHN", imagenes_svhn)]:` | Recorre nuevamente los dos datasets para graficar sus histogramas. |
| 19 | `    for canal in range(3):` | Recorre cada canal de color RGB. |
| 20 | `        frecuencia = np.bincount(imagenes[:, :, :, canal].ravel(), minlength=256)` | `.ravel()` aplana todos los píxeles del canal en un vector 1D y `np.bincount(..., minlength=256)` cuenta exactamente cuántos píxeles tienen cada valor entero de `0` a `255` (mucho más rápido que `plt.hist` sobre millones de enteros). |
| 21 | `        ejes[posicion].plot(range(256), frecuencia, color=colores_canales[canal], label=nombres_canales[canal])` | Grafica la curva de frecuencia para los 256 posibles niveles de intensidad del canal con su color correspondiente. |
| 22 | `    ejes[posicion].set_title(nombre + " — histograma de intensidad por canal")` | Pone el título de la subgráfica. |
| 23 | `    ejes[posicion].set_xlabel("Valor del píxel (0–255)")` | Etiqueta del eje X (rango `uint8`). |
| 24 | `    ejes[posicion].set_ylabel("Cantidad de píxeles")` | Etiqueta del eje Y (conteo total de píxeles). |
| 25 | `    ejes[posicion].legend()` | Muestra la leyenda Rojo / Verde / Azul. |
| 26 | `    posicion = posicion + 1` | Avanza al siguiente eje (`0 → 1`) para el segundo dataset. |
| 27 | `plt.tight_layout()` | Ajusta márgenes para evitar solapamientos. |
| 28 | `plt.show()` | Muestra las dos gráficas. |
| 30 | `tabla_canales` | Muestra la tabla de medias y desviaciones estándar al final de la celda. |

### Conceptos y generalidades
- **Diagnóstico cromático:** CIFAR-10 tiene mayor desviación (~63) y un pico fuerte en `255` (cielos/fondos blancos saturados); SVHN tiene los tres canales casi superpuestos con menor dispersión (~50) porque son fotos de fachadas más grises y apagadas.
- **`np.bincount(..., minlength=256)`:** al tratar con enteros `0..255`, `bincount` es exacto (1 bin por entero) y órdenes de magnitud más rápido que `plt.hist`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `minlength=256` en `np.bincount(...)` y un dataset no tuviera ningún píxel con valor `255`?**
   `frecuencia` tendría longitud menor que `256` (por ejemplo, `250`), y `ejes[posicion].plot(range(256), frecuencia)` fallaría con `ValueError: x and y must have same first dimension`.
2. **¿Qué pasa si olvidamos `.ravel()` en `imagenes[:, :, :, canal].ravel()`?**
   `np.bincount` solo acepta arreglos 1D, así que lanzaría `ValueError: object too deep for desired array`.

---

## Celda de código #8 — Imagen promedio de cada clase (Celda 15 del notebook)

**¿Qué hace esta celda en cristiano?**
Calcula la "imagen fantasma" (el promedio píxel a píxel de todas las imágenes de una clase) para las 10 clases de CIFAR-10 (fila superior) y de SVHN (fila inferior). Sirve para descubrir si el **color del fondo** o la posición del objeto delatan la clase.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(2, 10, figsize=(14, 3.4))` | Crea una cuadrícula de 2 filas (arriba CIFAR-10, abajo SVHN) por 10 columnas (las 10 clases). |
| 2 | `for clase in range(10):` | Recorre las 10 clases `0..9`. |
| 3 | `    promedio_cifar = imagenes_cifar[etiquetas_cifar == clase].mean(axis=0) / 255.0` | Filtra las 5 000 imágenes de esa clase, promedia a lo largo del eje de muestras (`axis=0` → queda `(32, 32, 3)` en `float64`) y divide por `255.0` para dejarlo en `[0, 1]` como exige `imshow` para floats. |
| 4 | `    promedio_svhn = imagenes_svhn[etiquetas_svhn == clase].mean(axis=0) / 255.0` | Hace el mismo promedio píxel a píxel para el dígito `clase` en SVHN. |
| 5 | `    ejes[0, clase].imshow(promedio_cifar)` | Dibuja la imagen promedio de CIFAR-10 en la fila 0, columna `clase`. |
| 6 | `    ejes[0, clase].set_title(clases_cifar[clase], fontsize=9)` | Pone el nombre de la clase de CIFAR-10 encima de la miniatura. |
| 7 | `    ejes[0, clase].axis("off")` | Quita los ejes numéricos de la miniatura. |
| 8 | `    ejes[1, clase].imshow(promedio_svhn)` | Dibuja la imagen promedio del dígito de SVHN en la fila 1, columna `clase`. |
| 9 | `    ejes[1, clase].set_title("Dígito " + clases_svhn[clase], fontsize=9)` | Pone `"Dígito 0"`, `"Dígito 1"`, etc. encima de cada imagen de SVHN. |
| 10 | `    ejes[1, clase].axis("off")` | Quita los ejes de la fila inferior. |
| 11 | `plt.suptitle("Imagen promedio de cada clase (arriba CIFAR-10, abajo SVHN)")` | Título general de toda la figura. |
| 12 | `plt.tight_layout()` | Ajusta los márgenes automáticamente. |
| 13 | `plt.show()` | Renderiza la figura. |

### Conceptos y generalidades
- **Atajos espurios (sesgo de fondo):** en CIFAR-10 el promedio de *Avión* y *Barco* se ve claramente azulado (cielo/mar) y *Ciervo/Rana/Pájaro* verdosos (pasto/bosque). Una red puede "hacer trampa" usando el fondo, y fallará cuando vea un avión en pista gris o un barco sobre tierra. En SVHN casi todos los promedios son grises y uniformes (el dígito aparece en distintos colores sobre distintos fondos), así que el color del fondo **no** sirve de atajo.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos dividir por `255.0` en `promedio_cifar = ...mean(axis=0)`?**
   `.mean()` devuelve valores `float64` entre `0.0` y `255.0`, pero `plt.imshow()` espera floats en `[0.0, 1.0]`! Recortaría (*clip*) cualquier valor `> 1.0` a `1.0`, mostrando **cuadros completamente blancos**.
2. **¿Qué pasa si ponemos `axis=1` en lugar de `axis=0`?**
   Promediaría el alto de cada imagen en lugar de promediar entre imágenes, generando un tensor de forma `(5000, 32, 3)` en vez de `(32, 32, 3)` — una imagen larguísima sin sentido.

---

## Celda de código #9 — Detección de duplicados, contradicciones y fuga de datos (Celda 18 del notebook)

**¿Qué hace esta celda en cristiano?**
Revisa byte por byte todas las imágenes de entrenamiento y prueba de cada dataset para detectar tres problemas graves de calidad de datos: (1) copias idénticas dentro del entrenamiento, (2) imágenes idénticas que tienen **etiquetas distintas** (ruido/contradicción) y (3) imágenes de prueba repetidas en el entrenamiento ([[fuga-de-informacion|fuga de datos]]).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def revisar_duplicados(nombre, imagenes, etiquetas, imagenes_prueba):` | Define la función de auditoría de duplicados y fuga entre entrenamiento y prueba. |
| 2 | `    etiquetas_por_huella = {}` | Diccionario que mapea `huella_bytes_de_imagen → conjunto_de_etiquetas_vistas`. Usar un `dict` hace las búsquedas en tiempo $O(1)$ (instantáneas). |
| 3 | `    duplicadas = 0` | Contador de cuántas copias exactas sobrantes aparecen en entrenamiento. |
| 4 | `    for indice in range(len(imagenes)):` | Recorre todas las imágenes de entrenamiento una por una. |
| 5 | `        huella = imagenes[indice].tobytes()            # la imagen como bytes: sirve de llave` | Convierte el arreglo `32×32×3` (`uint8`) en una cadena inmutable de 3 072 `bytes`. Los arrays de NumPy no pueden ser llaves de un diccionario, pero `bytes` sí (y compara igualdad exacta píxel a píxel). |
| 6 | `        if huella in etiquetas_por_huella:` | Verifica si ya habíamos visto esta misma imagen exacta antes. |
| 7 | `            duplicadas = duplicadas + 1` | Si ya estaba, suma 1 al contador de copias duplicadas. |
| 8 | `        else:` | Si es la primera vez que vemos esta imagen... |
| 9 | `            etiquetas_por_huella[huella] = set()` | ...crea un conjunto (`set`) vacío para registrar todas las etiquetas con las que aparezca. |
| 10 | `        etiquetas_por_huella[huella].add(int(etiquetas[indice]))` | Agrega la etiqueta de esta imagen al conjunto (si reaparece con la misma etiqueta, el `set` queda con tamaño 1; si aparece con otra etiqueta, pasa a tamaño ≥ 2). |
| 12 | `    contradictorias = 0` | Contador de imágenes idénticas que fueron etiquetadas con clases distintas. |
| 13 | `    for huella in etiquetas_por_huella:` | Recorre cada imagen única encontrada en entrenamiento. |
| 14 | `        if len(etiquetas_por_huella[huella]) > 1:` | Si la misma imagen exacta tiene más de una etiqueta distinta... |
| 15 | `            contradictorias = contradictorias + 1` | ...la cuenta como etiqueta contradictoria (ruido humano de anotación). |
| 17 | `    repetidas_en_prueba = 0` | Contador de fuga de datos: cuántas imágenes del conjunto de prueba ya estaban idénticas en entrenamiento. |
| 18 | `    for imagen in imagenes_prueba:` | Recorre cada imagen del conjunto oficial de prueba. |
| 19 | `        if imagen.tobytes() in etiquetas_por_huella:` | Comprueba en $O(1)$ si esa imagen de prueba existía idéntica en entrenamiento. |
| 20 | `            repetidas_en_prueba = repetidas_en_prueba + 1` | Si coincide, incrementa el contador de fuga. |
| 22 | `    print("=====", nombre, "=====")` | Encabezado del reporte. |
| 23 | `    print("Imágenes de entrenamiento:", len(imagenes), "\| distintas:", len(etiquetas_por_huella))` | Muestra el total de imágenes vs cuántas son únicas. |
| 24 | `    print("Copias exactas sobrantes en entrenamiento:", duplicadas)` | Imprime cuántas repeticiones exactas había en entrenamiento (0 en CIFAR-10, 1 en SVHN). |
| 25 | `    print("Imágenes repetidas con etiquetas DISTINTAS:", contradictorias)` | Imprime cuántas contradicciones hubo (0 en CIFAR-10, 1 en SVHN). |
| 26 | `    print("Imágenes de prueba idénticas a alguna de entrenamiento:", repetidas_en_prueba)` | Confirma que no hay fuga exacta train↔test (0 en ambos). |
| 27 | `    print()` | Línea en blanco separadora. |
| 30 | `revisar_duplicados("CIFAR-10", imagenes_cifar, etiquetas_cifar, imagenes_cifar_prueba)` | Ejecuta la auditoría para CIFAR-10. |
| 31 | `revisar_duplicados("SVHN", imagenes_svhn, etiquetas_svhn, imagenes_svhn_prueba)` | Ejecuta la auditoría para SVHN. |

### Conceptos y generalidades
- **[[fuga-de-informacion]]**: si hubiera muchas imágenes de prueba copiadas dentro del entrenamiento, la red las memorizaría y reportaría una *accuracy* artificialmente inflada en prueba.
- **¿Por qué usamos `tobytes()` + `dict` en vez de comparar todos contra todos?** Comparar $73\,257 \times 73\,257$ pares sería $O(N^2)$ (más de 5 mil millones de comparaciones, horas de CPU). Con tabla hash (`dict`), el tiempo es $O(N)$ (menos de 1 segundo).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si intentamos usar `imagenes[indice]` directamente como llave del diccionario en lugar de `imagenes[indice].tobytes()`?**
   Lanzaría `TypeError: unhashable type: 'numpy.ndarray'`, porque los arreglos NumPy son mutables y Python no permite usarlos como llaves de un `dict`.
2. **¿Este método detecta imágenes *casi* duplicadas (por ejemplo, desplazadas 1 píxel o con 1 valor de brillo diferente)?**
   No. `tobytes()` exige coincidencia **exacta bit a bit**. Un solo píxel cambiado de `120` a `121` produce una llave distinta (para casi-duplicados habría que usar hashes perceptuales o distancia coseno/L2).
3. **¿Por qué no borramos esa 1 imagen contradictoria de SVHN?**
   Porque 1 imagen entre 73 257 es el 0.0014 % del dataset: no altera en nada el gradiente ni las métricas, y dejar los datos intactos mantiene la reproducibilidad respecto al benchmark estándar.

---

## Celda de código #10 — Contraste por imagen e inspección de imágenes más planas en SVHN (Celda 20 del notebook)

**¿Qué hace esta celda en cristiano?**
Mide el contraste de cada imagen como la [[desviacion-estandar|desviación estándar]] de sus 3 072 píxeles, cuenta cuántas son casi "planas" (contraste `< 10`), grafica el histograma de contraste de ambos datasets y muestra las 10 imágenes más lavadas/borrosas de SVHN para ver el ruido visual real del problema.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `contraste_cifar = imagenes_cifar.reshape(len(imagenes_cifar), -1).std(axis=1)` | Aplana cada imagen de CIFAR-10 a una fila de 3 072 píxeles (`(50000, 3072)`) y calcula su desviación estándar (`axis=1` → un número por imagen). Si todos los píxeles son iguales, `std = 0`. |
| 2 | `contraste_svhn = imagenes_svhn.reshape(len(imagenes_svhn), -1).std(axis=1)` | Calcula el mismo contraste (desviación estándar de píxeles) para cada una de las 73 257 imágenes de SVHN. |
| 4 | `UMBRAL_CONTRASTE = 10` | Define un umbral arbitrario bajo (`10` en escala `0–255`) para detectar imágenes casi monocromas/ilegibles. |
| 5 | `print("Imágenes con contraste <", UMBRAL_CONTRASTE, "-> CIFAR-10:", (contraste_cifar < UMBRAL_CONTRASTE).sum(),` | Cuenta cuántas imágenes de CIFAR-10 tienen contraste menor a 10 (`True=1`, `False=0` → `.sum()` cuenta los `True`). |
| 6 | `      "(", round((contraste_cifar < UMBRAL_CONTRASTE).mean() * 100, 2), "% )",` | `.mean() * 100` sobre un arreglo booleano da directamente el porcentaje de imágenes que cumplen la condición. |
| 7 | `      "\| SVHN:", (contraste_svhn < UMBRAL_CONTRASTE).sum(),` | Cuenta cuántas imágenes de SVHN tienen contraste menor a 10. |
| 8 | `      "(", round((contraste_svhn < UMBRAL_CONTRASTE).mean() * 100, 2), "% )")` | Imprime el porcentaje equivalente para SVHN. |
| 10 | `figura, ejes = plt.subplots(1, 2, figsize=(12, 3.5))` | Crea dos subgráficas lado a lado para los histogramas de contraste. |
| 11 | `ejes[0].hist(contraste_cifar, bins=60, color=COLOR_AZUL)` | Dibuja el histograma del contraste por imagen de CIFAR-10 dividido en 60 barras (se centra alrededor de ~52). |
| 12 | `ejes[0].set_title("CIFAR-10 — contraste por imagen")` | Título del histograma izquierdo. |
| 13 | `ejes[0].set_xlabel("Desviación estándar de los píxeles")` | Etiqueta del eje X izquierdo. |
| 14 | `ejes[1].hist(contraste_svhn, bins=60, color=COLOR_NARANJA)` | Dibuja el histograma del contraste de SVHN (se centra mucho más abajo, alrededor de ~25). |
| 15 | `ejes[1].set_title("SVHN — contraste por imagen")` | Título del histograma derecho. |
| 16 | `ejes[1].set_xlabel("Desviación estándar de los píxeles")` | Etiqueta del eje X derecho. |
| 17 | `plt.tight_layout()` | Ajusta márgenes. |
| 18 | `plt.show()` | Muestra ambos histogramas. |
| 20 | `orden_svhn = np.argsort(contraste_svhn)` | Devuelve los **índices** que ordenan `contraste_svhn` de menor a mayor: `orden_svhn[0]` es la imagen más plana de todo SVHN. |
| 21 | `plt.figure(figsize=(12, 1.8))` | Crea una tira horizontal para mostrar las 10 imágenes de menor contraste. |
| 22 | `for posicion in range(10):` | Itera del 0 al 9 para tomar las 10 peores imágenes. |
| 23 | `    indice = orden_svhn[posicion]` | Obtiene el índice original en `imagenes_svhn` de la `posicion`-ésima imagen más plana. |
| 24 | `    plt.subplot(1, 10, posicion + 1)` | Activa la casilla `posicion + 1` en una fila de 10 imágenes. |
| 25 | `    plt.imshow(imagenes_svhn[indice])` | Dibuja la imagen real casi sin contraste. |
| 26 | `    plt.title("Etiq. " + str(etiquetas_svhn[indice]), fontsize=9)` | Muestra su etiqueta real encima para comprobar si un humano siquiera podría leer el dígito. |
| 27 | `    plt.axis("off")` | Oculta los ejes de la miniatura. |
| 28 | `plt.suptitle("SVHN — las 10 imágenes de menor contraste")` | Título principal de la tira. |
| 29 | `plt.tight_layout()` | Ajusta márgenes. |
| 30 | `plt.show()` | Renderiza las 10 imágenes. |

### Conceptos y generalidades
- **[[desviacion-estandar]] como métrica de contraste:** si todos los píxeles rondan el mismo gris, la desviación es diminuta y casi no hay bordes para que un filtro convolucional los detecte. Esto explica por qué incluso una CNN excelente en SVHN comete errores en fotos muy borrosas o mal iluminadas.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si usamos `np.sort(contraste_svhn)` en vez de `np.argsort(contraste_svhn)`?**
   `np.sort` devuelve los *valores* flotantes del contraste (ej. `7.42, 8.15, ...`), NO los índices enteros de las imágenes. Al intentar `imagenes_svhn[indice]` lanzaría `IndexError: only integers, slices ... are valid indices`.
2. **¿Qué pasa si ponemos `axis=0` en `.std(axis=1)`?**
   Calcularía la desviación estándar de cada uno de los 3 072 píxeles a través de las 50 000 imágenes (resultado de tamaño `3072`), en vez del contraste de cada imagen (tamaño `50000`).

---

## Celda de código #11 — Definición de la imagen 6×6, kernel 3×3 y sesgo para la Fase 2 (Celda 23 del notebook)

**¿Qué hace esta celda en cristiano?**
Crea un ejemplo sintético diminuto y fácil de verificar con lápiz y papel: una imagen en escala de grises de `6×6` con una banda diagonal clara (`7–9`) sobre fondo oscuro (`0–2`), un [[kernel-filtro|kernel]] `3×3` detector de bordes verticales (`+1` a la izquierda, `0` al centro, `-1` a la derecha) y un sesgo de `-2.0`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `imagen_pequena = np.array([` | Comienza a definir la matriz 2D de entrada de `6×6` píxeles. |
| 2 | `    [9, 8, 1, 0, 2, 1],` | Fila 0: valores claros (`9, 8`) a la izquierda, oscuros (`1, 0, 2, 1`) a la derecha. |
| 3 | `    [8, 9, 2, 1, 0, 2],` | Fila 1: la franja clara se mantiene en las columnas 0–1. |
| 4 | `    [7, 8, 9, 1, 1, 0],` | Fila 2: la franja clara avanza hacia la columna 2 (empieza a formar la diagonal). |
| 5 | `    [1, 2, 8, 9, 1, 2],` | Fila 3: la franja clara se desplaza a las columnas 2–3. |
| 6 | `    [0, 1, 2, 8, 9, 1],` | Fila 4: la franja clara está en las columnas 3–4. |
| 7 | `    [2, 0, 1, 7, 8, 9],` | Fila 5: la franja clara llega a las columnas 3–5 (esquina inferior derecha). |
| 8 | `], dtype="float32")` | Cierra la matriz forzando tipo `float32` (precisión de 32 bits, el mismo tipo que esperan TensorFlow y PyTorch). |
| 10 | `kernel = np.array([` | Comienza a definir el filtro (kernel) `3×3` clásico de detección de bordes verticales (tipo Prewitt). |
| 11 | `    [1, 0, -1],` | Fila 0 del kernel: suma la columna izquierda (`+1`), ignora el centro (`0`) y resta la derecha (`-1`). |
| 12 | `    [1, 0, -1],` | Fila 1 del kernel: mismo patrón en las 3 filas para reforzar transiciones verticales. |
| 13 | `    [1, 0, -1],` | Fila 2 del kernel: completa el detector de bordes verticales claro→oscuro. |
| 14 | `], dtype="float32")` | Tipo `float32` para que coincida exactamente con TensorFlow y PyTorch en la celda #15. |
| 16 | `sesgo = -2.0` | Sesgo (*bias*) escalar negativo: actúa como un **umbral** que exige que el borde tenga intensidad > 2 para sobrevivir a la ReLU. |
| 18 | `print("Imagen (6x6):")` | Etiqueta descriptiva en consola. |
| 19 | `print(imagen_pequena)` | Imprime la matriz `6×6` para verla antes de operar. |
| 20 | `print("Kernel (3x3):")` | Etiqueta del kernel. |
| 21 | `print(kernel)` | Imprime la matriz `3×3` del filtro. |
| 22 | `print("Sesgo:", sesgo)` | Imprime el valor del sesgo (`-2.0`). |

### Conceptos y generalidades
- **[[kernel-filtro]]:** cuando todos los píxeles de una zona son iguales (zona plana sin borde), la suma izquierda (`+1`) y la derecha (`-1`) se cancelan dando `0`. Solo cuando a la izquierda es claro y a la derecha es oscuro da un número grande positivo (borde detectado); al revés (oscuro→claro) da negativo y ReLU lo apaga.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `dtype="float32"` por enteros (`int32`) o `float64`?**
   Nuestra función manual seguiría andando, pero en la Celda #15 `tf.nn.conv2d` y `nn.Conv2d` fallarían con `TypeError` o error de tipo porque esperan tensores `float32` (no `int32` ni `float64` mezclado con pesos `float32`).
2. **¿Qué pasa si cambiamos el kernel por `[[1, 1, 1], [1, 1, 1], [1, 1, 1]] / 9`?**
   Dejaría de ser un detector de bordes y se convertiría en un **filtro de desenfoque (promedio)** que suaviza la imagen en vez de resaltar transiciones.
3. **¿Qué pasa si subimos el sesgo de `-2.0` a `-20.0`?**
   El umbral se volvería demasiado estricto: casi todas las posiciones darían negativo tras sumar `-20.0`, y después de ReLU el mapa quedaría lleno de ceros (neurona muerta).

---

## Celda de código #12 — Convolución 2D y ReLU programadas a mano (Celda 25 del notebook)

**¿Qué hace esta celda en cristiano?**
Implementa desde cero, con bucles `for` explícitos y sin usar ninguna librería de deep learning, una [[convolucion|convolución 2D]] (sin padding y con stride 1) y la activación **ReLU** ([[funciones-de-activacion]]). Luego las ejecuta sobre la imagen `6×6` imprimiendo el detalle aritmético de cada posición `(fila, columna)`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def convolucion_manual(imagen, kernel, sesgo, mostrar_pasos=False):` | Declara la función que desliza `kernel` sobre `imagen`, suma `sesgo` y opcionalmente imprime cada cálculo paso a paso. |
| 2 | `    alto_kernel = kernel.shape[0]` | Lee cuántas filas mide el kernel (`3`). |
| 3 | `    ancho_kernel = kernel.shape[1]` | Lee cuántas columnas mide el kernel (`3`). |
| 4 | `    alto_salida = imagen.shape[0] - alto_kernel + 1` | Aplica la fórmula de salida con `padding="valid"` ($P=0$) y `stride=1` ($S=1$): $6 - 3 + 1 = 4$. |
| 5 | `    ancho_salida = imagen.shape[1] - ancho_kernel + 1` | Misma fórmula para el ancho: $6 - 3 + 1 = 4$ (la salida será `4×4`). |
| 6 | `    salida = np.zeros((alto_salida, ancho_salida), dtype="float32")` | Reserva la matriz de salida `4×4` llena de ceros en `float32` donde se irán guardando los resultados. |
| 8 | `    for fila in range(alto_salida):` | Bucle externo: desplaza la esquina superior izquierda de la ventana verticalmente (`fila = 0, 1, 2, 3`). |
| 9 | `        for columna in range(ancho_salida):` | Bucle interno: desplaza la ventana horizontalmente (`columna = 0, 1, 2, 3`). |
| 10 | `            ventana = imagen[fila:fila + alto_kernel, columna:columna + ancho_kernel]` | Recorta el parche `3×3` de la imagen que queda exactamente debajo del kernel en esta posición. |
| 12 | `            # 1) multiplicación elemento a elemento` | Comentario de etapa 1 de la convolución: producto punto a punto entre la ventana y el kernel. |
| 13 | `            producto = np.zeros((alto_kernel, ancho_kernel), dtype="float32")` | Crea una matriz auxiliar `3×3` para almacenar la multiplicación elemento a elemento. |
| 14 | `            for i in range(alto_kernel):` | Recorre las filas internas `0, 1, 2` de la ventana/kernel. |
| 15 | `                for j in range(ancho_kernel):` | Recorre las columnas internas `0, 1, 2` de la ventana/kernel. |
| 16 | `                    producto[i, j] = ventana[i, j] * kernel[i, j]` | Multiplica cada píxel de la ventana por el peso del kernel en su misma posición (esto es correlación cruzada: el kernel no se voltea). |
| 18 | `            # 2) suma` | Comentario de etapa 2: reducir los 9 productos a un único número escalar. |
| 19 | `            suma = 0.0` | Inicializa el acumulador escalar en `0.0` para sumar los 9 productos. |
| 20 | `            for i in range(alto_kernel):` | Recorre las 3 filas de `producto`. |
| 21 | `                for j in range(ancho_kernel):` | Recorre las 3 columnas de `producto`. |
| 22 | `                    suma = suma + producto[i, j]` | Suma los 9 productos en un único número (producto escalar / *dot product* entre ventana y kernel). |
| 24 | `            # 3) sesgo` | Comentario de etapa 3: añadir el sesgo (*bias*) como umbral desplazador. |
| 25 | `            salida[fila, columna] = suma + sesgo` | Agrega el sesgo (`-2.0`) y guarda el resultado lineal en la casilla `(fila, columna)` del mapa de salida. |
| 27 | `            if mostrar_pasos:` | Si se pidió trazado educativo (`True`), imprime los cálculos intermedios. |
| 28 | `                print("Posición (", fila, ",", columna, ")")` | Indica qué casilla del mapa `4×4` se acaba de calcular. |
| 29 | `                if fila == 0 and columna == 0:` | Solo para la primera esquina `(0, 0)` imprime las matrices completas para no saturar la pantalla. |
| 30 | `                    print("  ventana:\n", ventana)` | Muestra el recorte `3×3` superior izquierdo de la imagen. |
| 31 | `                    print("  ventana * kernel:\n", producto)` | Muestra la matriz `3×3` de los 9 productos individuales. |
| 32 | `                print("  suma =", suma, "\| + sesgo =", suma + sesgo,` | Muestra la suma cruda y el valor tras añadir el sesgo. |
| 33 | `                      "\| ReLU =", max(0.0, suma + sesgo))` | Muestra en qué valor quedaría tras aplicar ReLU (`max(0, x)`). |
| 34 | `    return salida` | Devuelve el mapa de características lineal `4×4` (antes de ReLU). |
| 37 | `def relu_manual(matriz):` | Declara la función de activación ReLU programada a mano. |
| 38 | `    resultado = matriz.copy()` | Hace una copia de `matriz` para **no modificar** `mapa_lineal` en su lugar (necesitamos ambos para compararlos luego). |
| 39 | `    for fila in range(matriz.shape[0]):` | Recorre todas las filas de la matriz. |
| 40 | `        for columna in range(matriz.shape[1]):` | Recorre todas las columnas de la matriz. |
| 41 | `            if resultado[fila, columna] < 0:` | Comprueba si la activación es negativa. |
| 42 | `                resultado[fila, columna] = 0.0` | Si es negativa, la corta a `0.0` (si era `>= 0`, la deja intacta). |
| 43 | `    return resultado` | Devuelve el mapa activado con ReLU. |
| 46 | `mapa_lineal = convolucion_manual(imagen_pequena, kernel, sesgo, mostrar_pasos=True)` | Ejecuta la convolución manual sobre la imagen `6×6`, mostrando los 16 pasos en consola. |
| 47 | `mapa_relu = relu_manual(mapa_lineal)` | Aplica ReLU al mapa lineal `4×4` recién obtenido. |
| 49 | `print()` | Imprime una línea en blanco de separación. |
| 50 | `print("Mapa tras convolución + sesgo (4x4):")` | Encabezado de la salida lineal. |
| 51 | `print(mapa_lineal)` | Imprime la matriz `4×4` con valores positivos y negativos. |
| 52 | `print("Mapa tras ReLU (4x4):")` | Encabezado de la salida tras ReLU. |
| 53 | `print(mapa_relu)` | Imprime la matriz `4×4` donde los negativos (borde izquierdo de la diagonal) se convirtieron en `0`. |

### Conceptos y generalidades
- **[[convolucion]] vs correlación cruzada:** en matemáticas puras la convolución voltea el kernel 180°, pero en Deep Learning (TensorFlow, PyTorch y esta función) **no se voltea**: se multiplica `ventana[i, j] * kernel[i, j]` directamente. Como los pesos se aprenden por gradiente, da exactamente igual.
- **[[padding-y-stride]]:** aquí no hay relleno (`padding = 0`, modo `"valid"`) y el salto es `1` (`stride = 1`), por eso una imagen `6×6` con kernel `3×3` se encoge a `4×4`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `.copy()` en `resultado = matriz.copy()` (y ponemos `resultado = matriz`)?**
   `relu_manual` sobrescribiría `mapa_lineal` *in-place* poniendo ceros donde había negativos! Luego, en la Celda #15, al comparar `mapa_lineal` contra `conv_tf` y `conv_torch` (que todavía tienen los negativos) daría una diferencia enorme y parecería que nuestra convolución está mal.
2. **¿Qué pasa si cambiamos `kernel` de `3×3` a `5×5` en esta imagen `6×6` (sin padding)?**
   El tamaño de salida se desplomaría de `4×4` a `(6 - 5 + 1) × (6 - 5 + 1) = 2×2` (solo 4 posiciones posibles).
3. **¿Qué pasa si agregamos `padding=1` (borde de ceros alrededor de la imagen `6×6`, volviéndola `8×8`)?**
   La salida volvería a ser `(6 + 2·1 - 3)/1 + 1 = 6×6` (exactamente el mismo tamaño que la entrada, es decir `padding="same"`).
4. **¿Qué pasa si omitimos `relu_manual` (quitamos las no linealidades en toda la CNN)?**
   Dos convoluciones lineales seguidas sin ReLU equivalen matemáticamente a una sola operación lineal: la red perdería capacidad para aprender formas complejas (bordes → ojos/ruedas → gatos/autos).

---

## Celda de código #13 — Max pooling 2×2 programado a mano (Celda 27 del notebook)

**¿Qué hace esta celda en cristiano?**
Implementa desde cero el [[max-pooling]] 2D con ventana `2×2` y salto `2`: divide el mapa `4×4` en 4 bloques de `2×2` que no se solapan y se queda con el valor máximo de cada bloque, reduciendo el mapa a `2×2`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def max_pooling_manual(mapa, tamano=2, paso=2, mostrar_pasos=False):` | Declara la función con ventana por defecto `2×2` (`tamano=2`) y salto `2` (`paso=2`, bloques sin solapamiento). |
| 2 | `    alto_salida = (mapa.shape[0] - tamano) // paso + 1` | Fórmula general de tamaño de salida con `stride = paso` y división entera `//`: `(4 - 2) // 2 + 1 = 2`. |
| 3 | `    ancho_salida = (mapa.shape[1] - tamano) // paso + 1` | Misma fórmula para el ancho: `(4 - 2) // 2 + 1 = 2`. |
| 4 | `    salida = np.zeros((alto_salida, ancho_salida), dtype="float32")` | Crea la matriz `2×2` de salida inicializada en ceros. |
| 6 | `    for fila in range(alto_salida):` | Recorre las filas de bloques (`0` y `1`). |
| 7 | `        for columna in range(ancho_salida):` | Recorre las columnas de bloques (`0` y `1`). |
| 8 | `            bloque = mapa[fila * paso:fila * paso + tamano, columna * paso:columna * paso + tamano]` | Recorta la submatriz `2×2` correspondiente. Multiplicar por `paso` hace que el bloque salte de 2 en 2 (`0:2`, luego `2:4`). |
| 9 | `            maximo = bloque[0, 0]` | Inicializa `maximo` con la esquina superior izquierda del bloque (nunca con `0`, por si hubiera valores todos negativos). |
| 10 | `            for i in range(tamano):` | Recorre las 2 filas internas del bloque. |
| 11 | `                for j in range(tamano):` | Recorre las 2 columnas internas del bloque. |
| 12 | `                    if bloque[i, j] > maximo:` | Compara el elemento actual contra el máximo encontrado hasta ahora. |
| 13 | `                        maximo = bloque[i, j]` | Si es mayor, actualiza `maximo`. |
| 14 | `            salida[fila, columna] = maximo` | Guarda el ganador de ese bloque `2×2` en la matriz reducida. |
| 15 | `            if mostrar_pasos:` | Si se activó el modo didáctico... |
| 16 | `                print("Bloque (", fila, ",", columna, "):", bloque.ravel(), "-> máximo", maximo)` | ...imprime los 4 números del bloque aplanados y cuál fue el máximo elegido. |
| 17 | `    return salida` | Devuelve el mapa resumido `2×2`. |
| 20 | `mapa_pool = max_pooling_manual(mapa_relu, mostrar_pasos=True)` | Aplica max pooling `2×2` al `mapa_relu` (`4×4 → 2×2`) mostrando los 4 bloques. |
| 21 | `print()` | Imprime línea en blanco. |
| 22 | `print("Resultado del max pooling (2x2):")` | Encabezado de salida. |
| 23 | `print(mapa_pool)` | Muestra la matriz final `2×2`. |

### Conceptos y generalidades
- **[[max-pooling]]:** reduce resolución espacial (menos cómputo y menos parámetros al llegar a `Flatten`), descarta ruido débil y conserva la señal más fuerte de que el rasgo (ej. un borde) estuvo presente en esa región.
- **0 parámetros:** el pooling no aprende pesos; es una operación fija.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `paso=2` por `paso=1` (manteniendo `tamano=2`)?**
   Las ventanas se **solaparían** (`0:2`, `1:3`, `2:4`): la salida pasaría de `2×2` a `(4 - 2)//1 + 1 = 3×3`, reduciendo mucho menos el tamaño y perdiendo el beneficio de dividir dimensiones a la mitad.
2. **¿Qué pasa si inicializamos `maximo = 0.0` en lugar de `bloque[0, 0]` y aplicamos pooling antes de ReLU (donde hay negativos)?**
   Si un bloque tuviera `[-5, -2, -8, -1]`, devolvería erróneamente `0.0` en lugar de `-1.0`! Inicializar con `bloque[0, 0]` evita ese bug para cualquier rango de entrada.
3. **¿Qué pasa si cambiamos Max Pooling por Average Pooling (promedio del bloque)?**
   Un borde fuerte rodeado de tres ceros (`[10, 0, 0, 0]`) se diluiría de `10` a `2.5`. En tareas de clasificación con bordes y texturas claras, Max Pooling suele resaltar mejor las activaciones fuertes, aunque Average Pooling se usa mucho al final de redes modernas (*Global Average Pooling*).

---

## Celda de código #14 — Visualización paso a paso de la imagen, kernel, conv, ReLU y pooling (Celda 28 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja 5 mapas de calor lado a lado con los números exactos escritos dentro de cada celda: la imagen `6×6`, el kernel `3×3`, la salida lineal `4×4`, la salida tras ReLU `4×4` y la salida tras Max Pooling `2×2`, para ver de un vistazo todo el flujo de la Fase 2.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def dibujar_matriz(eje, matriz, titulo, mapa_color="Blues"):` | Declara una función auxiliar que pinta cualquier matriz 2D como mapa de calor y escribe sus números en el centro de cada casilla. |
| 2 | `    eje.imshow(matriz, cmap=mapa_color)` | Muestra la matriz como imagen coloreada según la paleta `mapa_color` (`"Blues"` por defecto). |
| 3 | `    for fila in range(matriz.shape[0]):` | Recorre todas las filas de la matriz. |
| 4 | `        for columna in range(matriz.shape[1]):` | Recorre todas las columnas de la matriz. |
| 5 | `            eje.text(columna, fila, str(round(float(matriz[fila, columna]), 1)).replace(".0", ""),` | Escribe el valor numérico en la coordenada `(x=columna, y=fila)`! Redondea a 1 decimal y borra `".0"` para que `10.0` se lea limpio como `"10"`. |
| 6 | `                     ha="center", va="center", fontsize=11)` | Centra el texto horizontal (`ha`) y verticalmente (`va`) dentro de su casilla con tamaño de letra 11. |
| 7 | `    eje.set_title(titulo)` | Pone el título encima de la matriz. |
| 8 | `    eje.set_xticks([])` | Quita las marcas numéricas del eje X. |
| 9 | `    eje.set_yticks([])` | Quita las marcas numéricas del eje Y. |
| 12 | `figura, ejes = plt.subplots(1, 5, figsize=(17, 3.8))` | Crea una fila de 5 paneles horizontales amplios (`17×3.8` pulgadas). |
| 13 | `dibujar_matriz(ejes[0], imagen_pequena, "Imagen 6×6", "Greys")` | Panel 1: la imagen original en escala de grises. |
| 14 | `dibujar_matriz(ejes[1], kernel, "Kernel 3×3", "coolwarm")` | Panel 2: el kernel con paleta divergente azul-rojo (`coolwarm`) para distinguir negativos (`-1`) de positivos (`+1`). |
| 15 | `dibujar_matriz(ejes[2], mapa_lineal, "Conv + sesgo 4×4", "coolwarm")` | Panel 3: resultado lineal con positivos y negativos en paleta divergente. |
| 16 | `dibujar_matriz(ejes[3], mapa_relu, "ReLU 4×4")` | Panel 4: tras ReLU solo hay `>= 0`, así que usa la paleta secuencial `"Blues"` por defecto. |
| 17 | `dibujar_matriz(ejes[4], mapa_pool, "Max pooling 2×2")` | Panel 5: resultado final `2×2` tras Max Pooling en `"Blues"`. |
| 18 | `plt.tight_layout()` | Ajusta espacios entre paneles. |
| 19 | `plt.show()` | Renderiza los 5 paneles. |

### Conceptos y generalidades
- **Coordenadas `(columna, fila)` en `eje.text`:** en matrices, el primer índice es la fila (eje vertical `y`) y el segundo la columna (eje horizontal `x`), mientras que `eje.text(x, y, ...)` recibe `(x, y)`. Por eso se pasan invertidos como `(columna, fila)`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si escribimos `eje.text(fila, columna, ...)` en lugar de `eje.text(columna, fila, ...)`?**
   Los números quedarían dibujados **transpuestos** (intercambiando filas por columnas), así que el color de fondo de cada casilla ya no coincidiría con el número escrito encima!

---

## Celda de código #15 — Verificación de resultados manuales contra TensorFlow y PyTorch (Celda 30 del notebook)

**¿Qué hace esta celda en cristiano?**
Carga exactamente la misma imagen `6×6`, el mismo kernel `3×3` y el mismo sesgo `-2.0` en **TensorFlow** (`tf.nn.conv2d` + `tf.nn.relu` + `tf.nn.max_pool`) y en **PyTorch** (`nn.Conv2d` + `torch.relu` + `nn.MaxPool2d`), respetando sus formatos de ejes distintos (NHWC vs NCHW), y comprueba en una tabla que la diferencia máxima frente a nuestras funciones manuales es exactamente `0.0`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# TensorFlow` | Comentario separador del bloque de verificación en TensorFlow (formato NHWC). |
| 2 | `entrada_tf = imagen_pequena.reshape(1, 6, 6, 1)` | Adapta la imagen `6×6` al formato 4D **NHWC** de TensorFlow: `1` imagen en el lote, `6×6` espacial y `1` canal (escala de grises). |
| 3 | `kernel_tf = kernel.reshape(3, 3, 1, 1)` | Adapta el kernel `3×3` al formato de pesos de `tf.nn.conv2d`: `(alto, ancho, canales_entrada, filtros)` = `(3, 3, 1, 1)`. |
| 4 | `conv_tf = tf.nn.conv2d(entrada_tf, kernel_tf, strides=1, padding="VALID") + sesgo` | Aplica la convolución 2D oficial de TensorFlow con salto 1 y sin relleno (`"VALID"`), y le suma el sesgo escalar `-2.0`. |
| 5 | `relu_tf = tf.nn.relu(conv_tf)` | Aplica la activación ReLU de TensorFlow elemento a elemento sobre el mapa `(1, 4, 4, 1)`. |
| 6 | `pool_tf = tf.nn.max_pool(relu_tf, ksize=2, strides=2, padding="VALID")` | Aplica Max Pooling `2×2` con salto `2` y sin relleno, dejando `(1, 2, 2, 1)`. |
| 8 | `# PyTorch` | Comentario separador del bloque de verificación en PyTorch (formato NCHW). |
| 9 | `capa_conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)` | Crea una capa convolucional de PyTorch de 1 canal de entrada, 1 filtro de salida y kernel `3×3` (por defecto `stride=1`, `padding=0`, que equivale a `"VALID"`). |
| 10 | `capa_pool = nn.MaxPool2d(kernel_size=2)` | Crea una capa de Max Pooling `2×2` de PyTorch (por defecto `stride` iguala a `kernel_size=2`). |
| 11 | `with torch.no_grad():` | Desactiva el rastreo de gradientes (*autograd*) para poder sobrescribir los pesos manualmente sin que PyTorch se queje ni construya grafo computacional. |
| 12 | `    capa_conv.weight[:] = torch.from_numpy(kernel).reshape(1, 1, 3, 3)` | Copia nuestro kernel manual dentro de los pesos de la capa usando `[:]` (copia *in-place*) con el orden de PyTorch: `(filtros, canales_entrada, alto, ancho)` = `(1, 1, 3, 3)`. |
| 13 | `    capa_conv.bias[:] = sesgo` | Sobrescribe el sesgo inicial aleatorio de la capa con nuestro `-2.0`. |
| 14 | `    entrada_torch = torch.from_numpy(imagen_pequena).reshape(1, 1, 6, 6)` | Adapta la imagen al formato 4D **NCHW** de PyTorch: `(lote=1, canales=1, alto=6, ancho=6)`. |
| 15 | `    conv_torch = capa_conv(entrada_torch)` | Ejecuta el paso hacia adelante de la convolución + sesgo en PyTorch → salida `(1, 1, 4, 4)`. |
| 16 | `    relu_torch = torch.relu(conv_torch)` | Aplica ReLU en PyTorch. |
| 17 | `    pool_torch = capa_pool(relu_torch)` | Aplica Max Pooling `2×2` en PyTorch → salida `(1, 1, 2, 2)`. |
| 19 | `# se quitan los ejes de lote y canal para comparar matrices 2D` | Comentario explicativo: en TF se indexa `[0, :, :, 0]` y en PyTorch `[0, 0]` para extraer la matriz 2D y restarla contra el resultado manual. |
| 20 | `comparacion = pd.DataFrame({` | Arma una tabla comparativa con el error absoluto máximo en cada etapa. |
| 21 | `    "etapa": ["Convolución + sesgo", "ReLU", "Max pooling"],` | Nombres de las 3 etapas verificadas. |
| 22 | `    "manual vs TensorFlow (dif. máx.)": [` | Columna de discrepancias contra TensorFlow. |
| 23 | `        np.abs(mapa_lineal - conv_tf.numpy()[0, :, :, 0]).max(),` | Convierte el tensor TF a NumPy, quita lote (`0`) y canal (`0`) para obtener `(4, 4)` y calcula el error absoluto máximo frente a `mapa_lineal` (`0.0`). |
| 24 | `        np.abs(mapa_relu - relu_tf.numpy()[0, :, :, 0]).max(),` | Error absoluto máximo en ReLU (`0.0`). |
| 25 | `        np.abs(mapa_pool - pool_tf.numpy()[0, :, :, 0]).max(),` | Error absoluto máximo en Max Pooling (`0.0`). |
| 26 | `    ],` | Cierra la columna de TensorFlow. |
| 27 | `    "manual vs PyTorch (dif. máx.)": [` | Columna de discrepancias contra PyTorch. |
| 28 | `        np.abs(mapa_lineal - conv_torch.numpy()[0, 0]).max(),` | En PyTorch los ejes 0 y 1 son lote y canal, así que `[0, 0]` extrae la matriz `(4, 4)`; error máximo = `0.0`. |
| 29 | `        np.abs(mapa_relu - relu_torch.numpy()[0, 0]).max(),` | Error absoluto máximo en ReLU contra PyTorch (`0.0`). |
| 30 | `        np.abs(mapa_pool - pool_torch.numpy()[0, 0]).max(),` | Error absoluto máximo en Max Pooling contra PyTorch (`0.0`). |
| 31 | `    ],` | Cierra la columna de PyTorch. |
| 32 | `})` | Termina el `DataFrame`. |
| 34 | `print("Max pooling TensorFlow:\n", pool_tf.numpy()[0, :, :, 0])` | Imprime la matriz `2×2` calculada por TensorFlow. |
| 35 | `print("Max pooling PyTorch:\n", pool_torch.numpy()[0, 0])` | Imprime la matriz `2×2` calculada por PyTorch. |
| 36 | `comparacion` | Muestra la tabla donde todas las diferencias son `0.0`. |

### Conceptos y generalidades
- **[[orden-de-ejes-nchw-nhwc]] en entradas Y en kernels:** no solo cambia la entrada (`NHWC` vs `NCHW`), también cambia la forma de los pesos del kernel:
  - TensorFlow: `(H, W, C_in, F)`
  - PyTorch: `(F, C_in, H, W)`
- Esta celda demuestra empíricamente que `tf.nn.conv2d` y `nn.Conv2d` ejecutan **exactamente la misma operación matemática** (correlación cruzada + sesgo) que nuestros bucles `for` de la Celda #12.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `with torch.no_grad():` al hacer `capa_conv.weight[:] = ...`?**
   PyTorch lanza inmediatamente `RuntimeError: a view of a leaf Variable that requires grad is being used in an in-place operation`, porque `weight` tiene `requires_grad=True` y PyTorch prohíbe modificar hojas entrenables *in-place* mientras autograd está activo.
2. **¿Qué pasa si cambiamos `padding="VALID"` por `padding="SAME"` en `tf.nn.conv2d` (o `padding=1` en `nn.Conv2d`)?**
   `conv_tf` pasaría de `(1, 4, 4, 1)` a `(1, 6, 6, 1)` y `pool_tf` de `(1, 2, 2, 1)` a `(1, 3, 3, 1)`. Al intentar restar `mapa_lineal` (`4×4`) menos `conv_tf` (`6×6`), NumPy explotaría con `ValueError: operands could not be broadcast together with shapes (4,4) (6,6)`.
3. **¿Qué pasa si en PyTorch escribimos `capa_conv.weight = torch.from_numpy(...)` (sin `[:]`)?**
   PyTorch lanzaría `TypeError: cannot assign 'torch.FloatTensor' as parameter 'weight' (torch.nn.Parameter or None expected)`. Usar `[:]` rellena el contenido dentro del `nn.Parameter` ya existente.

---

## Celda de código #16 — Convolución manual sobre una imagen real de CIFAR-10 (Celda 32 del notebook)

**¿Qué hace esta celda en cristiano?**
Toma una foto real de CIFAR-10 (un avión, índice `29`), la convierte a escala de grises `[0, 1]`, y aplica nuestra función `convolucion_manual` con el mismo kernel vertical (`kernel`) y con su transpuesta (`kernel.T`, que detecta bordes horizontales) más `max_pooling_manual`, graficando los 5 pasos para ver qué "ve" un solo filtro convolucional en una imagen real.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `indice_ejemplo = 29          # un avión` | Elige la imagen #29 de CIFAR-10 entrenamiento, que es un avión con silueta bien marcada contra el cielo. |
| 2 | `imagen_gris = imagenes_cifar[indice_ejemplo].mean(axis=2) / 255.0` | Promedia los 3 canales RGB (`axis=2`, pasando de `(32, 32, 3)` a `(32, 32)`) para dejarla en escala de grises y la escala a `[0, 1]` dividiendo por `255.0`. |
| 4 | `bordes_verticales = relu_manual(convolucion_manual(imagen_gris, kernel, 0.0))` | Aplica el kernel `[[1,0,-1], [1,0,-1], [1,0,-1]]` con sesgo `0.0` + ReLU → resalta bordes verticales (`32×32 → 30×30`). |
| 5 | `bordes_horizontales = relu_manual(convolucion_manual(imagen_gris, kernel.T, 0.0))` | Al transponer `kernel.T` queda `[[1,1,1], [0,0,0], [-1,-1,-1]]`: ahora resta la fila inferior de la superior y resalta **bordes horizontales** (alas y fuselaje del avión). |
| 6 | `bordes_pool = max_pooling_manual(bordes_verticales)` | Aplica max pooling `2×2` sobre los bordes verticales (`30×30 → 15×15`): la mitad de tamaño conservando dónde están los bordes. |
| 8 | `figura, ejes = plt.subplots(1, 5, figsize=(16, 3.6))` | Crea una fila de 5 paneles visuales. |
| 9 | `ejes[0].imshow(imagenes_cifar[indice_ejemplo])` | Panel 1: la imagen original a color de `32×32`. |
| 10 | `ejes[0].set_title("Original " + str(imagenes_cifar[indice_ejemplo].shape[:2]) + " — " + clases_cifar[etiquetas_cifar[indice_ejemplo]])` | Título indicando tamaño `(32, 32)` y clase `"Avión"`. |
| 11 | `ejes[1].imshow(imagen_gris, cmap="gray")` | Panel 2: versión en escala de grises `32×32`. |
| 12 | `ejes[1].set_title("Escala de grises 32×32")` | Título del panel 2. |
| 13 | `ejes[2].imshow(bordes_verticales, cmap="magma")` | Panel 3: mapa de activación de bordes verticales (`30×30`) en paleta `"magma"` (negro=0, amarillo brillante=borde fuerte). |
| 14 | `ejes[2].set_title("Kernel vertical + ReLU " + str(bordes_verticales.shape))` | Título mostrando el tamaño resultante `(30, 30)`. |
| 15 | `ejes[3].imshow(bordes_horizontales, cmap="magma")` | Panel 4: mapa de activación de bordes horizontales (`30×30`). |
| 16 | `ejes[3].set_title("Kernel horizontal + ReLU " + str(bordes_horizontales.shape))` | Título mostrando `(30, 30)`. |
| 17 | `ejes[4].imshow(bordes_pool, cmap="magma")` | Panel 5: mapa tras Max Pooling (`15×15`). |
| 18 | `ejes[4].set_title("Max pooling " + str(bordes_pool.shape))` | Título mostrando `(15, 15)`. |
| 19 | `for eje in ejes:` | Recorre los 5 paneles en un bucle limpio. |
| 20 | `    eje.axis("off")` | Oculta los ejes de todos los paneles. |
| 21 | `plt.tight_layout()` | Ajusta márgenes. |
| 22 | `plt.show()` | Renderiza los 5 paneles. |

### Conceptos y generalidades
- **Puente entre Fase 2 y Fase 3:** una sola capa `Conv2D(32, ...)` de nuestra CNN hará exactamente esto **32 veces en paralelo** (cada filtro con sus propios pesos aprendidos para bordes, diagonales, texturas y colores), pero sobre los 3 canales RGB a la vez en lugar de escala de grises.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `axis=0` en `imagenes_cifar[indice_ejemplo].mean(axis=2)`?**
   Promediaría las 32 filas verticales produciendo una tira de `(32, 3)` en vez de una imagen gris `(32, 32)`. `axis=2` es el eje de los canales de color `(H, W, C)`.
2. **¿Por qué aquí la imagen pasa de `32×32` a `30×30` y luego `15×15`, pero en nuestra CNN pasa de `32×32` a `32×32` y luego `16×16`?**
   Porque `convolucion_manual` usa `padding="valid"` ($P=0$, pierde 1 píxel por lado: $32 \to 30$), mientras que la CNN usa `padding="same"` ($P=1$, conserva $32 \to 32$ y solo el pooling divide por 2: $32 \to 16 \to 8 \to 4$, evitando números impares como `15`).

---

## Celda de código #17 — Preprocesamiento: normalización, split estratificado, one-hot y conversión NCHW (Celda 34 del notebook)

**¿Qué hace esta celda en cristiano?**
Prepara CIFAR-10 y SVHN para entrenar tanto en Keras como en PyTorch: convierte los píxeles `uint8` (`0–255`) a `float32` en `[0, 1]` ([[normalizacion-min-max]]), separa un 10 % estratificado de validación ([[conjunto-de-validacion]]), genera etiquetas [[one-hot-encoding|one-hot]] para Keras, y crea copias en formato **NCHW** (`(N, 3, 32, 32)`) contiguas en memoria para PyTorch. **Nunca aplana las imágenes** porque la CNN necesita la forma 2D + canales.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `NUMERO_CLASES = 10` | Constante con el número de categorías de ambos datasets (`0..9`), usada para one-hot y para la capa de salida de las redes. |
| 4 | `def preparar_datos(imagenes, etiquetas, imagenes_prueba, etiquetas_prueba):` | Función que encapsula todo el preprocesamiento y devuelve un diccionario ordenado con las versiones listas para ambos frameworks. |
| 5 | `    X = imagenes.astype("float32") / 255.0` | Convierte a `float32` (4 bytes, estándar de redes neuronales) y escala cada píxel de `[0, 255]` a `[0.0, 1.0]` para estabilizar los gradientes. |
| 6 | `    X_prueba = imagenes_prueba.astype("float32") / 255.0` | Aplica la misma transformación fija (`/ 255.0`) al conjunto oficial de prueba (no hay riesgo de fuga porque `255.0` es una constante del formato de imagen, no una estadística estimada). |
| 7 | `    X_train, X_val, y_train, y_val = train_test_split(` | Separa el entrenamiento oficial en entrenamiento real (90 %) y validación (10 %). |
| 8 | `        X, etiquetas, test_size=0.1, stratify=etiquetas, random_state=SEMILLA` | `test_size=0.1` reserva el 10 % para validación; `stratify=etiquetas` conserva las proporciones exactas de cada clase (crítico en SVHN desbalanceado); `random_state=SEMILLA` fija el corte. |
| 9 | `    )` | Cierra `train_test_split`. |
| 10 | `    datos = {` | Crea un diccionario con todas las particiones de este dataset (evita tener 20 variables sueltas). |
| 11 | `        "X_train": X_train, "X_val": X_val, "X_prueba": X_prueba,` | Guarda las imágenes en formato **NHWC** `(N, 32, 32, 3)` para TensorFlow / Keras. |
| 12 | `        "y_train": y_train, "y_val": y_val, "y_prueba": etiquetas_prueba,` | Guarda las etiquetas enteras `0..9` (las usa PyTorch con `CrossEntropyLoss` y scikit-learn para métricas). |
| 13 | `        "y_train_one_hot": keras.utils.to_categorical(y_train, NUMERO_CLASES),` | Convierte etiquetas enteras de entrenamiento (ej. `3`) a vectores de 10 posiciones (`[0,0,0,1,0,0,0,0,0,0]`) porque Keras usará `categorical_crossentropy`. |
| 14 | `        "y_val_one_hot": keras.utils.to_categorical(y_val, NUMERO_CLASES),` | Hace la misma conversión one-hot para las etiquetas de validación de Keras. |
| 15 | `    }` | Cierra el diccionario inicial. |
| 16 | `    # copia NCHW para PyTorch` | Comentario guía para la creación de las copias transpuestas con los canales en el eje 1. |
| 17 | `    datos["X_train_nchw"] = np.ascontiguousarray(X_train.transpose(0, 3, 1, 2))` | Reordena los ejes de entrenamiento de NHWC `(N, 32, 32, 3)` a **NCHW** `(N, 3, 32, 32)` y asegura memoria contigua para PyTorch. |
| 18 | `    datos["X_val_nchw"] = np.ascontiguousarray(X_val.transpose(0, 3, 1, 2))` | Misma conversión NHWC → NCHW para validación de PyTorch. |
| 19 | `    datos["X_prueba_nchw"] = np.ascontiguousarray(X_prueba.transpose(0, 3, 1, 2))` | Misma conversión NHWC → NCHW para prueba de PyTorch. |
| 20 | `    return datos` | Devuelve el diccionario completo con 11 entradas listas para entrenar y evaluar. |
| 23 | `datos_cifar = preparar_datos(imagenes_cifar, etiquetas_cifar, imagenes_cifar_prueba, etiquetas_cifar_prueba)` | Preprocesa CIFAR-10 (45 000 train / 5 000 val / 10 000 prueba). |
| 24 | `datos_svhn = preparar_datos(imagenes_svhn, etiquetas_svhn, imagenes_svhn_prueba, etiquetas_svhn_prueba)` | Preprocesa SVHN (65 931 train / 7 326 val / 26 032 prueba). |
| 26 | `for nombre, datos in [("CIFAR-10", datos_cifar), ("SVHN", datos_svhn)]:` | Recorre ambos diccionarios para imprimir una verificación de sanidad. |
| 27 | `    print("=====", nombre, "=====")` | Encabezado por dataset. |
| 28 | `    print("Entrenamiento:", datos["X_train"].shape, "\| Validación:", datos["X_val"].shape,` | Confirma las formas NHWC de entrenamiento y validación. |
| 29 | `          "\| Prueba:", datos["X_prueba"].shape)` | Confirma la forma NHWC de prueba. |
| 30 | `    print("Formato PyTorch:", datos["X_train_nchw"].shape)` | Confirma que la versión PyTorch quedó `(N, 3, 32, 32)`. |
| 31 | `    print("Rango:", datos["X_train"].min(), "a", datos["X_train"].max(), "\| tipo:", datos["X_train"].dtype)` | Verifica que el rango sea exactamente `0.0 a 1.0` y el tipo `float32`. |
| 32 | `    print("Validación por clase:", np.bincount(datos["y_val"]))` | Verifica que la estratificación dejó 500 por clase en CIFAR-10 y las proporciones exactas del 10 % en SVHN. |

### Conceptos y generalidades
- **[[normalizacion-min-max]] (`/ 255.0`):** si metes píxeles `0–255` sin escalar, las sumas iniciales son enormes, los gradientes se disparan y el optimizador Adam tarda mucho más en estabilizarse (o diverge).
- **[[train-test-split]] + [[conjunto-de-validacion]]:** el conjunto de prueba **no se toca** hasta el final (Celda #29). La validación sirve para vigilar el sobreajuste época a época.
- **[[one-hot-encoding]] vs etiquetas enteras:** Keras con `categorical_crossentropy` requiere one-hot; si hubiéramos usado `sparse_categorical_crossentropy`, podríamos haber pasado `y_train` entero igual que en PyTorch.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos dividir por `255.0` y entrenamos con `float32` en `[0, 255]`?**
   La primera convolución sumaría valores 255 veces más grandes, produciendo logits extremos, softmax saturado (probabilidades casi `0` y `1` desde el inicio) y un entrenamiento mucho más lento o inestable con `lr=0.001`.
2. **¿Qué pasa si quitamos `stratify=etiquetas` en `train_test_split`?**
   En CIFAR-10 ya no tendrías exactamente 500 imágenes por clase en validación (habría variaciones aleatorias), y en SVHN (que está desbalanceado) podrías quedar con aún menos ejemplos del dígito `9` en validación, haciendo la curva `val_accuracy` más ruidosa.
3. **¿Qué pasa si metemos `X_train` (NHWC) en PyTorch o `X_train_nchw` (NCHW) en Keras?**
   **Crash inmediato!** PyTorch `nn.Conv2d(3, 32, ...)` espera `3` en el eje 1 (canales) y recibiría `32` (`RuntimeError: Given groups=1, weight of size [32, 3, 3, 3], expected input[128, 32, 32, 3] to have 3 channels, but got 32 channels instead`). Keras `Input(shape=(32, 32, 3))` lanzaría un error de incompatibilidad de formas al ver `(3, 32, 32)`.
4. **¿Qué pasa si cambiamos `y_train_one_hot` por `y_train` entero en Keras sin cambiar `loss="categorical_crossentropy"`?**
   Keras lanzaría un error de forma (`Shapes (None, 1) and (None, 10) are incompatible`). Para pasar enteros `0..9` en Keras habría que cambiar la pérdida a `loss="sparse_categorical_crossentropy"`.

---

## Celda de código #18 — Hiperparámetros globales de entrenamiento y regularización (Celda 36 del notebook)

**¿Qué hace esta celda en cristiano?**
Centraliza en un solo lugar las 5 perillas globales que comparten **todos** los modelos (Keras y PyTorch, CIFAR-10 y SVHN) para asegurar una comparación 100 % justa.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `EPOCAS = 15` | Número de vueltas completas al conjunto de entrenamiento (ver [[epocas-y-lotes]]). 15 es un compromiso razonable para entrenar 6 CNNs en CPU en ~40 min. |
| 2 | `TAMANO_LOTE = 128` | Cantidad de imágenes procesadas a la vez antes de cada actualización de pesos (`batch_size`). 128 aprovecha la vectorización de CPU sin perder el efecto regularizador del ruido de mini-lote. |
| 3 | `TASA_APRENDIZAJE = 0.001` | Tamaño del paso inicial del [[optimizador-adam]] (`lr = 1e-3`, el estándar dorado de Adam). |
| 4 | `DROPOUT_CONV = 0.25` | Fracción de activaciones que se apagan al azar tras cada bloque convolucional (25 %; ver [[dropout]]). Es más suave que en la capa densa para no destruir demasiada información espacial temprana. |
| 5 | `DROPOUT_DENSA = 0.5` | Fracción de neuronas apagadas al azar en la capa densa de 128 neuronas (50 %): donde se concentran el 73 % de los pesos de toda la red (`262 272` de `356 810`), así que necesita regularización más fuerte. |

### Conceptos y generalidades
- **[[epocas-y-lotes]]** y **[[dropout]]**: poner `DROPOUT_CONV < DROPOUT_DENSA` (`0.25` vs `0.5`) es una práctica clásica en CNNs (estilo VGG/CIFAR): las capas convolucionales tienen pocos parámetros compartidos y sobreajustan menos que la capa densa gigante del final.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si subimos `EPOCAS` de `15` a `30`?**
   En **CIFAR-10** la precisión de validación seguiría mejorando (a la época 15 todavía estaba bajando `val_loss`), aunque subiría el riesgo de sobreajuste al final (convendría [[early-stopping]]). En **SVHN** ya se aplana hacia la época 9, así que entrenar 30 épocas solo duplicaría el tiempo en CPU y aumentaría el sobreajuste.
2. **¿Qué pasa si subimos `TASA_APRENDIZAJE` de `0.001` a `0.1` en Adam?**
   El paso sería demasiado gigante: los pesos rebotarían violentamente sin converger, la pérdida se estancaría cerca de $\ln(10) \approx 2.30$ y la accuracy se quedaría en ~10 % (azar).
3. **¿Qué pasa si ponemos `TAMANO_LOTE = 16` o `TAMANO_LOTE = 2048`?**
   Con `16` habría 8× más pasos por época (mucho más lento en CPU y gradientes muy ruidosos); con `2048` habría poquísimas actualizaciones por época (convergencia más lenta en 15 épocas y peor generalización).

---

## Celda de código #19 — Definición y resumen de la CNN en TensorFlow / Keras (`Sequential`) (Celda 38 del notebook)

**¿Qué hace esta celda en cristiano?**
Define `crear_cnn_keras` (construye la [[cnn|CNN]] de 3 bloques convolucionales `32 → 64 → 128` + `Flatten` + `Dense(128)` + `Dense(10)` y la compila con Adam y entropía cruzada) y `entrenar_keras` (ejecuta `modelo.fit` cronometrando el tiempo). Luego crea el modelo de CIFAR-10 e imprime `.summary()` mostrando las dimensiones de cada capa y los **356 810 parámetros**.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def crear_cnn_keras(dropout_conv, dropout_densa):` | Función fábrica de CNNs en Keras; parametrizar los dos dropouts permite reutilizarla tanto para la CNN propuesta `(0.25, 0.5)` como para la CNN sin Dropout `(0.0, 0.0)` en la Celda #35. |
| 2 | `    modelo = keras.Sequential([` | Crea un modelo secuencial donde la salida de cada capa entra directamente a la siguiente. |
| 3 | `        keras.Input(shape=(32, 32, 3)),` | Declara explícitamente la forma de entrada de una imagen RGB en NHWC (`32×32×3`, sin el eje de lote). |
| 4 | `        layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),` | **Bloque 1 (Conv):** 32 filtros `3×3`, relleno `"same"` (conserva `32×32`), activación ReLU → salida `(32, 32, 32)`, `896` parámetros. |
| 5 | `        layers.MaxPooling2D(pool_size=2),` | **Bloque 1 (Pool):** reduce el mapa a la mitad (`32×32 → 16×16`), salida `(16, 16, 32)`, `0` parámetros. |
| 6 | `        layers.Dropout(dropout_conv),` | **Bloque 1 (Dropout):** apaga al azar el 25 % de las activaciones durante entrenamiento para frenar el [[sobreajuste]]. |
| 7 | `        layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),` | **Bloque 2 (Conv):** duplica los filtros a 64 (para combinar bordes en partes/texturas) manteniendo `16×16` → `(16, 16, 64)`, `18 496` parámetros. |
| 8 | `        layers.MaxPooling2D(pool_size=2),` | **Bloque 2 (Pool):** reduce a la mitad (`16×16 → 8×8`), salida `(8, 8, 64)`. |
| 9 | `        layers.Dropout(dropout_conv),` | **Bloque 2 (Dropout):** apaga el 25 % durante entrenamiento. |
| 10 | `        layers.Conv2D(128, kernel_size=3, padding="same", activation="relu"),` | **Bloque 3 (Conv):** duplica a 128 filtros de alto nivel (formas de objetos/dígitos) manteniendo `8×8` → `(8, 8, 128)`, `73 856` parámetros. |
| 11 | `        layers.MaxPooling2D(pool_size=2),` | **Bloque 3 (Pool):** reduce a la mitad (`8×8 → 4×4`), salida `(4, 4, 128)`. |
| 12 | `        layers.Dropout(dropout_conv),` | **Bloque 3 (Dropout):** apaga el 25 % durante entrenamiento. |
| 13 | `        layers.Flatten(),` | Desenrolla el cubo `(4, 4, 128)` en un vector 1D de $4 \times 4 \times 128 = 2\,048$ números para conectar con la parte clasificadora densa. |
| 14 | `        layers.Dense(128, activation="relu"),` | Capa oculta totalmente conectada de 128 neuronas con ReLU: combina globalmente todos los rasgos extraídos (`(2048 + 1) × 128 = 262 272` parámetros). |
| 15 | `        layers.Dropout(dropout_densa),` | Apaga al azar el 50 % de las 128 neuronas durante entrenamiento (regularización fuerte sobre el cuello de botella denso). |
| 16 | `        layers.Dense(NUMERO_CLASES, activation="softmax"),` | Capa de salida con 10 neuronas y **softmax** (convierte los puntajes en 10 probabilidades no negativas que suman `1.0`; `(128 + 1) × 10 = 1 290` parámetros). |
| 17 | `    ])` | Cierra la lista de capas del modelo `Sequential`. |
| 18 | `    modelo.compile(` | Configura cómo aprenderá la red antes de llamar a `.fit()`. |
| 19 | `        optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE),` | Elige [[optimizador-adam]] con tasa `0.001` (ajusta el paso adaptativamente por parámetro usando momento + RMSProp). |
| 20 | `        loss="categorical_crossentropy",` | [[funcion-de-perdida]] estándar para clasificación multiclase con etiquetas one-hot y salida softmax. |
| 21 | `        metrics=["accuracy"],` | Pide a Keras que además de la pérdida reporte el porcentaje de aciertos en cada época. |
| 22 | `    )` | Cierra `.compile()`. |
| 23 | `    return modelo` | Devuelve el modelo compilado y listo para entrenar. |
| 26 | `def entrenar_keras(modelo, datos):` | Función auxiliar que entrena cualquier modelo Keras y mide cuánto tarda. |
| 27 | `    inicio = time.time()` | Guarda la marca de tiempo actual en segundos antes de arrancar. |
| 28 | `    historial = modelo.fit(` | Inicia el bucle completo de entrenamiento por épocas y mini-lotes en Keras. |
| 29 | `        datos["X_train"], datos["y_train_one_hot"],` | Entrega las imágenes NHWC y etiquetas one-hot de entrenamiento. |
| 30 | `        validation_data=(datos["X_val"], datos["y_val_one_hot"]),` | Evalúa el modelo en validación al final de cada época (con Dropout automáticamente **apagado**). |
| 31 | `        epochs=EPOCAS,` | Entrena durante 15 épocas completas. |
| 32 | `        batch_size=TAMANO_LOTE,` | Usa mini-lotes de 128 imágenes por paso de gradiente. |
| 33 | `        verbose=2,` | Imprime una sola línea limpia por época (sin barras de progreso largas que ensucian el notebook). |
| 34 | `    )` | Cierra `.fit()`. |
| 35 | `    return historial.history, time.time() - inicio` | Devuelve el diccionario `historial.history` (`loss`, `accuracy`, `val_loss`, `val_accuracy`) y los segundos transcurridos. |
| 38 | `keras.utils.set_random_seed(SEMILLA)` | Reinicia la semilla justo antes de crear el modelo para que sus pesos iniciales sean reproducibles. |
| 39 | `cnn_keras_cifar = crear_cnn_keras(DROPOUT_CONV, DROPOUT_DENSA)` | Instancia la CNN para CIFAR-10 con Dropout `0.25` / `0.5`. |
| 40 | `cnn_keras_cifar.summary()` | Imprime la tabla arquitectónica capa por capa confirmando formas de salida y `356 810` parámetros totales. |

### Conceptos y generalidades
- **Pirámide típica de una CNN (`32×32×3 → 16×16×32 → 8×8×64 → 4×4×128`):** conforme el tamaño espacial baja a la mitad (menos píxeles), **duplicamos los filtros** (más conceptos abstractos). Así el volumen de información se comprime de forma gradual sin perder capacidad expresiva.
- **¿Por qué `Dense(128)` se lleva el 73 % de los parámetros?** Porque tras `Flatten` tiene `2 048` entradas conectadas todas contra todas con `128` neuronas (`262 272` pesos), mientras que las 3 capas convolucionales juntas solo suman `93 248` pesos gracias al **compartido espacial de pesos**.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `padding="same"` por `padding="valid"` en las 3 capas `Conv2D`?**
   Cada convolución `3×3` perdería 2 píxeles de alto y ancho:
   - Bloque 1: `32 → 30` (conv) → `15` (pool)
   - Bloque 2: `15 → 13` (conv) → `6` (pool, `13 // 2 = 6`, se pierde 1 fila/columna impar!)
   - Bloque 3: `6 → 4` (conv) → `2` (pool)
   Al llegar a `Flatten`, en vez de `4×4×128 = 2 048` tendríamos solo `2×2×128 = 512` valores! En Keras `Dense(128)` se adapta sola (y baja a ~160 000 parámetros), pero se pierde mucha información de los bordes de la imagen (donde en CIFAR-10 y SVHN suelen estar extremos del objeto o dígitos).
2. **¿Qué pasa si quitamos las 3 capas `MaxPooling2D(pool_size=2)`?**
   El mapa nunca se reduciría de `32×32`: al llegar a `Flatten` tendría `32 × 32 × 128 = 131 072` valores! La capa `Dense(128)` explotaría a **`16 777 344` parámetros** (casi 50× más grande), sería lentísima en CPU y sobreajustaría brutalmente.
3. **¿Qué pasa si cambiamos los filtros `32 → 64 → 128` por todos `32` (`32 → 32 → 32`) o por `128 → 256 → 512`?**
   - Con `32 → 32 → 32`: la red tendría muchos menos parámetros (~85 000), entrenaría más rápido, pero sufriría **subajuste** en CIFAR-10 por falta de filtros abstractos en capas profundas.
   - Con `128 → 256 → 512`: tendría más de 2.5 millones de parámetros, tardaría ~10× más en CPU y sobreajustaría si no añadimos más regularización o [[aumento-de-datos]].
4. **¿Qué pasa si cambiamos `kernel_size=3` por `kernel_size=5` o `kernel_size=1`?**
   - Con `kernel_size=5`: cada filtro tendría `25` pesos por canal en vez de `9` (casi **2.8× más parámetros** y cómputo en las convoluciones); dos `3×3` apiladas ya logran el mismo campo receptivo `5×5` con menos pesos y una ReLU extra en medio.
   - Con `kernel_size=1`: una convolución `1×1` **no mira píxeles vecinos** (solo combina los canales R, G, B de cada píxel aislado), así que no podría detectar bordes ni formas locales!
5. **¿Qué pasa si cambiamos `activation="softmax"` por `activation="sigmoid"` en la última capa?**
   `sigmoid` trata cada clase de forma independiente (las 10 probabilidades **no suman 1**; eso es para clasificación *multietiqueta*, donde una imagen puede ser gato y perro a la vez). En clasificación *multiclase* excluyente se usa `softmax`.

---

## Celda de código #20 — Entrenamiento de la CNN en Keras para CIFAR-10 (Celda 40 del notebook)

**¿Qué hace esta celda en cristiano?**
Lanza el entrenamiento de 15 épocas de `cnn_keras_cifar` sobre CIFAR-10, guarda su historial de pérdida/exactitud y muestra cuántos segundos tardó en CPU (~185 s).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `historial_keras_cifar, tiempo_keras_cifar = entrenar_keras(cnn_keras_cifar, datos_cifar)` | Llama a `entrenar_keras` sobre el modelo ya creado en la Celda #19 y desempaqueta la tupla devuelta en el diccionario de métricas por época y la duración en segundos. |
| 2 | `print("Tiempo:", round(tiempo_keras_cifar, 1), "segundos")` | Imprime el tiempo total de entrenamiento redondeado a 1 decimal (~185 s en CPU). |

### Conceptos y generalidades
- **Separación de celdas:** entrenar en su propia celda evita volver a ejecutar la definición si solo quieres re-entrenar o inspeccionar los logs de una corrida específica.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si vuelves a ejecutar esta celda *sin* re-ejecutar la Celda #19?**
   Keras **no reinicia los pesos**: entrenaría otras 15 épocas adicionales partiendo de donde se quedó (llegando a 30 épocas acumuladas), y `historial_keras_cifar` solo guardaría las últimas 15!

---

## Celda de código #21 — Creación y entrenamiento de la CNN en Keras para SVHN (Celda 42 del notebook)

**¿Qué hace esta celda en cristiano?**
Reinicia la semilla aleatoria a `42`, crea una **instancia nueva desde cero** de la misma CNN en Keras (`cnn_keras_svhn`), la entrena durante 15 épocas sobre SVHN y muestra el tiempo (~328 s, más largo que CIFAR-10 porque SVHN tiene 65 931 imágenes de entrenamiento frente a 45 000).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `keras.utils.set_random_seed(SEMILLA)` | Resetea las semillas aleatorias a `42` para que los pesos iniciales y el barajado de SVHN sean reproducibles e independientes del entrenamiento anterior. |
| 2 | `cnn_keras_svhn = crear_cnn_keras(DROPOUT_CONV, DROPOUT_DENSA)` | Instancia una red nueva desde cero con exactamente la misma arquitectura e hiperparámetros que la de CIFAR-10. |
| 3 | `historial_keras_svhn, tiempo_keras_svhn = entrenar_keras(cnn_keras_svhn, datos_svhn)` | Entrena la nueva CNN durante 15 épocas con las imágenes de SVHN y guarda su historial y duración. |
| 4 | `print("Tiempo:", round(tiempo_keras_svhn, 1), "segundos")` | Imprime el tiempo total en CPU (~328 s). |

### Conceptos y generalidades
- **Instancia nueva por dataset:** nunca debemos entrenar el mismo objeto modelo secuencialmente en CIFAR-10 y luego en SVHN (a menos que hagamos explícitamente [[transfer-learning]]); cada experimento necesita pesos frescos.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si entrenáramos `cnn_keras_cifar` directamente con `datos_svhn` sin llamar a `crear_cnn_keras(...)`?**
   Estaríamos haciendo *fine-tuning* desde los pesos de CIFAR-10 (ya no sería entrenamiento desde cero comparable con PyTorch) y además **destruiríamos** los pesos aprendidos de `cnn_keras_cifar` antes de evaluarlo en prueba!

---

## Celda de código #22 — Definición de la CNN en PyTorch (`RedCNN`), conteo de parámetros y pérdida (Celda 44 del notebook)

**¿Qué hace esta celda en cristiano?**
Replica **exactamente la misma CNN** de 356 810 parámetros en [[pytorch|PyTorch]] heredando de `nn.Module`: declara las capas en `__init__` (usando `padding=1` para igualar `padding="same"` y calculando explícitamente `128 * 4 * 4` para `nn.Linear`), conecta el flujo en `forward` devolviendo **logits crudos**, añade un método auxiliar `predecir_probabilidades`, define `contar_parametros` y `nn.CrossEntropyLoss()`, e instancia el modelo para CIFAR-10.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `class RedCNN(nn.Module):` | Define la arquitectura como una clase que hereda de `nn.Module` (el bloque base obligatorio de toda red en PyTorch que gestiona parámetros, `.train()`, `.eval()`, `.state_dict()`, etc.). |
| 2 | `    def __init__(self, dropout_conv, dropout_densa):` | Constructor de la red: recibe las tasas de Dropout y crea los objetos de cada capa. |
| 3 | `        super().__init__()` | Inicializa el constructor padre `nn.Module`; **siempre es obligatorio** antes de registrar capas o PyTorch lanzará error. |
| 4 | `        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)` | **Conv 1:** 3 canales de entrada (RGB) → 32 filtros `3×3`, `padding=1` (= `"same"`, mantiene `32×32`). `(3×3×3 + 1) × 32 = 896` params. |
| 5 | `        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)` | **Conv 2:** 32 canales de entrada → 64 filtros `3×3`, `padding=1` (mantiene `16×16`). `(3×3×32 + 1) × 64 = 18 496` params. |
| 6 | `        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)` | **Conv 3:** 64 canales de entrada → 128 filtros `3×3`, `padding=1` (mantiene `8×8`). `(3×3×64 + 1) × 128 = 73 856` params. |
| 7 | `        self.pool = nn.MaxPool2d(kernel_size=2)` | Capa de Max Pooling `2×2` (con `stride=2` por defecto). Como **no tiene pesos**, se puede instanciar una sola vez y reutilizar en los 3 bloques! |
| 8 | `        self.relu = nn.ReLU()` | Activación ReLU. Tampoco tiene pesos entrenables, por lo que basta un único objeto `self.relu` reutilizable. |
| 9 | `        self.dropout_conv = nn.Dropout(dropout_conv)` | Capa Dropout del 25 % para los 3 bloques convolucionales (tampoco tiene pesos; genera máscaras aleatorias nuevas en cada llamada en `forward`). |
| 10 | `        self.aplanar = nn.Flatten()` | Aplana todas las dimensiones a partir del eje 1: `(lote, 128, 4, 4)` → `(lote, 2048)` (conservando el eje 0 del lote). |
| 11 | `        self.densa = nn.Linear(128 * 4 * 4, 128)` | Capa totalmente conectada de `2 048` entradas a `128` neuronas (`(2048 + 1) × 128 = 262 272` params). A diferencia de Keras, en PyTorch **tienes que calcular y escribir a mano `128 * 4 * 4`**. |
| 12 | `        self.dropout_densa = nn.Dropout(dropout_densa)` | Capa Dropout del 50 % para la capa densa. |
| 13 | `        self.salida = nn.Linear(128, NUMERO_CLASES)` | Capa lineal final de `128` a `10` salidas crudas (**logits**, sin softmax). `(128 + 1) × 10 = 1 290` params. |
| 15 | `    def forward(self, x):` | Define el camino que sigue un lote de imágenes `x` de forma `(lote, 3, 32, 32)` al pasar por la red. |
| 16 | `        x = self.dropout_conv(self.pool(self.relu(self.conv1(x))))    # 32x32 -> 16x16` | Bloque 1 completo leyendo de adentro hacia afuera: `conv1` → `relu` → `pool` → `dropout_conv`. Forma resultante: `(lote, 32, 16, 16)`. |
| 17 | `        x = self.dropout_conv(self.pool(self.relu(self.conv2(x))))    # 16x16 -> 8x8` | Bloque 2 completo: `(lote, 32, 16, 16)` → `(lote, 64, 8, 8)`. |
| 18 | `        x = self.dropout_conv(self.pool(self.relu(self.conv3(x))))    # 8x8 -> 4x4` | Bloque 3 completo: `(lote, 64, 8, 8)` → `(lote, 128, 4, 4)`. |
| 19 | `        x = self.aplanar(x)` | Aplana cada mapa `128×4×4` en un vector de `2 048` valores → `(lote, 2048)`. |
| 20 | `        x = self.dropout_densa(self.relu(self.densa(x)))` | Pasa por la capa densa de 128 neuronas, activa con ReLU y aplica Dropout del 50 % → `(lote, 128)`. |
| 21 | `        return self.salida(x)                  # logits; la softmax va dentro de CrossEntropyLoss` | Devuelve los 10 puntajes sin normalizar (*logits*); **no** se aplica `softmax` aquí porque `nn.CrossEntropyLoss` hace `LogSoftmax + NLLLoss` internamente con mayor estabilidad numérica. |
| 23 | `    def predecir_probabilidades(self, x):` | Método de conveniencia para inferencia cuando sí queremos probabilidades entre `0` y `1` que sumen `1`. |
| 24 | `        return torch.softmax(self.forward(x), dim=1)` | Ejecuta `forward` y aplica `softmax` a lo largo de `dim=1` (las 10 clases de cada imagen, NO a lo largo del lote `dim=0`). |
| 27 | `def contar_parametros(modelo):` | Función equivalente al `modelo.count_params()` de Keras (PyTorch no trae un `.summary()` integrado). |
| 28 | `    total = 0` | Inicializa el acumulador en cero. |
| 29 | `    for parametro in modelo.parameters():` | Recorre todos los tensores de pesos y sesgos registrados en `self.conv1`, `self.conv2`, `self.conv3`, `self.densa` y `self.salida`. |
| 30 | `        total = total + parametro.numel()` | `.numel()` (*number of elements*) devuelve cuántos números tiene ese tensor y lo suma al total. |
| 31 | `    return total` | Devuelve `356 810`: confirmación exacta de que las redes de Keras y PyTorch son gemelas. |
| 34 | `funcion_perdida = nn.CrossEntropyLoss()` | Instancia la [[funcion-de-perdida]] multiclase de PyTorch (espera **logits** de forma `(lote, 10)` y **etiquetas enteras `long`** de forma `(lote,)`). |
| 36 | `torch.manual_seed(SEMILLA)` | Fija la semilla de PyTorch en `42` antes de inicializar los pesos aleatorios. |
| 37 | `cnn_pytorch_cifar = RedCNN(DROPOUT_CONV, DROPOUT_DENSA)` | Crea la instancia de la CNN para CIFAR-10. |
| 38 | `print(cnn_pytorch_cifar)` | Imprime la estructura legible de las capas de `RedCNN`. |
| 39 | `print("Parámetros entrenables:", contar_parametros(cnn_pytorch_cifar))` | Imprime `Parámetros entrenables: 356810`, verificando paridad total con Keras. |

### Conceptos y generalidades
- **¿Por qué se pueden reutilizar `self.pool`, `self.relu` y `self.dropout_conv` en los 3 bloques, pero NO `self.conv1`?** Porque `MaxPool2d`, `ReLU` y `Dropout` **no tienen pesos aprendibles** (son operaciones sin estado), mientras que cada `Conv2d` tiene sus propios filtros y canales distintos (`3→32`, `32→64`, `64→128`).
- **¿Por qué `logits` + `nn.CrossEntropyLoss` y no `softmax` al final?** En PyTorch, `CrossEntropyLoss` combina internamente `log_softmax` + `nll_loss` usando el truco *log-sum-exp* que evita desbordamientos (`NaN` por `log(0)`).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `padding=1` por `padding=0` en `conv1`, `conv2`, `conv3` sin tocar `self.densa = nn.Linear(128 * 4 * 4, 128)`?**
   **¡Explota con `RuntimeError`!** Con `padding=0` las dimensiones pasan de `32 → 30 → 15 → 13 → 6 → 4 → 2`, así que tras `Flatten` el tensor mide `(lote, 128 * 2 * 2) = (lote, 512)`, pero `self.densa` espera `2048` columnas (`RuntimeError: mat1 and mat2 shapes cannot be multiplied (128x512 and 2048x128)`). Para arreglarlo habría que cambiar `nn.Linear(128 * 2 * 2, 128)` (o usar `nn.LazyLinear(128)`).
2. **¿Qué pasa si aplicamos `torch.softmax(self.salida(x), dim=1)` dentro de `forward` y seguimos usando `nn.CrossEntropyLoss()`?**
   Se aplicaría **doble softmax**! La pérdida ya no sería la entropía cruzada real, los gradientes se aplastarían drásticamente y la red aprendería muchísimo más lento y con peor accuracy.
3. **¿Qué pasa si en `predecir_probabilidades` ponemos `dim=0` en lugar de `dim=1` en `torch.softmax(..., dim=1)`?**
   En lugar de que las 10 probabilidades de cada imagen sumen `1`, sumarían `1` las probabilidades de todas las imágenes del lote para una misma clase! Las predicciones serían completamente absurdas.
4. **¿Qué pasa si cambiamos `self.conv2 = nn.Conv2d(32, 64, ...)` por `nn.Conv2d(16, 64, ...)`?**
   Crash inmediato en el primer lote: `conv1` saca 32 mapas de características y `conv2` exigiría 16 (`RuntimeError: expected input to have 16 channels, but got 32`).
5. **¿Qué pasa si olvidamos llamar a `super().__init__()`?**
   Al ejecutar la siguiente línea (`self.conv1 = ...`), PyTorch lanza `AttributeError: cannot assign module before Module.__init__() call`.

---

## Celda de código #23 — Bucle de entrenamiento, evaluación, `DataLoader` y predicción en PyTorch (Celda 45 del notebook)

**¿Qué hace esta celda en cristiano?**
Implementa toda la maquinaria de entrenamiento, validación, carga por mini-lotes e inferencia en PyTorch (el equivalente manual de lo que Keras oculta dentro de `.fit()`, `.evaluate()` y `.predict()`): `entrenar_una_epoca`, `evaluar_pytorch`, `crear_cargador`, `entrenar_pytorch` y `predecir_pytorch`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def entrenar_una_epoca(modelo, cargador, optimizador):` | Ejecuta una vuelta completa sobre todos los mini-lotes de entrenamiento y devuelve `(perdida_media, exactitud)`. |
| 2 | `    modelo.train()                             # activa el Dropout` | Pone el modelo en modo **entrenamiento**: activa `Dropout` para que apague neuronas al azar (si hubiera BatchNorm, también actualizaría sus estadísticas). |
| 3 | `    perdida_total = 0.0` | Acumulador de la suma ponderada de pérdidas de todos los ejemplos de la época. |
| 4 | `    aciertos = 0` | Contador total de imágenes clasificadas correctamente en la época. |
| 5 | `    total = 0` | Contador total de imágenes procesadas en la época. |
| 6 | `    for imagenes, etiquetas in cargador:` | Itera mini-lote a mini-lote (`128` imágenes y `128` etiquetas por paso; el último lote puede ser menor). |
| 7 | `        optimizador.zero_grad()                # borra los gradientes del lote anterior` | Pone a cero los gradientes acumulados en cada peso; **vital** porque PyTorch suma gradientes por defecto entre lotes. |
| 8 | `        salidas = modelo(imagenes)             # propagación hacia adelante` | Llama internamente a `modelo.forward(imagenes)` y obtiene los logits de forma `(lote, 10)`. |
| 9 | `        perdida = funcion_perdida(salidas, etiquetas)` | Calcula la entropía cruzada promedio del mini-lote actual (es un tensor escalar con grafo de autograd). |
| 10 | `        perdida.backward()                     # retropropagación` | Calcula automáticamente las derivadas parciales (gradientes) de la pérdida respecto a los 356 810 parámetros usando la regla de la cadena ([[descenso-del-gradiente]]). |
| 11 | `        optimizador.step()                     # Adam actualiza los pesos` | Mueve todos los pesos un paso en dirección opuesta al gradiente usando las reglas adaptativas de [[optimizador-adam]]. |
| 13 | `        perdida_total = perdida_total + perdida.item() * len(etiquetas)` | `.item()` extrae el número Python puro (liberando el grafo) y se multiplica por `len(etiquetas)` para ponderar bien el último lote, que suele tener menos de 128 imágenes. |
| 14 | `        aciertos = aciertos + (salidas.argmax(dim=1) == etiquetas).sum().item()` | Toma la clase con mayor logit por imagen (`argmax(dim=1)`), compara contra la etiqueta real y suma cuántos aciertos hubo en el lote. |
| 15 | `        total = total + len(etiquetas)` | Suma el tamaño de este lote al total de imágenes vistas. |
| 16 | `    return perdida_total / total, aciertos / total` | Devuelve la pérdida media exacta por imagen y la accuracy promedio de toda la época. |
| 19 | `def evaluar_pytorch(modelo, cargador):` | Evalúa el modelo sobre validación (o sobre entrenamiento sin Dropout) sin modificar los pesos. |
| 20 | `    modelo.eval()                              # desactiva el Dropout` | Pone el modelo en modo **evaluación**: apaga `Dropout` para usar el 100 % de las neuronas y obtener predicciones deterministas. |
| 21 | `    perdida_total = 0.0` | Acumulador de pérdida total. |
| 22 | `    aciertos = 0` | Contador de aciertos. |
| 23 | `    total = 0` | Contador total de imágenes evaluadas. |
| 24 | `    with torch.no_grad():` | Desactiva el cálculo y guardado de gradientes: reduce mucho el uso de memoria RAM y acelera la inferencia. |
| 25 | `        for imagenes, etiquetas in cargador:` | Recorre el cargador por bloques grandes (1 000 imágenes). |
| 26 | `            salidas = modelo(imagenes)` | Propagación hacia adelante únicamente (sin `backward` ni `step`). |
| 27 | `            perdida_total = perdida_total + funcion_perdida(salidas, etiquetas).item() * len(etiquetas)` | Acumula la pérdida ponderada por el número real de muestras del bloque. |
| 28 | `            aciertos = aciertos + (salidas.argmax(dim=1) == etiquetas).sum().item()` | Cuenta cuántas predicciones coincidieron con la etiqueta real. |
| 29 | `            total = total + len(etiquetas)` | Acumula el total de imágenes evaluadas. |
| 30 | `    return perdida_total / total, aciertos / total` | Devuelve pérdida media y exactitud exacta en el conjunto evaluado. |
| 33 | `def crear_cargador(X, y, mezclar):` | Convierte arreglos NumPy `(X, y)` en un `DataLoader` de PyTorch listo para iterar por lotes. |
| 34 | `    conjunto = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())` | Convierte `X` (`float32`) y `y` a tensores compartiendo memoria; `.long()` convierte las etiquetas a `int64`, que es el tipo obligatorio de `nn.CrossEntropyLoss`. |
| 35 | `    if mezclar:` | Si es para entrenamiento (`mezclar=True`)... |
| 36 | `        return DataLoader(conjunto, batch_size=TAMANO_LOTE, shuffle=True,` | ...crea lotes de `128` imágenes barajados aleatoriamente al inicio de cada época. |
| 37 | `                          generator=torch.Generator().manual_seed(SEMILLA))` | Pasa un generador con semilla fija `42` para que el orden de barajado de lotes sea reproducible. |
| 38 | `    return DataLoader(conjunto, batch_size=1000)` | Si `mezclar=False` (validación/evaluación), no baraja y usa bloques grandes de `1 000` imágenes para evaluar más rápido. |
| 41 | `def entrenar_pytorch(modelo, datos):` | Función maestra equivalente a `entrenar_keras`: arma cargadores, crea Adam, corre las 15 épocas y registra el historial con las **mismas llaves** que Keras. |
| 42 | `    cargador_train = crear_cargador(datos["X_train_nchw"], datos["y_train"], True)` | Cargador de entrenamiento NCHW en lotes mezclados de 128. |
| 43 | `    cargador_val = crear_cargador(datos["X_val_nchw"], datos["y_val"], False)` | Cargador de validación NCHW sin barajar en bloques de 1 000. |
| 44 | `    optimizador = torch.optim.Adam(modelo.parameters(), lr=TASA_APRENDIZAJE)` | Crea el optimizador Adam conectado a todos los parámetros de `modelo` con `lr=0.001`. |
| 45 | `    historial = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}` | Usa **exactamente las mismas 4 llaves** que `historial.history` de Keras para reutilizar todas las gráficas y tablas después. |
| 47 | `    inicio = time.time()` | Inicia el cronómetro. |
| 48 | `    for epoca in range(1, EPOCAS + 1):` | Recorre las épocas numeradas del `1` al `15`. |
| 49 | `        perdida_train, exactitud_train = entrenar_una_epoca(modelo, cargador_train, optimizador)` | Entrena 1 época completa y obtiene sus métricas (medidas con Dropout activo, igual que `fit` en Keras). |
| 50 | `        perdida_val, exactitud_val = evaluar_pytorch(modelo, cargador_val)` | Evalúa en validación al cierre de la época (con Dropout apagado). |
| 51 | `        historial["loss"].append(perdida_train)` | Registra la pérdida de entrenamiento de esta época. |
| 52 | `        historial["accuracy"].append(exactitud_train)` | Registra la exactitud de entrenamiento. |
| 53 | `        historial["val_loss"].append(perdida_val)` | Registra la pérdida de validación. |
| 54 | `        historial["val_accuracy"].append(exactitud_val)` | Registra la exactitud de validación. |
| 55 | `        print("Época", epoca, "/", EPOCAS,` | Imprime el progreso de la época con formato idéntico al log de Keras. |
| 56 | `              "\| loss:", round(perdida_train, 4), "- accuracy:", round(exactitud_train, 4),` | Muestra pérdida y accuracy de entrenamiento a 4 decimales. |
| 57 | `              "\| val_loss:", round(perdida_val, 4), "- val_accuracy:", round(exactitud_val, 4))` | Muestra pérdida y accuracy de validación a 4 decimales. |
| 58 | `    return historial, time.time() - inicio` | Devuelve el diccionario `historial` y el tiempo total transcurrido en segundos. |
| 61 | `def predecir_pytorch(modelo, X_nchw):` | Equivalente a `modelo.predict(...)` de Keras: devuelve la matriz `(N, 10)` de probabilidades softmax sobre un arreglo NCHW. |
| 62 | `    modelo.eval()` | Apaga Dropout para que las predicciones sean estables y usen toda la red. |
| 63 | `    probabilidades = []` | Lista que irá guardando los bloques de predicciones `(1000, 10)` en NumPy. |
| 64 | `    with torch.no_grad():` | Desactiva autograd para ahorrar RAM durante inferencia. |
| 65 | `        for inicio in range(0, len(X_nchw), 1000):          # por partes: todo junto no cabe en memoria` | Recorre el dataset de 1 000 en 1 000 imágenes (ej. 26 032 imágenes de prueba en SVHN llenarían varios GB de activaciones intermedias si se pasaran de golpe). |
| 66 | `            lote = torch.from_numpy(X_nchw[inicio:inicio + 1000])` | Convierte el bloque actual de 1 000 imágenes a tensor PyTorch. |
| 67 | `            probabilidades.append(modelo.predecir_probabilidades(lote).numpy())` | Calcula probabilidades softmax `(lote, 10)`, pasa a NumPy y las guarda en la lista. |
| 68 | `    return np.concatenate(probabilidades)` | Une todos los bloques verticalmente en un único arreglo `(N, 10)` idéntico al que devuelve `cnn_keras.predict(...)`. |

### Conceptos y generalidades
- **Los 5 mandamientos del bucle de PyTorch:** `zero_grad()` → `modelo(x)` → `loss(y_hat, y)` → `backward()` → `step()`. Si fallas u olvidas uno solo de estos pasos, la red se rompe o aprende mal.
- **`modelo.train()` vs `modelo.eval()` + `torch.no_grad()`:** son dos interruptores **independientes**:
  - `modelo.eval()` cambia el comportamiento de capas como `Dropout` y `BatchNorm`.
  - `torch.no_grad()` desactiva el motor de derivadas (autograd) para ahorrar memoria y tiempo. Durante validación y prueba hay que usar **los dos**.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos `optimizador.zero_grad()` dentro del bucle?**
   Los gradientes de cada lote se **sumarían** infinitamente sobre los de los lotes anteriores! El gradiente crecería descontrolado, apuntando en direcciones obsoletas, y la pérdida oscilaría o divergiría sin aprender bien.
2. **¿Qué pasa si olvidamos `modelo.eval()` en `evaluar_pytorch` o `predecir_pytorch`?**
   El `Dropout` seguiría encendido (apagando el 25 % de mapas y 50 % de neuronas densas al azar) durante validación y prueba! Las métricas de validación y test saldrían **artificialmente más bajas** y, además, si predijeras dos veces la misma imagen, te daría resultados distintos cada vez.
3. **¿Qué pasa si olvidamos `with torch.no_grad():` en `evaluar_pytorch` o `predecir_pytorch`?**
   Las predicciones numéricas serían iguales, **pero** PyTorch guardaría en RAM todos los tensores intermedios de cada convolución para un futuro `backward()` que nunca llega, consumiendo gigabytes extra de memoria y volviendo la evaluación más lenta (y si pasaras todo SVHN de golpe, te quedas sin RAM).
4. **¿Qué pasa si quitamos `.long()` en `torch.from_numpy(y).long()`?**
   En Windows, `np.array(etiquetas)` de NumPy suele tener tipo `int32` (`torch.int32`) en lugar de `int64` (`torch.long`). `nn.CrossEntropyLoss()` exige estrictamente `int64` y lanzaría `RuntimeError: expected scalar type Long but found Int`.
5. **¿Qué pasa si en `predecir_pytorch` quitamos el bucle `for inicio in range(0, len(X_nchw), 1000)` y pasamos las 26 032 imágenes de prueba de SVHN de una sola vez?**
   Solo la salida de `conv1` para 26 032 imágenes mediría `26032 × 32 × 32 × 32 × 4 bytes ≈ 3.4 GB`, más los bloques siguientes: puede provocar un pico de RAM o un error `MemoryError` / *Out of Memory* en CPU.
6. **¿Qué pasa si en `perdida_total` sumamos `perdida` (el tensor) en vez de `perdida.item()`?**
   Cada iteración mantendría vivo todo el grafo computacional de los lotes anteriores dentro de `perdida_total`, generando una fuga de memoria progresiva hasta agotar la RAM!

---

## Celda de código #24 — Entrenamiento de la CNN en PyTorch para CIFAR-10 (Celda 47 del notebook)

**¿Qué hace esta celda en cristiano?**
Ejecuta el entrenamiento de 15 épocas de `cnn_pytorch_cifar` sobre CIFAR-10 y muestra su duración en CPU (~582 s, unas 3× más lento que Keras en este equipo por las optimizaciones oneDNN de TensorFlow en CPU).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `historial_pytorch_cifar, tiempo_pytorch_cifar = entrenar_pytorch(cnn_pytorch_cifar, datos_cifar)` | Llama a `entrenar_pytorch` con la CNN creada en la Celda #22 y los datos NCHW de CIFAR-10; guarda el historial y el tiempo. |
| 2 | `print("Tiempo:", round(tiempo_pytorch_cifar, 1), "segundos")` | Imprime el tiempo de ejecución en segundos (~582 s). |

### Conceptos y generalidades
- **¿Por qué PyTorch tarda ~3× más que Keras aquí en CPU?** TensorFlow en Windows trae **oneDNN** activado por defecto con kernels muy agresivamente optimizados para convoluciones NHWC en CPU x86, mientras que PyTorch en CPU sobre NCHW con 12 hilos tiene mayor sobrecarga por lote en este hardware. En GPU las velocidades son prácticamente idénticas.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si vuelves a ejecutar esta celda sin re-instanciar `cnn_pytorch_cifar`?**
   Igual que en Keras, `cnn_pytorch_cifar` continuaría entrenando 15 épocas más desde sus pesos actuales (con un optimizador Adam reiniciado desde cero), sobrescribiendo `historial_pytorch_cifar`.

---

## Celda de código #25 — Creación y entrenamiento de la CNN en PyTorch para SVHN (Celda 49 del notebook)

**¿Qué hace esta celda en cristiano?**
Resetea la semilla de PyTorch a `42`, crea una CNN nueva desde cero (`cnn_pytorch_svhn`), la entrena 15 épocas sobre SVHN y muestra el tiempo transcurrido (~892 s).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `torch.manual_seed(SEMILLA)` | Reinicia la semilla de PyTorch a `42` para obtener inicialización reproducible e independiente de CIFAR-10. |
| 2 | `cnn_pytorch_svhn = RedCNN(DROPOUT_CONV, DROPOUT_DENSA)` | Instancia una red completamente nueva con pesos aleatorios frescos y los mismos dropouts (`0.25` / `0.5`). |
| 3 | `historial_pytorch_svhn, tiempo_pytorch_svhn = entrenar_pytorch(cnn_pytorch_svhn, datos_svhn)` | Entrena 15 épocas sobre las 65 931 imágenes de entrenamiento de SVHN y evalúa en las 7 326 de validación. |
| 4 | `print("Tiempo:", round(tiempo_pytorch_svhn, 1), "segundos")` | Imprime el tiempo en segundos (~892 s). |

### Conceptos y generalidades
- **Paridad total de experimento:** esta celda es el espejo exacto de la Celda #21 en Keras.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `torch.manual_seed(SEMILLA)` antes de crear `cnn_pytorch_svhn`?**
   Funcionaría igual de bien en términos estadísticos, pero los pesos iniciales dependerían de cuántos números aleatorios consumió el entrenamiento previo de CIFAR-10, rompiendo la reproducibilidad aislada de SVHN.

---

## Celda de código #26 — Guardado de modelos entrenados e historiales en disco (Celda 51 del notebook)

**¿Qué hace esta celda en cristiano?**
Guarda en la carpeta `salidas/` los 4 modelos entrenados (`.keras` para TensorFlow/Keras y `.pt` con `state_dict()` para PyTorch) junto con los 4 historiales de pérdida/exactitud en formato `.csv`, y lista el contenido ordenado de la carpeta para comprobar que todo se guardó bien.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `cnn_keras_cifar.save("salidas/cnn_keras_cifar10.keras")` | Guarda el modelo completo de Keras para CIFAR-10 (arquitectura + pesos + optimizador) en el formato nativo moderno `.keras`. |
| 2 | `cnn_keras_svhn.save("salidas/cnn_keras_svhn.keras")` | Guarda el modelo completo de Keras entrenado en SVHN. |
| 3 | `torch.save(cnn_pytorch_cifar.state_dict(), "salidas/cnn_pytorch_cifar10.pt")` | Guarda únicamente el diccionario de pesos/sesgos (`state_dict()`) de la CNN de PyTorch para CIFAR-10 (es la práctica oficial recomendada por PyTorch). |
| 4 | `torch.save(cnn_pytorch_svhn.state_dict(), "salidas/cnn_pytorch_svhn.pt")` | Guarda el `state_dict()` entrenado de la CNN de PyTorch para SVHN. |
| 6 | `pd.DataFrame(historial_keras_cifar).to_csv("salidas/historial_keras_cifar10.csv", index_label="epoca")` | Convierte el diccionario de 4 listas en tabla y lo guarda como CSV nombrando la columna de índice `"epoca"`. |
| 7 | `pd.DataFrame(historial_keras_svhn).to_csv("salidas/historial_keras_svhn.csv", index_label="epoca")` | Guarda el historial de entrenamiento/validación de Keras en SVHN. |
| 8 | `pd.DataFrame(historial_pytorch_cifar).to_csv("salidas/historial_pytorch_cifar10.csv", index_label="epoca")` | Guarda el historial de PyTorch en CIFAR-10. |
| 9 | `pd.DataFrame(historial_pytorch_svhn).to_csv("salidas/historial_pytorch_svhn.csv", index_label="epoca")` | Guarda el historial de PyTorch en SVHN. |
| 10 | `print(sorted(os.listdir("salidas")))` | Lista alfabéticamente todos los archivos guardados en `salidas/` como verificación visual rápida. |

### Conceptos y generalidades
- **`.keras` vs `state_dict()` (`.pt`):**
  - En Keras, `.save("archivo.keras")` guarda **arquitectura + pesos + configuración de compilación**; para cargarlo basta `keras.models.load_model("archivo.keras")` sin redefinir el código.
  - En PyTorch, guardar `state_dict()` solo guarda los **tensores de pesos**; para recargarlo debes instanciar `RedCNN(...)` primero y luego llamar a `modelo.load_state_dict(torch.load(...))`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en PyTorch hacemos `torch.save(cnn_pytorch_cifar, ...)` en lugar de `torch.save(cnn_pytorch_cifar.state_dict(), ...)`?**
   Usaría `pickle` para serializar la clase completa `RedCNN`: queda frágil si renombras la clase, mueves el archivo o cambias de versión de PyTorch, y puede abrir riesgos de seguridad al cargar pickles. Por eso la guía oficial de PyTorch recomienda siempre guardar `state_dict()`.

---

## Celda de código #27 — Gráficas de curvas de pérdida y exactitud (Celda 53 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja una cuadrícula de `2×4` (8 gráficas) con las [[curvas-de-aprendizaje]] (entropía cruzada y accuracy por época, entrenamiento en azul vs validación en naranja) para los 4 modelos: arriba CIFAR-10 (Keras y PyTorch), abajo SVHN (Keras y PyTorch).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def graficar_curvas(historial, titulo, ejes):` | Función reutilizable que recibe un diccionario `historial`, un título y un par de ejes `(ejes[0], ejes[1])` donde pintar pérdida y exactitud. |
| 2 | `    epocas = range(1, len(historial["loss"]) + 1)` | Genera el eje X `[1, 2, ..., 15]` (empezando en 1 para que las épocas se lean en humano y no en 0..14). |
| 4 | `    ejes[0].plot(epocas, historial["loss"], color=COLOR_AZUL, label="Entrenamiento")` | Traza la curva de pérdida de entrenamiento en azul en el eje izquierdo del par. |
| 5 | `    ejes[0].plot(epocas, historial["val_loss"], color=COLOR_NARANJA, label="Validación")` | Traza la curva de pérdida de validación en naranja encima para detectar si divergen (sobreajuste). |
| 6 | `    ejes[0].set_title(titulo + " — pérdida")` | Pone el título del panel de pérdida. |
| 7 | `    ejes[0].set_xlabel("Época")` | Etiqueta del eje X. |
| 8 | `    ejes[0].set_ylabel("Entropía cruzada")` | Etiqueta del eje Y indicando la función de pérdida graficada. |
| 9 | `    ejes[0].legend()` | Muestra la leyenda Entrenamiento vs Validación. |
| 11 | `    ejes[1].plot(epocas, historial["accuracy"], color=COLOR_AZUL, label="Entrenamiento")` | Traza la curva de exactitud de entrenamiento en el eje derecho del par. |
| 12 | `    ejes[1].plot(epocas, historial["val_accuracy"], color=COLOR_NARANJA, label="Validación")` | Traza la exactitud de validación en naranja. |
| 13 | `    ejes[1].set_title(titulo + " — exactitud")` | Título del panel de exactitud. |
| 14 | `    ejes[1].set_xlabel("Época")` | Etiqueta del eje X. |
| 15 | `    ejes[1].set_ylabel("Accuracy")` | Etiqueta del eje Y. |
| 16 | `    ejes[1].legend()` | Muestra la leyenda. |
| 19 | `figura, ejes = plt.subplots(2, 4, figsize=(20, 8))` | Crea una matriz de 2 filas (dataset) × 4 columnas (2 para Keras + 2 para PyTorch). |
| 20 | `graficar_curvas(historial_keras_cifar, "CIFAR-10 Keras", ejes[0, 0:2])` | Fila 0, columnas 0–1: pérdida y accuracy de CIFAR-10 en Keras. |
| 21 | `graficar_curvas(historial_pytorch_cifar, "CIFAR-10 PyTorch", ejes[0, 2:4])` | Fila 0, columnas 2–3: pérdida y accuracy de CIFAR-10 en PyTorch. |
| 22 | `graficar_curvas(historial_keras_svhn, "SVHN Keras", ejes[1, 0:2])` | Fila 1, columnas 0–1: pérdida y accuracy de SVHN en Keras. |
| 23 | `graficar_curvas(historial_pytorch_svhn, "SVHN PyTorch", ejes[1, 2:4])` | Fila 1, columnas 2–3: pérdida y accuracy de SVHN en PyTorch. |
| 24 | `plt.tight_layout()` | Ajusta espacios entre las 8 subgráficas. |
| 25 | `plt.show()` | Renderiza el tablero completo de 8 curvas. |

### Conceptos y generalidades
- **¿Por qué en estas gráficas la curva naranja (`val_accuracy`) aparece POR ENCIMA de la azul (`accuracy`)?** ¡Pregunta clásica de examen oral! **NO es un bug ni fuga de datos**: durante la época, `accuracy` de entrenamiento se calcula con **Dropout ENCENDIDO** (25 % de mapas + 50 % de la densa apagados) y promediado *mientras los pesos todavía mejoran*; en cambio `val_accuracy` se mide al final de la época con **Dropout APAGADO** (100 % de la red activa).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué veríamos en estas curvas si quitáramos el Dropout (`0.0, 0.0`)?**
   La curva azul de entrenamiento subiría rápidamente por encima de la naranja (llegando a ~0.87 en CIFAR-10) mientras `val_loss` empezaría a **subir** desde la época 7 — señal inequívoca de [[sobreajuste]] (como comprobaremos en la Celda #35).

---

## Celda de código #28 — Medición justa de la brecha de sobreajuste (Celda 55 del notebook)

**¿Qué hace esta celda en cristiano?**
Recalcula la exactitud sobre el conjunto de entrenamiento de los 4 modelos con el **Dropout apagado** (`evaluate` en Keras, `evaluar_pytorch` con `eval()` en PyTorch) para compararla en igualdad de condiciones con la `val_accuracy` final, y construye una tabla con la brecha real de [[sobreajuste]], la `val_loss` mínima y en qué época ocurrió.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `inicio = time.time()` | Arranca el cronómetro para medir cuánto tarda evaluar ambos modelos de Keras en entrenamiento. |
| 2 | `exactitud_keras_cifar = cnn_keras_cifar.evaluate(datos_cifar["X_train"], datos_cifar["y_train_one_hot"],` | Evalúa `cnn_keras_cifar` en las 45 000 imágenes de entrenamiento con Dropout automáticamente **apagado**; `.evaluate()` devuelve `[loss, accuracy]`. |
| 3 | `                                                 batch_size=1000, verbose=0)[1]` | Usa lotes grandes de 1 000 para ir rápido, oculta la barra (`verbose=0`) y extrae `[1]` (la exactitud, descartando `[0]` que es la pérdida). |
| 4 | `exactitud_keras_svhn = cnn_keras_svhn.evaluate(datos_svhn["X_train"], datos_svhn["y_train_one_hot"],` | Evalúa la CNN de Keras de SVHN sobre sus 65 931 imágenes de entrenamiento sin Dropout. |
| 5 | `                                               batch_size=1000, verbose=0)[1]` | Extrae el índice `[1]` (`accuracy`). |
| 6 | `print("Evaluación Keras:", round(time.time() - inicio, 1), "s")` | Imprime cuánto tiempo tardó la evaluación en Keras. |
| 8 | `inicio = time.time()` | Reinicia el cronómetro para PyTorch. |
| 9 | `exactitud_pytorch_cifar = evaluar_pytorch(` | Llama a `evaluar_pytorch` (que activa `modelo.eval()` y `torch.no_grad()`, apagando el Dropout). |
| 10 | `    cnn_pytorch_cifar, crear_cargador(datos_cifar["X_train_nchw"], datos_cifar["y_train"], False))[1]` | Crea un cargador sin mezclar (`False`, lotes de 1 000) sobre `X_train_nchw` de CIFAR-10 y toma `[1]` (`exactitud`). |
| 11 | `exactitud_pytorch_svhn = evaluar_pytorch(` | Evalúa la CNN de PyTorch de SVHN sobre su conjunto de entrenamiento sin Dropout. |
| 12 | `    cnn_pytorch_svhn, crear_cargador(datos_svhn["X_train_nchw"], datos_svhn["y_train"], False))[1]` | Extrae `[1]` (`exactitud`). |
| 13 | `print("Evaluación PyTorch:", round(time.time() - inicio, 1), "s")` | Imprime el tiempo de evaluación en PyTorch. |
| 15 | `modelos = [` | Lista de 4 tuplas unificando las estadísticas de los 4 modelos entrenados. |
| 16 | `    ("CIFAR-10", "Keras", historial_keras_cifar, exactitud_keras_cifar),` | Tupla para CIFAR-10 Keras. |
| 17 | `    ("CIFAR-10", "PyTorch", historial_pytorch_cifar, exactitud_pytorch_cifar),` | Tupla para CIFAR-10 PyTorch. |
| 18 | `    ("SVHN", "Keras", historial_keras_svhn, exactitud_keras_svhn),` | Tupla para SVHN Keras. |
| 19 | `    ("SVHN", "PyTorch", historial_pytorch_svhn, exactitud_pytorch_svhn),` | Tupla para SVHN PyTorch. |
| 20 | `]` | Cierra la lista de modelos. |
| 22 | `filas = []` | Lista vacía para armar las 4 filas de la tabla resumen. |
| 23 | `for dataset, framework, historial, exactitud_train in modelos:` | Recorre cada uno de los 4 modelos. |
| 24 | `    filas.append({` | Agrega un diccionario con las métricas de diagnóstico de sobreajuste. |
| 25 | `        "dataset": dataset,` | Nombre del dataset. |
| 26 | `        "framework": framework,` | Nombre del framework. |
| 27 | `        "accuracy train (sin Dropout)": round(exactitud_train, 4),` | Exactitud real del modelo completo sobre entrenamiento (ej. ~0.80 en CIFAR-10). |
| 28 | `        "accuracy val (final)": round(historial["val_accuracy"][-1], 4),` | Último valor (`[-1]`, época 15) de la exactitud de validación (ej. ~0.74 en CIFAR-10). |
| 29 | `        "brecha": round(exactitud_train - historial["val_accuracy"][-1], 4),` | Resta `train - val`: mide el sobreajuste real (5–6 puntos en CIFAR-10, ~3–4 puntos en SVHN → sobreajuste leve/controlado). |
| 30 | `        "val_loss mínima": round(min(historial["val_loss"]), 4),` | Mejor (menor) pérdida alcanzada en validación a lo largo de las 15 épocas. |
| 31 | `        "época de val_loss mínima": int(np.argmin(historial["val_loss"])) + 1,` | Índice donde ocurrió la mínima pérdida (`np.argmin`) sumándole `+ 1` para pasar de índice `0..14` a número de época `1..15`. |
| 32 | `        "val_loss final": round(historial["val_loss"][-1], 4),` | Pérdida de validación en la época 15: si es casi igual a la mínima, no hubo sobreajuste tardío; si es mucho mayor, se pasó de épocas. |
| 33 | `    })` | Cierra la fila. |
| 34 | `tabla_brecha = pd.DataFrame(filas)` | Construye la tabla Pandas. |
| 35 | `tabla_brecha` | Muestra la tabla en el notebook. |

### Conceptos y generalidades
- **Diagnóstico honesto de [[sobreajuste]]:** restar `historial["accuracy"][-1] - historial["val_accuracy"][-1]` habría dado una **brecha negativa** (un espejismo provocado por el Dropout). Recalcular `exactitud_train` con Dropout apagado revela la brecha verdadera (~5–6 puntos en CIFAR-10).
- **Señal de cuándo parar (`época de val_loss mínima`):** si el mínimo está en la época 14–15 (CIFAR-10), el modelo todavía tenía margen de mejora con más épocas; si está cerca del medio y `val_loss final` sube mucho (como en CNN sin Dropout), convenía usar [[early-stopping]].

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos `[1]` en `cnn_keras_cifar.evaluate(...)[1]`?**
   `exactitud_keras_cifar` sería una **lista** `[loss, accuracy]` en lugar de un número `float`, y al intentar hacer `round(exactitud_train, 4)` Python lanzaría `TypeError: type list doesn't define __round__ method`.
2. **¿Qué pasa si en la línea 31 olvidamos el `+ 1` en `int(np.argmin(historial["val_loss"])) + 1`?**
   Reportaría las épocas desplazadas en 1 (`0..14` en vez de `1..15`), diciendo por ejemplo "época 14" cuando realmente fue la última época (`15`).

---

## Celda de código #29 — Evaluación final en prueba y tabla de métricas (Celda 58 del notebook)

**¿Qué hace esta celda en cristiano?**
Usa por **primera y única vez** el conjunto oficial de prueba (`X_prueba`, nunca visto durante entrenamiento ni decisiones de diseño) para generar las probabilidades y clases predichas de los 4 modelos, calcula `accuracy`, `precisión macro`, `recall macro`, `F1 macro` y `F1 weighted`, y guarda el resultado en `salidas/metricas_prueba.csv`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `probabilidades_keras_cifar = cnn_keras_cifar.predict(datos_cifar["X_prueba"], batch_size=1000, verbose=0)` | Genera las probabilidades softmax `(10000, 10)` del modelo Keras sobre la prueba oficial de CIFAR-10. |
| 2 | `probabilidades_keras_svhn = cnn_keras_svhn.predict(datos_svhn["X_prueba"], batch_size=1000, verbose=0)` | Genera las probabilidades softmax `(26032, 10)` de Keras sobre la prueba oficial de SVHN. |
| 3 | `probabilidades_pytorch_cifar = predecir_pytorch(cnn_pytorch_cifar, datos_cifar["X_prueba_nchw"])` | Genera las probabilidades softmax `(10000, 10)` de PyTorch sobre CIFAR-10 usando bloques de 1 000 con `eval()` + `no_grad()`. |
| 4 | `probabilidades_pytorch_svhn = predecir_pytorch(cnn_pytorch_svhn, datos_svhn["X_prueba_nchw"])` | Genera las probabilidades softmax `(26032, 10)` de PyTorch sobre SVHN. |
| 6 | `prediccion_keras_cifar = probabilidades_keras_cifar.argmax(axis=1)` | Para cada imagen (fila), escoge el índice `0..9` de la columna con mayor probabilidad (`axis=1`) → vector 1D de 10 000 clases predichas. |
| 7 | `prediccion_keras_svhn = probabilidades_keras_svhn.argmax(axis=1)` | Clases predichas por Keras en SVHN (`(26032,)`). |
| 8 | `prediccion_pytorch_cifar = probabilidades_pytorch_cifar.argmax(axis=1)` | Clases predichas por PyTorch en CIFAR-10 (`(10000,)`). |
| 9 | `prediccion_pytorch_svhn = probabilidades_pytorch_svhn.argmax(axis=1)` | Clases predichas por PyTorch en SVHN (`(26032,)`). |
| 11 | `resultados = [` | Agrupa los 4 pares `(y_real, prediccion)` con sus etiquetas de dataset y framework. |
| 12 | `    ("CIFAR-10", "Keras", datos_cifar["y_prueba"], prediccion_keras_cifar),` | Resultado de CIFAR-10 Keras. |
| 13 | `    ("CIFAR-10", "PyTorch", datos_cifar["y_prueba"], prediccion_pytorch_cifar),` | Resultado de CIFAR-10 PyTorch. |
| 14 | `    ("SVHN", "Keras", datos_svhn["y_prueba"], prediccion_keras_svhn),` | Resultado de SVHN Keras. |
| 15 | `    ("SVHN", "PyTorch", datos_svhn["y_prueba"], prediccion_pytorch_svhn),` | Resultado de SVHN PyTorch. |
| 16 | `]` | Cierra la lista `resultados`. |
| 18 | `filas = []` | Lista vacía para acumular las 4 filas de la tabla final de métricas. |
| 19 | `for dataset, framework, y_real, prediccion in resultados:` | Recorre los 4 modelos. |
| 20 | `    filas.append({` | Calcula y guarda las 5 métricas de clasificación estándar. |
| 21 | `        "dataset": dataset,` | Dataset evaluado. |
| 22 | `        "framework": framework,` | Framework evaluado. |
| 23 | `        "accuracy": round(accuracy_score(y_real, prediccion), 4),` | Porcentaje total de imágenes acertadas. |
| 24 | `        "precisión macro": round(precision_score(y_real, prediccion, average="macro"), 4),` | Promedio simple de la precisión de las 10 clases (cada clase vale `1/10`, sin importar su tamaño). |
| 25 | `        "recall macro": round(recall_score(y_real, prediccion, average="macro"), 4),` | Promedio simple del recall (sensibilidad) de las 10 clases. |
| 26 | `        "F1 macro": round(f1_score(y_real, prediccion, average="macro"), 4),` | Promedio simple del F1 por clase: **la métrica clave en SVHN** porque no se deja inflar por los dígitos frecuentes (`1`, `2`). |
| 27 | `        "F1 weighted": round(f1_score(y_real, prediccion, average="weighted"), 4),` | Promedio ponderado por la cantidad de ejemplos de cada clase (en CIFAR-10 balanceado coincide con F1 macro; en SVHN queda ligeramente más alto que F1 macro). |
| 28 | `    })` | Cierra la fila. |
| 29 | `tabla_prueba = pd.DataFrame(filas)` | Arma el `DataFrame` resumen. |
| 30 | `tabla_prueba.to_csv("salidas/metricas_prueba.csv", index=False)` | Exporta la tabla a CSV sin columna extra de índice numérico (`index=False`). |
| 31 | `tabla_prueba` | Muestra la tabla en el notebook (~0.747/0.740 en CIFAR-10; ~0.918/0.907 en SVHN). |

### Conceptos y generalidades
- **[[metricas-de-clasificacion]] (`macro` vs `weighted`):** en CIFAR-10 (balanceado) `F1 macro ≈ F1 weighted ≈ accuracy`. En SVHN (desbalanceado 3:1), `accuracy = 0.918` mientras `F1 macro = 0.910`: esa diferencia de ~0.8 puntos refleja exactamente que las clases más chicas (`9`, `8`, `0`) cuestan ligeramente más que el dígito dominante `1`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `argmax(axis=0)` en lugar de `argmax(axis=1)`?**
   En vez de elegir la clase ganadora para cada imagen (`10 000` valores), buscaría cuál de las 10 000 imágenes tuvo la probabilidad más alta para cada una de las 10 clases (un vector de solo `10` elementos!), haciendo explotar `accuracy_score` por tamaños incompatibles.
2. **¿Qué pasa si quitamos `average="macro"` en `precision_score` / `f1_score`?**
   Por defecto en scikit-learn `average="binary"`, que solo funciona para 2 clases! Con 10 clases lanzaría `ValueError: Target is multiclass but average='binary'`.

---

## Celda de código #30 — Reportes de clasificación detallados por clase (Celda 59 del notebook)

**¿Qué hace esta celda en cristiano?**
Imprime el `classification_report` completo de scikit-learn para cada uno de los 4 modelos, desglosando `precision`, `recall`, `f1-score` y `support` (cantidad real de imágenes) **clase por clase** con 3 decimales.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `print("===== CIFAR-10 — Keras — prueba =====")` | Encabezado visual para el primer reporte. |
| 2 | `print(classification_report(datos_cifar["y_prueba"], prediccion_keras_cifar, target_names=clases_cifar, digits=3))` | Muestra precisión, recall, F1 y soporte de cada una de las 10 clases de CIFAR-10 para Keras, usando los nombres en español (`target_names`) y 3 decimales (`digits=3`). |
| 3 | `print("===== CIFAR-10 — PyTorch — prueba =====")` | Encabezado para CIFAR-10 PyTorch. |
| 4 | `print(classification_report(datos_cifar["y_prueba"], prediccion_pytorch_cifar, target_names=clases_cifar, digits=3))` | Reporte detallado por clase de PyTorch en CIFAR-10 (permite verificar que ambos frameworks sufren en las mismas clases difíciles: Gato, Pájaro, Perro). |
| 5 | `print("===== SVHN — Keras — prueba =====")` | Encabezado para SVHN Keras. |
| 6 | `print(classification_report(datos_svhn["y_prueba"], prediccion_keras_svhn, target_names=clases_svhn, digits=3))` | Reporte detallado por dígito `0..9` de Keras en SVHN (la columna `support` deja ver el desbalance en prueba: ~5 099 del dígito `1` vs ~1 595 del `9`). |
| 7 | `print("===== SVHN — PyTorch — prueba =====")` | Encabezado para SVHN PyTorch. |
| 8 | `print(classification_report(datos_svhn["y_prueba"], prediccion_pytorch_svhn, target_names=clases_svhn, digits=3))` | Reporte detallado por dígito de PyTorch en SVHN. |

### Conceptos y generalidades
- **Diagnóstico por clase:** un promedio global puede esconder una clase rota. El `classification_report` muestra inmediatamente que en CIFAR-10 **Automóvil, Barco y Camión** superan el 85 % de F1 mientras **Gato** cae cerca del 55–60 %.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si omitimos `target_names=clases_cifar`?**
   Funciona igual, pero las filas saldrían numeradas `0, 1, 2, ..., 9` y tendrías que recordar de memoria que `3` es Gato y `5` es Perro.

---

## Celda de código #31 — Gráfica de las 4 matrices de confusión (Celda 61 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja una cuadrícula `2×2` con las [[matriz-de-confusion|matrices de confusión]] de los 4 modelos en prueba (arriba CIFAR-10 Keras y PyTorch, abajo SVHN Keras y PyTorch) para ver visualmente qué clases se confunden entre sí fuera de la diagonal principal.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(2, 2, figsize=(16, 15))` | Crea un lienzo grande (`16×15` pulgadas) de 2 filas × 2 columnas para que los 100 números de cada matriz `10×10` se lean cómodamente. |
| 2 | `ConfusionMatrixDisplay.from_predictions(datos_cifar["y_prueba"], prediccion_keras_cifar, display_labels=clases_cifar,` | Calcula y grafica automáticamente la matriz de confusión de CIFAR-10 Keras usando los nombres de clases en los ejes. |
| 3 | `                                        cmap="Blues", ax=ejes[0, 0], colorbar=False, xticks_rotation=45)` | Paleta azul, dibuja en arriba-izquierda (`ejes[0, 0]`), quita la barra de color lateral (ya se ven los números exactos) y rota 45° las etiquetas X para que no se encimen. |
| 4 | `ejes[0, 0].set_title("CIFAR-10 — Keras")` | Título del cuadrante superior izquierdo. |
| 5 | `ConfusionMatrixDisplay.from_predictions(datos_cifar["y_prueba"], prediccion_pytorch_cifar, display_labels=clases_cifar,` | Matriz de confusión de CIFAR-10 PyTorch. |
| 6 | `                                        cmap="Blues", ax=ejes[0, 1], colorbar=False, xticks_rotation=45)` | Dibuja en arriba-derecha (`ejes[0, 1]`) con etiquetas rotadas 45°. |
| 7 | `ejes[0, 1].set_title("CIFAR-10 — PyTorch")` | Título del cuadrante superior derecho. |
| 8 | `ConfusionMatrixDisplay.from_predictions(datos_svhn["y_prueba"], prediccion_keras_svhn, display_labels=clases_svhn,` | Matriz de confusión de SVHN Keras. |
| 9 | `                                        cmap="Blues", ax=ejes[1, 0], colorbar=False)` | Dibuja en abajo-izquierda (`ejes[1, 0]`); no rota `xticks` porque los dígitos `"0".."9"` son de un solo carácter. |
| 10 | `ejes[1, 0].set_title("SVHN — Keras")` | Título del cuadrante inferior izquierdo. |
| 11 | `ConfusionMatrixDisplay.from_predictions(datos_svhn["y_prueba"], prediccion_pytorch_svhn, display_labels=clases_svhn,` | Matriz de confusión de SVHN PyTorch. |
| 12 | `                                        cmap="Blues", ax=ejes[1, 1], colorbar=False)` | Dibuja en abajo-derecha (`ejes[1, 1]`). |
| 13 | `ejes[1, 1].set_title("SVHN — PyTorch")` | Título del cuadrante inferior derecho. |
| 14 | `plt.tight_layout()` | Ajusta espacios entre las 4 matrices. |
| 15 | `plt.show()` | Renderiza la figura completa. |

### Conceptos y generalidades
- **Lectura de la [[matriz-de-confusion]]:** **filas** = clase verdadera (*True label*), **columnas** = clase predicha (*Predicted label*). La diagonal son los aciertos; cualquier número grande fuera de la diagonal señala un par de clases problemático (Gato↔Perro, Automóvil↔Camión, 1↔7, 3↔5).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si añadimos `normalize="true"` en `ConfusionMatrixDisplay.from_predictions(...)` para SVHN?**
   Cada fila se dividiría por el total real de esa clase (mostrando **recall en porcentaje `0.00–1.00`** en lugar de conteos brutos). En un dataset desbalanceado como SVHN, eso evita que el dígito `1` (5 099 muestras) se vea siempre mucho más oscuro que el `9` (1 595 muestras) solo por tener más imágenes!

---

## Celda de código #32 — Extracción de las 6 confusiones más frecuentes por dataset (Celda 62 del notebook)

**¿Qué hace esta celda en cristiano?**
Recorre todas las celdas fuera de la diagonal de la matriz de confusión, las ordena de mayor a menor cantidad de errores e imprime el "Top 6" de pares `Clase Real -> Clase Predicha` más confundidos por Keras en CIFAR-10 y en SVHN.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def confusiones_frecuentes(y_real, prediccion, nombres_clases, cantidad):` | Define la función que extrae y muestra los `cantidad` errores más comunes de una matriz de confusión. |
| 2 | `    matriz = confusion_matrix(y_real, prediccion)` | Calcula la matriz numérica `10×10` donde `matriz[real, predicha]` cuenta cuántas imágenes reales de `real` fueron clasificadas como `predicha`. |
| 3 | `    confusiones = []` | Lista vacía para juntar todas las parejas de errores posibles (`10 × 9 = 90` pares fuera de la diagonal). |
| 4 | `    for real in range(NUMERO_CLASES):` | Recorre las 10 filas (clase verdadera). |
| 5 | `        for predicha in range(NUMERO_CLASES):` | Recorre las 10 columnas (clase predicha). |
| 6 | `            if real != predicha:` | **Excluye la diagonal principal** (los aciertos) para quedarse únicamente con las confusiones reales. |
| 7 | `                confusiones.append((matriz[real, predicha], nombres_clases[real], nombres_clases[predicha]))` | Guarda tuplas `(conteo, nombre_real, nombre_predicho)`; poner el `conteo` **primero** hace que `.sort()` ordene por cantidad automáticamente. |
| 8 | `    confusiones.sort(reverse=True)` | Ordena la lista de mayor a menor error (descendente). |
| 9 | `    for valor, real, predicha in confusiones[:cantidad]:` | Toma solo los primeros `cantidad` elementos (`[:6]`) y desempaqueta cada tupla. |
| 10 | `        print(" ", real, "->", predicha, ":", valor, "imágenes")` | Imprime de forma clara, por ejemplo: `Gato -> Perro : 185 imágenes`. |
| 13 | `print("CIFAR-10 (Keras) — 6 confusiones más frecuentes:")` | Encabezado para CIFAR-10. |
| 14 | `confusiones_frecuentes(datos_cifar["y_prueba"], prediccion_keras_cifar, clases_cifar, 6)` | Imprime el Top 6 de confusiones en CIFAR-10 (animales parecidos: Gato↔Perro, Ciervo↔Caballo, y vehículos: Camión↔Automóvil). |
| 15 | `print("SVHN (Keras) — 6 confusiones más frecuentes:")` | Encabezado para SVHN. |
| 16 | `confusiones_frecuentes(datos_svhn["y_prueba"], prediccion_keras_svhn, clases_svhn, 6)` | Imprime el Top 6 de confusiones en SVHN (trazos parecidos: `1↔7`, `3↔5`, `6↔8`, `2↔7`). |

### Conceptos y generalidades
- **Direccionalidad del error (`A -> B` vs `B -> A`):** que `Gato -> Perro` sea más alto que `Perro -> Gato` revela sesgo de la red hacia predecir Perro en casos ambiguos.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `if real != predicha:`?**
   Las 10 celdas de la diagonal (los aciertos, con ~700–5 000 imágenes cada una) dominarían por completo los primeros puestos, imprimiendo `Automóvil -> Automóvil` en vez de confusiones reales!
2. **¿Qué pasa si quitamos `reverse=True` en `confusiones.sort(reverse=True)`?**
   Ordenaría de menor a mayor, mostrando los pares con `0` confusiones (los más fáciles, como `Barco -> Rana: 0 imágenes`) en lugar de los errores más frecuentes.

---

## Celda de código #33 — Visualización de los primeros 16 errores de clasificación (Celda 63 del notebook)

**¿Qué hace esta celda en cristiano?**
Encuentra todas las imágenes de prueba donde la red de Keras se equivocó, imprime cuántos errores totales cometió y dibuja los primeros 16 errores de CIFAR-10 y de SVHN mostrando encima la clase real, la clase predicha y la **confianza** (`%`) que tuvo el modelo al equivocarse.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def mostrar_errores(imagenes_prueba, y_real, prediccion, probabilidades, nombres_clases, titulo):` | Declara la función de análisis cualitativo de errores; usa las imágenes originales `uint8` (`imagenes_prueba`) para mostrarlas nítidas. |
| 2 | `    errores = np.where(prediccion != y_real)[0]` | Obtiene el arreglo 1D con los índices exactos de todas las imágenes de prueba donde la red falló. |
| 3 | `    print(titulo, "->", len(errores), "errores de", len(y_real))` | Imprime el conteo absoluto de errores (ej. ~2 530 de 10 000 en CIFAR-10; ~2 135 de 26 032 en SVHN). |
| 4 | `    plt.figure(figsize=(14, 4.2))` | Crea un lienzo panorámico para 2 filas × 8 columnas = 16 miniaturas. |
| 5 | `    for posicion in range(16):` | Recorre los primeros 16 errores. |
| 6 | `        indice = errores[posicion]` | Toma el índice en el conjunto de prueba del `posicion`-ésimo error. |
| 7 | `        plt.subplot(2, 8, posicion + 1)` | Activa la casilla correspondiente (`1..16`). |
| 8 | `        plt.imshow(imagenes_prueba[indice])` | Dibuja la imagen real que confundió a la CNN. |
| 9 | `        plt.title("Real: " + nombres_clases[y_real[indice]] + "\nPred: " + nombres_clases[prediccion[indice]]` | Primera parte del título de 2 líneas: clase verdadera arriba y clase predicha abajo. |
| 10 | `                  + " (" + str(round(probabilidades[indice].max() * 100)) + "%)", fontsize=8)` | Añade entre paréntesis la probabilidad máxima (confianza softmax en `%`) que asignó la red a su predicción equivocada. |
| 11 | `        plt.axis("off")` | Oculta ejes de la miniatura. |
| 12 | `    plt.suptitle(titulo)` | Título general de la figura. |
| 13 | `    plt.tight_layout()` | Ajusta márgenes para que los títulos de 2 líneas no se pisen. |
| 14 | `    plt.show()` | Renderiza los 16 errores. |
| 17 | `mostrar_errores(imagenes_cifar_prueba, datos_cifar["y_prueba"], prediccion_keras_cifar, probabilidades_keras_cifar,` | Primera línea de la llamada para los errores de CIFAR-10. |
| 18 | `                clases_cifar, "CIFAR-10 — primeros 16 errores de Keras")` | Segunda línea: nombres de clases y título. |
| 19 | `mostrar_errores(imagenes_svhn_prueba, datos_svhn["y_prueba"], prediccion_keras_svhn, probabilidades_keras_svhn,` | Primera línea de la llamada para los errores de SVHN. |
| 20 | `                clases_svhn, "SVHN — primeros 16 errores de Keras")` | Segunda línea: nombres de dígitos y título. |

### Conceptos y generalidades
- **Inspección de errores ("error analysis"):** ver los fallos reales permite distinguir errores **evitables** (modelo débil) de errores **intrínsecos** (fotos de 32×32 irreconocibles incluso para humanos, dígitos cortados/borrosos o dígitos vecinos que engañan a la red en SVHN).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quisiéramos ver los 16 errores donde la red estuvo *más equivocadamente segura* (mayor confianza en un fallo)?**
   En vez de tomar `errores[0..15]` en orden de aparición, ordenaríamos `errores` por `probabilidades[errores].max(axis=1)` en orden descendente! Eso destapa errores de etiquetado o confusiones sistemáticas graves.

---

## Celda de código #34 — Visualización de los 32 kernels aprendidos y 16 mapas de características (Celda 66 del notebook)

**¿Qué hace esta celda en cristiano?**
Abre la "caja negra" de la primera capa `Conv2D` de la CNN de Keras entrenada en CIFAR-10: (1) extrae sus **32 kernels `3×3×3` aprendidos**, los reescala a `[0, 1]` para poder pintarlos como mini-imágenes RGB, y (2) construye un modelo extractor con la API Funcional (`keras.Model`) que saca los **mapas de características** (`32×32×32`) producidos sobre la primera imagen de prueba y dibuja 16 de ellos junto a la imagen original.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `pesos_conv1, sesgos_conv1 = cnn_keras_cifar.layers[0].get_weights()` | Extrae los 2 arreglos NumPy entrenados de la primera capa (`layers[0]`, que es `Conv2D(32, ...)`): `pesos_conv1` de forma `(3, 3, 3, 32)` y `sesgos_conv1` de forma `(32,)`. |
| 2 | `print("Pesos de la primera capa:", pesos_conv1.shape, "(alto, ancho, canales de entrada, filtros) \| sesgos:", sesgos_conv1.shape)` | Confirma el orden de ejes de pesos de TensorFlow/Keras: `(3, 3, 3, 32)` y 32 sesgos (total: `3×3×3×32 + 32 = 896`). |
| 4 | `plt.figure(figsize=(12, 3))` | Crea el lienzo para mostrar los 32 filtros en 2 filas × 16 columnas. |
| 5 | `for filtro in range(32):` | Recorre los 32 filtros aprendidos de la primera capa. |
| 6 | `    kernel_aprendido = pesos_conv1[:, :, :, filtro]` | Extrae el filtro número `filtro` con forma `(3, 3, 3)`: exactamente como una mini-imagen RGB de 3×3 píxeles! |
| 7 | `    kernel_aprendido = (kernel_aprendido - kernel_aprendido.min()) / (kernel_aprendido.max() - kernel_aprendido.min())` | Normalización Min-Max a `[0.0, 1.0]` porque los pesos aprendidos tienen valores positivos y negativos (ej. `-0.4` a `+0.5`), y `plt.imshow` requiere `[0, 1]` para floats RGB. |
| 8 | `    plt.subplot(2, 16, filtro + 1)` | Activa la casilla correspondiente (`1..32`). |
| 9 | `    plt.imshow(kernel_aprendido)` | Dibuja el kernel `3×3×3` como cuadro de color (se ven detectores de bordes claro/oscuro y manchas de color aprendidas automáticamente por gradiente). |
| 10 | `    plt.axis("off")` | Oculta los ejes de la miniatura. |
| 11 | `plt.suptitle("Los 32 kernels 3×3×3 aprendidos por la primera capa (Keras, CIFAR-10), vistos como color")` | Título principal de los 32 filtros. |
| 12 | `plt.tight_layout()` | Ajusta espacios. |
| 13 | `plt.show()` | Renderiza los 32 kernels. |
| 15 | `# mapas de características: un modelo que devuelve la salida de la primera Conv2D` | Comentario guía: anuncia la construcción del extractor intermedio con la API Funcional de Keras. |
| 16 | `extractor = keras.Model(inputs=cnn_keras_cifar.inputs, outputs=cnn_keras_cifar.layers[0].output)` | Crea un submodelo usando la API Funcional que comparte los **mismos pesos** de `cnn_keras_cifar` pero corta el grafo justo después de la primera `Conv2D` (ya con ReLU aplicado), devolviendo los 32 [[mapa-de-caracteristicas\|mapas de características]]. |
| 17 | `mapas = extractor.predict(datos_cifar["X_prueba"][0:1], verbose=0)[0]       # (32, 32, 32)` | Usa `0:1` (y no `0`) para conservar el eje de lote `(1, 32, 32, 3)`; `.predict()` devuelve `(1, 32, 32, 32)` y `[0]` quita el eje de lote dejando `(32, 32, 32)`. |
| 19 | `plt.figure(figsize=(14, 4))` | Prepara una cuadrícula de 2 filas × 9 columnas (columna 1 para la imagen original, columnas 2..9 para 8 mapas en cada fila = 16 mapas). |
| 20 | `plt.subplot(2, 9, 1)` | Activa la casilla `1` (fila 1, columna 1) para la foto original. |
| 21 | `plt.imshow(imagenes_cifar_prueba[0])` | Muestra la primera imagen de prueba original en color. |
| 22 | `plt.title(clases_cifar[datos_cifar["y_prueba"][0]], fontsize=9)` | Escribe su etiqueta real encima (ej. `"Gato"`). |
| 23 | `plt.axis("off")` | Quita los ejes. |
| 24 | `for filtro in range(16):` | Recorre los primeros 16 filtros (`0..15`) para dibujar sus mapas de activación. |
| 25 | `    plt.subplot(2, 9, filtro + 2 + (filtro >= 8))` | Truco inteligente de indexación: para `filtro = 0..7`, `filtro >= 8` es `False` (`0`), ocupando las casillas `2..9` (fila 1); para `filtro = 8..15`, `filtro >= 8` es `True` (`1`), saltándose la casilla `10` (debajo de la foto original) y ocupando `11..18` (fila 2)! |
| 26 | `    plt.imshow(mapas[:, :, filtro], cmap="magma")` | Dibuja el mapa de características `32×32` del `filtro` actual con paleta `"magma"` (zonas brillantes = donde ese filtro se disparó). |
| 27 | `    plt.title("Filtro " + str(filtro), fontsize=8)` | Pone el número de filtro como título. |
| 28 | `    plt.axis("off")` | Oculta los ejes. |
| 29 | `plt.suptitle("Mapas de características de la primera capa (16 de 32)")` | Título general. |
| 30 | `plt.tight_layout()` | Ajusta márgenes. |
| 31 | `plt.show()` | Renderiza la foto original junto a sus 16 mapas de características. |

### Conceptos y generalidades
- **[[kernel-filtro]] y [[mapa-de-caracteristicas]] en vivo:** esta celda cierra el círculo con la Fase 2. En la Fase 2 diseñamos a mano `[[1,0,-1], ...]` para detectar bordes; aquí vemos que el descenso del gradiente **inventó solo** filtros de bordes orientados y filtros de color!
- **¿Por qué solo se pueden pintar "como color RGB" los kernels de la *primera* capa y no los de `Conv2` o `Conv3`?** Porque solo `Conv1` tiene `3` canales de entrada (R, G, B). Un filtro de `Conv2` mide `(3, 3, 32)` (32 canales abstractos, no RGB) y uno de `Conv3` mide `(3, 3, 64)`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en la línea 17 escribimos `datos_cifar["X_prueba"][0]` en vez de `datos_cifar["X_prueba"][0:1]`?**
   `X_prueba[0]` tiene forma 3D `(32, 32, 3)` (sin dimensión de lote!), y `extractor.predict(...)` espera 4D `(N, 32, 32, 3)` — lanzaría un `ValueError` por dimensiones incompatibles! El corte `0:1` mantiene la dimensión de lote igual a `1`.
2. **¿Qué pasa si quitamos la línea 7 (la normalización Min-Max de `kernel_aprendido`)?**
   Como muchos pesos son negativos (ej. `-0.3`), `plt.imshow` recortaría todos los negativos a `0.0` (negro) y mostraría cuadros casi completamente oscuros sin revelar el patrón del filtro.
3. **¿Qué pasa si cambiamos `cnn_keras_cifar.layers[0]` por `cnn_keras_cifar.layers[3]` (la segunda `Conv2D`) en `extractor`?**
   `mapas` tendría forma `(16, 16, 64)` (más pequeño espacialmente tras el primer pooling y más abstracto: ya no resalta bordes simples sino combinaciones de contornos y partes del objeto).

---

## Celda de código #35 — Experimento comparativo de arquitecturas (DNN vs CNN sin Dropout vs CNN propuesta) (Celda 68 del notebook)

**¿Qué hace esta celda en cristiano?**
Hace un estudio controlado (*ablation study*) en CIFAR-10 con Keras usando exactamente los mismos datos, 15 épocas y semilla `42` para comparar 3 arquitecturas:
1. **DNN densa** (estilo Práctica 3: `Flatten → Dense(256) → Dropout(0.3) → Dense(128) → Dropout(0.3) → Dense(10)`, **820 874 parámetros**) — demuestra cuánto aporta la convolución.
2. **CNN sin Dropout** (`crear_cnn_keras(0.0, 0.0)`, **356 810 parámetros**) — demuestra cuánto aporta el [[dropout]].
3. **CNN propuesta con Dropout** (reutiliza `cnn_keras_cifar` ya entrenada para ahorrar tiempo) — demuestra el equilibrio óptimo.
Guarda la tabla comparativa en `salidas/comparacion_arquitecturas.csv`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def crear_dnn_keras():` | Define una [[mlp\|red densa (DNN/MLP)]] idéntica a la de la Práctica 3, adaptada a la entrada RGB `32×32×3`. |
| 2 | `    modelo = keras.Sequential([` | Inicia el modelo secuencial denso. |
| 3 | `        keras.Input(shape=(32, 32, 3)),` | Recibe las mismas imágenes `32×32×3`. |
| 4 | `        layers.Flatten(),` | **Aplana desde el inicio** a un vector de `3 072` números, destruyendo toda la geometría 2D de vecinos! |
| 5 | `        layers.Dense(256, activation="relu"),` | Primera capa oculta densa: `(3072 + 1) × 256 = 786 688` parámetros en una sola capa (más del doble de toda nuestra CNN!). |
| 6 | `        layers.Dropout(0.3),` | Dropout del 30 % para regularizar la DNN. |
| 7 | `        layers.Dense(128, activation="relu"),` | Segunda capa oculta densa: `(256 + 1) × 128 = 32 896` parámetros. |
| 8 | `        layers.Dropout(0.3),` | Dropout del 30 %. |
| 9 | `        layers.Dense(NUMERO_CLASES, activation="softmax"),` | Capa de salida de 10 probabilidades (`(128 + 1) × 10 = 1 290` parámetros; total = `820 874`). |
| 10 | `    ])` | Cierra las capas de la DNN. |
| 11 | `    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE),` | Compila con el mismo Adam (`0.001`) para que la comparación sea 100 % justa. |
| 12 | `                   loss="categorical_crossentropy", metrics=["accuracy"])` | Misma pérdida y métrica que las CNNs. |
| 13 | `    return modelo` | Devuelve la DNN compilada. |
| 16 | `arquitecturas = ["DNN densa (Práctica 3)", "CNN sin Dropout", "CNN propuesta (Dropout)"]` | Lista ordenada de los 3 competidores del experimento. |
| 17 | `historiales_arquitecturas = {}` | Diccionario que guardará el historial de cada competidor para graficarlos en la Celda #36. |
| 18 | `filas = []` | Lista para construir la tabla comparativa final. |
| 19 | `for nombre in arquitecturas:` | Recorre las 3 arquitecturas una por una. |
| 20 | `    keras.utils.set_random_seed(SEMILLA)` | Fija la semilla a `42` antes de crear/entrenar cada arquitectura para eliminar sesgo de inicialización. |
| 21 | `    if nombre == "DNN densa (Práctica 3)":` | Caso 1: DNN densa. |
| 22 | `        modelo = crear_dnn_keras()` | Crea la DNN de `820 874` parámetros. |
| 23 | `    elif nombre == "CNN sin Dropout":` | Caso 2: CNN sin regularización. |
| 24 | `        modelo = crear_cnn_keras(0.0, 0.0)` | Crea exactamente la misma CNN pero con `dropout_conv=0.0` y `dropout_densa=0.0` (desactiva los 4 Dropouts). |
| 25 | `    else:` | Caso 3: CNN propuesta. |
| 26 | `        modelo = cnn_keras_cifar                       # ya entrenado en 3.3` | Reutiliza la red ya entrenada en la Celda #20 para no perder otros 3 minutos re-entrenando lo mismo. |
| 28 | `    inicio = time.time()` | Arranca el cronómetro. |
| 29 | `    if nombre == "CNN propuesta (Dropout)":` | Si es la CNN ya entrenada... |
| 30 | `        historial = historial_keras_cifar` | ...recupera directamente su historial guardado. |
| 31 | `        tiempo = tiempo_keras_cifar` | ...y su tiempo medido en la Celda #20. |
| 32 | `    else:` | Para la DNN y la CNN sin Dropout (que aún no se habían entrenado)... |
| 33 | `        historial = modelo.fit(datos_cifar["X_train"], datos_cifar["y_train_one_hot"],` | ...entrena sobre el mismo `X_train` de CIFAR-10... |
| 34 | `                               validation_data=(datos_cifar["X_val"], datos_cifar["y_val_one_hot"]),` | ...con la misma validación... |
| 35 | `                               epochs=EPOCAS, batch_size=TAMANO_LOTE, verbose=0).history` | ...15 épocas, lotes de 128, en silencio (`verbose=0`) y extrae `.history`. |
| 36 | `        tiempo = time.time() - inicio` | Guarda los segundos que tardó. |
| 37 | `    historiales_arquitecturas[nombre] = historial` | Almacena el historial para las curvas de la Celda #36. |
| 39 | `    exactitud_train = modelo.evaluate(datos_cifar["X_train"], datos_cifar["y_train_one_hot"],` | Evalúa el modelo final sobre entrenamiento **con Dropout apagado** para medir la brecha real de forma justa. |
| 40 | `                                      batch_size=1000, verbose=0)[1]` | Extrae `[1]` (`accuracy`). |
| 41 | `    filas.append({` | Registra todas las métricas de comparación de esta arquitectura. |
| 42 | `        "arquitectura": nombre,` | Nombre del modelo. |
| 43 | `        "parámetros": modelo.count_params(),` | Cantidad total de pesos entrenables (`820 874` vs `356 810`). |
| 44 | `        "tiempo (s)": round(tiempo, 1),` | Duración del entrenamiento en segundos. |
| 45 | `        "accuracy train": round(exactitud_train, 4),` | Exactitud en entrenamiento sin Dropout (`0.437` DNN, `0.874` CNN sin Dropout, `0.801` CNN propuesta). |
| 46 | `        "accuracy val (final)": round(historial["val_accuracy"][-1], 4),` | Exactitud en validación época 15 (`0.415` DNN, `0.718` CNN sin Dropout, `0.742` CNN propuesta). |
| 47 | `        "brecha": round(exactitud_train - historial["val_accuracy"][-1], 4),` | Sobreajuste real: `0.022` (DNN subajusta), **`0.156`** (CNN sin Dropout sobreajusta fuerte!), `0.059` (CNN propuesta equilibrada). |
| 48 | `        "val_loss mínima": round(min(historial["val_loss"]), 4),` | Menor pérdida en validación alcanzada (`1.687`, `0.794`, `0.715`). |
| 49 | `        "época de val_loss mínima": int(np.argmin(historial["val_loss"])) + 1,` | En qué época se logró el mejor punto (en CNN sin Dropout ya empeoraba desde la **época 7**!). |
| 50 | `        "val_loss final": round(historial["val_loss"][-1], 4),` | Pérdida en la época 15: en CNN sin Dropout se disparó de `0.794` a **`1.021`**! |
| 51 | `    })` | Cierra la fila. |
| 52 | `    print("Listo:", nombre)` | Mensaje de progreso mientras corre la celda. |
| 54 | `tabla_arquitecturas = pd.DataFrame(filas)` | Crea la tabla comparativa final. |
| 55 | `tabla_arquitecturas.to_csv("salidas/comparacion_arquitecturas.csv", index=False)` | Guarda la tabla en `salidas/` para el reporte/defensa. |
| 56 | `tabla_arquitecturas` | Muestra la tabla resumen en el notebook. |

### Conceptos y generalidades
- **Lección oro del estudio de ablación:**
  - **DNN densa (`820 874` params):** 41.5 % en validación → [[subajuste]] estructural (aunque tiene **2.3× más parámetros** que la CNN, al aplanar la imagen no logra generalizar objetos que cambian de posición/fondo).
  - **CNN sin Dropout (`356 810` params):** 87.4 % en train vs 71.8 % en val (brecha **15.6 puntos**, `val_loss` rebota de `0.794` en época 7 a `1.021` en época 15) → claro [[sobreajuste]].
  - **CNN con Dropout (`356 810` params):** 80.1 % en train vs **74.2 %** en val (brecha baja a 5.9 puntos, `val_loss` mínima `0.715`) → demuestra con números exactos por qué usamos CNN + Dropout.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué aquí comparamos usando `val_accuracy` y NO `X_prueba`?**
   ¡Regla sagrada de ML! Las decisiones de diseño y comparación de arquitecturas (elegir DNN vs CNN, con o sin Dropout) se toman sobre **validación**; tocar `X_prueba` para elegir modelos provocaría [[fuga-de-informacion]] hacia el conjunto de test.
2. **¿Qué pasa si a la CNN sin Dropout le hubiéramos añadido [[early-stopping]] con `patience=3` y `restore_best_weights=True`?**
   Se habría detenido alrededor de la época 10 restaurando los pesos de la **época 7** (`val_loss = 0.794`), evitando que la pérdida se disparara a `1.021`; aun así seguiría siendo peor que la CNN con Dropout (`val_loss = 0.715`).
3. **¿Qué pasa si además del Dropout añadimos [[aumento-de-datos]] (`RandomFlip`, `RandomTranslation`) a la CNN propuesta?**
   Reduciría aún más la brecha de 5.9 puntos y permitiría entrenar más épocas (30–50) empujando CIFAR-10 por encima del 80–85 % (especialmente porque un avión o perro volteado horizontalmente sigue siendo el mismo objeto — ¡ojo: en SVHN **no** haríamos volteo horizontal porque un `2` o `5` volteado ya no es un dígito válido!).

---

## Celda de código #36 — Gráfica comparativa de las tres arquitecturas (Celda 69 del notebook)

**¿Qué hace esta celda en cristiano?**
Superpone en dos gráficas lado a lado las curvas de las 3 arquitecturas (gris = DNN densa, rojo = CNN sin Dropout, azul = CNN propuesta): a la izquierda la pérdida de validación (línea continua) junto a la de entrenamiento (discontinua), y a la derecha la exactitud de validación, haciendo visualmente innegable el subajuste de la DNN y la "curva en U" de sobreajuste de la CNN sin Dropout.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `colores = ["#7f7f7f", "#c0392b", "#2a78d6"]` | Paleta semántica: gris para el baseline (DNN), rojo alerta para el modelo sobreajustado (CNN sin Dropout) y azul para el ganador (CNN propuesta). |
| 3 | `figura, ejes = plt.subplots(1, 2, figsize=(14, 5))` | Crea 2 subgráficas lado a lado de `14×5` pulgadas. |
| 4 | `posicion = 0` | Índice para elegir el color correspondiente de cada arquitectura (`0, 1, 2`). |
| 5 | `for nombre in historiales_arquitecturas:` | Recorre las 3 arquitecturas en el orden en que se insertaron en el diccionario. |
| 6 | `    historial = historiales_arquitecturas[nombre]` | Recupera el historial de 15 épocas de la arquitectura actual. |
| 7 | `    epocas = range(1, len(historial["val_loss"]) + 1)` | Crea el eje X `1..15`. |
| 8 | `    ejes[0].plot(epocas, historial["val_loss"], color=colores[posicion], label=nombre)` | Dibuja la pérdida de **validación** con línea continua y etiqueta en la leyenda. |
| 9 | `    ejes[0].plot(epocas, historial["loss"], color=colores[posicion], linestyle="--", alpha=0.5)` | Dibuja la pérdida de **entrenamiento** del mismo color pero en línea discontinua (`"--"`) y semitransparente (`alpha=0.5`) para apreciar la separación (*gap*) sin saturar la leyenda. |
| 10 | `    ejes[1].plot(epocas, historial["val_accuracy"], color=colores[posicion], label=nombre)` | Dibuja la exactitud de validación de esta arquitectura en la gráfica derecha. |
| 11 | `    posicion = posicion + 1` | Pasa al siguiente color (`0 → 1 → 2`). |
| 13 | `ejes[0].set_title("Pérdida por arquitectura (continua = validación, discontinua = entrenamiento)")` | Explica claramente en el título qué representa cada estilo de línea. |
| 14 | `ejes[0].set_xlabel("Época")` | Etiqueta X izquierda. |
| 15 | `ejes[0].set_ylabel("Entropía cruzada")` | Etiqueta Y izquierda. |
| 16 | `ejes[0].legend(fontsize=8)` | Muestra la leyenda de las 3 arquitecturas. |
| 17 | `ejes[1].set_title("Exactitud de validación por arquitectura")` | Título de la gráfica derecha. |
| 18 | `ejes[1].set_xlabel("Época")` | Etiqueta X derecha. |
| 19 | `ejes[1].set_ylabel("val_accuracy")` | Etiqueta Y derecha. |
| 20 | `ejes[1].legend(fontsize=8)` | Leyenda derecha. |
| 21 | `plt.tight_layout()` | Ajusta márgenes. |
| 22 | `plt.show()` | Renderiza la comparativa visual. |

### Conceptos y generalidades
- **Firma visual del [[sobreajuste]] y [[subajuste]]:**
  - **Gris (DNN):** tanto train como val se quedan altísimas en pérdida (~1.7) y planas en ~0.41 de accuracy → **subajuste**.
  - **Rojo (CNN sin Dropout):** la línea discontinua (train) cae en picada hacia ~0.35 mientras la continua (val) rebota hacia arriba formando una "U" desde la época 7 → **sobreajuste clásico**.
  - **Azul (CNN con Dropout):** `val_loss` desciende suave y constantemente por debajo de las demás hasta la época 15.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué no pusimos `label=...` también en la línea 9 (`ejes[0].plot(..., linestyle="--")`)?**
   Para no duplicar la leyenda con 6 entradas repetitivas; explicar el estilo de trazo en el título mantiene la gráfica mucho más limpia y fácil de leer.

---

## Celda de código #37 — Tabla final comparativa TensorFlow/Keras vs PyTorch (Celda 72 del notebook)

**¿Qué hace esta celda en cristiano?**
Construye la tabla final cara a cara entre **TensorFlow / Keras** y **PyTorch** para ambos datasets (CIFAR-10 y SVHN), comparando cantidad de parámetros (`356 810` idénticos), tiempo de entrenamiento en CPU, `accuracy` en validación, `accuracy` y `F1 macro` en prueba, y el **porcentaje de imágenes de prueba donde ambos frameworks predijeron exactamente la misma clase** (`82.1 %` en CIFAR-10 y `93.5 %` en SVHN).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `filas = []` | Lista vacía para acumular las 4 filas de la tabla comparativa (2 frameworks × 2 datasets). |
| 2 | `for dataset, historial_k, historial_p, tiempo_k, tiempo_p, pred_k, pred_p, y_real, modelo_k, modelo_p in [` | Inicia un bucle desempaquetando en cada vuelta todos los artefactos de Keras (`_k`) y PyTorch (`_p`) de un mismo dataset. |
| 3 | `    ("CIFAR-10", historial_keras_cifar, historial_pytorch_cifar, tiempo_keras_cifar, tiempo_pytorch_cifar,` | Primera mitad de la tupla de CIFAR-10 (nombre, historiales y tiempos). |
| 4 | `     prediccion_keras_cifar, prediccion_pytorch_cifar, datos_cifar["y_prueba"], cnn_keras_cifar, cnn_pytorch_cifar),` | Segunda mitad de la tupla de CIFAR-10 (predicciones, etiquetas reales y modelos). |
| 5 | `    ("SVHN", historial_keras_svhn, historial_pytorch_svhn, tiempo_keras_svhn, tiempo_pytorch_svhn,` | Primera mitad de la tupla de SVHN. |
| 6 | `     prediccion_keras_svhn, prediccion_pytorch_svhn, datos_svhn["y_prueba"], cnn_keras_svhn, cnn_pytorch_svhn),` | Segunda mitad de la tupla de SVHN. |
| 7 | `]:` | Cierra la lista de tuplas y comienza el cuerpo del bucle. |
| 8 | `    coincidencia = round((pred_k == pred_p).mean() * 100, 2)` | Compara predicción a predicción ambos frameworks (`True=1`, `False=0`), saca el promedio (proporción de acuerdo) y lo convierte a porcentaje con 2 decimales (`82.1 %` y `93.5 %`). |
| 9 | `    filas.append({"dataset": dataset, "framework": "TensorFlow / Keras",` | Empieza a añadir la fila de Keras para este dataset. |
| 10 | `                  "parámetros": modelo_k.count_params(), "tiempo (s)": round(tiempo_k, 1),` | Registra sus `356 810` parámetros y el tiempo en CPU (`185 s` / `328 s`). |
| 11 | `                  "accuracy val": round(historial_k["val_accuracy"][-1], 4),` | Registra la accuracy de validación en la época 15. |
| 12 | `                  "accuracy prueba": round(accuracy_score(y_real, pred_k), 4),` | Registra la accuracy oficial en prueba (`0.747` / `0.918`). |
| 13 | `                  "F1 macro prueba": round(f1_score(y_real, pred_k, average="macro"), 4),` | Registra el F1 macro oficial en prueba (`0.748` / `0.910`). |
| 14 | `                  "% predicciones iguales": coincidencia})` | Registra el acuerdo Keras↔PyTorch en prueba y cierra la fila de Keras. |
| 15 | `    filas.append({"dataset": dataset, "framework": "PyTorch",` | Empieza a añadir la fila gemela de PyTorch. |
| 16 | `                  "parámetros": contar_parametros(modelo_p), "tiempo (s)": round(tiempo_p, 1),` | Registra sus `356 810` parámetros y el tiempo en CPU (`582 s` / `892 s`). |
| 17 | `                  "accuracy val": round(historial_p["val_accuracy"][-1], 4),` | Accuracy de validación final en PyTorch. |
| 18 | `                  "accuracy prueba": round(accuracy_score(y_real, pred_p), 4),` | Accuracy oficial en prueba (`0.740` / `0.907`). |
| 19 | `                  "F1 macro prueba": round(f1_score(y_real, pred_p, average="macro"), 4),` | F1 macro oficial en prueba (`0.741` / `0.897`). |
| 20 | `                  "% predicciones iguales": coincidencia})` | Mismo porcentaje de coincidencia y cierra la fila de PyTorch. |
| 21 | `tabla_frameworks = pd.DataFrame(filas)` | Construye la tabla final con las 4 filas. |
| 22 | `tabla_frameworks` | Despliega la tabla comparativa final en el notebook. |

### Conceptos y generalidades
- **¿Por qué Keras y PyTorch NO coinciden al 100 % ni dan exactamente la misma accuracy si tienen los mismos 356 810 parámetros y `SEMILLA = 42`?**
  1. **Inicialización por defecto distinta:** Keras inicializa `Conv2D`/`Dense` con **Glorot/Xavier uniforme** (sesgos en 0), mientras PyTorch inicializa `Conv2d`/`Linear` con **Kaiming/He uniforme** (sesgos uniformes pequeños).
  2. **Generadores aleatorios y barajado distintos:** la semilla `42` genera secuencias de números aleatorios distintas en TensorFlow vs PyTorch, así que tanto el orden de los mini-lotes como las máscaras de Dropout difieren en cada paso.
  3. **Mismo desempeño global (~0.7–1.1 puntos de diferencia):** demuestra que los resultados provienen de la arquitectura y los datos, no de una peculiaridad de un framework.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Cómo podríamos hacer que Keras y PyTorch dieran resultados *casi idénticos*?**
   Igualando explícitamente la inicialización (ej. `kaiming_uniform_` en ambos o copiando los mismos pesos iniciales de un framework al otro), quitando el Dropout y fijando el mismo orden exacto de lotes. Aun así, en CPU con oneDNN quedarían pequeñas diferencias de redondeo en `float32`.

---

## Cheat-sheet de defensa oral ("¿Qué pasaría si...?")

### Tabla resumen rápida de cambios y consecuencias

| Cambio hipotético que propone el profesor | Qué ocurre exactamente |
|---|---|
| Olvidar `.transpose(0, 2, 3, 1)` en SVHN o `.transpose(0, 3, 1, 2)` en PyTorch | Crash inmediato por orden de ejes incompatible (NHWC vs NCHW). |
| Usar `.reshape` en lugar de `.transpose` para cambiar NHWC ↔ NCHW | **Error silencioso mortal**: destruye la imagen mezclando píxeles de distintos canales; la red no aprende nada. |
| Cambiar `padding="same"` / `padding=1` por `"valid"` / `padding=0` | El mapa baja `32→30→15→13→6→4→2` (tras Flatten: `512` en vez de `2048`). En Keras se adapta solo pero pierde información de bordes; en PyTorch **explota** `nn.Linear(128*4*4, 128)` con `RuntimeError`. |
| Cambiar `kernel_size=3` por `5` o por `1` | `5×5`: ~2.8× más parámetros y cómputo por convolución. `1×1`: no mira vecinos espaciales, solo mezcla canales del mismo píxel (incapaz de detectar bordes). |
| Cambiar `stride=1` por `stride=2` en `Conv2D` | La propia convolución divide alto y ancho a la mitad; combinada con `MaxPool2d(2)`, la imagen `32×32` se colapsaría a `1×1` ya en el bloque 3 (y explotaría `Linear` en PyTorch). |
| Quitar `MaxPooling2D` / `MaxPool2d` | El mapa queda `32×32×128 = 131 072` al aplanar → `Dense(128)` explota a **16.8 millones de parámetros**, lentísimo y sobreajuste brutal. |
| Cambiar `MaxPooling2D` por `AveragePooling2D` | Suaviza/diluye activaciones fuertes de bordes (`[10,0,0,0] → 2.5` en vez de `10`); suele rendir algo peor en bloques tempranos de clasificación de objetos/bordes. |
| Quitar `ReLU` de las capas ocultas | La red completa colapsa a una transformación **lineal** (incapaz de aprender fronteras o formas complejas). |
| Quitar `Dropout` (`0.0, 0.0`) | Sobreajuste severo comprobado en la práctica: en CIFAR-10 la brecha sube de `5.9` a **`15.6` puntos** y `val_loss` rebota desde época 7 (`0.794 → 1.021`). |
| Poner `softmax` al final de `RedCNN.forward` en PyTorch | **Doble softmax** dentro de `nn.CrossEntropyLoss()`: gradientes aplastados, convergencia pésima. |
| Olvidar `optimizador.zero_grad()` en PyTorch | Los gradientes se acumulan infinitamente lote tras lote y el entrenamiento diverge/oscila. |
| Olvidar `modelo.eval()` en PyTorch al evaluar | Dropout queda encendido en validación/test: métricas artificialmente bajas y predicciones no deterministas. |
| Olvidar `with torch.no_grad():` en PyTorch al evaluar | Mismos números, pero desperdicia gigabytes de RAM guardando activaciones para un `backward()` que nunca ocurre. |
| Evaluar SVHN solo con `accuracy` | Enmascara errores en clases minoritarias (`9`, `0`) porque el dígito `1` pesa casi 3× más; siempre mirar **F1 macro**. |
| Usar `DNN densa` (MLP) en lugar de CNN | Más del doble de parámetros (`820 874` vs `356 810`) y **33 puntos menos** en CIFAR-10 (`41.5 %` vs `74.2 %`) por destruir la estructura 2D al aplanar. |

---

### 15 preguntas aleatorias de defensa oral (con respuesta corta lista para decir)

1. **Profesor:** *"¿Por qué elegiste CIFAR-10 y SVHN y descartaste ImageNet, COCO o Oxford Flowers?"*
   **Respuesta:** Porque entrenamos desde cero en CPU: ImageNet y COCO pesan cientos de GB (y COCO es detección/segmentación, no clasificación simple), y Caltech/Flowers/Cars tienen imágenes grandes con muy pocas fotos por clase (pensadas para *transfer learning*). CIFAR-10 y SVHN comparten formato `32×32×3` con 10 clases, caben en CPU y contrastan un problema balanceado de objetos frente a uno desbalanceado de dígitos reales.

2. **Profesor:** *"En la Celda #2 hiciste `svhn.data.transpose(0, 2, 3, 1)` y luego en la Celda #17 hiciste `X_train.transpose(0, 3, 1, 2)`. ¿Por qué idas y vueltas?"*
   **Respuesta:** `SVHN` viene en formato PyTorch NCHW `(N, 3, 32, 32)` mientras `CIFAR-10`, Matplotlib y Keras usan NHWC `(N, 32, 32, 3)`. Primero unifiqué ambos a NHWC para compartir todo el código de EDA, visualización y Keras, y al final creé la copia `_nchw` solo para alimentar a PyTorch.

3. **Profesor:** *"¿Para qué sirve `np.ascontiguousarray(...)` después de `.transpose(...)`?"*
   **Respuesta:** `.transpose()` solo cambia los índices de salto (*strides*) sin mover los bytes en RAM. `ascontiguousarray` reordena físicamente los datos en memoria contigua para evitar errores y hacer más rápidas las operaciones en NumPy y PyTorch.

4. **Profesor:** *"¿Por qué en tu tabla de parámetros `Conv1` tiene exactamente 896 parámetros y no 32×9 = 288?"*
   **Respuesta:** Porque la entrada tiene **3 canales RGB**: cada uno de los 32 filtros mide `3×3×3 = 27` pesos más `1` sesgo = `28` parámetros por filtro, y `28 × 32 = 896`.

5. **Profesor:** *"¿Por qué el 73 % de los parámetros de toda tu CNN están en una sola capa (`Dense(128)`)?"*
   **Respuesta:** Porque las convoluciones comparten el mismo filtro `3×3` en toda la imagen (poquísimos pesos), mientras que tras `Flatten()` el cubo `4×4×128` se vuelve un vector de `2 048` valores conectado todos contra todos con `128` neuronas: `(2048 + 1) × 128 = 262 272` parámetros de los `356 810` totales.

6. **Profesor:** *"¿Qué diferencia hay entre convolución matemática y lo que hacen TensorFlow, PyTorch y tu función manual?"*
   **Respuesta:** La convolución matemática voltea el kernel 180° antes de deslizarlo; en Deep Learning se calcula en realidad **correlación cruzada** (sin voltearlo). Como los pesos se aprenden por gradiente, da igual: la red simplemente aprende el filtro ya orientado.

7. **Profesor:** *"Si en `RedCNN` cambio `padding=1` por `padding=0`, ¿el código corre o se rompe?"*
   **Respuesta:** Se rompe con `RuntimeError` en `self.densa`: sin padding el tamaño espacial cae `32→30→15→13→6→4→2`, así que tras `Flatten` llegan `128×2×2 = 512` valores pero `nn.Linear(128 * 4 * 4, 128)` espera `2 048`.

8. **Profesor:** *"¿Por qué reutilizas el mismo `self.pool` y `self.relu` tres veces en `RedCNN`, pero creas `conv1`, `conv2` y `conv3` por separado?"*
   **Respuesta:** Porque `MaxPool2d` y `ReLU` no tienen pesos aprendibles (son funciones sin estado), mientras que cada capa `Conv2d` tiene sus propios filtros entrenables y distinto número de canales (`3→32`, `32→64`, `64→128`).

9. **Profesor:** *"¿Por qué en tus gráficas de curvas la `val_accuracy` aparece por encima de la `accuracy` de entrenamiento? ¿No está mal eso?"*
   **Respuesta:** No es un error: la `accuracy` de entrenamiento durante la época se mide con el **Dropout encendido** (25 % y 50 % apagados) y promediada mientras los pesos aún cambian; la validación se mide al final con el **Dropout apagado**. Cuando reevaluamos entrenamiento sin Dropout en la Celda #28, entrenamiento sí supera a validación (80 % vs 74 % en CIFAR-10).

10. **Profesor:** *"¿Por qué usaste `to_categorical` (one-hot) en Keras y etiquetas enteras `.long()` en PyTorch?"*
    **Respuesta:** Porque en Keras configuramos `loss="categorical_crossentropy"`, que espera vectores one-hot de tamaño 10 (si quisiéramos enteros usaríamos `sparse_categorical_crossentropy`). En PyTorch, `nn.CrossEntropyLoss()` siempre espera índices enteros `int64` (`.long()`) y además aplica `LogSoftmax` por dentro, por eso `RedCNN.forward` devuelve logits crudos.

11. **Profesor:** *"¿Qué pasa si borro `optimizador.zero_grad()` o `modelo.eval()` en el código de PyTorch?"*
    **Respuesta:** Sin `zero_grad()`, los gradientes se acumulan de un lote a otro y el entrenamiento se desestabiliza. Sin `modelo.eval()`, el Dropout queda activo durante validación y prueba, bajando las métricas y volviendo aleatorias las predicciones.

12. **Profesor:** *"¿Por qué en `predecir_pytorch` recorres las imágenes de 1 000 en 1 000 en vez de pasar todo `X_prueba_nchw` de golpe?"*
    **Respuesta:** Por memoria RAM: pasar las 26 032 imágenes de prueba de SVHN a la vez generaría varios gigabytes de mapas de características intermedios en `conv1` (`26032×32×32×32×4` bytes ≈ 3.4 GB solo la primera capa), arriesgando un *Out of Memory*.

13. **Profesor:** *"Si SVHN está desbalanceado casi 3 a 1, ¿cómo te aseguras de que tu evaluación sea justa?"*
    **Respuesta:** Hicimos tres cosas: (1) `stratify=etiquetas` al separar validación para mantener las proporciones exactas, (2) reportamos **F1 macro** (donde cada dígito vale 1/10 igual, sin que el `1` tape fallos del `9`), y (3) revisamos el `classification_report` y la matriz de confusión dígito por dígito.

14. **Profesor:** *"¿Cómo demostraste experimentalmente que valió la pena usar una CNN con Dropout en vez de la DNN de la Práctica 3?"*
    **Respuesta:** En la Celda #35 entrenamos las tres en CIFAR-10 con la misma semilla y 15 épocas: la DNN con **820 874** parámetros solo llegó a **41.5 %** (subajuste por aplanar la imagen); la CNN sin Dropout con **356 810** parámetros llegó a **71.8 %** pero con **15.6 puntos** de brecha y `val_loss` rebotando desde la época 7; y la CNN con Dropout logró **74.2 %** reduciendo la brecha a **5.9 puntos**.

15. **Profesor:** *"¿Por qué TensorFlow/Keras fue ~3 veces más rápido que PyTorch si es exactamente la misma red de 356 810 parámetros, y por qué solo coincidieron en el 82 % de predicciones en CIFAR-10?"*
    **Respuesta:** Keras fue más rápido porque dejamos activas las optimizaciones **oneDNN** de TensorFlow para convoluciones en CPU x86 (en GPU ambos empatan). Y no coinciden al 100 % porque cada framework usa distinta inicialización por defecto (Glorot en Keras vs Kaiming en PyTorch) y secuencias aleatorias distintas para barajar lotes y aplicar Dropout, aunque ambos alcanzan prácticamente la misma exactitud final (0.747 vs 0.740).
