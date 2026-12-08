---
titulo: Guía línea por línea del código — Práctica 3
tags: [practica, guia, codigo, defensa]
categoria: practica
practica: practica3
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, imagenes-como-datos, normalizacion-min-max, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, red-neuronal, mlp, funciones-de-activacion, dropout, regularizacion-l2, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, tensorflow-keras, pytorch, curvas-de-aprendizaje, early-stopping, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste, validacion-cruzada, cnn, histograma-y-boxplot, media, gradiente-desvaneciente, valores-faltantes]
---

# Guía línea por línea del código — Práctica 3: Fashion-MNIST (DNN en TensorFlow/Keras y PyTorch)

> Esta guía explica **absolutamente cada línea no vacía** de las 25 celdas de código de `practica3_fashion_mnist.ipynb`, pensada para defender el código en un examen oral donde el profesor señala cualquier línea al azar y pregunta *"¿qué hace esto?"* y *"¿qué pasaría si pusiéramos X en vez de Y?"*.
> Para la narrativa general, resultados completos y contexto teórico de la práctica, consulta la [[practica3/GUIA_DUMMIES|Guía general de la Práctica 3]].

---

## Mapa mental y generalidades (para dummies)

Antes de bajar línea por línea, grábate estas 7 ideas clave con analogías de la vida real. Si entiendes esto, el 90 % de las preguntas del profesor salen solas:

### 1. ¿Qué es una imagen 28×28 para una computadora?
Para ti es una foto borrosa de una camiseta. Para Python es una **hoja de Excel de 28 filas por 28 columnas llena de números enteros entre 0 y 255** (`uint8`, ver [[imagenes-como-datos]]):
- `0` = negro absoluto (el fondo vacío).
- `255` = blanco puro (la tela más brillante).
- `128` = gris medio.
Y al dividir todo entre `255.0` ([[normalizacion-min-max]]), esa hoja pasa a tener decimales suaves entre `0.0` y `1.0` (`float32`), que es el "idioma cómodo" de los gradientes de una [[red-neuronal]].

### 2. ¿Por qué aplanamos la matriz 28×28 a un vector de 784?
Una red densa o [[mlp|Perceptrón Multicapa (MLP / DNN)]] (capas `Dense` en Keras o `nn.Linear` en PyTorch) es como un **buzón con una fila recta de ranuras**: solo sabe recibir una lista 1D de números (un vector), NO un tablero 2D.
- Cortar la hoja de 28 filas y pegar una fila detrás de la otra da una tira larga de `28 × 28 = 784` números.
- **Coste oculto**: al aplanar perdemos la noción de "quién estaba arriba o abajo de quién" (la geometría 2D). Por eso una DNN llega a ~88.5 % en Fashion-MNIST, mientras que una [[cnn|CNN]] (Práctica 4) supera el 92 % sin destruir el 2D.

### 3. TensorFlow/Keras vs PyTorch: "cinta automática" vs "bucle manual"
Ambos entrenan **exactamente la misma matemática** (784 → 256 → 128 → 10, con 235 146 pesos), pero con filosofías distintas:
- **[[tensorflow-keras|TensorFlow / Keras]]** es como un **coche automático**: armas las capas en `Sequential`, eliges motor y reglas en `.compile()`, y presionas el botón `.fit()`. Keras se encarga en secreto de armar los lotes, barajar, activar/desactivar el Dropout, calcular gradientes y actualizar pesos.
- **[[pytorch|PyTorch]]** es un **coche de marchas manuales**: tú defines la clase (`nn.Module`), creas el `TensorDataset` y el `DataLoader`, y escribes a mano el bucle con los **5 pasos sagrados del entrenamiento**:
  1. `optimizador.zero_grad()` → **Limpia la pizarra** (borra gradientes del lote anterior; si no, PyTorch los acumula y se suman).
  2. `salidas = modelo(imagenes)` → **Forward pass** (pasa las imágenes hacia adelante y obtiene predicciones/logits).
  3. `perdida = funcion_perdida(salidas, etiquetas)` → **Mide el error** (compara lo predicho contra la verdad).
  4. `perdida.backward()` → **Retropropagación** (calcula cuánta culpa tiene cada uno de los 235 146 pesos usando [[descenso-del-gradiente]]).
  5. `optimizador.step()` → **Actualiza los pesos** ([[optimizador-adam|Adam]] mueve cada peso en la dirección que reduce el error).

### 4. Logits vs Probabilidades (`Softmax`) — ¡La trampa clásica!
- **Logits**: son las 10 puntuaciones brutas que escupe la última capa lineal (`nn.Linear(128, 10)`). Pueden ser negativas, enormes o no sumar 1 (ej: `[-1.2, 4.5, 0.3, ...]`).
- **Probabilidades (`Softmax`)**: aplica la función exponencial normalizada para convertir esos 10 números en porcentajes entre 0 y 1 que **suman exactamente 1.0** (ej: `[0.01, 0.85, 0.02, ...]`, ver [[funciones-de-activacion]]).
- **Diferencia vital entre frameworks en esta práctica**:
  - En **Keras**, la última capa lleva `activation="softmax"`, las etiquetas están en [[one-hot-encoding]] (`[0,0,1,0,...]`), y la pérdida es `"categorical_crossentropy"`.
  - En **PyTorch**, la última capa **NO lleva `Softmax`** (devuelve **logits**), las etiquetas son enteros simples (`0` a `9`, tipo `long`), y `nn.CrossEntropyLoss()` aplica `LogSoftmax + NLLLoss` **por dentro** (es numéricamente más estable). Si añadieras `Softmax` en `forward`, aplicarías doble softmax y arruinarías el aprendizaje.

### 5. `model.train()` vs `model.eval()` y `torch.no_grad()`
El [[dropout|Dropout]] es como entrenar a un equipo de fútbol tapándole los ojos al 30 % de los jugadores al azar en cada jugada para que nadie dependa de una sola estrella.
- **`modelo.train()`**: enciende el modo entrenamiento → el Dropout **apaga neuronas al azar** (30 %) y escala las restantes.
- **`modelo.eval()`**: enciende el modo evaluación/examen → el Dropout **se apaga** (juega el 100 % del equipo titular, determinista).
- **`with torch.no_grad():`**: le dice a PyTorch *"no guardes el historial de operaciones para calcular gradientes, solo quiero predecir"*. Ahorra muchísima RAM y hace la validación/prueba mucho más rápida. **Ojo**: `eval()` controla el comportamiento de capas (Dropout, BatchNorm); `no_grad()` controla el motor de derivadas (autograd). Se necesitan **ambos** al evaluar.

### 6. Semillas de reproducibilidad (`SEMILLA = 42`)
Inicializar pesos, barajar lotes y elegir qué neuronas apaga el Dropout depende de números pseudoaleatorios. Fijar una semilla es como decirle al crupier *"baraja el mazo siempre con la misma receta"*. Como Keras/NumPy/Python y PyTorch tienen generadores **separados**, hay que fijar ambos (`keras.utils.set_random_seed(42)` y `torch.manual_seed(42)`), además del `generator` del `DataLoader`.

### 7. `TensorDataset` y `DataLoader` (solo en PyTorch)
- **`TensorDataset(X, y)`**: es un **archivador** que empareja cada imagen `X[i]` con su etiqueta `y[i]` como tensores de PyTorch para que nunca se despeguen.
- **`DataLoader(dataset, batch_size=128, shuffle=True)`**: es el **mesero** que va al archivador, revuelve las carpetas (`shuffle=True`), agarra bandejas de 128 imágenes (`batch_size=128`) y te las sirve una bandeja a la vez en tu bucle `for` (ver [[epocas-y-lotes]]).

---

## Celda de código #1 — Imports, configuración del entorno y semillas (Celda 2 del notebook)

### ¿Qué hace esta celda en cristiano?
Importa todas las herramientas de la práctica (NumPy, Pandas, Matplotlib, TensorFlow/Keras, PyTorch y scikit-learn), configura TensorFlow antes de cargarlo para que no llene la pantalla de mensajes ni cambie resultados entre ejecuciones, crea la carpeta `salidas/`, define colores y la semilla `42` para reproducibilidad, e imprime las versiones instaladas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `import os` | Importa el módulo estándar de Python para hablar con el sistema operativo (variables de entorno, crear carpetas, listar archivos). |
| 2 | `import time` | Importa el módulo de reloj para medir cuántos segundos tarda entrenar Keras vs PyTorch. |
| 4 | `os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"` | Le dice al motor C++ de TensorFlow que solo muestre errores (`2` = ocultar mensajes `INFO` y `WARNING` menores). Debe ir **antes** de `import tensorflow`. |
| 5 | `os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"` | Apaga las optimizaciones de CPU `oneDNN` de Intel, que introducen pequeñas diferencias numéricas de redondeo entre ejecuciones; así garantizamos reproducibilidad exacta. |
| 7 | `import numpy as np` | Carga NumPy (álgebra y arreglos multidimensionales). Las imágenes 28×28 viven en arreglos de NumPy. |
| 8 | `import pandas as pd` | Carga Pandas para construir tablas bonitas (`DataFrame`) y guardar los historiales como archivos `.csv`. |
| 9 | `import matplotlib.pyplot as plt` | Carga Matplotlib para dibujar imágenes de ropa, histogramas, curvas de aprendizaje y matrices de confusión. |
| 11 | `import tensorflow as tf` | Importa el framework [[tensorflow-keras\|TensorFlow]] (en este instante lee las dos variables `os.environ` de arriba). |
| 12 | `from tensorflow import keras` | Extrae la API de alto nivel Keras (donde están `Sequential`, `Input`, `optimizers`, `utils`). |
| 13 | `from tensorflow.keras import layers` | Extrae el submódulo de capas (`Dense`, `Dropout`) para escribir `layers.Dense(...)` más corto. |
| 15 | `import torch` | Importa el framework [[pytorch\|PyTorch]] (tensores, autograd, guardado con `torch.save`, semillas). |
| 16 | `from torch import nn` | Extrae el módulo `nn` (*neural networks*), donde viven `nn.Module`, `nn.Linear`, `nn.ReLU`, `nn.Dropout` y `nn.CrossEntropyLoss`. |
| 17 | `from torch.utils.data import TensorDataset, DataLoader` | Importa el archivador (`TensorDataset`) y el repartidor de lotes (`DataLoader`) para alimentar la red de PyTorch por mini-lotes. |
| 18 | `from torchvision import datasets` | Importa el catálogo de datasets de visión de PyTorch; de aquí descargaremos Fashion-MNIST. |
| 20 | `from sklearn.model_selection import train_test_split` | Importa la función de scikit-learn para dividir los datos en entrenamiento y validación de forma estratificada ([[train-test-split]]). |
| 21 | `from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay` | Importa las herramientas de evaluación agnósticas al framework: exactitud, F1, reporte por clase y matriz de confusión ([[metricas-de-clasificacion]], [[matriz-de-confusion]]). |
| 23 | `os.makedirs("salidas", exist_ok=True)` | Crea la carpeta `salidas/` para guardar modelos y CSVs; `exist_ok=True` evita que dé error si la carpeta ya existe. |
| 25 | `COLOR_AZUL = "#2a78d6"` | Constante con el código hexadecimal azul para mantener estética uniforme (entrenamiento / barras principales) en todas las gráficas. |
| 26 | `COLOR_NARANJA = "#eb6834"` | Constante con el código hexadecimal naranja para contrastar (validación / prueba) en todas las gráficas. |
| 27 | `SEMILLA = 42` | Define la semilla numérica fija (`42` es una convención famosa en ciencia de datos) para que todo lo aleatorio sea repetible. |
| 29 | `keras.utils.set_random_seed(SEMILLA)` | Fija a la vez las semillas de Python (`random`), NumPy (`np.random`) y TensorFlow (`tf.random`) en una sola llamada. |
| 30 | `torch.manual_seed(SEMILLA)` | Fija el generador de números aleatorios de PyTorch en CPU (Keras no controla a PyTorch, por eso se fija aparte). |
| 32 | `print("TensorFlow:", tf.__version__, "\| Keras:", keras.__version__, "\| PyTorch:", torch.__version__)` | Muestra en pantalla las versiones exactas de las tres librerías para documentar el entorno del experimento. |

### Conceptos y generalidades
- **Orden de las variables de entorno**: el núcleo C++ de TensorFlow lee `TF_CPP_MIN_LOG_LEVEL` y `TF_ENABLE_ONEDNN_OPTS` **solo al importarse**. Ponerlas después de `import tensorflow` no hace nada.
- **Reproducibilidad multiframework**: usar dos librerías ([[tensorflow-keras]] y [[pytorch]]) significa dos generadores aleatorios independientes. Incluso con la misma semilla `42`, cada librería inicializa pesos con algoritmos distintos y por eso sus resultados finales difieren ligeramente (~0.2–0.3 %).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si movemos las líneas 4 y 5 (`os.environ[...]`) DESPUÉS de `import tensorflow as tf`?**
   No surtirían efecto: TensorFlow ya se habría inicializado con su nivel de log por defecto (imprimiendo decenas de warnings `INFO` en rojo) y con `oneDNN` activado.
2. **¿Qué pasa si quitamos `exist_ok=True` en `os.makedirs("salidas")`?**
   La primera vez funcionaría bien, pero la segunda vez que ejecutes el notebook lanzaría un `FileExistsError` porque la carpeta `salidas` ya existe.
3. **¿Qué pasa si borramos `keras.utils.set_random_seed(SEMILLA)` y `torch.manual_seed(SEMILLA)`?**
   El código seguiría funcionando, pero cada vez que lo corras obtendrías pesos iniciales, orden de lotes y apagados de Dropout distintos: la exactitud cambiaría unas décimas en cada corrida y tus tablas del informe ya no coincidirían con el notebook.
4. **¿Qué pasa si cambiamos `SEMILLA = 42` por `SEMILLA = 7`?**
   Nada malo: el `42` no tiene magia matemática. Cambian los pesos iniciales y el reparto `train/val`, pero las métricas globales se mantendrán alrededor del ~88.5 %.

---

## Celda de código #2 — Descarga y carga de Fashion-MNIST (Celda 4 del notebook)

### ¿Qué hace esta celda en cristiano?
Descarga el dataset **Fashion-MNIST** (60 000 imágenes de entrenamiento y 10 000 de prueba) en la carpeta `datos/`, extrae las imágenes y etiquetas como arreglos de NumPy para que sirvan tanto en Keras como en PyTorch, y crea una lista en español que traduce los números `0..9` a nombres de prendas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `datos_entrenamiento = datasets.FashionMNIST(root="datos", train=True, download=True)` | Descarga (si no existe ya en `datos/`) y carga las **60 000** imágenes del split oficial de entrenamiento (`train=True`). |
| 2 | `datos_prueba = datasets.FashionMNIST(root="datos", train=False, download=True)` | Descarga y carga las **10 000** imágenes del split oficial de prueba (`train=False`), que guardaremos intactas hasta el final. |
| 4 | `imagenes_entrenamiento = datos_entrenamiento.data.numpy()` | Extrae el tensor crudo de píxeles de entrenamiento (`.data`, en rango 0–255) y lo convierte a un arreglo de NumPy `(60000, 28, 28)`. |
| 5 | `etiquetas_entrenamiento = datos_entrenamiento.targets.numpy()` | Extrae las 60 000 etiquetas numéricas (0 a 9) de entrenamiento como un vector de NumPy. |
| 6 | `imagenes_prueba = datos_prueba.data.numpy()` | Extrae las 10 000 imágenes de prueba como arreglo de NumPy `(10000, 28, 28)`. |
| 7 | `etiquetas_prueba = datos_prueba.targets.numpy()` | Extrae las 10 000 etiquetas numéricas de prueba como vector de NumPy. |
| 9 | `nombres_clases = ["Camiseta", "Pantalón", "Suéter", "Vestido", "Abrigo",` | Inicia la lista de nombres en español en el orden oficial exacto de Fashion-MNIST (índices 0 al 4). |
| 10 | `"Sandalia", "Camisa", "Zapatilla", "Bolso", "Botín"]` | Completa la lista con los índices 5 al 9 (`nombres_clases[0]` es `"Camiseta"`, `nombres_clases[9]` es `"Botín"`). |

### Conceptos y generalidades
- **[[aprendizaje-supervisado]] y [[clasificacion]] multiclase**: cada entrada (`imagenes_*`, [[caracteristicas-y-etiqueta|X]]) viene emparejada con su respuesta correcta (`etiquetas_*`, y) entre 10 clases posibles.
- **¿Por qué convertir a `.numpy()` si luego usaremos PyTorch?** Porque primero haremos EDA con NumPy/Matplotlib, luego dividiremos con `train_test_split` de scikit-learn y alimentaremos **exactamente los mismos datos** a Keras y a PyTorch para que la comparación sea 100 % justa.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `download=False` la primera vez que ejecutamos en una PC nueva?**
   Lanza un `RuntimeError: Dataset not found`, porque todavía no están los archivos en la carpeta `datos/`. Si ya se descargó antes, `download=True` simplemente detecta que existen y no vuelve a bajarlos.
2. **¿Qué pasa si desordenamos `nombres_clases` (por ejemplo, intercambiamos `"Camiseta"` y `"Pantalón"`)?**
   Las redes entrenarían exactamente igual (solo ven números `0` a `9`), pero **todas nuestras gráficas, reportes y matrices de confusión mentirían** llamando "Pantalón" a las fotos de camisetas.
3. **¿Qué pasa si olvidamos `.numpy()` y dejamos `datos_entrenamiento.data` como tensor de PyTorch?**
   Muchas operaciones de NumPy/scikit-learn podrían quejarse o comportarse distinto (por ejemplo, `keras` espera arrays NumPy o tensores TF, y `.tobytes()` en la Celda #9 no existe igual en tensores de PyTorch).

---

## Celda de código #3 — Inspección de dimensiones, tipos y rango de píxeles (Celda 6 del notebook)

### ¿Qué hace esta celda en cristiano?
Hace el primer "chequeo médico" del dataset: imprime cuántas imágenes hay, su forma (`28 × 28`), el tipo de dato (`uint8`), el valor mínimo y máximo de los píxeles (`0` y `255`) y qué clases únicas existen (`0` a `9`).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `print("Imágenes de entrenamiento:", imagenes_entrenamiento.shape, "\| tipo:", imagenes_entrenamiento.dtype)` | Muestra `(60000, 28, 28)` y `uint8` (enteros sin signo de 8 bits: ocupan poca RAM y solo guardan de 0 a 255). |
| 2 | `print("Etiquetas de entrenamiento:", etiquetas_entrenamiento.shape, "\| tipo:", etiquetas_entrenamiento.dtype)` | Muestra `(60000,)` y `int64`: un vector plano con un número entero por imagen. |
| 3 | `print("Imágenes de prueba       :", imagenes_prueba.shape)` | Confirma que el conjunto de prueba tiene forma `(10000, 28, 28)` (los espacios en el texto son solo para alinear los `:` en consola). |
| 4 | `print("Etiquetas de prueba      :", etiquetas_prueba.shape)` | Confirma que hay exactamente `10000` etiquetas para las 10 000 imágenes de prueba. |
| 5 | `print()` | Imprime una línea en blanco para separar visualmente los bloques de texto en la salida. |
| 6 | `print("Valor mínimo de píxel:", imagenes_entrenamiento.min(), "\| máximo:", imagenes_entrenamiento.max())` | Verifica el rango real de intensidades (`0` a `255`), lo que justifica dividir luego entre `255.0`. |
| 7 | `print("Clases distintas:", np.unique(etiquetas_entrenamiento))` | Lista los valores únicos de las etiquetas (`[0 1 2 3 4 5 6 7 8 9]`) para confirmar que son 10 clases y no hay etiquetas corruptas (como `-1` o `10`). |

### Conceptos y generalidades
- **[[imagenes-como-datos]]**: una imagen en escala de grises tiene 3 dimensiones en lote: `(N, alto, ancho)`. Si fuera a color (RGB, como en la Práctica 4), tendría 4 dimensiones: `(N, alto, ancho, 3)`.
- **[[valores-faltantes]]**: al ser `uint8`, matemáticamente **no existe el valor `NaN`** en enteros de 8 bits; todos los píxeles tienen un número válido entre 0 y 255.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué comprobar `.min()` y `.max()` si ya sabemos que Fashion-MNIST es 0–255?**
   Regla de oro en ciencia de datos: nunca asumas. Algunos loaders (como `ToTensor()` de `torchvision`) ya escalan automáticamente a `0..1`. Si dividieras entre `255` algo que ya estaba en `0..1`, aplastarías todos los píxeles a `0.0039` y la red casi no aprendería.
2. **¿Qué pasaría si `imagenes_entrenamiento.shape` tuviera una dimensión extra `(60000, 28, 28, 1)` o `(60000, 1, 28, 28)`?**
   Al aplanar con `reshape(-1, 28*28)` daría lo mismo, pero `plt.imshow()` de la Celda #4 fallaría con `(1, 28, 28)` porque Matplotlib espera `(28, 28)` para escala de grises.

---

## Celda de código #4 — Galería visual: 3 ejemplos de cada clase (Celda 8 del notebook)

### ¿Qué hace esta celda en cristiano?
Dibuja una cuadrícula de 3 filas × 10 columnas con 3 fotos reales de cada tipo de prenda para ver con nuestros propios ojos a qué se enfrenta la red neuronal.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `cantidad_por_clase = 3` | Define cuántas imágenes de ejemplo queremos ver por cada clase (será el número de filas de la cuadrícula). |
| 2 | `plt.figure(figsize=(12, 4.5))` | Crea el lienzo de la figura con 12 pulgadas de ancho por 4.5 de alto para que quepan las 10 columnas sin aplastarse. |
| 4 | `for clase in range(10):` | Recorre cada una de las 10 clases (columna por columna, del 0 al 9). |
| 5 | `posiciones_clase = np.where(etiquetas_entrenamiento == clase)[0]` | Busca los índices de TODAS las imágenes que pertenecen a esa `clase`. `[0]` extrae el arreglo 1D de índices de la tupla que devuelve `np.where`. |
| 6 | `for fila in range(cantidad_por_clase):` | Recorre las 3 filas (`0`, `1`, `2`) para tomar los primeros 3 ejemplos de esa prenda. |
| 7 | `indice = posiciones_clase[fila]` | Toma el índice concreto dentro del dataset del ejemplo número `fila` de esa clase. |
| 8 | `plt.subplot(cantidad_por_clase, 10, fila * 10 + clase + 1)` | Activa la casilla correspondiente en una rejilla de `3 × 10`. Matplotlib cuenta desde `1` izquierda-a-derecha y arriba-a-abajo, por eso `fila * 10 + clase + 1`. |
| 9 | `plt.imshow(imagenes_entrenamiento[indice], cmap="gray")` | Dibuja la matriz 28×28 como imagen en blanco y negro (`cmap="gray"`: 0 = negro, 255 = blanco). |
| 10 | `plt.axis("off")` | Oculta los ejes y números de píxeles (0..27) alrededor de cada fotito para que la galería se vea limpia. |
| 11 | `if fila == 0:` | Comprueba si estamos en la fila de arriba del todo. |
| 12 | `plt.title(str(clase) + " " + nombres_clases[clase], fontsize=9)` | Pone el encabezado (ej. `"0 Camiseta"`) solo encima de la primera fila para no repetir el título 3 veces. |
| 14 | `plt.suptitle("Tres ejemplos de cada clase (entrenamiento)")` | Añade un título general arriba de toda la cuadrícula. |
| 15 | `plt.tight_layout()` | Ajusta automáticamente los márgenes entre subgráficos para que los títulos no se encimen con las fotos. |
| 16 | `plt.show()` | Renderiza y muestra la figura terminada en el notebook. |

### Conceptos y generalidades
- **Inspección visual en visión por computador**: ver los datos crudos antes de modelar te revela de inmediato la dificultad real (ropa muy borrosa en 28×28, camisas casi indistinguibles de camisetas o abrigos).
- **Indexación de `plt.subplot(filas, cols, pos)`**: siempre empieza en `1` (no en `0` como Python). Por eso sumamos `+ 1` al final.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `cmap="gray"` en `plt.imshow(...)`?**
   Matplotlib usa su mapa de colores por defecto (`viridis`: fondo morado oscuro, tela verde y amarillo fosforescente). Los números no cambian, pero visualmente engaña haciéndote creer que la imagen es a color.
2. **¿Qué pasa si quitamos `[0]` en `np.where(etiquetas_entrenamiento == clase)[0]`?**
   `np.where` devuelve una tupla de 1 elemento `(array([...]),)`. Entonces `posiciones_clase[0]` sería el array entero y `posiciones_clase[1]` lanzaría `IndexError: tuple index out of range`.
3. **¿Qué pasa si olvidamos el `+ 1` en `fila * 10 + clase + 1`?**
   En `fila=0, clase=0` intentaría crear el `subplot(3, 10, 0)`, y Matplotlib lanzaría un `ValueError` porque los subplots empiezan en `1`.

---

## Celda de código #5 — Tabla de distribución de clases (Celda 10 del notebook)

### ¿Qué hace esta celda en cristiano?
Cuenta cuántas imágenes tiene cada una de las 10 prendas en entrenamiento y en prueba, calcula el porcentaje que representa cada una y lo muestra en una tabla ordenada para comprobar si el dataset está balanceado.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `conteo_entrenamiento = np.bincount(etiquetas_entrenamiento)` | Cuenta rapidísimo cuántas veces aparece cada entero `0, 1, ..., 9` en entrenamiento (devuelve un array de 10 números: todos `6000`). |
| 2 | `conteo_prueba = np.bincount(etiquetas_prueba)` | Igual para prueba (devuelve 10 números: todos `1000`). |
| 4 | `tabla_clases = pd.DataFrame({` | Crea una tabla de Pandas a partir de un diccionario donde cada clave es el nombre de una columna. |
| 5 | `"clase": nombres_clases,` | Primera columna: el nombre legible de las 10 prendas. |
| 6 | `"entrenamiento": conteo_entrenamiento,` | Segunda columna: cantidad de fotos por prenda en entrenamiento (`6000`). |
| 7 | `"prueba": conteo_prueba,` | Tercera columna: cantidad de fotos por prenda en prueba (`1000`). |
| 8 | `"% entrenamiento": (conteo_entrenamiento / len(etiquetas_entrenamiento) * 100).round(2),` | Cuarta columna: divide cada conteo entre `60000`, multiplica por 100 y redondea a 2 decimales (`10.0` % cada una). |
| 9 | `})` | Cierra el diccionario y la llamada a `pd.DataFrame`. |
| 10 | `tabla_clases` | Al ser la última expresión de la celda, Jupyter renderiza la tabla con formato HTML bonito. |

### Conceptos y generalidades
- **[[desbalance-de-clases]]**: comprobar si hay clases mayoritarias y minoritarias decide **qué métrica usar**. Aquí todas son 10 % exacto → no hay desbalance → `accuracy` es honesta y representativa (a diferencia del dataset desbalanceado de Pokémon en las Prácticas 1 y 2).
- **`np.bincount`**: solo funciona con enteros no negativos (`0, 1, 2, ...`), justo como nuestras etiquetas.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasaría si una clase tuviera el 90 % de las imágenes y las otras nueve se repartieran el 10 %?**
   Habría un fuerte [[desbalance-de-clases]]: un modelo tonto que siempre prediga la clase mayoritaria sacaría 90 % de accuracy sin aprender nada. Habría que priorizar F1 macro y posiblemente usar pesos de clase (`class_weight` / `weight` en `CrossEntropyLoss`).
2. **¿Qué pasaría si `etiquetas_entrenamiento` tuviera valores negativos o strings (ej. `"Camiseta"`) al llamar a `np.bincount`?**
   `np.bincount` lanzaría un error (`ValueError` o `TypeError`). En ese caso habría que usar `pd.Series(etiquetas).value_counts()` o `np.unique(..., return_counts=True)`.

---

## Celda de código #6 — Gráfico de barras de distribución de clases (Celda 11 del notebook)

### ¿Qué hace esta celda en cristiano?
Dibuja un gráfico de barras agrupadas comparando, para cada una de las 10 prendas, cuántas imágenes hay en entrenamiento (azul) y cuántas en prueba (naranja).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `posiciones = np.arange(10)` | Crea el arreglo `[0, 1, 2, ..., 9]` que servirá de coordenadas X centrales para las 10 prendas. |
| 3 | `plt.figure(figsize=(10, 4))` | Abre una figura ancha (10×4 pulgadas) para que quepan las 10 parejas de barras. |
| 4 | `plt.bar(posiciones - 0.2, conteo_entrenamiento, width=0.4, color=COLOR_AZUL, label="Entrenamiento")` | Dibuja las barras azules desplazadas `-0.2` a la izquierda con ancho `0.4` para dejar hueco a la barra de prueba al lado. |
| 5 | `plt.bar(posiciones + 0.2, conteo_prueba, width=0.4, color=COLOR_NARANJA, label="Prueba")` | Dibuja las barras naranjas desplazadas `+0.2` a la derecha con ancho `0.4` (quedan pegadas a las azules sin solaparse). |
| 6 | `plt.xticks(posiciones, nombres_clases, rotation=30)` | Cambia los números `0..9` del eje X por los nombres de prendas, rotados 30° para que no choquen entre sí. |
| 7 | `plt.ylabel("Cantidad de imágenes")` | Etiqueta el eje vertical. |
| 8 | `plt.title("Distribución de clases")` | Pone el título de la gráfica. |
| 9 | `plt.legend()` | Muestra el recuadro de leyenda asociando azul = Entrenamiento y naranja = Prueba. |
| 10 | `plt.tight_layout()` | Ajusta los márgenes para que los nombres rotados de abajo no se corten. |
| 11 | `plt.show()` | Muestra la gráfica en pantalla. |

### Conceptos y generalidades
- **Barras agrupadas en Matplotlib**: como `width=0.4`, desplazar una serie `-0.2` (mitad del ancho a la izquierda) y la otra `+0.2` (mitad a la derecha) hace que las dos barras se toquen justo en el centro `posiciones`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `- 0.2` y `+ 0.2` y ponemos solo `posiciones` en ambas llamadas a `plt.bar`?**
   Las barras naranjas (1000) se dibujarían exactamente **encima** de las barras azules (6000) en la misma posición X, tapando la parte inferior de las azules en lugar de ponerse al lado.

---

## Celda de código #7 — Histograma de intensidad de píxeles (Celda 13 del notebook)

### ¿Qué hace esta celda en cristiano?
Analiza los ~47 millones de píxeles del conjunto de entrenamiento (`60000 × 28 × 28`): calcula qué porcentaje son puro fondo negro (`0`), cuál es el brillo medio global y grafica el [[histograma-y-boxplot|histograma]] en escala logarítmica para ver cómo se reparten los valores de 0 a 255.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `frecuencia_valores = np.bincount(imagenes_entrenamiento.ravel(), minlength=256)` | `.ravel()` aplana TODAS las imágenes en una sola tira de 47 040 000 píxeles; `bincount(..., minlength=256)` cuenta cuántos píxeles tienen valor `0`, cuántos `1`, ..., hasta `255` asegurando siempre 256 casillas. |
| 2 | `porcentaje_ceros = frecuencia_valores[0] / imagenes_entrenamiento.size * 100` | Divide la cantidad de píxeles con valor `0` (negro) entre el total de píxeles (`.size` = 47 040 000) y multiplica por 100 (~50 % es fondo negro). |
| 3 | `print("Porcentaje de píxeles en 0 (fondo negro):", round(porcentaje_ceros, 2), "%")` | Imprime ese porcentaje redondeado a 2 decimales. |
| 4 | `print("Intensidad media de todos los píxeles   :", round(imagenes_entrenamiento.mean(), 2))` | Calcula e imprime la [[media]] de brillo de todos los píxeles (alrededor de 72.9 sobre 255). |
| 6 | `plt.figure(figsize=(9, 4))` | Crea el lienzo para el histograma de intensidades. |
| 7 | `plt.bar(range(256), frecuencia_valores, color=COLOR_AZUL, width=1.0)` | Dibuja una barra por cada intensidad de 0 a 255; `width=1.0` quita huecos entre barras para que parezca un histograma continuo. |
| 8 | `plt.yscale("log")` | Pone el eje Y en **escala logarítmica** porque hay ~23 millones de ceros y solo ~100 mil de los demás tonos; sin `log`, la barra del 0 aplastaría todas las demás contra el suelo. |
| 9 | `plt.xlabel("Valor del píxel (0 = negro, 255 = blanco)")` | Etiqueta el eje X explicando el significado de los extremos. |
| 10 | `plt.ylabel("Cantidad de píxeles (escala log)")` | Etiqueta el eje Y avisando explícitamente que está en escala logarítmica. |
| 11 | `plt.title("Histograma de intensidades — 47 millones de píxeles de entrenamiento")` | Título descriptivo de la gráfica. |
| 12 | `plt.show()` | Muestra el histograma. |

### Conceptos y generalidades
- **[[histograma-y-boxplot]] y escala logarítmica**: cuando un valor (aquí el fondo negro `0`) es 200 veces más frecuente que el resto, usar `yscale("log")` permite ver tanto el pico gigante como la distribución fina entre 1 y 255.
- **Justificación de la [[normalizacion-min-max]]**: ver valores entre 0 y 255 confirma que son números grandes que conviene reescalar a `0..1`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `plt.yscale("log")`?**
   La barra del `0` subiría hasta 23 millones y todas las barras de `1` a `255` se verían como una rayita minúscula casi invisible pegada al eje horizontal.
2. **¿Qué pasa si quitamos `.ravel()` dentro de `np.bincount(...)`?**
   `np.bincount` solo acepta arreglos 1D y lanzaría `ValueError: object too deep for desired array` porque `imagenes_entrenamiento` es 3D `(60000, 28, 28)`.
3. **¿Por qué usamos `minlength=256`?**
   Por seguridad: si por casualidad el píxel más brillante del dataset fuera `250`, `bincount` devolvería solo 251 elementos y luego `plt.bar(range(256), frecuencia_valores)` fallaría por tamaños distintos.

---

## Celda de código #8 — Imagen promedio e intensidad media por clase (Celda 14 del notebook)

### ¿Qué hace esta celda en cristiano?
Calcula la "foto fantasma" (imagen promedio píxel a píxel) de cada una de las 10 prendas y la dibuja en una fila, además de imprimir el brillo promedio de cada clase. Esto permite **anticipar antes de entrenar** qué prendas va a confundir la red.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `plt.figure(figsize=(12, 2.6))` | Crea una figura alargada horizontalmente para mostrar las 10 imágenes promedio en una sola tira. |
| 2 | `for clase in range(10):` | Recorre las 10 clases del 0 al 9. |
| 3 | `imagen_promedio = imagenes_entrenamiento[etiquetas_entrenamiento == clase].mean(axis=0)` | Filtra las 6 000 fotos de esa clase (`(6000, 28, 28)`) y promedia a lo largo del eje 0 (las 6 000 fotos), obteniendo una sola matriz `(28, 28)` donde cada píxel es el promedio en esa coordenada. |
| 4 | `plt.subplot(1, 10, clase + 1)` | Selecciona la casilla `clase + 1` en una fila de 1 × 10 imágenes. |
| 5 | `plt.imshow(imagen_promedio, cmap="gray")` | Dibuja esa "silueta promedio" en escala de grises. |
| 6 | `plt.title(nombres_clases[clase], fontsize=9)` | Escribe el nombre de la prenda encima de su imagen promedio. |
| 7 | `plt.axis("off")` | Quita los ejes numéricos de los bordes. |
| 8 | `plt.suptitle("Imagen promedio de cada clase")` | Pone el título global de la fila. |
| 9 | `plt.tight_layout()` | Ajusta espaciados para evitar solapamientos. |
| 10 | `plt.show()` | Muestra las 10 siluetas promedio. |
| 12 | `intensidad_por_clase = []` | Inicializa una lista vacía para guardar el brillo promedio (un solo número) de cada clase. |
| 13 | `for clase in range(10):` | Vuelve a recorrer las 10 clases. |
| 14 | `intensidad_por_clase.append(round(imagenes_entrenamiento[etiquetas_entrenamiento == clase].mean(), 1))` | Calcula la [[media]] global de todos los píxeles de esa clase (sin `axis=0`, devuelve un escalar), la redondea a 1 decimal y la añade a la lista. |
| 15 | `print("Intensidad media por clase:", dict(zip(nombres_clases, intensidad_por_clase)))` | Empareja cada nombre de prenda con su brillo medio usando `zip` y lo imprime como diccionario legible. |

### Conceptos y generalidades
- **Diagnóstico previo desde la EDA**: en las imágenes promedio salta a la vista que **Camiseta, Suéter, Abrigo y Camisa** tienen prácticamente la misma mancha (torso + mangas), y **Sandalia, Zapatilla y Botín** comparten forma de calzado. En cambio, **Pantalón** y **Bolso** son únicos. Esto predice casi al 100 % la futura [[matriz-de-confusion]].
- **El poder de `axis=0`**: en un bloque `(6000, 28, 28)`, `axis=0` colapsa las 6 000 fotos y conserva el `(28, 28)`. Sin `axis`, colapsa todo a un solo número.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos `axis=0` en la línea 3 (`.mean()`)?**
   `imagen_promedio` sería un único número flotante (ej. `83.2`) en vez de una matriz `28 × 28`, y `plt.imshow(imagen_promedio)` lanzaría un `TypeError: Invalid shape () for image data`.
2. **¿Qué pasa si pusiéramos `axis=1` en la línea 3?**
   Promediaría a lo largo de las 28 filas de píxeles, devolviendo una matriz gigante de `(6000, 28)` en vez de una imagen `28 × 28`!

---

## Celda de código #9 — Detección de duplicados, ruido de etiqueta y fuga train/test (Celda 16 del notebook)

### ¿Qué hace esta celda en cristiano?
Hace una auditoría de calidad en tres pasos: (1) comprueba si hay fotos exactamente repetidas dentro del entrenamiento, (2) verifica si alguna foto repetida tuviera etiquetas contradictorias (por ejemplo, la misma foto llamada "Camisa" y "Camiseta"), y (3) revisa si alguna foto del conjunto de prueba se coló por error dentro del entrenamiento ([[fuga-de-informacion]]).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `imagenes_planas_entrenamiento = imagenes_entrenamiento.reshape(len(imagenes_entrenamiento), -1)` | Aplana temporalmente cada imagen 28×28 a una fila de 784 píxeles (`(60000, 784)`), donde `-1` le dice a NumPy "calcula tú 28×28". Así `np.unique` puede comparar imágenes fila por fila. |
| 2 | `unicas, grupo_de_cada_imagen, repeticiones = np.unique(` | Llama a `np.unique` para agrupar filas idénticas y recibe 3 salidas: las imágenes únicas, el ID de grupo de cada una de las 60 000 fotos y cuántas veces aparece cada grupo. |
| 3 | `imagenes_planas_entrenamiento, axis=0, return_inverse=True, return_counts=True` | `axis=0` compara filas enteras (imágenes completas, no píxeles sueltos); `return_inverse=True` da a qué grupo único pertenece cada foto; `return_counts=True` cuenta cuántas copias tiene cada grupo. |
| 4 | `)` | Cierra la llamada a `np.unique`. |
| 5 | `print("Imágenes de entrenamiento:", len(imagenes_planas_entrenamiento), "\| distintas:", len(unicas))` | Imprime el total (60 000) frente a cuántas son únicas (también 60 000 → cero duplicados exactos). |
| 6 | `print("Imágenes que tienen al menos un duplicado exacto:", (repeticiones[grupo_de_cada_imagen] > 1).sum())` | Para cada una de las 60 000 fotos mira si su grupo tiene `> 1` copias y suma cuántos `True` salen (da `0`). |
| 8 | `etiquetas_por_grupo = {}` | Crea un diccionario vacío que guardará, para cada grupo de fotos repetidas, el conjunto (`set`) de etiquetas que tiene asignadas. |
| 9 | `for indice in range(len(grupo_de_cada_imagen)):` | Recorre el índice de cada imagen de entrenamiento (`0` a `59999`). |
| 10 | `grupo = grupo_de_cada_imagen[indice]` | Consulta a qué grupo de imagen única pertenece la foto `indice`. |
| 11 | `if repeticiones[grupo] > 1:` | Solo inspecciona fotos que realmente aparezcan repetidas más de una vez (ahorra trabajo). |
| 12 | `if grupo not in etiquetas_por_grupo:` | Si es la primera vez que vemos ese grupo duplicado... |
| 13 | `etiquetas_por_grupo[grupo] = set()` | ...crea un conjunto (`set`) vacío para ir guardando sus etiquetas sin repetir. |
| 14 | `etiquetas_por_grupo[grupo].add(etiquetas_entrenamiento[indice])` | Mete la etiqueta de esta foto en el conjunto del grupo. |
| 16 | `grupos_contradictorios = 0` | Inicializa el contador de grupos donde la misma foto exacta tiene etiquetas distintas. |
| 17 | `for grupo in etiquetas_por_grupo:` | Recorre cada grupo duplicado encontrado. |
| 18 | `if len(etiquetas_por_grupo[grupo]) > 1:` | Si ese grupo acumuló 2 o más etiquetas diferentes, hay **ruido de etiqueta** (contradicción). |
| 19 | `grupos_contradictorios = grupos_contradictorios + 1` | Suma 1 al contador de grupos contradictorios. |
| 20 | `print("Grupos de duplicados con etiquetas DISTINTAS (ruido de etiqueta):", grupos_contradictorios)` | Imprime el resultado (`0`). |
| 22 | `huellas_entrenamiento = set()` | Crea un conjunto vacío (búsqueda instantánea $O(1)$) para almacenar la "huella digital" en bytes de cada foto de entrenamiento. |
| 23 | `for imagen in imagenes_entrenamiento:` | Recorre las 60 000 imágenes de entrenamiento una por una. |
| 24 | `huellas_entrenamiento.add(imagen.tobytes())` | Convierte los 784 bytes crudos de la imagen en un objeto `bytes` (inmutable y hasheable, a diferencia de un array NumPy) y lo mete al `set`. |
| 26 | `repetidas_en_prueba = 0` | Inicializa el contador de fotos de prueba que existan idénticas en entrenamiento. |
| 27 | `for imagen in imagenes_prueba:` | Recorre las 10 000 imágenes del conjunto de prueba. |
| 28 | `if imagen.tobytes() in huellas_entrenamiento:` | Comprueba en tiempo instantáneo si esa foto exacta de prueba estaba en entrenamiento. |
| 29 | `repetidas_en_prueba = repetidas_en_prueba + 1` | Si coincide, suma 1 al contador de fugas. |
| 30 | `print("Imágenes de prueba idénticas a alguna de entrenamiento:", repetidas_en_prueba)` | Imprime el resultado (`0` → no hay fuga entre entrenamiento y prueba). |

### Conceptos y generalidades
- **[[fuga-de-informacion]] (data leakage)**: si una foto del examen (prueba) estuviera también en los apuntes de estudio (entrenamiento), la red podría memorizarla y darnos una nota inflada y mentirosa.
- **¿Por qué `.tobytes()` + `set()` en lugar de un doble `for`?** Comparar 10 000 imágenes contra 60 000 con bucles anidados haría 600 millones de comparaciones (tardaría minutos). Con un `set` de `bytes` (tabla hash), hace 70 000 operaciones y termina en menos de 0.2 segundos.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `axis=0` en `np.unique(...)`?**
   NumPy aplana TODA la matriz en una lista gigante de 47 millones de píxeles y devuelve únicamente los 256 valores únicos de intensidad (`0..255`), en vez de buscar imágenes duplicadas.
2. **¿Qué pasa si quitamos `.tobytes()` y hacemos `huellas_entrenamiento.add(imagen)`?**
   Lanza `TypeError: unhashable type: 'numpy.ndarray'`, porque los arreglos de NumPy son mutables y Python no permite meter objetos mutables dentro de un `set`.
3. **¿Qué habría que hacer si hubieran salido 500 imágenes repetidas entre entrenamiento y prueba?**
   Habría que eliminarlas del conjunto de prueba (o deduplicar todo antes de hacer el split) para que la evaluación final no estuviera contaminada por [[fuga-de-informacion]].

---

## Celda de código #10 — Preprocesamiento: aplanado, normalización, split y one-hot (Celda 19 del notebook)

### ¿Qué hace esta celda en cristiano?
Prepara los datos para entrar a las redes neuronales: (1) aplana cada foto 28×28 a un vector de 784 números, (2) los convierte a decimales `float32` divididos entre `255.0` para dejarlos en `0..1`, (3) separa 10 000 fotos del entrenamiento como conjunto de validación estratificado (quedando 50k train / 10k val / 10k test), y (4) crea la versión [[one-hot-encoding]] de las etiquetas que necesita Keras.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `PIXELES = 28 * 28` | Define la constante `784` (número de características de entrada por imagen para la capa densa). |
| 2 | `NUMERO_CLASES = 10` | Define la constante `10` (número de neuronas de la capa de salida, una por prenda). |
| 4 | `X_entrenamiento_completo = imagenes_entrenamiento.reshape(-1, PIXELES).astype("float32") / 255.0` | Tres cosas en cadena: `reshape(-1, 784)` aplana 28×28→784 manteniendo las 60 000 filas; `.astype("float32")` pasa de enteros a decimales de 32 bits (el estándar de GPU/CPU en Deep Learning); `/ 255.0` escala todo a `[0.0, 1.0]`. |
| 5 | `X_prueba = imagenes_prueba.reshape(-1, PIXELES).astype("float32") / 255.0` | Aplica **exactamente la misma transformación** al conjunto de prueba (`(10000, 784)`, `float32`, rango `0..1`). |
| 6 | `y_prueba = etiquetas_prueba` | Crea un alias claro `y_prueba` siguiendo la convención `X` (entradas) e `y` (etiquetas). |
| 8 | `X_train, X_val, y_train, y_val = train_test_split(` | Divide las 60 000 imágenes de entrenamiento en 50 000 para entrenar y 10 000 para validar cada época ([[conjunto-de-validacion]]). |
| 9 | `X_entrenamiento_completo, etiquetas_entrenamiento,` | Pasa las entradas y etiquetas completas de entrenamiento para dividirlas emparejadas. |
| 10 | `test_size=10000, stratify=etiquetas_entrenamiento, random_state=SEMILLA` | Toma exactamente 10 000 fotos para validación; `stratify=...` garantiza exactamente 1 000 fotos de cada prenda en validación (mismo 10 % por clase); `random_state=42` hace reproducible el corte. |
| 11 | `)` | Cierra `train_test_split`. |
| 13 | `y_train_one_hot = keras.utils.to_categorical(y_train, NUMERO_CLASES)` | Convierte cada etiqueta entera de entrenamiento (ej. `4`) en un vector binario de longitud 10 (`[0., 0., 0., 0., 1., 0., 0., 0., 0., 0.]`) para usar `categorical_crossentropy` en Keras ([[one-hot-encoding]]). |
| 14 | `y_val_one_hot = keras.utils.to_categorical(y_val, NUMERO_CLASES)` | Hace lo mismo con las etiquetas de validación para que coincidan con el formato de pérdida de Keras. |
| 16 | `print("Entrenamiento:", X_train.shape, "\| Validación:", X_val.shape, "\| Prueba:", X_prueba.shape)` | Verifica visualmente las formas finales: `(50000, 784)`, `(10000, 784)` y `(10000, 784)`. |
| 17 | `print("Rango tras normalizar:", X_train.min(), "a", X_train.max(), "\| tipo:", X_train.dtype)` | Confirma que los píxeles quedaron entre `0.0` y `1.0` y con tipo `float32` (no `float64` ni `uint8`). |
| 18 | `print("Imágenes por clase en validación:", np.bincount(y_val))` | Confirma que la estratificación funcionó: salen diez `1000` exactos. |
| 19 | `print("Etiqueta", y_train[0], "en one-hot:", y_train_one_hot[0])` | Imprime un ejemplo concreto para verificar que el `1.` está justo en la posición indicada por la etiqueta entera. |

### Conceptos y generalidades
- **[[normalizacion-min-max]] en imágenes**: como sabemos que los píxeles siempre van de `0` a `255` por definición del formato de 8 bits, dividir entre `255.0` no depende de estadísticas del dataset y **no produce [[fuga-de-informacion]]**.
- **Por qué `float32` y no `float64`**: `float64` (el default de NumPy al dividir `uint8 / 255.0`) ocupa el **doble de memoria RAM** y es más lento; además PyTorch espera `float32` por defecto para multiplicar por sus pesos `float32` (si le pasaras `float64` lanzaría `RuntimeError: expected scalar type Float but found Double`).
- **[[one-hot-encoding]] vs etiquetas enteras**: Keras usa `y_train_one_hot` porque elegimos `loss="categorical_crossentropy"`. PyTorch usará directamente `y_train` (enteros `0..9`) porque `nn.CrossEntropyLoss` lo exige así.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `/ 255.0` y entrenamos con píxeles entre `0` y `255`?**
   Las sumas ponderadas iniciales serían hasta 255 veces más grandes, produciendo gradientes gigantes e inestables, pérdida inicial disparada, oscilaciones bruscas con `lr=0.001` y peor convergencia.
2. **¿Qué pasa si quitamos `.astype("float32")` y hacemos solo `imagenes_entrenamiento.reshape(-1, PIXELES) / 255.0`?**
   En NumPy, dividir `uint8 / 255.0` promueve el resultado a **`float64`** (el doble de RAM). Keras lo convertiría silenciosamente, pero **PyTorch explotaría en el forward pass** con `RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float` porque los pesos de `nn.Linear` son `float32`.
3. **¿Qué pasa si quitamos `.reshape(-1, PIXELES)` (o no pusiéramos `layers.Flatten()`)?**
   `X_train` tendría forma `(50000, 28, 28)`. En Keras, `keras.Input(shape=(784,))` daría error de dimensiones incompatibles; en PyTorch, `nn.Linear(784, 256)` lanzaría `RuntimeError: mat1 and mat2 shapes cannot be multiplied` porque recibiría 28 columnas en vez de 784.
4. **¿Qué pasa si quitamos `stratify=etiquetas_entrenamiento` en `train_test_split`?**
   El reparto sería puramente aleatorio: algunas clases tendrían ~970 fotos en validación y otras ~1030 en vez de 1000 exactas. No sería catastrófico aquí (hay muchos datos), pero mantenerlo exacto es mejor práctica.
5. **¿Qué pasa si en vez de separar validación de `X_entrenamiento_completo`, usáramos `X_prueba` como `validation_data`?**
   Cometeríamos una grave **[[fuga-de-informacion]]**: elegiríamos la arquitectura y hiperparámetros mirando el conjunto de prueba, así que dejaríamos de tener una evaluación honesta sobre datos nunca vistos.

---

## Celda de código #11 — Hiperparámetros compartidos por ambos frameworks (Celda 21 del notebook)

### ¿Qué hace esta celda en cristiano?
Define en un solo lugar las 4 "perillas" principales de entrenamiento (épocas, tamaño de lote, tasa de Dropout y tasa de aprendizaje) para garantizar que Keras y PyTorch compitan en igualdad absoluta de condiciones.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `EPOCAS = 20` | Número de vueltas completas que dará cada red sobre las 50 000 imágenes de entrenamiento ([[epocas-y-lotes]]). |
| 2 | `TAMANO_LOTE = 128` | Cuántas imágenes ve la red antes de actualizar sus pesos una vez (`50 000 / 128 ≈ 391` actualizaciones por época). |
| 3 | `TASA_DROPOUT = 0.3` | Fracción de neuronas que se apagan al azar (30 %) en cada paso de entrenamiento para frenar el [[sobreajuste]] ([[dropout]]). |
| 4 | `TASA_APRENDIZAJE = 0.001` | Tamaño del paso que da el [[optimizador-adam\|optimizador Adam]] al corregir los pesos (`0.001` es el valor clásico estándar de Adam). |

### Conceptos y generalidades
- **Hiperparámetros vs parámetros**: los **parámetros** (235 146 pesos y sesgos) los aprende la red sola durante el entrenamiento; los **hiperparámetros** (`20`, `128`, `0.3`, `0.001`) los elegimos nosotros antes de empezar.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si subimos `TASA_APRENDIZAJE` de `0.001` a `0.1` o `1.0`?**
   Los pasos de [[descenso-del-gradiente]] serían demasiado gigantes: la red saltaría de un lado a otro del valle sin llegar nunca al mínimo, la pérdida oscilaría o se dispararía a `NaN` y la exactitud se quedaría atascada cerca del 10 % (azar).
2. **¿Qué pasa si bajamos `TASA_APRENDIZAJE` a `0.000001` ($10^{-6}$)?**
   Aprendería a paso de tortuga: tras 20 épocas apenas habría movido los pesos y tendría un fuerte [[subajuste]].
3. **¿Qué pasa si ponemos `TAMANO_LOTE = 1` vs `TAMANO_LOTE = 50000`?**
   Con `1` (SGD puro por muestra) haría 50 000 actualizaciones lentísimas y muy ruidosas por época; con `50000` (batch completo) solo daría 20 pasos en todo el entrenamiento, consumiría muchísima RAM y aprendería muy poco. `128` es un punto dulce rápido y estable.
4. **¿Qué pasa si subimos `EPOCAS` de `20` a `200` sin [[early-stopping]]?**
   La exactitud de entrenamiento subiría hacia el 99 %, pero la pérdida de validación subiría mucho después de la época ~15–20: [[sobreajuste]] claro (la red memoriza los 50 000 ejemplos en vez de generalizar).

---

## Celda de código #12 — Definición y compilación del modelo en Keras (Celda 23 del notebook)

### ¿Qué hace esta celda en cristiano?
Construye la red neuronal profunda en [[tensorflow-keras|Keras]] usando el estilo `Sequential` (capas apiladas una detrás de otra: `784 → 256 → Dropout → 128 → Dropout → 10`), la configura con el optimizador Adam y la función de pérdida entropía cruzada categórica, e imprime el resumen con los 235 146 parámetros.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `keras.utils.set_random_seed(SEMILLA)` | Reinicia la semilla justo antes de crear la red para que la inicialización de pesos de Keras sea siempre idéntica aunque corras esta celda aislada. |
| 3 | `modelo_keras = keras.Sequential([` | Crea un modelo secuencial: los datos entran por arriba y atraviesan cada capa en orden estricto sin bifurcaciones. |
| 4 | `keras.Input(shape=(PIXELES,)),` | Declara la forma de entrada de cada muestra: un vector plano de `784` números (la coma en `(PIXELES,)` es obligatoria en Python para indicar una tupla de 1 elemento). |
| 5 | `layers.Dense(256, activation="relu"),` | Primera capa oculta totalmente conectada de 256 neuronas con activación [[funciones-de-activacion\|ReLU]] (`max(0, z)`). Tiene `784 × 256 + 256 = 200 960` parámetros. |
| 6 | `layers.Dropout(TASA_DROPOUT),` | Apaga al azar el 30 % de las 256 salidas durante el entrenamiento (0 parámetros entrenables) para evitar que las neuronas memoricen ([[dropout]]). |
| 7 | `layers.Dense(128, activation="relu"),` | Segunda capa oculta densa de 128 neuronas con ReLU: comprime los 256 patrones en 128 representaciones más abstractas (`256 × 128 + 128 = 32 896` parámetros). |
| 8 | `layers.Dropout(TASA_DROPOUT),` | Apaga el 30 % de las 128 salidas durante el entrenamiento (0 parámetros). |
| 9 | `layers.Dense(NUMERO_CLASES, activation="softmax"),` | Capa de salida con 10 neuronas y activación **Softmax**, que transforma las 10 puntuaciones en probabilidades que suman `1.0` (`128 × 10 + 10 = 1 290` parámetros). |
| 10 | `])` | Cierra la lista de capas y el constructor `keras.Sequential`. |
| 12 | `modelo_keras.compile(` | Prepara la "receta de entrenamiento" del modelo antes de poder llamar a `.fit()`. |
| 13 | `optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE),` | Asigna el [[optimizador-adam\|optimizador Adam]] con tasa de aprendizaje `0.001` para actualizar los 235 146 pesos. |
| 14 | `loss="categorical_crossentropy",` | Define la [[funcion-de-perdida\|entropía cruzada categórica]]: penaliza fuertemente cuando la probabilidad asignada a la clase correcta es baja. Exige etiquetas en one-hot (`y_train_one_hot`). |
| 15 | `metrics=["accuracy"],` | Le dice a Keras que, aparte de la pérdida, calcule y muestre el porcentaje de aciertos en cada época (esta métrica NO se usa para derivar gradientes, solo para informarnos). |
| 16 | `)` | Cierra `.compile()`. |
| 18 | `modelo_keras.summary()` | Imprime la tabla con cada capa, su forma de salida y el conteo total de parámetros (`200 960 + 32 896 + 1 290 = 235 146`). |

### Conceptos y generalidades
- **Cálculo mental de parámetros (pregunta favorita de examen oral)**: cada capa `Dense(entrada → salida)` tiene `(entrada × salida) + salida` (pesos + sesgos).
  - Capa 1: `784 × 256 + 256 = 200 960`
  - Capa 2: `256 × 128 + 128 = 32 896`
  - Salida: `128 × 10 + 10 = 1 290`
  - **Total = 235 146** (el 85 % de todos los pesos están en la primera capa porque recibe 784 píxeles).
- **Por qué ReLU en las ocultas y Softmax en la salida**: ReLU introduce no linealidad sin sufrir [[gradiente-desvaneciente]] para valores positivos; Softmax garantiza que las 10 salidas sean probabilidades mutuamente excluyentes que suman 1.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `activation="relu"` por `activation=None` (sin activación, lineal) en las capas ocultas?**
   Una composición de capas lineales ($W_3(W_2(W_1 x))$) matemáticamente **colapsa a una única regresión lineal**! Toda la profundidad de 2 capas ocultas se vuelve inútil y la red pierde casi toda su capacidad para aprender fronteras curvas ([[subajuste]] severo).
2. **¿Qué pasa si cambiamos `activation="relu"` por `activation="sigmoid"` o `"tanh"`?**
   Aprendería más lento porque Sigmoid y Tanh se saturan en sus extremos (derivada cercana a 0), favoreciendo el [[gradiente-desvaneciente]] y costando más cómputo exponencial.
3. **¿Qué pasa si cambiamos `loss="categorical_crossentropy"` por `loss="sparse_categorical_crossentropy"` SIN cambiar `y_train_one_hot`?**
   Keras lanzaría un `ValueError` de incompatibilidad de formas: `sparse_categorical_crossentropy` espera etiquetas enteras simples (`y_train`, forma `(50000,)`) y **no** vectores one-hot (`(50000, 10)`). Si cambiáramos ambas cosas a la vez (`sparse_categorical_crossentropy` + `y_train`), daría el **mismo resultado matemático** ahorrando memoria.
4. **¿Qué pasa si cambiamos `loss="categorical_crossentropy"` por `loss="mse"` (error cuadrático medio)?**
   La red seguiría corriendo, pero aprendería mucho peor y más lento: el MSE está pensado para regresión y tiene gradientes muy pequeños cuando `softmax` se equivoca con mucha confianza, mientras que la entropía cruzada castiga logarítmicamente (muy fuerte) los errores confiados.
5. **¿Qué pasa si cambiamos `TASA_DROPOUT` a `0.0` vs `0.8`?**
   Con `0.0` (sin Dropout) la red memoriza antes y sube la `val_loss` desde la época 7 ([[sobreajuste]], como comprobamos en la Celda #23). Con `0.8` apagaríamos 4 de cada 5 neuronas en cada paso: la red queda casi ciega, tarda muchísimo en aprender y sufre [[subajuste]].
6. **¿Qué pasa si cambiamos `Adam` por `keras.optimizers.SGD(learning_rate=0.001)`?**
   SGD puro sin momento ni tasa adaptativa con `lr=0.001` avanzaría muchísimo más lento que [[optimizador-adam|Adam]]; en 20 épocas se quedaría muy por debajo del 88 % (habría que subir su `lr` a ~`0.05–0.1` y añadir `momentum=0.9`).

---

## Celda de código #13 — Entrenamiento del modelo en Keras (Celda 24 del notebook)

### ¿Qué hace esta celda en cristiano?
Pone en marcha el cronómetro, entrena la red de Keras durante 20 épocas con lotes de 128 imágenes evaluando en validación al final de cada época, guarda todo el historial de métricas y muestra cuánto tiempo tardó.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `inicio = time.time()` | Anota la hora exacta actual (en segundos) justo antes de empezar el entrenamiento. |
| 2 | `historial_keras = modelo_keras.fit(` | Inicia el bucle automático de entrenamiento de Keras y devuelve un objeto `History` con las métricas época por época. |
| 3 | `X_train, y_train_one_hot,` | Pasa las 50 000 imágenes de entrenamiento y sus etiquetas en formato one-hot. |
| 4 | `validation_data=(X_val, y_val_one_hot),` | Al terminar cada época, Keras apaga automáticamente el Dropout y mide `val_loss` y `val_accuracy` sobre estas 10 000 fotos (sin actualizar pesos con ellas). |
| 5 | `epochs=EPOCAS,` | Le dice que dé `20` pasadas completas por todo `X_train`. |
| 6 | `batch_size=TAMANO_LOTE,` | Procesa las imágenes en mini-lotes de `128` (y baraja `X_train` automáticamente al inicio de cada época porque `shuffle=True` es el valor por defecto en `.fit()`). |
| 7 | `verbose=2,` | Imprime una sola línea limpia por época (sin la barra de progreso animada `[====>]`, que ensucia los notebooks guardados). |
| 8 | `)` | Cierra `.fit()`. |
| 9 | `tiempo_keras = time.time() - inicio` | Resta la hora de inicio a la hora actual para obtener los segundos totales de entrenamiento (~42 s en CPU). |
| 10 | `print("Tiempo de entrenamiento Keras:", round(tiempo_keras, 1), "segundos")` | Imprime el tiempo redondeado a 1 decimal. |

### Conceptos y generalidades
- **¿Por qué `accuracy` de train empieza más baja que `val_accuracy` en las primeras épocas?** Porque durante `.fit()`, `accuracy` de entrenamiento se calcula **con el Dropout activado** y promediando mientras la red todavía está aprendiendo a lo largo de la época; en cambio, `val_accuracy` se mide **al final de la época y con el Dropout apagado** (red al 100 % de capacidad).
- **Por defecto `shuffle=True` en `.fit()`**: Keras mezcla las filas de `X_train` antes de cada época para que cada mini-lote sea representativo de las 10 clases.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si añadimos `shuffle=False` en `modelo_keras.fit(...)`?**
   Si los datos estuvieran ordenados por clase (todas las camisetas juntas, luego todos los pantalones...), la red olvidaría las clases anteriores en cada lote y colapsaría. Aunque `train_test_split` ya los mezcló una vez, ver siempre exactamente los mismos lotes en el mismo orden empeora ligeramente la generalización.
2. **¿Qué pasa si quitamos `validation_data=(X_val, y_val_one_hot)`?**
   Entrenaría igual, pero iríamos **a ciegas**: no tendríamos `val_loss` ni `val_accuracy` en `historial_keras.history` para detectar [[sobreajuste]], y luego la Celda #18 fallaría con `KeyError: 'val_loss'`.
3. **¿Qué pasa si ejecutamos esta Celda #13 dos veces seguidas sin volver a ejecutar la Celda #12?**
   Keras **NO reinicia los pesos**: continuaría entrenando desde la época 20 hasta completar 40 épocas acumuladas (más riesgo de sobreajuste).

---

## Celda de código #14 — Definición del modelo, pérdida y optimizador en PyTorch (Celda 26 del notebook)

### ¿Qué hace esta celda en cristiano?
Define la **misma arquitectura exacta** (`784 → 256 → 128 → 10`, ReLU y Dropout 0.3) al estilo [[pytorch|PyTorch]] creando una clase que hereda de `nn.Module`, instancia la red, la pérdida (`CrossEntropyLoss`), el optimizador (`Adam`), y cuenta manualmente los parámetros para confirmar que son exactamente los mismos 235 146 que en Keras.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `class RedDNN(nn.Module):` | Declara una nueva clase de red neuronal heredando de `nn.Module`, la clase madre de PyTorch que registra capas, pesos, `.parameters()`, `.train()`, `.eval()`, `.state_dict()`, etc. |
| 2 | `def __init__(self, tasa_dropout):` | Constructor de la red: aquí se **declaran y crean** todas las piezas (capas) que tendrá la red. |
| 3 | `super().__init__()` | **Línea obligatoria**: inicializa la maquinaria interna de `nn.Module`. Sin ella, PyTorch no puede registrar ninguna capa. |
| 4 | `self.oculta1 = nn.Linear(PIXELES, 256)` | Primera capa densa: transforma vectores de `784` entradas a `256` salidas (equivalente a `Dense(256)` en Keras). |
| 5 | `self.oculta2 = nn.Linear(256, 128)` | Segunda capa densa: en PyTorch debes indicar explícitamente tanto la entrada (`256`) como la salida (`128`). |
| 6 | `self.salida = nn.Linear(128, NUMERO_CLASES)` | Capa final densa: `128` entradas → `10` salidas crudas (**logits**, sin Softmax). |
| 7 | `self.relu = nn.ReLU()` | Crea la función de activación ReLU (sin parámetros aprendibles; por eso se puede reutilizar tras ambas capas ocultas). |
| 8 | `self.dropout = nn.Dropout(tasa_dropout)` | Crea la capa de Dropout al 30 % (sin parámetros; al no tener estado entrenable, se puede reutilizar en ambas capas ocultas). |
| 10 | `def forward(self, x):` | Define el recorrido hacia adelante: recibe un lote de imágenes `x` de forma `(lote, 784)` y devuelve los logits `(lote, 10)`. |
| 11 | `x = self.dropout(self.relu(self.oculta1(x)))` | Pasa `x` por la primera capa lineal → aplica ReLU → aplica Dropout (solo si el modelo está en modo `.train()`). |
| 12 | `x = self.dropout(self.relu(self.oculta2(x)))` | Pasa el resultado por la segunda capa lineal → ReLU → Dropout. |
| 13 | `return self.salida(x)` | Devuelve los 10 **logits** sin Softmax porque `nn.CrossEntropyLoss()` aplicará `LogSoftmax` por dentro. |
| 15 | `def predecir_probabilidades(self, x):` | Método auxiliar nuestro para cuando queramos leer probabilidades humanas (entre 0 y 1 sumando 1) en evaluación/prueba. |
| 16 | `return torch.softmax(self.forward(x), dim=1)` | Ejecuta `forward(x)` y aplica `softmax` a lo largo de `dim=1` (las 10 columnas de clases de cada imagen, NO a lo largo de las imágenes). |
| 19 | `torch.manual_seed(SEMILLA)` | Fija la semilla de PyTorch justo antes de instanciar la red para que los pesos iniciales sean siempre los mismos. |
| 20 | `modelo_pytorch = RedDNN(TASA_DROPOUT)` | Crea el objeto red neuronal concreto con Dropout `0.3`. |
| 21 | `funcion_perdida = nn.CrossEntropyLoss()` | Crea la función de pérdida multiclase de PyTorch: combina `LogSoftmax + NLLLoss` y espera `(logits, etiquetas_enteras_long)`. |
| 22 | `optimizador = torch.optim.Adam(modelo_pytorch.parameters(), lr=TASA_APRENDIZAJE)` | Crea el [[optimizador-adam\|optimizador Adam]] pasándole **todos los parámetros entrenables** del modelo (`modelo_pytorch.parameters()`) y `lr=0.001`. |
| 24 | `parametros_pytorch = 0` | Inicializa el acumulador para contar manualmente el total de pesos y sesgos (PyTorch no trae `.summary()` de fábrica). |
| 25 | `for parametro in modelo_pytorch.parameters():` | Recorre cada tensor de pesos (`weight`) y sesgos (`bias`) de las 3 capas `nn.Linear`. |
| 26 | `parametros_pytorch = parametros_pytorch + parametro.numel()` | `.numel()` (*number of elements*) devuelve cuántos números contiene ese tensor y los va sumando (`235 146` exactos). |
| 28 | `print(modelo_pytorch)` | Imprime la estructura de capas registradas dentro de `RedDNN`. |
| 29 | `print("Parámetros entrenables:", parametros_pytorch)` | Muestra el conteo final (`235146`) para confirmar que coincide al 100 % con Keras. |

### Conceptos y generalidades
- **¿Por qué NO poner `nn.Softmax` al final de `forward` con `nn.CrossEntropyLoss`?** ¡Pregunta estrella de examen! `nn.CrossEntropyLoss` ya aplica `LogSoftmax` internamente usando el truco matemático *log-sum-exp* (evita `overflow`/`underflow` numérico). Si pones `Softmax` en `forward`, aplicas **doble softmax**: los números ya quedan aplastados entre 0 y 1 y la segunda softmax los aplana todavía más (todas las probabilidades se parecen a `0.1`), destruyendo los gradientes y haciendo que la red aprenda fatal.
- **¿Por qué `dim=1` en `torch.softmax(..., dim=1)`?** Porque la salida tiene forma `(N_imagenes, 10_clases)`: `dim=0` son las filas (imágenes) y `dim=1` son las columnas (las 10 clases). Queremos que las 10 probabilidades de **cada imagen** sumen 1.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `return torch.softmax(self.salida(x), dim=1)` dentro de `forward` y seguimos usando `nn.CrossEntropyLoss()`?**
   ¡Error clásico del **doble softmax**! No lanzará error de Python (es un bug silencioso peligrosísimo), pero la red aplicará softmax dos veces, las probabilidades efectivas quedarán muy comprimidas, los gradientes se encogerán y la exactitud caerá drásticamente.
2. **¿Qué pasa si olvidamos `super().__init__()` en la línea 3?**
   PyTorch lanza inmediatamente `AttributeError: cannot assign module before Module.__init__() call` en la línea 4 al intentar asignar `self.oculta1`.
3. **¿Qué pasa si ponemos `dim=0` en vez de `dim=1` en `torch.softmax(self.forward(x), dim=0)`?**
   En lugar de que las 10 clases de cada imagen sumen 1.0, sumarían 1.0 todas las 10 000 imágenes de la columna "Camiseta" juntas — probabilidades completamente absurdas e inservibles.
4. **¿Qué pasa si ponemos `nn.Linear(256, 100)` en `oculta2` y dejamos `nn.Linear(128, NUMERO_CLASES)` en `salida`?**
   PyTorch no se quejaría al crear el objeto, pero al ejecutar el primer `forward` lanzaría `RuntimeError: mat1 and mat2 shapes cannot be multiplied (128x100 and 128x10)` porque las dimensiones contiguas no encajan.
5. **¿Qué pasa si en la línea 22 no pasamos `modelo_pytorch.parameters()` o pasamos solo `modelo_pytorch.salida.parameters()`?**
   Si solo pasaras `self.salida.parameters()`, únicamente se actualizaría la última capa y `oculta1` y `oculta2` quedarían congeladas con pesos aleatorios.

---

## Celda de código #15 — DataLoaders y funciones de entrenamiento/evaluación en PyTorch (Celda 27 del notebook)

### ¿Qué hace esta celda en cristiano?
Empaqueta los datos de NumPy en `TensorDataset` y `DataLoader` para entregarlos por lotes de 128 imágenes, y define las dos funciones clave del bucle manual de PyTorch: `entrenar_una_epoca` (con `model.train()` y los **5 pasos sagrados**) y `evaluar_pytorch` (con `model.eval()` y `torch.no_grad()`).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `conjunto_train = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())` | Convierte `X_train` (`float32`) e `y_train` (convertido a `int64` con `.long()`, exigido por `CrossEntropyLoss`) a tensores y los empareja imagen-con-etiqueta en un `TensorDataset`. |
| 2 | `conjunto_val = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).long())` | Hace el mismo archivador emparejado para las 10 000 imágenes de validación. |
| 4 | `cargador_train = DataLoader(conjunto_train, batch_size=TAMANO_LOTE, shuffle=True,` | Crea el "mesero" de entrenamiento: reparte bandejas de `128` imágenes barajándolas (`shuffle=True`) en cada época. |
| 5 | `generator=torch.Generator().manual_seed(SEMILLA))` | Le da su propio generador aleatorio con semilla `42` para que el orden de barajado de lotes sea siempre exactamente reproducible. |
| 6 | `cargador_val = DataLoader(conjunto_val, batch_size=1000)` | Crea el cargador de validación: sin barajar (`shuffle=False` por defecto, el orden no importa al evaluar) y con lotes grandes de `1000` para evaluar más rápido. |
| 9 | `def entrenar_una_epoca(modelo, cargador):` | Define la función que recorre una vez todos los lotes de entrenamiento y actualiza los pesos. |
| 10 | `modelo.train()` | **Activa el modo entrenamiento**: enciende el `Dropout` para que apague el 30 % de neuronas al azar. |
| 11 | `perdida_total = 0.0` | Acumulador de la suma total de pérdidas ponderada por número de muestras (para calcular el promedio exacto al final). |
| 12 | `aciertos = 0` | Contador de cuántas imágenes de entrenamiento acertó el modelo durante la época. |
| 13 | `total = 0` | Contador del total de imágenes procesadas (`50 000` al terminar el bucle). |
| 14 | `for imagenes, etiquetas in cargador:` | Pide al `DataLoader` el siguiente mini-lote (128 fotos y sus 128 etiquetas; el último lote trae el resto: 80 fotos). |
| 15 | `optimizador.zero_grad()` | **PASO 1 SAGRADO**: borra a cero los gradientes del lote anterior. PyTorch los acumula por defecto (`+=`), así que olvidar esto corrompe las actualizaciones. |
| 16 | `salidas = modelo(imagenes)` | **PASO 2 SAGRADO (Forward)**: llama a `modelo.forward(imagenes)` (pasando por los hooks de `nn.Module`) y obtiene los logits `(lote, 10)`. |
| 17 | `perdida = funcion_perdida(salidas, etiquetas)` | **PASO 3 SAGRADO (Loss)**: calcula la entropía cruzada media del mini-lote comparando los logits contra las etiquetas reales. |
| 18 | `perdida.backward()` | **PASO 4 SAGRADO (Backward)**: aplica la regla de la cadena (retropropagación) y rellena el atributo `.grad` de cada uno de los 235 146 parámetros. |
| 19 | `optimizador.step()` | **PASO 5 SAGRADO (Step)**: Adam usa esos `.grad` para actualizar cada peso en la dirección que reduce la pérdida. |
| 21 | `perdida_total = perdida_total + perdida.item() * len(etiquetas)` | `.item()` extrae el número Python puro (suelta el grafo de gradientes para no llenar la RAM); multiplicar por `len(etiquetas)` pondera bien el último lote, que tiene 80 fotos y no 128. |
| 22 | `aciertos = aciertos + (salidas.argmax(dim=1) == etiquetas).sum().item()` | `argmax(dim=1)` toma el índice del logit más alto por imagen (la clase predicha), compara con `etiquetas`, suma los `True` y saca el entero con `.item()`. |
| 23 | `total = total + len(etiquetas)` | Suma el tamaño del lote actual al contador total de imágenes vistas. |
| 24 | `return perdida_total / total, aciertos / total` | Devuelve la pérdida promedio exacta y la exactitud (`accuracy`) de toda la época. |
| 27 | `def evaluar_pytorch(modelo, cargador):` | Define la función para medir pérdida y exactitud en validación (sin entrenar ni tocar pesos). |
| 28 | `modelo.eval()` | **Activa el modo evaluación**: apaga el `Dropout` para que la red use el 100 % de sus neuronas de forma determinista. |
| 29 | `perdida_total = 0.0` | Acumulador de pérdida en validación. |
| 30 | `aciertos = 0` | Contador de aciertos en validación. |
| 31 | `total = 0` | Contador de imágenes evaluadas (`10 000`). |
| 32 | `with torch.no_grad():` | Desactiva el motor de autograd: no construye grafo computacional ni guarda activaciones intermedias → mucho menos memoria RAM y más velocidad. |
| 33 | `for imagenes, etiquetas in cargador:` | Recorre los lotes de validación (10 lotes de 1 000 imágenes). |
| 34 | `salidas = modelo(imagenes)` | Pasa el lote hacia adelante para obtener los logits (con Dropout apagado). |
| 35 | `perdida_total = perdida_total + funcion_perdida(salidas, etiquetas).item() * len(etiquetas)` | Calcula la pérdida del lote y la acumula ponderada por el tamaño del lote. |
| 36 | `aciertos = aciertos + (salidas.argmax(dim=1) == etiquetas).sum().item()` | Cuenta cuántas predicciones coinciden con las etiquetas reales y las acumula. |
| 37 | `total = total + len(etiquetas)` | Suma el número de imágenes del lote al total. |
| 38 | `return perdida_total / total, aciertos / total` | Devuelve `(val_loss, val_accuracy)` promedio sobre las 10 000 imágenes. |

### Conceptos y generalidades
- **¿Por qué `perdida.item() * len(etiquetas)` en vez de promediar por número de lotes?** Porque `50 000` no es divisible exacto entre `128` (`390 × 128 + 80 = 50 000`). El último lote solo tiene 80 fotos; si promediaras por número de lotes, esas 80 fotos pesarían lo mismo que 128. Ponderar por `len(etiquetas)` y dividir entre `total` da el promedio exacto por imagen.
- **¿Por qué `salidas.argmax(dim=1)` funciona sin aplicar `softmax` antes?** Porque `softmax` es estrictamente creciente: la clase con el logit más grande **siempre** es la misma clase que tiene la probabilidad más grande.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si borramos `optimizador.zero_grad()` (línea 15)?**
   En PyTorch los gradientes se **acumulan** (`grad_nuevo = grad_viejo + grad_actual`) en vez de sobrescribirse. Los gradientes crecerían sin control mezclando direcciones de lotes pasados, el entrenamiento se volvería errático e inestable y la red aprendería muy mal o divergiría.
2. **¿Qué pasa si borramos `perdida.backward()` (línea 18)?**
   Nunca se calculan los gradientes (`.grad` queda en `None` o `0`), así que `optimizador.step()` no mueve ningún peso: la pérdida se queda congelada en ~2.30 (`ln(10)`) y la exactitud estancada en ~10 % durante las 20 épocas.
3. **¿Qué pasa si borramos `optimizador.step()` (línea 19)?**
   Los gradientes se calculan y se borran en cada lote, pero **ningún peso se actualiza jamás**! Igual que antes: la red no aprende nada y queda en ~10 % de exactitud.
4. **¿Qué pasa si quitamos `modelo.eval()` (línea 28) en `evaluar_pytorch`?**
   El `Dropout` seguiría **encendido** durante la validación: en cada época la red sería evaluada con el 30 % de sus neuronas apagadas al azar, dando una `val_accuracy` artificialmente más baja y ruidosa (distinta cada vez que evalúes los mismos datos).
5. **¿Qué pasa si quitamos `with torch.no_grad():` (línea 32) en `evaluar_pytorch`?**
   Los números de pérdida y exactitud saldrían iguales (no llamamos a `step()`), pero PyTorch construiría innecesariamente el grafo de derivadas para las 10 000 fotos de validación: gastaría mucha más memoria RAM y tardaría más.
6. **¿Qué pasa si quitamos `.long()` en la línea 1 (`torch.from_numpy(y_train)`)?**
   Si en Windows/NumPy `y_train` llegara como `int32` (en vez de `int64`), `nn.CrossEntropyLoss` lanzaría `RuntimeError: expected scalar type Long but found Int`. Poner `.long()` garantiza portabilidad en cualquier sistema operativo.
7. **¿Qué pasa si cambiamos `shuffle=True` a `shuffle=False` en `cargador_train`, o ponemos `shuffle=True` en un cargador de prueba?**
   En entrenamiento (`shuffle=False`), ver siempre los mismos lotes en el mismo orden puede generar sesgo de orden y empeorar la generalización. En prueba, `shuffle=True` **rompería la alineación** si luego compararas las predicciones del cargador con `y_prueba` original (¡mezclarías las respuestas con las preguntas equivocadas!).
8. **¿Qué pasa si quitamos `.item()` en `perdida_total = perdida_total + perdida * len(etiquetas)`?**
   Fuga de memoria brutal: `perdida` mantiene atado todo el grafo de autograd de cada lote; sumarlo sin `.item()` encadenaría los 391 grafos en RAM hasta disparar el consumo de memoria.

---

## Celda de código #16 — Bucle principal de 20 épocas en PyTorch (Celda 28 del notebook)

### ¿Qué hace esta celda en cristiano?
Ejecuta el entrenamiento completo de PyTorch durante 20 épocas: en cada época llama a `entrenar_una_epoca` y `evaluar_pytorch`, guarda las 4 métricas en un diccionario con las mismas claves que Keras (`loss`, `accuracy`, `val_loss`, `val_accuracy`), imprime el progreso y mide el tiempo total.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `historial_pytorch = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}` | Crea un diccionario vacío con exactamente las mismas 4 claves que `historial_keras.history` para poder reutilizar la misma función de gráficas en la Celda #18. |
| 3 | `inicio = time.time()` | Inicia el cronómetro para medir cuánto tarda PyTorch en entrenar las 20 épocas. |
| 4 | `for epoca in range(1, EPOCAS + 1):` | Recorre las épocas numeradas de forma humana del `1` al `20` (`range(1, 21)`). |
| 5 | `perdida_train, exactitud_train = entrenar_una_epoca(modelo_pytorch, cargador_train)` | Entrena una vuelta entera sobre las 50 000 fotos y recoge pérdida y exactitud de entrenamiento. |
| 6 | `perdida_val, exactitud_val = evaluar_pytorch(modelo_pytorch, cargador_val)` | Evalúa el estado actual de la red sobre las 10 000 fotos de validación (Dropout apagado, sin gradientes). |
| 8 | `historial_pytorch["loss"].append(perdida_train)` | Guarda la pérdida de entrenamiento de esta época al final de la lista. |
| 9 | `historial_pytorch["accuracy"].append(exactitud_train)` | Guarda la exactitud de entrenamiento de esta época. |
| 10 | `historial_pytorch["val_loss"].append(perdida_val)` | Guarda la pérdida de validación de esta época. |
| 11 | `historial_pytorch["val_accuracy"].append(exactitud_val)` | Guarda la exactitud de validación de esta época. |
| 13 | `print("Época", epoca, "/", EPOCAS,` | Imprime el encabezado de la línea de progreso (`Época 1 / 20`, etc.). |
| 14 | `"\| loss:", round(perdida_train, 4), "- accuracy:", round(exactitud_train, 4),` | Muestra la pérdida y exactitud de entrenamiento redondeadas a 4 decimales. |
| 15 | `"\| val_loss:", round(perdida_val, 4), "- val_accuracy:", round(exactitud_val, 4))` | Muestra la pérdida y exactitud de validación en la misma línea para vigilar si empieza a haber [[sobreajuste]]. |
| 16 | `tiempo_pytorch = time.time() - inicio` | Calcula los segundos totales que tardó PyTorch (~38 s en CPU). |
| 17 | `print("Tiempo de entrenamiento PyTorch:", round(tiempo_pytorch, 1), "segundos")` | Imprime el tiempo final redondeado a 1 decimal. |

### Conceptos y generalidades
- **Simetría de diseño**: nombrar las claves de `historial_pytorch` exactamente igual que Keras (`"loss"`, `"accuracy"`, `"val_loss"`, `"val_accuracy"`) evita duplicar código en gráficas y CSVs.
- **Alternancia `train()` → `eval()` en cada época**: notarás que `entrenar_una_epoca` arranca siempre con `modelo.train()` y `evaluar_pytorch` con `modelo.eval()`. Así nunca se queda "pegado" el modo incorrecto de la iteración anterior.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si `entrenar_una_epoca` NO llamara a `modelo.train()` al principio y solo confiáramos en que el modelo nació en modo entrenamiento?**
   La época 1 iría con Dropout encendido, luego `evaluar_pytorch` llamaría a `modelo.eval()` (apagando el Dropout), ¡y desde la época 2 hasta la 20 la red entrenaría **sin Dropout**! Por eso `modelo.train()` debe ir **dentro** de cada época.
2. **¿Qué pasa si intercambiamos el orden y llamamos a `evaluar_pytorch` ANTES de `entrenar_una_epoca`?**
   En la época 1 medirías la validación del modelo completamente virgen (pesos aleatorios, ~10 % de exactitud), y al terminar la época 20 nunca habrías medido la validación tras la última actualización de pesos.

---

## Celda de código #17 — Guardado de modelos entrenados e historiales (Celda 30 del notebook)

### ¿Qué hace esta celda en cristiano?
Persiste en disco (carpeta `salidas/`) los dos modelos ya entrenados y sus historiales de métricas en formato CSV para poder reutilizarlos, inspeccionarlos o auditarlos sin tener que volver a entrenar.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `modelo_keras.save("salidas/modelo_keras.keras")` | Guarda el modelo completo de Keras (arquitectura + los 235 146 pesos + estado del optimizador) en el formato moderno `.keras`. |
| 2 | `torch.save(modelo_pytorch.state_dict(), "salidas/modelo_pytorch.pt")` | Guarda únicamente el `state_dict()` (diccionario `{nombre_capa: tensor_pesos}`), que es la forma oficial recomendada por PyTorch (más ligera y portable que guardar el objeto Python entero con pickle). |
| 4 | `pd.DataFrame(historial_keras.history).to_csv("salidas/historial_keras.csv", index_label="epoca")` | Convierte el diccionario de listas de Keras a tabla y la exporta a CSV nombrando `"epoca"` a la columna de índice (`0..19`). |
| 5 | `pd.DataFrame(historial_pytorch).to_csv("salidas/historial_pytorch.csv", index_label="epoca")` | Exporta de igual forma el historial de PyTorch a CSV. |
| 6 | `print(os.listdir("salidas"))` | Lista los archivos dentro de `salidas/` para comprobar visualmente que se guardaron los 4 ficheros esperados. |

### Conceptos y generalidades
- **Diferencia clave al cargar los modelos después**:
  - En **Keras**: `keras.models.load_model("salidas/modelo_keras.keras")` reconstruye arquitectura + pesos en una sola línea.
  - En **PyTorch**: como guardamos solo `state_dict()`, para cargar hay que instanciar primero `m = RedDNN(TASA_DROPOUT)` y luego hacer `m.load_state_dict(torch.load("salidas/modelo_pytorch.pt"))` y `m.eval()`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si hacemos `torch.save(modelo_pytorch, "salidas/modelo_pytorch.pt")` sin `.state_dict()`?**
   Guardaría el objeto entero usando `pickle` de Python, atándolo al nombre exacto de la clase `RedDNN` y a la estructura de carpetas del código. Si mañana mueves o renombras el archivo, `torch.load` fallaría (además de ser menos seguro). Por eso PyTorch recomienda `state_dict()`.
2. **¿Qué pasa si intentamos cargar el archivo `.pt` de PyTorch dentro de Keras o viceversa?**
   Son formatos incompatibles (cada framework usa su propia serialización de pesos y orden de capas). Para intercambiar modelos entre frameworks en producción se usa un estándar intermedio como **ONNX**.

---

## Celda de código #18 — Curvas de aprendizaje: pérdida y exactitud (Celda 32 del notebook)

### ¿Qué hace esta celda en cristiano?
Dibuja una cuadrícula 2×2 con las [[curvas-de-aprendizaje]] (pérdida y exactitud en entrenamiento vs validación) de Keras arriba y de PyTorch abajo, e imprime en qué época alcanzó cada framework su menor pérdida de validación (`val_loss`).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def graficar_curvas(historial, titulo, ejes):` | Define una función reutilizable que dibuja un par de gráficas (izquierda: pérdida, derecha: exactitud) en los dos ejes recibidos. |
| 2 | `epocas = range(1, len(historial["loss"]) + 1)` | Crea la secuencia `1, 2, ..., 20` para el eje X (así la gráfica empieza en la época 1, no en la 0). |
| 4 | `ejes[0].plot(epocas, historial["loss"], color=COLOR_AZUL, label="Entrenamiento")` | Traza la curva azul de pérdida de entrenamiento en el panel izquierdo (`ejes[0]`). |
| 5 | `ejes[0].plot(epocas, historial["val_loss"], color=COLOR_NARANJA, label="Validación")` | Traza la curva naranja de pérdida de validación encima para comparar si se separan o si validación empieza a subir ([[sobreajuste]]). |
| 6 | `ejes[0].set_title(titulo + " — pérdida")` | Pone el título al subgráfico izquierdo (ej. `"Keras — pérdida"`). |
| 7 | `ejes[0].set_xlabel("Época")` | Etiqueta el eje X del panel izquierdo. |
| 8 | `ejes[0].set_ylabel("Entropía cruzada")` | Etiqueta el eje Y indicando que la métrica es la entropía cruzada. |
| 9 | `ejes[0].legend()` | Muestra la leyenda de colores en el panel izquierdo. |
| 11 | `ejes[1].plot(epocas, historial["accuracy"], color=COLOR_AZUL, label="Entrenamiento")` | Traza la curva azul de exactitud de entrenamiento en el panel derecho (`ejes[1]`). |
| 12 | `ejes[1].plot(epocas, historial["val_accuracy"], color=COLOR_NARANJA, label="Validación")` | Traza la curva naranja de exactitud de validación en el panel derecho. |
| 13 | `ejes[1].set_title(titulo + " — exactitud")` | Pone el título al subgráfico derecho. |
| 14 | `ejes[1].set_xlabel("Época")` | Etiqueta el eje X del panel derecho. |
| 15 | `ejes[1].set_ylabel("Accuracy")` | Etiqueta el eje Y del panel derecho. |
| 16 | `ejes[1].legend()` | Muestra la leyenda en el panel derecho. |
| 19 | `figura, ejes = plt.subplots(2, 2, figsize=(12, 8))` | Crea una matriz de 2 filas × 2 columnas de subgráficos: `ejes[0]` es la fila superior (Keras) y `ejes[1]` es la fila inferior (PyTorch). |
| 20 | `graficar_curvas(historial_keras.history, "Keras", ejes[0])` | Dibuja las curvas de Keras en la fila superior (`ejes[0][0]` y `ejes[0][1]`). |
| 21 | `graficar_curvas(historial_pytorch, "PyTorch", ejes[1])` | Dibuja las curvas de PyTorch en la fila inferior (`ejes[1][0]` y `ejes[1][1]`). |
| 22 | `plt.tight_layout()` | Evita que títulos y etiquetas de las 4 gráficas se superpongan. |
| 23 | `plt.show()` | Renderiza el panel 2×2. |
| 25 | `for nombre, historial in [("Keras", historial_keras.history), ("PyTorch", historial_pytorch)]:` | Recorre los dos historiales en un bucle corto para imprimir su resumen numérico. |
| 26 | `mejor_epoca = int(np.argmin(historial["val_loss"])) + 1` | Encuentra el índice donde `val_loss` fue mínima y suma `+ 1` porque Python empieza a contar en `0` y las épocas empiezan en `1`. |
| 27 | `print(nombre, "\| menor val_loss en la época", mejor_epoca,` | Imprime el framework y en qué época logró su mejor pérdida de validación (16 en Keras, 19 en PyTorch). |
| 28 | `"\| val_loss final:", round(historial["val_loss"][-1], 4),` | `[-1]` accede al último elemento de la lista (la época 20) y redondea `val_loss` a 4 decimales. |
| 29 | `"\| val_accuracy final:", round(historial["val_accuracy"][-1], 4))` | Imprime la exactitud de validación alcanzada en la época 20. |

### Conceptos y generalidades
- **Cómo diagnosticar [[sobreajuste]] y [[subajuste]] en estas curvas**:
  - **[[subajuste]]**: ambas curvas (train y val) quedan con pérdida alta y exactitud baja.
  - **[[sobreajuste]]**: la pérdida de entrenamiento sigue bajando hacia 0, pero la de validación toca fondo y **empieza a subir en forma de U**.
  - **En nuestra práctica**: `val_loss` baja y se aplana en ~0.29–0.30 sin subir claramente; el Dropout 0.3 frena el sobreajuste y 20 épocas es justo un buen punto de parada ([[early-stopping]]).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué en las épocas 1 a 10 la curva de `accuracy` de validación está ENCIMA de la de entrenamiento? ¿Es un bug?**
   ¡No! Pregunta clásica de defensa: en entrenamiento el [[dropout|Dropout]] está **encendido** (30 % de neuronas apagadas) y se promedia la exactitud a lo largo de toda la época mientras los pesos todavía están mejorando; en validación el Dropout está **apagado** y se mide al final de la época con los mejores pesos de ese ciclo.
2. **¿Qué pasa si olvidamos el `+ 1` en `int(np.argmin(historial["val_loss"])) + 1`?**
   Reportaríamos la época desplazada en 1 unidad (ej. diría época `15` en vez de época `16` porque las listas de Python empiezan en índice `0`).
3. **¿Qué pasa si elegimos la mejor época mirando `np.argmax(historial["accuracy"])` (entrenamiento) en vez de `np.argmin(historial["val_loss"])`?**
   Casi siempre te devolvería la última época (20), incluso si el modelo estuviera totalmente sobreajustado desde la época 7, porque en entrenamiento la exactitud casi siempre sube sin parar.

---

## Celda de código #19 — Evaluación final en prueba y reporte de clasificación (Celda 35 del notebook)

### ¿Qué hace esta celda en cristiano?
Usa por primera y única vez el conjunto de prueba (`10 000` fotos intactas) para obtener las probabilidades y clases predichas de Keras y de PyTorch, verifica que las probabilidades de la primera imagen sumen `1.0`, e imprime el reporte completo de precisión, recall y F1 por prenda para ambos frameworks.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `probabilidades_keras = modelo_keras.predict(X_prueba, verbose=0)` | Pasa las 10 000 fotos de prueba por Keras (que apaga Dropout automáticamente) y devuelve una matriz `(10000, 10)` de probabilidades (salen de su capa `softmax`); `verbose=0` oculta la barra de progreso. |
| 2 | `prediccion_keras = probabilidades_keras.argmax(axis=1)` | Para cada fila (`axis=1`, las 10 clases), elige el índice de la probabilidad más alta → vector `(10000,)` con predicciones enteras `0..9`. |
| 4 | `modelo_pytorch.eval()` | Pone PyTorch en modo evaluación (apaga el Dropout) antes de predecir en prueba. |
| 5 | `with torch.no_grad():` | Desactiva autograd para no gastar RAM ni tiempo guardando gradientes durante la inferencia. |
| 6 | `probabilidades_pytorch = modelo_pytorch.predecir_probabilidades(torch.from_numpy(X_prueba)).numpy()` | Convierte `X_prueba` a tensor, llama a nuestro método auxiliar que hace `softmax(forward(x), dim=1)`, y convierte la salida `(10000, 10)` de vuelta a NumPy para usar scikit-learn. |
| 7 | `prediccion_pytorch = probabilidades_pytorch.argmax(axis=1)` | Elige la clase ganadora por cada una de las 10 000 imágenes en PyTorch. |
| 9 | `print("Suma de probabilidades de la primera imagen -> Keras:", round(probabilidades_keras[0].sum(), 4),` | Comprueba que las 10 probabilidades predichas por Keras para la foto 0 suman exactamente `1.0`. |
| 10 | `"\| PyTorch:", round(probabilidades_pytorch[0].sum(), 4))` | Comprueba que las 10 probabilidades de PyTorch (tras `torch.softmax`) también suman `1.0`. |
| 11 | `print()` | Imprime una línea en blanco separadora. |
| 12 | `print("===== Keras — prueba =====")` | Encabezado del reporte de Keras. |
| 13 | `print(classification_report(y_prueba, prediccion_keras, target_names=nombres_clases, digits=3))` | Calcula e imprime precisión, recall, F1-score y soporte para cada una de las 10 prendas + promedios macro y weighted con 3 decimales ([[metricas-de-clasificacion]]). |
| 14 | `print("===== PyTorch — prueba =====")` | Encabezado del reporte de PyTorch. |
| 15 | `print(classification_report(y_prueba, prediccion_pytorch, target_names=nombres_clases, digits=3))` | Imprime exactamente el mismo reporte para PyTorch (ambos dan ~0.883–0.885 de accuracy y F1 macro). |

### Conceptos y generalidades
- **[[metricas-de-clasificacion]] por clase**: aunque la exactitud global es ~88.5 %, mirar el reporte por clase revela dónde sufre la red: **Camisa** tiene el peor F1 (~0.70), mientras que **Pantalón** y **Bolso** superan el 0.97 — exactamente lo que predijimos en la EDA con las imágenes promedio (Celda #8).
- **Integridad del conjunto de prueba**: `X_prueba` nunca tocó `.fit()` ni el bucle de entrenamiento ni sirvió para elegir hiperparámetros; por eso el ~88.5 % es una estimación honesta de generalización.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `axis=0` en vez de `axis=1` en `probabilidades_keras.argmax(axis=0)`?**
   En lugar de elegir la clase ganadora de cada una de las 10 000 imágenes (resultado de tamaño `10000`), buscaría qué imagen tiene la probabilidad más alta en cada una de las 10 columnas (resultado de tamaño `10`), y luego `classification_report` explotaría por tamaños incompatibles (`10000` vs `10`).
2. **¿Qué pasa si en la línea 6 llamamos directamente a `modelo_pytorch(torch.from_numpy(X_prueba))` en vez de `.predecir_probabilidades(...)`?**
   `argmax(axis=1)` daría **exactamente las mismas clases predichas** (el logit mayor es siempre la probabilidad mayor), **pero** la línea 10 (`sum()`) ya NO sumaría `1.0` porque serían logits sin normalizar (podrían sumar `-5.3` o `+18.2`).
3. **¿Qué pasa si olvidamos `modelo_pytorch.eval()` en la línea 4?**
   Aunque la Celda #16 terminó llamando a `evaluar_pytorch` (que ya dejó el modelo en `eval()`), si alguien ejecutara otra celda de entrenamiento o no lo recordara, depender de un estado anterior es frágil; poner `modelo_pytorch.eval()` justo antes de predecir es buena práctica defensiva obligatoria.

---

## Celda de código #20 — Matrices de confusión de Keras y PyTorch (Celda 36 del notebook)

### ¿Qué hace esta celda en cristiano?
Dibuja lado a lado la [[matriz-de-confusion]] de Keras (izquierda) y la de PyTorch (derecha) sobre las 10 000 fotos de prueba, mostrando en filas la prenda real y en columnas la prenda que predijo la red.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `figura, ejes = plt.subplots(1, 2, figsize=(16, 7))` | Crea 1 fila con 2 lienzos grandes (16×7 pulgadas) para que los números de las matrices 10×10 se lean sin amontonarse. |
| 2 | `ConfusionMatrixDisplay.from_predictions(y_prueba, prediccion_keras, display_labels=nombres_clases,` | Calcula la matriz de confusión de Keras y la dibuja poniendo los nombres de las 10 prendas en los ejes. |
| 3 | `cmap="Blues", ax=ejes[0], colorbar=False, xticks_rotation=45)` | Usa tonos azules (más oscuro = más imágenes), la pinta en el panel izquierdo (`ejes[0]`), oculta la barra lateral de color para ahorrar espacio y rota 45° las etiquetas de abajo. |
| 4 | `ejes[0].set_title("Matriz de confusión — Keras (prueba)")` | Pone el título al panel izquierdo. |
| 5 | `ConfusionMatrixDisplay.from_predictions(y_prueba, prediccion_pytorch, display_labels=nombres_clases,` | Calcula y dibuja la matriz de confusión de PyTorch con las mismas etiquetas. |
| 6 | `cmap="Blues", ax=ejes[1], colorbar=False, xticks_rotation=45)` | La pinta en el panel derecho (`ejes[1]`) con el mismo estilo visual para comparar de un vistazo. |
| 7 | `ejes[1].set_title("Matriz de confusión — PyTorch (prueba)")` | Pone el título al panel derecho. |
| 8 | `plt.tight_layout()` | Ajusta márgenes para que los nombres rotados no se corten. |
| 9 | `plt.show()` | Muestra ambas matrices lado a lado. |

### Conceptos y generalidades
- **Cómo leer una [[matriz-de-confusion]] 10×10**:
  - **Diagonal principal** (de arriba-izquierda a abajo-derecha): son los **aciertos** (como hay 1 000 fotos por clase, un `978` en `(Pantalón, Pantalón)` significa 97.8 % de recall en Pantalón).
  - **Fuera de la diagonal**: son los **errores** exactos (fila = realidad, columna = predicción). En ambos frameworks casi todos los números grandes fuera de la diagonal están concentrados en el bloque `Camiseta / Suéter / Abrigo / Camisa`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si invertimos los argumentos y ponemos `from_predictions(prediccion_keras, y_prueba, ...)`?**
   La matriz saldría **transpuesta**: las filas pasarían a ser lo predicho y las columnas lo real, ¡aunque las etiquetas automáticas de scikit-learn seguirían diciendo "True label" en las filas y "Predicted label" en las columnas! Te haría interpretar al revés cada error.

---

## Celda de código #21 — Top 6 confusiones más frecuentes de Keras (Celda 37 del notebook)

### ¿Qué hace esta celda en cristiano?
Extrae en forma numérica todas las casillas fuera de la diagonal de la matriz de confusión de Keras, las ordena de mayor a menor e imprime las 6 confusiones más repetidas (por ejemplo, cuántas Camisas se confundieron con Camisetas o Suéteres).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `matriz_keras = confusion_matrix(y_prueba, prediccion_keras)` | Obtiene la matriz de confusión como un arreglo NumPy `10 × 10` donde `matriz_keras[real, predicha]` es el número de fotos de la clase `real` predichas como `predicha`. |
| 3 | `confusiones = []` | Crea una lista vacía para guardar tuplas `(cantidad, nombre_real, nombre_predicha)`. |
| 4 | `for real in range(NUMERO_CLASES):` | Recorre las 10 filas (clases reales `0..9`). |
| 5 | `for predicha in range(NUMERO_CLASES):` | Recorre las 10 columnas (clases predichas `0..9`). |
| 6 | `if real != predicha:` | Ignora la diagonal principal (`real == predicha`), porque la diagonal son aciertos, no confusiones. |
| 7 | `confusiones.append((matriz_keras[real, predicha], nombres_clases[real], nombres_clases[predicha]))` | Añade la tupla poniendo la **cantidad primero**, para que `.sort()` ordene por cantidad automáticamente. |
| 8 | `confusiones.sort(reverse=True)` | Ordena todas las confusiones de mayor a menor (`reverse=True`) usando el primer elemento de cada tupla (la cantidad). |
| 10 | `print("Las 6 confusiones más frecuentes (Keras):")` | Imprime el encabezado del ranking. |
| 11 | `for cantidad, real, predicha in confusiones[:6]:` | Desempaqueta solo los primeros 6 elementos (`[:6]`) de la lista ya ordenada. |
| 12 | `print(" ", real, "->", predicha, ":", cantidad, "imágenes")` | Muestra cada confusión en formato legible (ej. `Camisa -> Camiseta : ... imágenes`). |

### Conceptos y generalidades
- **Análisis de errores cuantitativo**: pasar de una matriz 10×10 a un "Top 6" permite defender oralmente con cifras exactas que los errores del modelo **no son aleatorios**, sino semánticamente lógicos (prendas de torso superior casi indistinguibles a 28×28 en grises).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `if real != predicha:` (línea 6)?**
   El "Top 6" estaría dominado por los **aciertos** de la diagonal (`Pantalón -> Pantalón : 978 imágenes`, `Bolso -> Bolso : 972`, etc.), en lugar de mostrar errores.
2. **¿Qué pasa si quitamos `reverse=True` en `confusiones.sort()`?**
   Ordenaría de menor a mayor, imprimiendo pares con `0` imágenes (como `Pantalón -> Sandalia : 0 imágenes`), que no aportan nada al análisis de errores.

---

## Celda de código #22 — Inspección visual de los primeros 16 errores de Keras (Celda 38 del notebook)

### ¿Qué hace esta celda en cristiano?
Localiza todas las imágenes de prueba donde Keras se equivocó (~1 170 de 10 000) y muestra las primeras 16 fotos falladas indicando la etiqueta real, la etiqueta predicha y con qué porcentaje de confianza se equivocó la red.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `errores = np.where(prediccion_keras != y_prueba)[0]` | Encuentra los índices de todas las fotos de prueba donde la predicción no coincide con la etiqueta real (`!=`). |
| 2 | `print("Imágenes mal clasificadas por Keras:", len(errores), "de", len(y_prueba))` | Imprime cuántos fallos cometió en total sobre las 10 000 fotos de prueba (~1 170 errores → ~88.3 % de acierto). |
| 4 | `plt.figure(figsize=(12, 5))` | Crea un lienzo ancho de 12×5 pulgadas para mostrar 16 fotitos en 2 filas × 8 columnas. |
| 5 | `for posicion in range(16):` | Recorre las 16 casillas (`0` a `15`). |
| 6 | `indice = errores[posicion]` | Obtiene el índice real dentro de `imagenes_prueba` del error número `posicion`. |
| 7 | `plt.subplot(2, 8, posicion + 1)` | Activa la casilla `posicion + 1` dentro de la rejilla `2 × 8`. |
| 8 | `plt.imshow(imagenes_prueba[indice], cmap="gray")` | Dibuja la foto original 28×28 (`imagenes_prueba`, sin aplanar!) en escala de grises. |
| 9 | `plt.title("Real: " + nombres_clases[y_prueba[indice]] + "\nPred: " + nombres_clases[prediccion_keras[indice]]` | Construye el título en dos líneas (`\n`): arriba la prenda verdadera y abajo lo que predijo Keras. |
| 10 | `+ " (" + str(round(probabilidades_keras[indice].max() * 100)) + "%)", fontsize=8)` | Añade entre paréntesis la confianza de Keras en esa predicción equivocada (`.max() * 100` redondeado a entero, ej. `(76%)`), en letra pequeña `fontsize=8`. |
| 11 | `plt.axis("off")` | Quita los ejes numéricos alrededor de cada fotito. |
| 12 | `plt.suptitle("Primeros 16 errores de Keras en prueba")` | Pone el título global de la galería de fallos. |
| 13 | `plt.tight_layout()` | Ajusta márgenes para que los títulos de dos líneas no choquen con las imágenes. |
| 14 | `plt.show()` | Muestra la figura con los 16 errores. |

### Conceptos y generalidades
- **Inspección cualitativa de errores**: al mirar los 16 fallos con ojos humanos, muchas veces **hasta un humano dudaría** si esa mancha borrosa de 28×28 es una camisa, un suéter o un abrigo. Esto muestra el límite práctico de resolución del dataset y de una DNN que destruye la estructura 2D.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en la línea 8 ponemos `X_prueba[indice]` en lugar de `imagenes_prueba[indice]`?**
   `X_prueba[indice]` está **aplanado** con forma `(784,)` (1D), así que `plt.imshow` lanzaría `TypeError: Invalid shape (784,) for image data`. Para graficarlo habría que volver a hacer `.reshape(28, 28)` o usar directamente `imagenes_prueba[indice]`.
2. **¿Qué pasa si la red se equivoca con confianzas muy altas (ej. 99 %)?**
   Es una señal clásica de **sobreconfianza** (*overconfidence*) típica de redes neuronales entrenadas con `softmax` + entropía cruzada, y suele empeorar cuando hay [[sobreajuste]].

---

## Celda de código #23 — Experimento sistemático: influencia de la arquitectura y del Dropout (Celda 41 del notebook)

### ¿Qué hace esta celda en cristiano?
Construye una "fábrica" de modelos en Keras y compara **5 arquitecturas distintas** (desde una red pequeña de 64 neuronas sin Dropout hasta una red grande `512-256-128` con y sin Dropout `0.3`), entrenándolas con los mismos datos, épocas y semilla, reutilizando el modelo propuesto ya entrenado, recalculando la exactitud de train con `.evaluate()` (Dropout apagado) para medir de forma justa la **brecha train–val**, y guardando toda la tabla en CSV.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def crear_modelo_keras(capas_ocultas, tasa_dropout):` | Define una función fábrica que crea y compila cualquier DNN de Keras dada una lista de tamaños de capas ocultas (ej. `[512, 256, 128]`) y una tasa de Dropout. |
| 2 | `modelo = keras.Sequential()` | Inicia un modelo secuencial vacío al que iremos añadiendo capas con `.add()`. |
| 3 | `modelo.add(keras.Input(shape=(PIXELES,)))` | Añade la capa de entrada para vectores de 784 píxeles. |
| 4 | `for neuronas in capas_ocultas:` | Recorre cada tamaño de capa oculta pedido en la lista `capas_ocultas`. |
| 5 | `modelo.add(layers.Dense(neuronas, activation="relu"))` | Añade una capa densa con ese número de neuronas y activación ReLU. |
| 6 | `if tasa_dropout > 0:` | Comprueba si se pidió Dropout positivo (evita añadir capas inútiles `Dropout(0.0)`). |
| 7 | `modelo.add(layers.Dropout(tasa_dropout))` | Si `tasa_dropout > 0`, añade la capa de Dropout inmediatamente después de esa capa oculta. |
| 8 | `modelo.add(layers.Dense(NUMERO_CLASES, activation="softmax"))` | Añade la capa de salida de 10 neuronas con Softmax. |
| 9 | `modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE),` | Compila el modelo con exactamente el mismo optimizador Adam y `lr=0.001` para aislar el efecto de arquitectura y Dropout. |
| 10 | `loss="categorical_crossentropy", metrics=["accuracy"])` | Fija la misma pérdida y métrica de seguimiento. |
| 11 | `return modelo` | Devuelve el modelo recién construido y listo para entrenar. |
| 14 | `arquitecturas = {` | Define el diccionario con los 5 experimentos: clave = nombre legible, valor = tupla `(lista_capas_ocultas, tasa_dropout)`. |
| 15 | `"Poco profunda (64), sin Dropout": ([64], 0.0),` | Experimento 1: red pequeña de 1 capa oculta (~50 890 parámetros) para probar baja capacidad. |
| 16 | `"256-128, sin Dropout": ([256, 128], 0.0),` | Experimento 2: misma capacidad que la propuesta (235 146 parámetros), pero **sin Dropout** para ver el efecto puro de quitarlo. |
| 17 | `"256-128, Dropout 0.3 (propuesta)": ([256, 128], TASA_DROPOUT),` | Experimento 3: nuestra red propuesta (235 146 parámetros + Dropout 0.3). |
| 18 | `"512-256-128, sin Dropout": ([512, 256, 128], 0.0),` | Experimento 4: red mucho más grande (3 capas ocultas, 567 434 parámetros) sin Dropout → sobreajuste fuerte. |
| 19 | `"512-256-128, Dropout 0.3": ([512, 256, 128], TASA_DROPOUT),` | Experimento 5: la misma red grande de 567 434 parámetros pero protegida con Dropout 0.3. |
| 20 | `}` | Cierra el diccionario `arquitecturas`. |
| 22 | `historiales_arquitecturas = {}` | Diccionario vacío para guardar el diccionario de curvas de cada arquitectura (se usará en la Celda #24). |
| 23 | `filas_resumen = []` | Lista vacía donde iremos agregando una fila (diccionario) por arquitectura para armar la tabla final. |
| 24 | `for nombre in arquitecturas:` | Recorre las 5 arquitecturas definidas una por una. |
| 25 | `capas_ocultas, tasa_dropout = arquitecturas[nombre]` | Desempaqueta la lista de capas ocultas y la tasa de Dropout de la arquitectura actual. |
| 26 | `if nombre == "256-128, Dropout 0.3 (propuesta)":` | Comprueba si toca nuestra arquitectura propuesta... |
| 27 | `modelo = modelo_keras` | ...en cuyo caso reutiliza directamente `modelo_keras` (ya entrenado en la Celda #13) para no perder ~40 segundos entrenando lo mismo dos veces. |
| 28 | `historial = historial_keras.history` | Reutiliza también su diccionario de métricas ya calculado. |
| 29 | `else:` | Para las otras 4 arquitecturas nuevas: |
| 30 | `keras.utils.set_random_seed(SEMILLA)` | Reinicia la semilla a `42` antes de crear y entrenar cada arquitectura para que todas partan con igualdad reproducible. |
| 31 | `modelo = crear_modelo_keras(capas_ocultas, tasa_dropout)` | Construye y compila la nueva red usando la función fábrica. |
| 32 | `historial = modelo.fit(X_train, y_train_one_hot, validation_data=(X_val, y_val_one_hot),` | Entrena el modelo sobre exactamente el mismo `X_train` y valida sobre el mismo `X_val`. |
| 33 | `epochs=EPOCAS, batch_size=TAMANO_LOTE, verbose=0).history` | Corre 20 épocas en silencio (`verbose=0`) y se queda directamente con el diccionario `.history`. |
| 34 | `historiales_arquitecturas[nombre] = historial` | Guarda el historial de esta arquitectura bajo su nombre para graficarlo después. |
| 36 | `perdida_train, exactitud_train = modelo.evaluate(X_train, y_train_one_hot, verbose=0)` | **Paso clave de rigor**: vuelve a evaluar `X_train` con `.evaluate()` (que **apaga el Dropout**) para comparar `accuracy train` y `accuracy val` en igualdad de condiciones. |
| 37 | `filas_resumen.append({` | Empieza a construir la fila de métricas de esta arquitectura. |
| 38 | `"arquitectura": nombre,` | Nombre descriptivo del experimento. |
| 39 | `"parámetros": modelo.count_params(),` | Número exacto de pesos entrenables del modelo (capacidad). |
| 40 | `"accuracy train": round(exactitud_train, 4),` | Exactitud en entrenamiento medida sin Dropout (justa). |
| 41 | `"accuracy val (final)": round(historial["val_accuracy"][-1], 4),` | Exactitud en validación en la época 20. |
| 42 | `"brecha": round(exactitud_train - historial["val_accuracy"][-1], 4),` | Diferencia `train - val`: cuanto mayor sea esta brecha, mayor es el [[sobreajuste]]. |
| 43 | `"val_loss mínima": round(min(historial["val_loss"]), 4),` | Mejor (más baja) pérdida de validación lograda en cualquiera de las 20 épocas. |
| 44 | `"época de val_loss mínima": int(np.argmin(historial["val_loss"])) + 1,` | En qué época (1 a 20) ocurrió ese mínimo (si ocurre en la época 5, indica sobreajuste temprano!). |
| 45 | `"val_loss final": round(historial["val_loss"][-1], 4),` | Pérdida de validación al terminar la época 20 (compararla contra la mínima revela cuánto rebotó hacia arriba por sobreajuste). |
| 46 | `})` | Cierra el diccionario de la fila y el `.append()`. |
| 47 | `print("Listo:", nombre)` | Avisa por consola cada vez que termina una arquitectura para que sepas que el notebook no se colgó. |
| 49 | `tabla_arquitecturas = pd.DataFrame(filas_resumen)` | Convierte las 5 filas en una tabla Pandas ordenada. |
| 50 | `tabla_arquitecturas.to_csv("salidas/comparacion_arquitecturas.csv", index=False)` | Guarda la tabla comparativa en disco sin columna de índice numérico. |
| 51 | `tabla_arquitecturas` | Muestra la tabla completa al final de la celda. |

### Conceptos y generalidades
- **Lección empírica de esta tabla (oro puro para defensa oral)**:
  - Sin Dropout, aumentar parámetros (`64` → `256-128` → `512-256-128`) dispara el **[[sobreajuste]]**: `512-256-128 sin Dropout` alcanza su mínima `val_loss` ya en la **época 5** (`0.309`) y para la época 20 rebota hasta **`0.395`**!
  - Añadir **[[dropout|Dropout 0.3]]** corta la brecha a la mitad (`0.034` → `0.020`) y lleva la `val_loss` a `0.291–0.296` sin rebote.
- **¿Por qué llamar a `modelo.evaluate(X_train, ...)` en la línea 36 en vez de usar `historial["accuracy"][-1]`?** Porque `historial["accuracy"][-1]` se midió **con Dropout encendido** en los modelos con Dropout y **sin Dropout** en los modelos sin Dropout: compararlos habría sido hacer trampa (comparar peras con manzanas). Con `.evaluate()` TODOS se miden sin Dropout.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos la línea 36 y usamos `historial["accuracy"][-1]` para calcular la `brecha`?**
   En los modelos con Dropout 0.3, `accuracy train` saldría artificialmente más baja (incluso menor que `val_accuracy`, dando una brecha negativa engañosa!), ocultando la verdadera diferencia entre lo que memorizó en train y lo que generaliza en val.
2. **¿Qué pasa si ponemos `tasa_dropout = 0.3` también después de la capa de salida (`Dense(10, softmax)`)?**
   ¡Desastre! Apagarías al azar 3 de las 10 clases de salida en cada imagen durante el entrenamiento, haciendo que la suma de probabilidades deje de ser 1 y corrompiendo la entropía cruzada. El Dropout **nunca** va después de la capa de salida.
3. **¿Qué pasa si quitamos `keras.utils.set_random_seed(SEMILLA)` de la línea 30 (dentro del bucle `for`)?**
   Cada arquitectura dependería del estado aleatorio que dejó la arquitectura anterior: si cambiaras el orden del diccionario `arquitecturas`, cambiarían los resultados de cada modelo.
4. **¿Por qué aquí comparamos arquitecturas usando `X_val` y NO `X_prueba`?**
   Para no contaminar el conjunto de prueba ([[fuga-de-informacion]]): elegir la mejor arquitectura es una decisión de modelado, y todas las decisiones de modelado se toman con el [[conjunto-de-validacion]].

---

## Celda de código #24 — Gráficas comparativas de las 5 arquitecturas (Celda 42 del notebook)

### ¿Qué hace esta celda en cristiano?
Superpone en dos gráficos lado a lado las curvas de validación (`val_loss` a la izquierda y `val_accuracy` a la derecha) de las 5 arquitecturas entrenadas en la Celda #23 para visualizar el efecto de la profundidad y del Dropout.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `colores = ["#7f7f7f", "#eb6834", "#2a78d6", "#c0392b", "#27ae60"]` | Lista de 5 colores bien diferenciados (gris, naranja, azul, rojo, verde), uno para cada arquitectura. |
| 3 | `figura, ejes = plt.subplots(1, 2, figsize=(14, 5))` | Crea 1 fila × 2 paneles anchos: `ejes[0]` para `val_loss` y `ejes[1]` para `val_accuracy`. |
| 4 | `posicion = 0` | Índice manual para ir tomando el color `colores[posicion]` en cada vuelta del bucle. |
| 5 | `for nombre in historiales_arquitecturas:` | Recorre las 5 arquitecturas en el mismo orden en que se guardaron. |
| 6 | `historial = historiales_arquitecturas[nombre]` | Recupera el diccionario de métricas de esa arquitectura. |
| 7 | `epocas = range(1, len(historial["val_loss"]) + 1)` | Genera los números de época `1..20` para el eje X. |
| 8 | `ejes[0].plot(epocas, historial["val_loss"], color=colores[posicion], label=nombre)` | Dibuja la curva de pérdida de validación de esa arquitectura en el panel izquierdo. |
| 9 | `ejes[1].plot(epocas, historial["val_accuracy"], color=colores[posicion], label=nombre)` | Dibuja la curva de exactitud de validación de esa arquitectura en el panel derecho. |
| 10 | `posicion = posicion + 1` | Avanza al siguiente color de la lista. |
| 12 | `ejes[0].set_title("Pérdida de validación por arquitectura")` | Título del panel izquierdo. |
| 13 | `ejes[0].set_xlabel("Época")` | Etiqueta X del panel izquierdo. |
| 14 | `ejes[0].set_ylabel("val_loss")` | Etiqueta Y del panel izquierdo. |
| 15 | `ejes[1].set_title("Exactitud de validación por arquitectura")` | Título del panel derecho. |
| 16 | `ejes[1].set_xlabel("Época")` | Etiqueta X del panel derecho. |
| 17 | `ejes[1].set_ylabel("val_accuracy")` | Etiqueta Y del panel derecho. |
| 18 | `ejes[1].legend(fontsize=8)` | Pone la leyenda en el panel derecho (sirve para ambos gráficos porque comparten exactamente los mismos 5 colores) con letra pequeña `8` para no tapar las curvas. |
| 19 | `plt.tight_layout()` | Ajusta márgenes automáticamente. |
| 20 | `plt.show()` | Muestra las dos gráficas comparativas. |

### Conceptos y generalidades
- **Visualización del sobreajuste en `val_loss` vs `val_accuracy`**: esta gráfica enseña algo sutil y súper valorado en exámenes orales — las redes **sin Dropout** (naranja y rojo) tienen una `val_accuracy` aparentemente parecida (~0.895), pero en la gráfica de **`val_loss`** se disparan hacia arriba en picada (0.352 y 0.395) porque cuando se equivocan lo hacen con **exceso de confianza**. Por eso mirar solo `accuracy` engaña y siempre hay que vigilar `val_loss`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si agregamos una 6.ª arquitectura al diccionario `arquitecturas` en la Celda #23 sin añadir un 6.º color a la lista `colores` aquí?**
   En la 6.ª iteración (`posicion = 5`), `colores[5]` lanzaría un `IndexError: list index out of range`.
2. **¿Por qué la `val_loss` de `512-256-128 sin Dropout` sube tanto si su `val_accuracy` casi no baja?**
   Porque `accuracy` solo cuenta si la clase ganadora es correcta o no (le da igual ganar con 51 % que con 99 %), mientras que la entropía cruzada (`val_loss`) castiga con $-\log(p)$: equivocarse con 99 % de seguridad dispara la pérdida al cielo (síntoma típico de [[sobreajuste]]).

---

## Celda de código #25 — Comparación final TensorFlow/Keras vs PyTorch (Celda 45 del notebook)

### ¿Qué hace esta celda en cristiano?
Calcula en qué porcentaje de las 10 000 imágenes de prueba coinciden exactamente Keras y PyTorch (~93.9 %), y arma una tabla resumen comparando ambos frameworks en parámetros, tiempo de entrenamiento, exactitud de validación, exactitud de prueba y F1 macro de prueba.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `coincidencia = (prediccion_keras == prediccion_pytorch).mean()` | Compara elemento a elemento los dos vectores de 10 000 predicciones (genera `True`/`False`, que valen `1`/`0`); `.mean()` da la fracción exacta donde ambos dicen la misma prenda (~0.939). |
| 3 | `tabla_frameworks = pd.DataFrame({` | Crea la tabla comparativa final de 2 filas (Keras y PyTorch). |
| 4 | `"framework": ["TensorFlow / Keras", "PyTorch"],` | Columna con el nombre de cada librería. |
| 5 | `"parámetros": [modelo_keras.count_params(), parametros_pytorch],` | Comprueba que ambos tienen exactamente `235 146` parámetros. |
| 6 | `"tiempo de entrenamiento (s)": [round(tiempo_keras, 1), round(tiempo_pytorch, 1)],` | Compara los segundos que tardó cada uno en entrenar 20 épocas en CPU (~42 s vs ~38 s). |
| 7 | `"accuracy validación (final)": [round(historial_keras.history["val_accuracy"][-1], 4),` | Exactitud de validación de Keras en la época 20. |
| 8 | `round(historial_pytorch["val_accuracy"][-1], 4)],` | Exactitud de validación de PyTorch en la época 20. |
| 9 | `"accuracy prueba": [round(accuracy_score(y_prueba, prediccion_keras), 4),` | Exactitud definitiva de Keras sobre las 10 000 imágenes de prueba (~0.883). |
| 10 | `round(accuracy_score(y_prueba, prediccion_pytorch), 4)],` | Exactitud definitiva de PyTorch sobre prueba (~0.885). |
| 11 | `"F1 macro prueba": [round(f1_score(y_prueba, prediccion_keras, average="macro"), 4),` | F1 macro de Keras en prueba (promedio simple de los 10 F1 de cada clase; al estar balanceado coincide casi exactamente con accuracy). |
| 12 | `round(f1_score(y_prueba, prediccion_pytorch, average="macro"), 4)],` | F1 macro de PyTorch en prueba. |
| 13 | `})` | Cierra el diccionario y `pd.DataFrame`. |
| 14 | `print("Imágenes de prueba en las que ambos modelos predicen lo mismo:", round(coincidencia * 100, 2), "%")` | Imprime el porcentaje de acuerdo entre ambos modelos (~93.9 %). |
| 15 | `tabla_frameworks` | Renderiza la tabla comparativa final en el notebook. |

### Conceptos y generalidades
- **¿Por qué coinciden en el 93.9 % y NO en el 100 % si tienen la misma arquitectura, datos e hiperparámetros?** Porque Keras y PyTorch usan algoritmos de inicialización de pesos y generadores aleatorios distintos (aunque ambos reciban `SEMILLA = 42`), además de barajados y máscaras de Dropout distintas. Cada red converge a un mínimo local ligeramente diferente pero de idéntica calidad (~88.3 % vs ~88.5 %).
- **Equivalencia matemática de frameworks**: elegir Keras o PyTorch no cambia la calidad del modelo; cambia la **ergonomía** (rapidez de prototipado con `.fit()` en Keras vs control fino del bucle en PyTorch).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `average="macro"` por `average="micro"` en `f1_score`?**
   En clasificación multiclase donde cada imagen tiene una sola etiqueta, `F1 micro` es matemáticamente idéntico a `accuracy`. Aquí, además, como las 10 clases están perfectamente balanceadas (1 000 fotos cada una), `macro`, `weighted` y `micro` dan casi el mismo número (~0.883–0.885). Si hubiera [[desbalance-de-clases]], `macro` sería mucho más exigente porque da igual peso a las clases minoritarias.
2. **¿Si promediáramos las probabilidades de Keras y PyTorch (`(probabilidades_keras + probabilidades_pytorch) / 2`), qué pasaría?**
   Formarías un pequeño **ensamble** (*ensemble*): como discrepan en el ~6 % de imágenes difíciles y sus errores no son idénticos, promediar ambos modelos suele subir la exactitud en prueba alrededor de +0.5 % a +1 % gratis.

---

## Cheat-sheet de defensa oral ("¿Qué pasaría si...?")

### Tabla resumen rápida de cambios y consecuencias

| Cambio propuesto por el profesor | ¿Error de código o bug silencioso? | Qué ocurre exactamente |
|---|---|---|
| Quitar `/ 255.0` (dejar píxeles `0..255`) | Bug silencioso | Entradas 255× más grandes → gradientes enormes e inestables, pérdida inicial disparada, peor convergencia. |
| Quitar `.astype("float32")` y dividir entre `255.0` | **Error en PyTorch** | NumPy crea `float64`; ocupa el doble de RAM y PyTorch lanza `RuntimeError` (`Double` vs `Float` de los pesos). |
| Quitar `reshape(-1, 784)` (sin `Flatten`) | **Error inmediato** | Las capas densas (`Dense`/`nn.Linear`) esperan vectores 1D `(N, 784)`, no matrices 2D `(N, 28, 28)`. |
| Cambiar `ReLU` por `None` (lineal) en ocultas | Bug silencioso | Toda la red profunda colapsa matemáticamente a una sola capa lineal → fuerte [[subajuste]]. |
| Cambiar `ReLU` por `Sigmoid` o `Tanh` | Bug silencioso | Saturan en los extremos → [[gradiente-desvaneciente]], entrenamiento más lento. |
| Añadir `Softmax` en `forward` de PyTorch + `nn.CrossEntropyLoss` | **Bug silencioso clásico** | **Doble softmax**: aplasta probabilidades y gradientes, la red aprende mucho peor. |
| Usar `sparse_categorical_crossentropy` en Keras con `y_train_one_hot` | **Error de formas** | `sparse_*` exige etiquetas enteras `(N,)`, no one-hot `(N, 10)`. Con `y_train` entero daría el mismo resultado. |
| Cambiar entropía cruzada por `MSE` en clasificación | Bug silencioso | Gradientes muy débiles ante errores confiados de Softmax → converge más lento y peor. |
| Borrar `optimizador.zero_grad()` en PyTorch | Bug silencioso | Los gradientes se **acumulan** (`+=`) lote tras lote → actualizaciones erráticas / divergencia. |
| Borrar `perdida.backward()` o `optimizador.step()` | Bug silencioso | Los pesos nunca se actualizan → la red no aprende nada y queda en ~10 % (azar). |
| Quitar `modelo.eval()` en validación/prueba | Bug silencioso | El **Dropout sigue encendido** al evaluar → métricas más bajas y aleatorias en cada corrida. |
| Quitar `with torch.no_grad():` en validación/prueba | Penalización recursos | Mismos números, pero construye grafo de gradientes innecesario → más RAM y más lento. |
| Cambiar `Dropout(0.3)` a `0.0` vs `0.8` | Bug silencioso | `0.0` → [[sobreajuste]] temprano (`val_loss` sube tras época 7). `0.8` → red casi ciega, [[subajuste]]. |
| Cambiar `Adam` por `SGD(lr=0.001)` | Bug silencioso | Sin momento ni paso adaptativo avanza lentísimo; en 20 épocas queda muy por debajo del 88 %. |
| Subir `lr` a `0.1` o bajarlo a `1e-6` | Bug silencioso | `0.1` → rebota / diverge (`NaN`). `1e-6` → casi no mueve los pesos en 20 épocas ([[subajuste]]). |
| Poner `shuffle=False` en entrenamiento o `shuffle=True` en prueba | Bug silencioso / grave | En train: lotes sesgados, peor generalización. En prueba: rompe el orden respecto a `y_prueba` si los comparas luego. |
| Quitar `os.environ[...]` antes de `import tensorflow` | Efecto anulado | TensorFlow solo lee esas variables al importarse; después no ocultan logs ni desactivan `oneDNN`. |
| Usar `X_prueba` como `validation_data` | Error metodológico grave | [[fuga-de-informacion]]: ajustas decisiones mirando el examen final y pierdes la evaluación honesta. |

---

### 15 preguntas aleatorias de defensa oral (con respuesta corta lista para decir)

1. **¿Por qué aplanamos cada imagen 28×28 a un vector de 784 números?**
   Porque las capas densas (`Dense` / `nn.Linear`) solo aceptan vectores 1D de características; aplanamos fila tras fila para conectar los 784 píxeles a las 256 neuronas, asumiendo que perdemos la noción espacial 2D (por eso una CNN supera a una DNN).

2. **¿De dónde salen exactamente los 235 146 parámetros de tu red?**
   Cada capa densa tiene `entradas × salidas + salidas` (pesos + sesgos): `784×256 + 256 = 200 960`, más `256×128 + 128 = 32 896`, más `128×10 + 10 = 1 290`. El Dropout no tiene parámetros entrenables. Total: `235 146`.

3. **¿Por qué en Keras pones `activation="softmax"` en la última capa y en PyTorch NO?**
   Porque en PyTorch usamos `nn.CrossEntropyLoss()`, que ya aplica `LogSoftmax + NLLLoss` internamente por estabilidad numérica. Si agregáramos `Softmax` en `forward`, aplicaríamos doble softmax y arruinaríamos los gradientes. Solo aplicamos `torch.softmax` en `predecir_probabilidades()` cuando queremos ver porcentajes humanos.

4. **¿Qué diferencia hay entre `categorical_crossentropy` (Keras) y `nn.CrossEntropyLoss()` (PyTorch)?**
   Matemáticamente minimizan la misma entropía cruzada multiclase, pero `categorical_crossentropy` espera probabilidades (tras Softmax) y etiquetas en **one-hot** `(N, 10)`, mientras que `nn.CrossEntropyLoss` espera **logits** crudos y etiquetas **enteras `long`** `(N,)`.

5. **Dime en orden los 5 pasos del bucle de entrenamiento de PyTorch y qué pasa si olvidas el primero.**
   1) `zero_grad()`, 2) `forward` (`modelo(x)`), 3) calcular `loss`, 4) `loss.backward()`, 5) `optimizador.step()`. Si olvidas `zero_grad()`, PyTorch **suma** los gradientes nuevos a los del lote anterior en vez de reemplazarlos, corrompiendo la dirección del descenso.

6. **¿Para qué sirve poner tanto `modelo.eval()` como `with torch.no_grad():` al validar o probar? ¿No hacen lo mismo?**
   No hacen lo mismo: `modelo.eval()` cambia el comportamiento de capas como el **Dropout** (lo apaga para usar el 100 % de neuronas); `torch.no_grad()` desactiva el motor de derivadas (**autograd**) para no guardar el grafo en memoria y acelerar el cálculo.

7. **En las primeras épocas, tu exactitud de validación es MAYOR que la de entrenamiento. ¿Está mal el código?**
   No, es totalmente normal con Dropout: la exactitud de entrenamiento se mide **con el Dropout encendido** (la red al 70 % de capacidad) y promediada mientras aprende a lo largo de la época; la validación se mide al final de la época y **con el Dropout apagado**.

8. **¿Por qué en la Celda #23 volviste a evaluar `X_train` con `modelo.evaluate()` en vez de leer `historial["accuracy"][-1]`?**
   Porque `historial["accuracy"]` se midió con Dropout encendido solo en los modelos que tenían Dropout; para calcular una **brecha train–val** justa entre modelos con y sin Dropout, `.evaluate()` apaga el Dropout en todos por igual.

9. **¿Cómo sabes que `512-256-128 sin Dropout` sobreajusta si su `val_accuracy` es 0.896, igual que tu modelo propuesto?**
   Por la **`val_loss`**: alcanzó su mínimo (`0.309`) en la época 5 y luego rebotó disparándose hasta `0.395` en la época 20 (y su brecha train–val es mayor). Eso significa que está memorizando y volviéndose demasiado confiada cuando se equivoca.

10. **¿Por qué aquí `accuracy` sí es una métrica válida si en las Prácticas 1 y 2 dijimos que engañaba?**
    Porque en Fashion-MNIST las 10 clases están **perfectamente balanceadas** (exactamente 10 % cada una: 6 000 en train y 1 000 en test), así que adivinar siempre la misma clase solo da 10 %. Aun así reportamos F1 por clase para detectar que **Camisa** (~0.70) es la prenda más difícil.

11. **¿Por qué verificaste duplicados y `.tobytes()` entre entrenamiento y prueba si es un dataset famoso?**
    Para descartar ruido de etiquetas contradictorias y **fuga de información (data leakage)** entre entrenamiento y prueba. Usar un `set()` de `.tobytes()` permitió comprobar las 70 000 imágenes en milisegundos y confirmar 0 duplicados y 0 fugas.

12. **¿Por qué `Keras` y `PyTorch` tienen los mismos 235 146 parámetros y la misma semilla `42`, pero solo coinciden en el 93.9 % de las fotos?**
    Porque cada framework tiene su propio generador aleatorio, inicialización de pesos, orden de barajado de lotes y máscaras de Dropout. Convergen a mínimos distintos pero igual de buenos (~88.3 % vs ~88.5 % en prueba).

13. **¿Qué son `TensorDataset` y `DataLoader` en PyTorch y qué pasa si pongo `shuffle=False` en entrenamiento?**
    `TensorDataset` empareja cada tensor de imagen con su etiqueta; `DataLoader` los reparte en mini-lotes de 128 barajándolos cada época. Si pones `shuffle=False` en entrenamiento, la red ve siempre los mismos lotes en el mismo orden y generaliza peor (y si los datos estuvieran ordenados por clase, colapsaría).

14. **¿Por qué multiplicas `perdida.item() * len(etiquetas)` en el bucle de PyTorch en vez de simplemente sumar `perdida`?**
    Dos razones: `.item()` extrae el número Python y libera el grafo de autograd para evitar fugas de memoria; multiplicar por `len(etiquetas)` pondera correctamente el último mini-lote, que tiene 80 fotos en vez de 128 (`50 000 = 390×128 + 80`).

15. **¿Por qué guardaste PyTorch con `modelo_pytorch.state_dict()` en vez de guardar el objeto `modelo_pytorch` completo?**
    Porque `state_dict()` guarda únicamente el diccionario de tensores de pesos y sesgos, lo cual es más limpio, seguro y portable (no depende con `pickle` de la ruta ni del nombre de clase). Para cargarlo después se instancia `RedDNN` y se llama a `load_state_dict()`.
