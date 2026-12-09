---
titulo: Tutorial desde 0 — TensorFlow y Keras (P3–P5)
tags: [referencia, codigo, tensorflow, keras, defensa]
categoria: referencia
---

# Tutorial desde 0: TensorFlow y Keras (`practica3` – `practica5`)

> **Cómo usar esta guía:** este es un **tutorial desde cero**. No asume que ya sabes qué es TensorFlow, Keras, una época, un lote, una función de pérdida ni un callback. Primero te construye una red neuronal desde 0 paso a paso; después te conecta con el código real de **P3 (Fashion-MNIST)**, **P4 (CIFAR-10 / SVHN)** y **P5 (Jena, IMDB, ICBHI)**, incluye la **Tabla oro Keras ↔ PyTorch**, y cierra con un **⚡ Resumen exprés de 2 minutos**.
> **¿Ya la leíste?** Salta directo al [[#⚡ Resumen exprés (chuleta de 2 minutos antes de entrar)]].

---

## Capítulo 0 — ¿Qué es TensorFlow vs Keras y cómo aprende una red?

- **TensorFlow** es el motor matemático de Google (sabe multiplicar matrices gigantes rápido en CPU/GPU y calcular derivadas automáticamente).
- **Keras** (`from tensorflow import keras`) es el **volante cómodo** encima de TensorFlow: es como conducir un **auto automático** — tú apilas las capas en una lista y le dices "arranca" (`.fit()`), y él hace todos los cambios solo.

**El vocabulario mínimo de Deep Learning en 5 líneas (sin jerga):**
- **Pesos (parámetros):** son las "perillas" numéricas internas de la red que empiezan al azar y se van girando hasta acertar.
- **Función de activación (`relu`, `sigmoid`, `softmax`):** la curva que decide qué señal deja pasar cada neurona (sin activación no lineal como `relu`, apilar 10 capas sería igual a una sola recta).
- **Función de pérdida (`loss`):** la nota que mide **qué tan mal** se equivocó la red (queremos bajarla).
- **Optimizador (`Adam`):** el mecánico que mira la pérdida y gira un poquito las perillas en la dirección correcta (`learning_rate` = qué tan grande es el giro).
- **Lote (`batch_size`) y Época (`epochs`):** si tienes 50 000 fotos y `batch_size=128`, la red mira 128 fotos y ajusta sus perillas; cuando termina de ver las 50 000 fotos una vez completa, completó **1 época**.

---

## Capítulo 1 — Tu primera red neuronal en Keras (desde 0 en 15 líneas)

Así funciona TODO modelo de Keras, siempre en **4 pasos fijos**:

```python
from tensorflow import keras
from tensorflow.keras import layers

# PASO 1: Armar el esqueleto (una fila de capas una detrás de otra = Sequential)
modelo = keras.Sequential([
    keras.Input(shape=(784,)),                 # Puerta de entrada: cada foto aplanada mide 784 (¡coma obligatoria!)
    layers.Dense(256, activation="relu"),      # Capa oculta: 256 neuronas con ReLU
    layers.Dropout(0.3),                       # Apaga 30 % al azar mientras entrena (frena memorización)
    layers.Dense(10, activation="softmax"),    # Salida: 10 probabilidades que suman 1.0
])

# PASO 2: Configurar cómo se mide el error y quién ajusta los pesos (.compile)
modelo.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",           # porque y viene en one-hot (N, 10)
    metrics=["accuracy"],                      # métrica humana para ver en pantalla
)

# PASO 3: Entrenar (.fit hace TODO: baraja, divide en lotes, deriva, ajusta y valida)
historial = modelo.fit(
    X_train, y_train_one_hot,
    validation_data=(X_val, y_val_one_hot),
    epochs=20,
    batch_size=128,
)

# PASO 4: Evaluar y predecir (Keras apaga Dropout solo aquí!)
perdida_test, acc_test = modelo.evaluate(X_prueba, y_prueba_one_hot, verbose=0)
probabilidades = modelo.predict(X_prueba, verbose=0)     # matriz (N, 10)
clases_predichas = probabilidades.argmax(axis=1)         # ganador de cada fila
```

> [!TIP] El gran secreto que diferencia a Keras de PyTorch
> En **Keras** la última capa lleva **`activation="softmax"`** (o `"sigmoid"`) porque las pérdidas esperan **probabilidades listas**, y las fotos van en **NHWC** (`canales al final`). En **PyTorch** es exactamente al revés: la red saca **logits crudos** (sin Softmax) y las fotos van en **NCHW** (`canales en el eje 1`).

---

## Capítulo 2 — Configuración inicial, fotos NHWC y etiquetas `to_categorical`

### 2.1. Variables de entorno y semillas (P3 Celda 2 · P4 Celda 2 · P5 Celda 3)
```python
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"     # calla mensajes ruidosos de C++ — SIEMPRE ANTES de import tensorflow!
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"    # solo P3: exactitud en CPU (en P4 se deja prendido: 3x más rápido!)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEMILLA = 42
keras.utils.set_random_seed(SEMILLA)         # fija Python + NumPy + TF (ojo: NO fija PyTorch!)
```
- **Por qué `os.environ` va ANTES de `import tensorflow`:** TensorFlow lee esas banderas justo en el segundo en que se importa; ponerlas después no hace nada.
- **Por qué apagaste `oneDNN` en P3 y lo dejaste en P4:** P3 era una DNN rápida y querías determinismo exacto; P4 era una CNN pesada y `oneDNN` aceleró ~3× en CPU (`185 s` Keras vs `582 s` PyTorch en CIFAR-10).
- **Descarga con caché (P5 Celda 8, Jena):** `keras.utils.get_file("jena_climate_2009_2016.csv.zip", url, cache_dir=DIR_DATOS, cache_subdir="jena")`.

### 2.2. Formato de imágenes: NHWC vs NCHW (P4 Celdas 4 y 34)
- **Keras y Matplotlib** leen fotos como **NHWC** `(N, Alto, Ancho, Canales)` → en CIFAR-10 `(50000, 32, 32, 3)`.
- **PyTorch** exige **NCHW** `(N, Canales, Alto, Ancho)` → `(50000, 3, 32, 32)`.
- Para convertir entre ambos usa **`.transpose(...)` + `np.ascontiguousarray(...)`** (`(0, 2, 3, 1)` para NCHW→NHWC en SVHN P4; `(0, 3, 1, 2)` para NHWC→NCHW). **Jamás `.reshape`**, porque revuelve los colores R, G y B sin dar error.

### 2.3. `keras.utils.to_categorical(y, num_classes)` — cuándo SÍ y cuándo NO
Convierte un entero como `3` en un vector *one-hot* `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`:
- **SÍ se usa** con `loss="categorical_crossentropy"` (P3 Fashion-MNIST y P4 CIFAR-10/SVHN).
- **NO hace falta** en los 3 casos de P5:
  1. Multiclase con `loss="sparse_categorical_crossentropy"` → pasas enteros `0..3` directo (P5 ICBHI; matemáticamente idéntico, ahorra RAM).
  2. Binaria con `loss="binary_crossentropy"` → pasas `0` o `1` (P5 IMDB).
  3. Regresión con `loss="mse"` → pasas números continuos (P5 Jena).

---

## Capítulo 3 — Dos formas de armar modelos y contar parámetros sin memorizar

### 3.1. `keras.Sequential` (fila recta) vs API Funcional `keras.Model` (sacar cables)
- **`keras.Sequential([...])`** (usado en el 100 % de los entrenamientos de P3–P5): vagones en fila.
  - Siempre arranca con **`keras.Input(shape=...)`** (nunca con `batch_size`; con coma en 1D `(784,)`). En Keras 3 pasar `input_shape=` dentro de `Dense` está deprecado.
  - **Detalle clave:** `keras.Input` NO cuenta como capa en `modelo.layers`, así que `modelo.layers[0]` ya es tu primera `Dense`/`Conv2D`/`Embedding`.
- **API Funcional `keras.Model(inputs=..., outputs=...)`** (P4 Celda 66): sirve para grafos con ramificaciones o para **cortar un modelo entrenado y espiar una capa intermedia** (ver los 32 mapas de `Conv1`):
  ```python
  extractor = keras.Model(inputs=cnn_keras_cifar.inputs, outputs=cnn_keras_cifar.layers[0].output)
  mapas = extractor.predict(datos_cifar["X_prueba"][0:1], verbose=0)[0]   # [0:1] conserva eje de lote (1, 32, 32, 3)
  ```

### 3.2. Leer `modelo.summary()` y contar parámetros **por puro sentido común**
- **`None` en `Output Shape`** (ej. `(None, 16, 16, 32)`): es el `batch_size`, dejado abierto para aceptar `128`, `1000` o `1`.
- **Regla única para deducir TODOS los conteos:** *"¿Cuántas perillas (entradas + 1 sesgo) tiene cada unidad de salida, multiplicado por cuántas salidas hay?"*

| Capa | Sentido común (sin memorizar) | Fórmula | Ejemplo real de tus notebooks |
|---|---|---|---|
| `Dense(out)` | Cada neurona mira todas las `in` entradas + 1 sesgo → `× out`. | $(\text{in} + 1) \times \text{out}$ | **P3 DNN:** $(784+1)\cdot 256 + (256+1)\cdot 128 + (128+1)\cdot 10 = \mathbf{235\,146}$ |
| `Conv2D(F, K)` | Cada filtro es un cubito $K_h \times K_w \times C_{\text{in}}$ + 1 sesgo → `× F`. *(Padding no suma pesos!)* | $(K_h \cdot K_w \cdot C_{\text{in}} + 1) \times F$ | **P4 CNN:** `Conv1 (27+1)*32=896`, `Conv2 18 496`, `Conv3 73 856`, `Dense1 262 272`, `Out 1 290` → **356 810** |
| `Embedding(V, D)` | Tabla Excel de `V` palabras × `D` números (sin sesgo). | $V \times D$ | **P5 IMDB:** $20\,000 \times 64 = \mathbf{1\,280\,000}$ (>97 % de la red) |
| `SimpleRNN(U)` | Como `Dense(U)`, recibiendo entrada `D_in` + su memoria `U` + 1 sesgo. | $(D_{\text{in}} + U + 1) \times U$ | **P5 Jena ($19, 64$):** $(19+64+1)\cdot 64 = 5\,376$ (+ `65` = **5 441**) |
| `LSTM(U)` | **4** bloques tipo RNN por dentro → `4 × SimpleRNN`. | $4 \times (D_{\text{in}} + U + 1) \times U$ | **P5 Jena:** $4\times 5\,376 + 65 = \mathbf{21\,569}$ |
| `GRU(U)` | **3** bloques por dentro (`+2` sesgos por `reset_after=True` de cuDNN, igualando a PyTorch). | $3 \times (D_{\text{in}} + U + 2) \times U$ | **P5 Jena:** $3\times (19+64+2)\cdot 64 + 65 = \mathbf{16\,385}$ |
| `Dropout` / `Flatten` / `MaxPooling2D` | No aprenden pesos. | **$0$** | Siempre `0`. |

---

## Capítulo 4 — Catálogo de capas reales que usaste en P3–P5

| Capa | Qué hace en cristiano | Forma (`Entrada → Salida`) | Dónde la usas | Trampa típica |
|---|---|---|---|---|
| `layers.Dense` | Conecta todo con todo. | `(N, D_in) → (N, units)` | P3, P4, P5 | Poner `"relu"`/`"sigmoid"` en regresión (P5 Jena) corta negativos o encierra en `[0, 1]`. |
| `layers.Dropout` | Apaga `%` neuronas al azar entrenando (se apaga solo en `.evaluate`/`.predict`). | Sin cambio | P3 (`0.3`), P4 (`0.25`/`0.5`), P5 (`0.3`) | Creer que sigue prendido al evaluar. |
| `layers.Flatten` | Aplasta cubo `(H, W, C)` a tira 1D para `Dense`. | `(N, 4, 4, 128) → (N, 2048)` | P4 | Olvidarlo deja salida 4D. |
| `layers.Conv2D` | Desliza `filters` lupas `K×K` buscando bordes y formas. | `(N, H, W, C) → (N, H', W', F)` | P4 (`32→64→128`, `same`) | `"valid"` encoge `K-1` cada vez (`32→30`); `"same"` conserva `H, W`. |
| `layers.MaxPooling2D` | Resume bloques `2×2` con el máximo (parte `H, W` a la mitad). | `(N, H, W, C) → (N, H//2, W//2, C)` | P4 (`32→16→8→4`) | `0` pesos; en mapa impar descarta borde (`3×3 → 1×1`). |
| `layers.Embedding` | Cambia ID de palabra por vector entrenable. | `(N, T) → (N, T, D)` | P5 IMDB (`20000, 64`) | Pasar `(250, 1)` en vez de `(250,)` devuelve 4D y rompe la RNN. |
| `SimpleRNN` / `LSTM` / `GRU` | Lee secuencias paso a paso arrastrando memoria (`LSTM` 4×, `GRU` 3×). | `(N, T, D) → (N, U)` *(si `return_sequences=False`)* | P5 (Jena, IMDB, ICBHI) | `return_sequences=True` devuelve `(N, T, U)` y solo va si apilas otra RNN encima. Usamos **pre-padding** (ceros al inicio), por eso `mask_zero=False` funciona sin borrar el último estado. |

---

## Capítulo 5 — Entrenamiento serio: `.compile()`, `.fit()`, `EarlyStopping` y curvas

### 5.1. Tabla obligatoria: última capa ↔ `loss` ↔ formato de `y`
| Tarea (Dónde) | Última `Dense` | `loss` en `.compile()` | Formato de `y` | Métrica |
|---|---|---|---|---|
| **Multiclase one-hot** (P3, P4) | `Dense(10, "softmax")` | `"categorical_crossentropy"` | One-hot `(N, 10)` | `["accuracy"]` |
| **Multiclase enteros** (P5 ICBHI) | `Dense(4, "softmax")` | `"sparse_categorical_crossentropy"` | Enteros `0..3` `(N,)` | `["accuracy"]` |
| **Binaria** (P5 IMDB) | `Dense(1, "sigmoid")` | `"binary_crossentropy"` | `0` o `1` `(N,)` | `["accuracy"]` |
| **Regresión** (P5 Jena) | `Dense(1, None)` | `"mse"` *(o `"mae"`)* | Flotantes `(N,)` | `["mae"]` |

### 5.2. `clipnorm`, `EarlyStopping`, `class_weight` y `historial.history` (P5 Celda 6)
```python
optimizer = keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)  # clipnorm frena gradientes explosivos en RNNs

parada = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,                  # espera 5 épocas sin récord nuevo antes de parar
    restore_best_weights=True,   # ¡OBLIGATORIO! rebobina a la mejor época en vez de quedarse con la última mala
)
historial = modelo.fit(
    X_train, y_train, validation_data=(X_val, y_val),
    epochs=epocas, batch_size=128,
    class_weight=pesos_clases,   # P5 ICBHI: solo pondera train_loss, nunca val_loss
    callbacks=[parada], verbose=0,
)
mejor_epoca = int(np.argmin(historial.history["val_loss"])) + 1
```
- **¿Por qué en `.fit()` suele verse `train_accuracy < val_accuracy` al principio?** No es fuga: en train el `Dropout` está encendido y se promedia desde el lote 1 (cuando los pesos eran peores); en val está apagado y se evalúa al final. Para medir la brecha real `train - val` se llama `modelo.evaluate(X_train, ...)` (P3 Celda 41, P4 Celda 55).

---

## Capítulo 6 — Predicción, inspección de filtros, `tf.nn` y guardado `.keras`

```python
# Convertir salida de .predict() -> predicción final
pred_multi = modelo.predict(X, batch_size=1000, verbose=0).argmax(axis=1)          # multiclase (N, C) -> (N,)
pred_bin   = (modelo.predict(X, batch_size=1000, verbose=0)[:, 0] > 0.5).astype(int)  # binaria
pred_reg   = modelo.predict(X, batch_size=1000, verbose=0)[:, 0]                   # ¡[:, 0] evita broadcasting (N, N)!

# Inspeccionar los 32 filtros de Conv1 (P4 Celda 66)
pesos_conv1, sesgos_conv1 = cnn_keras_cifar.layers[0].get_weights()   # (3, 3, 3, 32) = (Kh, Kw, C_in, C_out)
# Para dibujar con imshow, reescalar Min-Max a [0, 1] porque hay pesos negativos

# Bajo nivel para verificar convolución manual con error 0.0 (P4 Celda 30)
# Ojo: en tf.nn.* el padding va en MAYÚSCULAS ("VALID" / "SAME"), en layers.Conv2D en minúsculas ("valid" / "same")
conv_tf = tf.nn.conv2d(entrada_tf, kernel_tf, strides=1, padding="VALID") + sesgo
pool_tf = tf.nn.max_pool(tf.nn.relu(conv_tf), ksize=2, strides=2, padding="VALID")

# Guardado todo-en-uno (.keras guarda arquitectura + pesos + compile; no necesitas redefinir la clase!)
modelo.save("salidas/cnn_keras_cifar10.keras")
modelo_cargado = keras.models.load_model("salidas/cnn_keras_cifar10.keras")
```

---

## Capítulo 7 — TABLA ORO: Equivalencias directas TensorFlow/Keras ↔ PyTorch

> *Pregunta favorita del profe: "¿Cómo harías esta misma línea en el otro framework?"*

| # | Operación | TensorFlow / Keras | PyTorch | Diferencia crítica |
|---|---|---|---|---|
| 1 | **Semilla** | `keras.utils.set_random_seed(42)` | `torch.manual_seed(42)` *(+ numpy)* | Keras fija Python+NumPy+TF; PyTorch solo PyTorch. |
| 2 | **Ejes imagen** | **NHWC** `(N, H, W, C)` | **NCHW** `(N, C, H, W)` | Al revés: `.transpose(0, 3, 1, 2)` + `ascontiguousarray`. |
| 3 | **Ejes kernel Conv2D** | `(Kh, Kw, C_in, C_out)` | `(C_out, C_in, Kh, Kw)` | `layers[0].get_weights()[0]` vs `conv1.weight`. |
| 4 | **Definir modelo** | `keras.Sequential([...])` | `class Red(nn.Module): __init__/forward` | Keras deduce entradas solo; PyTorch las pide explícitas. |
| 5 | **Densa + ReLU** | `layers.Dense(256, "relu")` | `nn.Linear(784, 256)` + `nn.ReLU()` | En PyTorch la activación va aparte en `forward`. |
| 6 | **Conv2D `same` ($K=3$)** | `Conv2D(32, 3, padding="same", activation="relu")` | `nn.Conv2d(3, 32, 3, padding=1)` + `nn.ReLU()` | Con $K=3$, `"same"` equivale a `padding=1`. |
| 7 | **MaxPool 2×2** | `layers.MaxPooling2D(2)` | `nn.MaxPool2d(2)` | En ambos `stride` por defecto = `kernel_size`. |
| 8 | **Aplanar** | `layers.Flatten()` | `nn.Flatten()` | En PyTorch calculas a mano `nn.Linear(128 * 4 * 4, 128)`. |
| 9 | **Dropout** | `layers.Dropout(0.3)` | `nn.Dropout(0.3)` | Mismo `rate` (*inverted dropout*). |
| 10 | **Embedding** | `layers.Embedding(20000, 64)` | `nn.Embedding(20000, 64)` | PyTorch exige índices `int64` (`.long()`). |
| 11 | **Recurrente** | `SimpleRNN` / `LSTM` / `GRU(64)` | `nn.RNN` / `LSTM` / `GRU(in, 64, batch_first=True)` | Sin `batch_first=True`, PyTorch espera `(T, N, D)`. |
| 12 | **Último estado** | Defecto (`return_sequences=False`) | `salidas, _ = self.rec(x)` → `salidas[:, -1, :]` | PyTorch siempre devuelve todos los pasos + estado final. |
| 13 | **Multiclase** | `Dense(C, "softmax")` + `(sparse_)categorical_crossentropy` | `nn.Linear(U, C)` **sin Softmax** + `nn.CrossEntropyLoss()` | Poner Softmax en PyTorch causa **doble softmax**. |
| 14 | **Binaria** | `Dense(1, "sigmoid")` + `"binary_crossentropy"` | `nn.Linear(U, 1)` **sin Sigmoid** + `.squeeze(1)` + `BCEWithLogitsLoss()` | Fusionada por estabilidad numérica. |
| 15 | **Regresión** | `Dense(1, None)` + `"mse"` | `nn.Linear(U, 1)` + `.squeeze(1)` + `nn.MSELoss()` | Sin `.squeeze(1)` hace broadcasting `(N, N)`. |
| 16 | **Clip gradiente** | `Adam(..., clipnorm=1.0)` | `clip_grad_norm_(params, 1.0)` entre `backward` y `step` | Manual en PyTorch. |
| 17 | **Entrenamiento** | `modelo.fit(...)` | `DataLoader` + 5 pasos (`zero_grad` → `forward` → `loss` → `backward` → `step`) | En PyTorch olvidar `zero_grad()` acumula gradientes. |
| 18 | **Pesos de clase** | `class_weight=dict` en `.fit()` | `CrossEntropyLoss(weight=tensor)` solo en train | Ambos dejan `val_loss` sin ponderar. |
| 19 | **Early Stopping** | `EarlyStopping(..., restore_best_weights=True)` | Manual + `copy.deepcopy(modelo.state_dict())` | Sin `deepcopy` las referencias se sobrescriben. |
| 20 | **Evaluar / Predecir** | `.evaluate(...)` / `.predict(...)` | `modelo.eval()` + `with torch.no_grad():` | En PyTorch van **los dos** (`eval` + `no_grad`). |
| 21 | **Guardar / Cargar** | `.save("x.keras")` / `load_model("x.keras")` | `torch.save(m.state_dict(), "x.pt")` / instanciar + `load_state_dict` | `.keras` guarda todo; `.pt` guarda solo pesos. |

---

## Capítulo 8 — Simulador de 12 preguntas relámpago

1. **`os.environ[...]` debajo de `import tensorflow`:** no hace nada, TF los lee al importarse.
2. **`categorical` vs `sparse_categorical`:** misma matemática; `categorical` exige one-hot `(N, C)` y `sparse` enteros `0..C-1` `(N,)` (ahorra RAM).
3. **Cambiar a `sparse` dejando `y_train_one_hot`:** `ValueError` por dimensiones incompatibles.
4. **`None` en `Output Shape`:** es el `batch_size` dinámico (`128`, `1000` o `1`).
5. **Parámetros de `Conv2D(32, 3, padding="same")` sobre `(32, 32, 3)`:** `(3×3×3 + 1) × 32 = 896` (padding no suma pesos).
6. **Por qué `layers[0]` es `Conv2D` y no `keras.Input`:** `Input` es simbólico, no cuenta como capa en `layers`.
7. **Por qué `X_prueba[0:1]` y no `[0]` en `.predict()`:** `[0]` queda 3D y falla; `[0:1]` mantiene el lote 4D `(1, 32, 32, 3)`.
8. **Por qué `val_accuracy > train_accuracy` en P3/P4:** Dropout prendido y promediado en train vs apagado al final en val; con `.evaluate(X_train)` train sí gana (`0.9165 vs 0.8963` P3; `0.8011 vs 0.7418` P4).
9. **`return_sequences=True` sin otra RNN:** devuelve 3D `(N, T, 64)` y choca contra `y` (1 etiqueta por secuencia).
10. **Pre-padding en P5 IMDB/ICBHI:** porque `return_sequences=False` toma el último paso sin máscara; con post-padding leería ceros.
11. **`restore_best_weights=True`:** rebobina a la mejor `val_loss` en vez de quedarse con la última época empeorada.
12. **Por qué `SimpleRNN` Keras (`0.8311`) venció a PyTorch (`0.7961`) en IMDB y por qué PyTorch tenía +64 params:** Keras usa inicialización **ortogonal** (conserva mejor el gradiente en 250 pasos vs uniforme) y PyTorch guarda 2 sesgos (`bias_ih` + `bias_hh`, +64 params) frente a 1 en Keras.

---

## ⚡ Resumen exprés (chuleta de 2 minutos antes de entrar)

- **Flujo en 4 pasos:** `Sequential([keras.Input(...), ...])` → `.compile(optimizer, loss, metrics)` → `.fit(..., callbacks=[EarlyStopping(..., restore_best_weights=True)])` → `.evaluate()` / `.predict()`.
- **Ejes e inicio:** `os.environ[...]` **antes** de `import tensorflow`; imágenes en **NHWC `(N, H, W, C)`**; `set_random_seed` no fija PyTorch.
- **Pérdidas:** `softmax` + `categorical_crossentropy` (one-hot) o `sparse_categorical_crossentropy` (enteros); `sigmoid` + `binary_crossentropy`; lineal + `mse` (y aplana `.predict()[:, 0]`).
- **Parámetros sin memorizar:** `Dense` `(in+1)·out` · `Conv2D` `(Kh·Kw·Cin+1)·F` · `Embedding` `V·D` · `SimpleRNN` `(D+U+1)·U` · `LSTM` `4×` · `GRU` `3×` (con `+2`).
- **Detalles de oro:** `clipnorm=1.0` en `Adam` para RNNs; `return_sequences=True` solo si apilas otra RNN; `train_acc < val_acc` es por Dropout (mide brecha justa con `.evaluate(X_train)`); `.keras` guarda arquitectura + pesos juntos.
