---
titulo: Referencia rápida de código — TensorFlow y Keras (P3–P5)
tags: [referencia, codigo, tensorflow, keras, defensa]
categoria: referencia
---

# Referencia rápida de código — TensorFlow y Keras (`practica3` – `practica5`)

> **Uso en defensa oral:** chuleta directa del código real de [[practica3/GUIA_DEFENSA|P3 (DNN Fashion-MNIST)]], [[practica4/GUIA_DEFENSA|P4 (CNN CIFAR-10 / SVHN)]] y [[practica5/GUIA_DEFENSA|P5 (RNN / LSTM / GRU en Jena, IMDB e ICBHI)]], con tabla de equivalencias **TensorFlow/Keras ↔ PyTorch**.

---

## 1. Los 10 mandamientos de TensorFlow/Keras (para no fallar una pregunta básica)

1. **`os.environ[...]` va ANTES de `import tensorflow`**: TensorFlow lee `TF_CPP_MIN_LOG_LEVEL` y `TF_ENABLE_ONEDNN_OPTS` al importarse; ponerlos después no hace absolutamente nada.
2. **Imágenes siempre en NHWC `(N, H, W, C)`**: los canales RGB van al **final** (al revés que PyTorch, que exige NCHW `(N, C, H, W)`).
3. **`categorical_crossentropy` ≠ `sparse_categorical_crossentropy`**: la primera exige etiquetas **one-hot** `(N, C)` (P3 y P4); la segunda exige **enteros** `0..C-1` `(N,)` (P5 ICBHI). Si los mezclas, lanza `ValueError`.
4. **`activation="softmax"` SÍ va en la última capa**: a diferencia de PyTorch (que devuelve *logits* a `nn.CrossEntropyLoss`), en Keras la última `Dense` lleva `"softmax"` (multiclase) o `"sigmoid"` (binaria) porque las pérdidas por defecto esperan probabilidades (`from_logits=False`).
5. **`.compile()` + `.fit()` automatizan los 5 pasos**: en Keras no escribes `zero_grad`, `forward`, `loss`, `backward` ni `step`, ni el barajado ni la validación por época; todo ocurre dentro de `.fit()`.
6. **`.evaluate()` y `.predict()` apagan `Dropout` automáticamente**: pero el `accuracy` de train que imprime `.fit()` sí se calcula con Dropout encendido; para medir la brecha real `train - val` debes llamar a `modelo.evaluate(X_train, ...)`.
7. **`return_sequences=False` (defecto) vs `True`**: `False` entrega solo el último estado oculto `(N, U)` (P5); `True` devuelve toda la secuencia `(N, T, U)` y es **obligatorio** si apilas otra capa recurrente encima.
8. **`clipnorm=1.0` dentro de `Adam(...)` evita gradientes explosivos**: si la norma L2 del gradiente pasa de `1.0` en secuencias largas (48, 157 o 250 pasos en P5), lo reescala sin cambiar su dirección.
9. **`restore_best_weights=True` en `EarlyStopping` es obligatorio**: sin él, al detenerse tras `patience` épocas malas, el modelo se queda con los pesos **peores** de la última época en vez de los de la mejor `val_loss`.
10. **`keras.utils.set_random_seed(SEMILLA)` NO fija PyTorch**: fija Python, NumPy y TensorFlow a la vez, pero PyTorch necesita `torch.manual_seed(SEMILLA)` aparte.

---

## 2. Configuración, reproducibilidad y formato de datos

### Entorno y semillas (P3 Celda 2 · P4 Celda 2 · P5 Celda 3)
```python
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"     # oculta INFO/WARNING de C++ (ANTES de importar TF)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"    # solo en P3: determinismo CPU (omitido en P4 por velocidad)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEMILLA = 42
keras.utils.set_random_seed(SEMILLA)         # fija random, numpy y tensorflow en una sola llamada
```
- **Por qué en P3 pusiste `TF_ENABLE_ONEDNN_OPTS = "0"` y en P4 NO:** en P3 (DNN rápida) priorizaste reproducibilidad exacta en CPU; en P4 (CNN pesada) dejar `oneDNN` activado acelera las convoluciones en CPU ~3× (`185 s` Keras vs `582 s` PyTorch en CIFAR-10).
- **Descarga con caché en Keras (P5 Celda 8, Jena):** `keras.utils.get_file("jena_climate_2009_2016.csv.zip", url, cache_dir=DIR_DATOS, cache_subdir="jena")`.

### Convención de ejes: NHWC vs NCHW (P4 Celdas 4 y 34)
| Framework / Herramienta | Formato | Ejemplo CIFAR-10 / SVHN | Conversión desde el otro formato |
|---|---|---|---|
| **TensorFlow / Keras / Matplotlib** | **NHWC** `(N, H, W, C)` | `(50000, 32, 32, 3)` | Desde NCHW: `np.ascontiguousarray(x.transpose(0, 2, 3, 1))` (SVHN en P4) |
| **PyTorch** | **NCHW** `(N, C, H, W)` | `(50000, 3, 32, 32)` | Desde NHWC: `np.ascontiguousarray(x.transpose(0, 3, 1, 2))` (P4 Celda 34) |

> **Trampa mortal:** usar `.reshape(-1, 32, 32, 3)` en vez de `.transpose(0, 2, 3, 1)` **no da error**, pero mezcla los canales R, G y B y destruye por completo la imagen. `np.ascontiguousarray(...)` garantiza memoria contigua tras la vista transpuesta.

### `keras.utils.to_categorical(y, num_classes)` — cuándo SÍ y cuándo NO
```python
# P3 (Celda 19) y P4 (Celda 34): etiquetas enteras (N,) -> matriz one-hot (N, 10) float32
y_train_one_hot = keras.utils.to_categorical(y_train, NUMERO_CLASES)
```
- **SÍ se usa** cuando compilas con `loss="categorical_crossentropy"` (P3 Fashion-MNIST y P4 CIFAR-10/SVHN).
- **NO hace falta** en tres casos (todos usados en P5):
  1. Multiclase con `loss="sparse_categorical_crossentropy"` → pasas `y` como enteros `0..3` (P5 ICBHI).
  2. Clasificación binaria con `loss="binary_crossentropy"` → pasas `y` como `0` o `1` (P5 IMDB).
  3. Regresión con `loss="mse"` → pasas `y` como flotantes continuos (P5 Jena).

---

## 3. Dos formas de construir modelos en Keras

### A. `keras.Sequential` — cadena lineal de capas (P3, P4 y P5)
Se usa en el 100 % de los entrenamientos de P3–P5 (pasando una lista `[...]` o usando `modelo.add(...)` en bucles como en P3 Celda 41):
```python
# P4 (Celda 38) — lista de capas empezando por keras.Input
modelo = keras.Sequential([
    keras.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
    layers.MaxPooling2D(pool_size=2),
    layers.Dropout(0.25),
    # ... resto de bloques ...
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"),
])
```
- **¿Por qué `keras.Input(shape=...)` primero y NO `input_shape=...` dentro de `Dense`/`Conv2D`?**
  1. En Keras 3 pasar `input_shape` a una capa lanza un `UserWarning` (deprecado).
  2. Permite construir los pesos de inmediato (puedes llamar a `modelo.summary()` antes de `.fit()`).
  3. **Ojo en `shape`:** nunca incluyas el tamaño de lote; para 1D pon la coma de tupla `keras.Input(shape=(784,))` o `shape=(250,)`.
  4. **Trampa:** `keras.Input` **NO** cuenta dentro de `modelo.layers`, así que `modelo.layers[0]` es la primera `Dense`/`Conv2D`/`Embedding`.

### B. API Funcional `keras.Model(inputs=..., outputs=...)` — submodelos y grafos (P4 Celda 66)
Necesaria cuando hay múltiples entradas/salidas, conexiones residuales o cuando quieres **cortar un modelo entrenado para leer activaciones intermedias** (exactamente lo que haces en P4 para ver los 32 mapas de características de `Conv1`):
```python
# P4 (Celda 66) — extraer los 32 mapas de activación tras la primera Conv2D
extractor = keras.Model(
    inputs=cnn_keras_cifar.inputs,
    outputs=cnn_keras_cifar.layers[0].output,
)
mapas = extractor.predict(datos_cifar["X_prueba"][0:1], verbose=0)[0]   # (32, 32, 32)
```
> Nota `[0:1]` en vez de `[0]`: mantiene el eje de lote `(1, 32, 32, 3)` que exige `.predict()`, y el `[0]` final extrae el cubo `(32, 32, 32)` de esa única imagen.

### C. Leer `modelo.summary()` y calcular parámetros a mano
- **`None` en `Output Shape`** (ej. `(None, 16, 16, 32)` o `(None, 256)`): representa el **tamaño de lote (`batch_size`)**, que es dinámico (`128` en train, `1000` en evaluación o `1` en inferencia individual).
- **`modelo.count_params()`**: devuelve el entero total de parámetros.

| Capa | Fórmula exacta de parámetros | Ejemplo real de tus notebooks |
|---|---|---|
| `Dense(out)` | $(\text{in} + 1) \times \text{out}$ | **P3 DNN:** $(784+1)\cdot 256 + (256+1)\cdot 128 + (128+1)\cdot 10 = 200\,960 + 32\,896 + 1\,290 = \mathbf{235\,146}$ |
| `Conv2D(F, K)` | $(K_h \cdot K_w \cdot C_{\text{in}} + 1) \times F$ | **P4 CNN:** Conv1 $(3\cdot 3\cdot 3+1)\cdot 32 = 896$; Conv2 $(9\cdot 32+1)\cdot 64 = 18\,496$; Conv3 $(9\cdot 64+1)\cdot 128 = 73\,856$; Dense1 $(2048+1)\cdot 128 = 262\,272$; Salida $1\,290 \Rightarrow \mathbf{356\,810}$ |
| `Embedding(V, D)` | $V \times D$ (sin sesgo) | **P5 IMDB:** $20\,000 \times 64 = \mathbf{1\,280\,000}$ (>97 % del modelo) |
| `SimpleRNN(U)` | $(D_{\text{in}} + U + 1) \times U$ | **P5 Jena ($D=19, U=64$):** $(19+64+1)\cdot 64 = 5\,376$ (+ $65$ de `Dense(1)` = **5 441**) |
| `LSTM(U)` | $4 \times (D_{\text{in}} + U + 1) \times U$ | **P5 Jena:** $4\times 5\,376 = 21\,504$ (+ $65$ = **21 569**, 4× RNN) |
| `GRU(U)` | $3 \times (D_{\text{in}} + U + 2) \times U$* | **P5 Jena:** $3\times (19+64+2)\cdot 64 = 16\,320$ (+ $65$ = **16 385**, 3× RNN) |
| `Dropout` / `Flatten` / `MaxPooling2D` | **$0$ parámetros** | No aprenden pesos; solo regularizan o cambian dimensiones. |

*\*En Keras `GRU` usa `reset_after=True` por defecto (compatibilidad cuDNN), lo que añade 2 sesgos por compuerta (`+2`), igualando exactamente el conteo de `nn.GRU` en PyTorch.*

---

## 4. Catálogo de capas reales usadas en P3–P5

| Capa | Argumentos clave | Entrada → Salida | Dónde la usas | Trampa típica |
|---|---|---|---|---|
| `keras.Input` | `shape=(...)` | Define tensor `(None, *shape)` | P3, P4, P5 (siempre la 1.ª) | Olvidar la coma en 1D `(784,)`; creer que está en `modelo.layers[0]` (no cuenta como capa). |
| `layers.Dense` | `units`, `activation` (`"relu"`, `"softmax"`, `"sigmoid"`, `None`) | `(N, D_in)` → `(N, units)` | P3 (256/128/10), P4 (128/10), P5 (1 o 4) | Poner `activation="relu"` o `"sigmoid"` en regresión (P5 Jena): corta negativos o encierra en `[0, 1]`. |
| `layers.Dropout` | `rate` (`0.25`, `0.3`, `0.5`) | Sin cambio de forma | P3 (`0.3`), P4 (`0.25`/`0.5`), P5 (`0.3`) | Creer que sigue encendido en `.evaluate()`/`.predict()` (Keras lo apaga solo). |
| `layers.Flatten` | — | `(N, H, W, C)` → `(N, H·W·C)` | P4 (`(4, 4, 128) → (2048,)`) | Olvidarlo entre `MaxPooling2D` y `Dense` (la `Dense` actuaría por píxel dejando salida 4D). |
| `layers.Conv2D` | `filters`, `kernel_size=3`, `padding="same"` \| `"valid"`, `activation="relu"` | `(N, H, W, C_in)` → `(N, H', W', F)` | P4 (`32 → 64 → 128`, `same`) | `"valid"` encoge `H, W` en `K-1` cada vez (`32→30`); `"same"` mantiene `H, W` igual (con `strides=1`). |
| `layers.MaxPooling2D` | `pool_size=2` (`strides=None` ⇒ igual a `pool_size`) | `(N, H, W, C)` → `(N, H//2, W//2, C)` | P4 (3 veces: `32→16→8→4`) | Creer que tiene pesos aprendibles (tiene **0**); sobre mapa impar descarta borde (`3×3 → 1×1`). |
| `layers.Embedding` | `input_dim=V`, `output_dim=D`, `mask_zero=False` | `(N, T)` enteros → `(N, T, D)` floats | P5 IMDB (`20000, 64`) | Pasar forma `(250, 1)` en vez de `(250,)` (devuelve 4D y rompe la RNN); índices fuera de `[0, V-1]`. |
| `layers.SimpleRNN` | `units=64`, `return_sequences=False`, `dropout=0.0` | `(N, T, D)` → `(N, U)` *(o `(N, T, U)`)* | P5 (Jena, IMDB, ICBHI) | Sufre gradiente desvaneciente en secuencias largas (250 pasos en IMDB); usar `return_sequences=True` sin otra capa recurrente rompe `Dense`. |
| `layers.LSTM` | `units=64`, `return_sequences=False`, `dropout=0.0` | `(N, T, D)` → `(N, U)` *(o `(N, T, U)`)* | P5 (Jena, IMDB, ICBHI) | 4× parámetros de `SimpleRNN`; si usas post-padding sin `mask_zero=True`, el último estado lee ceros. |
| `layers.GRU` | `units=64`, `return_sequences=False`, `dropout=0.0` | `(N, T, D)` → `(N, U)` *(o `(N, T, U)`)* | P5 (Jena, IMDB, ICBHI) | 3× parámetros (25 % menos que LSTM); mismo requisito de `return_sequences=True` al apilar capas. |

> **Nota rápida sobre `mask_zero=True` en `Embedding`:** en P5 IMDB dejaste `mask_zero=False` a propósito porque aplicaste **pre-padding** (ceros al inicio), así la RNN siempre termina leyendo palabras reales antes de devolver el último estado. Si hubieras usado post-padding, habrías necesitado `mask_zero=True`.

---

## 5. Compilación (`.compile`), Entrenamiento (`.fit`) y Callbacks

### Optimizador y recorte de gradiente (`clipnorm`)
```python
# P3 y P4 (sin clipnorm)
optimizer = keras.optimizers.Adam(learning_rate=0.001)

# P5 (Celda 6 — obligatorio para estabilizar RNN/LSTM/GRU)
optimizer = keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)
```
- **¿Qué hace `clipnorm=1.0`?** Calcula la norma L2 global del gradiente $\|\mathbf{g}\|_2$; si supera `1.0`, multiplica todo el gradiente por $1.0 / \|\mathbf{g}\|_2$. Preserva la dirección de descenso y evita que los pesos exploten a `NaN` durante BPTT.

### Tabla obligatoria: pérdida ↔ última capa ↔ formato de `y`
| Tarea (Dónde) | `loss` en `.compile()` | Última capa `Dense` | Formato obligatorio de `y` | Métrica usada |
|---|---|---|---|---|
| **Multiclase one-hot** (P3, P4) | `"categorical_crossentropy"` | `Dense(10, activation="softmax")` | Matriz one-hot `(N, 10)` (`to_categorical`) | `["accuracy"]` |
| **Multiclase enteros** (P5 ICBHI) | `"sparse_categorical_crossentropy"` | `Dense(4, activation="softmax")` | Enteros `0..3` de forma `(N,)` | `["accuracy"]` |
| **Binaria** (P5 IMDB) | `"binary_crossentropy"` | `Dense(1, activation="sigmoid")` | Enteros `0` o `1` de forma `(N,)` | `["accuracy"]` |
| **Regresión** (P5 Jena) | `"mse"` *(o `"mae"`)* | `Dense(1, activation=None)` *(lineal)* | Flotantes reales `(N,)` | `["mae"]` |

### `.fit(...)`, `EarlyStopping` y `historial.history` (P5 Celda 6)
```python
parada = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,                  # espera 5 épocas sin mejorar val_loss antes de parar
    restore_best_weights=True,   # vuelve a los pesos de la época con menor val_loss
)

historial = modelo.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=epocas,
    batch_size=128,
    class_weight=pesos_clases,   # dict {0: 0.69, 1: 0.97, 2: 1.42, 3: 1.71} en ICBHI (solo afecta train!)
    callbacks=[parada],
    verbose=0,                   # 0=silencio, 1=barra, 2=1 línea por época (P3)
)
```
- **Qué contiene `historial.history`:** un `dict` donde cada clave mapea a una lista con 1 valor por época entrenada:
  - Claves típicas: `"loss"`, `"val_loss"`, `"accuracy"`, `"val_accuracy"` (en Jena: `"mae"`, `"val_mae"`).
  - **Época con mejor validación:** `int(np.argmin(historial.history["val_loss"])) + 1` (`+ 1` porque Python indexa desde `0`).
- **Detalle fino de `class_weight` (P5 ICBHI):** Keras aplica los pesos **solo al cálculo de `loss` en entrenamiento**, nunca a `val_loss`.

### ¿Por qué en `.fit()` la `accuracy` de train suele ser MENOR que `val_accuracy` en las primeras épocas?
**No es un bug ni fuga de información** (aparece en P3, P4 y P5 Jena). Ocurre por dos motivos a la vez:
1. **Dropout encendido vs apagado:** durante entrenamiento se apagan 25–50 % de las neuronas al azar; en validación la red usa el 100 % de sus neuronas.
2. **Momento de medición:** `accuracy` de train es el **promedio de todos los lotes a lo largo de la época** (incluyendo los primeros lotes cuando los pesos eran peores); `val_accuracy` se mide **al final de la época** con los pesos ya actualizados.
- **Cómo se mide la brecha real (`train - val`) en P3 Celda 41 y P4 Celda 55:** reevaluando `X_train` con `modelo.evaluate(X_train, y_train_one_hot, verbose=0)` (Dropout apagado).

---

## 6. Evaluación, Predicción, Inspección y Guardado

### `.evaluate()` vs `.predict()`
| Método | Entrada | Qué devuelve | Uso real en tus prácticas |
|---|---|---|---|
| `modelo.evaluate(X, y, batch_size=1000, verbose=0)` | `X` **y** `y` | Lista `[loss, metrica]` (con Dropout apagado) | Medir brecha justa en `X_train` (`[1]` = exactitud en P4 Celda 55; `perdida, exactitud = ...` en P3 Celda 41). |
| `modelo.predict(X, batch_size=1000, verbose=0)` | Solo `X` | Array NumPy con la salida de la última capa (Dropout apagado) | Inferencia en prueba para `classification_report`, matrices de confusión y errores. |

**Cómo convertir la salida de `.predict()` a predicción final:**
```python
# Multiclase (P3, P4, P5 ICBHI): (N, C) probabilidades -> (N,) clase predicha
probs = modelo.predict(X_prueba, batch_size=1000, verbose=0)
prediccion = np.argmax(probs, axis=1)             # equivalente a probs.argmax(axis=1)

# Binaria (P5 IMDB): (N, 1) probabilidad -> (N,) 0/1
prob = modelo.predict(X_prueba, batch_size=1000, verbose=0)[:, 0]
prediccion = (prob > 0.5).astype(int)

# Regresión (P5 Jena): (N, 1) -> (N,) ¡siempre aplana con [:, 0] para evitar broadcasting (N, N)!
prediccion = modelo.predict(X_prueba, batch_size=1000, verbose=0)[:, 0]
```

### Inspección de pesos con `capa.get_weights()` (P4 Celda 66)
```python
pesos_conv1, sesgos_conv1 = cnn_keras_cifar.layers[0].get_weights()
# pesos_conv1.shape == (3, 3, 3, 32)  -> (Kh, Kw, C_in, C_out)
# sesgos_conv1.shape == (32,)
filtro_k = pesos_conv1[:, :, :, k]    # kernel RGB (3, 3, 3) del filtro k
```
- En una `Dense(in, out)`, `capa.get_weights()` devuelve `[W, b]` con formas `(in, out)` y `(out,)`.
- Para graficar un filtro con `plt.imshow`, primero reescala Min-Max a `[0, 1]` porque los pesos tienen valores negativos (sin reescalar, `imshow` recorta negativos a negro).

### Operaciones de bajo nivel `tf.nn.conv2d` y `tf.nn.max_pool` (P4 Celda 30)
Usadas para verificar la implementación manual de convolución + ReLU + pooling (diferencia máxima = `0.0`):
```python
entrada_tf = imagen_pequena.reshape(1, 6, 6, 1)    # NHWC: (N=1, H=6, W=6, C=1)
kernel_tf  = kernel.reshape(3, 3, 1, 1)            # (Kh=3, Kw=3, C_in=1, C_out=1)

conv_tf = tf.nn.conv2d(entrada_tf, kernel_tf, strides=1, padding="VALID") + sesgo
relu_tf = tf.nn.relu(conv_tf)
pool_tf = tf.nn.max_pool(relu_tf, ksize=2, strides=2, padding="VALID")
# Resultado 2D: pool_tf.numpy()[0, :, :, 0]  -> [[21., 15.], [0., 13.]]
```
- **Ojo sintaxis:** en `tf.nn.*`, `padding` va en **MAYÚSCULAS** (`"VALID"` / `"SAME"`); en `layers.Conv2D` va en minúsculas (`"valid"` / `"same"`).

### Guardado y recarga en disco (P3 Celda 30 · P4 Celda 51 · P5 Celda 63)
```python
modelo.save("salidas/cnn_keras_cifar10.keras")                       # guarda arquitectura + pesos + compile
modelo_cargado = keras.models.load_model("salidas/cnn_keras_cifar10.keras")
```
- Ventaja frente a PyTorch: **no necesitas redefinir ni instanciar la clase** del modelo para recargarlo; el archivo `.keras` trae todo empaquetado.

---

## 7. TABLA ORO: Equivalencias directas TensorFlow/Keras ↔ PyTorch

> *Pregunta favorita del profesor: "¿Cómo harías esta misma línea en el otro framework?"*

| # | Pieza / Operación | TensorFlow / Keras | PyTorch | Diferencia crítica a mencionar |
|---|---|---|---|---|
| 1 | **Fijar semilla** | `keras.utils.set_random_seed(42)` | `torch.manual_seed(42)` *(+ `np.random.seed`)* | Keras fija Python + NumPy + TF juntos; PyTorch solo fija PyTorch. |
| 2 | **Ejes de imágenes** | **NHWC**: `(N, H, W, C)` | **NCHW**: `(N, C, H, W)` | Al revés: convertir con `.transpose(0, 3, 1, 2)` + `ascontiguousarray`. |
| 3 | **Ejes del kernel Conv2D** | `(Kh, Kw, C_in, C_out)` | `(C_out, C_in, Kh, Kw)` | `layers[0].get_weights()[0]` vs `conv1.weight`. |
| 4 | **Definir modelo** | `keras.Sequential([...])` o `keras.Model(...)` | `class Red(nn.Module): __init__ / forward` | Keras infiere `in_features` / canales solos; PyTorch los pide explícitos. |
| 5 | **Capa densa + ReLU** | `layers.Dense(256, activation="relu")` | `nn.Linear(784, 256)` + `nn.ReLU()` | En PyTorch la activación es otra capa/llamada separada en `forward`. |
| 6 | **Conv2D `same` ($K=3$)** | `layers.Conv2D(32, 3, padding="same", activation="relu")` | `nn.Conv2d(3, 32, kernel_size=3, padding=1)` + `nn.ReLU()` | Con $K=3$, `padding="same"` equivale a `padding=1` ($P=(K-1)/2$). |
| 7 | **Max Pooling 2×2** | `layers.MaxPooling2D(pool_size=2)` | `nn.MaxPool2d(kernel_size=2)` | En ambos `stride` por defecto iguala a `pool_size`/`kernel_size`. |
| 8 | **Aplanar a vector** | `layers.Flatten()` | `nn.Flatten()` | Tras `Flatten`, en PyTorch calculas a mano `nn.Linear(128 * 4 * 4, 128)`. |
| 9 | **Dropout** | `layers.Dropout(0.3)` | `nn.Dropout(0.3)` | Mismo parámetro `rate`; ambos escalan las neuronas vivas (*inverted dropout*). |
| 10 | **Embedding** | `layers.Embedding(20000, 64)` | `nn.Embedding(20000, 64)` | PyTorch exige índices `int64` (`.long()`). |
| 11 | **Capa recurrente** | `layers.SimpleRNN` / `LSTM` / `GRU(64)` | `nn.RNN` / `LSTM` / `GRU(in, 64, batch_first=True)` | Sin `batch_first=True`, PyTorch espera `(T, N, D)` y mezcla lote con tiempo. |
| 12 | **Último estado oculto** | Por defecto (`return_sequences=False`) | `salidas, _ = self.rec(x)` → `salidas[:, -1, :]` | PyTorch siempre devuelve todos los pasos + estado(s) final(es). |
| 13 | **Multiclase: salida + pérdida** | `Dense(C, "softmax")` + `"categorical_crossentropy"` *(one-hot)* o `"sparse_..."` *(enteros)* | `nn.Linear(U, C)` **sin Softmax** (logits) + `nn.CrossEntropyLoss()` *(enteros `.long()`)* | Poner Softmax en `forward` de PyTorch con `CrossEntropyLoss` causa **doble softmax**. |
| 14 | **Binaria: salida + pérdida** | `Dense(1, "sigmoid")` + `"binary_crossentropy"` | `nn.Linear(U, 1)` **sin Sigmoid** + `salida.squeeze(1)` + `nn.BCEWithLogitsLoss()` | `BCEWithLogitsLoss` fusiona Sigmoid + BCE por estabilidad numérica. |
| 15 | **Regresión: salida + pérdida** | `Dense(1, activation=None)` + `"mse"` | `nn.Linear(U, 1)` + `salida.squeeze(1)` + `nn.MSELoss()` | Sin `.squeeze(1)` en PyTorch, `(N, 1)` vs `(N,)` hace *broadcasting* erróneo. |
| 16 | **Optimizador + recorte gradiente** | `Adam(learning_rate=lr, clipnorm=1.0)` | `torch.optim.Adam(params, lr=lr)` + `clip_grad_norm_(params, 1.0)` | En PyTorch `clip_grad_norm_` se llama manualmente entre `backward()` y `step()`. |
| 17 | **Entrenamiento** | `modelo.fit(X, y, epochs=..., batch_size=..., validation_data=...)` | `DataLoader` + bucle manual de **5 pasos** (`zero_grad` → `forward` → `loss` → `backward` → `step`) | En PyTorch olvidar `zero_grad()` acumula gradientes entre lotes. |
| 18 | **Pesos de clase** | `class_weight=dict_pesos` en `.fit()` | `nn.CrossEntropyLoss(weight=tensor_pesos)` en train y sin `weight` en val | Ambos ponderan solo `train_loss`, dejando `val_loss` sin ponderar. |
| 19 | **Early Stopping** | `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)` | Contador manual + `copy.deepcopy(modelo.state_dict())` + `load_state_dict` | Sin `deepcopy` en PyTorch las referencias se sobrescriben al seguir entrenando. |
| 20 | **Evaluación / Inferencia** | `modelo.evaluate(...)` / `modelo.predict(...)` | `modelo.eval()` + `with torch.no_grad():` + `torch.softmax`/`sigmoid` | En PyTorch `eval()` apaga Dropout y `no_grad()` apaga autograd (hacen falta los dos). |
| 21 | **Guardar y cargar** | `modelo.save("x.keras")` / `keras.models.load_model("x.keras")` | `torch.save(m.state_dict(), "x.pt")` / instanciar clase + `m.load_state_dict(torch.load(...))` | `.keras` guarda arquitectura + pesos; `.pt` (`state_dict`) guarda solo pesos. |

---

## 8. Simulador de preguntas relámpago del profe (12 preguntas de 100 o 0)

1. **¿Qué pasa si mueves `os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"` una línea debajo de `import tensorflow as tf`?**
   No surte ningún efecto: TensorFlow lee las variables de entorno en el instante exacto en que se importa.

2. **En P3 y P4 usaste `categorical_crossentropy` y en P5 ICBHI usaste `sparse_categorical_crossentropy`. ¿Cuál es la diferencia matemática?**
   Ninguna en el resultado matemático; solo cambia el formato de `y`: `categorical` exige vectores **one-hot** `(N, C)` y `sparse` acepta enteros `0..C-1` `(N,)`, ahorrando memoria y el paso `to_categorical`.

3. **Si cambio `loss="categorical_crossentropy"` por `"sparse_categorical_crossentropy"` en P3 sin tocar nada más, ¿qué pasa?**
   Lanza `ValueError` de dimensiones incompatibles porque `.fit()` sigue recibiendo `y_train_one_hot` de forma `(50000, 10)` en lugar de `y_train` de forma `(50000,)`.

4. **¿Qué significa el `None` que aparece en todas las filas de `Output Shape` cuando haces `modelo.summary()`?**
   Es el eje del tamaño de lote (`batch_size`), dejado dinámico para aceptar `128` muestras en entrenamiento, `1000` en evaluación o `1` en inferencia individual.

5. **Calcula en voz alta los parámetros de tu primera capa `Conv2D(32, kernel_size=3, padding="same")` sobre CIFAR-10 `(32, 32, 3)`.**
   Cada filtro tiene $3 \times 3 \times 3 = 27$ pesos más $1$ sesgo $= 28$; por $32$ filtros son $28 \times 32 = \mathbf{896}$ parámetros (el `padding` no afecta al número de pesos).

6. **¿Por qué `cnn_keras_cifar.layers[0]` en P4 Celda 66 te devolvió la primera `Conv2D` y no `keras.Input`?**
   Porque `keras.Input` es un tensor simbólico de entrada, no una capa entrenable registrada dentro de `modelo.layers`; por eso `layers[0]` ya es la primera `Conv2D`.

7. **En P4 Celda 66 hiciste `extractor.predict(datos_cifar["X_prueba"][0:1])`. ¿Por qué `[0:1]` y no `[0]`?**
   Porque `[0]` tiene forma `(32, 32, 3)` (3D) y falla en `.predict()`, mientras `[0:1]` conserva el eje de lote `(1, 32, 32, 3)` (4D NHWC).

8. **En P3 y P4 tu `val_accuracy` aparece por encima de `accuracy` de entrenamiento en las curvas. ¿Tienes fuga de datos?**
   No: en entrenamiento el Dropout está encendido y la métrica se promedia a lo largo de la época mientras los pesos mejoran; en validación se evalúa al final con Dropout apagado. Al medir `X_train` con `modelo.evaluate()`, train sí supera a val (`0.9165` vs `0.8963` en P3; `0.8011` vs `0.7418` en P4 CIFAR-10).

9. **¿Qué pasa si pones `return_sequences=True` en `layers.LSTM(64)` en P5 sin añadir otra capa recurrente después?**
   La salida pasa de 2D `(N, 64)` a 3D `(N, T, 64)` y `Dense` produce `(N, T, salidas)`, fallando al compararse contra `y` que tiene un solo objetivo por secuencia. `return_sequences=True` solo va en la primera capa cuando apilas dos RNN/LSTM/GRU.

10. **¿Por qué en P5 IMDB e ICBHI pusiste el padding (ceros/silencio) al INICIO de la secuencia y no al final?**
    Porque `return_sequences=False` entrega únicamente el **último estado oculto** sin máscara (`mask_zero=False`): con post-padding las secuencias cortas terminarían leyendo decenas de ceros y olvidarían la señal real.

11. **¿Qué hace exactamente `restore_best_weights=True` en `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`?**
    Cuando `val_loss` pasa 5 épocas seguidas sin mejorar, detiene el entrenamiento y **restaura los pesos de la mejor época** (5 épocas atrás) en lugar de quedarse con los pesos deteriorados de la última época.

12. **¿Por qué en P5 `SimpleRNN` de Keras (`0.8311`) venció claramente a `nn.RNN` de PyTorch (`0.7961`) en IMDB si tienen la misma arquitectura, y por qué PyTorch tenía +64 parámetros?**
    Keras inicializa la matriz recurrente de forma **ortogonal** (conserva mejor el gradiente en 250 pasos), mientras PyTorch usa inicialización uniforme; además PyTorch guarda dos vectores de sesgo (`bias_ih` + `bias_hh`, $+64$ params) frente a uno solo en Keras.
