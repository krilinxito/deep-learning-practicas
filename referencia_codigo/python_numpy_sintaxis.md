---
titulo: Tutorial desde 0 — Python, NumPy y Pandas (P1–P7)
tags: [referencia, codigo, python, numpy, pandas, defensa]
categoria: referencia
---

# Tutorial desde 0: Python, NumPy y Pandas (para entender tus notebooks P1–P7)

> **Cómo usar esta guía:** este es un **tutorial desde cero**. No asume que ya sabes qué es un `ndarray`, un `DataFrame`, un `slice` ni una `class`. Primero construimos cada pieza con ejemplos chiquititos de 3 líneas y su resultado exacto; después la conectamos con las líneas reales de tus notebooks.
> **¿Ya la leíste y solo quieres repasar en 2 minutos?** Salta directo al [[#⚡ Resumen exprés (chuleta de 2 minutos antes de entrar)]].

---

## Capítulo 0 — ¿Qué es Python vs NumPy vs Pandas?

Mucha gente se confunde porque en un mismo notebook se mezclan los tres. La diferencia es súper simple:
- **Python puro:** es el idioma base (variables, `if`, `for`, funciones, clases, archivos). Sirve para controlar el flujo del programa, pero **es lento para operar con millones de números** porque guarda cada número en una cajita suelta.
- **NumPy (`import numpy as np`):** es la "calculadora turbo" de Python. Guarda millones de números pegados en bloques de memoria escritos en C (llamados **`ndarray`** o simplemente *arrays*) y te deja sumar, promediar o cortar fotos enteras en una sola línea, 100× más rápido.
- **Pandas (`import pandas as pd`):** es un **Excel programable** construido encima de NumPy. Te deja tener columnas con **nombres** (`"HP"`, `"Type1"`, `"sexo"`) mezclando números, texto y fechas.

---

## Capítulo 1 — Python desde 0 (las piezas que de verdad aparecen en tus notebooks)

### 1.1. Las 3 colecciones básicas: lista, tupla y diccionario

```python
# 1. LISTA [...] -> fila ordenada que SÍ puedes modificar (agregar, cambiar, borrar)
colores = ["rojo", "azul", "verde"]
colores[0]          # -> "rojo"  (¡en Python SIEMPRE se empieza a contar desde 0!)
colores[-1]         # -> "verde" (-1 es el último elemento)
colores.append("gris")

# 2. TUPLA (...) -> igual que una lista, pero CONGELADA (no se puede cambiar después)
forma = (32, 32, 3) # típico para shapes de imágenes o devolver 2 cosas de una función
una_sola = (784,)   # ¡OJO! una tupla de 1 solo elemento NECESITA coma: (784) sin coma es solo el número 784

# 3. DICCIONARIO {clave: valor} -> agenda con etiquetas (buscas por nombre, no por posición)
pokemon = {"Name": "Pikachu", "HP": 35}
pokemon["HP"]                     # -> 35
pokemon.get("Type2", "None")      # -> "None" (busca sin tirar KeyError si la clave no existe!)
```
- **Dónde ves `.get(clave, defecto)` en tus notebooks:**
  - P5 IMDB (Celda 33): `palabra_a_numero.get(palabra, 1)` → si la palabra no está en el vocabulario de 20 000, devuelve `1` (`<OOV>`).
  - P6/P7 (Celda 3): `os.environ.get("PRACTICA6_PRUEBA") == "1"` → si no definiste la variable de entorno, devuelve `None` (`False`) sin fallar.

### 1.2. `set` (conjunto sin repetidos) y `Counter` (contador de frecuencias)

```python
# SET -> bolsa sin orden ni repetidos; preguntar "x in bolsa" es INSTANTÁNEO (O(1))
vistos = {"a", "b"}
"a" in vistos       # -> True (tarda microsegundos aunque tenga 60 000 elementos)

# COUNTER -> diccionario automático que cuenta cuántas veces sale cada palabra
from collections import Counter
conteo = Counter(["gato", "perro", "gato"])
conteo.most_common(1)   # -> [("gato", 2)]
```
- **En tus notebooks:** en P3/P4 usas un `set()` de huellas de imágenes para comprobar en `0.2 s` si alguna foto de prueba estaba repetida en entrenamiento; en P5 IMDB usas `Counter().most_common(19998)` para elegir el vocabulario top-20k.

### 1.3. Desempaquetado de tuplas y el guion bajo `_`

Cuando una función devuelve 2 o 3 resultados juntos en una tupla, los separas en variables en la misma línea. Si alguno **no te interesa**, lo tiras al "tacho de basura" `_`:

```python
datos = (10, 20, 30)
a, b, c = datos       # a=10, b=20, c=30
primero, _, _ = datos # solo te importa el 10; los demás se descartan a propósito
```
- **En tus notebooks:**
  ```python
  # P5 (Celda 5): RNN/GRU devuelven (salidas, h_n) y LSTM devuelve (salidas, (h_n, c_n))
  # Descartar el 2.º retorno con _ permite el MISMO código para las 3 arquitecturas
  salidas_por_paso, _ = self.recurrente(x)

  # P6 (Celda 39): de la BiLSTM tiramos salidas y c_n, y nos quedamos solo con h_n
  _, (ultimo_estado, _) = self.lstm(empaquetado)

  # P5 (Celda 49): librosa devuelve (audio, frecuencia); tiramos la frecuencia
  audio_completo, _ = librosa.load(archivo, sr=FRECUENCIA)
  ```

### 1.4. `enumerate`, `zip`, comprensiones de lista, ternaria y `lambda`

Son atajos súper legibles que reemplazan bucles repetitivos:

```python
# ENUMERATE -> recorre una lista dándote (número, elemento) a la vez
for i, clase in enumerate(["Avión", "Auto"]):
    print(i, clase)    # 0 Avión / 1 Auto

# ZIP -> junta dos listas en paralelo como una cremallera
dict(zip(["Normal", "PVC"], [0.38, 0.07]))   # -> {'Normal': 0.38, 'PVC': 0.07} (P7 Celda 44)

# EXPRESIÓN TERNARIA -> un if/else en 1 línea
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"    # P5/P6/P7

# COMPRENSIÓN DE LISTA -> arma una lista filtrada en 1 línea sin .append()
# P7 (Celda 88): todas las columnas EXCEPTO sexo_* y raza_* (modelo "ciego")
columnas_ciegas = [c for c in nombres_columnas if not (c.startswith("sexo_") or c.startswith("raza_"))]

# LAMBDA -> mini-función descartable de 1 línea: "dada una fila, devuelve fila['valor']"
mejor = max(filas_icbhi, key=lambda fila: fila["valor"])        # P5 Celda 58
```

### 1.5. `*lote` (abrir un paquete al llamar una función)

Si tienes una lista `lote = [A, B]` y escribes `modelo(lote)`, le pasas **1 argumento** (la lista). Si pones un asterisco **`modelo(*lote)`**, Python abre la lista y llama `modelo(A, B)` con **2 argumentos separados**:
- **En P6 (Celda 6):** gracias a `modelo(*lote)`, un solo bucle `entrenar_pytorch` sirve igual si el modelo recibe 2 entradas `[fuente, destino]` (Tatoeba) o 3 entradas `[ids, segmentos, mascara]` (BERT).

### 1.6. ¡TRAMPA CLÁSICA DE PYTHON! `=` vs `.copy()` vs `copy.deepcopy()`

Imagina que tienes una carpeta en el escritorio llamada `pesos`:
- `b = a` **NO copia la carpeta**: solo le pega una segunda etiqueta al mismo objeto. Si cambias `a`, cambia `b`.
- `b = a.copy()` copia la carpeta exterior (ej. el diccionario), pero los documentos de adentro (los tensores) siguen siendo los **mismos** archivos compartidos.
- `b = copy.deepcopy(a)` **fotocopia todo** (la carpeta Y cada tensor de adentro).

```python
# P5 Celda 6, P6 Celda 6, P7 Celda 5 — Early Stopping en PyTorch
mejores_pesos = copy.deepcopy(modelo.state_dict())  # ✅ fotocopia real de todos los tensores
# Sin deepcopy, en la época siguiente Adam sobrescribe los pesos encima de mejores_pesos
# y al final restaurarías la PEOR época en vez de la mejor!
```
*(En cambio, con un array NumPy o DataFrame plano de números como `senales.copy()` en P7, `.copy()` simple sí basta.)*

### 1.7. Bloques `with ...:` ("enciende al entrar, limpia solo al salir")

```python
with open("resena.txt", encoding="utf8") as f:
    texto = f.read()
# Al salir de la sangría, Python cierra el archivo automáticamente aunque haya ocurrido un error
```
- **Los 4 `with` de tus notebooks:**
  - `with torch.no_grad():` → apaga derivadas al entrar y las prende al salir (ahorra RAM/tiempo; ojo: **no** apaga Dropout, eso es `modelo.eval()`).
  - `with open(...) as f:` → abre y cierra `.txt` (P5 IMDB).
  - `with zipfile.ZipFile(...) as archivo:` → lee archivos dentro del `.zip` sin descomprimirlo (P6 Tatoeba, P7 ECG/Adult).
  - `with torch.backends.cudnn.flags(enabled=False):` → apaga temporalmente cuDNN en GPU para poder derivar una BiLSTM en `eval()` (P7 Celda 39) y lo reactiva al salir.

### 1.8. Clases y herencia (`class`, `self`, `__init__`, `super().__init__()`) — lo justo para entender PyTorch

Una **clase** es un **molde** para fabricar objetos con sus propios datos (`self.algo`) y acciones (métodos). **Heredar** (`class RedDNN(nn.Module):`) significa: *"copia todo lo que ya sabe hacer `nn.Module` (mover a GPU, guardar pesos, listar parámetros) y yo solo le agrego mis capas"*.

```python
class RedDNN(nn.Module):                    # hereda toda la maquinaria de PyTorch
    def __init__(self, tasa_dropout):       # CONSTRUCTOR: corre una vez al hacer RedDNN(0.3)
        super().__init__()                  # OBLIGATORIO: arranca el constructor de nn.Module
        self.oculta1 = nn.Linear(784, 256)  # self = "esta red concreta"; así PyTorch registra sus pesos

    def forward(self, x):                   # MÉTODO: qué hace cuando le pasas un dato x
        return self.oculta1(x)
```
- **Si olvidas `super().__init__()`:** PyTorch no inicializó sus listas internas y falla con `AttributeError` en `self.oculta1 = ...`.
- **Por qué llamas `modelo(x)` y NO `modelo.forward(x)`:** `modelo(x)` pasa por el recepcionista `nn.Module.__call__`, que dispara los *hooks* registrados antes y después de `forward(x)`.

### 1.9. Rutas (`os`), f-strings y regex (`re`)

```python
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"       # configurar ANTES de import tensorflow
os.makedirs(DIR_SALIDAS, exist_ok=True)        # crea carpeta sin fallar si ya existía
os.path.join(DIR_SALIDAS, "modelo.pt")         # pone \ en Windows y / en Linux/Colab solo

# f-strings: meter variables dentro de texto con formato tras `:`
f"{0.88542:.4f}"    # -> "0.8854"  (4 decimales)
f"{0.88542:.1%}"    # -> "88.5%"   (porcentaje con 1 decimal)
f"{'GRU':10s}"      # -> "GRU       " (ancho fijo de 10 para alinear tablas)

# Limpieza de texto en P5 y P6
re.findall(r"[a-z0-9']+", texto)               # P5 IMDB: saca palabras conservando apóstrofos (don't)
texto = unicodedata.normalize("NFC", texto).lower()  # P6: une tildes partidas (a + ´ -> á)
re.sub(r"\s+", " ", texto).strip()             # colapsa espacios/tabs repetidos en 1 solo espacio
re.sub(r"[^A-Za-z0-9áéíóúñ]+", "_", nombre)    # P6: todo símbolo que NO (^) esté ahí pasa a "_"
```

---

## Capítulo 2 — NumPy desde 0 (las cajas de números)

### 2.1. ¿Qué es un `ndarray`, su `shape` y su `dtype`?

Un `np.array` es una **caja rectangular donde todos los elementos son del mismo tipo numérico**. Para entender CUALQUIER variable de Deep Learning, mira siempre dos cosas: su **forma (`shape`)** y su **tipo (`dtype`)**.

```python
import numpy as np

fila = np.array([10, 20, 30])                  # 1D -> shape (3,)
tabla = np.array([[1, 2, 3], [4, 5, 6]])       # 2D -> shape (2, 3)  = 2 filas × 3 columnas
```

**Piensa en dimensiones como cajas dentro de cajas:**
```text
1D  (N,)             → una sola fila de números         (ej. 60 000 etiquetas y_train)
2D  (N, F)           → una tabla Excel (filas × cols)   (ej. 800 Pokémon × 49 columnas)
3D  (N, T, F)        → un cuaderno con N páginas        (ej. 128 reseñas × 250 palabras × 64 números)
4D  (N, H, W, C)     → un álbum de N fotos a color      (ej. 50 000 fotos × 32 alto × 32 ancho × 3 RGB)
```

**Los 4 `dtype` que ves en todas tus prácticas (y qué pasa si los mezclas):**

| Tipo (`dtype`) | Tamaño | Para qué se usa | Error clásico si te equivocas |
|---|---|---|---|
| `uint8` | 1 byte | Píxeles crudos `0–255` (P3, P4, P7). Solo enteros positivos. | Restar `10 - 20` da la vuelta y sale **`246`** (overflow). |
| `float32` | 4 bytes | Entradas normalizadas y pesos de redes neuronales. | En NumPy, `img / 255.0` sin `.astype("float32")` crea **`float64` (`Double`)** y **PyTorch falla** (`expected Float but found Double`). |
| `int64` (`long`) | 8 bytes | Clases (`0..C-1`) e IDs de palabras (`0..V-1`). | `nn.CrossEntropyLoss` y `nn.Embedding` exigen estrictamente `int64` (`.long()`). |
| `bool` | 1 byte | Máscaras `True`/`False`. Al promediar: `True=1`, `False=0`. | ¡Por eso `(pred == real).mean()` te da la **accuracy** directo! |

*(Por qué escribimos `.astype("float32") / 255.0`: pasar primero a `float32` ahorra 4× de pico de RAM frente a dividir en `float64` y convertir después.)*

---

### 2.2. Slicing: cómo cortar rebanadas sin adivinar

Imagina una lista `a = [10, 20, 30, 40, 50]` (índices `0, 1, 2, 3, 4`):
- `a[1:4]` → `[20, 30, 40]` (**incluye el 1, frena ANTES del 4**; largo = `4 - 1 = 3`).
- `a[:3]` → `[10, 20, 30]` (desde el inicio hasta antes del 3).
- `a[2:]` → `[30, 40, 50]` (desde el 2 hasta el final).
- `a[:-1]` → `[10, 20, 30, 40]` (**todo menos el último**).
- `a[1:]` → `[20, 30, 40, 50]` (**todo menos el primero**).
- `a[::-1]` → `[50, 40, 30, 20, 10]` (**al revés**, paso `-1`).

**Ahora súbelo a varias dimensiones:** cada coma dentro de `[...]` entra en una dimensión distinta:
- `:` = **"todo este eje"**.
- Un **número suelto** (`0` o `-1`) **saca solo esa rebanada y borra esa dimensión** (baja de 3D a 2D).
- Un **rango** (`0:1` o `:`) **conserva la dimensión**.

**Los 5 cortes estrella de tus notebooks (ya verás que ahora se leen solos):**

1. **Sacar un instante de una secuencia 3D `(lote, pasos, unidades)`:**
   ```python
   ultimo_paso = salidas_por_paso[:, -1, :]   # P5: todas las muestras, ÚLTIMO paso, todas las unidades -> (128, 64)
   resumen_cls = x[:, 0, :]                   # P6: todas las muestras, paso 0 ([CLS]), todas las dims -> (256, 256)
   valores_canal = imagenes[:, :, :, canal]   # P4: un solo canal RGB de las 50k fotos -> (50000, 32, 32)
   ```
   *¿Por qué `-1` en P5 y `0` en P6?* En P5 el relleno (`<PAD>`) va **al principio**, así que `-1` es siempre señal real. En P6 (SNLI) el relleno va **al final**, así que `-1` sería `[PAD]` y leemos `0` (`[CLS]`).

2. **Desplazar 1 palabra en traducción (*Teacher Forcing*, P6):**
   ```text
   Frase completa y:    [ BOS, "hola", "mundo", EOS ]
   y[:, :-1] (entrada): [ BOS, "hola", "mundo"      ]  <- todo menos el último
   y[:, 1:] (objetivo): [      "hola", "mundo", EOS ]  <- todo menos el primero
   ```
   En P6 Celda 15 armas esto con `destino_entrada = [BOS] + frase` y `destino_salida = frase + [EOS]`. En decodificación voraz (Celda 23) pasas el prefijo `destino[:, :paso + 1]`.

3. **Ventanas deslizantes exactas `arr[i : i + ventana]` (P4, P5, P7):**
   Como `(i + w) - i = w`, siempre mide exacto `w`:
   - P4 (Celda 25): parche `3×3` → `imagen[fila : fila + alto_kernel, columna : columna + ancho_kernel]`.
   - P5 (Celda 16): ventana de 48 h → `datos[posicion : posicion + 48]`.
   - P7 (Celda 39): tapar 10 instantes → `tapadas[:, inicio : inicio + 10] = 0`.
   - P7 (Celda 23): tapar centro `16×16` → `mascara_centro[:, :, 8:24, 8:24] = True`.
   *(Y en `range(0, N - ventana + 1, paso)` el `+ 1` evita comerse la última ventana.)*

4. **Top-k de mayor a menor con `np.argsort` (P4, P5, P7):**
   - `np.sort([50, 10, 30])` → `[10, 30, 50]` (los valores).
   - `np.argsort([50, 10, 30])` → `[1, 2, 0]` (las **posiciones** para ordenar de menor a mayor).
   - Para ordenar de **mayor a menor**, niegas el array (`np.argsort(-x)`) o inviertes (`np.argsort(x)[::-1]`):
     ```python
     orden = errores[np.argsort(-seguridad)]       # P5 Celda 40: errores más confiados primero
     orden = np.argsort(-importancias, axis=1)     # P7 Celda 5: borrar lo más importante primero
     orden_svhn = np.argsort(contraste_svhn)       # P4 Celda 20: sin `-`, los más borrosos primero
     ```

5. **Probabilidad de clase positiva `probs[:, 1]` e indexación pareada `probs[filas, clases]` (P5, P7):**
   - En clasificación binaria, `predict_proba` devuelve `(N, 2)` → `probs[:, 1]` es $P(\text{clase } 1)$. En regresión Keras devuelve `(N, 1)` → `[:, 0]` aplana a `(N,)`.
   - **Pareada (P7 Celdas 5, 19, 39):** si tienes `N` filas y un vector `clases` de largo `N`, `probs[np.arange(N), clases]` toma de la fila `0` la columna `clases[0]`, de la fila `1` la columna `clases[1]`… devolviendo un vector `(N,)` (NO una matriz `N×N`).

---

### 2.3. Máscaras booleanas (`True`/`False`) y `&`, `|`, `~`

Si comparas un array con un número, NumPy te devuelve una hoja de `True`/`False` del mismo tamaño. Si metes esa hoja entre corchetes, **solo sobreviven los `True`**:

```python
edades = np.array([15, 22, 30, 12])
mascara = edades >= 18        # -> [False, True, True, False]
edades[mascara]               # -> [22, 30]
edades[~mascara]              # -> [15, 12]   (~ voltea True <-> False)
```
> [!WARNING] Regla obligatoria con arrays: `&`, `|`, `~` (nunca `and`, `or`, `not`)
> Con arrays/tensores, `and`/`or`/`not` lanzan `ValueError: The truth value of an array is ambiguous`. Usa siempre **`&` (Y)**, **`|` (O)**, **`~` (NO)** y pon **paréntesis** en cada condición: `(y != 0) & (pred == 0)`.

- **En tus notebooks:**
  - P3/P4: `imagenes[etiquetas == clase]` (solo fotos de una clase).
  - P6 (Celda 5): `key_padding_mask=~mascara` (voltea `True=real` a `True=ignorar` para PyTorch).
  - P7 (Celda 44): `falsos_normales = np.where((y_prueba_ecg != 0) & (prediccion_lstm == 0))[0]`.
  - P7 (Celda 88): `shap_por_atributo[~es_mujer].mean()` (media de los hombres).

---

### 2.4. `axis` (NumPy) / `dim` (PyTorch): la regla del eje que DESAPARECE

Mucha gente memoriza "axis=0 es vertical y axis=1 es horizontal" y en cuanto llega a 3D o 4D se pierde por completo. Usa esta regla que **funciona en cualquier dimensión**:

> [!IMPORTANT] El eje que pones en `axis=` o `dim=` es el eje que SE APLASTA y desaparece del `shape`
> Ejemplo con una tabla `(2 filas, 3 columnas)`:
> ```python
> m = np.array([[1, 2, 3],
>               [4, 5, 6]])    # shape (2, 3)
> m.mean(axis=0)               # aplasta el eje 0 (2 filas) -> queda shape (3,): [2.5, 3.5, 4.5] (1 por columna)
> m.mean(axis=1)               # aplasta el eje 1 (3 cols)  -> queda shape (2,): [2.0, 5.0]      (1 por fila)
> ```

- **Ahora aplícalo a 3D y 4D en tus notebooks:**
  - P3/P4: `(6000, 28, 28).mean(axis=0)` → aplasta el `6000` → queda `(28, 28)` (imagen promedio).
  - P5 ICBHI (Celda 50): `(4908, 157, 20).mean(axis=(0, 1))` → aplasta ciclos `0` y tiempo `1` → queda `(20,)` (1 media por canal MFCC; con `axis=0` el silencio inicial daría `std=0 → NaN`).
  - P7 CIFAR (Celdas 14 y 19): `(N, 128, 8, 8).mean(dim=(2, 3))` → aplasta alto y ancho → queda `(N, 128)` (Global Average Pooling y pesos de Grad-CAM).
  - P3–P7: `probs.argmax(axis=1)` → aplasta las 10 columnas de clases quedándose con el índice de la ganadora `(N,)` (y da el mismo resultado sobre logits que sobre softmax). `np.argmin(val_loss) + 1` → mejor época (`+1` porque Python empieza en 0).

---

### 2.5. `keepdim=True` y Broadcasting (cómo opera NumPy cajas de distinto tamaño)

¿Cómo puede NumPy sumar una matriz `(3, 2)` con un vector `(2,)`? Por **broadcasting** (estiramiento virtual):
1. Alinea los dos `shape` **pegados a la derecha**.
2. Dos ejes son compatibles si **son iguales** o **uno vale `1`** (el `1` se estira automáticamente sin copiar memoria).

```text
Ejemplo P5 ICBHI:                 Ejemplo P7 Grad-CAM:              Ejemplo P6 Bahdanau:
X:          (4908, 157, 20)       mapas: (N, 128, 8, 8)             consulta: (B, T, 1, d)
media_mfcc: (           20)       pesos: (N, 128, 1, 1)             claves:   (B, 1, S, d)
---------------------------       ---------------------             ----------------------
Resultado:  (4908, 157, 20)       Res.:  (N, 128, 8, 8)             Res.:     (B, T, S, d)
```
- **¿Para qué sirve `keepdim=True` / `keepdims=True`?** Si sumas cada fila de una matriz `(T, T)` con `.sum(dim=-1)`, desaparece el eje y queda `(T,)`; al dividir `(T, T) / (T,)`, dividirías por **columnas**. Con `keepdim=True` deja el `1` (`(T, 1)`) y cada fila se divide por **su propia suma** (P7 Celda 63 Attention Rollout; Celda 19 Grad-CAM).
- **Trampa mortal del broadcasting `(N, 1) - (N,)` (P5):** al alinear a la derecha `(10467, 1)` vs `(1, 10467)` crea una matriz gigante `(10467, 10467)` silenciosa! Por eso en P5 siempre aplanamos con `[:, 0]` (Keras) o `.squeeze(1)` (PyTorch).

---

### 2.6. Cambiar formas: `reshape`, `transpose`, `squeeze`/`unsqueeze`, `stack`/`cat`

**La diferencia más importante de todo el curso: `reshape` vs `transpose`:**
```python
m = np.array([[1, 2, 3],
              [4, 5, 6]])      # shape (2, 3)

m.reshape(3, 2)                # corta la fila 1,2,3,4,5,6 de a 2 -> [[1, 2], [3, 4], [5, 6]]
m.transpose(1, 0)              # gira filas <-> columnas de verdad -> [[1, 4], [2, 5], [3, 6]] (igual a m.T)
```
- **Por qué en P4/P7 `reshape` destruye fotos RGB y `transpose` no:** pasar de NHWC `(N, 32, 32, 3)` a NCHW `(N, 3, 32, 32)` exige mover el eje `3` (colores) a la posición `1` → **`transpose(0, 3, 1, 2)`** (y de vuelta **`transpose(0, 2, 3, 1)`**). Si haces `reshape`, mezclas R, G y B en franjas sin error de Python! Y envolvemos en **`np.ascontiguousarray(...)`** para que los bytes queden contiguos en RAM.
- **`-1` en `reshape`:** significa *"calcula tú este eje"* (`imagenes.reshape(-1, 784)` convierte `(60000, 28, 28) → (60000, 784)`). `.ravel()` aplana todo a 1D; `.flatten(1)` aplana del eje 1 en adelante conservando el lote `N`.
- **`unsqueeze` / `None` vs `squeeze`:**
  - Agregar eje `1`: `x.unsqueeze(-1)` (`(N, 140) → (N, 140, 1)` en P7 ECG porque LSTM pide 3D) o `caida[:, None]` (`(N,) → (N, 1)`).
  - Quitar eje `1`: `salida.squeeze(1)` (`(128, 1) → (128,)` en P5). **Siempre pon el eje (`squeeze(1)`), nunca `squeeze()` vacío**, porque si el último lote tiene 1 ejemplo `(1, 1)` lo vuelve escalar `()` y rompe todo.
- **`concatenate`/`cat`/`vstack` vs `stack`:** `cat`/`concatenate`/`vstack` **alargan un eje que ya existe** (`(B, 256) + (B, 256) → (B, 512)` en BiLSTM P6); `stack` **crea una dimensión nueva** (4 tensores `(1, 4, T, T)` → `(4 capas, 1, 4, T, T)` en BERT P7).

### 2.7. 6 utilidades de NumPy/PyTorch que aparecen mucho en P3–P7

- **`np.bincount(arr, minlength=256)`:** cuenta enteros `0..255` rapidísimo (P3/P4 histogramas de píxeles; P7 conteo de clases).
- **`np.unique(X, axis=0, return_inverse=True, return_counts=True)`:** encuentra filas/imágenes repetidas (P3 Celda 16).
- **`.tobytes()`:** convierte un array (mutable, no hasheable) a `bytes` inmutables para meterlo en un `set()` y buscar fugas en `0.2 s` (P3/P4).
- **`np.where` tiene DOS modos:**
  - 1 argumento → **¿dónde es `True`?** Devuelve tupla de índices, por eso `[0]`: `errores = np.where(pred != y)[0]`.
  - 3 argumentos → **if/else elemento a elemento**: `signo = np.where(clase == 1, 1.0, -1.0)` (P7 Celda 90).
- **`np.clip` / `.clamp`:** pone piso y techo (`np.clip(img, 0, 1)`, `.clamp(min=1e-8)` para no dividir entre 0).
- **`np.sin`/`np.cos`** (codificación cíclica de hora/año en P5 Jena), **`torch.triu(..., diagonal=1)`** (máscara causal del futuro en P6), **`torch.eye(T)`** (identidad para conexión residual en P7 Rollout), **`np.savez_compressed` / `np.load`** (caché MFCC en P5) y **`np.loadtxt(..., ndmin=2)`** (garantiza 2D aunque el `.txt` tenga 1 fila).

---

## Capítulo 3 — Pandas desde 0 (tu Excel programable)

### 3.1. `DataFrame` vs `Series` y doble corchete `[[...]]`

```python
import pandas as pd
df = pd.DataFrame({"Name": ["Pikachu", "Mewtwo"], "HP": [35, 106]})

df["HP"]       # -> Series (1 sola columna, 1D)
df[["HP"]]     # -> DataFrame (tabla angosta de 1 columna, 2D -> obligatorio en sklearn SimpleImputer!)
df.to_numpy()  # -> convierte la tabla a matriz NumPy pura
```

### 3.2. `.loc` vs `.iloc` (la regla `l` = label, `i` = integer)

- **`df.loc[filas, columnas]`** busca por **nombre/etiqueta o máscara booleana**:
  ```python
  jena_limpio.loc[jena_limpio[col] == -9999, col] = 0.0   # P5: corrige sensores rotos (-9999 -> 0)
  ```
- **`df.iloc[pos_fila, pos_col]`** busca por **posición numérica pura (`0, 1, 2…`)**:
  ```python
  comparacion_sexo.iloc[:, 0] - comparacion_sexo.iloc[:, 1]  # P7: col 0 menos col 1
  persona = datos.iloc[[i]].copy()                           # [[i]] devuelve DataFrame 2D de 1 fila para transform()
  ```

### 3.3. Los 5 verbos diarios de Pandas en tus prácticas

```python
df.isna().sum()                                            # 1. Cuenta nulos (NaN) por columna (.sum().sum() = total)
df["ingreso"].value_counts(normalize=True)                 # 2. Proporciones 0..1 por categoría (P7: 0.759 vs 0.241)
ciclos.groupby("equipo")["acierto"].agg(["mean", "count"]) # 3. Tabla dinámica: media y conteo por grupo (P5/P6/P7)
jena.resample("1h").mean().interpolate(method="linear")    # 4. Promedio horario + rellenar huecos (P5 Jena)
df.to_csv("salidas/resultados.csv", index=False)           # 5. Exportar CSV SIN columna basura "Unnamed: 0"
```
*(En P7 Celda 82 verás `pd.DataFrame(...).T.groupby(columna_original).sum().T`: simplemente gira la tabla para agrupar y sumar las 91 columnas one-hot en los 12 atributos originales, y la vuelve a girar con `.T`.)*

---

## Capítulo 4 — Practica leyendo 12 líneas reales de tus notebooks (de adentro hacia afuera)

| # | Práctica | Línea real | Traducción paso a paso en voz alta |
|---|---|---|---|
| **1** | P3 (C14) | `imagenes[etiquetas == clase].mean(axis=0)` | Filtra las fotos de esa clase `(6000, 28, 28)` y aplasta el eje `0` → foto promedio `(28, 28)`. |
| **2** | P3 (C19) | `imagenes.reshape(-1, 784).astype("float32") / 255.0` | Aplana cada `28×28` a `784` (`-1` calcula `60000`), pasa a `float32` y normaliza a `[0, 1]`. |
| **3** | P4 (C4) | `np.ascontiguousarray(svhn.data.transpose(0, 2, 3, 1))` | Cambia SVHN de NCHW a NHWC moviendo canales al final y ordena bytes contiguos en RAM. |
| **4** | P4 (C20) | `imagenes_svhn.reshape(len(imagenes_svhn), -1).std(axis=1)` | Aplana cada foto a `3 072` valores y saca la desviación por fila (`axis=1`) = contraste por foto. |
| **5** | P5 (C5) | `salidas, _ = self.recurrente(x)` y `salidas[:, -1, :]` | Descarta estado final con `_` (sirve para RNN/GRU/LSTM) y toma el último paso temporal `(lote, 64)`. |
| **6** | P5 (C33) | `matriz[fila, LARGO - len(numeros):] = numeros` | Pega la reseña a la derecha dejando ceros `<PAD>` a la izquierda (*pre-padding*). |
| **7** | P5 (C50) | `X_icbhi[mascara_train].mean(axis=(0, 1))` | Solo en train, aplasta ciclos y tiempo → 1 media global por cada uno de los `20` MFCC `(20,)`. |
| **8** | P6 (C5) | `self.atencion(h, h, h, key_padding_mask=~mascara, need_weights=False)` | Auto-atención volteando la máscara con `~` porque PyTorch ignora `True`. |
| **9** | P6 (C18) | `puntajes.masked_fill(~mascara_fuente[:, None, :], -1e9)` | Expande máscara `(B, S) → (B, 1, S)`, la voltea para marcar `[PAD]` y pone `-1e9` → peso `0` tras softmax. |
| **10** | P6 (C39) | `_, (h, _) = self.lstm(emp)` y `torch.cat([h[0], h[1]], dim=1)` | Toma solo `h_n` de la BiLSTM y pega lectura ida + vuelta en columnas → `(B, 512)`. |
| **11** | P7 (C5) | `probs[filas, clases]` y `np.argsort(-importancias, axis=1)` | Saca la prob. de la clase de cada ejemplo `(N,)` y ordena índices de mayor a menor por fila. |
| **12** | P7 (C19) | `pesos = grads.mean(dim=(2, 3), keepdim=True)` y `torch.relu((pesos * mapas).sum(dim=1, keepdim=True))` | Promedia gradientes `8×8 → 1×1` guardando ejes `(N, 128, 1, 1)`, pondera los 128 mapas, suma canales y deja solo evidencia positiva con `relu`. |

---

## ⚡ Resumen exprés (chuleta de 2 minutos antes de entrar)

- **Python:** `[...]` lista mutable · `(...)` tupla fija (1 elemento lleva coma `(784,)`) · `{k: v}` diccionario (`.get(k, def)` no falla) · `_` descarta retornos · `copy.deepcopy(state_dict())` obligatorio en Early Stopping · `*lote` desempaqueta argumentos · `super().__init__()` obligatorio en `nn.Module`.
- **Slicing:** cada coma es una dimensión; `:` = todo; número suelto (`-1`, `0`) elimina esa dimensión; `a:b` excluye `b` (largo `b-a`); `[:-1]` sin el último; `[1:]` sin el primero; `[::-1]` invertido; `np.argsort(-x)` índices de mayor a menor.
- **Máscaras:** usa `&`, `|`, `~` con paréntesis `(a == 1) & (b == 0)` (nunca `and`/`or`/`not`).
- **Ejes (`axis`/`dim`):** el eje nombrado **desaparece**; `keepdim=True` deja un `1` para poder dividir/multiplicar por broadcasting.
- **Formas:** `reshape` reacomoda bytes sin cambiar ejes (¡destruye fotos RGB!); `transpose`/`permute` cambia ejes de verdad (+ `np.ascontiguousarray`); `unsqueeze(d)` agrega `1`; `squeeze(d)` quita `1` (siempre especifica `d`); `cat` alarga eje existente; `stack` crea eje nuevo.
- **Tipos:** `uint8` (fotos `0–255`), `float32` (entradas/pesos redes; `float64` rompe PyTorch), `int64`/`.long()` (etiquetas `CrossEntropyLoss` e IDs `Embedding`).
- **Pandas:** `df["col"]` = 1D Series vs `df[["col"]]` = 2D DataFrame; `.loc` por nombre/máscara vs `.iloc` por posición; `to_csv(..., index=False)`.
