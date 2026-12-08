---
titulo: Sintaxis práctica de Python, NumPy y Pandas para defensa (P3–P7)
tags: [referencia, codigo, python, numpy, pandas, defensa]
categoria: referencia
---

# Sintaxis práctica de Python, NumPy y Pandas (Prácticas 3 a 7)

> **Cómo usar esta guía:** cuando el docente señala una línea al azar en tus notebooks (`practica3` a `practica7`) y pregunta *"¿qué hace exactamente esta línea?"* o *"¿qué devuelve esto?"*, casi nunca te trabas en la teoría del Deep Learning, sino en un trozo de sintaxis intermedia (`[:, -1, :]`, `~mascara`, `axis=(0, 1)`, `deepcopy`, `*lote`, `iloc`). Aquí tienes **solo los trucos reales que aparecen en tus notebooks**, explicados con sus formas (*shapes*), qué devuelven y qué rompe si los cambias.

---

## 1. Slicing e indexación multidimensional

> [!TIP] Regla de oro para leer corchetes `[a, b, c]`
> Cada coma separa **una dimensión (eje)** del tensor o arreglo:
> - `:` significa **"todo este eje completo"**.
> - `inicio:fin` incluye `inicio` y **NO incluye `fin`** (intervalo `[inicio, fin)`).
> - Índices negativos cuentan desde el final: `-1` es el último, `-2` el penúltimo.
> - Un número fijo (como `0` o `-1`) **elimina esa dimensión**; un rango (como `0:1` o `:`) **la conserva**.

### 1.1. `x[:, -1, :]` vs `x[:, 0, :]` — Extraer un paso temporal (P5, P6, P7)

En una RNN/LSTM/GRU con `batch_first=True` o en un Transformer, la salida tiene 3 dimensiones:
`(lote, pasos_temporales, unidades)` → por ejemplo `(128, 250, 64)`.

```python
# P5 (Celda 5): último estado oculto de la RNN/LSTM/GRU
ultimo_paso = salidas_por_paso[:, -1, :]   # (128, 250, 64) -> (128, 64)

# P6 (Celda 39): vector del token [CLS] en la posición 0 del Transformer
resumen_cls = x[:, 0, :]                   # (256, 64, 256) -> (256, 256)

# P4 (Celda 14): extraer un canal RGB de todas las fotos NHWC
valores_canal = imagenes[:, :, :, canal]   # (50000, 32, 32, 3) -> (50000, 32, 32)
```

- **Cómo leer `salidas_por_paso[:, -1, :]` en voz alta:** *"De las 128 secuencias del lote (`:`), quédate solo con el **último** paso temporal (`-1`) y conserva sus 64 características (`:`)."*
- **¿Por qué desaparece la dimensión del medio?** Porque `-1` elige un solo índice, reduciendo de 3D `(128, 250, 64)` a 2D `(128, 64)`, justo lo que espera `nn.Linear(64, salidas)`.
- **Trampa de examen:** en P5 el relleno (`<PAD>` o silencio) se puso **al inicio** para que `-1` sea una palabra/sonido real. En P6 (SNLI) el relleno va **al final**, así que usar `[:, -1, :]` leería puro `[PAD]`; por eso se usa `[:, 0, :]` (`[CLS]`).

---

### 1.2. `y[:, :-1]` vs `y[:, 1:]` — Desplazamiento de 1 token (*Teacher Forcing*, P6)

En traducción Seq2Seq / Transformer, durante el entrenamiento el decodificador aprende a predecir **el siguiente token** en cada posición. Si una secuencia completa con inicio y fin es `y = [BOS, "hola", "mundo", EOS]`:

```text
Secuencia completa y:    [ BOS,  "hola",  "mundo",  EOS ]
y[:, :-1]  (entrada):    [ BOS,  "hola",  "mundo"       ]   <- todo menos el ÚLTIMO
y[:, 1:]   (objetivo):   [       "hola",  "mundo",  EOS ]   <- todo menos el PRIMERO
                           ↓       ↓         ↓
                         predice predice   predice
```

- `[:-1]` = desde el principio hasta el último **sin incluirlo**.
- `[1:]` = desde el índice `1` hasta el final (salta el índice `0`).
- **Cómo está escrito en tu P6 (Celda 15):** haces exactamente el mismo desplazamiento de 1 paso al construir las matrices:
  ```python
  destino_entrada = rellenar([ids_es[i] for i in posiciones], [ID_BOS], [])   # [BOS] + frase
  destino_salida  = rellenar([ids_es[i] for i in posiciones], [], [ID_EOS])   # frase + [EOS]
  ```
- Y en **decodificación voraz** (P6, Celda 23), en cada paso `paso` se pasa el prefijo generado hasta ahora:
  ```python
  siguiente = ultimo_paso_argmax(modelo, fuente, destino[:, :paso + 1])
  ```
  `:paso + 1` toma las columnas `0, 1, ..., paso` (en `paso=0` toma solo `[BOS]`).

---

### 1.3. `arr[::-1]`, `np.argsort(x)[::-1][:k]` y `np.argsort(-x)[:k]` — Top-k de mayor a menor (P4, P5, P7)

El slicing admite un **tercer número (el paso o *step*)**: `arr[inicio:fin:paso]`.
- `arr[::-1]` recorre el arreglo **al revés** (paso `-1`), invirtiendo su orden.
- `np.argsort(x)` **NO devuelve los valores ordenados** (eso es `np.sort`), sino los **índices** que ordenarían `x` de **menor a mayor**.

Para obtener los índices de los **$k$ valores más grandes** existen dos formas idénticas en resultado:

```python
# Forma 1: ordenar ascendente, invertir con [::-1] y tomar los primeros k
top_k = np.argsort(puntajes)[::-1][:k]

# Forma 2 (la más usada en tus notebooks P5 y P7): negar el arreglo para que el mayor sea el menor
orden = errores[np.argsort(-seguridad)]                     # P5 Celda 40: errores más confiados primero
orden = np.argsort(-importancias, axis=1)                   # P7 Celda 5: borrado por importancia
mejor = candidatos[np.argsort(-probabilidades_cnn[candidatos, clase])][:1]  # P7 Celda 19
```

- **En P4 (Celda 20):** `orden_svhn = np.argsort(contraste_svhn)` (sin signo `-`) ordena de **menor a mayor** para ver las 10 fotos más borrosas/planas (`orden_svhn[:10]`).
- **Trampa de examen:** si confundes `np.sort` con `np.argsort`, obtendrás los números de contraste (ej. `4.2, 5.1`), no el número de imagen (`#14203`) que necesitas para hacer `imagenes[indice]`.

---

### 1.4. `arr[i : i + ventana]` — Ventanas deslizantes, parches y oclusión (P4, P5, P7)

Cuando el fin es `inicio + ancho`, el trozo extraído tiene **siempre exactamente longitud `ancho`** (porque `(i + w) - i = w`):

```python
# P4 (Celda 25): parche 3x3 sobre imagen 6x6 en convolución manual
ventana = imagen[fila : fila + alto_kernel, columna : columna + ancho_kernel]

# P5 (Celda 16): ventana temporal de 48 horas consecutivas en Jena
X.append(datos[posicion : posicion + PASOS_ENTRADA])        # forma (48, 19)

# P7 (Celda 39): tapar una ventana de 10 instantes con ceros en ECG5000
tapadas[:, inicio_ventana : inicio_ventana + ventana] = 0   # modifica columnas [i, i+10)

# P7 (Celda 23): tapar el centro 16x16 de imágenes 32x32
mascara_centro[:, :, 8:24, 8:24] = True                     # 24 - 8 = 16 píxeles
```

- **Truco del tope del bucle `range(0, N - ventana + 1, paso)`:** el `+ 1` es obligatorio porque `range` excluye el límite superior; sin `+ 1`, te saltarías la última ventana válida al final del arreglo.

---

### 1.5. `probs[:, 1]` e indexación avanzada `probs[filas, clases]` (P5, P7)

En clasificación binaria, `predict_proba(X)` devuelve una matriz `(N, 2)`:
- columna `0` = $P(\text{clase } 0)$ (negativa, ej. `<=50K`),
- columna `1` = $P(\text{clase } 1)$ (positiva, ej. `>50K`).

```python
# P7 (Celda 5): ROC-AUC binario exige solo la probabilidad de la clase positiva
auc = roc_auc_score(y_real, probabilidades[:, 1])           # (N, 2) -> (N,)

# P5 (Celda 23): en regresión, Keras devuelve (N, 1); [:, 0] aplana a 1D (N,)
prediccion = modelo.predict(X_prueba_jena, verbose=0)[:, 0]
```

**Indexación avanzada pareada `matriz[filas, clases]` (muy preguntada en P7):**
```python
# P7 (Celdas 5, 19 y 39): sacar, de CADA fila i, la probabilidad/logit de SU clase clases[i]
filas = np.arange(cantidad)                                 # [0, 1, 2, ..., N-1]
p_original = funcion_probabilidad(entradas)[filas, clases]  # devuelve vector (N,)
puntajes = logits[torch.arange(len(clases), device=dispositivo), clases]
```
- **Qué devuelve:** para la fila `0` toma la columna `clases[0]`, para la fila `1` la columna `clases[1]`, etc. Resultado: un vector 1D `(N,)` con la puntuación de la clase de cada ejemplo (no una submatriz `N × N`).

---

### 1.6. Indexación booleana, máscaras y negación `~` (P3–P7)

En NumPy, Pandas y PyTorch, comparar un arreglo con un valor produce una **máscara booleana** (`True`/`False`) de la misma forma. Pasarla entre corchetes filtra solo los elementos `True`:

```python
# P3 / P4: filtrar todas las fotos cuya etiqueta sea `clase`
fotos_clase = imagenes_entrenamiento[etiquetas_entrenamiento == clase]

# P6 (Celda 29): eliminar filas de SNLI sin consenso (-1)
tabla = tabla[tabla["label"] != -1].reset_index(drop=True)

# P7 (Adult): filtrar filas que no sean "?" (si no se usó na_values="?")
df_limpio = df[df["ocupacion"] != "?"]

# P6 (Celda 5): NEGACIÓN bit a bit (~) en máscara de padding
# mascara = (tokens != 0) -> True en palabras reales, False en PAD
# PyTorch MultiheadAttention pide lo opuesto: True = ignorar -> usamos ~mascara
h, _ = self.atencion(h, h, h, key_padding_mask=~mascara, need_weights=False)

# P7 (Celda 88): ~es_mujer invierte True/False para seleccionar a los hombres
shap_por_atributo[~es_mujer].mean()

# P7 (Celda 44): combinar DOS condiciones con & (Y) y paréntesis obligatorios
falsos_normales = np.where((y_prueba_ecg != 0) & (prediccion_lstm == 0))[0]
```

> [!WARNING] Trampa clásica: `&`, `|`, `~` vs `and`, `or`, `not`
> Con arreglos NumPy, Series de Pandas o tensores PyTorch **NUNCA** puedes usar `and`, `or` ni `not` (lanzan `ValueError: The truth value of an array is ambiguous`). Siempre se usan **`&` (AND)**, **`|` (OR)** y **`~` (NOT)**, y cada comparación **debe ir entre paréntesis** `(a == 1) & (b == 0)` porque `&` tiene mayor precedencia que `==`.

---

## 2. Ejes (`axis` en NumPy / `dim` en PyTorch) y Broadcasting

### 2.1. La regla mental infalible para `axis` / `dim`

> [!IMPORTANT] Regla infalible del eje que desaparece
> **El número de eje que pones en `axis=` (NumPy/Pandas) o `dim=` (PyTorch) es el eje que se COLAPSA (desaparece del `shape` resultante).**

Compruébalo sobre una matriz 2D de forma `(filas, columnas) = (1000, 10)`:

| Operación | Eje indicado | Qué se colapsa | `shape` de salida | Ejemplo real en tus notebooks |
|---|---|---|---|---|
| `.mean(axis=0)` | `0` (filas) | Todas las filas se promedian | `(10,)` — 1 valor por **columna** | P3/P4: `(6000, 28, 28).mean(axis=0) → (28, 28)` imagen promedio. P5 Jena: media por variable. |
| `.mean(axis=1)` / `.std(axis=1)` | `1` (columnas) | Todas las columnas se colapsan | `(1000,)` — 1 valor por **fila** | P4: contraste por foto `(73257, 3072).std(axis=1) → (73257,)`. P6: `(tokens != 0).sum(dim=1)` largo de cada frase. |
| `.softmax(dim=-1)` | `-1` (último eje) | El último eje siempre | Misma forma, suma `1` en el último eje | P6: `torch.softmax(puntajes, dim=-1)` sobre las posiciones fuente `S` sin importar si el tensor es 2D o 3D. |
| `.mean(axis=(0, 1))` | `(0, 1)` (dos ejes) | Colapsa muestras **y** tiempo a la vez | `(20,)` — 1 media por coeficiente | **P5 ICBHI (Celda 50):** `(4908, 157, 20).mean(axis=(0, 1)) → (20,)`. Si usaras `axis=0`, los primeros pasos de silencio darían `std = 0` → `NaN`! |
| `.mean(dim=(2, 3))` | `(2, 3)` (alto y ancho) | Colapsa todo el plano espacial `H × W` | `(N, 128)` — 1 valor por canal | **P7 CIFAR (Celdas 14 y 19):** Global Average Pooling y pesos $\alpha_k$ de Grad-CAM sobre `(N, 128, 8, 8)`. |

---

### 2.2. `keepdims=True` / `keepdim=True` y Broadcasting

Cuando colapsas un eje, ese eje desaparece. Si necesitas **volver a dividir o multiplicar** el resultado contra el tensor original (por ejemplo, normalizar filas para que sumen `1`), `keepdims=True` (NumPy) o `keepdim=True` (PyTorch) **deja un `1` en el lugar del eje colapsado** para que el *broadcasting* funcione:

```python
# P7 (Celda 63): renormalizar cada fila de Attention Rollout para que sume 1
# matriz tiene forma (T, T)
# matriz.sum(dim=-1)               -> forma (T,)    ¡CUIDADO! al dividir dividiría por columnas
# matriz.sum(dim=-1, keepdim=True) -> forma (T, 1)  cada fila se divide por SU propia suma
matriz = matriz / matriz.sum(dim=-1, keepdim=True)

# P7 (Celda 19): Grad-CAM — multiplicar 1 peso por cada mapa 8x8
pesos = gradientes.mean(dim=(2, 3), keepdim=True)   # (N, 128, 8, 8) -> (N, 128, 1, 1)
cam = torch.relu((pesos * mapas).sum(dim=1, keepdim=True))  # (N, 128, 1, 1) * (N, 128, 8, 8) -> (N, 1, 8, 8)
```

**Cómo funciona el *broadcasting* (en 2 pasos):**
1. Alinea los dos `shape` **por la derecha**.
2. Dos dimensiones son compatibles si **son iguales** o **una de ellas vale `1`** (la de `1` se "estira" virtualmente sin copiar memoria).

```text
Ejemplo P5 ICBHI (Z-score):       Ejemplo P7 Grad-CAM:             Ejemplo P6 Atención Bahdanau:
X:          (4908, 157, 20)       mapas: (N, 128, 8, 8)            consulta: (B, T, 1, d)
media_mfcc: (           20)       pesos: (N, 128, 1, 1)            claves:   (B, 1, S, d)
---------------------------       ---------------------            ----------------------
Resultado:  (4908, 157, 20)       Res.:  (N, 128, 8, 8)            Res.:     (B, T, S, d)
```

> [!WARNING] La trampa mortal del broadcasting accidental `(N, 1) - (N,)` (P5)
> Si `pred` tiene forma `(10467, 1)` y `real` tiene forma `(10467,)`, Python alinea por la derecha `(10467, 1)` contra `(1, 10467)` y crea silenciosamente una **matriz gigante `(10467, 10467)`** (400 MB y error totalmente falso). Por eso en P5 siempre aplanamos con `[:, 0]` (Keras) o `salida.squeeze(1)` (PyTorch) antes de restar o pasar a `MSELoss` / `BCEWithLogitsLoss`.

---

### 2.3. `argmax` y `argmin` — De probabilidades/logits a índice de clase (P3–P7)

```python
# P3–P7: elegir la clase ganadora en cada fila (colapsa el eje de clases)
prediccion_keras = probabilidades_keras.argmax(axis=1)     # (10000, 10) -> (10000,) enteros 0..9
siguiente = logits[:, -1, :].argmax(dim=-1)                # P6: (B, 8000) -> (B,) token más probable

# P3 (Celda 32): encontrar en qué época ocurrió la menor val_loss
mejor_epoca = np.argmin(historial["val_loss"]) + 1         # +1 porque los índices empiezan en 0
```

- **Nota clave:** `argmax` sobre **logits** da exactamente el mismo índice que sobre **probabilidades** (`softmax`), porque `softmax` es estrictamente creciente.

---

## 3. Cambiar formas y ejes (`reshape`, `transpose`, `squeeze`, `unsqueeze`, `stack`, `cat`)

| Operación | NumPy | PyTorch | Qué hace con el `shape` |
|---|---|---|---|
| **Reorganizar** (mismo total de elementos) | `a.reshape(-1, 784)` | `t.reshape(-1, 784)` / `t.flatten(1)` | Cambia la rejilla manteniendo el orden en memoria |
| **Intercambiar ejes** | `a.transpose(0, 3, 1, 2)` / `a.T` | `t.permute(0, 3, 1, 2)` | Reordena dimensiones de verdad (ej. NHWC ↔ NCHW) |
| **Agregar eje de tamaño 1** | `a[:, None]` / `a[None, ...]` | `t.unsqueeze(0)` / `t.unsqueeze(-1)` | `(N,) → (N, 1)` o `(140,) → (140, 1)` |
| **Quitar eje(s) de tamaño 1** | `a.squeeze(axis=1)` | `t.squeeze(1)` / `t.squeeze(-1)` | `(128, 1) → (128,)` |
| **Unir creando eje NUEVO** | `np.stack([a, b], axis=0)` | `torch.stack(lista)` | Dos `(4, 64, 64)` → `(2, 4, 64, 64)` |
| **Pegar en eje EXISTENTE** | `np.concatenate([a, b], axis=0)` / `np.vstack` | `torch.cat([a, b], dim=1)` | Dos `(128, 256)` en `dim=1` → `(128, 512)` |

### 3.1. `reshape(-1, 784)` y `.ravel()` / `.flatten(1)` (P3, P4, P7)

El **`-1` en `reshape`** le dice a NumPy/PyTorch: *"calcula automáticamente el tamaño de este eje para que el producto de dimensiones siga igual"*. Solo puede haber **un `-1`**.

```python
# P3 (Celda 19): aplanar (60000, 28, 28) -> (60000, 784) para la DNN
X = imagenes_entrenamiento.reshape(-1, 784)         # -1 se calcula como 60000

# P4 (Celda 20): aplanar cada foto RGB a un vector 1D de 3072 valores
contraste = imagenes_svhn.reshape(len(imagenes_svhn), -1).std(axis=1)  # -1 = 32*32*3 = 3072

# P3/P4: .ravel() aplana TODO a un solo vector 1D (47 millones de píxeles)
frecuencia = np.bincount(imagenes_entrenamiento.ravel(), minlength=256)

# P7 (Celda 19): flatten(1) aplana desde el eje 1 en adelante (conserva el lote N)
maximos = cam.flatten(1).max(dim=1).values          # (N, 32, 32) -> (N, 1024) -> (N,)
```

---

### 3.2. `transpose(0, 2, 3, 1)` vs `transpose(0, 3, 1, 2)` y `np.ascontiguousarray` (P4, P7)

Keras y Matplotlib usan **NHWC** `(N, Alto, Ancho, Canales)`; PyTorch exige **NCHW** `(N, Canales, Alto, Ancho)`:

```python
# P4 (Celda 4): SVHN viene NCHW (N, 3, 32, 32) -> pasarlo a NHWC (N, 32, 32, 3)
# Los números (0, 2, 3, 1) indican qué eje antiguo va en cada nueva posición:
#   nuevo eje 0 = antiguo 0 (N)
#   nuevo eje 1 = antiguo 2 (H)
#   nuevo eje 2 = antiguo 3 (W)
#   nuevo eje 3 = antiguo 1 (C)
imagenes_svhn = np.ascontiguousarray(svhn_entrenamiento.data.transpose(0, 2, 3, 1))

# P4 (Celda 34) y P7 (Celda 12): camino inverso NHWC -> NCHW para PyTorch
X_nchw = np.ascontiguousarray(X_nhwc.transpose(0, 3, 1, 2))
```

- **¿Por qué `np.ascontiguousarray(...)`?** `.transpose()` no mueve bytes en RAM; solo cambia los saltos (*strides*) con los que lee la memoria. `ascontiguousarray` reescribe los bytes en orden contiguo, evitando operaciones lentas, errores al pasar a PyTorch o sorpresas con `.tobytes()`.
- **Trampa mortal de examen:** *"¿Qué pasa si usas `.reshape(-1, 32, 32, 3)` en vez de `.transpose(0, 2, 3, 1)`?"* **No da error de Python**, pero destruye por completo la imagen (mezcla píxeles de los canales R, G y B en franjas sin sentido) porque `reshape` no intercambia ejes.

---

### 3.3. `arr.T` — Transpuesta rápida 2D (P4, P5, P7)

`.T` invierte el orden de los ejes (en 2D intercambia filas y columnas):
```python
# P5 (Celda 49): librosa devuelve (20 coeficientes, 157 pasos); la RNN espera (157 pasos, 20 coefs)
secuencias.append((indice, mfcc.T))                 # (20, 157) -> (157, 20)

# P4 (Celda 32): girar un kernel vertical 3x3 para detectar bordes horizontales
mapa_horizontal = convolucion_manual(avion, kernel.T, sesgo)

# P7 (Celda 82): agrupar 91 columnas one-hot de SHAP en 12 atributos originales
shap_por_atributo = pd.DataFrame(valores_shap.values, columns=nombres_columnas).T.groupby(columna_original).sum().T
```
*(Esa línea de P7 transpone para que las 91 columnas pasen a ser filas, agrupa y suma por `columna_original`, y vuelve a transponer `.T` para recuperar `(3000 personas, 12 atributos)`.)*

---

### 3.4. `unsqueeze` / `None` (agregar eje de tamaño 1) vs `squeeze` (quitarlo) (P5, P6, P7)

```python
# AGREGAR dimensión de tamaño 1 (para canal, lote o broadcasting):
estados, _ = self.lstm(x.unsqueeze(-1))             # P7 ECG: (N, 140) -> (N, 140, 1) porque LSTM pide 3D
resumen = (atencion.unsqueeze(-1) * estados).sum(dim=1)  # (N, 140, 1) * (N, 140, 128)
x = x + self.posiciones[None, :tokens.shape[1], :]  # P6: (T, d) -> (1, T, d) para sumar a (B, T, d)
importancia[:, i:i + w] += caida[:, None]           # P7: (N,) -> (N, 1) para sumar a (N, 10)
cam_norm = cam / maximos[:, None, None]             # P7: (N,) -> (N, 1, 1) para dividir a (N, 32, 32)

# QUITAR dimensión de tamaño 1:
salida = salida.squeeze(1)                          # P5 Jena/IMDB: (128, 1) -> (128,)
puntajes = self.puntaje(estados).squeeze(-1)        # P7 ECG: (N, 140, 1) -> (N, 140)
```
> [!TIP] Siempre especifica el eje en `squeeze(1)` o `squeeze(-1)`
> Llamar `salida.squeeze()` **sin argumento** borra **todos** los ejes de tamaño `1`: si tu último mini-lote tiene solo `1` ejemplo (`(1, 1)`), ¡lo convertiría en un escalar `()` y rompería el resto del código!

---

### 3.5. `stack` vs `concatenate` / `cat` / `vstack` (P5, P6, P7)

La diferencia en una frase: **`stack` añade una dimensión nueva; `concatenate`/`cat` alarga una dimensión que ya existe.**

```python
# CONCATENATE / CAT / VSTACK (mismo número de dimensiones):
# P5/P6/P7: juntar predicciones de varios lotes [(1000, 10), (1000, 10), ...] -> (10000, 10)
return np.concatenate(resultados)                   # por defecto axis=0 (apila filas)

# P6 (Celda 39): unir estado oculto adelante (B, 256) + atrás (B, 256) -> (B, 512)
resumen = torch.cat([ultimo_estado[0], ultimo_estado[1]], dim=1)

# P7 (Celda 28): apilar verticalmente TRAIN (500, 141) y TEST (4500, 141) -> (5000, 141)
datos_ecg = np.vstack([train_ecg, test_ecg])

# STACK (crea un eje nuevo al inicio):
# P7 (Celda 63): salida.attentions es una tupla de 4 tensores (1, 4, T, T) -> (4, 1, 4, T, T)
atenciones = torch.stack(salida.attentions)[:, 0].cpu()   # (4 capas, 4 cabezas, T, T)
```

---

## 4. Tipos de datos y operaciones NumPy frecuentes

### 4.1. `uint8` vs `float32` vs `float64` vs `int64` (`long`)

| Tipo (`dtype`) | Bytes | Rango / uso en tus notebooks | Qué pasa si te equivocas de tipo |
|---|---|---|---|
| `uint8` | 1 B | Píxeles crudos `0–255` (P3, P4, P7). **No admite `NaN` ni negativos.** | Si restas dos `uint8` (ej. `10 - 20`), da **overflow** (`246` en vez de `-10`). |
| `float32` | 4 B | Entradas normalizadas y pesos de redes neuronales. Mitad de RAM que `float64`. | En NumPy, `imagen / 255.0` sin `.astype("float32")` sube a **`float64`** (`Double`), y **PyTorch falla** con `RuntimeError: expected scalar type Float but found Double`. |
| `int64` / `.long()` | 8 B | Etiquetas de clase (`0..C-1`) e IDs de tokens (`0..V-1`). | `nn.CrossEntropyLoss` y `nn.Embedding` exigen estrictamente `torch.long` (`int64`); con `float32` o `int32` lanzan `RuntimeError`. |
| `bool` | 1 B | Máscaras (`tokens != 0`, `terminada`, `es_mujer`). En sumas/medias: `True=1`, `False=0`. | `(pred == real).mean()` calcula directamente la **accuracy**! |

- **Por qué `.astype("float32") / 255.0` (y no solo `/ 255`):** convertir primero a `float32` ahorra 4× menos pico de RAM que dejar que NumPy convierta temporalmente a `float64`; además en Python 3 `/` siempre hace división decimal (en Python 2 `/ 255` sobre enteros truncaba a `0`, por eso sigue siendo buena práctica escribir `255.0`).

---

### 4.2. `np.unique`, `np.bincount` y `.tobytes()` (P3, P4, P7)

```python
# P3 (Celda 16): encontrar imágenes idénticas fila por fila (axis=0)
unicas, grupo_de_cada_imagen, repeticiones = np.unique(
    imagenes_planas, axis=0, return_inverse=True, return_counts=True
)
# unicas: filas únicas | return_inverse: a qué grupo pertenece cada fila | return_counts: cuántas copias tiene cada grupo

# P3/P4/P7: contar enteros no negativos 0..K rapidísimo (mucho más rápido que plt.hist o unique)
frecuencia = np.bincount(imagenes.ravel(), minlength=256)   # minlength=256 asegura siempre largo 256
conteo_clases = np.bincount(y_train_ecg, minlength=5)

# P3/P4: convertir cada imagen en bytes inmutables para meterla en un set() o dict
huella = imagen.tobytes()
if huella in huellas_entrenamiento: ...
```
- **¿Por qué `.tobytes()`?** Un `np.ndarray` es mutable, así que Python no puede calcularle un *hash* (`TypeError: unhashable type: 'numpy.ndarray'`). Convertirlo a `bytes` permite buscar duplicados y fugas train/test en $O(1)$ (~0.2 s en vez de horas).

---

### 4.3. `sin`/`cos`, `clip`, `np.where`, `zeros`/`triu`/`eye`, `savez` y `loadtxt`

- **Codificación cíclica y posicional (`np.sin` / `np.cos`, P5 y P6):**
  ```python
  # P5 Jena (Celda 15): convierte la hora del día (0..86400 s) en un punto del círculo unitario
  jena_horario["hora sen"] = np.sin(segundos * 2 * np.pi / DIA)
  jena_horario["hora cos"] = np.cos(segundos * 2 * np.pi / DIA)
  ```
  Así las `23:59` y las `00:00` quedan a distancia ~0, no en extremos opuestos (`23` vs `0`).

- **Recortar rangos (`np.clip` / `.clamp`, P7):**
  ```python
  imagen = np.clip(imagen, 0, 1)                   # fuerza todo valor <0 a 0 y >1 a 1
  maximos = cam.flatten(1).max(dim=1).values.clamp(min=1e-8)   # evita división por cero
  ```

- **Las DOS caras de `np.where` (¡pregunta trampa clásica!):**
  ```python
  # USO 1 — Con 1 argumento: devuelve tupla con los ÍNDICES donde la condición es True
  errores = np.where(prediccion != y_prueba)[0]    # ¡[0] saca el arreglo 1D de la tupla (array([...]),)!

  # USO 2 — Con 3 argumentos: if/else vectorizado elemento a elemento: np.where(cond, si_True, si_False)
  signo = np.where(clase_personas == 1, 1.0, -1.0) # P7 Celda 90: +1 si predijo >50K, -1 si predijo <=50K
  ```

- **Matrices base y máscara causal (`zeros`, `ones`, `triu`, `eye`, P6 y P7):**
  ```python
  # P6 (Celda 5): matriz booleana triangular superior estricta (diagonal=1 excluye la diagonal principal)
  futuro = torch.triu(torch.ones(pasos, pasos, dtype=torch.bool, device=x.device), diagonal=1)
  # diagonal=1 -> posición (i, j) es True solo si j > i (tokens futuros prohibidos)

  # P7 (Celda 63): matriz identidad T×T para la conexión residual de Attention Rollout
  identidad = torch.eye(atenciones.shape[-1])
  ```

- **Caché comprimido `.npz` y lectura segura `ndmin=2` (P5):**
  ```python
  # P5 (Celda 49): guardar y recargar el tensor MFCC (6898, 157, 20) en < 1 segundo
  np.savez_compressed(ruta_cache, X=X_icbhi)       # guarda diccionario de arrays con clave "X"
  X_icbhi = np.load(ruta_cache)["X"]               # recarga por nombre de clave

  # P5 (Celda 44): leer un .txt garantizando SIEMPRE 2D aunque tenga solo 1 fila
  anotaciones = np.loadtxt(ruta[:-4] + ".txt", ndmin=2)
  ```

---

## 5. Sintaxis intermedia de Python que el docente pregunta

### 5.1. `=` (referencia) vs `.copy()` (superficial) vs `copy.deepcopy()` (profunda)

> [!CAUTION] ¡CRÍTICO en Early Stopping (P5, P6, P7)!
> En Python, `a = b` **NO copia el objeto**: solo crea otra etiqueta apuntando a la misma dirección de memoria.

```python
# MAL (bug grave en Early Stopping):
mejores_pesos = modelo.state_dict()                 # solo apunta a los tensores internos del modelo;
                                                    # en la siguiente época Adam los sobrescribe!

# MAL (copia superficial):
mejores_pesos = modelo.state_dict().copy()          # copia el diccionario, pero sus valores (los tensores)
                                                    # siguen siendo los mismos tensores que Adam modifica!

# BIEN (P5 Celda 6, P6 Celda 6, P7 Celda 5):
mejores_pesos = copy.deepcopy(modelo.state_dict())  # duplica el diccionario Y cada tensor de pesos
...
modelo.load_state_dict(mejores_pesos)               # restaura la foto exacta de la mejor época
```

- Con un array NumPy 1D/2D simple (como en P7 `tapadas = senales.copy()` o `persona_cambiada = df.iloc[[i]].copy()`), `.copy()` sí basta porque sus elementos son números planos, no objetos mutables anidados.

---

### 5.2. Gestores de contexto `with ...:` (P3–P7)

`with` garantiza ejecutar una acción de **entrada** y otra de **salida/limpieza** automáticamente al terminar el bloque (incluso si ocurre un error dentro):

| Bloque `with` en tus notebooks | Qué activa al entrar y qué deshace al salir |
|---|---|
| `with torch.no_grad():` | Apaga el motor de derivadas (*autograd*) para inferencia/validación (ahorra RAM y tiempo); lo reactiva al salir. **No apaga Dropout** (eso lo hace `modelo.eval()`). |
| `with open(ruta, encoding="utf8") as f:` | Abre el archivo `.txt` (P5 IMDB) y lo **cierra automáticamente** al salir del bloque. |
| `with zipfile.ZipFile(ruta_zip) as archivo:` | Abre el `.zip` (P6 Tatoeba, P7 ECG/Adult) para leer archivos internos sin descomprimir en disco y lo cierra al salir. |
| `with torch.backends.cudnn.flags(enabled=False):` | Desactiva temporalmente cuDNN solo durante Gradientes Integrados sobre la BiLSTM en modo `eval()` (P7 Celda 39), porque cuDNN prohíbe calcular gradientes de RNN en modo `eval()`. Al salir lo restaura. |

---

### 5.3. Clases y herencia en PyTorch: `class MiRed(nn.Module)`, `self`, `super().__init__()`

```python
class RedDNN(nn.Module):                    # hereda toda la maquinaria de PyTorch (.parameters(), .to(), .eval(), state_dict())
    def __init__(self, tasa_dropout):       # constructor: se ejecuta al crear el objeto RedDNN(0.3)
        super().__init__()                  # OBLIGATORIO: inicializa nn.Module antes de registrar capas
        self.oculta1 = nn.Linear(784, 256)  # self = esta instancia concreta; asignarlo aquí registra sus pesos

    def forward(self, x):                   # define el flujo de datos entrada -> salida
        return self.oculta1(x)
```

- **¿Qué pasa si olvidas `super().__init__()`?** PyTorch lanza `AttributeError: cannot assign module before Module.__init__() call` en la primera capa.
- **¿Por qué llamamos `modelo(imagenes)` y NO `modelo.forward(imagenes)`?** `modelo(x)` ejecuta `nn.Module.__call__`, que dispara los *hooks* (como los de Grad-CAM o inspección) y luego llama a `forward(x)`. Llamar `.forward(x)` directamente se salta los hooks.

---

### 5.4. Desempaquetado de tuplas y el guion bajo `_`

En Python puedes asignar varios elementos de una tupla/lista en una sola línea, y por convención **`_` significa "este valor existe, pero lo descarto a propósito"**:

```python
# Ignorar etiquetas al iterar un DataLoader o solo usar las entradas
for x, _ in cargador: ...

# P5 (Celda 5): RNN/GRU devuelven (salidas, h_n) y LSTM devuelve (salidas, (h_n, c_n))
# Descartar el 2.º elemento con _ permite el MISMO código para las 3 arquitecturas
salidas_por_paso, _ = self.recurrente(x)

# P6 (Celda 39): desempaquetado ANIDADO de LSTM -> solo queremos h_n (ignora salidas y c_n)
_, (ultimo_estado, _) = self.lstm(empaquetado)

# P5 (Celda 49): librosa.load devuelve (audio, frecuencia); descartamos la frecuencia
audio_completo, _ = librosa.load(archivo, sr=FRECUENCIA)

# P7 (Celda 95): iterrows() devuelve (indice_df, fila); descartamos indice_df
for posicion, (_, fila) in enumerate(mostrar_fidelidad.iterrows()): ...
```

---

### 5.5. `enumerate`, `zip`, `Counter` y `.get(clave, defecto)`

- **`enumerate(iterable)`** entrega pares `(indice, elemento)` (`0, 1, 2...`) sin llevar un contador manual `i += 1`:
  ```python
  for posicion, nombre in enumerate(["Seq2Seq + atención", "Transformer"]): ...   # P6
  mapa = {nombre: i for i, nombre in enumerate(CLASES_PUBMED)}                   # P7: {'BACKGROUND': 0, ...}
  ```
- **`zip(lista_a, lista_b)`** recorre dos listas en paralelo formando pares `(a_i, b_i)`:
  ```python
  dict(zip(CLASES_ECG, probabilidades_lstm[indice].round(2)))  # P7: {'Normal': 0.38, 'R-on-T': 0.12, ...}
  ```
- **`Counter()`** (`collections.Counter`) es un diccionario especializado para contar frecuencias:
  ```python
  conteo_palabras = Counter()
  conteo_palabras.update(tokens)             # suma +1 por cada palabra
  top_vocab = conteo_palabras.most_common(19998)  # devuelve [(palabra, freq), ...] de mayor a menor
  ```
- **`diccionario.get(clave, valor_por_defecto)`** busca `clave` **sin lanzar `KeyError`** si no existe:
  ```python
  # P5 IMDB (Celda 33): si la palabra no está en el vocabulario top-20k, devuelve 1 (<OOV>)
  numeros.append(palabra_a_numero.get(palabra, 1))

  # P6/P7 (Celda 3): lee la variable de entorno; si no existe devuelve None (!= "1" -> False)
  MODO_PRUEBA = os.environ.get("PRACTICA6_PRUEBA") == "1"
  ```

---

### 5.6. Expresión ternaria, comprensiones, `lambda` y `*args` / `**kwargs`

- **Expresión ternaria (`valor_si_True if condicion else valor_si_False`):** un `if/else` compacto en una sola línea que devuelve un valor:
  ```python
  dispositivo = "cuda" if torch.cuda.is_available() else "cpu"      # P5/P6/P7
  limite = 4000 if nombre == "train" else 800                       # P6
  ```
- **Comprensión de lista (`[expr for x in iterable if cond]`):** construye una lista en una línea sin `.append()` manual:
  ```python
  # P7 (Celda 88): quedarse con todas las columnas excepto sexo_* y raza_* (modelo "ciego")
  columnas_ciegas = [c for c in nombres_columnas if not (c.startswith("sexo_") or c.startswith("raza_"))]
  ```
- **`lambda` (función anónima de una sola expresión):**
  ```python
  # P5 (Celda 58): elegir el diccionario con mayor campo "valor" (F1 macro)
  mejor = max(filas_icbhi, key=lambda fila: fila["valor"])

  # P7 (Celda 23): traducir cada entero de clase a su nombre
  pd.Series(prediccion).map(lambda c: CLASES_CIFAR[c])
  ```
- **`*args` / `**kwargs` y el operador de desempaquetado `*` al llamar funciones:**
  - En una **definición** `def f(*args, **kwargs):`, `*args` agrupa argumentos posicionales extra en una **tupla**, y `**kwargs` agrupa argumentos con nombre (`lr=0.001`) en un **diccionario**.
  - En una **llamada** `modelo(*lote)` (P6, Celda 6), `*lote` hace lo inverso: **desempaqueta** la lista/tupla `lote` como argumentos separados:
    - si `lote = [fuente, destino]` (Tatoeba) → llama `modelo(fuente, destino)`;
    - si `lote = [tokens, segmentos]` (SNLI) → llama `modelo(tokens, segmentos)`;
    - si `lote = [ids, segmentos, mascara]` (BERT) → llama `modelo(ids, segmentos, mascara)`.
    Así un **único** bucle `entrenar_pytorch` sirve para modelos con 1, 2 o 3 entradas!

---

### 5.7. Rutas, entorno y f-strings con formato

```python
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"       # configura variable de entorno (ANTES de import tensorflow!)
os.makedirs(DIR_SALIDAS, exist_ok=True)        # crea la carpeta (y padres); exist_ok=True evita FileExistsError
if not os.path.exists(ruta_zip): ...           # comprueba si el archivo ya está en disco (para no redescargar)
os.path.join(DIR_SALIDAS, "modelo.pt")         # une rutas de forma segura en Windows (\) y Linux/Colab (/)

# f-strings con especificadores de formato (tras los dos puntos `:`):
f"{val:.4f}"        # número decimal fijo con 4 decimales -> "0.8854"
f"{nombre:20s}"     # texto alineado a la izquierda en ancho fijo de 20 caracteres (tablas bonitas)
f"{tasa:.1%}"       # multiplica por 100 y agrega % con 1 decimal -> "88.5%"
```

---

### 5.8. Limpieza de texto: `re.sub`, `re.findall` y `unicodedata.normalize("NFC", ...)` (P5, P6)

```python
# P5 IMDB (Celda 29): extrae todas las palabras alfanuméricas conservando apóstrofos (don't, isn't)
re.findall(r"[a-z0-9']+", texto)

# P6 Tatoeba (Celda 13): unifica acentos compuestos (a + ´) en un único carácter (á) antes de tokenizar
texto = unicodedata.normalize("NFC", texto).lower()
texto = re.sub(r"\s+", " ", texto).strip()     # colapsa múltiples espacios/tabs/saltos a un solo espacio

# P6 (Celda 6): convierte cualquier símbolo raro en "_" para formar nombres de archivo seguros
nombre_archivo = re.sub(r"[^A-Za-z0-9áéíóúñ]+", "_", nombre).strip("_")
# "Seq2Seq + atención" -> "Seq2Seq_atención"
```
- `[^...]` dentro de una regex significa **negación** ("todo carácter que NO esté en esta lista"), y `+` significa "uno o más seguidos".

---

## 6. Pandas esencial en tus notebooks (P5, P6, P7)

### 6.1. `df.loc` vs `df.iloc` y `.to_numpy()` / `.values`

| Selector | Cómo indexa | Ejemplo real en tus notebooks |
|---|---|---|
| **`df.loc[filas, cols]`** | Por **etiquetas/nombres** o **máscaras booleanas** | `jena_limpio.loc[jena_limpio[col] == -9999, col] = 0.0` (P5: selecciona filas donde vale `-9999` en esa columna y las sobrescribe con `0.0`). |
| **`df.iloc[pos_f, pos_c]`** | Por **posición entera** (`0, 1, 2...`), igual que NumPy | `comparacion_sexo.iloc[:, 0] - comparacion_sexo.iloc[:, 1]` (P7: resta columna 0 menos columna 1).<br>`datos.iloc[[persona]].copy()` (P7: doble corchete `[[persona]]` devuelve un **DataFrame de 1 fila** y no una Serie 1D, necesario para `transform()`). |
| **`.to_numpy()`** (o `.values`) | Convierte un `DataFrame` o `Series` a `np.ndarray` puro | `es_mujer = (datos["sexo"] == "Female").to_numpy()` (P7) — preferir `.to_numpy()` porque es explícito y funciona igual con tipos modernos de Pandas. |

---

### 6.2. Operaciones de diagnóstico, agrupación, remuestreo y exportación

```python
# 1. Conteo de valores faltantes (NaN) por columna (P5 Jena, P7 Adult)
df.isna().sum()                                # Serie con cantidad de NaN en cada columna
df.isna().sum().sum()                          # Total global de NaN en toda la tabla

# 2. Frecuencia de categorías (en proporción 0..1 con normalize=True)
adult_train["ingreso"].value_counts(normalize=True)             # P7: 0.759 vs 0.241
pd.Series(pred).value_counts(normalize=True) * 100              # P7: porcentajes

# 3. Agrupación + agregación múltiple (.groupby + .agg / .mean / .nunique)
# P5 ICBHI (Celda 58): acierto medio y número de ciclos por estetoscopio
ciclos_prueba.groupby("equipo")["acierto"].agg(["mean", "count"]).round(3)
# P6 Tatoeba (Celda 8): cuántas traducciones distintas tiene cada frase inglesa
tatoeba.groupby("ingles")["espanol"].nunique()
# P6 SNLI (Celda 47): exactitud de cada modelo por subgrupo (observed=True oculta categorías vacías de pd.cut)
snli_prueba.groupby(agrupador, observed=True)[MODELOS_SNLI].mean().round(3)

# 4. Remuestreo temporal + interpolación lineal (P5 Jena, Celda 15)
# Exige que el índice sea DatetimeIndex (set_index("Date Time"))
jena_horario = jena_limpio.resample("1h").mean().interpolate(method="linear")
# Agrupa bloques de 1 hora (6 lecturas de 10 min), promedia cada hora y rellena huecos lineales

# 5. Crear tabla desde lista de diccionarios y exportar sin columna basura de índice (P3–P7)
pd.DataFrame(resultados_globales).to_csv("salidas/resultados_prueba.csv", index=False)
```
- **¿Por qué `index=False` en `.to_csv()`?** Sin `index=False`, Pandas añade una primera columna sin nombre (`0, 1, 2, ...`) que luego aparece como `"Unnamed: 0"` al volver a leer el CSV.

---

## 7. Simulador "lee esta línea en voz alta" (12 líneas reales de P3–P7)

Practica leyendo **de adentro hacia afuera** exactamente como responderías frente al docente:

| # | Práctica | Línea exacta del notebook | Cómo leerla en voz alta paso a paso (y qué devuelve) |
|---|---|---|---|
| **1** | **P3** (C14) | `imagenes_entrenamiento[etiquetas_entrenamiento == clase].mean(axis=0)` | *"Filtra con una máscara booleana las 6 000 fotos de esa `clase` `(6000, 28, 28)` y promedia colapsando el eje `0` (las muestras). Devuelve una sola imagen promedio `(28, 28)`."* |
| **2** | **P3** (C19) | `imagenes_entrenamiento.reshape(-1, PIXELES).astype("float32") / 255.0` | *"Aplana cada foto `28×28` a un vector de `784` píxeles calculando automáticamente el número de fotos (`-1` → `60000`), lo pasa a `float32` (obligatorio para PyTorch) y normaliza `[0, 255] → [0, 1]`. Devuelve `(60000, 784)` `float32`."* |
| **3** | **P4** (C4) | `np.ascontiguousarray(svhn_entrenamiento.data.transpose(0, 2, 3, 1))` | *"Permuta los ejes de SVHN de NCHW `(N, 3, 32, 32)` a NHWC `(N, 32, 32, 3)` moviendo el canal al final para unificarlo con CIFAR-10 y Keras, y reescribe los bytes de forma contigua en RAM."* |
| **4** | **P4** (C20) | `imagenes_svhn.reshape(len(imagenes_svhn), -1).std(axis=1)` | *"Aplana cada imagen RGB a sus `3 072` valores (`(73257, 3072)`) y calcula la desviación estándar por fila (`axis=1`). Devuelve un vector `(73257,)` con el contraste de cada imagen."* |
| **5** | **P5** (C5) | `salidas_por_paso, _ = self.recurrente(x)` y `ultimo_paso = salidas_por_paso[:, -1, :]` | *"Pasa el lote por la capa recurrente descartando con `_` el estado oculto final (para que sirva igual en RNN, GRU y LSTM), y toma el último paso temporal (`-1`) de cada secuencia. Devuelve `(lote, 64)`."* |
| **6** | **P5** (C33) | `matriz[fila, LARGO_SECUENCIA - len(numeros):] = numeros` | *"Coloca la lista de IDs de palabras pegada al **extremo derecho** de la fila, dejando los ceros de relleno (`<PAD>`) a la izquierda (*pre-padding*) para que la RNN termine leyendo palabras reales."* |
| **7** | **P5** (C50) | `media_mfcc = X_icbhi[mascara_train].mean(axis=(0, 1))` | *"Selecciona solo los ciclos de entrenamiento (sin fuga) y promedia colapsando ciclos (`0`) y tiempo (`1`). Devuelve un vector `(20,)` con una media global por cada coeficiente MFCC."* |
| **8** | **P6** (C5) | `h, _ = self.atencion(h, h, h, key_padding_mask=~mascara, need_weights=False)` | *"Calcula auto-atención (`Q=K=V=h`) invirtiendo con `~` nuestra máscara booleana (`True`=real → `True`=ignorar) porque `nn.MultiheadAttention` ignora las posiciones `True`, y omite devolver la matriz de pesos para ahorrar memoria."* |
| **9** | **P6** (C18) | `puntajes = puntajes.masked_fill(~mascara_fuente[:, None, :], -1e9)` | *"Expande la máscara fuente de `(B, S)` a `(B, 1, S)` con `None` para hacer *broadcasting* sobre todos los pasos destino `T`, la invierte con `~` para marcar los `[PAD]`, y les pone `-1e9` para que tras `softmax` su peso sea `0.0`."* |
| **10** | **P6** (C39) | `_, (ultimo_estado, _) = self.lstm(empaquetado)` y `torch.cat([ultimo_estado[0], ultimo_estado[1]], dim=1)` | *"De la BiLSTM empaquetada ignora las salidas por paso y la celda `c_n`, quedándose solo con `h_n` de forma `(2, B, 256)`, y concatena el estado final hacia adelante y hacia atrás por el eje de características (`dim=1`) formando `(B, 512)`."* |
| **11** | **P7** (C5) | `p_original = funcion_probabilidad(entradas)[filas, clases]` y `orden = np.argsort(-importancias, axis=1)` | *"Extrae con indexación pareada la probabilidad de la clase específica de cada ejemplo `(N,)`, y luego calcula por fila (`axis=1`) los índices que ordenan las importancias de **mayor a menor** (gracias al signo `-`)."* |
| **12** | **P7** (C19) | `pesos = gradientes.mean(dim=(2, 3), keepdim=True)` y `cam = torch.relu((pesos * mapas).sum(dim=1, keepdim=True))` | *"Promedia los gradientes espacialmente (`8×8 → 1×1`) conservando los 4 ejes `(N, 128, 1, 1)` para multiplicar por *broadcasting* contra los 128 mapas `(N, 128, 8, 8)`, suma ponderadamente sobre los 128 canales (`dim=1`) y con `relu` conserva solo evidencia positiva. Devuelve `(N, 1, 8, 8)`."* |
