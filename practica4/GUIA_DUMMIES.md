---
titulo: Guía para dummies — Práctica 4
tags: [practica, guia]
categoria: practica
practica: practica4
conceptos: [aprendizaje-supervisado, clasificacion, desbalance-de-clases, imagenes-como-datos, orden-de-ejes-nchw-nhwc, normalizacion-min-max, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, desviacion-estandar, histograma-y-boxplot, transfer-learning, convolucion, kernel-filtro, mapa-de-caracteristicas, max-pooling, padding-y-stride, funciones-de-activacion, cnn, red-neuronal, mlp, dropout, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, tensorflow-keras, pytorch, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste, validacion-cruzada, early-stopping, aumento-de-datos]
---

# Guía para dummies — Práctica 4: Red neuronal convolucional (CNN) con TensorFlow y PyTorch (CIFAR-10 y SVHN)

> Esta guía acompaña al notebook `practica4_cnn_cifar10_svhn.ipynb`. Sigue el mismo orden. Cada vez que aparece un concepto
> enlazado como [[convolucion|así]], tiene su nota detallada en `../conceptos/`. Lo que ya se explicó en la
> [[practica3/GUIA_DUMMIES|Práctica 3]] (Keras `Sequential`, bucle de PyTorch, Dropout, curvas, métricas) **no se repite**:
> se enlaza. Aquí solo va lo nuevo: imágenes a color, convolución, pooling y CNN.

---

## 0. Antes de empezar

### ¿Qué pide la práctica, en cristiano?
Es la Práctica 3 “versión imágenes de verdad”: en vez de aplanar la imagen y meterla en capas densas, se usa una
[[cnn|CNN]], que mira la imagen por trocitos.

1. Elegir **dos** datasets de una tabla de 10, explorarlos (EDA) y justificar la elección (Fase 1).
2. Hacer **a mano** una convolución y un max pooling sobre una imagen chiquita, paso a paso, y comprobar que TensorFlow y
   PyTorch dan lo mismo (Fase 2).
3. Diseñar una CNN (Conv + ReLU + MaxPool + Dropout + Dense + Softmax) y programarla en Keras y en PyTorch (Fase 3).
4. Evaluarla: curvas, accuracy, precisión, recall, F1, [[matriz-de-confusion]], sobreajuste/subajuste (Fase 4).
5. Concluir: influencia de la arquitectura, Keras vs PyTorch, importancia de la validación (Fase 5).

**¿Informe aparte?** No. El enunciado dice “documentar todo el proceso en .ipynb o .py con comentarios”: el notebook es el
reporte (cada fase tiene su markdown con la lectura de resultados y la Fase 5 son las conclusiones).

### Archivos de la práctica
| Archivo | Qué es |
|---|---|
| `PRACTICA4.docx` | Enunciado |
| `practica4_cnn_cifar10_svhn.ipynb` | El notebook con todo: reporte + código + resultados |
| `requirements.txt` | Librerías y versiones exactas usadas |
| `datos/` | CIFAR-10 (`cifar-10-batches-py/`, 170 MB) y SVHN (`train_32x32.mat`, `test_32x32.mat`, 246 MB) |
| `salidas/cnn_keras_cifar10.keras`, `salidas/cnn_keras_svhn.keras` | Modelos de Keras entrenados |
| `salidas/cnn_pytorch_cifar10.pt`, `salidas/cnn_pytorch_svhn.pt` | Pesos de PyTorch (`state_dict`) |
| `salidas/historial_*.csv` | Pérdida y exactitud por época de las 4 redes |
| `salidas/metricas_prueba.csv` | Tabla de métricas en prueba |
| `salidas/comparacion_arquitecturas.csv` | DNN vs CNN sin Dropout vs CNN propuesta |
| `GUIA_DUMMIES.md` | Esta guía |

### Cómo ejecutarlo
```powershell
cd C:\Users\barry\maxi\u\deep\practicas\practica4
.venv\Scripts\activate
jupyter lab
```
Si no existe `.venv`, igual que en la Práctica 3 (PyTorch desde su índice CPU) más `scipy`, que hace falta para leer los
archivos `.mat` de SVHN:
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```
- **Tiempo:** ejecutar todo lleva **≈ 40 minutos** en CPU (se entrenan 6 redes; solo las dos de PyTorch suman ≈ 25 min).
- **Descarga:** la primera vez `torchvision` baja ≈ 420 MB. El servidor de CIFAR-10 (Toronto) puede ser muy lento o cortar
  la conexión (“File not found or corrupted”); en ese caso se puede bajar a mano con
  `curl -L -C - -o datos/cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz` (el `-C -` reanuda
  si se corta) y volver a ejecutar.
- A diferencia de la Práctica 3 **no** se pone `TF_ENABLE_ONEDNN_OPTS = "0"`: las optimizaciones oneDNN aceleran mucho las
  convoluciones en CPU. El precio es que Keras puede dar diferencias mínimas (en el cuarto decimal) entre ejecuciones.

### Decisiones de estilo del código
Las de siempre: `for` normales, nombres largos en español, comentarios escuetos. Como hay **dos datasets**, el código que se
repite va en funciones (`describir`, `mostrar_ejemplos`, `revisar_duplicados`, `preparar_datos`, `crear_cnn_keras`,
`entrenar_keras`, `entrenar_pytorch`, …) y se llama una vez por dataset. Los datos de cada dataset se guardan en un
diccionario (`datos_cifar["X_train"]`, `datos_svhn["y_prueba"]`, …) para no tener 20 variables sueltas.

---

## 1. Celda de imports

Lo mismo que en la Práctica 3 ([[practica3/GUIA_DUMMIES|ver sección 1]]) más:

| Import | Para qué |
|---|---|
| `precision_score`, `recall_score` | Para la tabla de métricas macro de los 4 modelos (en la Práctica 3 bastaba el `classification_report`) |
| `torch.get_num_threads()` | Solo informativo: cuántos núcleos usa PyTorch (12 en este equipo) |

---

## 2. Fase 1 — Selección y exploración

### 2.1 ¿Por qué CIFAR-10 y SVHN?
La regla práctica fue: **¿se puede entrenar una CNN desde cero, en CPU, en minutos?**

| Descartados | Motivo |
|---|---|
| ImageNet (14 M), Open Images (9 M), MS COCO (2.5 M) | Cientos de GB. COCO además es para detección/segmentación (cajas y máscaras), no una etiqueta por imagen |
| Caltech 256, Oxford Flowers, Stanford Cars, MIT Indoor | Imágenes grandes de tamaño variable y solo ≈ 30–100 por clase. Se usan con [[transfer-learning]]: desde cero sobreajustan |
| CIFAR-100 | Mismo formato que CIFAR-10 pero 500 imágenes por clase: una CNN pequeña rinde muy poco |

**CIFAR-10** (objetos) y **SVHN** (dígitos de fachadas) tienen el **mismo formato** (32 × 32 × 3, 10 clases), así que la
misma red sirve para los dos, pero son problemas distintos: uno balanceado con clases parecidas y otro desbalanceado con
ruido real. Eso da más que contar en la evaluación.

### 2.2 Carga
```python
cifar_entrenamiento = datasets.CIFAR10(root="datos", train=True, download=True)
imagenes_cifar = cifar_entrenamiento.data                       # (50000, 32, 32, 3)
etiquetas_cifar = np.array(cifar_entrenamiento.targets)

svhn_entrenamiento = datasets.SVHN(root="datos", split="train", download=True)
imagenes_svhn = np.ascontiguousarray(svhn_entrenamiento.data.transpose(0, 2, 3, 1))
```
| Pieza | Explicación |
|---|---|
| `CIFAR10(..., train=True)` | Igual que `FashionMNIST`: ya viene partido en 50 000 / 10 000 |
| `.data` | En CIFAR-10 ya es un arreglo de NumPy `(N, 32, 32, 3)` |
| `.targets` | En CIFAR-10 es una **lista** de Python → `np.array(...)` |
| `SVHN(..., split="train")` | SVHN usa `split="train"`/`"test"` en vez de `train=True` |
| `.data` de SVHN | Viene como `(N, 3, 32, 32)` (canales primero) |
| `.transpose(0, 2, 3, 1)` | Reordena los ejes a `(N, 32, 32, 3)`: el eje 1 (canales) pasa al final → [[orden-de-ejes-nchw-nhwc]] |
| `np.ascontiguousarray(...)` | `transpose` no mueve los datos en memoria, solo cambia cómo se leen; esto hace una copia ordenada (más rápida de recorrer) |
| `.labels` | En SVHN las etiquetas se llaman `labels`. El dígito 0 viene como 0 (el archivo original lo guarda como 10; `torchvision` lo corrige) |

### 2.3 Dimensiones y tipos
| | CIFAR-10 | SVHN |
|---|---|---|
| Entrenamiento | `(50000, 32, 32, 3)` | `(73257, 32, 32, 3)` |
| Prueba | `(10000, 32, 32, 3)` | `(26032, 32, 32, 3)` |
| Tipo | `uint8` 0–255 | `uint8` 0–255 |
| Memoria (`.nbytes`) | 153.6 MB | 225.0 MB |

Cada imagen son **3 072 números** (32 · 32 · 3). Ver [[imagenes-como-datos]] (sección “Imágenes a color”).

### 2.4 Ejemplos
`mostrar_ejemplos(...)` es el mismo doble `for` de la Práctica 3, pero `plt.imshow(imagen)` **sin** `cmap="gray"`: con 3
canales matplotlib la dibuja a color directamente. Lo que se ve:
- **CIFAR-10:** objetos en cualquier posición, tamaño y fondo.
- **SVHN:** el dígito de la etiqueta está **en el centro**, pero a los lados suele haber **otros dígitos** del mismo número
  de casa. Esa es la principal fuente de “ruido” de SVHN.

### 2.5 Distribución de clases
`np.bincount` como siempre. Una tabla con los dos datasets lado a lado y un gráfico de barras doble
(`plt.subplots(1, 2)`).

| Dataset | Resultado |
|---|---|
| CIFAR-10 | 5 000 por clase (10 %) → **balanceado** |
| SVHN | 1: 13 861 (18.9 %) … 9: 4 659 (6.4 %) → **desbalance 2.98 : 1** |

¿Por qué hay tantos 1 en SVHN? Los números de las casas empiezan más seguido por dígitos bajos (ley de Benford) y el 1
aparece en muchos números. Consecuencias → [[desbalance-de-clases]]:
- La accuracy se infla un poco por las clases grandes → mirar **F1 macro**.
- Al separar la validación se usa `stratify` para conservar las proporciones.
- Es moderado (3 : 1), así que no se usaron pesos de clase (sí se proponen como mejora).

### 2.6 Color e intensidad
```python
valores = imagenes[:, :, :, canal]
```
`[:, :, :, canal]` = “todas las imágenes, todas las filas, todas las columnas, **solo este canal**”. Así se calcula la media y
[[desviacion-estandar|desviación]] de rojo, verde y azul por separado, y `np.bincount(...ravel(), minlength=256)` da el
[[histograma-y-boxplot|histograma]] de cada canal.

| | Rojo | Verde | Azul | Lectura |
|---|---|---|---|---|
| CIFAR-10 media / desv. | 125 / 63 | 123 / 62 | 114 / 67 | Colores variados; el azul tiene una “joroba” propia (cielo, agua) y hay pico en 255 |
| SVHN media / desv. | 112 / 51 | 113 / 51 | 121 / 50 | Fotos grises y apagadas, canales casi iguales |

**Imagen promedio por clase:** `imagenes[etiquetas == clase].mean(axis=0) / 255.0` (el `/ 255` porque `imshow` con
decimales espera valores 0–1).
- CIFAR-10: **Avión y Barco azulados**, **Ciervo, Rana, Pájaro verdosos**. El fondo “delata” la clase; la red puede
  aprender a usarlo… y fallar cuando el fondo no es el típico (se confirmó en los errores).
- SVHN: todo gris; apenas se intuye el dígito. El color no sirve, lo que importa es la **forma**. Y como unas veces el
  dígito es claro sobre oscuro y otras al revés, al promediar se anulan.

### 2.7 Duplicados, ruido y fuga
`revisar_duplicados(...)` hace lo mismo que la Práctica 3 pero en una sola pasada con un diccionario:
```python
huella = imagenes[indice].tobytes()            # la imagen como bytes: sirve de llave
if huella in etiquetas_por_huella: duplicadas = duplicadas + 1
etiquetas_por_huella[huella].add(int(etiquetas[indice]))
```
- Llave = los bytes de la imagen; valor = conjunto de etiquetas que tuvo esa imagen.
- Si un conjunto tiene 2 etiquetas → la misma imagen está etiquetada de dos formas.

| | Duplicados | Etiquetas contradictorias | Prueba repetida en entrenamiento |
|---|---|---|---|
| CIFAR-10 | 0 | 0 | 0 |
| SVHN | **1** | **1** | 0 |

Sin [[fuga-de-informacion]]. SVHN tiene una imagen repetida con dos etiquetas distintas: insignificante (1 de 73 257) pero
demuestra que su etiquetado no es perfecto.

**Contraste:** `imagenes.reshape(len(imagenes), -1).std(axis=1)` = desviación estándar de los 3 072 valores de cada imagen
(`axis=1` = por fila = por imagen). Imagen “plana” → desviación ≈ 0. Solo 1 (CIFAR-10) y 2 (SVHN) imágenes bajan de 10, pero
el histograma muestra que **SVHN tiene mucho menos contraste en general** (centro ≈ 25 frente a ≈ 52). Las 10 de menor
contraste de SVHN son casi ilegibles. `np.argsort(contraste)` devuelve los índices ordenados de menor a mayor.

---

## 3. Fase 2 — Convolución y max pooling a mano

Es la fase **nueva** de esta práctica (20 % de la nota). Conceptos: [[convolucion]], [[kernel-filtro]],
[[mapa-de-caracteristicas]], [[max-pooling]], [[padding-y-stride]].

### 3.1 Los datos del ejemplo
```
Imagen 6×6 (banda diagonal clara)        Kernel 3×3 (bordes verticales)     Sesgo
 9 8 1 0 2 1                               1 0 -1                              -2
 8 9 2 1 0 2                               1 0 -1
 7 8 9 1 1 0                               1 0 -1
 1 2 8 9 1 2
 0 1 2 8 9 1
 2 0 1 7 8 9
```
¿Por qué 6 × 6 y no 5 × 5 como sugiere el enunciado (“ej. 5×5”)? Con 5 × 5 la convolución sale 3 × 3, y un pooling 2 × 2 con
paso 2 sobre 3 × 3 deja una fila y una columna sueltas (sale 1 × 1). Con 6 × 6 → conv 4 × 4 → pooling 2 × 2, limpio.

Tamaño de salida: 6 − 3 + 1 = **4** (sin relleno, paso 1).

### 3.2 La convolución paso a paso
`convolucion_manual(imagen, kernel, sesgo, mostrar_pasos=True)`:
```python
for fila in range(alto_salida):
    for columna in range(ancho_salida):
        ventana = imagen[fila:fila + 3, columna:columna + 3]
        producto[i, j] = ventana[i, j] * kernel[i, j]        # 1) elemento a elemento
        suma = suma + producto[i, j]                         # 2) suma
        salida[fila, columna] = suma + sesgo                 # 3) sesgo
```
- `imagen[fila:fila + 3, columna:columna + 3]` recorta la ventana 3 × 3 cuya esquina superior izquierda es
  `(fila, columna)`.
- Los cuatro `for` (2 para recorrer posiciones, 2 para recorrer la ventana) hacen explícito lo que las librerías hacen en un
  solo paso optimizado.
- `relu_manual` recorre la matriz y pone 0 en los negativos.

**Posición (0, 0) completa:**
```
ventana        × kernel       = producto
9 8 1          1 0 -1           9 0 -1
8 9 2          1 0 -1           8 0 -2
7 8 9          1 0 -1           7 0 -9
suma = 9+8+7 − 1−2−9 = 24 − 12 = 12  →  + sesgo (−2) = 10  →  ReLU = 10
```

**Resultado:**
```
Conv + sesgo (4×4)          ReLU (4×4)
 10  21   7  -3              10 21  7  0
 -5   6  15   5               0  6 15  5
-13  -9   6  13               0  0  6 13
-10 -23  -9  10               0  0  0 10
```
**Qué significa:** el kernel resta “derecha” a “izquierda”, así que da positivo donde a la izquierda hay claro y a la
derecha oscuro = el **borde derecho** de la banda clara, que baja en diagonal (21 → 15 → 13 → 10). El borde izquierdo da
negativo y la ReLU lo borra. El **sesgo −2** funciona como un umbral: el borde tiene que valer más de 2 para activarse.

### 3.3 Max pooling
`max_pooling_manual(mapa, tamano=2, paso=2)`: el bloque de la posición `(fila, columna)` es
`mapa[fila*2 : fila*2+2, columna*2 : columna*2+2]`, y el máximo se busca con un doble `for` (sin `np.max`, para que se vea).

```
10 21 |  7  0          bloque (0,0): 10 21 0 6   → 21
 0  6 | 15  5          bloque (0,1):  7 0 15 5   → 15        Resultado:  21 15
------+------          bloque (1,0):  0 0 0 0    → 0                      0 13
 0  0 |  6 13          bloque (1,1):  6 13 0 10  → 13
 0  0 |  0 10
```
El pooling conserva **dónde** hubo borde fuerte (arriba y a la derecha) con 4 veces menos números.

`dibujar_matriz(...)` pinta cada matriz como imagen y escribe el número de cada casilla con `eje.text(columna, fila, ...)`
(ojo: `text` recibe primero la x = columna y después la y = fila).

### 3.4 Comparación con TensorFlow y PyTorch
| | TensorFlow | PyTorch |
|---|---|---|
| Entrada | `imagen.reshape(1, 6, 6, 1)` (NHWC) | `reshape(1, 1, 6, 6)` (NCHW) |
| Kernel | `kernel.reshape(3, 3, 1, 1)` (alto, ancho, canales_entrada, filtros) | Se crea `nn.Conv2d(1, 1, 3)` y se sobrescriben `weight` `(1, 1, 3, 3)` y `bias` |
| Convolución | `tf.nn.conv2d(x, k, strides=1, padding="VALID") + sesgo` | `capa_conv(x)` (el sesgo ya va dentro) |
| ReLU | `tf.nn.relu` | `torch.relu` |
| Pooling | `tf.nn.max_pool(x, ksize=2, strides=2, padding="VALID")` | `nn.MaxPool2d(kernel_size=2)` |

- Los dos `1` extra son el **lote** (una sola imagen) y el **canal** (escala de grises). Ver [[orden-de-ejes-nchw-nhwc]].
- `with torch.no_grad():` hace falta para poder **escribir** en `capa_conv.weight[:]`: los pesos de una capa “recuerdan” sus
  gradientes y PyTorch no deja modificarlos en el sitio fuera de ese bloque.
- `.numpy()[0, :, :, 0]` / `[0, 0]` quitan los ejes de lote y canal para comparar matrices 2D.
- `np.abs(a - b).max()` = diferencia máxima. **Dio 0.0 en las 6 comparaciones**: el cálculo manual es exactamente lo que
  hacen las librerías.

**Dato para el examen:** las librerías no voltean el kernel; técnicamente calculan una **correlación cruzada**, no la
convolución matemática (que gira el kernel 180°). Como el kernel se aprende, da igual.

### 3.5 El mismo kernel sobre una imagen real
La imagen 29 de CIFAR-10 (un **avión**) se pasa a gris con `.mean(axis=2)` (promedio de los 3 canales) y se le aplica la misma
`convolucion_manual` con sesgo 0, con `kernel` (bordes verticales) y `kernel.T` (transpuesto → bordes horizontales).
- La salida es 30 × 30 (padding `valid`: se pierde un píxel por borde). En la CNN se usa `padding="same"` para mantener 32.
- El pooling la deja en 15 × 15 conservando dónde están los bordes.
- Eso es exactamente lo que hace **un** filtro de la primera capa de la CNN. La red tiene 32, y los números los elige ella.

---

## 4. Fase 3 — Preprocesamiento y modelado

### 4.1 Preprocesamiento (`preparar_datos`)
| Paso | Código | Por qué |
|---|---|---|
| **No aplanar** | — | La gran diferencia con la Práctica 3: la CNN necesita la imagen 2D |
| Normalizar | `astype("float32") / 255.0` | Igual que en la Práctica 3 → [[normalizacion-min-max]] |
| Validación | `train_test_split(..., test_size=0.1, stratify=etiquetas)` | Un decimal = proporción. CIFAR-10 45 000 / 5 000; SVHN 65 931 / 7 326 → [[conjunto-de-validacion]] |
| One-hot | `keras.utils.to_categorical` | Solo Keras → [[one-hot-encoding]] |
| Copia NCHW | `np.ascontiguousarray(X.transpose(0, 3, 1, 2))` | PyTorch quiere `(N, 3, 32, 32)` → [[orden-de-ejes-nchw-nhwc]] |

`preparar_datos` devuelve un **diccionario** con todo (`"X_train"`, `"X_train_nchw"`, `"y_train_one_hot"`…). Ocupa memoria
(≈ 4 GB entre los dos datasets, por las copias en dos formatos), pero hay RAM de sobra.

**¿Por qué no Z-score por canal?** Es habitual en CIFAR-10 (restar la media de cada canal), pero dividir entre 255 ya deja
todo en la misma escala, no aprende nada de los datos (sin riesgo de fuga) y mantiene la comparación con la Práctica 3.

### 4.2 La arquitectura
```
32×32×3 → Conv32 → Pool → Drop → Conv64 → Pool → Drop → Conv128 → Pool → Drop → Flatten 2048 → Dense128 → Drop0.5 → Dense10 softmax
         32×32×32  16×16          16×16×64  8×8            8×8×128   4×4
```
| Decisión | Explicación |
|---|---|
| 3 bloques Conv-ReLU-Pool | Cada bloque reduce a la mitad; 32 → 16 → 8 → 4. Con un cuarto bloque quedaría 2 × 2 (demasiado poco) |
| 32 → 64 → 128 filtros | Al perder resolución se ganan “tipos de patrones”: regla habitual |
| `padding="same"` | La convolución no cambia el tamaño; solo el pooling reduce → [[padding-y-stride]] |
| Dropout 0.25 en bloques, 0.5 en la densa | La densa tiene el 74 % de los parámetros: es donde más se memoriza → [[dropout]] |
| 15 épocas, lote 128, Adam 0.001 | Equilibrio entre resultado y tiempo en CPU |

**Parámetros** (Conv: (3·3·canales_entrada + 1) · filtros):

| Capa | Cálculo | Parámetros |
|---|---|---|
| Conv 32 | (3·3·3 + 1) · 32 | 896 |
| Conv 64 | (3·3·32 + 1) · 64 | 18 496 |
| Conv 128 | (3·3·64 + 1) · 128 | 73 856 |
| Dense 128 | 2 048 · 128 + 128 | 262 272 |
| Dense 10 | 128 · 10 + 10 | 1 290 |
| Pool, Dropout, Flatten | sin pesos | 0 |
| **Total** | | **356 810** |

Las convoluciones suman solo **93 248**: el mismo kernel se reutiliza en toda la imagen (pesos compartidos). Una sola capa
densa de 32 neuronas sobre la imagen aplanada ya tendría 98 336.

### 4.3 Keras
```python
layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
layers.MaxPooling2D(pool_size=2),
layers.Dropout(dropout_conv),
...
layers.Flatten(),
```
| Pieza | Explicación |
|---|---|
| `keras.Input(shape=(32, 32, 3))` | Ahora la entrada es la imagen entera, no un vector de 784 |
| `Conv2D(32, kernel_size=3, ...)` | 32 filtros 3 × 3 (Keras deduce la profundidad 3 de la entrada) |
| `MaxPooling2D(pool_size=2)` | Pooling 2 × 2; el paso por defecto es igual al tamaño |
| `Flatten()` | Recién aquí se aplana: `(4, 4, 128)` → 2 048 |
| `crear_cnn_keras(dropout_conv, dropout_densa)` | Función para crear una red **nueva** por dataset (y la versión sin Dropout pasando 0.0) |
| `entrenar_keras(modelo, datos)` | `fit` + tiempo; devuelve `historial.history` (el diccionario) |

`Dropout(0.0)` no hace nada: por eso la misma función sirve para la red sin Dropout.

### 4.4 PyTorch
```python
self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
...
self.densa = nn.Linear(128 * 4 * 4, 128)

def forward(self, x):
    x = self.dropout_conv(self.pool(self.relu(self.conv1(x))))    # 32x32 -> 16x16
```
| Pieza | Explicación |
|---|---|
| `nn.Conv2d(3, 32, ...)` | A diferencia de Keras, hay que decir **cuántos canales entran** (3) además de los que salen (32) |
| `padding=1` | Con kernel 3 equivale a `"same"` |
| `self.pool` una sola vez | El pooling no tiene pesos, así que se puede reutilizar la misma capa en los 3 bloques (igual con `relu` y `dropout_conv`) |
| `nn.Linear(128 * 4 * 4, 128)` | **Hay que calcular a mano** el tamaño tras las convoluciones. Si se pone mal, error de “shapes cannot be multiplied” |
| `forward` | Se lee de adentro hacia afuera: conv → relu → pool → dropout |

El bucle de entrenamiento es el de la Práctica 3 ([[practica3/GUIA_DUMMIES|sección 3.4]]) con dos cambios:
- `entrenar_una_epoca` recibe el `optimizador` como parámetro (hay un optimizador por modelo).
- `crear_cargador(X, y, mezclar)` arma el `DataLoader`: barajado con lotes de 128 para entrenar, lotes de 1 000 sin barajar
  para evaluar.

**`predecir_pytorch` por partes:** pasar las 26 032 imágenes de prueba de SVHN de una vez crearía un tensor de
26 032 × 32 × 32 × 32 floats solo en la primera capa (≈ 3.4 GB). Se hace en trozos de 1 000 y se juntan con
`np.concatenate`. (Keras lo hace solo con `predict(..., batch_size=1000)`.)

### 4.5 Tiempos
| | CIFAR-10 | SVHN |
|---|---|---|
| Keras | 185 s (≈ 12 s/época) | 328 s (≈ 22 s/época) |
| PyTorch | 582 s (≈ 39 s/época) | 892 s (≈ 59 s/época) |

PyTorch fue **≈ 3 veces más lento** en CPU (en la Práctica 3, con una red densa pequeña, iban parejos). Motivos: Keras
compila el paso de entrenamiento en un grafo y usa oneDNN para las convoluciones; el bucle de PyTorch corre paso a paso en
Python y el `DataLoader` arma cada lote juntando las imágenes una por una. Con GPU la diferencia casi desaparece.

---

## 5. Fase 4 — Validación y evaluación

### 5.1 Curvas → [[curvas-de-aprendizaje]]
`graficar_curvas` es la de la Práctica 3; ahora en una cuadrícula 2 × 4 (`ejes[0, 0:2]` = los dos primeros ejes de la
primera fila).

| Observación | Explicación |
|---|---|
| Validación **por encima** de entrenamiento todo el tiempo | Dropout fuerte (0.25 + 0.5): el entrenamiento se mide con media red apagada. Igual que en la Práctica 3 pero más marcado |
| CIFAR-10: las pérdidas siguen bajando en la época 15 | **No terminó de aprender**: más épocas mejorarían |
| SVHN: se aplana desde la época ≈ 9 en ≈ 0.91 | Convergió |
| PyTorch empieza peor en SVHN (23 % vs 44 % en la época 1) | Inicialización de pesos distinta en cada librería; a la época 3 ya van iguales |

**Brecha real** (exactitud de entrenamiento recalculada con Dropout apagado: `evaluate` en Keras, `evaluar_pytorch` en
PyTorch):

| | Train | Val | Brecha | Diagnóstico |
|---|---|---|---|---|
| CIFAR-10 Keras | 0.801 | 0.742 | 0.059 | Sobreajuste leve, aún aprendiendo |
| CIFAR-10 PyTorch | 0.784 | 0.736 | 0.048 | Ídem |
| SVHN Keras | 0.934 | 0.914 | 0.020 | Casi sin sobreajuste |
| SVHN PyTorch | 0.924 | 0.905 | 0.019 | Ídem |

### 5.2 Métricas en prueba → [[metricas-de-clasificacion]]
| | Accuracy | F1 macro | F1 weighted |
|---|---|---|---|
| CIFAR-10 Keras | **0.747** | 0.748 | 0.748 |
| CIFAR-10 PyTorch | 0.740 | 0.741 | 0.741 |
| SVHN Keras | **0.918** | 0.910 | 0.918 |
| SVHN PyTorch | 0.907 | 0.897 | 0.906 |

- **CIFAR-10:** macro = weighted (clases balanceadas, como Fashion-MNIST). Vehículos fáciles (Automóvil F1 0.87, Barco
  0.86), animales difíciles (**Gato 0.57**, Perro 0.62, Pájaro 0.63).
- **SVHN:** macro < weighted: las clases chicas (9, 8, 6) rinden peor que las grandes (1, 2). Es la huella del
  [[desbalance-de-clases]].

### 5.3 Matrices de confusión → [[matriz-de-confusion]]
Cuadrícula 2 × 2 (fila = dataset, columna = framework). `confusiones_frecuentes` es el bucle de la Práctica 3 convertido en
función.

| CIFAR-10 (Keras) | | SVHN (Keras) | |
|---|---|---|---|
| **Perro → Gato** | **290** | 3 → 9 | 110 |
| Pájaro → Ciervo | 106 | 5 → 3 | 86 |
| Pájaro → Gato | 95 | 4 → 1 | 83 |
| Gato → Perro | 94 | 3 → 1 | 83 |
| Pájaro → Rana | 88 | 8 → 6 | 80 |
| Automóvil → Camión | 81 | 7 → 1 | 79 |

- **Perro → Gato** es la peor confusión con diferencia (29 % de los perros). Ante la duda la red dice “Gato”: Gato tiene
  recall 0.67 pero precisión 0.49.
- En SVHN aparecen dígitos de forma parecida (3/9, 5/3, 8/6) y **muchos errores van hacia el 1**, la clase mayoritaria.
- Errores visibles: barco sobre fondo verde → Rana; ciervo con cielo detrás → Avión (el sesgo del fondo de la EDA); en
  SVHN, imágenes borrosas o con **dos dígitos** donde la red elige el vecino.

### 5.4 ¿Qué aprendieron los filtros? → [[kernel-filtro]], [[mapa-de-caracteristicas]]
```python
pesos_conv1, sesgos_conv1 = cnn_keras_cifar.layers[0].get_weights()     # (3, 3, 3, 32) y (32,)
extractor = keras.Model(inputs=cnn_keras_cifar.inputs, outputs=cnn_keras_cifar.layers[0].output)
```
| Pieza | Explicación |
|---|---|
| `layers[0]` | La primera `Conv2D` (el `Input` no cuenta como capa) |
| `get_weights()` | Lista `[kernels, sesgos]` como arreglos de NumPy |
| `pesos_conv1[:, :, :, filtro]` | Un kernel 3 × 3 × 3: se puede dibujar como una mini imagen a color |
| `(k - k.min()) / (k.max() - k.min())` | Min-Max para que `imshow` lo muestre (los pesos son negativos y positivos) |
| `keras.Model(inputs=..., outputs=capa.output)` | Un modelo “recortado” que devuelve la salida de la primera capa: los 32 mapas |
| `subplot(2, 9, filtro + 2 + (filtro >= 8))` | Truco de posición: `(filtro >= 8)` vale `True` = 1 a partir del filtro 8, para saltar la casilla de abajo de la imagen original |

Se ven mapas que resaltan **bordes** (como el kernel manual), otros que se encienden con el **cojín azul** o con el **fondo
naranja** (detectores de color) y uno (filtro 0) completamente negro: un filtro “muerto” que la ReLU apaga siempre.

### 5.5 Influencia de la arquitectura
Bucle sobre la lista `arquitecturas`; con `if/elif/else` se crea la DNN, la CNN sin Dropout o se reutiliza la ya entrenada.

| Modelo | Parámetros | Train | Val | Brecha | val_loss mín. (época) → final |
|---|---|---|---|---|---|
| DNN densa (Práctica 3) | 820 874 | 0.437 | 0.415 | 0.022 | 1.687 (15) → 1.687 |
| CNN sin Dropout | 356 810 | 0.874 | 0.718 | **0.156** | 0.794 (7) → **1.021** |
| **CNN propuesta** | 356 810 | 0.801 | **0.742** | 0.059 | 0.715 (14) → 0.719 |

**Las 3 lecciones:**
1. **DNN = [[subajuste]]:** más del doble de parámetros y 33 puntos menos. Entrenamiento y validación igual de bajos: el
   problema no es memorizar, es que la arquitectura no puede representar la tarea. (En Fashion-MNIST llegaba al 89 %
   porque las prendas están centradas sobre fondo negro.)
2. **Sin Dropout = [[sobreajuste]] de libro:** val_loss toca fondo en la época 7 y sube; brecha de 15.6 puntos.
3. **Con Dropout:** aprende más lento al principio (las épocas 1–9 las “gana” la versión sin Dropout) pero termina mejor y
   sin sobreajuste fuerte.

### 5.6 TensorFlow vs PyTorch
| | Keras | PyTorch |
|---|---|---|
| Accuracy prueba CIFAR-10 / SVHN | 0.747 / 0.918 | 0.740 / 0.907 |
| Tiempo CIFAR-10 / SVHN | 185 s / 328 s | 582 s / 892 s |
| Predicciones iguales | 82.1 % (CIFAR-10) · 93.5 % (SVHN) | |

**Diferencias nuevas respecto a la Práctica 3:**
| Aspecto | Keras | PyTorch |
|---|---|---|
| Orden de los datos | NHWC, como vienen | Hay que transponer a NCHW |
| Canales de entrada de la Conv | Los deduce | `nn.Conv2d(3, 32, ...)` explícito |
| Entrada de la capa densa | La calcula | `nn.Linear(128 * 4 * 4, ...)` a mano |
| Predicción masiva | `predict(batch_size=...)` | Bucle por partes |
| Velocidad en CPU | ≈ 3× más rápido | Más lento |

---

## 6. ¿Sobreajuste o subajuste?

| Modelo | Train | Val | Diagnóstico |
|---|---|---|---|
| CNN CIFAR-10 (propuesta) | 0.80 | 0.74 | Sobreajuste **leve**; además **no convergió** (pérdidas aún bajando) |
| CNN SVHN (propuesta) | 0.93 | 0.91 | **Bien ajustada**: convergió, brecha de 2 puntos |
| CNN CIFAR-10 sin Dropout | 0.87 | 0.72 | **Sobreajuste** (val_loss sube desde la época 7) |
| DNN densa CIFAR-10 | 0.44 | 0.42 | **Subajuste** |

---

## 7. Resumen visual

```
CIFAR-10 (50 000 + 10 000, balanceado)      SVHN (73 257 + 26 032, desbalance 3:1, ruido real)
   │  EDA: color por canal, fondo delata la clase  │  dígitos vecinos, poco contraste, 1 etiqueta contradictoria
   └──────────────── /255, sin aplanar, validación 10 % estratificada ────────────────┘
                                         │
   Fase 2: conv manual 6×6 * kernel 3×3 + sesgo + ReLU → 4×4 → max pool → 2×2   (= TF = PyTorch, dif. 0)
                                         │
   CNN: [Conv3×3 → ReLU → MaxPool → Dropout0.25]×3 (32/64/128) → Flatten → Dense128 → Dropout0.5 → Softmax10
        356 810 parámetros · Adam 0.001 · 15 épocas · lotes 128
                                         │
             ┌──────────── Keras ────────────┬──────────── PyTorch ───────────┐
   CIFAR-10  │ 0.747 prueba · 185 s          │ 0.740 prueba · 582 s           │
   SVHN      │ 0.918 prueba · 328 s          │ 0.907 prueba · 892 s           │
             └───────────────────────────────┴────────────────────────────────┘
   Arquitecturas (CIFAR-10): DNN 0.415 (subajuste) · CNN sin Dropout 0.718 (sobreajuste) · CNN 0.742
```

## 8. Preguntas que te pueden hacer (y respuestas cortas)

- **¿Por qué esos dos datasets?** Mismo formato (32 × 32 × 3, 10 clases), entrenables en CPU, y problemas complementarios:
  objetos balanceados vs dígitos desbalanceados con ruido. Los otros son gigantes o tienen pocas imágenes por clase
  (pensados para transfer learning).
- **¿Qué es una convolución?** Deslizar un kernel, multiplicar elemento a elemento, sumar, sumar el sesgo y aplicar ReLU en
  cada posición. Ejemplo: (9 + 8 + 7) − (1 + 2 + 9) = 12, −2 = 10, ReLU = 10.
- **¿Para qué sirve el max pooling?** Reduce el mapa a la mitad quedándose con la detección más fuerte de cada bloque:
  menos cómputo, campo de visión más grande y tolerancia a pequeños desplazamientos. No tiene parámetros.
- **¿Por qué 6 × 6 y no 5 × 5?** Para que el mapa convolucionado (4 × 4) se divida exacto en bloques 2 × 2.
- **¿TensorFlow y PyTorch calculan igual la convolución?** Sí, diferencia 0. Solo cambia el orden de los ejes (NHWC vs
  NCHW) y la forma del kernel.
- **¿Por qué no se aplanan las imágenes?** Porque la convolución necesita saber qué píxeles son vecinos; se aplana recién
  antes de las capas densas.
- **¿Por qué la CNN tiene menos parámetros que la DNN y funciona mucho mejor?** Pesos compartidos: el mismo kernel de 27
  pesos se usa en toda la imagen. La DNN necesita un peso por píxel y posición, y aun así no entiende la estructura
  espacial (41.5 % vs 74 %).
- **¿Hay sobreajuste?** Leve en CIFAR-10 (5–6 puntos), casi nada en SVHN (2 puntos). Sin Dropout, fuerte (15.6 puntos).
- **¿Por qué la validación sale más alta que el entrenamiento en las curvas?** El Dropout está encendido al medir el
  entrenamiento.
- **¿Por qué en SVHN se mira F1 macro?** Porque está desbalanceado: la accuracy y el F1 ponderado los dominan el 1 y el 2;
  el macro muestra que el 6, 8 y 9 rinden peor.
- **¿Cuál es el peor error en CIFAR-10?** Perro → Gato (290). Animales parecidos a baja resolución.
- **¿Por qué PyTorch tardó el triple?** CPU: Keras compila el grafo y usa oneDNN; el bucle de PyTorch va paso a paso en
  Python. El resultado es el mismo.
- **¿Cómo se mejoraría?** Más épocas con early stopping en CIFAR-10, [[aumento-de-datos]], batch normalization, dos
  convoluciones por bloque, pesos de clase en SVHN y [[transfer-learning]] (CIFAR-10 > 90 %).

## Conceptos usados en esta práctica
**Nuevos:** [[convolucion]] · [[kernel-filtro]] · [[mapa-de-caracteristicas]] · [[max-pooling]] · [[padding-y-stride]] ·
[[orden-de-ejes-nchw-nhwc]] · [[transfer-learning]] · [[aumento-de-datos]] · [[cnn]] (ampliada)

**Ya vistos:** [[aprendizaje-supervisado]] · [[clasificacion]] · [[desbalance-de-clases]] · [[imagenes-como-datos]] ·
[[normalizacion-min-max]] · [[one-hot-encoding]] · [[train-test-split]] · [[conjunto-de-validacion]] ·
[[fuga-de-informacion]] · [[desviacion-estandar]] · [[histograma-y-boxplot]] · [[funciones-de-activacion]] ·
[[red-neuronal]] · [[mlp]] · [[dropout]] · [[funcion-de-perdida]] · [[optimizador-adam]] · [[descenso-del-gradiente]] ·
[[epocas-y-lotes]] · [[tensorflow-keras]] · [[pytorch]] · [[curvas-de-aprendizaje]] · [[metricas-de-clasificacion]] ·
[[matriz-de-confusion]] · [[sobreajuste]] · [[subajuste]] · [[validacion-cruzada]] · [[early-stopping]]
