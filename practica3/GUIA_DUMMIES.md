---
titulo: Guía para dummies — Práctica 3
tags: [practica, guia]
categoria: practica
practica: practica3
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, imagenes-como-datos, normalizacion-min-max, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, red-neuronal, mlp, funciones-de-activacion, dropout, regularizacion-l2, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, tensorflow-keras, pytorch, curvas-de-aprendizaje, early-stopping, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste, validacion-cruzada, cnn, histograma-y-boxplot]
---

# Guía para dummies — Práctica 3: Red neuronal profunda (DNN) con TensorFlow y PyTorch (Fashion-MNIST)

> Esta guía acompaña al notebook `practica3_fashion_mnist.ipynb`. Sigue el mismo orden. Cada vez que aparece un concepto
> enlazado como [[dropout|así]], tiene su nota detallada en la carpeta `../conceptos/`. Lo que ya se explicó en la
> [[practica1/GUIA_DUMMIES|Práctica 1]] y la [[practica2/GUIA_DUMMIES|Práctica 2]] no se repite: se enlaza.

---

## 0. Antes de empezar

### ¿Qué pide la práctica, en cristiano?
Hasta ahora trabajamos con una **tabla** (Pokémon) y la red de scikit-learn (`MLPClassifier`). Ahora damos el salto a las
librerías “de verdad” de Deep Learning y a **imágenes**:

1. Elegir MNIST o una variante, cargarla y explorarla: ver imágenes, tamaños, tipos, cuántas hay de cada clase y si hay
   problemas (Fase 1).
2. Diseñar una red neuronal profunda (DNN) con capas densas + ReLU + [[dropout|Dropout]] + salida softmax, y programarla
   **dos veces**: en [[tensorflow-keras|Keras]] (`Sequential`) y en [[pytorch|PyTorch]] (`nn.Module`) (Fase 2).
3. Validarla: curvas de pérdida y exactitud, accuracy, precisión, recall, F1, [[matriz-de-confusion]], y decidir si hay
   [[sobreajuste]] o [[subajuste]] (Fase 3).
4. Concluir: cómo influye la arquitectura, Keras vs PyTorch, y por qué importa validar (Fase 4).

### Archivos de la práctica
| Archivo | Qué es |
|---|---|
| `PRACTICA3.docx` | Enunciado |
| `practica3_fashion_mnist.ipynb` | El notebook con todo: informe + código + resultados |
| `requirements.txt` | Librerías y versiones exactas usadas |
| `datos/FashionMNIST/raw/` | El dataset descargado automáticamente por `torchvision` la primera vez (~30 MB) |
| `salidas/modelo_keras.keras` | Modelo de Keras entrenado (arquitectura + pesos) |
| `salidas/modelo_pytorch.pt` | Pesos del modelo de PyTorch (`state_dict`) |
| `salidas/historial_keras.csv`, `salidas/historial_pytorch.csv` | Pérdida y exactitud de cada época |
| `salidas/comparacion_arquitecturas.csv` | Tabla de las 5 arquitecturas comparadas |
| `GUIA_DUMMIES.md` | Esta guía |

### Cómo ejecutarlo
```powershell
cd C:\Users\barry\maxi\u\deep\practicas\practica3
.venv\Scripts\activate
jupyter lab
```
Si no existe la carpeta `.venv`:
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```
- PyTorch se instala desde su propio índice (`.../whl/cpu`) para bajar la versión **solo CPU**, mucho más liviana que la
  versión con CUDA (que además no sirve sin una GPU NVIDIA). Por eso en `requirements.txt` aparece `torch==2.15.0+cpu`.
- TensorFlow en Windows nativo **no usa GPU** desde la versión 2.11 (el notebook lo avisa con un `WARNING`); todo corre en
  CPU y no pasa nada: cada red tarda ~40 s.
- Ejecutar todo el notebook lleva unos **5 minutos** (se entrenan 6 redes). La primera vez además descarga el dataset.

### Decisiones de estilo del código
Las mismas de las prácticas anteriores: `for` normales en vez de *list comprehensions*, nombres largos en español y
comentarios escuetos. El “por qué” vive en esta guía.

---

## 1. Celda de imports

```python
import os
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
```

| Import | Para qué |
|---|---|
| `time` | Medir cuánto tarda en entrenar cada framework |
| `numpy` | Las imágenes son arreglos de NumPy (`(60000, 28, 28)`) → [[imagenes-como-datos]] |
| `tensorflow`, `keras`, `layers` | El primer framework: `keras.Sequential`, `layers.Dense`, `layers.Dropout` → [[tensorflow-keras]] |
| `torch`, `nn` | El segundo framework: `nn.Module`, `nn.Linear`, `nn.Dropout`, `nn.CrossEntropyLoss` → [[pytorch]] |
| `TensorDataset`, `DataLoader` | En PyTorch, empaquetar X e y y servirlos en lotes → [[epocas-y-lotes]] |
| `torchvision.datasets` | De aquí se descarga Fashion-MNIST |
| `train_test_split` | Separar el conjunto de validación → [[conjunto-de-validacion]] |
| `accuracy_score`, `f1_score`, `classification_report`, `confusion_matrix`, `ConfusionMatrixDisplay` | Las métricas de scikit-learn sirven igual para cualquier framework → [[metricas-de-clasificacion]], [[matriz-de-confusion]] |

**¿Por qué las dos líneas de `os.environ` van ANTES de `import tensorflow`?** Las variables de entorno se leen en el momento
de importar la librería; después ya no tienen efecto.
- `TF_CPP_MIN_LOG_LEVEL = "2"`: oculta los mensajes informativos (`I0000 ...`) que TensorFlow imprime al arrancar.
- `TF_ENABLE_ONEDNN_OPTS = "0"`: desactiva unas optimizaciones de CPU (oneDNN) que pueden cambiar levemente los resultados
  de una ejecución a otra. Así, con la misma semilla, siempre sale lo mismo.

**Semillas:**
```python
keras.utils.set_random_seed(SEMILLA)   # semillas de Python, NumPy y TensorFlow
torch.manual_seed(SEMILLA)
```
Cada librería tiene **su propio** generador de números aleatorios (para los pesos iniciales, el Dropout y el barajado de
lotes), así que hay que fijar las dos. Por eso las dos redes, aun siendo iguales, empiezan con pesos distintos y no dan
exactamente el mismo resultado (sección 4.5).

---

## 2. Fase 1 — Exploración del dataset

### 2.1 ¿Por qué Fashion-MNIST y no MNIST?
El enunciado deja elegir MNIST o una variante.
- **MNIST** (dígitos 0–9 escritos a mano) es “demasiado fácil”: una red densa simple pasa el 98 % y casi no quedan errores
  que analizar.
- **Fashion-MNIST** tiene **el mismo formato** (70 000 imágenes 28 × 28 en grises, 10 clases), pero son prendas de ropa:
  Camiseta, Pantalón, Suéter, Vestido, Abrigo, Sandalia, Camisa, Zapatilla, Bolso y Botín. Algunas se parecen mucho
  entre sí, así que el sobreajuste, el Dropout y la matriz de confusión **tienen algo que contar**.

Es [[aprendizaje-supervisado]] y [[clasificacion]] **multiclase** (10 clases, una sola etiqueta por imagen).

### 2.2 Carga
```python
datos_entrenamiento = datasets.FashionMNIST(root="datos", train=True, download=True)
imagenes_entrenamiento = datos_entrenamiento.data.numpy()
etiquetas_entrenamiento = datos_entrenamiento.targets.numpy()
```
| Pieza | Explicación |
|---|---|
| `root="datos"` | Carpeta donde se guarda. Se crea `datos/FashionMNIST/raw/` |
| `train=True` / `False` | El dataset ya viene partido: 60 000 de entrenamiento y 10 000 de prueba |
| `download=True` | Si no está en disco, lo descarga (la barra de progreso solo sale la primera vez) |
| `.data` / `.targets` | Las imágenes y las etiquetas como tensores de PyTorch |
| `.numpy()` | Los pasamos a NumPy para usar **los mismos datos** en Keras y en PyTorch (comparación justa) |

`nombres_clases` es una lista cuyo índice coincide con la etiqueta: `nombres_clases[9]` = `"Botín"`.

### 2.3 Dimensiones y tipos
| Qué | Valor | Significado |
|---|---|---|
| `imagenes_entrenamiento.shape` | `(60000, 28, 28)` | 60 000 imágenes de 28 filas × 28 columnas |
| `dtype` | `uint8` | Enteros sin signo de 0 a 255 (1 byte por píxel) |
| mínimo / máximo | 0 / 255 | 0 = negro (fondo), 255 = blanco |
| etiquetas | enteros 0–9 (`int64`) | Número de clase |

Ver [[imagenes-como-datos]]. Una imagen **no puede tener valores faltantes** ni columnas de texto: no hace falta nada de
imputación ni One-Hot de variables como en Pokémon.

### 2.4 Ejemplos de imágenes
```python
for clase in range(10):
    posiciones_clase = np.where(etiquetas_entrenamiento == clase)[0]
    for fila in range(cantidad_por_clase):
        indice = posiciones_clase[fila]
        plt.subplot(cantidad_por_clase, 10, fila * 10 + clase + 1)
        plt.imshow(imagenes_entrenamiento[indice], cmap="gray")
```
| Línea | Explicación |
|---|---|
| `np.where(condición)[0]` | Posiciones donde la condición es verdadera → índices de todas las imágenes de esa clase |
| `plt.subplot(filas, columnas, n)` | Cuadrícula de 3 × 10 gráficos; `n` cuenta de izquierda a derecha y de arriba abajo empezando en 1 |
| `fila * 10 + clase + 1` | Cada clase en su columna, cada ejemplo en su fila |
| `plt.imshow(matriz, cmap="gray")` | Dibuja la matriz 28 × 28 en escala de grises |
| `plt.axis("off")` | Oculta los ejes (en una imagen no aportan) |

### 2.5 Distribución de clases
`np.bincount(etiquetas)` cuenta cuántas veces aparece cada número 0, 1, 2… Resultado: **6 000 por clase en entrenamiento y
1 000 en prueba, exactamente 10 % cada una**.

**Diferencia clave con las prácticas 1 y 2:** allí había [[desbalance-de-clases]] (8 % legendarios) y la exactitud
engañaba. Aquí el dataset está **perfectamente balanceado**: decir siempre la misma clase solo acierta el 10 %, así que la
**accuracy sí es representativa**. Igual se miran precisión, recall y F1 **por clase** para saber *cuáles* fallan.

### 2.6 Intensidad de los píxeles
```python
frecuencia_valores = np.bincount(imagenes_entrenamiento.ravel(), minlength=256)
```
| Pieza | Explicación |
|---|---|
| `.ravel()` | Aplana todo en un solo vector: 60 000 × 784 = 47 millones de píxeles |
| `np.bincount(..., minlength=256)` | Cuántos píxeles valen 0, cuántos 1, … hasta 255. Mucho más rápido que `plt.hist` con 47 millones de datos |
| `plt.yscale("log")` | Escala logarítmica: si no, la barra del 0 (23 millones) aplasta a todas las demás |

Resultados: **50.21 % de los píxeles son 0** (fondo negro); la intensidad media es 72.9. Es un [[histograma-y-boxplot|histograma]]
de toda la colección.

**Imagen promedio por clase:** `imagenes[etiquetas == clase].mean(axis=0)` promedia, píxel a píxel, las 6 000 imágenes de
una clase. `axis=0` = promediar “a lo largo” de las imágenes y conservar la forma 28 × 28. El resultado es la “silueta
típica” de cada prenda y ya muestra el problema: **Camiseta, Suéter, Abrigo y Camisa** tienen casi la misma silueta.

### 2.7 Duplicados, ruido y fuga
```python
unicas, grupo_de_cada_imagen, repeticiones = np.unique(
    imagenes_planas_entrenamiento, axis=0, return_inverse=True, return_counts=True
)
```
| Pieza | Explicación |
|---|---|
| `reshape(len(...), -1)` | Cada imagen pasa a una fila de 784 valores; el `-1` le dice a NumPy “calcula tú esta dimensión” |
| `np.unique(..., axis=0)` | Busca **filas** (imágenes) únicas |
| `return_inverse=True` | Para cada imagen, a qué grupo de imágenes idénticas pertenece |
| `return_counts=True` | Cuántas imágenes hay en cada grupo |
| `etiquetas_por_grupo` | Diccionario grupo → conjunto de etiquetas. Si un grupo tiene 2 etiquetas, la misma imagen está etiquetada de dos formas (ruido) |
| `imagen.tobytes()` | Convierte la imagen en una “huella” de bytes que se puede meter en un `set` y buscar muy rápido |

**Resultado:** 60 000 imágenes distintas, 0 duplicados, 0 etiquetas contradictorias y **0 imágenes de prueba repetidas en
entrenamiento**. Esto último es importante: si una imagen de prueba estuviera también en entrenamiento, la red la
“reconocería” y la exactitud de prueba sería tramposa → [[fuga-de-informacion]].

**¿Y el ruido?** No hay ruido “técnico”, pero sí **ambigüedad**: a 28 × 28 píxeles una camisa y una camiseta pueden ser
indistinguibles, y algunas etiquetas son discutibles. Ese ruido no se puede limpiar; pone un techo a la exactitud.

---

## 3. Fase 2 — Preprocesamiento y modelado

### 3.1 Preprocesamiento
```python
X_entrenamiento_completo = imagenes_entrenamiento.reshape(-1, PIXELES).astype("float32") / 255.0
X_prueba = imagenes_prueba.reshape(-1, PIXELES).astype("float32") / 255.0

X_train, X_val, y_train, y_val = train_test_split(
    X_entrenamiento_completo, etiquetas_entrenamiento,
    test_size=10000, stratify=etiquetas_entrenamiento, random_state=SEMILLA
)

y_train_one_hot = keras.utils.to_categorical(y_train, NUMERO_CLASES)
```
| Línea | Explicación |
|---|---|
| `reshape(-1, 784)` | **Aplanar**: `(60000, 28, 28)` → `(60000, 784)`. Las capas densas reciben vectores → [[imagenes-como-datos]] |
| `astype("float32")` | De enteros a decimales. `float32` es el tipo que usan las dos librerías (más preciso no hace falta y ocupa el doble) |
| `/ 255.0` | **Normalizar** a 0–1 → [[normalizacion-min-max]] con mínimo 0 y máximo 255 teóricos |
| `test_size=10000` | Un número entero = cantidad de filas (un decimal sería proporción). 50 000 entrenamiento + 10 000 validación |
| `stratify=...` | Exactamente 1 000 de cada clase en validación |
| `to_categorical(y, 10)` | Etiqueta 9 → `[0,0,0,0,0,0,0,0,0,1]`. [[one-hot-encoding]] de la **etiqueta**, solo para Keras |

**¿Por qué normalizar?** Con píxeles de 0 a 255, las sumas ponderadas de la primera capa serían enormes, los gradientes
inestables y el entrenamiento lento o errático (es lo que vimos en la Práctica 2 al quitar el `StandardScaler`).

**¿Por qué Min-Max y no Z-score (como en las prácticas 1 y 2)?** En imágenes los límites son **fijos y conocidos** (0 y 255)
y no hay outliers raros: el caso ideal de Min-Max. Además, dividir entre 255 **no aprende nada de los datos**, así que no
hay riesgo de fuga al aplicarlo a todo antes de dividir (con Z-score habría que calcular media y desviación solo en
entrenamiento).

**¿Por qué tres conjuntos?** → [[conjunto-de-validacion]]
```
60 000 (train original) ──► 50 000 entrenamiento  → la red aprende
                        └─► 10 000 validación     → vigilar época a época y comparar arquitecturas
10 000 (test original)  ──► prueba                → se toca UNA vez, al final
```
Si eligiéramos la arquitectura mirando la prueba, la prueba dejaría de ser “examen sorpresa”.

**¿Por qué one-hot solo para Keras?** Porque cada pérdida espera un formato distinto:
- Keras `categorical_crossentropy` → etiquetas one-hot (10 columnas).
- PyTorch `nn.CrossEntropyLoss` → el número de clase (entero `long`).

(Keras también acepta enteros con `sparse_categorical_crossentropy`; se usó la versión one-hot porque es la que nombra el
enunciado.)

### 3.2 La arquitectura
```
Entrada 784 ─► Dense 256 + ReLU ─► Dropout 0.3 ─► Dense 128 + ReLU ─► Dropout 0.3 ─► Dense 10 + Softmax
```
| Decisión | Explicación |
|---|---|
| **Dense** (capa densa) | Cada neurona conectada con todas las de la capa anterior → [[mlp]]. Con 2 capas ocultas ya es una red “profunda” (DNN) |
| **256 → 128** | Forma de embudo: primero muchas combinaciones de píxeles, luego se resumen en menos rasgos más abstractos |
| **ReLU** | `max(0, x)`: rápida y no se satura para valores positivos → [[funciones-de-activacion]] |
| **Dropout 0.3** | En cada paso de entrenamiento se apaga al azar el 30 % de las neuronas; obliga a la red a no depender de unas pocas → [[dropout]] |
| **Dense 10 + Softmax** | Una neurona por clase; la softmax convierte las 10 puntuaciones en probabilidades que suman 1 |
| **Adam, lr 0.001** | → [[optimizador-adam]] |
| **Entropía cruzada categórica** | La pérdida estándar para softmax: castiga dar poca probabilidad a la clase correcta → [[funcion-de-perdida]] |
| **20 épocas, lotes de 128** | 391 actualizaciones por época → [[epocas-y-lotes]] |

**Número de parámetros** (pesos + sesgos):

| Capa | Cálculo | Parámetros |
|---|---|---|
| Dense 256 | 784 · 256 + 256 | 200 960 |
| Dense 128 | 256 · 128 + 128 | 32 896 |
| Dense 10 | 128 · 10 + 10 | 1 290 |
| Dropout | no tiene pesos | 0 |
| **Total** | | **235 146** |

Comparado con la Práctica 2 (3 801 parámetros para 640 filas), aquí hay 235 mil parámetros para **50 000 imágenes**: mucho
más dato por parámetro, por eso el sobreajuste será mucho más suave.

Las constantes `EPOCAS`, `TAMANO_LOTE`, `TASA_DROPOUT`, `TASA_APRENDIZAJE` están en una celda propia para que los dos
frameworks usen **exactamente** los mismos valores.

### 3.3 Keras con `Sequential`
```python
modelo_keras = keras.Sequential([
    keras.Input(shape=(PIXELES,)),
    layers.Dense(256, activation="relu"),
    layers.Dropout(TASA_DROPOUT),
    layers.Dense(128, activation="relu"),
    layers.Dropout(TASA_DROPOUT),
    layers.Dense(NUMERO_CLASES, activation="softmax"),
])

modelo_keras.compile(
    optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
```
| Pieza | Explicación |
|---|---|
| `keras.Sequential([...])` | Lista de capas que se aplican **en orden**, una detrás de otra → [[tensorflow-keras]] |
| `keras.Input(shape=(784,))` | Declara el tamaño de la entrada; con eso Keras ya puede crear los pesos. La coma hace que sea una tupla |
| `layers.Dense(256, activation="relu")` | Capa densa de 256 neuronas con ReLU |
| `layers.Dropout(0.3)` | Apaga el 30 % de las salidas de la capa anterior **solo durante el entrenamiento** |
| `compile(...)` | “Configura” el entrenamiento: optimizador, pérdida y métricas. No entrena nada aún |
| `summary()` | Tabla capa por capa con la forma de salida (`(None, 256)`: `None` = tamaño de lote, cualquiera) y los parámetros |

```python
historial_keras = modelo_keras.fit(
    X_train, y_train_one_hot,
    validation_data=(X_val, y_val_one_hot),
    epochs=EPOCAS, batch_size=TAMANO_LOTE, verbose=2,
)
```
| Pieza | Explicación |
|---|---|
| `fit` | Entrena: baraja, parte en lotes, calcula pérdida, gradientes, actualiza pesos, repite 20 épocas |
| `validation_data` | Al final de cada época mide pérdida y exactitud en validación (sin Dropout) |
| `verbose=2` | Una línea por época (con `1` saldría una barra animada que ensucia el notebook) |
| `historial_keras.history` | Diccionario con 4 listas de 20 valores: `loss`, `accuracy`, `val_loss`, `val_accuracy` |

**Cómo leer una línea de salida:**
```
391/391 - 2s - 5ms/step - accuracy: 0.9027 - loss: 0.2588 - val_accuracy: 0.8963 - val_loss: 0.2957
```
391 lotes procesados, 2 segundos, 5 ms por lote; exactitud y pérdida de entrenamiento (con Dropout, promediadas durante
la época) y de validación (al final de la época, sin Dropout). Entrenar las 20 épocas tardó **42 s**.

### 3.4 PyTorch con `nn.Module`
```python
class RedDNN(nn.Module):
    def __init__(self, tasa_dropout):
        super().__init__()
        self.oculta1 = nn.Linear(PIXELES, 256)
        self.oculta2 = nn.Linear(256, 128)
        self.salida = nn.Linear(128, NUMERO_CLASES)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(tasa_dropout)

    def forward(self, x):
        x = self.dropout(self.relu(self.oculta1(x)))
        x = self.dropout(self.relu(self.oculta2(x)))
        return self.salida(x)

    def predecir_probabilidades(self, x):
        return torch.softmax(self.forward(x), dim=1)
```
| Pieza | Explicación |
|---|---|
| `class RedDNN(nn.Module)` | La red es una clase que **hereda** de `nn.Module`; así PyTorch encuentra solo sus parámetros → [[pytorch]] |
| `super().__init__()` | Inicializa la parte de `nn.Module`. Obligatorio, si no da error al asignar capas |
| `nn.Linear(784, 256)` | Equivale a `Dense(256)`, pero hay que decir **también** el tamaño de entrada |
| `self.relu`, `self.dropout` | Se declaran una vez y se reutilizan (no tienen pesos propios) |
| `forward(self, x)` | El recorrido de los datos, escrito a mano. Se lee de adentro hacia afuera: Linear → ReLU → Dropout |
| `return self.salida(x)` | Devuelve **logits**: 10 números sin normalizar (pueden ser negativos y no suman 1) |
| `torch.softmax(..., dim=1)` | Aplica la softmax a lo largo de las 10 clases (dimensión 1; la 0 son las imágenes del lote) |

**¿Y la softmax que pide el enunciado?** Es la duda más importante de PyTorch:
- `nn.CrossEntropyLoss` **ya aplica la softmax por dentro** (hace `LogSoftmax` + `NLLLoss`, numéricamente más estable).
- Si pusiéramos `nn.Softmax` al final de `forward` **y** usáramos `CrossEntropyLoss`, la softmax se aplicaría **dos
  veces**: las probabilidades quedarían aplastadas, los gradientes serían débiles y la red aprendería peor.
- Por eso la red entrena con logits, y para predecir se usa `predecir_probabilidades`, que sí aplica la softmax. El modelo
  completo **termina en softmax**, igual que el de Keras (el notebook comprueba que las probabilidades suman 1.0).

```python
funcion_perdida = nn.CrossEntropyLoss()
optimizador = torch.optim.Adam(modelo_pytorch.parameters(), lr=TASA_APRENDIZAJE)
```
`modelo_pytorch.parameters()` le entrega a Adam la lista de todos los pesos que tiene que mover. El bucle que suma
`parametro.numel()` (número de elementos de cada tensor de pesos) da **235 146**, idéntico a Keras.

**Los datos en lotes:**
```python
conjunto_train = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
cargador_train = DataLoader(conjunto_train, batch_size=TAMANO_LOTE, shuffle=True,
                            generator=torch.Generator().manual_seed(SEMILLA))
cargador_val = DataLoader(conjunto_val, batch_size=1000)
```
| Pieza | Explicación |
|---|---|
| `torch.from_numpy(...)` | Convierte el arreglo de NumPy en tensor de PyTorch sin copiar memoria |
| `.long()` | Etiquetas como enteros de 64 bits: lo que exige `CrossEntropyLoss` |
| `TensorDataset(X, y)` | Empareja cada imagen con su etiqueta |
| `DataLoader(..., batch_size=128, shuffle=True)` | Al recorrerlo con `for` entrega lotes de 128, barajados en cada época → [[epocas-y-lotes]] |
| `generator=...manual_seed(SEMILLA)` | Barajado reproducible |
| `batch_size=1000` en validación | Al evaluar no se entrena, así que lotes grandes = más rápido |

**El bucle de entrenamiento (lo que Keras esconde dentro de `fit`):**
```python
def entrenar_una_epoca(modelo, cargador):
    modelo.train()
    for imagenes, etiquetas in cargador:
        optimizador.zero_grad()
        salidas = modelo(imagenes)
        perdida = funcion_perdida(salidas, etiquetas)
        perdida.backward()
        optimizador.step()
        ...
```
| Línea | Explicación |
|---|---|
| `modelo.train()` | Modo entrenamiento: el Dropout **se enciende** |
| `optimizador.zero_grad()` | PyTorch **acumula** gradientes; hay que borrar los del lote anterior |
| `modelo(imagenes)` | Llama a `forward` → propagación hacia adelante ([[red-neuronal]]) |
| `funcion_perdida(salidas, etiquetas)` | Pérdida promedio del lote |
| `perdida.backward()` | **Retropropagación**: calcula el gradiente de la pérdida respecto a cada peso → [[descenso-del-gradiente]] |
| `optimizador.step()` | Adam mueve cada peso según su gradiente |
| `perdida.item()` | Convierte el tensor de un solo número a `float` de Python |
| `perdida.item() * len(etiquetas)` | Pérdida total del lote; al final se divide entre el total para tener el promedio de la época |
| `salidas.argmax(dim=1)` | La clase con mayor puntuación = la predicción |
| `(pred == etiquetas).sum().item()` | Cuántos aciertos hubo en el lote |

```python
def evaluar_pytorch(modelo, cargador):
    modelo.eval()
    with torch.no_grad():
        ...
```
| Línea | Explicación |
|---|---|
| `modelo.eval()` | Modo evaluación: el Dropout **se apaga** (en Keras esto es automático) |
| `with torch.no_grad():` | No guarda la información para calcular gradientes: más rápido y menos memoria. Al evaluar no se aprende |

El `for epoca in range(1, EPOCAS + 1)` repite entrenar + evaluar 20 veces y va llenando `historial_pytorch` con las mismas 4
claves que usa Keras, para poder graficar ambos con la misma función. Tardó **37.6 s**.

### 3.5 Guardar
| Línea | Qué guarda |
|---|---|
| `modelo_keras.save("salidas/modelo_keras.keras")` | Arquitectura + pesos + configuración del optimizador. Se recarga con `keras.models.load_model(...)` |
| `torch.save(modelo_pytorch.state_dict(), "...pt")` | **Solo los pesos** (diccionario nombre → tensor). Para recargar hay que crear `RedDNN(0.3)` y hacer `load_state_dict(...)` |
| `pd.DataFrame(historial).to_csv(...)` | Las curvas, para no tener que reentrenar si solo se quieren las gráficas |

---

## 4. Fase 3 — Validación y evaluación

### 4.1 ¿Por qué hold-out y no validación cruzada?
En la Práctica 2 usamos [[validacion-cruzada]] porque con 640 filas y 13 legendarios en prueba una sola partición era muy
ruidosa. Aquí hay **10 000 imágenes de validación**: una sola partición ya da una estimación muy estable (con 10 000
ejemplos y ~90 % de acierto el error típico de la estimación es ≈ ±0.3 puntos). Repetir el entrenamiento 5 veces solo
multiplicaría el tiempo. Es lo habitual en Deep Learning con datasets grandes → [[conjunto-de-validacion]].

### 4.2 Curvas de pérdida y exactitud
`graficar_curvas(historial, titulo, ejes)` dibuja en dos ejes (pérdida y exactitud) las curvas de entrenamiento (azul) y
validación (naranja). `plt.subplots(2, 2)` crea una cuadrícula 2 × 2: fila 0 Keras, fila 1 PyTorch. Ver
[[curvas-de-aprendizaje]].

`np.argmin(historial["val_loss"]) + 1` → la época con la menor pérdida de validación (el `+ 1` porque las listas empiezan
en 0 y las épocas en 1): **16 en Keras y 19 en PyTorch**.

**Qué se ve:**
| Observación | Explicación |
|---|---|
| La pérdida de entrenamiento baja todo el tiempo (0.65 → 0.26) | La red sigue aprendiendo (no hay subajuste) |
| La de validación baja hasta la época ~8 y luego se aplana en ≈ 0.29–0.30 | Ya aprendió lo generalizable; lo que gana después es casi solo “memoria” |
| Al principio la exactitud de **entrenamiento es menor que la de validación** | Truco del Dropout: el entrenamiento se mide con el 30 % de neuronas apagadas y promediado durante la época; la validación, con la red completa al final de la época |
| Las curvas se cruzan hacia la época 12–14 | Inicio de un sobreajuste **leve** |

Con el Dropout apagado (`evaluate`), la exactitud real de entrenamiento es 0.917 vs 0.896 en validación: **2 puntos de
brecha**. Sobreajuste controlado.

### 4.3 Evaluación en prueba
```python
probabilidades_keras = modelo_keras.predict(X_prueba, verbose=0)
prediccion_keras = probabilidades_keras.argmax(axis=1)
```
`predict` devuelve una matriz 10 000 × 10 de probabilidades (la salida de la softmax); `argmax(axis=1)` elige, por fila, la
columna con mayor probabilidad = la clase predicha. En PyTorch es lo mismo con `predecir_probabilidades` dentro de
`modelo.eval()` + `torch.no_grad()`; `.numpy()` vuelve a NumPy para usar scikit-learn.

`classification_report(..., digits=3)` → precisión, recall y F1 por clase con 3 decimales ([[metricas-de-clasificacion]]):

| | Keras | PyTorch |
|---|---|---|
| Accuracy prueba | **0.883** | **0.885** |
| F1 macro | 0.882 | 0.885 |
| Mejores clases (F1) | Pantalón 0.98, Bolso 0.97, Sandalia 0.97 | Pantalón 0.98, Bolso 0.98, Sandalia 0.97 |
| Peores clases (F1) | **Camisa 0.70**, Suéter 0.79, Abrigo 0.80, Camiseta 0.84 | **Camisa 0.70**, Abrigo 0.80, Suéter 0.80, Camiseta 0.83 |

**Macro vs weighted:** *macro* = promedio simple de las 10 clases; *weighted* = ponderado por cuántas hay de cada una. Como
todas tienen 1 000, aquí **dan lo mismo**. En Pokémon (desbalanceado) eran muy distintos.

**Validación 0.896 vs prueba 0.883:** la validación se usó para tomar decisiones, así que es un poco optimista. El número
que se reporta como rendimiento real es el de **prueba**.

### 4.4 Matriz de confusión y errores
`ConfusionMatrixDisplay.from_predictions(..., ax=ejes[0], colorbar=False, xticks_rotation=45)` dibuja la
[[matriz-de-confusion]] 10 × 10 en un eje concreto (para poner Keras y PyTorch lado a lado). Filas = clase real, columnas
= clase predicha; la diagonal son los aciertos.

El bucle doble sobre `confusion_matrix(...)` recoge las casillas **fuera de la diagonal** como tuplas
`(cantidad, real, predicha)`; `sort(reverse=True)` las ordena de mayor a menor (Python ordena tuplas por su primer
elemento):

| Real → Predicha | Imágenes |
|---|---|
| Suéter → Abrigo | 133 |
| Camiseta → Camisa | 123 |
| Camisa → Abrigo | 91 |
| Camisa → Camiseta | 89 |
| Suéter → Camisa | 77 |
| Camisa → Suéter | 72 |

**Todas** son entre las cuatro prendas de torso que ya se parecían en las imágenes promedio de la Fase 1. La EDA lo había
anticipado. La **Camisa** es la peor porque se confunde con las otras tres a la vez.

`np.where(prediccion != y_prueba)[0]` → índices de las 1 172 imágenes mal clasificadas por Keras. En la cuadrícula, el
título muestra la clase real, la predicha y `probabilidades.max() * 100` (qué tan segura estaba la red). Muchos errores son
**razonables** (camisas sin botones, botines bajos que parecen zapatillas) y varios tienen probabilidades del 45–67 %: la red
“dudaba”.

### 4.5 Influencia de la arquitectura y del Dropout
```python
def crear_modelo_keras(capas_ocultas, tasa_dropout):
    modelo = keras.Sequential()
    modelo.add(keras.Input(shape=(PIXELES,)))
    for neuronas in capas_ocultas:
        modelo.add(layers.Dense(neuronas, activation="relu"))
        if tasa_dropout > 0:
            modelo.add(layers.Dropout(tasa_dropout))
    ...
```
Otra forma de usar `Sequential`: crear uno vacío y agregar capas con `.add()` dentro de un `for`. Así una lista como
`[512, 256, 128]` genera tres capas ocultas. El diccionario `arquitecturas` guarda, para cada nombre, la tupla
`(capas_ocultas, tasa_dropout)`. La propuesta no se reentrena: se reutilizan `modelo_keras` y su historial.

`modelo.evaluate(X_train, ...)` mide la exactitud de entrenamiento **con el Dropout apagado**, para que la **brecha**
(train − val) sea una comparación justa.

| Arquitectura | Parámetros | Acc. train | Acc. val | Brecha | val_loss mín. (época) | val_loss final |
|---|---|---|---|---|---|---|
| 64, sin Dropout | 50 890 | 0.913 | 0.892 | 0.021 | 0.314 (18) | 0.317 |
| 256-128, sin Dropout | 235 146 | 0.927 | 0.893 | 0.034 | 0.308 (7) | **0.352** |
| **256-128, Dropout 0.3** | 235 146 | 0.917 | 0.896 | 0.020 | 0.291 (16) | 0.296 |
| 512-256-128, sin Dropout | 567 434 | 0.929 | 0.896 | 0.034 | 0.309 (5) | **0.395** |
| 512-256-128, Dropout 0.3 | 567 434 | 0.918 | 0.897 | 0.021 | 0.290 (16) | 0.294 |

**Las 4 lecciones:**
1. **Sin Dropout → sobreajuste de libro:** la pérdida de validación toca fondo en la época 5–7 y luego **sube** (gráfica:
   líneas roja y naranja subiendo) mientras la de entrenamiento sigue bajando → [[sobreajuste]].
2. **Curiosidad:** aunque la pérdida de validación sube, la exactitud de validación casi no baja. La red sigue acertando
   las mismas imágenes, pero se vuelve **demasiado segura en las que falla** (dice “Abrigo 99 %” cuando es Suéter), y la
   entropía cruzada castiga muchísimo estar seguro y equivocado. Por eso se mira la **pérdida**, no solo la exactitud.
3. **Con Dropout** la brecha baja de 3.4 a 2 puntos y la pérdida de validación sigue bajando hasta el final → [[dropout]].
4. **Poca capacidad** (una capa de 64) da la peor validación: tiende al [[subajuste]]. **Mucha capacidad** (567 mil) casi no
   mejora (0.896 → 0.897). Una red densa sobre píxeles aplanados se estanca cerca del 90 %: no sabe qué píxeles son vecinos.
   Para pasar ese techo hace falta una [[cnn]].

`colores` es una lista de 5 colores para distinguir las 5 líneas; `posicion` avanza en cada vuelta del `for` para tomar el
siguiente.

### 4.6 TensorFlow vs PyTorch
`(prediccion_keras == prediccion_pytorch).mean()` → proporción de imágenes con la misma predicción: **93.9 %**. ¿Por qué no
100 % si la red es igual? Porque cada librería genera sus **propios pesos iniciales** y su **propio orden de lotes**: son dos
entrenamientos distintos que llegan a soluciones parecidas pero no idénticas (cada una comete ~1 150 errores, no todos en
las mismas imágenes).

| | Keras | PyTorch |
|---|---|---|
| Parámetros | 235 146 | 235 146 |
| Tiempo (CPU) | 42.0 s | 37.6 s |
| Accuracy validación | 0.896 | 0.900 |
| Accuracy prueba | 0.883 | 0.885 |
| F1 macro prueba | 0.882 | 0.885 |
| Líneas (modelo + entrenamiento) | ≈ 20 | ≈ 70 |

**Diferencias prácticas:**
| Aspecto | Keras | PyTorch |
|---|---|---|
| Definir la red | Lista de capas | Clase con `__init__` + `forward` |
| Entrenar | `compile` + `fit` | Bucle a mano (`zero_grad`, `backward`, `step`) |
| Validación por época | `validation_data=` | Programar `evaluar_pytorch` |
| Dropout on/off | Automático | `model.train()` / `model.eval()` |
| Softmax | En la última capa | Dentro de la pérdida + `torch.softmax` al predecir |
| Flexibilidad | Menor con `Sequential` | Total |

**Para el informe:** el resultado es el mismo; cambia la **forma de trabajar**. Keras es más rápido de escribir y más difícil
de equivocarse; PyTorch da control y transparencia totales (útil para investigación y modelos raros).

---

## 5. ¿Sobreajuste o subajuste?

| Situación | Entrenamiento | Validación | Diagnóstico |
|---|---|---|---|
| Propuesta (256-128 + Dropout) | 0.917 | 0.896 | **Sobreajuste leve y controlado** |
| Mismas capas sin Dropout | 0.927 | 0.893 (pérdida subiendo desde la época 7) | **Sobreajuste** |
| Una capa de 64 | 0.913 | 0.892 | Le falta capacidad → tendencia al **subajuste** |

**Respuesta para el informe:** el modelo propuesto **no subajusta** (supera el 91 % en entrenamiento y la pérdida baja de
forma sostenida) y su **sobreajuste es leve** (2 puntos de brecha, pérdida de validación estable) gracias al Dropout. Sin
Dropout, el sobreajuste aparece desde la época 5–7. Ver [[sobreajuste]], [[subajuste]] y [[curvas-de-aprendizaje]].

---

## 6. Resumen visual

```
Fashion-MNIST (torchvision): 60 000 train + 10 000 test, 28×28 uint8, 10 clases balanceadas
   │  EDA: sin faltantes, sin duplicados, sin fuga; clases de torso muy parecidas
   │  aplanar (784) + /255 (0–1) + split estratificado 50 000 / 10 000
   ▼
DNN: 784 → Dense 256 ReLU → Dropout 0.3 → Dense 128 ReLU → Dropout 0.3 → Dense 10 Softmax  (235 146 parámetros)
   │  Adam (0.001) · entropía cruzada · 20 épocas · lotes de 128
   ├─ Keras (Sequential + fit)          → val 0.896 | prueba 0.883 | 42 s
   └─ PyTorch (nn.Module + bucle)       → val 0.900 | prueba 0.885 | 38 s
   │
   ├─ peor clase: Camisa (F1 0.70); confusiones: Suéter→Abrigo, Camiseta→Camisa
   └─ arquitecturas: sin Dropout la val_loss sube (0.31 → 0.35–0.40); red más grande +0.1 punto; techo ≈ 90 % → CNN
```

## 7. Preguntas que te pueden hacer (y respuestas cortas)

- **¿Por qué Fashion-MNIST y no MNIST?** MNIST es demasiado fácil (>98 %) y casi no deja errores que analizar; Fashion-MNIST
  tiene el mismo formato pero clases parecidas que permiten ver sobreajuste y confusiones reales.
- **¿Por qué se aplanan las imágenes?** Porque las capas densas reciben vectores; 28 × 28 → 784.
- **¿Por qué dividir entre 255?** Para tener entradas entre 0 y 1: gradientes estables y entrenamiento más rápido. No
  aprende nada de los datos, así que no hay fuga.
- **¿Qué hace el Dropout?** Apaga al azar el 30 % de las neuronas en cada paso de entrenamiento para que la red no dependa
  de unas pocas; en evaluación se apaga. Redujo la brecha de 3.4 a 2 puntos.
- **¿Para qué sirve la softmax?** Convierte las 10 puntuaciones en probabilidades que suman 1; la clase predicha es la de
  mayor probabilidad.
- **¿Por qué el modelo de PyTorch no tiene `nn.Softmax` en `forward`?** Porque `CrossEntropyLoss` ya la aplica por dentro;
  ponerla dos veces empeora el aprendizaje. Al predecir se aplica `torch.softmax`.
- **¿Por qué al principio la exactitud de entrenamiento es menor que la de validación?** Se mide con Dropout encendido y
  promediada durante la época; la validación usa la red completa al final de la época.
- **¿Por qué no validación cruzada?** Con 10 000 imágenes de validación la estimación ya es estable (≈ ±0.3 puntos); repetir
  5 entrenamientos no aporta y cuesta 5 veces más.
- **¿Por qué la prueba da menos que la validación?** La validación se usó para decidir; la prueba es la única estimación sin
  sesgo.
- **¿Cuál framework es mejor?** Ninguno en resultados (0.883 vs 0.885). Keras: menos código. PyTorch: más control.
- **¿Cómo se mejoraría?** *Early stopping* con los mejores pesos, ajustar Dropout y tasa de aprendizaje, aumento de datos
  y, sobre todo, una CNN (≈ 91–93 % en este dataset).

## Conceptos usados en esta práctica
[[aprendizaje-supervisado]] · [[clasificacion]] · [[caracteristicas-y-etiqueta]] · [[desbalance-de-clases]] ·
[[imagenes-como-datos]] · [[normalizacion-min-max]] · [[one-hot-encoding]] · [[train-test-split]] ·
[[conjunto-de-validacion]] · [[fuga-de-informacion]] · [[red-neuronal]] · [[mlp]] · [[funciones-de-activacion]] ·
[[dropout]] · [[regularizacion-l2]] · [[funcion-de-perdida]] · [[optimizador-adam]] · [[descenso-del-gradiente]] ·
[[epocas-y-lotes]] · [[tensorflow-keras]] · [[pytorch]] · [[curvas-de-aprendizaje]] · [[early-stopping]] ·
[[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[sobreajuste]] · [[subajuste]] · [[validacion-cruzada]] ·
[[cnn]] · [[histograma-y-boxplot]]
