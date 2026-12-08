---
titulo: Guía de defensa y revisión — Práctica 3
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica3
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, imagenes-como-datos, normalizacion-min-max, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, red-neuronal, mlp, funciones-de-activacion, dropout, regularizacion-l2, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, tensorflow-keras, pytorch, curvas-de-aprendizaje, early-stopping, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste, validacion-cruzada, cnn, histograma-y-boxplot, media, gradiente-desvaneciente, valores-faltantes]
---

# Guía de defensa y revisión — Práctica 3: Red neuronal profunda (DNN) en TensorFlow y PyTorch (Fashion-MNIST)

> **Referencias de esta práctica:**
> - [[practica3/GUIA_DUMMIES|Guía conceptual completa]] (explicación teórica y narrativa de decisiones)
> - [[practica3/GUIA_CODIGO|Guía línea por línea completa]] (las 25 celdas de código comentadas línea a línea)
> - Notebook ejecutable: `practica3_fashion_mnist.ipynb` (47 celdas totales: 22 Markdown + 25 de código)
> - Informe entregado: `informe/informe_practica3.pdf`

---

## Ficha rápida para el formulario y mapa de navegación

### Datos clave de la práctica
| Campo | Valor exacto |
|---|---|
| **Dataset** | **Fashion-MNIST** (Zalando Research), descargado con `torchvision.datasets.FashionMNIST` |
| **Tamaño y formato** | 70 000 imágenes `28 × 28` en escala de grises (`uint8`, `0–255`), 10 clases balanceadas (60 000 train + 10 000 test) |
| **Tipo de problema** | [[aprendizaje-supervisado]] — [[clasificacion]] multiclase (10 prendas) |
| **Partición usada** | *Hold-out* estratificado (`SEMILLA = 42`): **50 000 entrenamiento / 10 000 validación / 10 000 prueba** |
| **Arquitectura DNN** | `Entrada(784) → Dense(256, ReLU) → Dropout(0.3) → Dense(128, ReLU) → Dropout(0.3) → Dense(10, Softmax)` (**235 146 parámetros**) |
| **Entrenamiento** | [[optimizador-adam\|Adam]] (`lr = 0.001`), entropía cruzada categórica, **20 épocas**, lotes de **128** (391 pasos/época), CPU |
| **Resultado Keras** | Val acc `0.8963` (`val_loss` mín `0.2909`, ép. 16) · **Prueba acc `0.8828` / F1 macro `0.8824`** · `42.0 s` |
| **Resultado PyTorch** | Val acc `0.8998` (`val_loss` mín `0.2821`, ép. 19) · **Prueba acc `0.8854` / F1 macro `0.8848`** · `37.6 s` |
| **Acuerdo entre frameworks** | **93.92 %** de predicciones idénticas en las 10 000 imágenes de prueba |
| **Clase más difícil / más fácil** | Peor: **Camisa** (F1 `0.703` en ambos) · Mejores: **Pantalón** (`0.979–0.981`), **Bolso** (`0.974–0.975`), **Sandalia** (`0.971–0.973`) |

### Tabla resumen de la rúbrica oficial (Práctica 3)
| # | Criterio de la rúbrica | Peso | Celdas del notebook | Sección del informe (`informe_practica3.pdf`) |
|---|---|---|---|---|
| **1** | Selección adecuada del dataset | **15 %** | Celdas 1–4 (Código #1–#2) | Sección 1 (*Dataset y análisis exploratorio*) |
| **2** | Exploración y análisis inicial de los datos | **25 %** | Celdas 5–17 (Código #3–#9) | Sección 1 (*Dataset y análisis exploratorio*) |
| **3** | Diseño e implementación del modelo DNN (PyTorch y TensorFlow) | **30 %** | Celdas 18–30 (Código #10–#17) | Sección 2 (*Preprocesamiento y arquitectura DNN*) |
| **4** | Validación y análisis de resultados | **20 %** | Celdas 31–46 (Código #18–#25) | Secciones 3 y 4 (*Resultados* y *Análisis*) |
| **5** | Reporte y conclusiones | **10 %** | Celda 47 + `informe_practica3.pdf` + `salidas/` | Sección 5 (*Conclusiones y mejoras*) |

### Mapa rápido de navegación ("¿Dónde haces X?")
| Si el profesor pregunta "¿dónde...?" | Celda del notebook (Código #) | Variables / funciones clave | Salida generada |
|---|---|---|---|
| Configuras entorno, `os.environ` y semillas | **Celda 2** (Código #1) | `SEMILLA = 42`, `keras.utils.set_random_seed`, `torch.manual_seed` | Crea `salidas/` |
| Descargas y cargas Fashion-MNIST | **Celda 4** (Código #2) | `datasets.FashionMNIST`, `imagenes_entrenamiento`, `nombres_clases` | `datos/FashionMNIST/raw/` |
| Revisas shapes, `uint8` y rango `0–255` | **Celda 6** (Código #3) | `.shape`, `.dtype`, `.min()`, `.max()`, `np.unique` | Consola |
| Muestras ejemplos visuales (3 × 10) | **Celda 8** (Código #4) | `np.where`, `plt.imshow(..., cmap="gray")` | Galería 3×10 |
| Compruebas balanceo de clases | **Celdas 10–11** (Código #5–#6) | `np.bincount`, `tabla_clases` | Tabla + barras |
| Analizas intensidades e imágenes promedio | **Celdas 13–14** (Código #7–#8) | `frecuencia_valores`, `plt.yscale("log")`, `.mean(axis=0)` | Histograma log + 10 siluetas |
| Auditas duplicados, ruido de etiqueta y fuga train/test | **Celda 16** (Código #9) | `np.unique(..., axis=0)`, `etiquetas_por_grupo`, `.tobytes()` | `0` duplicados, `0` fuga |
| Aplanas, normalizas `/ 255.0`, separas validación y aplicas one-hot | **Celda 19** (Código #10) | `PIXELES = 784`, `X_train`, `X_val`, `train_test_split`, `to_categorical` | Shapes `(50000, 784)`, `float32` |
| Fijas hiperparámetros comunes a ambos frameworks | **Celda 21** (Código #11) | `EPOCAS = 20`, `TAMANO_LOTE = 128`, `TASA_DROPOUT = 0.3`, `TASA_APRENDIZAJE = 0.001` | — |
| Defines, compilas y entrenas Keras (`Sequential`) | **Celdas 23–24** (Código #12–#13) | `modelo_keras`, `.compile()`, `.summary()`, `historial_keras`, `tiempo_keras` | 235 146 params, `42.0 s` |
| Defines `RedDNN` en PyTorch (`nn.Module`) | **Celda 26** (Código #14) | `class RedDNN(nn.Module)`, `forward`, `predecir_probabilidades`, `nn.CrossEntropyLoss` | 235 146 params |
| Armas `DataLoader` y el bucle manual (5 pasos + `eval`/`no_grad`) | **Celdas 27–28** (Código #15–#16) | `TensorDataset`, `DataLoader`, `entrenar_una_epoca`, `evaluar_pytorch`, `historial_pytorch` | `37.6 s` |
| Guardas modelos entrenados e historiales en disco | **Celda 30** (Código #17) | `modelo_keras.save`, `torch.save(modelo_pytorch.state_dict(), ...)` | `salidas/modelo_keras.keras`, `salidas/modelo_pytorch.pt`, `salidas/historial_*.csv` |
| Graficas curvas de pérdida y exactitud + mejor época | **Celda 32** (Código #18) | `graficar_curvas`, `np.argmin(historial["val_loss"]) + 1` | Panel 2×2 |
| Evalúas en prueba + reporte de clasificación | **Celda 35** (Código #19) | `probabilidades_keras`, `probabilidades_pytorch`, `classification_report` | Test acc `0.883` / `0.885` |
| Dibujas matrices de confusión, Top 6 confusiones y 16 errores | **Celdas 36–38** (Código #20–#22) | `ConfusionMatrixDisplay`, `matriz_keras`, `confusiones`, `errores` | Matrices 10×10 + galería 2×8 |
| Comparas 5 arquitecturas (capacidad y Dropout) | **Celdas 41–42** (Código #23–#24) | `crear_modelo_keras`, `arquitecturas`, `modelo.evaluate`, `tabla_arquitecturas` | `salidas/comparacion_arquitecturas.csv` |
| Comparas Keras vs PyTorch (% coincidencia + tabla) | **Celda 45** (Código #25) | `coincidencia`, `tabla_frameworks` | `93.92 %` acuerdo |
| Sintetizas conclusiones y mejoras | **Celda 47** (Markdown) | — | `informe/informe_practica3.pdf` §5 |

---

## 1. Selección adecuada del dataset (15 %)

### Qué responder y por qué
- **Dataset elegido:** **Fashion-MNIST** (Zalando Research), compuesto por **70 000 imágenes** (`60 000` de entrenamiento + `10 000` de prueba) en escala de grises de `28 × 28` píxeles y **10 clases** de prendas (`Camiseta`, `Pantalón`, `Suéter`, `Vestido`, `Abrigo`, `Sandalia`, `Camisa`, `Zapatilla`, `Bolso`, `Botín`).
- **Por qué Fashion-MNIST y no MNIST clásico:** el enunciado permite MNIST o una variante. MNIST (dígitos `0–9`) está prácticamente resuelto: una red densa simple supera el `98 %` y apenas deja errores interpretables. Fashion-MNIST conserva **exactamente el mismo formato** (`28 × 28`, 1 canal, 10 clases), pero introduce categorías visualmente muy parecidas (camisa, camiseta, suéter, abrigo), lo que permite observar de verdad el [[sobreajuste]], el efecto del [[dropout|Dropout]] y una [[matriz-de-confusion]] con errores analizables.
- **Encaje con el problema:** es [[aprendizaje-supervisado]] de [[clasificacion]] **multiclase** (cada imagen tiene exactamente una etiqueta `0–9`, [[caracteristicas-y-etiqueta]]).
- **Por qué se carga con `torchvision` y se pasa a `.numpy()`:** `torchvision.datasets.FashionMNIST` descarga automáticamente el split oficial en `datos/FashionMNIST/raw/`; convertir `.data` y `.targets` a NumPy garantiza alimentar **exactamente los mismos datos** a [[tensorflow-keras|Keras]] y a [[pytorch|PyTorch]] para una comparación justa.
- **Reproducibilidad desde la primera celda:** `os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"` y `os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"` van **antes** de `import tensorflow`; además se fijan **dos** semillas (`keras.utils.set_random_seed(SEMILLA)` y `torch.manual_seed(SEMILLA)`) porque cada framework tiene su propio generador aleatorio.

### Dónde mostrarlo
- **Notebook:** Celda 3 (justificación), **Celda 2** (Código #1: entorno y semillas) y **Celda 4** (Código #2: carga de Fashion-MNIST).
- **Informe:** Sección 1 (*Dataset y análisis exploratorio*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Entorno y semillas (Celda 2 / Código #1, extracto sustantivo):**
```python
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"     # oculta mensajes informativos de TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"    # resultados reproducibles en CPU
...
SEMILLA = 42
keras.utils.set_random_seed(SEMILLA)   # semillas de Python, NumPy y TensorFlow
torch.manual_seed(SEMILLA)
```

**Bloque B — Carga del dataset (Celda 4 / Código #2, completo):**
```python
datos_entrenamiento = datasets.FashionMNIST(root="datos", train=True, download=True)
datos_prueba = datasets.FashionMNIST(root="datos", train=False, download=True)

imagenes_entrenamiento = datos_entrenamiento.data.numpy()
etiquetas_entrenamiento = datos_entrenamiento.targets.numpy()
imagenes_prueba = datos_prueba.data.numpy()
etiquetas_prueba = datos_prueba.targets.numpy()

nombres_clases = ["Camiseta", "Pantalón", "Suéter", "Vestido", "Abrigo",
                  "Sandalia", "Camisa", "Zapatilla", "Bolso", "Botín"]
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"` | Desactiva optimizaciones `oneDNN` de CPU que introducen variaciones numéricas entre corridas. Debe ir **antes** de `import tensorflow`. |
| `keras.utils.set_random_seed(SEMILLA)` + `torch.manual_seed(SEMILLA)` | Fija Python/NumPy/TensorFlow y aparte PyTorch. Aunque compartan semilla `42`, cada librería tiene su propio algoritmo de inicialización. |
| `datasets.FashionMNIST(root="datos", train=True, download=True)` | Descarga el split oficial de 60 000 fotos solo si no existe en `datos/`. Con `train=False` trae las 10 000 de prueba. |
| `.data.numpy()` / `.targets.numpy()` | Extrae tensores crudos (`uint8` `0–255` e `int64` `0–9`) como arrays NumPy para usarlos igual en EDA, scikit-learn, Keras y PyTorch. |
| `nombres_clases = [...]` | Traduce el índice `0..9` al nombre oficial de Zalando (`nombres_clases[6]` = `"Camisa"`, `nombres_clases[9]` = `"Botín"`). |

> Para los imports auxiliares y constantes de color de la Celda 2, consulta [[practica3/GUIA_CODIGO|la guía línea por línea (Celdas #1–#2)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Cambiar a MNIST clásico en vivo:** en la **Celda 4**, cambiar `datasets.FashionMNIST` por `datasets.MNIST` y actualizar `nombres_clases = [str(i) for i in range(10)]`. El resto del notebook corre sin cambiar una línea porque el formato `(28, 28)` y 10 clases es idéntico; la exactitud subiría por encima del `98 %`.
- **¿Qué pasa si mueves `os.environ[...]` después de `import tensorflow as tf`?** No hacen nada: TensorFlow lee las variables de entorno en el momento de importarse.
- **¿Qué pasa si pones `download=False` en una PC sin la carpeta `datos/`?** Lanza `RuntimeError: Dataset not found`.
- **¿Qué pasa si desordenas `nombres_clases`?** Las redes entrenan igual (solo ven enteros `0..9`), pero todas las gráficas, el `classification_report` y la matriz de confusión etiquetarían mal las prendas.

---

## 2. Exploración y análisis inicial de los datos (25 %)

### Qué responder y por qué
- **Dimensiones, tipos y [[valores-faltantes]] (Celda 6):** `imagenes_entrenamiento` tiene forma `(60000, 28, 28)` y `imagenes_prueba` `(10000, 28, 28)`, ambos tipo `uint8` con mínimo `0` (negro/fondo) y máximo `255` (blanco); etiquetas `int64` de `0` a `9`. Al ser imágenes `uint8` ([[imagenes-como-datos]]), **no existen valores faltantes (`NaN`)** ni variables categóricas de texto.
- **Balanceo perfecto (Celdas 10–11):** `6 000` imágenes por clase en entrenamiento y `1 000` en prueba (**`10.0 %` exacto cada clase**). A diferencia de las Prácticas 1 y 2 (Pokémon tenía [[desbalance-de-clases]] con 8 % legendarios), aquí predecir siempre una sola clase solo daría `10 %`, así que **accuracy sí es representativa** (aunque igual reportaremos precisión, recall y F1 por clase para localizar dónde falla la red).
- **Distribución de intensidades (Celda 13):** sobre los `47 040 000` píxeles de entrenamiento, **`50.21 %` valen `0` (fondo negro)** y la [[media]] global es **`72.94`** (de `34.9` en Sandalia a `98.3` en Abrigo). El [[histograma-y-boxplot|histograma]] usa **escala logarítmica** (`plt.yscale("log")`) para que el pico de ~23 millones de ceros no aplaste al resto de intensidades `1–255`. Ver valores `0–255` justifica normalizar a `0–1`.
- **Imágenes promedio por clase — el hallazgo predictivo de la EDA (Celda 14):** promediar píxel a píxel las 6 000 imágenes de cada clase revela la silueta típica y **anticipa la matriz de confusión antes de entrenar**:
  - **Torso con mangas:** `Camiseta`, `Suéter`, `Abrigo` y `Camisa` tienen casi la misma mancha promedio → serán las peores clases.
  - **Calzado:** `Sandalia`, `Zapatilla` y `Botín` comparten orientación lateral.
  - **Siluetas únicas:** `Pantalón` y `Bolso` destacan claramente → serán las clases con mayor F1 (`> 0.97`).
- **Auditoría de calidad: duplicados, ruido de etiqueta y [[fuga-de-informacion]] (Celda 16):**
  - `60 000` imágenes de entrenamiento distintas → **`0` duplicados exactos** y **`0` grupos con etiquetas contradictorias**.
  - **`0` imágenes de prueba idénticas a entrenamiento** → sin fuga de información; la evaluación final en prueba será honesta.
  - **Ruido real:** no es técnico sino **ambigüedad visual** propia de `28 × 28` en grises (una camisa sin botones visibles puede parecer camiseta o abrigo incluso para una persona), lo que fija un techo natural al rendimiento.

### Dónde mostrarlo
- **Notebook:** Celdas 6, 8, 10, 11, 13, 14 y 16 (Código #3 a #9) + conclusiones en Celdas 7, 12, 15 y 17.
- **Informe:** Sección 1 (*Dataset y análisis exploratorio*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Histograma de 47 millones de píxeles e imagen promedio por clase (Celdas 13–14 / Código #7–#8):**
```python
# Celda 13 (Código #7)
frecuencia_valores = np.bincount(imagenes_entrenamiento.ravel(), minlength=256)
porcentaje_ceros = frecuencia_valores[0] / imagenes_entrenamiento.size * 100
...
plt.bar(range(256), frecuencia_valores, color=COLOR_AZUL, width=1.0)
plt.yscale("log")

# Celda 14 (Código #8)
for clase in range(10):
    imagen_promedio = imagenes_entrenamiento[etiquetas_entrenamiento == clase].mean(axis=0)
    plt.subplot(1, 10, clase + 1)
    plt.imshow(imagen_promedio, cmap="gray")
```

**Bloque B — Auditoría de duplicados, ruido de etiqueta y fuga train/test (Celda 16 / Código #9):**
```python
imagenes_planas_entrenamiento = imagenes_entrenamiento.reshape(len(imagenes_entrenamiento), -1)
unicas, grupo_de_cada_imagen, repeticiones = np.unique(
    imagenes_planas_entrenamiento, axis=0, return_inverse=True, return_counts=True
)
...
huellas_entrenamiento = set()
for imagen in imagenes_entrenamiento:
    huellas_entrenamiento.add(imagen.tobytes())

repetidas_en_prueba = 0
for imagen in imagenes_prueba:
    if imagen.tobytes() in huellas_entrenamiento:
        repetidas_en_prueba = repetidas_en_prueba + 1
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `np.bincount(imagenes_entrenamiento.ravel(), minlength=256)` | `.ravel()` aplana a 1D (47M píxeles); `bincount` cuenta cada tono `0..255` muchísimo más rápido que `plt.hist`. `minlength=256` garantiza siempre 256 barras. |
| `plt.yscale("log")` | Evita que los ~23.6M de píxeles en `0` (50.21 %) aplasten visualmente los tonos `1..255`. |
| `imagenes_entrenamiento[etiquetas_entrenamiento == clase].mean(axis=0)` | Filtra `(6000, 28, 28)` y colapsa el eje `0` (las fotos) conservando una imagen promedio `(28, 28)`. |
| `np.unique(imagenes_planas_entrenamiento, axis=0, return_inverse=True, return_counts=True)` | Busca **filas** (imágenes completas) idénticas; devuelve grupo por imagen y cuántas copias tiene cada grupo para detectar etiquetas contradictorias. |
| `imagen.tobytes()` dentro de un `set()` | Convierte cada array NumPy (mutable y no hasheable) en `bytes` inmutables; buscar las 10 000 fotos de prueba en `huellas_entrenamiento` pasa de $6\times 10^8$ comparaciones a $O(1)$ (~0.2 s). |

> Para las celdas de inspección básica (`shape`/`dtype`), galería 3×10 y gráfico de barras agrupadas, consulta [[practica3/GUIA_CODIGO|la guía línea por línea (Celdas #3–#6)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **¿Qué pasa si quitas `plt.yscale("log")` en la Celda 13?** La barra del `0` sube a 23 millones y los valores `1..255` desaparecen como una línea pegada al eje X.
- **¿Qué pasa si quitas `axis=0` en `.mean(axis=0)` (Celda 14) o en `np.unique(..., axis=0)` (Celda 16)?**
  - En `.mean()`: devuelve un solo número flotante en vez de `(28, 28)` y `plt.imshow` falla con `TypeError`.
  - En `np.unique()`: aplana los 47 millones de píxeles y solo devuelve los 256 tonos únicos `0..255` en lugar de imágenes únicas.
- **¿Qué pasa si quitas `.tobytes()` y haces `huellas_entrenamiento.add(imagen)`?** `TypeError: unhashable type: 'numpy.ndarray'` (los arrays NumPy son mutables).
- **¿Qué harías si sí hubieran salido imágenes de prueba repetidas en entrenamiento o desbalance de clases?**
  - Si hubiera fuga: eliminar las duplicadas de prueba (o deduplicar antes del split).
  - Si hubiera [[desbalance-de-clases]]: priorizar F1 macro y ponderar clases (`class_weight` en Keras / `weight` en `nn.CrossEntropyLoss`).

---

## 3. Diseño e implementación del modelo DNN (PyTorch y TensorFlow) (30 %)

### Qué responder y por qué
- **Preprocesamiento limpio y sin fuga (Celda 19):**
  1. **Aplanar (`reshape(-1, 784)`):** las capas totalmente conectadas (`Dense` / `nn.Linear`, [[mlp]]) reciben vectores 1D, no matrices `28 × 28`. Coste conocido: se pierde la vecindad espacial 2D (por eso una [[cnn]] supera después el techo del ~90 %).
  2. **Normalizar (`astype("float32") / 255.0`):** [[normalizacion-min-max]] a `[0.0, 1.0]`. Se usa Min-Max y no Z-score porque en imágenes `0` y `255` son límites teóricos fijos sin outliers; además, **dividir entre 255 no aprende estadísticas de los datos**, así que **no genera [[fuga-de-informacion]]**. Usar `float32` ahorra la mitad de RAM frente a `float64` y coincide con el tipo de pesos de PyTorch.
  3. **División en 3 conjuntos ([[conjunto-de-validacion]], [[train-test-split]]):** `train_test_split(..., test_size=10000, stratify=etiquetas_entrenamiento, random_state=SEMILLA)` divide los 60 000 originales en **50 000 train + 10 000 val** (exactamente 1 000 por clase), manteniendo los **10 000 de prueba** intactos para el final.
  4. **Etiquetas ([[one-hot-encoding]] solo en Keras):** `keras.utils.to_categorical(..., 10)` se crea solo para Keras porque `loss="categorical_crossentropy"` espera vectores `(N, 10)`; PyTorch usa directamente los enteros `0–9` convertidos a `.long()` porque `nn.CrossEntropyLoss` lo exige así.
- **Arquitectura DNN idéntica en ambos frameworks (`235 146` parámetros):**
  `784 → Dense 256 (ReLU) → Dropout 0.3 → Dense 128 (ReLU) → Dropout 0.3 → Dense 10 (Softmax)`
  - **Cálculo de parámetros** (`entradas × salidas + salidas`):
    - Capa 1: `784 × 256 + 256 = 200 960` (85 % del total)
    - Capa 2: `256 × 128 + 128 = 32 896`
    - Salida: `128 × 10 + 10 = 1 290`
    - Dropout: `0` parámetros entrenables → **Total = `235 146`** en ambos frameworks.
  - **Por qué cada pieza:** embudo `256 → 128` para resumir píxeles en rasgos abstractos; [[funciones-de-activacion|ReLU]] evita saturación y [[gradiente-desvaneciente]]; [[dropout|Dropout 0.3]] apaga 30 % de neuronas al azar en entrenamiento para frenar el [[sobreajuste]]; Softmax produce 10 probabilidades que suman `1.0`; [[optimizador-adam|Adam]] (`lr=0.001`), entropía cruzada ([[funcion-de-perdida]]), `20` épocas y lotes de `128` (`391` actualizaciones/época, [[epocas-y-lotes]]).
- **Diferencia clave [[tensorflow-keras|Keras]] vs [[pytorch|PyTorch]] (pregunta obligada):**
  - **Keras (`Sequential` + `compile` + `fit`):** alto nivel (~20 líneas); gestiona automáticamente lotes, barajado, validación y encendido/apagado del Dropout. Lleva `activation="softmax"` en la última capa.
  - **PyTorch (`nn.Module` + `DataLoader` + bucle manual):** control total (~70 líneas); tú escribes `entrenar_una_epoca` con los **5 pasos sagrados** (`zero_grad` → `forward` → `loss` → `backward` → `step`) y `evaluar_pytorch` con `modelo.eval()` y `torch.no_grad()`. **La capa final de `forward()` devuelve logits (SIN `Softmax`)** porque `nn.CrossEntropyLoss()` aplica `LogSoftmax + NLLLoss` internamente con mayor estabilidad numérica; `predecir_probabilidades()` aplica `torch.softmax(..., dim=1)` al inferir.

### Dónde mostrarlo
- **Notebook:** **Celda 19** (Código #10: preprocesamiento), **Celda 21** (Código #11: hiperparámetros), **Celdas 23–24** (Código #12–#13: Keras), **Celdas 26–28** (Código #14–#16: PyTorch) y **Celda 30** (Código #17: guardado).
- **Informe:** Sección 2 (*Preprocesamiento y arquitectura DNN*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Preprocesamiento, split estratificado y one-hot (Celda 19 / Código #10):**
```python
PIXELES = 28 * 28
NUMERO_CLASES = 10

X_entrenamiento_completo = imagenes_entrenamiento.reshape(-1, PIXELES).astype("float32") / 255.0
X_prueba = imagenes_prueba.reshape(-1, PIXELES).astype("float32") / 255.0
y_prueba = etiquetas_prueba

X_train, X_val, y_train, y_val = train_test_split(
    X_entrenamiento_completo, etiquetas_entrenamiento,
    test_size=10000, stratify=etiquetas_entrenamiento, random_state=SEMILLA
)

y_train_one_hot = keras.utils.to_categorical(y_train, NUMERO_CLASES)
y_val_one_hot = keras.utils.to_categorical(y_val, NUMERO_CLASES)
```

**Bloque B — TensorFlow / Keras: `Sequential`, `compile` y `fit` (Celdas 23–24 / Código #12–#13):**
```python
keras.utils.set_random_seed(SEMILLA)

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

historial_keras = modelo_keras.fit(
    X_train, y_train_one_hot,
    validation_data=(X_val, y_val_one_hot),
    epochs=EPOCAS,
    batch_size=TAMANO_LOTE,
    verbose=2,
)
```

**Bloque C — PyTorch: clase `RedDNN`, pérdida y optimizador (Celda 26 / Código #14):**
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
        return self.salida(x)                  # logits; la softmax va dentro de CrossEntropyLoss

    def predecir_probabilidades(self, x):
        return torch.softmax(self.forward(x), dim=1)

torch.manual_seed(SEMILLA)
modelo_pytorch = RedDNN(TASA_DROPOUT)
funcion_perdida = nn.CrossEntropyLoss()
optimizador = torch.optim.Adam(modelo_pytorch.parameters(), lr=TASA_APRENDIZAJE)
```

**Bloque D — PyTorch: `DataLoader`, los 5 pasos del bucle y `eval()`/`no_grad()` (Celda 27 / Código #15):**
```python
conjunto_train = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
conjunto_val = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).long())

cargador_train = DataLoader(conjunto_train, batch_size=TAMANO_LOTE, shuffle=True,
                            generator=torch.Generator().manual_seed(SEMILLA))
cargador_val = DataLoader(conjunto_val, batch_size=1000)

def entrenar_una_epoca(modelo, cargador):
    modelo.train()                             # activa el Dropout
    perdida_total = 0.0
    aciertos = 0
    total = 0
    for imagenes, etiquetas in cargador:
        optimizador.zero_grad()                # 1. borra gradientes del lote anterior
        salidas = modelo(imagenes)             # 2. forward pass (logits)
        perdida = funcion_perdida(salidas, etiquetas)  # 3. calcula pérdida
        perdida.backward()                     # 4. retropropagación (gradientes)
        optimizador.step()                     # 5. Adam actualiza pesos

        perdida_total = perdida_total + perdida.item() * len(etiquetas)
        aciertos = aciertos + (salidas.argmax(dim=1) == etiquetas).sum().item()
        total = total + len(etiquetas)
    return perdida_total / total, aciertos / total

def evaluar_pytorch(modelo, cargador):
    modelo.eval()                              # desactiva el Dropout
    perdida_total = 0.0
    aciertos = 0
    total = 0
    with torch.no_grad():                      # desactiva autograd: menos RAM y más rápido
        for imagenes, etiquetas in cargador:
            salidas = modelo(imagenes)
            perdida_total = perdida_total + funcion_perdida(salidas, etiquetas).item() * len(etiquetas)
            aciertos = aciertos + (salidas.argmax(dim=1) == etiquetas).sum().item()
            total = total + len(etiquetas)
    return perdida_total / total, aciertos / total
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `.reshape(-1, PIXELES).astype("float32") / 255.0` | Aplana `(N, 28, 28) → (N, 784)`, fija `float32` (obligatorio para los pesos de PyTorch) y normaliza a `[0, 1]`. |
| `keras.Input(shape=(PIXELES,))` | La coma define una tupla de 1 elemento `(784,)` para que Keras conozca el tamaño de entrada al construir los pesos. |
| `super().__init__()` en `RedDNN` | Inicializa la maquinaria interna de `nn.Module`; sin ella PyTorch falla al registrar `self.oculta1`. |
| `return self.salida(x)` sin `Softmax` | Devuelve **logits** crudos porque `nn.CrossEntropyLoss()` aplica `LogSoftmax + NLLLoss` internamente. |
| `torch.softmax(self.forward(x), dim=1)` | `dim=1` normaliza a lo largo de las 10 clases por imagen (no `dim=0`, que normalizaría entre imágenes). |
| `torch.from_numpy(y_train).long()` | `nn.CrossEntropyLoss` exige etiquetas enteras `int64` (`LongTensor`), no `int32` ni one-hot. |
| `optimizador.zero_grad()` | PyTorch **acumula** gradientes (`+=`); hay que ponerlos a cero en cada lote antes de `backward()`. |
| `perdida.item() * len(etiquetas)` | `.item()` libera el grafo de autograd (evita fuga de RAM); multiplicar por `len(etiquetas)` pondera bien el último lote (80 fotos, no 128). |
| `modelo.eval()` + `with torch.no_grad():` | No son redundantes: `eval()` apaga el Dropout; `no_grad()` desactiva el motor de derivadas (autograd). |
| `torch.save(modelo_pytorch.state_dict(), ...)` (Celda 30) | Guarda solo el diccionario de pesos (más seguro y portable que `pickle` del objeto completo); Keras guarda todo en `.keras`. |

> Para el bucle de 20 épocas de PyTorch (Celda 28), conteo de parámetros y guardado de CSVs (Celda 30), consulta [[practica3/GUIA_CODIGO|la guía línea por línea (Celdas #11–#17)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
| Modificación / prueba en vivo | Qué línea cambiar | Efecto real y trampa a evitar |
|---|---|---|
| **Cambiar neuronas o añadir capa oculta** | Keras Celda 23: editar `Dense(256)`/`Dense(128)` o añadir otro `Dense`+`Dropout`. PyTorch Celda 26: actualizar `nn.Linear(in, out)` manteniendo encadenadas salida→entrada (`256→128→10`) y añadir la capa en `forward`. | **Trampa en PyTorch:** si cambias `oculta2` a `nn.Linear(256, 100)` y olvidas cambiar `salida` a `nn.Linear(100, 10)`, falla en runtime con `mat1 and mat2 shapes cannot be multiplied`. |
| **Cambiar tasa de Dropout o tasa de aprendizaje (`lr`)** | Celda 21: `TASA_DROPOUT` o `TASA_APRENDIZAJE` (impacta a ambos frameworks a la vez). | `Dropout = 0.0` → [[sobreajuste]] temprano (`val_loss` sube tras época 7). `Dropout = 0.8` → red casi ciega, [[subajuste]]. `lr = 0.1` → oscila/diverge (`NaN`); `lr = 1e-6` → casi no aprende en 20 épocas. |
| **Cambiar activación (`ReLU` → `None` / `sigmoid` / `tanh`)** | Keras Celda 23: `activation=...`. PyTorch Celda 26: `self.relu = nn.Tanh()` o `nn.Sigmoid()`. | `None` (lineal) colapsa las 3 capas a una sola regresión lineal ([[subajuste]] severo). `sigmoid`/`tanh` saturan → [[gradiente-desvaneciente]] y convergencia más lenta. |
| **Cambiar `categorical_crossentropy` por `sparse_categorical_crossentropy` en Keras** | Celda 23: `loss="sparse_categorical_crossentropy"` **Y** Celda 24: pasar `y_train` / `y_val` (enteros) en vez de `y_train_one_hot` / `y_val_one_hot`. | **Trampa:** cambiar solo `loss` dejando `y_train_one_hot` lanza `ValueError` de formas incompatibles. Cambiando ambos da el mismo resultado matemático ahorrando memoria. |
| **Añadir `Softmax` en `forward` de PyTorch con `CrossEntropyLoss`** | Celda 26: `return torch.softmax(self.salida(x), dim=1)`. | **Bug silencioso clásico (doble softmax):** no da error de Python, pero aplasta probabilidades y gradientes y hunde la exactitud. |
| **Quitar `optimizador.zero_grad()` en PyTorch** | Celda 27: comentar línea `optimizador.zero_grad()`. | Los gradientes se suman lote tras lote → actualizaciones erráticas e inestables. (Si borras `backward()` o `step()`, la red no aprende nada y queda en `~10 %`.) |
| **Olvidar `modelo.eval()` o `torch.no_grad()` en validación/prueba** | Celda 27 o 35. | Sin `eval()`: el Dropout sigue encendido al evaluar → `val_accuracy` más baja y distinta en cada ejecución. Sin `no_grad()`: mismos números, pero construye grafo de gradientes innecesario (más RAM y más lento). Si olvidas `modelo.train()` en `entrenar_una_epoca`, desde la época 2 entrenaría sin Dropout. |
| **Quitar `/ 255.0` o `.astype("float32")` en Celda 19** | Celda 19. | Sin `/ 255.0`: entradas 255× mayores → gradientes inestables y peor convergencia. Sin `.astype("float32")`: NumPy promueve a `float64` y **PyTorch falla** con `RuntimeError: ... got Double and Float`. |

---

## 4. Validación y análisis de resultados (20 %)

### Qué responder y por qué
- **Estrategia de validación (*hold-out* 50k/10k/10k vs [[validacion-cruzada]]):** en la Práctica 2 (640 filas) hacía falta validación cruzada; aquí con **10 000 imágenes de validación** una sola partición estratificada ya es muy estable (`≈ ±0.3` puntos) y evita multiplicar 5× el tiempo de entrenamiento.
- **Lectura de las [[curvas-de-aprendizaje]] (Celda 32):**
  - La pérdida de entrenamiento baja de forma continua (`0.649 → 0.259` en Keras; `0.677 → 0.255` en PyTorch) → **no hay [[subajuste]]**.
  - La pérdida de validación cae rápido hasta la época ~8 y se estabiliza en `0.29–0.30` sin repuntar claramente (mínimo en **época 16** en Keras `0.2909` y **época 19** en PyTorch `0.2821`).
  - **¿Por qué en las primeras épocas `accuracy` de train < `val_accuracy`?** No es un bug: entrenamiento se mide **con Dropout 0.3 encendido** y promediado a lo largo de la época; validación se mide **al final de la época con Dropout apagado**. Al reevaluar train sin Dropout con `modelo.evaluate()` (Celda 41), Keras obtiene `0.9165` vs `0.8963` en validación (**brecha real de `2.02` puntos** → [[sobreajuste]] leve y controlado).
- **Evaluación definitiva en prueba — 10 000 imágenes intactas (Celdas 35–38):**

| Framework | Parámetros | Tiempo CPU | Mín. `val_loss` (ép.) | Val acc. | **Test acc.** | **F1 macro test** |
|---|---:|---:|---:|---:|---:|---:|
| TensorFlow / Keras | 235 146 | 42.0 s | 0.2909 (16) | 0.8963 | **0.8828** | **0.8824** |
| PyTorch | 235 146 | 37.6 s | 0.2821 (19) | 0.8998 | **0.8854** | **0.8848** |

  - **Validación (~0.896–0.900) vs prueba (~0.883–0.885):** caída de `~1.3` puntos porque validación guió las decisiones (épocas/arquitectura); la cifra honesta de generalización es **prueba**.
  - **Macro vs weighted:** al haber 1 000 fotos exactas por clase, coinciden (`0.882–0.885`).
  - **[[metricas-de-clasificacion]] por clase y [[matriz-de-confusion]] (1 172 fallos de Keras):**
    - Clases fáciles (`F1 ≥ 0.95`): **Pantalón (`0.98`)**, **Bolso (`0.97`)**, **Sandalia (`0.97`)**, **Botín (`0.95–0.96`)**, **Zapatilla (`0.95`)**.
    - Clases difíciles: **Camisa (`0.703` en ambos)**, **Suéter (`0.79–0.80`)**, **Abrigo (`0.80`)**, **Camiseta (`0.83`)**.
    - **Top 6 confusiones (Keras, Celda 37):** `Suéter → Abrigo (133)`, `Camiseta → Camisa (123)`, `Camisa → Abrigo (91)`, `Camisa → Camiseta (89)`, `Suéter → Camisa (77)`, `Camisa → Suéter (72)` — **todas** entre las 4 prendas de torso que anticipó la EDA.
- **Experimento de 5 arquitecturas — capacidad y Dropout (Celdas 41–42):**

| Arquitectura (Keras, 20 épocas) | Parámetros | Acc. train* | Acc. val | Brecha | `val_loss` mín. (ép.) | `val_loss` final |
|---|---:|---:|---:|---:|---:|---:|
| Poco profunda (64), sin Dropout | 50 890 | 0.9133 | 0.8924 | 0.0209 | 0.3143 (18) | 0.3168 |
| 256-128, sin Dropout | 235 146 | 0.9268 | 0.8927 | 0.0341 | 0.3075 (7) | **0.3522** |
| **256-128, Dropout 0.3 (propuesta)** | 235 146 | 0.9165 | 0.8963 | **0.0202** | 0.2909 (16) | **0.2957** |
| 512-256-128, sin Dropout | 567 434 | 0.9293 | 0.8955 | 0.0338 | 0.3094 (5) | **0.3950** |
| 512-256-128, Dropout 0.3 | 567 434 | 0.9181 | **0.8974** | 0.0207 | **0.2903** (16) | **0.2935** |

  *\*Evaluada con `modelo.evaluate(X_train, ...)` (Dropout apagado) para que la brecha sea justa.*
  - **4 conclusiones clave:** (1) `64` sin Dropout tiene peor validación (`0.8924`, tendencia al [[subajuste]]); (2) sin Dropout, las redes medianas y grandes sobreajustan desde la **época 5–7** (`val_loss` rebota a `0.352` y `0.395`) **aunque su `val_accuracy` apenas baje**, porque la red se vuelve sobreconfiada cuando falla y $-\log(p)$ lo castiga brutalmente; (3) Dropout 0.3 corta la brecha de `3.4` a `2.0` puntos y mantiene `val_loss` en `0.294–0.296`; (4) multiplicar parámetros ×2.4 (`235k → 567k`) solo suma `+0.0011` (`0.8963 → 0.8974`) → techo de la DNN sobre píxeles aplanados (`~90 %`).
- **Comparación TensorFlow vs PyTorch (Celda 45):** mismos parámetros (`235 146`), desempeño equivalente (`0.8828` vs `0.8854`), tiempo similar (`42.0 s` vs `37.6 s`) y **93.92 % de coincidencia** (el `~6 %` restante viene de pesos iniciales, barajado y máscaras de Dropout independientes en cada framework).

### Dónde mostrarlo
- **Notebook:** **Celda 32** (curvas), **Celda 35** (prueba + reporte), **Celdas 36–38** (matrices, Top 6, 16 errores), **Celdas 41–42** (5 arquitecturas) y **Celda 45** (Keras vs PyTorch).
- **Informe:** Secciones 3 (*Resultados*: Tablas 1–2, Figs. 1–2) y 4 (*Análisis*: Tabla 3, Figs. 3–4).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Inferencia en prueba y verificación de Softmax (Celda 35 / Código #19):**
```python
probabilidades_keras = modelo_keras.predict(X_prueba, verbose=0)
prediccion_keras = probabilidades_keras.argmax(axis=1)

modelo_pytorch.eval()
with torch.no_grad():
    probabilidades_pytorch = modelo_pytorch.predecir_probabilidades(torch.from_numpy(X_prueba)).numpy()
prediccion_pytorch = probabilidades_pytorch.argmax(axis=1)

print("Suma de probabilidades de la primera imagen -> Keras:", round(probabilidades_keras[0].sum(), 4),
      "| PyTorch:", round(probabilidades_pytorch[0].sum(), 4))
```

**Bloque B — Comparación de 5 arquitecturas y cálculo justo de la brecha (Celda 41 / Código #23):**
```python
def crear_modelo_keras(capas_ocultas, tasa_dropout):
    modelo = keras.Sequential()
    modelo.add(keras.Input(shape=(PIXELES,)))
    for neuronas in capas_ocultas:
        modelo.add(layers.Dense(neuronas, activation="relu"))
        if tasa_dropout > 0:
            modelo.add(layers.Dropout(tasa_dropout))
    modelo.add(layers.Dense(NUMERO_CLASES, activation="softmax"))
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE),
                   loss="categorical_crossentropy", metrics=["accuracy"])
    return modelo
...
for nombre in arquitecturas:
    capas_ocultas, tasa_dropout = arquitecturas[nombre]
    if nombre == "256-128, Dropout 0.3 (propuesta)":
        modelo = modelo_keras                      # ya entrenado en la sección 2.3
        historial = historial_keras.history
    else:
        keras.utils.set_random_seed(SEMILLA)
        modelo = crear_modelo_keras(capas_ocultas, tasa_dropout)
        historial = modelo.fit(X_train, y_train_one_hot, validation_data=(X_val, y_val_one_hot),
                               epochs=EPOCAS, batch_size=TAMANO_LOTE, verbose=0).history
    historiales_arquitecturas[nombre] = historial

    perdida_train, exactitud_train = modelo.evaluate(X_train, y_train_one_hot, verbose=0)
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `np.argmin(historial["val_loss"]) + 1` (Celda 32) | Halla la época de mínima pérdida de validación; `+ 1` corrige el índice base `0` de Python. |
| `.argmax(axis=1)` (Celda 35) | Selecciona por fila (`axis=1`) la clase de mayor probabilidad entre las 10 columnas. |
| `probabilidades_*[0].sum()` (Celda 35) | Verifica que ambos modelos entregan probabilidades válidas (`1.0`), confirmando que PyTorch aplicó `torch.softmax`. |
| `if real != predicha:` + `confusiones.sort(reverse=True)` (Celda 37) | Excluye la diagonal (aciertos) y ordena tuplas `(cantidad, real, predicha)` de mayor a menor para el Top 6. |
| `modelo.evaluate(X_train, y_train_one_hot, verbose=0)` (Celda 41) | Recalcula `accuracy train` **con Dropout apagado** para comparar la brecha `train - val` de forma justa entre modelos con y sin Dropout. |
| `keras.utils.set_random_seed(SEMILLA)` dentro del `for` (Celda 41) | Aísla cada experimento para que ninguna arquitectura herede el estado aleatorio de la anterior. |
| `coincidencia = (prediccion_keras == prediccion_pytorch).mean()` (Celda 45) | Promedia un vector booleano (`True=1`, `False=0`) para obtener el porcentaje exacto de acuerdo (`93.92 %`). |

> Para el código de las gráficas de curvas, matrices de confusión, galería de 16 errores y tablas finales, consulta [[practica3/GUIA_CODIGO|la guía línea por línea (Celdas #18–#25)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **¿Qué pasa si quitas `modelo.evaluate(X_train, ...)` en la Celda 41 y usas `historial["accuracy"][-1]` para la brecha?** En los modelos con Dropout, `accuracy train` saldría artificialmente baja (medida con 30 % de neuronas apagadas), subestimando la brecha real frente a los modelos sin Dropout.
- **¿Qué pasa si el profesor añade una 6.ª arquitectura al diccionario `arquitecturas` (Celda 41)?** Al ejecutar la **Celda 42**, hay que añadir también un 6.º color a la lista `colores` (actualmente tiene 5); si no, lanza `IndexError`.
- **¿Qué pasa si inviertes el orden en `ConfusionMatrixDisplay.from_predictions(prediccion_keras, y_prueba, ...)` (Celda 36)?** La matriz queda **transpuesta**, pero los ejes seguirían diciendo *True label* y *Predicted label*, invirtiendo la lectura de cada error.
- **¿Qué pasa si pones `X_prueba[indice]` en vez de `imagenes_prueba[indice]` en `plt.imshow` (Celda 38)?** Falla con `TypeError: Invalid shape (784,)`: `X_prueba` está aplanado; habría que hacer `.reshape(28, 28)`.
- **¿Qué pasa si promedias las probabilidades de Keras y PyTorch (`(probabilidades_keras + probabilidades_pytorch) / 2`)?** Formas un pequeño **ensamble**: como discrepan en el `6.08 %` de las imágenes, promediar ambos suele subir la exactitud en prueba ~`+0.5 %` gratis.

---

## 5. Reporte y conclusiones (10 %)

### Qué responder y por qué
- **Síntesis de los 4 ejes que exige la Fase 4 y el informe (`informe/informe_practica3.pdf`):**
  1. **Preparación de datos y EDA:** Fashion-MNIST llega limpio (0 faltantes, 0 duplicados, 0 fuga, balance 10 % exacto), por lo que el preprocesamiento fue mínimo y sin fuga (aplanar `784` + `/ 255.0` + split estratificado). Aun así, la EDA con imágenes promedio **anticipó exactamente** el punto débil del modelo: las 4 prendas de torso (`Camisa`, `Suéter`, `Abrigo`, `Camiseta`).
  2. **Influencia de la arquitectura y regularización:** la DNN `784–256–128–10` con ReLU y Dropout `0.3` logra **88.3–88.5 %** en prueba (`F1 macro 0.882–0.885`). El [[dropout|Dropout]] redujo la `val_loss` final de `0.352` a `0.296` y la brecha de `3.4` a `2.0` puntos; duplicar con creces la capacidad (`567k` parámetros) apenas sumó `+0.1` puntos porque aplanar destruye la geometría 2D.
  3. **TensorFlow/Keras vs PyTorch:** resultado equivalente (`0.883` vs `0.885`, `93.92 %` de acuerdo). Cambia la ergonomía: Keras es ~3× más corto (`~20` vs `~70` líneas) y reduce errores tontos; PyTorch expone cada tensor, gradiente y modo (`train`/`eval`), ideal para investigación y arquitecturas personalizadas.
  4. **Importancia de la validación:** separar validación (`10 000`) permitió detectar el sobreajuste en `val_loss`, comparar las 5 arquitecturas y fijar 20 épocas sin contaminar la prueba (`10 000`), evidenciando el sesgo optimista de `~1.3` puntos entre validación (`0.896–0.900`) y prueba (`0.883–0.885`).
- **Mejoras concretas propuestas (y cómo se aplicarían):**
  - **[[early-stopping|Early Stopping]]** con `restore_best_weights=True` en Keras (o guardar `best_state_dict` en PyTorch) para retener los pesos de la época 16/19 automáticamente.
  - **Batch Normalization**, [[regularizacion-l2|regularización L2]] (`weight_decay` en Adam) o ajuste fino de Dropout / `lr` (scheduler).
  - **Aumento de datos** (volteos horizontales y pequeños desplazamientos).
  - **Migrar a una [[cnn|Red Neuronal Convolucional (CNN)]]** para conservar la estructura espacial `28 × 28` y superar el umbral del `91–93 %` en Fashion-MNIST.
- **Evidencia reproducible entregada en `salidas/`:**
  - `salidas/modelo_keras.keras` y `salidas/modelo_pytorch.pt`
  - `salidas/historial_keras.csv`, `salidas/historial_pytorch.csv` y `salidas/comparacion_arquitecturas.csv`
  - Figuras del informe en `informe/figuras/` y documento final `informe/informe_practica3.pdf`.

### Dónde mostrarlo
- **Notebook:** **Celda 47** (Fase 4 — Conclusiones), **Celda 30** (guardado en `salidas/`) y **Celda 46** (tabla comparativa Keras vs PyTorch).
- **Informe:** `informe/informe_practica3.pdf`, especialmente **Sección 5 (*Conclusiones y mejoras*)** y Tablas 1–3.

### Código clave y modificaciones rápidas si pide probar una mejora en vivo
- **Añadir `EarlyStopping` en Keras (Celda 24):**
  ```python
  parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
  # pasar callbacks=[parada] dentro de modelo_keras.fit(...)
  ```
- **Añadir [[regularizacion-l2|regularización L2]] en PyTorch (Celda 26):** añadir `weight_decay=1e-4` en `torch.optim.Adam(modelo_pytorch.parameters(), lr=TASA_APRENDIZAJE, weight_decay=1e-4)`.
- **Añadir `BatchNormalization` en Keras (Celda 23):** insertar `layers.BatchNormalization()` entre `Dense` y `Dropout` (o usando `Dense(256)` → `BatchNormalization()` → `Activation("relu")`).

---

## Banco rápido de preguntas trampa y tip de ejecución en vivo

### 8 preguntas trampa (respuestas listas en 2–3 líneas)
1. **¿Por qué tu red de PyTorch no tiene `nn.Softmax` en `forward()` si el enunciado pide salida softmax?**
   Porque `nn.CrossEntropyLoss()` ya integra `LogSoftmax + NLLLoss` por estabilidad numérica. Poner `nn.Softmax` en `forward()` aplicaría doble softmax (bug silencioso que aplasta los gradientes). Al predecir sí aplicamos `torch.softmax(..., dim=1)` en `predecir_probabilidades()` y verificamos que las probabilidades suman `1.0`.
2. **¿Por qué en las primeras épocas la exactitud de validación es MAYOR que la de entrenamiento? ¿Hay fuga?**
   No hay fuga. En entrenamiento el Dropout `0.3` está encendido (30 % de neuronas apagadas) y se promedia la exactitud mientras los pesos aún mejoran dentro de la época; en validación se evalúa al final de la época con Dropout apagado. Al evaluar train sin Dropout (`evaluate`), train (`0.9165`) sí supera a validación (`0.8963`).
3. **¿Cómo sabes que `512-256-128 sin Dropout` sobreajusta si su `val_accuracy` (`0.8955`) es casi igual que tu propuesta (`0.8963`)?**
   Por la **`val_loss`**: toca fondo en la época 5 (`0.3094`) y se dispara hasta `0.3950` en la época 20 (brecha `0.0338` vs `0.0202`). La red se vuelve demasiado segura en las fotos donde falla y la entropía cruzada castiga fuertemente esos errores confiados.
4. **¿`modelo.eval()` y `with torch.no_grad():` hacen lo mismo?**
   No. `modelo.eval()` cambia el comportamiento de capas como Dropout o BatchNorm (apaga el Dropout); `torch.no_grad()` desactiva el grafo de autograd para ahorrar RAM y acelerar el cálculo. Se necesitan ambos al validar o probar.
5. **¿Qué pasa exactamente si borras `optimizador.zero_grad()` en el bucle de PyTorch?**
   PyTorch acumula (suma) los gradientes de cada lote sobre los del lote anterior en lugar de sobrescribirlos, distorsionando la dirección del descenso y desestabilizando el entrenamiento.
6. **¿Por qué dividiste entre `255.0` antes de `train_test_split`? ¿No es eso fuga de información?**
   No, porque `0` y `255` son los límites fijos del formato `uint8`, no estadísticas calculadas sobre los datos (a diferencia de media y desviación en Z-score, que sí exigirían ajustarse solo en entrenamiento).
7. **¿Por qué Keras y PyTorch solo coinciden en el 93.92 % de las fotos si tienen la misma arquitectura, hiperparámetros y `SEMILLA = 42`?**
   Porque cada librería tiene su propio generador aleatorio, inicialización de pesos, orden de lotes y máscaras de Dropout. Convergen a mínimos locales distintos pero de calidad equivalente (`0.8828` vs `0.8854`).
8. **¿Por qué no usaste validación cruzada como en la Práctica 2?**
   En la Práctica 2 había 640 filas (muy ruidoso); aquí hay 10 000 imágenes de validación, lo que ya da una estimación estable (`≈ ±0.3` puntos) sin multiplicar por 5 el coste de entrenar redes profundas.

### Tip de ejecución en vivo (cómo evitar los ~5 minutos de reentrenamiento)
Ejecutar todo el notebook de arriba a abajo tarda **~5 minutos** porque entrena **6 redes** (Keras + PyTorch + 4 variantes en la Celda 41). Si el profesor solo quiere **probar predicciones en vivo, revisar matrices de confusión o inspeccionar curvas sin esperar 5 minutos**, ejecuta únicamente las celdas de datos/definiciones (**Celdas 2, 4, 19, 21** y la definición de `RedDNN` de la **Celda 26**) y carga los artefactos ya guardados en `salidas/`:

```python
# Recarga instantánea (< 2 s) sin reentrenar:
modelo_keras = keras.models.load_model("salidas/modelo_keras.keras")

modelo_pytorch = RedDNN(TASA_DROPOUT)
modelo_pytorch.load_state_dict(torch.load("salidas/modelo_pytorch.pt", weights_only=True))
modelo_pytorch.eval()

# Historiales y tabla de 5 arquitecturas listos para graficar o inspeccionar:
hist_keras_df = pd.read_csv("salidas/historial_keras.csv")
hist_pytorch_df = pd.read_csv("salidas/historial_pytorch.csv")
tabla_arquitecturas = pd.read_csv("salidas/comparacion_arquitecturas.csv")
```

- Con `modelo_keras` y `modelo_pytorch` recargados ya puedes correr directamente las **Celdas 35, 36, 37 y 38** (prueba, reporte por clase, matrices de confusión, Top 6 y galería de 16 errores) en menos de 3 segundos; y con `hist_keras_df` / `hist_pytorch_df` convertidos a diccionario (`to_dict(orient="list")`) puedes graficar curvas sin reentrenar.
- Si el profesor pide **modificar un hiperparámetro y reentrenar en vivo**, una sola red (Celda 23–24 o Celda 26–28) tarda solo **~40 s** en CPU (o ~10 s si bajas temporalmente `EPOCAS = 5` para demostrar el efecto rápido).
