---
titulo: Guía de defensa y revisión — Práctica 4
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica4
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, imagenes-como-datos, orden-de-ejes-nchw-nhwc, normalizacion-min-max, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, media, desviacion-estandar, histograma-y-boxplot, transfer-learning, convolucion, kernel-filtro, mapa-de-caracteristicas, max-pooling, padding-y-stride, funciones-de-activacion, cnn, red-neuronal, mlp, dropout, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, tensorflow-keras, pytorch, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste, validacion-cruzada, early-stopping, aumento-de-datos, pesos-de-clase]
---

# Guía de defensa y revisión — Práctica 4: Red neuronal convolucional (CNN) con TensorFlow y PyTorch (CIFAR-10 y SVHN)

> **Referencias de esta práctica:**
> - [[practica4/GUIA_DUMMIES|Guía conceptual completa]] (explicación intuitiva, decisiones y lectura de resultados)
> - [[practica4/GUIA_CODIGO|Guía línea por línea completa]] (las 37 celdas de código explicadas línea a línea)
> - Notebook ejecutable: `practica4_cnn_cifar10_svhn.ipynb` (74 celdas totales: 37 Markdown + 37 de código)
> - Informe entregado: `informe/informe_practica4.pdf`

---

## Ficha rápida para el formulario y mapa de navegación

### Qué escribir en el formulario impreso
> **`DATASET:`** `CIFAR-10 y SVHN (Street View House Numbers)`

### Datos clave de la práctica
| Campo | Valor exacto |
|---|---|
| **Datasets** | **CIFAR-10** (objetos naturales) y **SVHN** (dígitos de fachadas de Google Street View), cargados con `torchvision.datasets` |
| **Formato común** | Imágenes RGB **`32 × 32 × 3`** (`3 072` valores `uint8` en `0–255`), **10 clases** ([[aprendizaje-supervisado]], [[clasificacion]] multiclase) |
| **Particiones (*hold-out* 90/10 estratificado, `SEMILLA = 42`)** | **CIFAR-10:** `45 000` train / `5 000` val / `10 000` prueba (balanceo exacto `10.0 %`) · **SVHN:** `65 931` train / `7 326` val / `26 032` prueba (desbalance **`2.98 : 1`**, `1` = `18.92 %` vs `9` = `6.36 %`) |
| **Cálculo manual (Fase 2)** | Imagen `6 × 6` * kernel `3 × 3` (bordes verticales) + sesgo `-2.0` (`valid`, paso 1) → `4 × 4` → ReLU → MaxPool `2 × 2` (paso 2) → `[[21, 15], [0, 13]]`. **Diferencia máxima = `0.0`** contra TensorFlow y PyTorch |
| **Arquitectura CNN** | `(32×32×3) → [Conv 3×3 (32/64/128, same, ReLU) → MaxPool 2×2 → Dropout 0.25]×3 → Flatten(2 048) → Dense(128, ReLU) → Dropout(0.5) → Dense(10, Softmax)` (**`356 810` parámetros exactos** en Keras y PyTorch) |
| **Entrenamiento** | [[optimizador-adam\|Adam]] (`lr = 0.001`), entropía cruzada categórica, **`15` épocas**, lotes de **`128`**, CPU (TF `2.21.0` / Keras `3.15.1` / PyTorch `2.15.0+cpu`, 12 hilos) |
| **Resultados CIFAR-10** | **Keras:** Val `0.7418`, **Test `0.7468` / F1 macro `0.7475`** (`185.1 s`) · **PyTorch:** Val `0.7360`, **Test `0.7402` / F1 macro `0.7405`** (`581.9 s`) · Acuerdo `82.12 %` |
| **Resultados SVHN** | **Keras:** Val `0.9139`, **Test `0.9184` / F1 macro `0.9098`** (`327.8 s`) · **PyTorch:** Val `0.9053`, **Test `0.9066` / F1 macro `0.8968`** (`892.2 s`) · Acuerdo `93.47 %` |
| **Comparación de arquitecturas (CIFAR-10, Keras)** | **DNN densa** (`820 874` params): Val `0.4146` ([[subajuste]]) · **CNN sin Dropout** (`356 810`): Val `0.7178`, brecha `0.1557` ([[sobreajuste]]) · **CNN propuesta**: Val **`0.7418`**, brecha `0.0593` |

### Tabla resumen de la rúbrica oficial (Práctica 4)
> *Nota:* En el formulario impreso oficial los pesos suman **105 %**; se conservan exactamente tal como aparecen en la rúbrica.

| # | Criterio de la rúbrica | Peso | Sección de esta guía | Celdas del notebook | Sección del informe (`informe_practica4.pdf`) |
|---|---|---|---|---|---|
| **1** | Selección adecuada del dataset | **15 %** | § 1 | Celdas 1–4 (Código #1–#2) | Sección 1 (*Selección de datasets, EDA y preprocesamiento*) |
| **2** | Exploración y análisis inicial de los datos | **15 %** | § 2 | Celdas 5–21 (Código #3–#10) | Sección 1 (*Selección de datasets, EDA y preprocesamiento*, Tabla 1) |
| **3** | Cálculo manual de convolución y pooling | **20 %** | § 3 | Celdas 22–33 (Código #11–#16) | Sección 2 (*Cálculo manual de convolución 2D y max pooling*, Fig. 1) |
| **4** | Diseño e implementación del modelo CNN (PyTorch y TensorFlow) | **30 %** | § 4 | Celdas 34–51 (Código #17–#26) | Sección 3 (*Arquitectura CNN e implementación*) |
| **5** | Validación y análisis de resultados | **15 %** | § 5 | Celdas 52–73 (Código #27–#37) | Secciones 4 y 5 (*Resultados* y *Análisis*, Tablas 2–3, Figs. 2–4) |
| **6** | Reporte y conclusiones | **10 %** | § 6 | Celda 74 + `informe_practica4.pdf` + `salidas/` | Sección 6 (*Conclusiones y mejoras*) |

### Mapa rápido de navegación ("¿Dónde haces X?")
| Si el profesor pregunta "¿dónde...?" | Celda del notebook (Código #) | Variables / funciones clave | Archivo / salida generada |
|---|---|---|---|
| Configuras entorno, semillas y versiones | **Celda 2** (Código #1) | `SEMILLA = 42`, `keras.utils.set_random_seed`, `torch.manual_seed`, `torch.get_num_threads()` | Crea `salidas/` |
| Justificas la elección de CIFAR-10 y SVHN | **Celda 3** (Markdown) | Tabla comparativa de los 10 datasets del enunciado | — |
| Descargas CIFAR-10 y SVHN y permutas SVHN a NHWC | **Celda 4** (Código #2) | `datasets.CIFAR10`, `datasets.SVHN`, `.transpose(0, 2, 3, 1)`, `np.ascontiguousarray` | `datos/cifar-10-batches-py/`, `datos/*.mat` |
| Inspeccionas shapes, `uint8`, rango y MB en RAM | **Celda 6** (Código #3) | `describir(...)`, `.shape`, `.dtype`, `.nbytes` | Consola (`153.6 MB` / `225.0 MB`) |
| Muestras 3 ejemplos por clase de cada dataset | **Celda 8** (Código #4) | `mostrar_ejemplos(...)`, `plt.imshow` sin `cmap="gray"` | Galerías 3×10 RGB |
| Analizas balanceo y desbalance `2.98 : 1` de SVHN | **Celdas 10–11** (Código #5–#6) | `np.bincount`, `tabla_clases`, barras agrupadas | Tabla + barras dobles |
| Calculas medias, desviaciones e histogramas RGB + imagen promedio | **Celdas 14–15** (Código #7–#8) | `tabla_canales`, `np.bincount(..., minlength=256)`, `.mean(axis=0) / 255.0` | Histogramas RGB + 2×10 promedios |
| Auditas duplicados, etiquetas contradictorias, fuga y contraste | **Celdas 18 y 20** (Código #9–#10) | `revisar_duplicados`, `.tobytes()`, `contraste_*`, `UMBRAL_CONTRASTE = 10` | `0/0/0` CIFAR; `1/1/0` SVHN; 10 menos contraste |
| Defines la imagen `6×6`, el kernel `3×3` y el sesgo `-2.0` | **Celda 23** (Código #11) | `imagen_pequena`, `kernel`, `sesgo = -2.0` | Matrices base |
| Implementas la convolución 2D, ReLU y max pooling a mano | **Celdas 25, 27–28** (Código #12–#14) | `convolucion_manual`, `relu_manual`, `max_pooling_manual`, `dibujar_matriz` | `informe/figuras/convolucion_manual.png` |
| Compruebas la implementación manual contra TF y PyTorch | **Celda 30** (Código #15) | `tf.nn.conv2d`, `tf.nn.max_pool`, `nn.Conv2d`, `nn.MaxPool2d`, `comparacion` | Dif. máx. **`0.0`** en las 6 pruebas |
| Aplicas el kernel manual (vertical y horizontal) a un avión real | **Celda 32** (Código #16) | `indice_ejemplo = 29`, `kernel`, `kernel.T`, `max_pooling_manual` | Mapas `30×30` y `15×15` |
| Normalizas `/ 255.0`, separas validación y creas copias NCHW | **Celda 34** (Código #17) | `preparar_datos(...)`, `datos_cifar`, `datos_svhn`, `transpose(0, 3, 1, 2)` | Diccionarios NHWC + NCHW + one-hot |
| Fijas los hiperparámetros comunes | **Celda 36** (Código #18) | `EPOCAS = 15`, `TAMANO_LOTE = 128`, `TASA_APRENDIZAJE = 0.001`, `DROPOUT_CONV = 0.25`, `DROPOUT_DENSA = 0.5` | — |
| Defines y entrenas la CNN en TensorFlow/Keras (`Sequential`) | **Celdas 38, 40, 42** (Código #19–#21) | `crear_cnn_keras`, `entrenar_keras`, `cnn_keras_cifar`, `cnn_keras_svhn` | `356 810` params; `185.1 s` / `327.8 s` |
| Defines `RedCNN` (`nn.Module`) y el bucle manual en PyTorch | **Celdas 44–45, 47, 49** (Código #22–#25) | `RedCNN`, `entrenar_una_epoca`, `evaluar_pytorch`, `crear_cargador`, `entrenar_pytorch`, `predecir_pytorch` | `356 810` params; `581.9 s` / `892.2 s` |
| Guardas los 4 modelos e historiales en disco | **Celda 51** (Código #26) | `.save(...)`, `torch.save(state_dict, ...)`, `.to_csv(...)` | `salidas/cnn_*.keras`, `salidas/cnn_*.pt`, `salidas/historial_*.csv` |
| Graficas curvas 2×4 y mides brecha justa sin Dropout | **Celdas 53 y 55** (Código #27–#28) | `graficar_curvas`, `evaluate`, `evaluar_pytorch`, `tabla_brecha` | `informe/figuras/curvas_entrenamiento.png` |
| Evalúas en prueba, reporte por clase, confusiones y 16 errores | **Celdas 58–59, 61–63** (Código #29–#33) | `tabla_prueba`, `classification_report`, `ConfusionMatrixDisplay`, `confusiones_frecuentes`, `mostrar_errores` | `salidas/metricas_prueba.csv`, `informe/figuras/matrices_confusion.png` |
| Inspeccionas los 32 filtros aprendidos y 16 mapas de características | **Celda 66** (Código #34) | `layers[0].get_weights()`, `keras.Model(inputs=..., outputs=...)` | 32 kernels RGB + 16 mapas |
| Comparas DNN densa vs CNN sin Dropout vs CNN propuesta | **Celdas 68–69** (Código #35–#36) | `crear_dnn_keras`, `tabla_arquitecturas`, `historiales_arquitecturas` | `salidas/comparacion_arquitecturas.csv`, `informe/figuras/comparacion_arquitecturas.png` |
| Comparas TensorFlow/Keras vs PyTorch (`% predicciones iguales`) | **Celda 72** (Código #37) | `tabla_frameworks`, `(pred_k == pred_p).mean() * 100` | `82.12 %` (CIFAR-10) · `93.47 %` (SVHN) |
| Sintetizas conclusiones y mejoras futuras | **Celda 74** (Markdown) | 6 puntos de cierre | `informe/informe_practica4.pdf` § 6 |

---

## 1. Selección adecuada del dataset (15 %)

### Qué responder y por qué
- **Criterio rector (entrenar una [[cnn|CNN]] desde cero en CPU):** TensorFlow nativo en Windows ($\ge 2.11$) corre en **CPU**, así que la selección tenía que equilibrar dificultad visual real y viabilidad computacional en minutos.
- **Por qué se descartaron los otros 8 datasets de la tabla del enunciado:**
  - **ImageNet (14 M), Open Images (9 M), MS COCO (2.5 M):** cientos de GB; además COCO es detección de objetos / segmentación (cajas y máscaras), no [[clasificacion]] con una etiqueta por imagen.
  - **Caltech 256, Oxford Flowers, Stanford Cars, MIT Indoor:** imágenes grandes de resolución variable con solo `≈ 30–100` imágenes por clase; están diseñados para [[transfer-learning]] porque una CNN entrenada desde cero [[sobreajuste|sobreajusta]] de inmediato.
  - **CIFAR-100:** mismo formato `32 × 32 × 3`, pero solo `500` imágenes por clase (100 clases), insuficiente para que una CNN compacta desde cero rinda bien en 15 épocas.
- **Por qué CIFAR-10 y SVHN juntos son la mejor pareja:**
  - Comparten **exactamente el mismo formato** (`32 × 32 × 3`, 10 clases, [[imagenes-como-datos]]), por lo que **la misma arquitectura CNN** se evalúa en ambos sin cambiar una sola capa.
  - Representan **dos problemas complementarios**: **CIFAR-10** son objetos naturales en 10 categorías, **perfectamente balanceado** y con poses/fondos variados; **SVHN** son dígitos de números de casas reales (Google Street View) con **[[desbalance-de-clases]] (`2.98 : 1`)** y ruido realista (dígitos vecinos, desenfoque, polaridad variable).
- **Por qué se unifican a NHWC al cargar y no se apaga `oneDNN`:**
  - Aunque ambos vienen de `torchvision.datasets`, `CIFAR10.data` entrega **NHWC** `(N, 32, 32, 3)` mientras `SVHN.data` entrega **NCHW** `(N, 3, 32, 32)` (ver [[orden-de-ejes-nchw-nhwc]]). Transponer SVHN a NHWC al cargar permite compartir **todo** el código de EDA, visualización y Keras.
  - A diferencia de la Práctica 3, **no** fijamos `TF_ENABLE_ONEDNN_OPTS = "0"`: las primitivas oneDNN aceleran muchísimo las convoluciones en CPU, a cambio de variaciones mínimas en el 4.º decimal.

### Dónde mostrarlo
- **Notebook:** **Celda 2** (Código #1: entorno, semillas y 12 hilos), **Celda 3** (Markdown: tabla de justificación de los 10 datasets) y **Celda 4** (Código #2: descarga y transposición NHWC).
- **Informe:** `informe/informe_practica4.pdf`, Sección 1 (*Selección de datasets, EDA y preprocesamiento*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Entorno y reproducibilidad (Celda 2 / Código #1, extracto sustantivo):**
```python
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"     # oculta mensajes informativos de TensorFlow
...
SEMILLA = 42

keras.utils.set_random_seed(SEMILLA)   # semillas de Python, NumPy y TensorFlow
torch.manual_seed(SEMILLA)

print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__, "| PyTorch:", torch.__version__)
print("Hilos de CPU para PyTorch:", torch.get_num_threads())
```

**Bloque B — Carga de CIFAR-10 y SVHN + adaptación de ejes NCHW → NHWC (Celda 4 / Código #2, completo):**
```python
cifar_entrenamiento = datasets.CIFAR10(root="datos", train=True, download=True)
cifar_prueba = datasets.CIFAR10(root="datos", train=False, download=True)

imagenes_cifar = cifar_entrenamiento.data                       # ya viene (N, 32, 32, 3)
etiquetas_cifar = np.array(cifar_entrenamiento.targets)
imagenes_cifar_prueba = cifar_prueba.data
etiquetas_cifar_prueba = np.array(cifar_prueba.targets)

clases_cifar = ["Avión", "Automóvil", "Pájaro", "Gato", "Ciervo",
                "Perro", "Rana", "Caballo", "Barco", "Camión"]

svhn_entrenamiento = datasets.SVHN(root="datos", split="train", download=True)
svhn_prueba = datasets.SVHN(root="datos", split="test", download=True)

# SVHN viene (N, 3, 32, 32): se pasa a (N, 32, 32, 3) como CIFAR
imagenes_svhn = np.ascontiguousarray(svhn_entrenamiento.data.transpose(0, 2, 3, 1))
etiquetas_svhn = np.array(svhn_entrenamiento.labels)
imagenes_svhn_prueba = np.ascontiguousarray(svhn_prueba.data.transpose(0, 2, 3, 1))
etiquetas_svhn_prueba = np.array(svhn_prueba.labels)

clases_svhn = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"` | Silencia logs `INFO`/`WARNING` de C++ en TensorFlow; **debe ir antes** de `import tensorflow`. |
| `keras.utils.set_random_seed(SEMILLA)` + `torch.manual_seed(SEMILLA)` | Fija Python/NumPy/TF por un lado y PyTorch por otro (dos generadores independientes). |
| `datasets.CIFAR10(..., train=True)` vs `datasets.SVHN(..., split="train")` | Inconsistencia de API en `torchvision`: CIFAR usa `train=True/False` y `.targets` (lista Python); SVHN usa `split="train"/"test"` y `.labels` (y `torchvision` corrige automáticamente el dígito `0`, que en el `.mat` original viene como `10`). |
| `.transpose(0, 2, 3, 1)` | Permuta los ejes de SVHN de **NCHW** `(N, 3, 32, 32)` a **NHWC** `(N, 32, 32, 3)`: mueve el eje `1` (canales) al final, unificándolo con CIFAR-10, Matplotlib y Keras. |
| `np.ascontiguousarray(...)` | `.transpose()` solo cambia los *strides* sin mover bytes en RAM; `ascontiguousarray` crea una copia contigua en memoria, más rápida y segura para `.tobytes()` y PyTorch. |

> Para los imports auxiliares y constantes de color de la Celda 2, consulta [[practica4/GUIA_CODIGO|la guía línea por línea (Celdas #1–#2)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
| Modificación / pregunta en vivo | Qué línea tocar | Efecto real y trampa a evitar |
|---|---|---|
| **Olvidar `.transpose(0, 2, 3, 1)` en `imagenes_svhn`** | Celda 4, línea 16 | Queda `(73257, 3, 32, 32)`: `plt.imshow` falla con `TypeError: Invalid shape (3, 32, 32)` y Keras falla al esperar `(32, 32, 3)`. |
| **Usar `.reshape(-1, 32, 32, 3)` en vez de `.transpose(0, 2, 3, 1)`** | Celda 4, línea 16 | **Trampa silenciosa grave:** NO da error de Python, pero mezcla los planos R, G y B en bloques de 3 consecutivos destruyendo completamente la imagen (ruido en bandas) y arruinando el entrenamiento. |
| **Quitar `np.ascontiguousarray(...)`** | Celda 4, líneas 16 y 18 | Misma `shape`, pero vista no contigua en RAM: operaciones vectorizadas más lentas y posibles errores con vistas/buffers C. |
| **Cambiar `split="train"` por `split="extra"` en SVHN** | Celda 4, línea 12 | Descargaría ~531 000 imágenes extra (~1.3 GB), multiplicando por ~7× el tiempo de CPU y RAM. |
| **Añadir `os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"`** | Celda 2 (antes de `import tensorflow`) | Más determinismo bit a bit, pero ralentiza notablemente las convoluciones de Keras en CPU. |

---

## 2. Exploración y análisis inicial de los datos (15 %)

### Qué responder y por qué
- **Dimensiones, tipos y memoria (Celda 6):**
  - **CIFAR-10:** train `(50000, 32, 32, 3)` (`153.6 MB` en `uint8`), test `(10000, 32, 32, 3)`, etiquetas `int64` `0..9`, píxeles `0–255` → `3 072` valores por imagen.
  - **SVHN:** train `(73257, 32, 32, 3)` (`225.0 MB` en `uint8`), test `(26032, 32, 32, 3)`, etiquetas `int64` `0..9`, píxeles `0–255`.
  - No existen valores faltantes (`NaN`) porque son arreglos `uint8`. Al pasar a `float32` (4 bytes) la RAM se cuadriplica, por eso conviene vigilar `nbytes` desde el principio.
- **Inspección visual — 3 ejemplos por clase (Celda 8):**
  - **CIFAR-10:** objetos naturales en cualquier posición, escala y fondo; a `32 × 32` muchos animales (gato/perro/pájaro) son difíciles incluso para humanos.
  - **SVHN:** la etiqueta corresponde **solo al dígito central**, pero en los bordes aparecen **dígitos vecinos** del mismo número de casa y hay cambios de polaridad (dígito claro sobre oscuro o viceversa).
- **Distribución de clases y [[desbalance-de-clases]] (Celdas 10–11):**
  - **CIFAR-10:** exactamente `5 000` por clase en train (`10.0 %`) y `1 000` en test → **balanceado**.
  - **SVHN:** **desbalance `2.98 : 1`**: el dígito **`1`** domina (`13 861`, **`18.92 %`** en train; `5 099` = `19.6 %` en test), seguido del **`2`** (`10 585`, `14.45 %`), mientras el **`9`** (`4 659`, **`6.36 %`**), el **`0`** (`4 948`, `6.75 %`) y el **`8`** (`5 045`, `6.89 %`) son minoritarios (efecto de la ley de Benford en números de casas).
  - **Consecuencia directa:** en SVHN no basta la *accuracy* (un predictor constante `"1"` ya acierta `19.6 %` en prueba); se debe evaluar **F1 macro**, usar `stratify` en el split de validación y considerar [[pesos-de-clase]] como mejora (aquí el desbalance 3:1 es moderado y la clase más chica aún tiene `4 659` muestras).
- **Color, intensidad e imagen promedio por clase (Celdas 14–15):**
  - **CIFAR-10:** medias R/G/B `125.3 / 123.0 / 113.9`, [[desviacion-estandar|desviaciones]] altas `63.0 / 62.1 / 66.7` y pico en `255` (fondos claros/cielo). La **imagen promedio** revela **sesgo de fondo**: *Avión* y *Barco* son azulados (cielo/agua), *Ciervo*, *Rana* y *Pájaro* verdosos (vegetación) → anticipa que la red puede confundir un barco sobre agua verdosa con una rana.
  - **SVHN:** medias R/G/B `111.6 / 113.2 / 120.6`, desviaciones menores `50.5 / 51.3 / 50.2` (fotos más grises y apagadas, canales casi iguales). La imagen promedio es gris uniforme: el color **no** delata la clase (importa la **forma**) y al promediar dígitos claros/oscuros se cancelan.
- **Calidad de datos: duplicados, ruido de etiqueta, [[fuga-de-informacion]] y contraste (Celdas 18 y 20):**
  - **CIFAR-10:** `0` duplicados en train, `0` etiquetas contradictorias, **`0` fuga** entre train y test.
  - **SVHN:** **`1` copia exacta duplicada en train con `1` etiqueta contradictoria** (`73 256` únicas de `73 257`, insignificante pero demuestra ruido real de etiquetado), y **`0` fuga** entre train y test.
  - **Contraste (`std` de los 3 072 píxeles por imagen):** solo `1` imagen en CIFAR-10 y `2` en SVHN tienen contraste `< 10` (`0.0 %`), así que no se eliminaron muestras; pero el [[histograma-y-boxplot|histograma]] muestra que SVHN tiene contraste general mucho menor (centro `≈ 25` vs `≈ 52` en CIFAR-10) y sus 10 imágenes de menor contraste son casi ilegibles.

### Dónde mostrarlo
- **Notebook:** **Celdas 6, 8, 10, 11, 14, 15, 18 y 20** (Código #3–#10) + lecturas en Celdas 7, 9, 12, 16 y 21.
- **Informe:** Sección 1 (*Selección de datasets, EDA y preprocesamiento*, Tabla 1).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Distribución de clases y razón de desbalance de SVHN (Celda 10 / Código #5):**
```python
conteo_cifar = np.bincount(etiquetas_cifar)
conteo_cifar_prueba = np.bincount(etiquetas_cifar_prueba)
conteo_svhn = np.bincount(etiquetas_svhn)
conteo_svhn_prueba = np.bincount(etiquetas_svhn_prueba)
...
print("SVHN: clase más frecuente / menos frecuente =", round(conteo_svhn.max() / conteo_svhn.min(), 2))
```

**Bloque B — Estadísticas/histogramas RGB e imagen promedio por clase (Celdas 14–15 / Código #7–#8):**
```python
# Celda 14 (Código #7) — estadísticas e histograma por canal RGB
for nombre, imagenes in [("CIFAR-10", imagenes_cifar), ("SVHN", imagenes_svhn)]:
    for canal in range(3):
        valores = imagenes[:, :, :, canal]
        ...
        frecuencia = np.bincount(imagenes[:, :, :, canal].ravel(), minlength=256)
        ejes[posicion].plot(range(256), frecuencia, color=colores_canales[canal], label=nombres_canales[canal])

# Celda 15 (Código #8) — imagen promedio por clase
for clase in range(10):
    promedio_cifar = imagenes_cifar[etiquetas_cifar == clase].mean(axis=0) / 255.0
    promedio_svhn = imagenes_svhn[etiquetas_svhn == clase].mean(axis=0) / 255.0
    ejes[0, clase].imshow(promedio_cifar)
    ejes[1, clase].imshow(promedio_svhn)
```

**Bloque C — Auditoría de duplicados, contradicciones, fuga y contraste (Celdas 18 y 20 / Código #9–#10):**
```python
# Celda 18 (Código #9)
def revisar_duplicados(nombre, imagenes, etiquetas, imagenes_prueba):
    etiquetas_por_huella = {}
    duplicadas = 0
    for indice in range(len(imagenes)):
        huella = imagenes[indice].tobytes()            # la imagen como bytes: sirve de llave
        if huella in etiquetas_por_huella:
            duplicadas = duplicadas + 1
        else:
            etiquetas_por_huella[huella] = set()
        etiquetas_por_huella[huella].add(int(etiquetas[indice]))

    contradictorias = 0
    for huella in etiquetas_por_huella:
        if len(etiquetas_por_huella[huella]) > 1:
            contradictorias = contradictorias + 1

    repetidas_en_prueba = 0
    for imagen in imagenes_prueba:
        if imagen.tobytes() in etiquetas_por_huella:
            repetidas_en_prueba = repetidas_en_prueba + 1

# Celda 20 (Código #10)
contraste_cifar = imagenes_cifar.reshape(len(imagenes_cifar), -1).std(axis=1)
contraste_svhn = imagenes_svhn.reshape(len(imagenes_svhn), -1).std(axis=1)
orden_svhn = np.argsort(contraste_svhn)
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `imagenes[:, :, :, canal]` | Selecciona todas las imágenes, filas y columnas de un solo canal (`0=R, 1=G, 2=B`) aprovechando el formato NHWC. |
| `np.bincount(imagenes[:, :, :, canal].ravel(), minlength=256)` | `.ravel()` aplana a 1D; `bincount` cuenta cada nivel `0..255` de forma exacta y mucho más rápida que `plt.hist`. `minlength=256` garantiza siempre 256 puntos para el eje X. |
| `imagenes_cifar[etiquetas_cifar == clase].mean(axis=0) / 255.0` | Promedia sobre el eje `0` (muestras) dejando una imagen `(32, 32, 3)` `float64`; dividir entre `255.0` es obligatorio porque `imshow` exige floats en `[0, 1]`. |
| `huella = imagenes[indice].tobytes()` + `etiquetas_por_huella[huella] = set()` | Convierte cada imagen en bytes inmutables (hasheables) y guarda el conjunto de etiquetas vistas para esa imagen en una sola pasada $O(N)$: si `len(...) > 1`, hay contradicción; si una imagen de prueba está en las llaves, hay fuga. |
| `imagenes_svhn.reshape(len(imagenes_svhn), -1).std(axis=1)` | Calcula la desviación estándar de los `3 072` valores de cada imagen (`axis=1` = por fila/imagen). Valores cercanos a `0` delatan imágenes planas o borrosas; `np.argsort` ordena de menor a mayor contraste. |

> Para `describir`, `mostrar_ejemplos`, barras agrupadas y gráficas completas de contraste, consulta [[practica4/GUIA_CODIGO|la guía línea por línea (Celdas #3–#10)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
| Modificación / pregunta en vivo | Qué línea tocar | Efecto real y trampa a evitar |
|---|---|---|
| **Olvidar `/ 255.0` en `promedio_cifar` / `promedio_svhn`** | Celda 15, líneas 3–4 | `.mean()` devuelve floats `0..255`, pero `plt.imshow` recorta todo float `> 1.0` a `1.0` → aparecen **10 cuadros totalmente blancos**. |
| **Quitar `axis=0` en `.mean(axis=0)`** | Celda 15, línea 3 | Colapsa toda la clase a un único escalar y `imshow` lanza `TypeError`. |
| **Quitar `.tobytes()` en `revisar_duplicados`** | Celda 18, líneas 5 y 19 | `TypeError: unhashable type: 'numpy.ndarray'` (los arreglos NumPy no pueden ser llaves de `dict`). |
| **Quitar `minlength=256` en `np.bincount(...)`** | Celda 14, línea 20 | Si algún canal no tuviera píxeles en `255`, `len(frecuencia) < 256` y `plot(range(256), frecuencia)` fallaría con `ValueError`. |
| **Evaluar SVHN solo con `accuracy`** | — | Ocultaría el bajo rendimiento de los dígitos minoritarios (`9`: F1 `0.862`, `8`: `0.875`, `6`: `0.887`) bajo el peso del `1` y el `2` (F1 `0.941` y `0.947`). |

---

## 3. Cálculo manual de convolución y pooling (20 %)

### Qué responder y por qué
- **Qué hace una [[convolucion]] 2D paso a paso ([[kernel-filtro]], [[mapa-de-caracteristicas]], [[padding-y-stride]]):**
  En cada posición `(fila, columna)` donde cabe el kernel sobre la imagen:
  1. Recorta la ventana $K \times K$ debajo del filtro.
  2. Multiplica **elemento a elemento** ventana × kernel.
  3. **Suma** todos los productos.
  4. Suma el **sesgo** (`sesgo = -2.0`), que actúa como umbral de activación.
  5. Aplica la activación **ReLU** ($\max(0, z)$), eliminando respuestas negativas.
- **Fórmula general del tamaño espacial de salida:**
  $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - K}{S} \right\rfloor + 1$$
  - En nuestro ejemplo: $H_{\text{in}} = 6$, $K = 3$, $P = 0$ (`padding="VALID"`), $S = 1$ → $6 - 3 + 1 = \mathbf{4}$ (`4 × 4`).
- **¿Por qué usamos una imagen `6 × 6` y no `5 × 5`?**
  Con `5 × 5` y kernel `3 × 3` sin relleno la convolución produce `3 × 3`, y al aplicar [[max-pooling]] `2 × 2` con paso `2` (`(3 - 2) // 2 + 1 = 1`) se pierde una fila y una columna enteras dejando `1 × 1`. Con `6 × 6` la cadena es limpia: **`6 × 6` → Conv `4 × 4` → MaxPool `2 × 2`**.
- **Verificación a mano de la esquina `(0, 0)` (memoriza esta cuenta):**
  - Ventana `(0, 0)`: `[[9, 8, 1], [8, 9, 2], [7, 8, 9]]` · Kernel (bordes verticales): `[[1, 0, -1], [1, 0, -1], [1, 0, -1]]`.
  - Producto: `[[9, 0, -1], [8, 0, -2], [7, 0, -9]]`.
  - Suma: $(9 + 8 + 7) - (1 + 2 + 9) = 24 - 12 = \mathbf{12}$ → `+ sesgo (-2)` = **`10`** → `ReLU(10)` = **`10`**.
- **Qué detecta el kernel y qué hace el [[max-pooling]]:**
  - El kernel resta la columna derecha a la izquierda, así que se activa en positivo sobre el **borde derecho** de la banda diagonal clara (`21 → 15 → 13 → 10`); el borde izquierdo da negativo y ReLU lo pone a `0`.
  - El MaxPool `2 × 2` con paso `2` divide el mapa `4 × 4` en 4 bloques sin solaparse:
    - `(0,0): [10, 21, 0, 6] → 21` · `(0,1): [7, 0, 15, 5] → 15`
    - `(1,0): [0, 0, 0, 0] → 0` · `(1,1): [6, 13, 0, 10] → 13`
    - Resultado **`[[21, 15], [0, 13]]`**: reduce 4× los valores, **no tiene parámetros**, amplía el campo receptivo y da tolerancia a pequeños desplazamientos.
- **Verificación exacta contra TensorFlow y PyTorch (Celda 30):**
  - **Diferencia máxima absoluta = `0.0`** en las 3 etapas (Convolución + sesgo, ReLU y Max pooling) frente a ambos frameworks.
  - **Detalle teórico de examen:** tanto `tf.nn.conv2d` como `nn.Conv2d` (y `F.conv2d`) calculan técnicamente una **correlación cruzada** (sin girar el kernel 180°). En redes neuronales da exactamente igual porque los pesos del kernel se aprenden.
  - **Conexión con imágenes reales (Celda 32):** sobre el avión de CIFAR-10 (`indice_ejemplo = 29`, pasado a gris `32 × 32`), `kernel` resalta bordes verticales, `kernel.T` bordes horizontales (`30 × 30` en `valid`) y el pooling los deja en `15 × 15`.

### Dónde mostrarlo
- **Notebook:** **Celdas 23, 25, 27, 28, 30 y 32** (Código #11–#16) + explicación en Celdas 22, 26, 29, 31 y 33.
- **Informe:** Sección 2 (*Cálculo manual de convolución 2D y max pooling*, Figura 1 `convolucion_manual.png`).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Imagen `6×6`, kernel `3×3`, convolución manual, ReLU y max pooling manual (Celdas 23, 25 y 27 / Código #11–#13):**
```python
# Celda 23 (Código #11)
imagen_pequena = np.array([
    [9, 8, 1, 0, 2, 1],
    [8, 9, 2, 1, 0, 2],
    [7, 8, 9, 1, 1, 0],
    [1, 2, 8, 9, 1, 2],
    [0, 1, 2, 8, 9, 1],
    [2, 0, 1, 7, 8, 9],
], dtype="float32")

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1],
], dtype="float32")
sesgo = -2.0

# Celda 25 (Código #12)
def convolucion_manual(imagen, kernel, sesgo, mostrar_pasos=False):
    alto_kernel = kernel.shape[0]
    ancho_kernel = kernel.shape[1]
    alto_salida = imagen.shape[0] - alto_kernel + 1
    ancho_salida = imagen.shape[1] - ancho_kernel + 1
    salida = np.zeros((alto_salida, ancho_salida), dtype="float32")

    for fila in range(alto_salida):
        for columna in range(ancho_salida):
            ventana = imagen[fila:fila + alto_kernel, columna:columna + ancho_kernel]
            producto = np.zeros((alto_kernel, ancho_kernel), dtype="float32")
            for i in range(alto_kernel):
                for j in range(ancho_kernel):
                    producto[i, j] = ventana[i, j] * kernel[i, j]
            suma = 0.0
            for i in range(alto_kernel):
                for j in range(ancho_kernel):
                    suma = suma + producto[i, j]
            salida[fila, columna] = suma + sesgo
    return salida

# Celda 27 (Código #13)
def max_pooling_manual(mapa, tamano=2, paso=2, mostrar_pasos=False):
    alto_salida = (mapa.shape[0] - tamano) // paso + 1
    ancho_salida = (mapa.shape[1] - tamano) // paso + 1
    salida = np.zeros((alto_salida, ancho_salida), dtype="float32")

    for fila in range(alto_salida):
        for columna in range(ancho_salida):
            bloque = mapa[fila * paso:fila * paso + tamano, columna * paso:columna * paso + tamano]
            maximo = bloque[0, 0]
            for i in range(tamano):
                for j in range(tamano):
                    if bloque[i, j] > maximo:
                        maximo = bloque[i, j]
            salida[fila, columna] = maximo
    return salida
```

**Bloque B — Verificación exacta contra TensorFlow y PyTorch (Celda 30 / Código #15):**
```python
# TensorFlow
entrada_tf = imagen_pequena.reshape(1, 6, 6, 1)
kernel_tf = kernel.reshape(3, 3, 1, 1)
conv_tf = tf.nn.conv2d(entrada_tf, kernel_tf, strides=1, padding="VALID") + sesgo
relu_tf = tf.nn.relu(conv_tf)
pool_tf = tf.nn.max_pool(relu_tf, ksize=2, strides=2, padding="VALID")

# PyTorch
capa_conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)
capa_pool = nn.MaxPool2d(kernel_size=2)
with torch.no_grad():
    capa_conv.weight[:] = torch.from_numpy(kernel).reshape(1, 1, 3, 3)
    capa_conv.bias[:] = sesgo
    entrada_torch = torch.from_numpy(imagen_pequena).reshape(1, 1, 6, 6)
    conv_torch = capa_conv(entrada_torch)
    relu_torch = torch.relu(conv_torch)
    pool_torch = capa_pool(relu_torch)
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `alto_salida = imagen.shape[0] - alto_kernel + 1` | Fórmula exacta de salida para `padding="VALID"` ($P=0$) y `stride=1` ($S=1$): `6 - 3 + 1 = 4`. |
| `ventana = imagen[fila:fila + alto_kernel, columna:columna + ancho_kernel]` | Extrae el parche `3 × 3` cuya esquina superior izquierda es `(fila, columna)`. |
| `alto_salida = (mapa.shape[0] - tamano) // paso + 1` | Fórmula general de pooling con división entera `//` (`(4 - 2) // 2 + 1 = 2`). |
| `bloque = mapa[fila * paso:fila * paso + tamano, ...]` | Avanza de a `paso` píxeles (con `paso=2`, bloques en índices `0:2` y `2:4`, sin solaparse). |
| `imagen_pequena.reshape(1, 6, 6, 1)` vs `.reshape(1, 1, 6, 6)` | Añade los dos ejes obligatorios (lote=1, canal=1) en orden **NHWC** para TensorFlow y **NCHW** para PyTorch. |
| `kernel.reshape(3, 3, 1, 1)` vs `.reshape(1, 1, 3, 3)` | TF espera `(H, W, C_in, F)`; PyTorch espera `(F, C_in, H, W)`. |
| `with torch.no_grad(): capa_conv.weight[:] = ...` | PyTorch prohíbe modificar pesos con `requires_grad=True` *in-place* fuera de `no_grad()`. (Alternativa funcional sin capa: `torch.nn.functional.conv2d(entrada_torch, peso_torch, bias=torch.tensor([sesgo]))`.) |
| `conv_tf.numpy()[0, :, :, 0]` vs `conv_torch.numpy()[0, 0]` | Quita los ejes de lote y canal para comparar las matrices 2D con `np.abs(a - b).max()` → `0.0`. |

> Para `relu_manual`, `dibujar_matriz` (y el detalle `eje.text(columna, fila, ...)`) y la aplicación al avión real (`Celda 32`), consulta [[practica4/GUIA_CODIGO|la guía línea por línea (Celdas #11–#16)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
| Modificación / pregunta en vivo | Qué línea tocar | Efecto real y trampa a evitar |
|---|---|---|
| **Cambiar `padding="VALID"` a `padding="SAME"` en TF (o `padding=1` en PyTorch)** | Celda 30: `padding="SAME"` / `nn.Conv2d(1, 1, 3, padding=1)` | La convolución mantiene **`6 × 6`** (`(6 + 2·1 - 3)/1 + 1 = 6`) y el MaxPool `2 × 2` pasa a **`3 × 3`**. La comparación con `mapa_lineal` (`4 × 4`) fallaría por shape distinto a menos que rellenes `imagen_pequena` con `np.pad(imagen_pequena, 1)`. |
| **Cambiar el `stride` en la convolución manual o en `max_pooling_manual`** | Celda 27: `max_pooling_manual(mapa_relu, tamano=2, paso=1)` | Con `paso=1` sobre `4 × 4`, los bloques se solapan y la salida sube a `(4 - 2)//1 + 1 = 3 × 3`. Con `stride=2` en la conv sobre `6 × 6` (`K=3, P=0`), la salida sería `⌊(6 - 3)/2⌋ + 1 = 2 × 2`. |
| **Usar una imagen `5 × 5` en lugar de `6 × 6`** | Celda 23 (`imagen_pequena`) y Celda 30 (`reshape(..., 5, 5, ...)`) | Conv `valid` da `3 × 3` y MaxPool `2×2` paso `2` da **`1 × 1`**, descartando la última fila y la última columna. |
| **Quitar `with torch.no_grad():` al asignar `capa_conv.weight[:]`** | Celda 30, línea 11 | PyTorch lanza `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`. |
| **Cambiar `sesgo = -2.0` a `sesgo = 0.0` o `+5.0`** | Celda 23, línea 16 | `sesgo` corre el umbral de la ReLU: si sube, se activan más casillas (incluso ruido leve); si es más negativo, solo pasan bordes muy fuertes. |
| **Usar `kernel.T` en vez de `kernel`** | Celda 25 o Celda 32 | Transponer el kernel gira el detector 90°: pasa de detectar **bordes verticales** a detectar **bordes horizontales**. |

---

## 4. Diseño e implementación del modelo CNN (PyTorch y TensorFlow) (30 %)

### Qué responder y por qué
- **Preprocesamiento específico para CNN (`preparar_datos`, Celda 34):**
  1. **NO aplanar:** gran diferencia frente a la Práctica 3; la [[cnn|CNN]] necesita el cubo `(32, 32, 3)` para aplicar filtros 2D sobre píxeles vecinos.
  2. **[[normalizacion-min-max|Normalizar `/ 255.0`]] en `float32`:** lleva `[0, 255] → [0.0, 1.0]`, sin aprender estadísticas del dataset (**`0` [[fuga-de-informacion]]**). Se prefirió frente a Z-score por canal para evitar cualquier riesgo de fuga y mantener paridad con la Práctica 3.
  3. **[[conjunto-de-validacion|Validación]] 90/10 estratificada (`train_test_split(..., test_size=0.1, stratify=etiquetas, random_state=SEMILLA)`):** CIFAR-10 `45 000 / 5 000 / 10 000`; SVHN `65 931 / 7 326 / 26 032` (conserva exactas las proporciones desbalanceadas de SVHN).
  4. **Etiquetas y ejes por framework:** `to_categorical` ([[one-hot-encoding]]) solo para Keras; copias contiguas **NCHW** (`transpose(0, 3, 1, 2)`) solo para PyTorch ([[orden-de-ejes-nchw-nhwc]]). Todo se devuelve organizado en un diccionario (`datos_cifar`, `datos_svhn`).
- **Arquitectura de la CNN y flujo exacto de dimensiones (`356 810` parámetros):**
  - **Pirámide clásica:** 3 bloques `Conv 3×3 (same, ReLU) → MaxPool 2×2 → Dropout 0.25` con filtros **`32 → 64 → 128`**, luego `Flatten` → `Dense(128, ReLU)` → `Dropout(0.5)` → `Dense(10, Softmax)`.
  - **Por qué 3 bloques:** `32×32 → 16×16 → 8×8 → 4×4`. Un 4.º bloque reduciría a `2×2` (demasiado pequeño); mientras cae la resolución espacial se duplican los filtros (`32 → 64 → 128`) para pasar de bordes simples a texturas y partes del objeto.
  - **Desglose exacto de parámetros** — fórmula Conv: $(K_h \cdot K_w \cdot C_{\text{in}} + 1) \cdot F$; Dense: $(\text{in} + 1) \cdot \text{out}$:

| Capa | Salida Keras (NHWC) | Salida PyTorch (NCHW) | Cálculo | Parámetros |
|---|---|---|---|---:|
| Entrada | `(32, 32, 3)` | `(3, 32, 32)` | — | 0 |
| Bloque 1 (`Conv 32 + Pool + Drop 0.25`) | `(16, 16, 32)` | `(32, 16, 16)` | $(3\cdot 3\cdot 3 + 1)\cdot 32$ | 896 |
| Bloque 2 (`Conv 64 + Pool + Drop 0.25`) | `(8, 8, 64)` | `(64, 8, 8)` | $(3\cdot 3\cdot 32 + 1)\cdot 64$ | 18 496 |
| Bloque 3 (`Conv 128 + Pool + Drop 0.25`) | `(4, 4, 128)` | `(128, 4, 4)` | $(3\cdot 3\cdot 64 + 1)\cdot 128$ | 73 856 |
| `Flatten` | `(2048,)` | `(2048,)` | $128 \times 4 \times 4$ | 0 |
| `Dense / Linear 128` (+ `Drop 0.5`) | `(128,)` | `(128,)` | $(2048 + 1)\cdot 128$ | **262 272** |
| `Dense / Linear 10` | `(10,)` | `(10,)` | $(128 + 1)\cdot 10$ | 1 290 |
| **Total** | | | Conv = `93 248` (**26.1 %**) · Densas = `263 562` (**73.9 %**) | **356 810** |

  - **Por qué `Dropout(0.5)` en la densa y `0.25` en las conv:** la capa densa `2 048 → 128` concentra el **73.5 %** de todos los pesos (donde más fácil memoriza); las 3 convoluciones juntas solo usan `93 248` pesos gracias a los **pesos compartidos**.
- **Diferencias clave entre [[tensorflow-keras|Keras]] y [[pytorch|PyTorch]] en CNN:**
  - **Orden de ejes:** Keras usa **NHWC** (`(N, 32, 32, 3)`); PyTorch exige **NCHW** (`(N, 3, 32, 32)`).
  - **Tamaños explícitos:** Keras infiere canales de entrada y el tamaño tras `Flatten()`; PyTorch obliga a declarar `nn.Conv2d(in, out, ...)` y calcular a mano `nn.Linear(128 * 4 * 4, 128)`.
  - **Padding y salida:** Keras `padding="same"` + `activation="softmax"` + `categorical_crossentropy` (one-hot); PyTorch `padding=1` (equivalente a `same` con `K=3`) + **logits sin Softmax** en `forward()` + `nn.CrossEntropyLoss()` (enteros `.long()`).
  - **Inferencia por lotes en PyTorch (`predecir_pytorch`):** pasar las `26 032` fotos de prueba de SVHN de una vez crearía un tensor de `26 032 × 32 × 32 × 32` floats (~3.4 GB) solo en `conv1`; por eso se predice en trozos de `1 000` y se concatena.
  - **Velocidad en CPU:** Keras fue **≈ 3× más rápido** (`185.1 s` vs `581.9 s` en CIFAR-10; `327.8 s` vs `892.2 s` en SVHN) porque compila el paso de entrenamiento en grafo (`tf.function`) y usa oneDNN; el `DataLoader` y bucle manual de PyTorch corren muestra a muestra en Python.

### Dónde mostrarlo
- **Notebook:** **Celda 34** (Código #17: `preparar_datos`), **Celda 36** (Código #18: hiperparámetros), **Celdas 38, 40, 42** (Código #19–#21: Keras), **Celdas 44–45, 47, 49** (Código #22–#25: PyTorch) y **Celda 51** (Código #26: guardado en `salidas/`).
- **Informe:** Sección 3 (*Arquitectura CNN e implementación*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — `preparar_datos` (sin aplanar, `/ 255.0`, split estratificado, one-hot y copia NCHW) (Celda 34 / Código #17):**
```python
NUMERO_CLASES = 10

def preparar_datos(imagenes, etiquetas, imagenes_prueba, etiquetas_prueba):
    X = imagenes.astype("float32") / 255.0
    X_prueba = imagenes_prueba.astype("float32") / 255.0
    X_train, X_val, y_train, y_val = train_test_split(
        X, etiquetas, test_size=0.1, stratify=etiquetas, random_state=SEMILLA
    )
    datos = {
        "X_train": X_train, "X_val": X_val, "X_prueba": X_prueba,
        "y_train": y_train, "y_val": y_val, "y_prueba": etiquetas_prueba,
        "y_train_one_hot": keras.utils.to_categorical(y_train, NUMERO_CLASES),
        "y_val_one_hot": keras.utils.to_categorical(y_val, NUMERO_CLASES),
    }
    # copia NCHW para PyTorch
    datos["X_train_nchw"] = np.ascontiguousarray(X_train.transpose(0, 3, 1, 2))
    datos["X_val_nchw"] = np.ascontiguousarray(X_val.transpose(0, 3, 1, 2))
    datos["X_prueba_nchw"] = np.ascontiguousarray(X_prueba.transpose(0, 3, 1, 2))
    return datos
```

**Bloque B — CNN en TensorFlow / Keras (`Sequential`) (Celda 38 / Código #19):**
```python
def crear_cnn_keras(dropout_conv, dropout_densa):
    modelo = keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Dropout(dropout_conv),
        layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Dropout(dropout_conv),
        layers.Conv2D(128, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Dropout(dropout_conv),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(dropout_densa),
        layers.Dense(NUMERO_CLASES, activation="softmax"),
    ])
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo
```

**Bloque C — CNN en PyTorch (`RedCNN(nn.Module)`) (Celda 44 / Código #22):**
```python
class RedCNN(nn.Module):
    def __init__(self, dropout_conv, dropout_densa):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.relu = nn.ReLU()
        self.dropout_conv = nn.Dropout(dropout_conv)
        self.aplanar = nn.Flatten()
        self.densa = nn.Linear(128 * 4 * 4, 128)
        self.dropout_densa = nn.Dropout(dropout_densa)
        self.salida = nn.Linear(128, NUMERO_CLASES)

    def forward(self, x):
        x = self.dropout_conv(self.pool(self.relu(self.conv1(x))))    # 32x32 -> 16x16
        x = self.dropout_conv(self.pool(self.relu(self.conv2(x))))    # 16x16 -> 8x8
        x = self.dropout_conv(self.pool(self.relu(self.conv3(x))))    # 8x8 -> 4x4
        x = self.aplanar(x)
        x = self.dropout_densa(self.relu(self.densa(x)))
        return self.salida(x)                  # logits; la softmax va dentro de CrossEntropyLoss

    def predecir_probabilidades(self, x):
        return torch.softmax(self.forward(x), dim=1)
```

**Bloque D — Bucle de entrenamiento, evaluación e inferencia por lotes en PyTorch (Celda 45 / Código #23):**
```python
def entrenar_una_epoca(modelo, cargador, optimizador):
    modelo.train()                             # activa el Dropout
    perdida_total = 0.0
    aciertos = 0
    total = 0
    for imagenes, etiquetas in cargador:
        optimizador.zero_grad()                # borra los gradientes del lote anterior
        salidas = modelo(imagenes)             # propagación hacia adelante
        perdida = funcion_perdida(salidas, etiquetas)
        perdida.backward()                     # retropropagación
        optimizador.step()                     # Adam actualiza los pesos
        perdida_total = perdida_total + perdida.item() * len(etiquetas)
        aciertos = aciertos + (salidas.argmax(dim=1) == etiquetas).sum().item()
        total = total + len(etiquetas)
    return perdida_total / total, aciertos / total

def evaluar_pytorch(modelo, cargador):
    modelo.eval()                              # desactiva el Dropout
    perdida_total = 0.0
    aciertos = 0
    total = 0
    with torch.no_grad():
        for imagenes, etiquetas in cargador:
            salidas = modelo(imagenes)
            perdida_total = perdida_total + funcion_perdida(salidas, etiquetas).item() * len(etiquetas)
            aciertos = aciertos + (salidas.argmax(dim=1) == etiquetas).sum().item()
            total = total + len(etiquetas)
    return perdida_total / total, aciertos / total

def crear_cargador(X, y, mezclar):
    conjunto = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())
    if mezclar:
        return DataLoader(conjunto, batch_size=TAMANO_LOTE, shuffle=True,
                          generator=torch.Generator().manual_seed(SEMILLA))
    return DataLoader(conjunto, batch_size=1000)

def predecir_pytorch(modelo, X_nchw):
    modelo.eval()
    probabilidades = []
    with torch.no_grad():
        for inicio in range(0, len(X_nchw), 1000):          # por partes: todo junto no cabe en memoria
            lote = torch.from_numpy(X_nchw[inicio:inicio + 1000])
            probabilidades.append(modelo.predecir_probabilidades(lote).numpy())
    return np.concatenate(probabilidades)
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `X_train.transpose(0, 3, 1, 2)` + `np.ascontiguousarray` | Pasa de NHWC `(N, 32, 32, 3)` a NCHW `(N, 3, 32, 32)` para PyTorch manteniendo memoria contigua. |
| `crear_cnn_keras(dropout_conv, dropout_densa)` | Fábrica parametrizada: crea una red fresca para cada dataset y permite crear la versión sin Dropout pasando `(0.0, 0.0)`. |
| `self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)` | Con `kernel_size=3`, `padding=1` equivale a `padding="same"` ($P = (K-1)/2$). `self.pool`, `self.relu` y `self.dropout_conv` no tienen pesos, así que se reutilizan en los 3 bloques. |
| `self.densa = nn.Linear(128 * 4 * 4, 128)` | Tamaño calculado a mano tras 3 `MaxPool2d(2)` (`32 → 16 → 8 → 4`) con `128` mapas (`2 048`). |
| `return self.salida(x)` sin Softmax | Devuelve logits crudos porque `nn.CrossEntropyLoss()` aplica `LogSoftmax + NLLLoss` internamente. |
| `optimizador.zero_grad()` / `backward()` / `step()` | Los 5 pasos del entrenamiento manual en PyTorch; `zero_grad()` impide acumular gradientes entre lotes. |
| `modelo.eval()` + `with torch.no_grad():` | `eval()` apaga el Dropout; `no_grad()` desactiva autograd (ahorra RAM y tiempo). Se necesitan ambos. |
| `for inicio in range(0, len(X_nchw), 1000):` | Evita picos de ~3.4 GB de RAM al predecir las `26 032` fotos de prueba de SVHN de una vez. |

> Para `entrenar_keras`, `entrenar_pytorch`, `contar_parametros`, las celdas de entrenamiento de ambos datasets y el guardado en `salidas/` (Celda 51), consulta [[practica4/GUIA_CODIGO|la guía línea por línea (Celdas #17–#26)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
| Modificación / prueba en vivo | Qué línea cambiar | Efecto real y trampa a evitar |
|---|---|---|
| **Cambiar `padding="same"` a `"valid"` (`padding=0` en PyTorch) o `kernel_size=5`** | Keras Celda 38; PyTorch Celda 44 | **¡TRAMPA CLÁSICA en PyTorch!** Con `padding=0` y `K=3`: `32 → conv 30 → pool 15 → conv 13 → pool 6 → conv 4 → pool 2` → **debes cambiar `nn.Linear(128 * 4 * 4, 128)` a `nn.Linear(128 * 2 * 2, 128)`** o lanza `RuntimeError: mat1 and mat2 shapes cannot be multiplied`. Con `K=5` y `padding="same"` en PyTorch debes poner **`padding=2`** (`(5-1)//2`). |
| **Cambiar los filtros de `conv3` (ej. `128 → 256`) o quitar un `MaxPool`** | Keras Celda 38; PyTorch Celda 44 | **Misma trampa en PyTorch:** actualizar `nn.Linear(256 * 4 * 4, 128)` (o `128 * 8 * 8` si quitas 1 pooling). Keras lo recalcula solo. |
| **Olvidar permutar ejes NHWC ↔ NCHW** | Pasar `datos["X_train"]` a PyTorch o `datos["X_train_nchw"]` a Keras | **Error inmediato:** PyTorch lanza `RuntimeError: Given groups=1, weight of size [32, 3, 3, 3], expected input[128, 32, 32, 3] to have 3 channels, but got 32 channels instead`. Keras falla por `Input shape (32, 32, 3)`. |
| **Quitar `Dropout` o añadir `BatchNormalization`** | Celda 36 (`DROPOUT_CONV = 0.0`, `DROPOUT_DENSA = 0.0`) o añadir `layers.BatchNormalization()` / `nn.BatchNorm2d(32/64/128)` | Sin Dropout: [[sobreajuste]] fuerte desde la época 7 (brecha `15.6` pts en CIFAR-10). Con BatchNorm (tras cada Conv, antes de ReLU): converge más rápido y estabiliza activaciones; en PyTorch **exige** `modelo.eval()` en validación para usar media/varianza móviles. |
| **Poner `torch.softmax` al final de `forward()` con `nn.CrossEntropyLoss`** | Celda 44, línea 21 | **Bug silencioso (doble softmax):** no da error de Python, pero comprime probabilidades y gradientes y hunde la exactitud. |
| **Pasar todo `X_prueba_nchw` de SVHN sin el bucle de 1 000 en `predecir_pytorch`** | Celda 45, línea 65 | Crea tensores intermedios de ~3.4 GB solo en `conv1`, pudiendo provocar `MemoryError` o lentitud extrema por paginación. |
| **Olvidar `optimizador.zero_grad()` o `modelo.eval()`** | Celda 45 | Sin `zero_grad()`: gradientes acumulados → entrenamiento inestable. Sin `eval()`: Dropout sigue encendido al evaluar → métricas más bajas y aleatorias. |

---

## 5. Validación y análisis de resultados (15 %)

### Qué responder y por qué
- **Estrategia de validación (*hold-out* estratificado vs [[validacion-cruzada]]):** con `5 000` (CIFAR-10) y `7 326` (SVHN) imágenes de validación la estimación es estable (`Δ ≤ 0.5` puntos frente a prueba) sin multiplicar 5× los ~40 minutos de CPU.
- **[[curvas-de-aprendizaje]] y brecha real sin Dropout (Celdas 53 y 55):**
  - En las 4 gráficas la curva de **validación aparece por encima de entrenamiento** durante las 15 épocas. **No es fuga:** en entrenamiento el Dropout (`0.25` en conv + `0.5` en densa) está encendido y promediado dentro de la época; en validación está apagado.
  - Al reevaluar entrenamiento **sin Dropout** (`evaluate` / `evaluar_pytorch`, Celda 55):

| Dataset | Framework | Tiempo CPU | Train* (sin Drop.) | Val final | Brecha | `val_loss` mín. (ép.) | **Test acc.** | **F1 macro test** | F1 weighted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CIFAR-10** | Keras | `185.1 s` | `0.8011` | `0.7418` | `0.0593` | `0.7153` (14) | **`0.7468`** | **`0.7475`** | `0.7475` |
| **CIFAR-10** | PyTorch | `581.9 s` | `0.7842` | `0.7360` | `0.0482` | `0.7376` (15) | `0.7402` | `0.7405` | `0.7405` |
| **SVHN** | Keras | `327.8 s` | `0.9339` | `0.9139` | `0.0200` | `0.2836` (13) | **`0.9184`** | **`0.9098`** | `0.9183` |
| **SVHN** | PyTorch | `892.2 s` | `0.9240` | `0.9053` | `0.0187` | `0.3145` (14) | `0.9066` | `0.8968` | `0.9064` |

  - **Diagnóstico de convergencia y [[sobreajuste]]:**
    - **CIFAR-10:** sobreajuste **leve** (`4.8–5.9` pts), pero `val_loss` sigue bajando hasta las épocas `14–15` → **aún no terminó de converger** (más épocas con [[early-stopping]] mejorarían).
    - **SVHN:** **bien ajustada** (brecha `1.9–2.0` pts), converge rápido (se estabiliza desde época `≈ 9` en `~0.91`). PyTorch arranca más bajo en la época 1 (`23.3 %` vs `43.6 %` en Keras) por inicialización distinta (Kaiming uniforme vs Glorot uniforme), pero a la época 3 se emparejan.
- **[[metricas-de-clasificacion]], [[matriz-de-confusion]] y errores visuales (Celdas 58–59, 61–63):**
  - **CIFAR-10 (`2 532` errores / `10 000` en Keras):** `F1 macro == F1 weighted` (`0.7475`) por el balance perfecto. Vehículos fáciles (*Automóvil* `0.875`, *Barco* `0.862`, *Camión* `0.840`); animales difíciles (***Gato* `0.570`**, *Perro* `0.617`, *Pájaro* `0.625`, *Ciervo* `0.691`).
    - **Top 6 confusiones (Keras):** **`Perro → Gato (290)`** (29 % de los perros; ante la duda dice *Gato* → precisión de Gato `0.494` con recall `0.673`), `Pájaro → Ciervo (106)`, `Pájaro → Gato (95)`, `Gato → Perro (94)`, `Pájaro → Rana (88)`, `Automóvil → Camión (81)`.
    - **Confirmación de la EDA:** en los errores aparecen barcos sobre agua verdosa predichos como *Rana* y ciervos contra cielo predichos como *Avión* (sesgo del color de fondo).
  - **SVHN (`2 124` errores / `26 032` en Keras):** `F1 macro (0.9098)` < `F1 weighted (0.9183)` por el **desbalance**: dominan **`1` (`0.941`) y `2` (`0.947`)** y caen **`9` (`0.862`), `8` (`0.875`) y `6` (`0.887`)**.
    - **Top 6 confusiones (Keras):** forma parecida (`3 → 9: 110`, `5 → 3: 86`, `8 → 6: 80`) y **sesgo hacia la clase mayoritaria `"1"`** (`4 → 1: 83`, `3 → 1: 83`, `7 → 1: 79`), más imágenes borrosas o con dos dígitos donde la red elige el vecino.
- **¿Qué aprendieron los filtros? (Celda 66):** los `32` kernels `3×3×3` de `layers[0]` aprendieron detectores de bordes orientados y selectores de color (cojín azul, fondo naranja), conectando directamente con la Fase 2; incluso se observa 1 filtro "muerto" (filtro 0, todo negro tras ReLU).
- **Comparación de 3 arquitecturas en CIFAR-10 (Celdas 68–69):**

| Arquitectura (Keras, 15 épocas) | Parámetros | Tiempo | Train* | Val final | Brecha | `val_loss` mín. (ép.) → final | Diagnóstico |
|---|---:|---:|---:|---:|---:|---|---|
| **DNN densa (Práctica 3: 256–128)** | `820 874` | `35.9 s` | `0.4367` | `0.4146` | `0.0221` | `1.6867` (15) → `1.6867` | **[[subajuste]]** (`2.3×` más pesos y `-33` pts) |
| **CNN sin Dropout** | `356 810` | `203.3 s` | `0.8735` | `0.7178` | **`0.1557`** | `0.7941` (7) → **`1.0208`** | **[[sobreajuste]]** de libro desde época 7 |
| **CNN propuesta (Dropout 0.25/0.5)** | `356 810` | `185.1 s` | `0.8011` | **`0.7418`** | `0.0593` | **`0.7153`** (14) → **`0.7194`** | **Mejor generalización** (+2.4 pts vs sin Dropout) |

- **Comparación TensorFlow/Keras vs PyTorch (Celda 72):** exactitudes muy cercanas (`0.7468` vs `0.7402` en CIFAR-10; `0.9184` vs `0.9066` en SVHN), **`82.12 %`** de predicciones idénticas en CIFAR-10 y **`93.47 %`** en SVHN; Keras es **`≈ 3×` más rápido** en CPU.

### Dónde mostrarlo
- **Notebook:** **Celdas 53, 55, 58–59, 61–63, 66, 68–69 y 72** (Código #27–#37) + análisis en Celdas 56, 64, 67, 70 y 73.
- **Informe:** Secciones 4 (*Resultados*, Tabla 2, Figs. 2–3) y 5 (*Análisis*, Tabla 3, Fig. 4).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Brecha justa sin Dropout y métricas en prueba (Celdas 55 y 58 / Código #28–#29):**
```python
# Celda 55 (Código #28) — exactitud de entrenamiento con Dropout apagado
exactitud_keras_cifar = cnn_keras_cifar.evaluate(datos_cifar["X_train"], datos_cifar["y_train_one_hot"],
                                                 batch_size=1000, verbose=0)[1]
exactitud_pytorch_cifar = evaluar_pytorch(
    cnn_pytorch_cifar, crear_cargador(datos_cifar["X_train_nchw"], datos_cifar["y_train"], False))[1]
...
"brecha": round(exactitud_train - historial["val_accuracy"][-1], 4),
"época de val_loss mínima": int(np.argmin(historial["val_loss"])) + 1,

# Celda 58 (Código #29) — inferencia en prueba y tabla de métricas
probabilidades_keras_cifar = cnn_keras_cifar.predict(datos_cifar["X_prueba"], batch_size=1000, verbose=0)
probabilidades_pytorch_cifar = predecir_pytorch(cnn_pytorch_cifar, datos_cifar["X_prueba_nchw"])
prediccion_keras_cifar = probabilidades_keras_cifar.argmax(axis=1)
...
"F1 macro": round(f1_score(y_real, prediccion, average="macro"), 4),
"F1 weighted": round(f1_score(y_real, prediccion, average="weighted"), 4),
tabla_prueba.to_csv("salidas/metricas_prueba.csv", index=False)
```

**Bloque B — Inspección de filtros y mapas de características aprendidos (Celda 66 / Código #34):**
```python
pesos_conv1, sesgos_conv1 = cnn_keras_cifar.layers[0].get_weights()   # (3, 3, 3, 32) y (32,)
for filtro in range(32):
    kernel_aprendido = pesos_conv1[:, :, :, filtro]
    kernel_aprendido = (kernel_aprendido - kernel_aprendido.min()) / (kernel_aprendido.max() - kernel_aprendido.min())
...
extractor = keras.Model(inputs=cnn_keras_cifar.inputs, outputs=cnn_keras_cifar.layers[0].output)
mapas = extractor.predict(datos_cifar["X_prueba"][0:1], verbose=0)[0]       # (32, 32, 32)
```

**Bloque C — Comparación de 3 arquitecturas y acuerdo Keras vs PyTorch (Celdas 68 y 72 / Código #35 y #37):**
```python
# Celda 68 (Código #35)
arquitecturas = ["DNN densa (Práctica 3)", "CNN sin Dropout", "CNN propuesta (Dropout)"]
for nombre in arquitecturas:
    keras.utils.set_random_seed(SEMILLA)
    if nombre == "DNN densa (Práctica 3)":
        modelo = crear_dnn_keras()
    elif nombre == "CNN sin Dropout":
        modelo = crear_cnn_keras(0.0, 0.0)
    else:
        modelo = cnn_keras_cifar                       # ya entrenado en 3.3
...
    exactitud_train = modelo.evaluate(datos_cifar["X_train"], datos_cifar["y_train_one_hot"],
                                      batch_size=1000, verbose=0)[1]

# Celda 72 (Código #37)
coincidencia = round((pred_k == pred_p).mean() * 100, 2)
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `.evaluate(..., batch_size=1000)[1]` y `evaluar_pytorch(...)[1]` | Recalculan `accuracy` en entrenamiento **con Dropout apagado** (`[1]` toma la exactitud, `[0]` es la pérdida) para medir la brecha real sin sesgo. |
| `int(np.argmin(historial["val_loss"])) + 1` | Encuentra la época de menor pérdida de validación (`+ 1` corrige el índice base `0`). |
| `f1_score(..., average="macro")` vs `average="weighted"` | En SVHN `macro` pesa cada dígito por igual (`1/10`) y expone la caída en `6, 8, 9`; `weighted` pondera por soporte y queda pegado a la accuracy. |
| `cnn_keras_cifar.layers[0].get_weights()` | Extrae `[kernels, sesgos]` de la primera `Conv2D` (`Input` no cuenta como capa en `layers`); el reescalado Min-Max permite graficar pesos negativos y positivos como imagen RGB. |
| `keras.Model(inputs=..., outputs=layers[0].output)` | Construye un submodelo que corta la CNN tras `Conv2D(32)` y devuelve los 32 mapas `32×32` sobre una imagen (`[0:1]` mantiene el eje de lote). |
| `crear_cnn_keras(0.0, 0.0)` | Reutiliza la misma arquitectura sin Dropout (`Dropout(0.0)` es identidad) para aislar exactamente el efecto de la regularización. |
| `(pred_k == pred_p).mean() * 100` | Porcentaje exacto de imágenes de prueba donde ambos frameworks predicen la misma clase (`82.12 %` y `93.47 %`). |

> Para `graficar_curvas`, matrices de confusión 2×2, `confusiones_frecuentes`, `mostrar_errores` y la gráfica comparativa de arquitecturas, consulta [[practica4/GUIA_CODIGO|la guía línea por línea (Celdas #27–#37)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
| Modificación / pregunta en vivo | Qué línea tocar | Efecto real y trampa a evitar |
|---|---|---|
| **Usar `historial["accuracy"][-1]` en vez de `evaluate` para la brecha** | Celda 55 o Celda 68 | En las redes con Dropout saldría una brecha falsa (incluso negativa: `0.7158 - 0.7418 = -0.026`), ocultando el sobreajuste real de `5.9` puntos. |
| **Invertir los argumentos en `ConfusionMatrixDisplay.from_predictions`** | Celda 61 | Transpone la matriz pero mantiene los títulos *True label* / *Predicted label*, invirtiendo la interpretación de cada confusión (`Perro → Gato` parecería `Gato → Perro`). |
| **Añadir una 4.ª arquitectura a `arquitecturas` en Celda 68** | Celda 68 y **Celda 69** | **Trampa:** la lista `colores` en la Celda 69 solo tiene 3 colores; si no agregas un 4.º color, al graficar lanza `IndexError`. |
| **Quitar la normalización Min-Max al dibujar `pesos_conv1`** | Celda 66, línea 7 | Los pesos tienen valores negativos y pequeños (`≈ -0.3..+0.3`); `imshow` recorta los negativos a `0` y los filtros se verían casi negros. |
| **Promediar probabilidades de Keras y PyTorch (ensamble rápido)** | Nueva celda: `((probabilidades_keras_cifar + probabilidades_pytorch_cifar) / 2).argmax(axis=1)` | Como discrepan en el `17.88 %` de CIFAR-10 y `6.53 %` de SVHN, promediar sus probabilidades suele subir la exactitud en prueba `~+1–2 %` en CIFAR-10 y `~+0.5–1 %` en SVHN sin reentrenar. |

---

## 6. Reporte y conclusiones (10 %)

### Qué responder y por qué
- **Síntesis de los 6 puntos de cierre (Celda 74 e `informe/informe_practica4.pdf` § 6):**
  1. **Selección y EDA:** CIFAR-10 y SVHN comparten formato (`32×32×3`, 10 clases), caben en CPU y contrastan dos dominios complementarios. La EDA anticipó fielmente los errores reales: *Perro ↔ Gato* y atajos de color de fondo en CIFAR-10; dígitos parecidos y sesgo hacia el `"1"` en SVHN.
  2. **Convolución y pooling manual:** verificación exacta con error `0.0` frente a TensorFlow y PyTorch; los 32 filtros aprendidos por `Conv1` reproducen detectores de bordes y color análogos a la Fase 2.
  3. **Arquitectura convolucional y regularización:** la CNN de `356 810` parámetros logra **`74.7 %` en CIFAR-10** y **`91.8 %` en SVHN** (Keras), superando en **`+33` puntos** a la [[mlp|DNN densa]] con `2.3×` más parámetros (`41.5 %`, [[subajuste]]). Sin [[dropout|Dropout]] la CNN sobreajusta desde la época 7 (brecha `15.6` pts vs `5.9` pts con Dropout).
  4. **TensorFlow/Keras vs PyTorch:** desempeño equivalente (`0.747` vs `0.740` y `0.918` vs `0.907`, acuerdo `82.1 %` y `93.5 %`). Keras destaca por brevedad, inferencia automática de formas y velocidad en CPU (`≈ 3×`); PyTorch, por control explícito de tensores, ejes y bucle.
  5. **Importancia de la validación:** permitió diagnosticar subajuste (DNN), sobreajuste (CNN sin Dropout), convergencia (SVHN) y margen de mejora (CIFAR-10) sin tocar la prueba, que confirmó la validación con `Δ ≤ 0.5` puntos; en SVHN, F1 macro evitó ocultar la caída en dígitos minoritarios (`6, 8, 9`).
  6. **Mejoras futuras concretas:**
     - **Más épocas + [[early-stopping]]** en CIFAR-10 (las pérdidas seguían bajando en la época 15).
     - **Batch Normalization** y bloques de doble convolución (`Conv-Conv-Pool`, estilo VGG).
     - **[[aumento-de-datos|Aumento de datos]] específico por dominio:** volteos horizontales y recortes aleatorios en CIFAR-10; **NO volteo horizontal en SVHN** (invertir un `2`, `5`, `6` o `9` destruye o cambia la etiqueta → solo pequeños desplazamientos/rotaciones leves).
     - **[[pesos-de-clase]]** en SVHN para compensar el desbalance `2.98 : 1`.
     - **[[transfer-learning]]** desde redes preentrenadas en ImageNet (ResNet/MobileNet) para superar `> 90 %` en CIFAR-10.
- **Evidencia reproducible entregada:**
  - Modelos en `salidas/`: `cnn_keras_cifar10.keras`, `cnn_keras_svhn.keras`, `cnn_pytorch_cifar10.pt`, `cnn_pytorch_svhn.pt`.
  - Tablas en `salidas/`: `historial_keras_cifar10.csv`, `historial_keras_svhn.csv`, `historial_pytorch_cifar10.csv`, `historial_pytorch_svhn.csv`, `metricas_prueba.csv`, `comparacion_arquitecturas.csv`.
  - Reporte compilado: `informe/informe_practica4.pdf` con 4 figuras en `informe/figuras/`.

### Dónde mostrarlo
- **Notebook:** **Celda 74** (Fase 5 — Conclusiones), **Celda 51** (guardado en `salidas/`) y **Celda 72** (resumen comparativo).
- **Informe:** `informe/informe_practica4.pdf`, especialmente **Sección 6 (*Conclusiones y mejoras*)** y Tablas 1–3.

### Modificaciones rápidas si el profesor pide probar una mejora en vivo
- **Añadir [[early-stopping]] en Keras (Celda 38, dentro de `entrenar_keras`):**
  ```python
  parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
  # añadir callbacks=[parada] en modelo.fit(...)
  ```
- **Añadir `BatchNormalization` en Keras (Celda 38) o PyTorch (Celda 44):**
  ```python
  # Keras: Conv2D(32, 3, padding="same", use_bias=False) -> BatchNormalization() -> Activation("relu")
  # PyTorch: self.bn1 = nn.BatchNorm2d(32)  (aplicar entre self.conv1(x) y self.relu(...))
  ```
- **Añadir [[aumento-de-datos]] seguro para CIFAR-10 (al inicio de `crear_cnn_keras`):**
  ```python
  layers.RandomFlip("horizontal"),      # SÍ en CIFAR-10; NUNCA en SVHN (invierte dígitos)
  layers.RandomTranslation(0.1, 0.1),   # válido tanto en CIFAR-10 como en SVHN
  ```
- **Añadir [[pesos-de-clase]] para SVHN:**
  ```python
  # Keras: class_weight={c: len(y_train) / (10 * n) for c, n in enumerate(np.bincount(y_train))}
  # PyTorch: pesos = torch.tensor(len(y_train) / (10 * np.bincount(y_train)), dtype=torch.float32)
  #          funcion_perdida = nn.CrossEntropyLoss(weight=pesos)
  ```

---

## Banco rápido de preguntas trampa y tip de ejecución en vivo

### 8 preguntas trampa (respuestas listas en 2–3 líneas)
1. **¿Por qué tu imagen de la Fase 2 es `6 × 6` si el enunciado sugiere `5 × 5`?**
   Con `5 × 5` y kernel `3 × 3` en `valid` la convolución da `3 × 3`, y al aplicar max pooling `2 × 2` con paso `2` se descarta una fila y una columna dejando un solo número (`1 × 1`). Con `6 × 6` el flujo es exacto sin pérdidas: `6 × 6 → 4 × 4 → 2 × 2`.
2. **¿Por qué usaste `transpose(0, 2, 3, 1)` en SVHN en vez de `reshape(-1, 32, 32, 3)`?**
   `transpose` permuta los ejes moviendo los canales RGB al final sin romper la correspondencia espacial `(fila, columna)`. `reshape` solo reempaqueta bytes consecutivos sin reordenar canales y destruye por completo la imagen (un bug silencioso sin error de Python).
3. **¿Por qué la CNN tiene menos de la mitad de parámetros que la DNN (`356 810` vs `820 874`) y saca `+33` puntos más en CIFAR-10?**
   Por los **pesos compartidos** y la **localidad 2D**: cada filtro `3×3×3` reutiliza solo 27 pesos a lo largo de toda la imagen y conserva qué píxeles son vecinos. La DNN aplana los `3 072` valores en la entrada, necesita cientos de miles de pesos independientes por posición y aun así sufre [[subajuste]] (`41.5 %`).
4. **¿Qué pasa si cambias `padding=1` por `padding=0` en `RedCNN` de PyTorch sin tocar nada más?**
   Falla en tiempo de ejecución con `RuntimeError: mat1 and mat2 shapes cannot be multiplied`: sin padding el mapa espacial tras 3 bloques baja a `2 × 2` (`128 * 2 * 2 = 512`) en lugar de `4 × 4` (`2 048`), así que ya no coincide con `nn.Linear(128 * 4 * 4, 128)`.
5. **¿Por qué la validación sale más alta que el entrenamiento en las 4 curvas de la Fase 4? ¿Hay fuga de datos?**
   No hay fuga (`0` fotos repetidas entre train y test). En entrenamiento el Dropout (`0.25` en conv + `0.5` en densa) está encendido y promediado a lo largo de la época; en validación está apagado. Al evaluar entrenamiento sin Dropout (Celda 55), train supera a val en los 4 casos (`0.801` vs `0.742` en CIFAR-10; `0.934` vs `0.914` en SVHN).
6. **¿Por qué en SVHN la accuracy (`0.9184`) y el F1 weighted (`0.9183`) son más altos que el F1 macro (`0.9098`), pero en CIFAR-10 son iguales?**
   Porque CIFAR-10 tiene exactamente `1 000` imágenes por clase en prueba (`macro == weighted`). SVHN tiene desbalance `2.98 : 1`: los dígitos frecuentes (`1`, `2`) superan F1 `0.94` y empujan hacia arriba accuracy y weighted, mientras el macro da el mismo peso a los minoritarios (`9`: `0.862`, `8`: `0.875`, `6`: `0.887`).
7. **¿Por qué PyTorch tardó el triple que Keras en CPU (`582 s` vs `185 s` en CIFAR-10 y `892 s` vs `328 s` en SVHN) si en la Práctica 3 iban parejos?**
   Porque las convoluciones son mucho más intensivas que una red densa pequeña: Keras compila el paso en grafo (`tf.function`) y explota las primitivas Intel oneDNN en CPU, mientras el bucle manual y el `DataLoader` de PyTorch arman lotes muestra a muestra en Python. En GPU la brecha casi desaparece.
8. **¿Por qué en SVHN NO puedes usar volteo horizontal (*horizontal flip*) como aumento de datos y en CIFAR-10 sí?**
   Un avión, perro o coche volteado horizontalmente sigue siendo la misma clase; en cambio, voltear horizontalmente un dígito (`2`, `3`, `4`, `5`, `6`, `7`, `9`) produce un símbolo inválido o parecido a otro dígito. En SVHN solo convienen pequeños desplazamientos, zoom o cambios de brillo/contraste.

### Tip de ejecución en vivo (cómo evitar los ~40 minutos de reentrenamiento)
Ejecutar todo el notebook de arriba a abajo tarda **≈ 40 minutos en CPU** porque entrena **6 redes** (4 CNN principales —las dos de PyTorch suman ≈ 25 min— + DNN densa + CNN sin Dropout). Si durante la revisión el profesor solo quiere **verificar predicciones en vivo, revisar matrices de confusión, filtros, errores o tablas sin esperar 40 minutos**, ejecuta únicamente las celdas rápidas de carga/definiciones (**Celdas 2, 4, 34, 36**, `RedCNN` en **Celda 44** y las funciones auxiliares de **Celda 45**) y recarga los modelos y CSVs ya guardados en `salidas/`:

```python
# Recarga instantánea (< 3 s) de los 4 modelos entrenados sin reentrenar:
cnn_keras_cifar = keras.models.load_model("salidas/cnn_keras_cifar10.keras")
cnn_keras_svhn = keras.models.load_model("salidas/cnn_keras_svhn.keras")

cnn_pytorch_cifar = RedCNN(DROPOUT_CONV, DROPOUT_DENSA)
cnn_pytorch_cifar.load_state_dict(torch.load("salidas/cnn_pytorch_cifar10.pt", weights_only=True))
cnn_pytorch_cifar.eval()

cnn_pytorch_svhn = RedCNN(DROPOUT_CONV, DROPOUT_DENSA)
cnn_pytorch_svhn.load_state_dict(torch.load("salidas/cnn_pytorch_svhn.pt", weights_only=True))
cnn_pytorch_svhn.eval()

# Historiales listos para graficar_curvas (Celda 53) y tabla_brecha (Celda 55):
historial_keras_cifar = pd.read_csv("salidas/historial_keras_cifar10.csv", index_col="epoca").to_dict(orient="list")
historial_keras_svhn = pd.read_csv("salidas/historial_keras_svhn.csv", index_col="epoca").to_dict(orient="list")
historial_pytorch_cifar = pd.read_csv("salidas/historial_pytorch_cifar10.csv", index_col="epoca").to_dict(orient="list")
historial_pytorch_svhn = pd.read_csv("salidas/historial_pytorch_svhn.csv", index_col="epoca").to_dict(orient="list")

# Tablas precalculadas de métricas y arquitecturas:
tabla_prueba = pd.read_csv("salidas/metricas_prueba.csv")
tabla_arquitecturas = pd.read_csv("salidas/comparacion_arquitecturas.csv")
```

- Con esto ya puedes ejecutar directamente las **Celdas 53, 55, 58–59, 61–63 y 66** (curvas, brecha, métricas en prueba, reportes por clase, matrices de confusión, Top 6, 16 errores y visualización de los 32 filtros + 16 mapas) en pocos segundos.
- **Fase 2 (cálculo manual, Celdas 23–32)** corre entera en **< 2 segundos**, así que puedes modificar `kernel`, `sesgo`, `padding` o `paso` y re-ejecutarla en vivo al instante.
- Si el profesor pide **modificar la CNN y reentrenar en vivo**, haz la prueba sobre **CIFAR-10 en Keras** (Celda 38 + 40) bajando temporalmente `EPOCAS = 3` en la Celda 36 (~35 segundos en CPU en vez de ~3 min, o ~10 min en PyTorch).
