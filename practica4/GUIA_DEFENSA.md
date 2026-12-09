---
titulo: Guía de defensa y revisión — Práctica 4
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica4
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, imagenes-como-datos, orden-de-ejes-nchw-nhwc, normalizacion-min-max, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, media, desviacion-estandar, histograma-y-boxplot, transfer-learning, convolucion, kernel-filtro, mapa-de-caracteristicas, max-pooling, padding-y-stride, funciones-de-activacion, cnn, red-neuronal, mlp, dropout, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, tensorflow-keras, pytorch, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste, validacion-cruzada, early-stopping, aumento-de-datos, pesos-de-clase]
---

# Guía de defensa y revisión — Práctica 4: Red neuronal convolucional (CNN) con TensorFlow y PyTorch (CIFAR-10 y SVHN)

> **Referencias de esta práctica:**
> - [[practica4/GUIA_DUMMIES|Guía conceptual completa]] (explicación intuitiva y narrativa)
> - [[practica4/GUIA_CODIGO|Guía línea por línea completa]] (las 37 celdas de código)
> - Notebook ejecutable: `practica4_cnn_cifar10_svhn.ipynb` (74 celdas: 37 Markdown + 37 código)
> - Informe entregado: `informe/informe_practica4.pdf`

---

## La película completa en 1 minuto (para no memorizar nada)

En la Práctica 3 vimos que aplanar una foto 2D en una tira plana (`MLP`) tiene un techo porque rompe quién es vecino de quién. En la Práctica 4 damos el salto a las **[[cnn|Redes Convolucionales (CNN)]]** en **dos datasets reales RGB `32 × 32 × 3`** y **dos frameworks** (Keras y PyTorch):
1. **Dos mundos con la misma forma (`32 × 32 × 3`, 10 clases):**
   - **CIFAR-10:** objetos naturales, **balanceado exacto** (10 %/clase), pero con fondos que dan atajos tramposos (cielo azul = avión, agua = barco, verde = rana/ciervo).
   - **SVHN:** números de fachadas de Google Street View, **desbalanceado `2.98 : 1`** (domina el `1` por la ley de Benford), borroso y con dígitos vecinos a los lados.
   - *Detalle clave de entrada:* CIFAR llega en **NHWC** `(N, 32, 32, 3)` y SVHN en **NCHW** `(N, 3, 32, 32)` → transponemos SVHN al cargar con `.transpose(0, 2, 3, 1)` + `ascontiguousarray` (¡nunca `reshape`!).
2. **Entender la CNN a mano antes de usar librerías (Fase 2):** deslizamos una mini lupa `3 × 3` (kernel de bordes verticales) sobre una imagen `6 × 6` (elegimos `6 × 6` y no `5 × 5` para que `6×6 → 4×4 → 2×2` salga limpio sin perder bordes), sumamos sesgo `-2.0`, aplicamos ReLU y MaxPool `2 × 2` → da `[[21, 15], [0, 13]]` con **diferencia `0.0`** exacto contra TensorFlow y PyTorch.
3. **La pirámide CNN (`356 810` parámetros):** mientras el tamaño espacial baja a la mitad (`32 → 16 → 8 → 4` con `MaxPool`), duplicamos las lupas (`32 → 64 → 128` filtros) para pasar de bordes simples a formas complejas, y al final aplanamos `128 × 4 × 4 = 2 048` hacia `Dense(128) → Dense(10)`.
4. **La paliza de la CNN sobre la DNN (el clímax de la práctica):** en CIFAR-10, la DNN de la Práctica 3 tiene **2.3× más pesos** (`820 874`) y apenas saca **`41.5 %`** ([[subajuste]]), mientras nuestra CNN con menos de la mitad de pesos (`356 810`) saca **`74.7 %`** (**+33 puntos**), y en SVHN **`91.8 %`**. Y sin Dropout, la CNN sobreajusta desde la época 7 (brecha `15.6` pts vs `5.9` pts con Dropout).

---

## Ficha rápida para el formulario y mapa de navegación

### Qué escribir en el formulario impreso
> **`DATASET:`** `CIFAR-10 y SVHN (Street View House Numbers)`

### Datos clave de la práctica
| Campo | Valor exacto |
|---|---|
| **Datasets** | **CIFAR-10** (objetos naturales) y **SVHN** (dígitos de fachadas, Street View), `torchvision.datasets` |
| **Formato común** | RGB **`32 × 32 × 3`** (`3 072` valores `uint8` `0–255`), **10 clases** |
| **Particiones (90/10 estratificado, `SEMILLA = 42`)** | **CIFAR-10:** `45 000` train / `5 000` val / `10 000` test (balance `10.0 %`) · **SVHN:** `65 931` train / `7 326` val / `26 032` test (desbalance **`2.98 : 1`**, `1` = `18.92 %` vs `9` = `6.36 %`) |
| **Cálculo manual (Fase 2)** | `6 × 6` * kernel `3 × 3` + sesgo `-2.0` (`valid`, S=1) → `4 × 4` → ReLU → MaxPool `2 × 2` (S=2) → `[[21, 15], [0, 13]]`. **Diferencia `0.0`** vs TF y PyTorch |
| **Arquitectura CNN** | `(32×32×3) → [Conv 3×3 (32/64/128, same, ReLU) → MaxPool 2×2 → Dropout 0.25]×3 → Flatten(2 048) → Dense(128, ReLU) → Dropout(0.5) → Dense(10, Softmax)` (**`356 810` parámetros**) |
| **Entrenamiento** | Adam (`lr = 0.001`), entropía cruzada, **`15` épocas**, lote **`128`**, CPU (TF `2.21.0` / Keras `3.15.1` / PyTorch `2.15.0+cpu`, 12 hilos) |
| **Resultados CIFAR-10** | **Keras:** Val `0.7418`, **Test `0.7468` / F1 macro `0.7475`** (`185.1 s`) · **PyTorch:** Val `0.7360`, **Test `0.7402` / F1 macro `0.7405`** (`581.9 s`) · Acuerdo `82.12 %` |
| **Resultados SVHN** | **Keras:** Val `0.9139`, **Test `0.9184` / F1 macro `0.9098`** (`327.8 s`) · **PyTorch:** Val `0.9053`, **Test `0.9066` / F1 macro `0.8968`** (`892.2 s`) · Acuerdo `93.47 %` |
| **Comparación en CIFAR-10 (Keras)** | **DNN densa** (`820 874`): Val `0.4146` ([[subajuste]]) · **CNN sin Dropout** (`356 810`): Val `0.7178`, brecha `0.1557` ([[sobreajuste]]) · **CNN propuesta**: Val **`0.7418`**, brecha `0.0593` |

### Tabla resumen de la rúbrica oficial (Práctica 4)
> *Nota:* En el formulario impreso oficial los pesos suman **105 %**; se conservan exactos.

| # | Criterio de la rúbrica | Peso | Celdas del notebook | Sección del informe (`informe_practica4.pdf`) |
|---|---|---|---|---|
| **1** | Selección adecuada del dataset | **15 %** | Celdas 1–4 (Código #1–#2) | §1 (*Selección de datasets, EDA y preprocesamiento*) |
| **2** | Exploración y análisis inicial de los datos | **15 %** | Celdas 5–21 (Código #3–#10) | §1 (Tabla 1) |
| **3** | Cálculo manual de convolución y pooling | **20 %** | Celdas 22–33 (Código #11–#16) | §2 (*Cálculo manual*, Fig. 1) |
| **4** | Diseño e implementación del modelo CNN (PyTorch y TensorFlow) | **30 %** | Celdas 34–51 (Código #17–#26) | §3 (*Arquitectura CNN e implementación*) |
| **5** | Validación y análisis de resultados | **15 %** | Celdas 52–73 (Código #27–#37) | §4–§5 (Tablas 2–3, Figs. 2–4) |
| **6** | Reporte y conclusiones | **10 %** | Celda 74 + `informe_practica4.pdf` + `salidas/` | §6 (*Conclusiones y mejoras*) |

### Mapa rápido de navegación ("¿Dónde haces X?")
| Si el profesor pregunta "¿dónde...?" | Celda (Código #) | Variables / funciones clave | Archivo / salida |
|---|---|---|---|
| Entorno, semillas y versiones | **Celda 2** (#1) | `SEMILLA = 42`, `set_random_seed`, `torch.manual_seed`, `get_num_threads()` | Crea `salidas/` |
| Justificación de los 10 datasets del enunciado | **Celda 3** (MD) | Tabla comparativa | — |
| Descarga CIFAR-10 y SVHN + SVHN a NHWC | **Celda 4** (#2) | `datasets.CIFAR10`, `datasets.SVHN`, `.transpose(0, 2, 3, 1)`, `ascontiguousarray` | `datos/` |
| Shapes, `uint8`, rango y MB en RAM | **Celda 6** (#3) | `describir(...)`, `.nbytes` | `153.6 MB` / `225.0 MB` |
| Galerías 3×10 RGB | **Celda 8** (#4) | `mostrar_ejemplos(...)` | Galerías RGB |
| Balanceo y desbalance `2.98 : 1` de SVHN | **Celdas 10–11** (#5–#6) | `np.bincount`, `tabla_clases` | Tabla + barras |
| Medias/std, histogramas RGB e imagen promedio | **Celdas 14–15** (#7–#8) | `tabla_canales`, `bincount`, `.mean(axis=0) / 255.0` | Histogramas + 2×10 promedios |
| Duplicados, contradicciones, fuga y contraste | **Celdas 18 y 20** (#9–#10) | `revisar_duplicados`, `.tobytes()`, `contraste_*`, `UMBRAL_CONTRASTE = 10` | `0/0/0` CIFAR; `1/1/0` SVHN |
| Imagen `6×6`, kernel `3×3`, sesgo `-2.0` | **Celda 23** (#11) | `imagen_pequena`, `kernel`, `sesgo = -2.0` | Matrices base |
| Convolución, ReLU y max pooling manuales | **Celdas 25, 27–28** (#12–#14) | `convolucion_manual`, `relu_manual`, `max_pooling_manual` | `informe/figuras/convolucion_manual.png` |
| Verificación manual vs TF y PyTorch (`0.0`) | **Celda 30** (#15) | `tf.nn.conv2d`, `tf.nn.max_pool`, `nn.Conv2d`, `nn.MaxPool2d` | Dif. máx. **`0.0`** |
| Kernel manual vertical y horizontal en avión real | **Celda 32** (#16) | `indice_ejemplo = 29`, `kernel`, `kernel.T` | Mapas `30×30` y `15×15` |
| Normalizar `/ 255.0`, split val y copias NCHW | **Celda 34** (#17) | `preparar_datos(...)`, `datos_cifar`, `datos_svhn`, `transpose(0, 3, 1, 2)` | NHWC + NCHW + one-hot |
| Hiperparámetros comunes | **Celda 36** (#18) | `EPOCAS = 15`, `TAMANO_LOTE = 128`, `DROPOUT_CONV = 0.25`, `DROPOUT_DENSA = 0.5` | — |
| CNN en TensorFlow/Keras (`Sequential`) | **Celdas 38, 40, 42** (#19–#21) | `crear_cnn_keras`, `entrenar_keras`, `cnn_keras_*` | `356 810` params; `185.1 s` / `327.8 s` |
| `RedCNN` (`nn.Module`) y bucle en PyTorch | **Celdas 44–45, 47, 49** (#22–#25) | `RedCNN`, `entrenar_una_epoca`, `evaluar_pytorch`, `predecir_pytorch` | `356 810` params; `581.9 s` / `892.2 s` |
| Guardado de 4 modelos e historiales | **Celda 51** (#26) | `.save(...)`, `torch.save(state_dict, ...)` | `salidas/cnn_*.keras/.pt`, `historial_*.csv` |
| Curvas 2×4 y brecha justa sin Dropout | **Celdas 53 y 55** (#27–#28) | `graficar_curvas`, `evaluate`, `tabla_brecha` | `curvas_entrenamiento.png` |
| Test, reporte por clase, confusiones y 16 errores | **Celdas 58–59, 61–63** (#29–#33) | `tabla_prueba`, `classification_report`, `confusiones_frecuentes` | `metricas_prueba.csv`, `matrices_confusion.png` |
| 32 filtros aprendidos y 16 mapas de `Conv1` | **Celda 66** (#34) | `layers[0].get_weights()`, `keras.Model(inputs=..., outputs=...)` | 32 kernels + 16 mapas |
| Comparación DNN vs CNN sin Drop vs CNN propuesta | **Celdas 68–69** (#35–#36) | `crear_dnn_keras`, `tabla_arquitecturas` | `comparacion_arquitecturas.csv/.png` |
| Comparación Keras vs PyTorch (`% acuerdo`) | **Celda 72** (#37) | `tabla_frameworks`, `(pred_k == pred_p).mean() * 100` | `82.12 %` / `93.47 %` |
| Conclusiones y mejoras | **Celda 74** (MD) | 6 puntos de cierre | `informe_practica4.pdf` §6 |

---

## 1. Selección adecuada del dataset (15 %)

### La idea en cristiano
En Windows, TensorFlow $\ge 2.11$ corre en **CPU**, así que necesitábamos datasets reales, desafiantes y entrenables desde cero en minutos. De los 10 de la tabla del enunciado:
- **ImageNet (14M), Open Images (9M), COCO (2.5M):** cientos de GB (y COCO es detección/segmentación, no clasificación simple).
- **Caltech 256, Oxford Flowers, Stanford Cars, MIT Indoor:** fotos grandes con apenas `30–100` por clase → pensados para [[transfer-learning]], desde cero sobreajustan al instante.
- **CIFAR-100:** solo `500` fotos por clase para 100 clases → muy poco en 15 épocas desde cero.
- **CIFAR-10 + SVHN:** mismo molde `32 × 32 × 3` y 10 clases (reutilizas **la misma CNN exacta**), pero contrastan dos retos opuestos: objetos naturales balanceados (CIFAR-10) vs dígitos callejeros desbalanceados `2.98 : 1` (SVHN).

> [!TIP] Cómo deducirlo si te quedas en blanco
> Dos detalles de entrada que siempre preguntan:
> 1. **Por qué transponemos SVHN al cargar:** `CIFAR10.data` viene en **NHWC** `(N, 32, 32, 3)` y `SVHN.data` en **NCHW** `(N, 3, 32, 32)`. Pasar SVHN a NHWC con `.transpose(0, 2, 3, 1)` + `ascontiguousarray` unifica todo el EDA, Matplotlib y Keras.
> 2. **Por qué NO apagamos `oneDNN` como en P3:** en CNNs pesadas sobre CPU, `oneDNN` acelera ~3× las convoluciones a cambio de ruido mínimo en el 4.º decimal.

### Dónde mostrarlo
- **Notebook:** Celdas 2, 3 y 4 (Código #1–#2). · **Informe:** §1.

### Código clave explicado sin jerga
```python
# Celda 2 (Código #1)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
SEMILLA = 42
keras.utils.set_random_seed(SEMILLA)
torch.manual_seed(SEMILLA)
print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__, "| PyTorch:", torch.__version__)
print("Hilos de CPU para PyTorch:", torch.get_num_threads())

# Celda 4 (Código #2) — CIFAR (NHWC) vs SVHN (NCHW -> NHWC)
cifar_entrenamiento = datasets.CIFAR10(root="datos", train=True, download=True)
cifar_prueba = datasets.CIFAR10(root="datos", train=False, download=True)
imagenes_cifar = cifar_entrenamiento.data
etiquetas_cifar = np.array(cifar_entrenamiento.targets)
imagenes_cifar_prueba = cifar_prueba.data
etiquetas_cifar_prueba = np.array(cifar_prueba.targets)
clases_cifar = ["Avión", "Automóvil", "Pájaro", "Gato", "Ciervo", "Perro", "Rana", "Caballo", "Barco", "Camión"]

svhn_entrenamiento = datasets.SVHN(root="datos", split="train", download=True)
svhn_prueba = datasets.SVHN(root="datos", split="test", download=True)
imagenes_svhn = np.ascontiguousarray(svhn_entrenamiento.data.transpose(0, 2, 3, 1))
etiquetas_svhn = np.array(svhn_entrenamiento.labels)
imagenes_svhn_prueba = np.ascontiguousarray(svhn_prueba.data.transpose(0, 2, 3, 1))
etiquetas_svhn_prueba = np.array(svhn_prueba.labels)
clases_svhn = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
```
- Ojo a la manía de `torchvision`: CIFAR usa `train=True` y `.targets`; SVHN usa `split="train"` y `.labels` (y `torchvision` ya corrige el `0`, que en el `.mat` original venía como `10`).

### ¿Qué pasa si cambiamos esto en vivo?
- **Quitar `.transpose(0, 2, 3, 1)`:** queda `(73257, 3, 32, 32)` → `imshow` y Keras fallan.
- **Cambiar `.transpose(0, 2, 3, 1)` por `.reshape(-1, 32, 32, 3)`:** trampa mortal silenciosa → no tira error, pero revuelve canales R, G, B en rayas destruyendo las fotos.
- **Usar `split="extra"` en SVHN:** baja ~531 000 fotos extra (~1.3 GB), multiplicando ~7× el tiempo y RAM.

---

## 2. Exploración y análisis inicial de los datos (15 %)

### La idea en cristiano
Mirar las fotos y sus estadísticas antes de entrenar ya nos avisa exactamente qué va a costarle a la CNN:
- **RAM y tipos:** CIFAR train `153.6 MB` (`50 000 × 32 × 32 × 3`), SVHN train `225.0 MB` (`73 257 × 32 × 32 × 3`), ambos `uint8` (`0–255`, 0 nulos). Al pasar a `float32` se cuadruplica la RAM.
- **El contraste de color e imágenes promedio (Celdas 14–15):**
  - En **CIFAR-10** (medias R/G/B `125.3 / 123.0 / 113.9`, std `63.0 / 62.1 / 66.7`), las imágenes promedio revelan **sesgo de fondo**: *Avión* y *Barco* salen azulados (cielo/agua); *Ciervo*, *Rana* y *Pájaro* verdosos (pasto) → anticipa que la red puede confundir un barco en agua verde con rana.
  - En **SVHN** (medias `111.6 / 113.2 / 120.6`, std `~50.5`), las imágenes promedio salen **grises parejas** porque hay dígitos claros sobre fondo oscuro y al revés (y además se ven dígitos vecinos a los lados) → el color no sirve de atajo, importa la forma.
- **Desbalance en SVHN (`2.98 : 1`):** el `1` representa **`18.92 %`** (`13 861` train; `19.6 %` test) y el `2` `14.45 %`, frente al `9` (**`6.36 %`**, `4 659`), `0` (`6.75 %`) y `8` (`6.89 %`) por la ley de Benford en números de casas → exige evaluar **F1 macro** y estratificar.
- **Calidad y contraste (Celdas 18 y 20):** CIFAR `0` duplicados / `0` contradicciones / `0` fuga; SVHN **`1` duplicado en train con `1` etiqueta contradictoria** (`73 256` únicas) y **`0` fuga**. En contraste (`std` de los 3 072 píxeles), solo `1` foto CIFAR y `2` SVHN bajan de `10` (no se borran), pero SVHN es mucho más plano/borroso (centro `≈ 25` vs `≈ 52` en CIFAR).

> [!TIP] Cómo deducirlo si te quedas en blanco
> ¿Por qué dividimos `.mean(axis=0) / 255.0` en la Celda 15? Porque `.mean()` convierte `uint8` en `float64` entre `0..255`, y `plt.imshow` recorta cualquier float `> 1.0` a blanco puro → sin `/ 255.0` salen 10 cuadrados totalmente blancos.

### Dónde mostrarlo
- **Notebook:** Celdas 6, 8, 10, 11, 14, 15, 18 y 20 (#3–#10). · **Informe:** §1 (Tabla 1).

### Código clave explicado sin jerga
```python
# Celda 10 (#5) — Desbalance
conteo_svhn = np.bincount(etiquetas_svhn)
print("SVHN: clase más frecuente / menos frecuente =", round(conteo_svhn.max() / conteo_svhn.min(), 2))

# Celda 14–15 (#7–#8) — Histogramas RGB e imagen promedio
frecuencia = np.bincount(imagenes[:, :, :, canal].ravel(), minlength=256)
promedio_cifar = imagenes_cifar[etiquetas_cifar == clase].mean(axis=0) / 255.0

# Celda 18 (#9) — Auditoría de duplicados/contradicciones/fuga en O(N) con .tobytes()
def revisar_duplicados(nombre, imagenes, etiquetas, imagenes_prueba):
    etiquetas_por_huella = {}
    duplicadas = 0
    for indice in range(len(imagenes)):
        huella = imagenes[indice].tobytes()
        if huella in etiquetas_por_huella:
            duplicadas = duplicadas + 1
        else:
            etiquetas_por_huella[huella] = set()
        etiquetas_por_huella[huella].add(int(etiquetas[indice]))
    contradictorias = sum(1 for h in etiquetas_por_huella if len(etiquetas_por_huella[h]) > 1)
    repetidas_en_prueba = sum(1 for img in imagenes_prueba if img.tobytes() in etiquetas_por_huella)

# Celda 20 (#10) — Contraste por imagen
contraste_svhn = imagenes_svhn.reshape(len(imagenes_svhn), -1).std(axis=1)
orden_svhn = np.argsort(contraste_svhn)
```

### ¿Qué pasa si cambiamos esto en vivo?
- **Quitar `/ 255.0` en Celda 15:** salen 10 cuadros blancos.
- **Quitar `axis=0` en `.mean(axis=0)`:** devuelve un número suelto y `imshow` falla.
- **Quitar `.tobytes()` en Celda 18:** `TypeError: unhashable type: 'numpy.ndarray'`.
- **Quitar `minlength=256` en `bincount`:** si falta el valor `255`, `len(frecuencia) < 256` y rompe `plot(range(256), frecuencia)`.

---

## 3. Cálculo manual de convolución y pooling (20 %)

### La idea en cristiano
Piensa en una **[[convolucion]] 2D** como deslizar una plantilla de acetato `3 × 3` (el [[kernel-filtro]]) sobre la foto `6 × 6`: en cada casilla multiplicas número con número, sumas todo, sumas el **sesgo** (`-2.0`, que actúa como "listón mínimo" para encenderse) y aplicas **ReLU** (todo lo negativo se apaga a `0`).
- Nuestro kernel `[[1,0,-1],[1,0,-1],[1,0,-1]]` resta la columna derecha a la izquierda → **brilla fuerte cuando pasa de claro (izquierda) a oscuro (derecha)** (borde derecho de la diagonal), y da negativo en el borde izquierdo (que ReLU apaga a `0`).
- Luego **[[max-pooling]] `2 × 2` con paso `2`** divide el mapa `4 × 4` en 4 cuadraditos sin solaparse y se queda con el campeón de cada cuadradito: **`[[21, 15], [0, 13]]`**. Reduce 4× los valores, tiene **`0` parámetros** y hace que la red tolere pequeños corrimientos.

> [!TIP] Cómo deducirlo si te quedas en blanco
> 1. **¿Por qué `6 × 6` y no `5 × 5`?** Con `5 × 5`, la conv `3×3 valid` da `3 × 3`, y al hacer MaxPool `2×2` paso `2` te sobra 1 fila y 1 columna que se tiran dejando `1 × 1`. Con `6 × 6` encaja exacto: **`6 × 6 → 4 × 4 → 2 × 2`**.
> 2. **Fórmula espacial por sentido común:** una regla de largo $K$ sobre una tabla de largo $H_{\text{in}} + 2P$ avanzando de a $S$ cabe $H_{\text{out}} = \lfloor \frac{H_{\text{in}} + 2P - K}{S} \rfloor + 1$ veces (`6 - 3 + 1 = 4`; `(4 - 2)//2 + 1 = 2`).
> 3. **Cuenta de la esquina `(0, 0)` en 5 segundos:** izquierda `9+8+7 = 24`, derecha `1+2+9 = 12` → `24 - 12 = 12`, más sesgo `-2` = **`10`**, `ReLU(10) = 10`.
> 4. **Dato teórico de oro:** `tf.nn.conv2d` y `nn.Conv2d` calculan técnicamente **correlación cruzada** (no giran el kernel 180°), pero como los pesos se aprenden, da igual.

### Qué responder con tus datos reales
- Los 4 bloques del MaxPool `2×2`: `(0,0): [10, 21, 0, 6] → 21`, `(0,1): [7, 0, 15, 5] → 15`, `(1,0): [0, 0, 0, 0] → 0`, `(1,1): [6, 13, 0, 10] → 13` → **`[[21, 15], [0, 13]]`**.
- **Verificación (Celda 30):** diferencia máxima = **`0.0`** en las 3 etapas (Conv+sesgo, ReLU, MaxPool) contra TensorFlow y PyTorch.
- **Avión real (Celda 32, `indice_ejemplo = 29`):** `kernel` detecta bordes verticales y `kernel.T` bordes horizontales (`32×32 → 30×30 → 15×15`).

### Dónde mostrarlo
- **Notebook:** Celdas 23, 25, 27, 28, 30 y 32 (#11–#16). · **Informe:** §2 (Fig. 1 `convolucion_manual.png`).

### Código clave explicado sin jerga
```python
# Celdas 23, 25 y 27 (#11–#13)
imagen_pequena = np.array([
    [9, 8, 1, 0, 2, 1], [8, 9, 2, 1, 0, 2], [7, 8, 9, 1, 1, 0],
    [1, 2, 8, 9, 1, 2], [0, 1, 2, 8, 9, 1], [2, 0, 1, 7, 8, 9],
], dtype="float32")
kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype="float32")
sesgo = -2.0

def convolucion_manual(imagen, kernel, sesgo, mostrar_pasos=False):
    alto_kernel, ancho_kernel = kernel.shape
    alto_salida = imagen.shape[0] - alto_kernel + 1
    ancho_salida = imagen.shape[1] - ancho_kernel + 1
    salida = np.zeros((alto_salida, ancho_salida), dtype="float32")
    for fila in range(alto_salida):
        for columna in range(ancho_salida):
            ventana = imagen[fila:fila + alto_kernel, columna:columna + ancho_kernel]
            suma = sum(ventana[i, j] * kernel[i, j] for i in range(alto_kernel) for j in range(ancho_kernel))
            salida[fila, columna] = suma + sesgo
    return salida

def max_pooling_manual(mapa, tamano=2, paso=2, mostrar_pasos=False):
    alto_salida = (mapa.shape[0] - tamano) // paso + 1
    ancho_salida = (mapa.shape[1] - tamano) // paso + 1
    salida = np.zeros((alto_salida, ancho_salida), dtype="float32")
    for fila in range(alto_salida):
        for columna in range(ancho_salida):
            bloque = mapa[fila * paso:fila * paso + tamano, columna * paso:columna * paso + tamano]
            salida[fila, columna] = bloque.max()
    return salida

# Celda 30 (#15) — Verificación contra TF (NHWC) y PyTorch (NCHW)
entrada_tf = imagen_pequena.reshape(1, 6, 6, 1)
kernel_tf = kernel.reshape(3, 3, 1, 1)
conv_tf = tf.nn.conv2d(entrada_tf, kernel_tf, strides=1, padding="VALID") + sesgo
relu_tf = tf.nn.relu(conv_tf)
pool_tf = tf.nn.max_pool(relu_tf, ksize=2, strides=2, padding="VALID")

capa_conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)
capa_pool = nn.MaxPool2d(kernel_size=2)
with torch.no_grad():
    capa_conv.weight[:] = torch.from_numpy(kernel).reshape(1, 1, 3, 3)
    capa_conv.bias[:] = sesgo
    entrada_torch = torch.from_numpy(imagen_pequena).reshape(1, 1, 6, 6)
    pool_torch = capa_pool(torch.relu(capa_conv(entrada_torch)))
```
- `with torch.no_grad():` al asignar `capa_conv.weight[:]`: PyTorch prohíbe sobreescribir pesos con `requires_grad=True` en el lugar fuera de `no_grad()`.

### ¿Qué pasa si cambiamos esto en vivo?
- **`padding="SAME"` (`padding=1` en PyTorch):** la conv queda `6 × 6` y el MaxPool `3 × 3` (para comparar con `convolucion_manual` habría que rodear `imagen_pequena` con `np.pad(..., 1)`).
- **`paso=1` en `max_pooling_manual`:** bloques se solapan → sale `3 × 3`. Con `stride=2` en conv (`6×6, K=3, P=0`) → sale `2 × 2`.
- **Quitar `with torch.no_grad():` en Celda 30:** `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`.
- **Cambiar `sesgo` o usar `kernel.T`:** subir `sesgo` baja la exigencia de ReLU (pasa más ruido); `kernel.T` gira el detector 90° a bordes horizontales.

---

## 4. Diseño e implementación del modelo CNN (PyTorch y TensorFlow) (30 %)

### La idea en cristiano
1. **Preprocesamiento (`preparar_datos`, Celda 34):** **NO aplanamos** (la CNN necesita el cubo 3D), dividimos entre `255.0` en `float32` (cero fuga), partimos 90/10 estratificado (`45k/5k/10k` en CIFAR; `65 931/7 326/26 032` en SVHN), sacamos one-hot solo para Keras y copia contigua **NCHW** (`transpose(0, 3, 1, 2)`) solo para PyTorch.
2. **Por qué esta arquitectura en pirámide (`32 → 64 → 128`):**
   - Cada `MaxPool(2)` divide alto y ancho entre 2: `32 → 16 → 8 → 4` (un 4.º bloque dejaría un diminuto `2×2`).
   - Mientras el mapa se achica, duplicamos los filtros (`32 → 64 → 128`) para ir de bordes simples a texturas y partes del objeto.
   - **Dónde viven los pesos (deducido contando perillas):** las 3 convoluciones juntas solo usan **`93 248` pesos (26.1 %)** gracias a los **pesos compartidos**, mientras la sola capa densa `2 048 → 128` se come **`262 272` pesos (73.5 %)**! Por eso ponemos `Dropout(0.5)` fuerte en la densa y `Dropout(0.25)` suave en las convoluciones.

| Capa | Salida Keras (NHWC) | Salida PyTorch (NCHW) | Cálculo *(entrada × filtro + 1 sesgo)* | Parámetros |
|---|---|---|---|---:|
| Entrada | `(32, 32, 3)` | `(3, 32, 32)` | — | 0 |
| Bloque 1 (`Conv 32 + Pool + Drop 0.25`) | `(16, 16, 32)` | `(32, 16, 16)` | $(3\cdot 3\cdot 3 + 1)\cdot 32$ | 896 |
| Bloque 2 (`Conv 64 + Pool + Drop 0.25`) | `(8, 8, 64)` | `(64, 8, 8)` | $(3\cdot 3\cdot 32 + 1)\cdot 64$ | 18 496 |
| Bloque 3 (`Conv 128 + Pool + Drop 0.25`) | `(4, 4, 128)` | `(128, 4, 4)` | $(3\cdot 3\cdot 64 + 1)\cdot 128$ | 73 856 |
| `Flatten` | `(2048,)` | `(2048,)` | $128 \times 4 \times 4$ | 0 |
| `Dense / Linear 128` (+ `Drop 0.5`) | `(128,)` | `(128,)` | $(2048 + 1)\cdot 128$ | **262 272** |
| `Dense / Linear 10` | `(10,)` | `(10,)` | $(128 + 1)\cdot 10$ | 1 290 |
| **Total** | | | Conv `26.1 %` · Densas `73.9 %` | **356 810** |

> [!TIP] Cómo deducirlo si te quedas en blanco (Keras vs PyTorch en CNN)
> 1. **Ejes:** Keras NHWC vs PyTorch NCHW.
> 2. **Tamaños:** Keras calcula `2 048` solo tras `Flatten`; en PyTorch escribes a mano `nn.Linear(128 * 4 * 4, 128)` y `padding=1` (que equivale a `"same"` con `K=3`).
> 3. **Salida:** Keras lleva `Softmax` + `categorical_crossentropy`; PyTorch saca **logits** + `nn.CrossEntropyLoss`.
> 4. **¿Por qué `predecir_pytorch` va de 1 000 en 1 000?** Porque meter las `26 032` fotos de prueba de SVHN de golpe crearía ~3.4 GB solo en `conv1`.
> 5. **¿Por qué Keras fue ~3× más rápido en CPU (`185 s` vs `582 s`)?** Compila en grafo (`tf.function`) + usa Intel `oneDNN`, mientras `DataLoader` de PyTorch arma lotes muestra a muestra en Python.

### Dónde mostrarlo
- **Notebook:** Celdas 34, 36, 38, 40, 42 (Keras), 44–45, 47, 49 (PyTorch) y 51 (guardado). · **Informe:** §3.

### Código clave explicado sin jerga
```python
# Celda 34 (#17) — preparar_datos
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
    datos["X_train_nchw"] = np.ascontiguousarray(X_train.transpose(0, 3, 1, 2))
    datos["X_val_nchw"] = np.ascontiguousarray(X_val.transpose(0, 3, 1, 2))
    datos["X_prueba_nchw"] = np.ascontiguousarray(X_prueba.transpose(0, 3, 1, 2))
    return datos
```
```python
# Celda 38 (#19) — CNN Keras
def crear_cnn_keras(dropout_conv, dropout_densa):
    modelo = keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=2), layers.Dropout(dropout_conv),
        layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=2), layers.Dropout(dropout_conv),
        layers.Conv2D(128, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=2), layers.Dropout(dropout_conv),
        layers.Flatten(),
        layers.Dense(128, activation="relu"), layers.Dropout(dropout_densa),
        layers.Dense(NUMERO_CLASES, activation="softmax"),
    ])
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE),
                   loss="categorical_crossentropy", metrics=["accuracy"])
    return modelo
```
```python
# Celdas 44–45 (#22–#23) — RedCNN e inferencia por lotes en PyTorch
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
        x = self.dropout_conv(self.pool(self.relu(self.conv1(x))))    # 32 -> 16
        x = self.dropout_conv(self.pool(self.relu(self.conv2(x))))    # 16 -> 8
        x = self.dropout_conv(self.pool(self.relu(self.conv3(x))))    # 8 -> 4
        x = self.aplanar(x)
        x = self.dropout_densa(self.relu(self.densa(x)))
        return self.salida(x)                  # logits sin Softmax

    def predecir_probabilidades(self, x):
        return torch.softmax(self.forward(x), dim=1)

def predecir_pytorch(modelo, X_nchw):
    modelo.eval()
    probabilidades = []
    with torch.no_grad():
        for inicio in range(0, len(X_nchw), 1000):
            lote = torch.from_numpy(X_nchw[inicio:inicio + 1000])
            probabilidades.append(modelo.predecir_probabilidades(lote).numpy())
    return np.concatenate(probabilidades)
```

### ¿Qué pasa si cambiamos esto en vivo?
- **Cambiar `padding=1` a `padding=0` (`valid`) en `RedCNN`:** `32→30→15→13→6→4→2` → `Flatten` saca `128 * 2 * 2 = 512`, y `nn.Linear(128 * 4 * 4, 128)` falla (`mat1 and mat2 shapes cannot be multiplied`). Con `K=5` y `same`, en PyTorch va `padding=2`.
- **Cambiar filtros de `conv3` (`128 → 256`) o quitar 1 `MaxPool`:** en PyTorch hay que actualizar `nn.Linear(256 * 4 * 4, 128)` o `128 * 8 * 8`; Keras lo recalcula solo.
- **Pasar NHWC a PyTorch:** error inmediato `expected input[...] to have 3 channels, but got 32 channels instead`.
- **Poner `torch.softmax` en `forward()` con `CrossEntropyLoss`:** doble softmax silencioso que hunde la accuracy.
- **Quitar el bucle de `1 000` en `predecir_pytorch` sobre SVHN:** pico de ~3.4 GB solo en `conv1`.

---

## 5. Validación y análisis de resultados (15 %)

### La idea en cristiano
1. **Por qué en las 4 gráficas la curva de validación sale arriba de entrenamiento:** igual que en P3, **no es fuga**: en train el Dropout (`0.25` + `0.5`) está prendido y promediado; al evaluar train **sin Dropout** (Celda 55), train siempre queda por encima (brecha `4.8–5.9` pts en CIFAR-10 y `1.9–2.0` pts en SVHN).
2. **Convergencia distinta en los dos datasets:**
   - **CIFAR-10** todavía estaba bajando `val_loss` en épocas `14–15` (aún tenía margen con más épocas + Early Stopping).
   - **SVHN** ya había convergido cómodo desde la época `~9` en `~0.91`. En época 1 PyTorch arrancó más bajo (`23.3 %` vs `43.6 %`) por usar inicialización Kaiming vs Glorot de Keras, pero a la época 3 ya empataban.
3. **Errores con sentido (lo que ya nos había avisado la EDA):**
   - **CIFAR-10 (`2 532` fallos en Keras):** vehículos súper bien (*Automóvil* `0.875`, *Barco* `0.862`, *Camión* `0.840`); animales difíciles (***Gato* `0.570`**, *Perro* `0.617`, *Pájaro* `0.625`, *Ciervo* `0.691`). Confusión #1: **`Perro → Gato (290)`** (29 % de los perros; ante la duda dice Gato), seguida de `Pájaro → Ciervo (106)`, `Pájaro → Gato (95)`, `Gato → Perro (94)`, `Pájaro → Rana (88)`, `Automóvil → Camión (81)` — más barcos en agua verde confundidos con rana.
   - **SVHN (`2 124` fallos en Keras):** `F1 macro (0.9098) < F1 weighted (0.9183)` por el desbalance: brillan **`1` (`0.941`) y `2` (`0.947`)** y caen **`9` (`0.862`), `8` (`0.875`), `6` (`0.887`)**. Confusiones por forma (`3→9: 110`, `5→3: 86`, `8→6: 80`) y tirón hacia la clase mayoritaria `"1"` (`4→1: 83`, `3→1: 83`, `7→1: 79`).
4. **Espiar dentro de la caja negra (Celda 66):** los 32 filtros `3×3×3` de `Conv1` aprendieron detectores de bordes y colores parecidos a nuestra Fase 2 manual (incluso 1 filtro muerto tras ReLU).

### Qué responder con tus datos reales

| Dataset | Framework | Tiempo CPU | Train* (sin Drop.) | Val final | Brecha | `val_loss` mín. (ép.) | **Test acc.** | **F1 macro test** | F1 weighted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CIFAR-10** | Keras | `185.1 s` | `0.8011` | `0.7418` | `0.0593` | `0.7153` (14) | **`0.7468`** | **`0.7475`** | `0.7475` |
| **CIFAR-10** | PyTorch | `581.9 s` | `0.7842` | `0.7360` | `0.0482` | `0.7376` (15) | `0.7402` | `0.7405` | `0.7405` |
| **SVHN** | Keras | `327.8 s` | `0.9339` | `0.9139` | `0.0200` | `0.2836` (13) | **`0.9184`** | **`0.9098`** | `0.9183` |
| **SVHN** | PyTorch | `892.2 s` | `0.9240` | `0.9053` | `0.0187` | `0.3145` (14) | `0.9066` | `0.8968` | `0.9064` |

| Arquitectura en CIFAR-10 (Keras, 15 ép.) | Parámetros | Tiempo | Train* | Val final | Brecha | `val_loss` mín. → final | Diagnóstico |
|---|---:|---:|---:|---:|---:|---|---|
| **DNN densa (Práctica 3: 256–128)** | `820 874` | `35.9 s` | `0.4367` | `0.4146` | `0.0221` | `1.6867` (15) → `1.6867` | **[[subajuste]]** (`2.3×` pesos, `-33` pts) |
| **CNN sin Dropout** | `356 810` | `203.3 s` | `0.8735` | `0.7178` | **`0.1557`** | `0.7941` (7) → **`1.0208`** | **[[sobreajuste]]** desde ép. 7 |
| **CNN propuesta (Dropout 0.25/0.5)** | `356 810` | `185.1 s` | `0.8011` | **`0.7418`** | `0.0593` | **`0.7153`** (14) → **`0.7194`** | **Mejor generalización** |

- **Acuerdo Keras vs PyTorch (Celda 72):** `82.12 %` en CIFAR-10 y `93.47 %` en SVHN.

### Código clave explicado sin jerga
```python
# Celda 55 (#28) — Brecha justa con Dropout apagado
exactitud_keras_cifar = cnn_keras_cifar.evaluate(datos_cifar["X_train"], datos_cifar["y_train_one_hot"],
                                                 batch_size=1000, verbose=0)[1]
# Celda 66 (#34) — Filtros aprendidos + mapas de características
pesos_conv1, sesgos_conv1 = cnn_keras_cifar.layers[0].get_weights()   # (3, 3, 3, 32)
kernel_aprendido = (k - k.min()) / (k.max() - k.min())                # reescalar [0,1] porque hay pesos negativos
extractor = keras.Model(inputs=cnn_keras_cifar.inputs, outputs=cnn_keras_cifar.layers[0].output)
mapas = extractor.predict(datos_cifar["X_prueba"][0:1], verbose=0)[0] # [0:1] mantiene eje de lote
```
- **Ensamble gratis en vivo:** promediar `((probabilidades_keras_cifar + probabilidades_pytorch_cifar) / 2).argmax(axis=1)` suele subir `~+1–2 %` en CIFAR-10 y `~+0.5–1 %` en SVHN sin reentrenar.
- **Trampa al editar Celda 68:** si añades una 4.ª arquitectura, añade también un 4.º color en Celda 69 o lanza `IndexError`.

---

## 6. Reporte y conclusiones (10 %)

### Los 6 puntos de cierre (Celda 74 e Informe §6)
1. **Selección y EDA:** CIFAR-10 y SVHN comparten `32×32×3` y contrastan objetos balanceados vs dígitos desbalanceados; la EDA anticipó sesgo de fondo y sesgo al `"1"`.
2. **Convolución manual:** error `0.0` vs TF y PyTorch; los 32 filtros de `Conv1` aprenden bordes y color como en la Fase 2.
3. **CNN vs DNN y Dropout:** CNN (`356 810` pesos) logra **`74.7 %` CIFAR / `91.8 %` SVHN**, aplastando en **`+33` pts** a la DNN (`820 874` pesos, `41.5 %`); Dropout recorta brecha de `15.6` a `5.9` pts.
4. **Keras vs PyTorch:** empate en calidad (`0.747` vs `0.740`; `0.918` vs `0.907`), pero Keras es `≈ 3×` más rápido en CPU por `tf.function` + `oneDNN`.
5. **Validación honesta:** `Δ ≤ 0.5` pts entre val y test; en SVHN, F1 macro expone la caída en `6, 8, 9`.
6. **Mejoras propuestas:** más épocas + [[early-stopping]] en CIFAR-10, `BatchNormalization` + bloques `Conv-Conv-Pool`, [[aumento-de-datos]] (*flip* horizontal **SÍ en CIFAR-10, NUNCA en SVHN** porque voltear un `2, 5, 6, 9` lo arruina!), [[pesos-de-clase]] en SVHN y [[transfer-learning]] (ResNet/MobileNet `> 90 %`).

- **Artefactos guardados en `salidas/`:** `cnn_keras_cifar10.keras`, `cnn_keras_svhn.keras`, `cnn_pytorch_cifar10.pt`, `cnn_pytorch_svhn.pt`, `historial_*.csv`, `metricas_prueba.csv`, `comparacion_arquitecturas.csv`, y `informe/informe_practica4.pdf`.

---

## Banco rápido de preguntas trampa y tip de ejecución en vivo

1. **¿Por qué `6 × 6` en Fase 2 y no `5 × 5`?** → Con `5×5` sale `3×3` y el MaxPool `2×2` tira 1 fila y 1 columna dejando `1×1`; con `6×6` es exacto (`6×6 → 4×4 → 2×2`).
2. **¿Por qué `transpose(0, 2, 3, 1)` y no `reshape`?** → `transpose` reordena ejes respetando cada píxel RGB; `reshape` rebana bytes en fila y destruye la imagen en silencio.
3. **¿Por qué la CNN tiene menos de la mitad de parámetros que la DNN (`356 810` vs `820 874`) y saca `+33` pts más?** → Pesos compartidos + localidad 2D: cada filtro `3×3×3` reutiliza solo 27 pesos en toda la foto en vez de aprender pesos sueltos para 3 072 píxeles aplanados.
4. **¿Qué pasa si cambias `padding=1` por `padding=0` en `RedCNN`?** → El mapa acaba `2×2` (`512`) y `nn.Linear(128 * 4 * 4, 128)` falla por dimensiones.
5. **¿Por qué val sale arriba de train en las 4 curvas?** → Dropout prendido en train y apagado en val; sin Dropout (Celda 55), train sí gana (`0.801` vs `0.742`; `0.934` vs `0.914`).
6. **¿Por qué en SVHN `F1 macro < F1 weighted` y en CIFAR-10 son iguales?** → CIFAR está balanceado exacto; en SVHN el desbalance `2.98 : 1` hace que `1` y `2` suban weighted mientras macro expone `9` (`0.862`), `8` (`0.875`), `6` (`0.887`).
7. **¿Por qué PyTorch tardó el triple que Keras en CPU?** → En convoluciones pesadas Keras compila grafo (`tf.function`) + `oneDNN`, mientras `DataLoader` de PyTorch itera muestra a muestra en Python. En GPU se emparejan.
8. **¿Por qué NO usar *horizontal flip* en SVHN?** → Un perro o avión volteado sigue siendo igual; un dígito (`2, 3, 4, 5, 6, 7, 9`) volteado se vuelve ilegible o cambia de clase.

### Tip de supervivencia en vivo (evitar ~40 min de CPU)
- **Fase 2 (Celdas 23–32)** corre entera en **`< 2 s`** → ideal para editar `kernel`, `sesgo`, `padding` o `paso` en vivo.
- Para revisar curvas, matrices, errores y filtros sin reentrenar, corre **Celdas 2, 4, 34, 36, 44, 45** y recarga desde `salidas/`:
```python
cnn_keras_cifar = keras.models.load_model("salidas/cnn_keras_cifar10.keras")
cnn_keras_svhn = keras.models.load_model("salidas/cnn_keras_svhn.keras")
cnn_pytorch_cifar = RedCNN(DROPOUT_CONV, DROPOUT_DENSA)
cnn_pytorch_cifar.load_state_dict(torch.load("salidas/cnn_pytorch_cifar10.pt", weights_only=True)); cnn_pytorch_cifar.eval()
cnn_pytorch_svhn = RedCNN(DROPOUT_CONV, DROPOUT_DENSA)
cnn_pytorch_svhn.load_state_dict(torch.load("salidas/cnn_pytorch_svhn.pt", weights_only=True)); cnn_pytorch_svhn.eval()
historial_keras_cifar = pd.read_csv("salidas/historial_keras_cifar10.csv", index_col="epoca").to_dict(orient="list")
historial_keras_svhn = pd.read_csv("salidas/historial_keras_svhn.csv", index_col="epoca").to_dict(orient="list")
historial_pytorch_cifar = pd.read_csv("salidas/historial_pytorch_cifar10.csv", index_col="epoca").to_dict(orient="list")
historial_pytorch_svhn = pd.read_csv("salidas/historial_pytorch_svhn.csv", index_col="epoca").to_dict(orient="list")
```
- Si pide reentrenar un cambio en vivo, hazlo en **CIFAR-10 con Keras** bajando `EPOCAS = 3` (`~35 s` en CPU).
