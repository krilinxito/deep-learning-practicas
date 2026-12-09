---
titulo: Guía de defensa y revisión — Práctica 3
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica3
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, imagenes-como-datos, normalizacion-min-max, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, red-neuronal, mlp, funciones-de-activacion, dropout, regularizacion-l2, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, tensorflow-keras, pytorch, curvas-de-aprendizaje, early-stopping, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste, validacion-cruzada, cnn, histograma-y-boxplot, media, gradiente-desvaneciente, valores-faltantes]
---

# Guía de defensa y revisión — Práctica 3: Red neuronal profunda (DNN) en TensorFlow y PyTorch (Fashion-MNIST)

> **Referencias de esta práctica:**
> - [[practica3/GUIA_DUMMIES|Guía conceptual completa]] (teoría en cristiano)
> - [[practica3/GUIA_CODIGO|Guía línea por línea completa]] (las 25 celdas de código comentadas)
> - Notebook ejecutable: `practica3_fashion_mnist.ipynb` (47 celdas: 22 Markdown + 25 código)
> - Informe entregado: `informe/informe_practica3.pdf`

---

## La película completa en 1 minuto (para no memorizar nada)

Aquí pasamos de tablas pequeñas en scikit-learn a **imágenes reales y Deep Learning de verdad** en **dos frameworks en paralelo**: [[tensorflow-keras|TensorFlow/Keras]] y [[pytorch|PyTorch]].
1. **El dataset (Fashion-MNIST):** 70 000 fotos `28 × 28` en grises de 10 prendas (perfectamente balanceado: 10 % exacto cada clase, 0 nulos, 0 duplicados, 0 fuga train/test). Elegimos Fashion-MNIST en vez de MNIST clásico porque los dígitos ya están demasiado fáciles (`>98 %`), mientras que prendas parecidas (`Camisa`, `Suéter`, `Abrigo`, `Camiseta`) sí dejan ver errores reales y sobreajuste.
2. **La EDA te spoilea el final antes de entrenar:** al promediar las 6 000 fotos de cada prenda, `Pantalón` y `Bolso` tienen siluetas inconfundibles (y luego sacan F1 `> 0.97`), mientras las 4 prendas de torso se ven casi como la misma mancha (y efectivamente acaparan el Top 6 de confusiones, con `Camisa` en F1 `0.703`).
3. **Preparación limpia y sin fuga:** aplanamos cada foto `28×28 → 784`, dividimos entre `255.0` (en `float32`) para dejar píxeles en `[0, 1]` (cero fuga porque `0` y `255` son límites fijos, no estadísticas), y partimos en **50 000 train / 10 000 val / 10 000 test**.
4. **Misma red (`235 146` parámetros) en dos estilos:** `784 → 256 (ReLU, Drop 0.3) → 128 (ReLU, Drop 0.3) → 10`.
   - **Keras** = auto automático (~20 líneas, `Softmax` en la última capa, etiquetas one-hot, `.fit()` hace todo).
   - **PyTorch** = auto manual (~70 líneas, `forward()` saca **logits** sin Softmax, etiquetas enteras `.long()`, bucle explícito de 5 pasos + `eval()` + `no_grad()`).
   - **Resultado:** empate técnico (**`88.28 %`** Keras en `42.0 s` vs **`88.54 %`** PyTorch en `37.6 s`, **93.92 %** de acuerdo).
5. **El experimento de 5 arquitecturas:** demuestra dos lecciones de oro: (1) sin Dropout, la red sobreajusta desde la época 5–7 (lo delata **`val_loss`** disparándose a `0.395`, aunque `val_accuracy` parezca estable); (2) más que duplicar parámetros (`235k → 567k`) solo suma `+0.1` puntos porque aplanar `28×28` destruye la geometría 2D → prepara el terreno para las **CNN** de la Práctica 4.

---

## Ficha rápida para el formulario y mapa de navegación

### Datos clave de la práctica
| Campo | Valor exacto |
|---|---|
| **Dataset** | **Fashion-MNIST** (Zalando Research), `torchvision.datasets.FashionMNIST` |
| **Tamaño y formato** | 70 000 imágenes `28 × 28` grises (`uint8`, `0–255`), 10 clases balanceadas (60k train + 10k test) |
| **Tipo de problema** | [[aprendizaje-supervisado]] — [[clasificacion]] multiclase (10 prendas) |
| **Partición usada** | *Hold-out* estratificado (`SEMILLA = 42`): **50 000 train / 10 000 val / 10 000 test** |
| **Arquitectura DNN** | `Entrada(784) → Dense(256, ReLU) → Dropout(0.3) → Dense(128, ReLU) → Dropout(0.3) → Dense(10, Softmax)` (**235 146 parámetros**) |
| **Entrenamiento** | [[optimizador-adam\|Adam]] (`lr = 0.001`), entropía cruzada, **20 épocas**, lotes de **128** (391 pasos/época), CPU |
| **Resultado Keras** | Val acc `0.8963` (`val_loss` mín `0.2909`, ép. 16) · **Test acc `0.8828` / F1 macro `0.8824`** · `42.0 s` |
| **Resultado PyTorch** | Val acc `0.8998` (`val_loss` mín `0.2821`, ép. 19) · **Test acc `0.8854` / F1 macro `0.8848`** · `37.6 s` |
| **Acuerdo entre frameworks** | **93.92 %** de predicciones idénticas en las 10 000 fotos de prueba |
| **Peor / Mejores clases** | Peor: **Camisa** (F1 `0.703`) · Mejores: **Pantalón** (`0.979–0.981`), **Bolso** (`0.974–0.975`), **Sandalia** (`0.971–0.973`) |

### Tabla resumen de la rúbrica oficial (Práctica 3)
| # | Criterio de la rúbrica | Peso | Celdas del notebook | Sección del informe (`informe_practica3.pdf`) |
|---|---|---|---|---|
| **1** | Selección adecuada del dataset | **15 %** | Celdas 1–4 (Código #1–#2) | Sección 1 (*Dataset y análisis exploratorio*) |
| **2** | Exploración y análisis inicial de los datos | **25 %** | Celdas 5–17 (Código #3–#9) | Sección 1 (*Dataset y análisis exploratorio*) |
| **3** | Diseño e implementación del modelo DNN (PyTorch y TensorFlow) | **30 %** | Celdas 18–30 (Código #10–#17) | Sección 2 (*Preprocesamiento y arquitectura DNN*) |
| **4** | Validación y análisis de resultados | **20 %** | Celdas 31–46 (Código #18–#25) | Secciones 3 y 4 (*Resultados* y *Análisis*) |
| **5** | Reporte y conclusiones | **10 %** | Celda 47 + `informe_practica3.pdf` + `salidas/` | Sección 5 (*Conclusiones y mejoras*) |

### Mapa rápido de navegación ("¿Dónde haces X?")
| Si el profesor pregunta "¿dónde...?" | Celda (Código #) | Variables / funciones clave | Salida generada |
|---|---|---|---|
| Configuras entorno, `os.environ` y semillas | **Celda 2** (#1) | `SEMILLA = 42`, `keras.utils.set_random_seed`, `torch.manual_seed` | Crea `salidas/` |
| Descargas y cargas Fashion-MNIST | **Celda 4** (#2) | `datasets.FashionMNIST`, `imagenes_entrenamiento`, `nombres_clases` | `datos/FashionMNIST/raw/` |
| Revisas shapes, `uint8` y rango `0–255` | **Celda 6** (#3) | `.shape`, `.dtype`, `.min()`, `.max()`, `np.unique` | Consola |
| Muestras galería 3 × 10 | **Celda 8** (#4) | `np.where`, `plt.imshow(..., cmap="gray")` | Galería 3×10 |
| Compruebas balanceo de clases | **Celdas 10–11** (#5–#6) | `np.bincount`, `tabla_clases` | Tabla + barras |
| Analizas intensidades e imágenes promedio | **Celdas 13–14** (#7–#8) | `frecuencia_valores`, `plt.yscale("log")`, `.mean(axis=0)` | Histograma log + 10 siluetas |
| Auditas duplicados, ruido y fuga train/test | **Celda 16** (#9) | `np.unique(..., axis=0)`, `etiquetas_por_grupo`, `.tobytes()` | `0` duplicados, `0` fuga |
| Aplanas, normalizas `/ 255.0`, split val y one-hot | **Celda 19** (#10) | `PIXELES = 784`, `X_train`, `X_val`, `train_test_split`, `to_categorical` | `(50000, 784)` `float32` |
| Fijas hiperparámetros comunes | **Celda 21** (#11) | `EPOCAS = 20`, `TAMANO_LOTE = 128`, `TASA_DROPOUT = 0.3`, `TASA_APRENDIZAJE = 0.001` | — |
| Defines, compilas y entrenas Keras | **Celdas 23–24** (#12–#13) | `modelo_keras`, `.compile()`, `.summary()`, `historial_keras`, `tiempo_keras` | 235 146 params, `42.0 s` |
| Defines `RedDNN` en PyTorch (`nn.Module`) | **Celda 26** (#14) | `class RedDNN(nn.Module)`, `forward`, `predecir_probabilidades`, `nn.CrossEntropyLoss` | 235 146 params |
| Armas `DataLoader` y bucle manual (5 pasos) | **Celdas 27–28** (#15–#16) | `TensorDataset`, `DataLoader`, `entrenar_una_epoca`, `evaluar_pytorch`, `historial_pytorch` | `37.6 s` |
| Guardas modelos e historiales en disco | **Celda 30** (#17) | `modelo_keras.save`, `torch.save(modelo_pytorch.state_dict(), ...)` | `salidas/modelo_*.keras/.pt`, `historial_*.csv` |
| Graficas curvas de pérdida/acc + mejor época | **Celda 32** (#18) | `graficar_curvas`, `np.argmin(historial["val_loss"]) + 1` | Panel 2×2 |
| Evalúas en prueba + `classification_report` | **Celda 35** (#19) | `probabilidades_keras`, `probabilidades_pytorch`, `classification_report` | Test acc `0.883` / `0.885` |
| Matrices de confusión, Top 6 y 16 errores | **Celdas 36–38** (#20–#22) | `ConfusionMatrixDisplay`, `matriz_keras`, `confusiones`, `errores` | Matrices 10×10 + galería 2×8 |
| Comparas 5 arquitecturas (capacidad y Dropout) | **Celdas 41–42** (#23–#24) | `crear_modelo_keras`, `arquitecturas`, `modelo.evaluate`, `tabla_arquitecturas` | `salidas/comparacion_arquitecturas.csv` |
| Comparas Keras vs PyTorch (% coincidencia) | **Celda 45** (#25) | `coincidencia`, `tabla_frameworks` | `93.92 %` acuerdo |
| Conclusiones y mejoras | **Celda 47** (MD) | — | `informe/informe_practica3.pdf` §5 |

---

## 1. Selección adecuada del dataset (15 %)

### La idea en cristiano
MNIST de dígitos (`0–9`) es tan fácil que una red básica ya pasa del `98 %` y casi no tienes nada interesante que diagnosticar. **Fashion-MNIST** mantiene el mismo tamaño liviano (`28 × 28`, 1 canal, 10 clases), pero las prendas de vestir se confunden de verdad entre sí, así que sirve perfecto para ver sobreajuste, Dropout y matrices de confusión con chicha. Lo cargamos con `torchvision` y lo convertimos a `.numpy()` para alimentar exactamente los mismos datos a Keras y a PyTorch.

> [!TIP] Cómo deducirlo si te quedas en blanco
> Dos reglas de arranque de la Celda 2: (1) `os.environ[...]` va **antes** de `import tensorflow` porque TF lo lee al importarse; (2) hay que fijar **dos** semillas (`keras.utils.set_random_seed` y `torch.manual_seed`) porque PyTorch tiene su propio generador aparte.

### Qué responder con tus datos reales
- **70 000 fotos** (`60 000` train + `10 000` test), `28 × 28` grises, 10 clases: `Camiseta`, `Pantalón`, `Suéter`, `Vestido`, `Abrigo`, `Sandalia`, `Camisa`, `Zapatilla`, `Bolso`, `Botín`.
- [[aprendizaje-supervisado]], [[clasificacion]] multiclase.

### Dónde mostrarlo
- **Notebook:** Celda 3 (justificación), Celda 2 (entorno/semillas) y Celda 4 (carga).
- **Informe:** Sección 1.

### Código clave explicado sin jerga
```python
# Celda 2 (Código #1)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"     # oculta mensajes informativos de TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"    # resultados reproducibles en CPU
...
SEMILLA = 42
keras.utils.set_random_seed(SEMILLA)   # semillas de Python, NumPy y TensorFlow
torch.manual_seed(SEMILLA)

# Celda 4 (Código #2)
datos_entrenamiento = datasets.FashionMNIST(root="datos", train=True, download=True)
datos_prueba = datasets.FashionMNIST(root="datos", train=False, download=True)

imagenes_entrenamiento = datos_entrenamiento.data.numpy()
etiquetas_entrenamiento = datos_entrenamiento.targets.numpy()
imagenes_prueba = datos_prueba.data.numpy()
etiquetas_prueba = datos_prueba.targets.numpy()

nombres_clases = ["Camiseta", "Pantalón", "Suéter", "Vestido", "Abrigo",
                  "Sandalia", "Camisa", "Zapatilla", "Bolso", "Botín"]
```

> Detalle completo en [[practica3/GUIA_CODIGO|Guía de código (Celdas #1–#2)]].

### ¿Qué pasa si cambiamos esto en vivo?
- **Cambiar a MNIST clásico en Celda 4:** sustituir `datasets.FashionMNIST` por `datasets.MNIST` y `nombres_clases = [str(i) for i in range(10)]`. Corre todo igual y sube `> 98 %`.
- **Mover `os.environ[...]` debajo de `import tensorflow`:** no hace nada porque TF ya se importó.
- **Poner `download=False` sin la carpeta `datos/`:** `RuntimeError: Dataset not found`.
- **Desordenar `nombres_clases`:** las redes entrenan igual (solo ven `0..9`), pero todas las gráficas y reportes pondrán nombres cambiados.

---

## 2. Exploración y análisis inicial de los datos (25 %)

### La idea en cristiano
Hicimos 4 chequeos rápidos que te dan toda la foto del dataset:
1. **¿Qué hay adentro?** Fotos `uint8` (`0` = negro/fondo a `255` = blanco), `0` nulos y **balanceo perfecto** (`6 000` train y `1 000` test por clase = `10.0 %` cada una). Como está balanceado, aquí **accuracy sí sirve** (a diferencia de Pokémon).
2. **¿Cómo se reparten los píxeles?** Más de la mitad (**50.21 %**) son `0` (fondo negro); la [[media]] es `72.94` (desde `34.9` en Sandalia hasta `98.3` en Abrigo). Usamos escala logarítmica en el histograma porque si no la barra de 23.6 millones de ceros aplasta todo lo demás.
3. **El truco de las "fotos fantasma" (imágenes promedio, Celda 14):** promediar las 6 000 fotos de cada prenda revela de golpe qué clases se van a confundir antes siquiera de entrenar: las 4 prendas de torso (`Camiseta`, `Suéter`, `Abrigo`, `Camisa`) tienen casi la misma mancha; `Pantalón` y `Bolso` tienen silueta única.
4. **Auditoría anti-trampa (Celda 16):** convertimos cada foto en `bytes` inmutables (`.tobytes()`) para buscar en un `set()` en ~0.2 s → **`0` duplicados exactos**, **`0` etiquetas contradictorias** y **`0` fuga train/test**. El techo de precisión viene de la **ambigüedad visual** en `28 × 28` grises, no de datos sucios.

> [!TIP] Cómo deducirlo si te quedas en blanco
> ¿Por qué usamos `.tobytes()` en un `set()`? Porque un array NumPy es mutable y Python no deja meterlo en un `set()` (`unhashable`). Pasarlo a `bytes` lo congela y cambia 600 millones de comparaciones lentas por búsquedas instantáneas $O(1)$.

### Dónde mostrarlo
- **Notebook:** Celdas 6, 8, 10, 11, 13, 14 y 16 (Código #3–#9).
- **Informe:** Sección 1.

### Código clave explicado sin jerga
```python
# Celda 13 (Código #7) — Histograma de 47 millones de píxeles
frecuencia_valores = np.bincount(imagenes_entrenamiento.ravel(), minlength=256)
porcentaje_ceros = frecuencia_valores[0] / imagenes_entrenamiento.size * 100
plt.bar(range(256), frecuencia_valores, color=COLOR_AZUL, width=1.0)
plt.yscale("log")

# Celda 14 (Código #8) — Imagen promedio por clase
for clase in range(10):
    imagen_promedio = imagenes_entrenamiento[etiquetas_entrenamiento == clase].mean(axis=0)
    plt.subplot(1, 10, clase + 1)
    plt.imshow(imagen_promedio, cmap="gray")

# Celda 16 (Código #9) — Duplicados y fuga train/test
imagenes_planas_entrenamiento = imagenes_entrenamiento.reshape(len(imagenes_entrenamiento), -1)
unicas, grupo_de_cada_imagen, repeticiones = np.unique(
    imagenes_planas_entrenamiento, axis=0, return_inverse=True, return_counts=True
)
huellas_entrenamiento = set()
for imagen in imagenes_entrenamiento:
    huellas_entrenamiento.add(imagen.tobytes())
repetidas_en_prueba = 0
for imagen in imagenes_prueba:
    if imagen.tobytes() in huellas_entrenamiento:
        repetidas_en_prueba = repetidas_en_prueba + 1
```
- `np.bincount(imagenes_entrenamiento.ravel(), minlength=256)`: aplana los 47 millones de píxeles y cuenta cuántos hay de cada tono `0..255` muchísimo más rápido que `plt.hist`.
- `.mean(axis=0)`: aplasta las 6 000 fotos dejando una sola imagen `(28, 28)`.

> Detalle completo en [[practica3/GUIA_CODIGO|Guía de código (Celdas #3–#9)]].

### ¿Qué pasa si cambiamos esto en vivo?
- **Quitar `plt.yscale("log")` (Celda 13):** la barra del `0` se dispara a 23.6M y los tonos `1..255` quedan invisibles contra el piso.
- **Quitar `axis=0` en `.mean()` (Celda 14) o en `np.unique()` (Celda 16):** `.mean()` devuelve un número suelto (rompe `imshow`); `np.unique()` devuelve los 256 tonos de gris en vez de fotos únicas.
- **Quitar `.tobytes()`:** `TypeError: unhashable type: 'numpy.ndarray'`.
- **Si sí hubiera habido fuga o desbalance:** deduplicar antes del split / usar F1 macro + `class_weight` (Keras) o `weight` en `CrossEntropyLoss` (PyTorch).

---

## 3. Diseño e implementación del modelo DNN (PyTorch y TensorFlow) (30 %)

### La idea en cristiano
1. **Preprocesamiento (Celda 19):**
   - **Aplanar `28×28 → 784`:** una capa densa (`Dense` / `nn.Linear`) solo acepta listas planas 1D. El precio es perder quién es vecino de quién en 2D (por eso luego las CNN ganan).
   - **Dividir entre `255.0` en `float32`:** [[normalizacion-min-max]] a `[0, 1]`. Como `0` y `255` son el piso y techo fijos de `uint8` (no medias calculadas sobre los datos), **hacerlo antes del split NO es fuga de información**. Y `float32` ahorra mitad de RAM y encaja con PyTorch.
   - **3 conjuntos:** 50 000 train / 10 000 val (estratificado) / 10 000 test intacto.
   - **Etiquetas:** one-hot (`to_categorical`) **solo para Keras** (`categorical_crossentropy`); enteros `.long()` para PyTorch (`nn.CrossEntropyLoss`).
2. **Arquitectura idéntica en ambos (`235 146` parámetros):** embudo `784 → 256 (ReLU, Drop 0.3) → 128 (ReLU, Drop 0.3) → 10`, [[optimizador-adam|Adam]] (`lr=0.001`), 20 épocas, lotes de 128 (`391` pasos/época).
   - **Conteo deducido sin memorizar** *(cada neurona recibe todas las entradas + 1 sesgo)*:
     - Capa 1: `(784 + 1) × 256 = 200 960` (85 % de la red)
     - Capa 2: `(256 + 1) × 128 = 32 896`
     - Salida: `(128 + 1) × 10 = 1 290`
     - Dropout: `0` pesos → **Total = `235 146`**.
3. **Keras vs PyTorch en una frase:** Keras es alto nivel (~20 líneas, `Softmax` dentro del modelo, `.fit()` maneja lotes/barajado/Dropout); PyTorch es explícito (~70 líneas, `forward()` saca **logits** sin Softmax porque `CrossEntropyLoss` ya lo trae adentro, y tú escribes los 5 pasos `zero_grad → forward → loss → backward → step` más `eval()` + `no_grad()`).

> [!TIP] Cómo deducirlo si te quedas en blanco
> - **¿Por qué `modelo.eval()` Y `torch.no_grad()`?** `eval()` apaga el Dropout (cambia cómo se comporta la red); `no_grad()` apaga autograd (ahorra RAM y tiempo). Son dos interruptores distintos.
> - **¿Por qué `perdida.item() * len(etiquetas)`?** `.item()` suelta el grafo de derivadas (sin fuga de RAM) y multiplicar por `len(etiquetas)` pondera bien el último lote (que tiene 80 fotos, no 128).

### Dónde mostrarlo
- **Notebook:** Celda 19 (preprocesamiento), Celda 21 (hiperparámetros), Celdas 23–24 (Keras), Celdas 26–28 (PyTorch) y Celda 30 (guardado).
- **Informe:** Sección 2.

### Código clave explicado sin jerga
```python
# Celda 19 (Código #10) — Aplanar, normalizar, split val y one-hot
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
```python
# Celdas 23–24 (Código #12–#13) — Keras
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
    X_train, y_train_one_hot, validation_data=(X_val, y_val_one_hot),
    epochs=EPOCAS, batch_size=TAMANO_LOTE, verbose=2,
)
```
```python
# Celda 26 (Código #14) — PyTorch RedDNN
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
        return self.salida(x)                  # logits; softmax va dentro de CrossEntropyLoss

    def predecir_probabilidades(self, x):
        return torch.softmax(self.forward(x), dim=1)

torch.manual_seed(SEMILLA)
modelo_pytorch = RedDNN(TASA_DROPOUT)
funcion_perdida = nn.CrossEntropyLoss()
optimizador = torch.optim.Adam(modelo_pytorch.parameters(), lr=TASA_APRENDIZAJE)
```
```python
# Celda 27 (Código #15) — DataLoader y bucle manual de 5 pasos
conjunto_train = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
conjunto_val = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).long())
cargador_train = DataLoader(conjunto_train, batch_size=TAMANO_LOTE, shuffle=True,
                            generator=torch.Generator().manual_seed(SEMILLA))
cargador_val = DataLoader(conjunto_val, batch_size=1000)

def entrenar_una_epoca(modelo, cargador):
    modelo.train()                             # prende Dropout
    perdida_total, aciertos, total = 0.0, 0, 0
    for imagenes, etiquetas in cargador:
        optimizador.zero_grad()                # 1. borra gradientes viejos
        salidas = modelo(imagenes)             # 2. forward (logits)
        perdida = funcion_perdida(salidas, etiquetas)  # 3. pérdida
        perdida.backward()                     # 4. gradientes
        optimizador.step()                     # 5. actualiza pesos
        perdida_total = perdida_total + perdida.item() * len(etiquetas)
        aciertos = aciertos + (salidas.argmax(dim=1) == etiquetas).sum().item()
        total = total + len(etiquetas)
    return perdida_total / total, aciertos / total

def evaluar_pytorch(modelo, cargador):
    modelo.eval()                              # apaga Dropout
    perdida_total, aciertos, total = 0.0, 0, 0
    with torch.no_grad():                      # apaga autograd
        for imagenes, etiquetas in cargador:
            salidas = modelo(imagenes)
            perdida_total = perdida_total + funcion_perdida(salidas, etiquetas).item() * len(etiquetas)
            aciertos = aciertos + (salidas.argmax(dim=1) == etiquetas).sum().item()
            total = total + len(etiquetas)
    return perdida_total / total, aciertos / total
```

> Detalle completo en [[practica3/GUIA_CODIGO|Guía de código (Celdas #10–#17)]].

### ¿Qué pasa si cambiamos esto en vivo?
| Prueba en vivo | Qué cambias | Qué pasa y por qué |
|---|---|---|
| **Cambiar neuronas / capa oculta** | Keras Celda 23 (`Dense`); PyTorch Celda 26 (`nn.Linear` + `forward`) | En PyTorch debes mantener encadenado `out → in` (`256→100` exige `100→10`), o falla `mat1 and mat2 shapes cannot be multiplied`. |
| **Mover `TASA_DROPOUT` o `lr` (Celda 21)** | Afecta a ambos frameworks | `Dropout=0.0` → sobreajusta desde época 7; `0.8` → subajusta. `lr=0.1` → oscila/`NaN`; `1e-6` → casi no aprende. |
| **Cambiar `ReLU` → `None`/`sigmoid`/`tanh`** | Keras Celda 23 / PyTorch Celda 26 | `None` colapsa todo a un modelo lineal (subajuste); `sigmoid`/`tanh` saturan ([[gradiente-desvaneciente]]). |
| **Pasar Keras a `sparse_categorical_crossentropy`** | Celda 23 (`loss`) **Y** Celda 24 (`y_train`/`y_val` enteros) | Si cambias solo `loss` dejando one-hot → `ValueError`. Cambiando ambos da lo mismo ahorrando RAM. |
| **Poner `Softmax` en `forward` de PyTorch** | Celda 26 | Bug silencioso de **doble softmax**: no lanza error, pero aplasta gradientes y hunde la accuracy. |
| **Borrar `zero_grad()` / `backward()` / `step()`** | Celda 27 | Sin `zero_grad()`: gradientes se acumulan y divergen; sin `backward()` o `step()`: pesos congelados (~10 % al azar). |
| **Olvidar `eval()`, `no_grad()` o `train()`** | Celda 27 o 35 | Sin `eval()`: Dropout encendido al evaluar (notas más bajas e inestables); sin `no_grad()`: más RAM/lento; sin `train()`: desde época 2 entrena sin Dropout. |
| **Quitar `/ 255.0` o `.astype("float32")`** | Celda 19 | Sin `/ 255.0`: entradas 255× grandes desestabilizan; sin `float32`: NumPy crea `float64` y **PyTorch falla** (`got Double and Float`). |

---

## 4. Validación y análisis de resultados (20 %)

### La idea en cristiano
1. **Por qué *hold-out* (50k/10k/10k) y no CV como en P2:** en P2 solo había 640 filas (muy ruidoso); aquí **10 000 fotos de validación** ya dan una medición súper estable (`≈ ±0.3` pts) sin multiplicar por 5 el tiempo de entrenamiento.
2. **El misterio de las curvas (por qué `train acc < val acc` al principio):** NO es fuga. En train, Dropout apaga 30 % de la red y promedia desde el primer lote de la época; en val se evalúa al final con el 100 % de la red. Al medir `X_train` en igualdad de condiciones (`modelo.evaluate`, Dropout apagado), train sí gana (`0.9165` vs `0.8963` → brecha real de `2.02` pts).
3. **Empate Keras vs PyTorch y la profecía cumplida de la EDA:** ambos rondan **`88.3–88.5 %`** en test (`93.92 %` de coincidencia; el `6 %` distinto sale de semillas/inicialización/barajado propios de cada librería). Y las 6 confusiones principales son **todas** entre las 4 prendas de torso que ya vimos borrosas en la EDA (`Suéter → Abrigo 133`, `Camiseta → Camisa 123`, `Camisa → Abrigo 91`, `Camisa → Camiseta 89`, `Suéter → Camisa 77`, `Camisa → Suéter 72`).
4. **La gran lección de las 5 arquitecturas:** mira cómo `512-256-128 sin Dropout` tiene `val_accuracy = 0.8955` (casi igual a nuestra propuesta `0.8963`), **pero su `val_loss` se dispara de `0.309` (ép. 5) a `0.395` (ép. 20)**. ¿Por qué? Porque cuando falla, se equivoca estando **99 % segura**, y $-\log(p)$ castiga durísimo esa soberbia. Dropout `0.3` frena eso y baja la brecha de `3.4` a `2.0` pts.

> [!TIP] Cómo deducirlo si te quedas en blanco
> ¿Por qué pasar de `235k` a `567k` parámetros solo subió `+0.0011` (`0.8963 → 0.8974`)? Porque el cuello de botella ya no es la cantidad de neuronas, sino **haber aplanado la imagen 2D en un vector 1D** (`~90 %` es el techo natural de una DNN aquí).

### Qué responder con tus datos reales

| Framework | Parámetros | Tiempo CPU | Mín. `val_loss` (ép.) | Val acc. | **Test acc.** | **F1 macro test** |
|---|---:|---:|---:|---:|---:|---:|
| TensorFlow / Keras | 235 146 | 42.0 s | 0.2909 (16) | 0.8963 | **0.8828** | **0.8824** |
| PyTorch | 235 146 | 37.6 s | 0.2821 (19) | 0.8998 | **0.8854** | **0.8848** |

- **Val vs test:** cae `~1.3` pts (`0.896–0.900 → 0.883–0.885`) porque validación guió decisiones; test es la nota honesta. Macro y weighted coinciden por el balance exacto (1 000/clase).
- **Por clase (1 172 errores de Keras):** fáciles (`≥ 0.95`): **Pantalón (`0.98`)**, **Bolso (`0.97`)**, **Sandalia (`0.97`)**, **Botín (`0.95–0.96`)**, **Zapatilla (`0.95`)**; difíciles: **Camisa (`0.703`)**, **Suéter (`0.79–0.80`)**, **Abrigo (`0.80`)**, **Camiseta (`0.83`)**.

| Arquitectura (Keras, 20 épocas) | Parámetros | Acc. train* | Acc. val | Brecha | `val_loss` mín. (ép.) | `val_loss` final |
|---|---:|---:|---:|---:|---:|---:|
| Poco profunda (64), sin Dropout | 50 890 | 0.9133 | 0.8924 | 0.0209 | 0.3143 (18) | 0.3168 |
| 256-128, sin Dropout | 235 146 | 0.9268 | 0.8927 | 0.0341 | 0.3075 (7) | **0.3522** |
| **256-128, Dropout 0.3 (propuesta)** | 235 146 | 0.9165 | 0.8963 | **0.0202** | 0.2909 (16) | **0.2957** |
| 512-256-128, sin Dropout | 567 434 | 0.9293 | 0.8955 | 0.0338 | 0.3094 (5) | **0.3950** |
| 512-256-128, Dropout 0.3 | 567 434 | 0.9181 | **0.8974** | 0.0207 | **0.2903** (16) | **0.2935** |

*\*Evaluada con `modelo.evaluate(X_train, ...)` (Dropout apagado).*

### Dónde mostrarlo
- **Notebook:** Celda 32 (curvas), Celda 35 (test + reporte), Celdas 36–38 (matrices, Top 6, 16 errores), Celdas 41–42 (5 arquitecturas) y Celda 45 (Keras vs PyTorch).
- **Informe:** Secciones 3 y 4 (Tablas 1–3, Figs. 1–4).

### Código clave explicado sin jerga
```python
# Celda 35 (Código #19) — Inferencia y chequeo de que Softmax suma 1.0
probabilidades_keras = modelo_keras.predict(X_prueba, verbose=0)
prediccion_keras = probabilidades_keras.argmax(axis=1)

modelo_pytorch.eval()
with torch.no_grad():
    probabilidades_pytorch = modelo_pytorch.predecir_probabilidades(torch.from_numpy(X_prueba)).numpy()
prediccion_pytorch = probabilidades_pytorch.argmax(axis=1)
print("Suma de probabilidades de la primera imagen -> Keras:", round(probabilidades_keras[0].sum(), 4),
      "| PyTorch:", round(probabilidades_pytorch[0].sum(), 4))
```
```python
# Celda 41 (Código #23) — Comparativa de 5 arquitecturas con brecha justa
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
        modelo = modelo_keras
        historial = historial_keras.history
    else:
        keras.utils.set_random_seed(SEMILLA)
        modelo = crear_modelo_keras(capas_ocultas, tasa_dropout)
        historial = modelo.fit(X_train, y_train_one_hot, validation_data=(X_val, y_val_one_hot),
                               epochs=EPOCAS, batch_size=TAMANO_LOTE, verbose=0).history
    historiales_arquitecturas[nombre] = historial
    perdida_train, exactitud_train = modelo.evaluate(X_train, y_train_one_hot, verbose=0)
```
- `np.argmin(historial["val_loss"]) + 1` (Celda 32): `+ 1` pasa de índice `0..19` a época `1..20`.
- `coincidencia = (prediccion_keras == prediccion_pytorch).mean()` (Celda 45): promedio de `True/False` = `93.92 %`.

> Detalle completo en [[practica3/GUIA_CODIGO|Guía de código (Celdas #18–#25)]].

### ¿Qué pasa si cambiamos esto en vivo?
- **Usar `historial["accuracy"][-1]` en vez de `modelo.evaluate(X_train, ...)` en Celda 41:** en modelos con Dropout subestima la accuracy de train (medida con 30 % apagado) y falsea la brecha frente a modelos sin Dropout.
- **Añadir una 6.ª arquitectura al diccionario (Celda 41):** hay que añadir un 6.º color en Celda 42 o lanza `IndexError`.
- **Invertir argumentos en `ConfusionMatrixDisplay.from_predictions` (Celda 36):** transpone la matriz manteniendo etiquetas viejas e invierte toda la lectura.
- **Pasar `X_prueba[indice]` a `plt.imshow` (Celda 38):** `TypeError: Invalid shape (784,)` (está aplanado; habría que usar `.reshape(28, 28)`).
- **Promediar `(probabilidades_keras + probabilidades_pytorch) / 2`:** creas un pequeño **ensamble** que suele sumar `~+0.5 %` gratis aprovechando el `6.08 %` donde discrepan.

---

## 5. Reporte y conclusiones (10 %)

### Los 4 ejes de cierre (Celda 47 e Informe §5)
1. **EDA predictiva:** dataset limpio (0 nulos, 0 duplicados, 0 fuga, 10 % exacto); las imágenes promedio predijeron las 4 prendas problemáticas antes de entrenar.
2. **Arquitectura y Dropout:** `784–256–128–10` + Dropout `0.3` logra **88.3–88.5 %** (F1 `0.882–0.885`), reduce `val_loss` final `0.352 → 0.296` y corta brecha `3.4 → 2.0` pts; subir a `567k` apenas suma `+0.1` pts por perder la estructura 2D.
3. **Keras vs PyTorch:** empate de resultados (`0.883` vs `0.885`, `93.92 %` acuerdo); Keras es ~3× más corto, PyTorch da control fino del bucle y gradientes.
4. **Validación honesta:** separar 10k val permitió diagnosticar sobreajuste en `val_loss` y elegir 20 épocas sin tocar test (evidenciando `~1.3` pts de brecha val → test).
- **Mejoras propuestas:** [[early-stopping|Early Stopping]] (`restore_best_weights=True`), `BatchNormalization` / [[regularizacion-l2|L2 (`weight_decay`)]] / scheduler, aumento de datos y pasar a **[[cnn|CNN]]** (`91–93 %+`).
- **Artefactos guardados en `salidas/`:** `modelo_keras.keras`, `modelo_pytorch.pt`, `historial_keras.csv`, `historial_pytorch.csv`, `comparacion_arquitecturas.csv` y PDF `informe/informe_practica3.pdf`.

### Modificaciones rápidas en vivo
```python
# EarlyStopping en Keras (Celda 24)
parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
# pasar callbacks=[parada] en modelo_keras.fit(...)

# L2 en PyTorch (Celda 26): weight_decay=1e-4 en torch.optim.Adam(...)
# BatchNorm en Keras (Celda 23): layers.BatchNormalization() entre Dense y Dropout
```

---

## Banco rápido de preguntas trampa y tip de ejecución en vivo

1. **¿Por qué PyTorch no tiene `nn.Softmax` en `forward()` si piden salida softmax?**
   - *Cómo decirlo:* "Porque `nn.CrossEntropyLoss()` ya integra `LogSoftmax + NLLLoss` por estabilidad numérica; ponerlo en `forward()` haría doble softmax silencioso. Al inferir sí aplicamos `torch.softmax(..., dim=1)` y verificamos que suma `1.0`."
2. **¿Por qué al principio `val_accuracy > train_accuracy`? ¿Hay fuga?**
   - *Cómo decirlo:* "No: en train el Dropout está prendido y se promedia desde el inicio de la época; en val se evalúa al final con el 100 % de la red. Al evaluar train con Dropout apagado (`evaluate`), train (`0.9165`) sí supera a val (`0.8963`)."
3. **¿Cómo sabes que `512-256-128 sin Dropout` sobreajusta si su `val_accuracy` (`0.8955`) casi iguala a la tuya (`0.8963`)?**
   - *Cómo decirlo:* "Por la `val_loss`: tocó fondo en época 5 (`0.3094`) y se disparó a `0.3950` en época 20 (brecha `0.0338` vs `0.0202`), señal de que cuando se equivoca lo hace con demasiada confianza."
4. **¿`modelo.eval()` y `torch.no_grad()` hacen lo mismo?**
   - *Cómo decirlo:* "No: `eval()` apaga Dropout/BatchNorm; `no_grad()` apaga el motor de derivadas para ahorrar RAM y tiempo. En evaluación van los dos."
5. **¿Qué pasa si borras `optimizador.zero_grad()` en PyTorch?**
   - *Cómo decirlo:* "Los gradientes se van sumando lote tras lote en vez de reiniciarse, desestabilizando los pasos."
6. **¿Dividir entre `255.0` antes del split no es fuga de información?**
   - *Cómo decirlo:* "No, porque `0` y `255` son constantes fijas del formato `uint8`, no estadísticas calculadas sobre los datos."
7. **¿Por qué Keras y PyTorch solo coinciden en `93.92 %` con la misma arquitectura y `SEMILLA = 42`?**
   - *Cómo decirlo:* "Cada framework tiene su propio generador aleatorio, inicialización de pesos, orden de lotes y máscaras de Dropout; llegan a mínimos locales distintos pero de igual calidad (`0.8828` vs `0.8854`)."
8. **¿Por qué no hiciste validación cruzada como en P2?**
   - *Cómo decirlo:* "En P2 solo había 640 filas; aquí 10 000 fotos de validación ya dan una estimación muy estable (`±0.3` pts) sin multiplicar por 5 el tiempo de entrenamiento."

### Tip de supervivencia en vivo (evitar 5 minutos de reentrenamiento)
Correr todo el notebook entrena **6 redes** (~5 min). Para mostrar pruebas, matrices o curvas en `< 3 s`, corre solo **Celdas 2, 4, 19, 21** + la clase `RedDNN` (**Celda 26**) y recarga desde `salidas/`:
```python
modelo_keras = keras.models.load_model("salidas/modelo_keras.keras")

modelo_pytorch = RedDNN(TASA_DROPOUT)
modelo_pytorch.load_state_dict(torch.load("salidas/modelo_pytorch.pt", weights_only=True))
modelo_pytorch.eval()

hist_keras_df = pd.read_csv("salidas/historial_keras.csv")
hist_pytorch_df = pd.read_csv("salidas/historial_pytorch.csv")
tabla_arquitecturas = pd.read_csv("salidas/comparacion_arquitecturas.csv")
```
- Con eso ya corres **Celdas 35–38** en `< 3 s`. Si pide cambiar un hiperparámetro y reentrenar una sola red, tarda `~40 s` (o `~10 s` bajando `EPOCAS = 5`).
