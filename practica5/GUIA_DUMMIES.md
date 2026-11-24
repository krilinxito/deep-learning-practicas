---
titulo: Guía para dummies — Práctica 5
tags: [practica, guia]
categoria: practica
practica: practica5
conceptos: [red-neuronal-recurrente, lstm, gru, gradiente-desvaneciente, series-de-tiempo, codificacion-ciclica, tokenizacion, padding-de-secuencias, embeddings, mfcc, metricas-de-regresion, division-por-grupos, pesos-de-clase, aprendizaje-supervisado, clasificacion, regresion, desbalance-de-clases, valores-faltantes, estandarizacion-z-score, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, correlacion-de-pearson, histograma-y-boxplot, funciones-de-activacion, dropout, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, early-stopping, tensorflow-keras, pytorch, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, validacion-cruzada]
---

# Guía para dummies — Práctica 5: Redes recurrentes (RNN, LSTM, GRU) en series de tiempo, texto y sonido

> Acompaña al notebook `practica5_rnn.ipynb` y al informe `informe/informe_practica5.pdf`. Sigue el orden del notebook.
> Los conceptos enlazados [[red-neuronal-recurrente|así]] tienen su nota en `../conceptos/`. Lo ya explicado en prácticas
> anteriores (Keras `Sequential`, bucle de PyTorch, Dropout, curvas, métricas, matriz de confusión) se enlaza y no se repite.

---

## 0. Antes de empezar

### ¿Qué pide la práctica, en cristiano?
Hasta ahora las redes miraban **una foto fija** (una fila de tabla, una imagen). Ahora los datos son **secuencias**: cosas
que pasan una detrás de otra (horas, palabras, fragmentos de sonido) y donde el **orden importa**. Para eso están las redes
recurrentes.

- Elegir **un dataset de cada tipo**: secuencias / series de tiempo, texto y sonido.
- Para **cada uno** aplicar los **tres tipos** de red recurrente: RNN simple, [[lstm|LSTM]] y [[gru|GRU]] → **3 × 3**.
- Cada modelo en **Keras y PyTorch** (el informe pide comparar frameworks) → 18 entrenamientos.
- Repetir las 5 fases por dataset: exploración, preprocesamiento, modelo, entrenamiento/evaluación, análisis.
- **Entrega:** notebook (Colab) + **informe de 2–3 páginas** con la URL del notebook.

### Archivos
| Archivo | Qué es |
|---|---|
| `PRACTICA5.docx` | Enunciado |
| `practica5_rnn.ipynb` | Notebook final ejecutado en Colab, con todas las salidas e interpretaciones |
| `practica5_rnn_ejecucion1.ipynb` | Primera ejecución (con la división de ICBHI al azar), guardada para el análisis de errores |
| `informe/informe_practica5.tex` / `.pdf` | Informe en LaTeX y su PDF |
| `informe/figuras/` | Figuras del informe (sacadas del notebook) |
| `salidas/resultados_prueba.csv` | Tabla final de los 18 modelos |
| `requirements.txt` | Versiones del entorno de Colab |
| `GUIA_DUMMIES.md` | Esta guía |

En **Google Drive** (`Mi unidad/practica5/`) están los mismos notebooks y `salidas/` con los 18 modelos (`.keras` y
`.pt`), los historiales de cada entrenamiento y el caché de MFCC.

**Enlace del notebook (va en el informe):** https://colab.research.google.com/drive/1z0SGUSNYakh5N7o0MEdcRnEshJ1eOapT
→ Para que el profesor lo vea: en Drive, clic derecho → *Compartir* → *Cualquier persona con el enlace: Lector*.

### Cómo se ejecutó (Colab)
1. *Entorno de ejecución → Cambiar tipo → T4 GPU*.
2. Secrets (llave 🔑): `KAGGLE_USERNAME` y `KAGGLE_KEY` con “Acceso al notebook” activado.
3. *Ejecutar todo*, aceptar el acceso a Drive, **dejar la pestaña abierta** hasta el final (si Colab se desconecta, el
   código sigue pero las salidas de la página se pierden; nos pasó en la segunda ejecución) y *Ctrl+S*.

Tarda ≈ 10 min (la primera vez ≈ 15 min por la conversión del audio a MFCC; luego se lee del caché en Drive).

### ¿Por qué Colab y no la PC?
TensorFlow no usa GPU en Windows y en la Práctica 4 la CPU tardó 40 min. En Colab (GPU T4 gratis) los 18 modelos
entrenan en ≈ 7 min. El código detecta dónde corre (`EN_COLAB`) y funciona también en local.

---

## 1. Configuración (sección 0 del notebook)

```python
EN_COLAB = "google.colab" in sys.modules
if EN_COLAB:
    drive.mount("/content/drive")
    DIR_DATOS = "/content/datos"
    DIR_SALIDAS = "/content/drive/MyDrive/practica5/salidas"
    os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
```
| Pieza | Explicación |
|---|---|
| `"google.colab" in sys.modules` | En Colab ese módulo ya está cargado: así se sabe dónde corre el código |
| `drive.mount(...)` | Conecta tu Drive como una carpeta. Pide permiso la primera vez |
| `DIR_DATOS` en `/content` | Disco local de la máquina de Colab: rápido pero **se borra** al cerrar la sesión. Ahí van los datasets |
| `DIR_SALIDAS` en Drive | Permanente: modelos, CSV, caché |
| `userdata.get(...)` | Lee los **Secrets** sin escribir el token en el código (si compartes el notebook, el token no viaja) |
| `dispositivo = "cuda" if torch.cuda.is_available() else "cpu"` | PyTorch usa la GPU si existe. Keras la usa solo |

Imports nuevos: `librosa` (audio), `soundfile` (leer información de los `.wav`), `kagglehub` (descargar de Kaggle),
`StratifiedGroupKFold`, `mean_squared_error` / `mean_absolute_error`.

### 1.1 Funciones comunes (sección 0.1)
Para no escribir 18 modelos, todo se arma con piezas reutilizables:

| Función | Qué hace |
|---|---|
| `crear_modelo_keras(tipo, forma_entrada, salidas, activacion, vocabulario, dimension)` | `Sequential` con `[Embedding] → SimpleRNN/LSTM/GRU(64) → Dropout(0.3) → Dense` |
| `RedRecurrente(nn.Module)` | Lo mismo en PyTorch: `nn.RNN` / `nn.LSTM` / `nn.GRU` con `batch_first=True` |
| `entrenar_keras(...)` | `compile` (pérdida según la tarea) + `fit` con `EarlyStopping` y `class_weight` |
| `entrenar_pytorch(...)` | Bucle manual con recorte del gradiente, early stopping y pesos de clase |
| `predecir_pytorch(...)` | Predice por partes de 1 000 y aplica sigmoide / softmax |
| `graficar_curvas(...)` | 4 gráficos: pérdida y métrica, Keras arriba y PyTorch abajo, una línea por tipo de red |

**El modelo, pieza por pieza:**

| Pieza | Keras | PyTorch | Por qué |
|---|---|---|---|
| Capa recurrente | `layers.SimpleRNN(64)` | `nn.RNN(entradas, 64, batch_first=True)` | → [[red-neuronal-recurrente]] |
| Qué devuelve | El **último** estado | **Todos** los estados → `salidas[:, -1, :]` | Se usa el último como resumen de la secuencia |
| `batch_first=True` | (siempre) | Hay que ponerlo | Sin él PyTorch espera `(pasos, lote, variables)` |
| Salida | `Dense(1)`, `Dense(1, "sigmoid")`, `Dense(4, "softmax")` | `nn.Linear(64, salidas)` sin activación | En PyTorch la sigmoide/softmax va dentro de la pérdida (`BCEWithLogitsLoss`, `CrossEntropyLoss`), como en la Práctica 3 |
| Recorte del gradiente | `Adam(..., clipnorm=1.0)` | `clip_grad_norm_(..., 1.0)` entre `backward` y `step` | Las RNN pueden tener gradientes explosivos → [[gradiente-desvaneciente]] |
| Early stopping | `EarlyStopping(patience=5, restore_best_weights=True)` | Guardar `copy.deepcopy(state_dict())` en la mejor época y cargarlo al final | → [[early-stopping]] |

**Cambio respecto a prácticas anteriores — sin `DataLoader`:** `lotes_pytorch(X, y, tamano, mezclar)` es un generador
(`yield`) que, con los datos **ya en la GPU**, hace `torch.randperm` (orden al azar) y va cortando lotes con
`X[indices]`. En la Práctica 4 vimos que el `DataLoader` arma cada lote ejemplo por ejemplo y es lento; aquí todo cabe en la
GPU y así es mucho más rápido.

`calcular_metrica` devuelve la **suma** del lote (MAE o aciertos) para promediar al final de la época. En la binaria
`salida > 0` equivale a probabilidad > 0.5 porque la salida son logits (sigmoide(0) = 0.5).

---

## 2. Parte A — Serie de tiempo: Weather Jena

### A.1 Exploración → [[series-de-tiempo]]
- `keras.utils.get_file(...)` descarga el `.zip` y `pd.read_csv` lo lee directamente (pandas descomprime solo).
- **420 551 filas** cada 10 min (2009–2016), 14 variables.
- `pd.to_datetime(..., format="%d.%m.%Y %H:%M:%S")`: la fecha viene como texto día.mes.año.
- `.diff().value_counts()`: diferencia entre filas consecutivas → casi todas 10 min, pero hay huecos y dos “retrocesos”.
  **327 fechas duplicadas**.
- **Faltantes ocultos:** no hay `NaN`, pero `describe()` muestra mínimo **−9999** en el viento (18 y 20 filas) →
  [[valores-faltantes]] codificados.
- **Correlaciones** (`.corr()` → [[correlacion-de-pearson]]): T con Tpot 0.997, con rho −0.96 (aire caliente = menos
  denso), con el viento ≈ 0.

### A.2 Preprocesamiento
| Paso | Código | Explicación |
|---|---|---|
| −9999 → 0 | `jena_limpio.loc[col == -9999, col] = 0.0` | No hay viento negativo; 0 es lo razonable |
| Viento como vector | `x = v·cos(θ)`, `y = v·sin(θ)` | La dirección es circular y no se puede promediar en grados → [[codificacion-ciclica]] |
| Duplicados fuera | `drop_duplicates(subset="Date Time")` | |
| Remuestreo horario | `set_index(fecha).resample("1h").mean()` | Promedio por hora: 70 129 filas |
| Huecos | `.interpolate(method="linear")` | 88 horas sin dato |
| Calendario | seno/coseno de hora y día del año | `index.map(pd.Timestamp.timestamp)` da los segundos desde 1970 |
| División | 70/15/15 **en orden** | Entrenamiento 2009 → ago 2014, validación → oct 2015, prueba → 2017 |
| Normalizar | `(valores − media_train) / desv_train` | → [[estandarizacion-z-score]], sin fuga |
| Ventanas | `crear_ventanas` | 48 h → temperatura 6 h después |

```python
for posicion in range(inicio, fin - PASOS_ENTRADA - HORIZONTE + 1):
    X.append(datos[posicion:posicion + PASOS_ENTRADA])                              # 48 filas × 19 variables
    y.append(datos[posicion + PASOS_ENTRADA + HORIZONTE - 1, COLUMNA_OBJETIVO])    # T 6 h después
```
El último índice del `range` asegura que el objetivo no se salga del tramo: **las ventanas no cruzan de entrenamiento a
validación**. Forma final: `(49 037, 48, 19)`.

**Persistencia:** `X_prueba[:, -1, COLUMNA_OBJETIVO]` = la última temperatura de la ventana. `a_grados(...)` desnormaliza
(`valor · desviación + media`) para medir en °C → RMSE **3.99 °C**.

### A.3–A.4 Modelo y resultados → [[metricas-de-regresion]]
| | Keras RMSE | PyTorch RMSE | Parámetros Keras |
|---|---|---|---|
| Persistencia | 3.99 | | |
| RNN | 1.79 | 1.71 | 5 441 |
| LSTM | 1.73 | 1.64 | 21 569 |
| **GRU** | **1.63** | **1.61** | 16 385 |

- **Parámetros** (19 entradas, 64 unidades): RNN = 64·(19+64) + 64 = 5 376 (+ 65 de la capa de salida = 5 441). LSTM = 4×
  eso, GRU = 3×. PyTorch tiene **dos** sesgos por bloque → RNN +64, LSTM +256; en GRU coinciden.
- Error **mínimo de madrugada (≈ 1.05 °C) y máximo a media tarde (≈ 1.6 °C)**; los modelos **suavizan los picos** (efecto
  de entrenar con MSE). La persistencia, en la gráfica, es la curva real **corrida 6 horas**.
- Casi sin sobreajuste: la validación queda incluso por debajo del entrenamiento (Dropout).

---

## 3. Parte B — Texto: IMDB

### B.1 Exploración
- Texto **crudo** descargado de Stanford (`tarfile.open(...).extractall(..., filter="data")`; el `filter` evita que un
  `.tar` malicioso escriba fuera de la carpeta).
- `leer_resenas`: `glob` de `train/neg/*.txt` y `train/pos/*.txt`.
- 25 000 + 25 000, **50 % / 50 %**. Longitud: media 234, mediana 174, máx. 2 473 palabras. 58.7 % con `<br />`.
- `Counter` cuenta palabras. Para la “polaridad” se cuenta en cuántas reseñas positivas y negativas aparece cada palabra
  (`set(tokens)` para contar una vez por reseña) y se ordena por proporción de positivas.

### B.2 Preprocesamiento → [[tokenizacion]], [[padding-de-secuencias]], [[embeddings]]
```python
texto = texto.lower().replace("<br />", " ")
return re.findall(r"[a-z0-9']+", texto)
```
`re.findall` devuelve todas las coincidencias de la expresión: secuencias de letras, números o apóstrofos.

```python
numeros = numeros[-LARGO_SECUENCIA:]                          # truncar: se conservan las últimas palabras
matriz[fila, LARGO_SECUENCIA - len(numeros):] = numeros       # relleno con 0 al inicio
```
- `[-250:]` = las últimas 250. Si hay menos, toma todas.
- Se escriben **al final** de una fila de ceros → el relleno queda al principio.
- `palabra_a_numero.get(palabra, 1)`: el número de la palabra o 1 (desconocida) si no está.
- Validación: 2 500 de cada clase con `RandomState.choice(..., replace=False)` → estratificada a mano.

| Dato | Valor |
|---|---|
| Vocabulario | 20 000 (de 87 171), cubre el 97.2 % del texto |
| Truncadas | 30.2 % |
| Embedding | 20 000 × 64 = 1.28 M parámetros |

**One-hot vs embedding** (lo pide el enunciado): un one-hot serían vectores de 20 000 posiciones con un solo 1 por palabra;
el embedding da 64 números aprendidos por palabra. Ver [[one-hot-encoding]] y [[embeddings]].

### B.3–B.4 Resultados
| | Keras acc / F1 | PyTorch acc / F1 |
|---|---|---|
| RNN | 0.831 / 0.827 | 0.796 / 0.798 |
| **LSTM** | **0.858** / 0.866 | 0.856 / 0.862 |
| GRU | 0.857 / 0.861 | 0.856 / 0.861 |

- **LSTM ≈ GRU > RNN simple** → [[gradiente-desvaneciente]]: 250 pasos son muchos para una RNN sin compuertas.
- **Sobreajuste desde la época 2–3** (entrenamiento → 0.97; validación estancada, su pérdida sube). El early stopping se
  quedó con la mejor época. Ver [[sobreajuste]], [[curvas-de-aprendizaje]].
- Peor en reseñas largas (LSTM 0.875 → 0.821).
- **Errores “seguros” que en realidad son etiquetas mal puestas:** “This movie was pure genius… I give it 9.5/10” está
  etiquetada como negativa.
- ¿Por qué la RNN de Keras gana a la de PyTorch? Keras inicializa la matriz recurrente **ortogonal**; PyTorch, uniforme.

---

## 4. Parte C — Sonido: ICBHI → [[mfcc]]

### C.1 Exploración
- `kagglehub.dataset_download("vbookshelf/respiratory-sound-database")`: usa las variables `KAGGLE_USERNAME/KEY`.
  En Colab salió “Using Colab cache”: Colab tiene copias de datasets populares.
- Cada `.wav` tiene un `.txt` con una fila por ciclo: `inicio fin crepitación sibilancia`.
  `clase = crepitación + 2·sibilancia` → 0 Normal, 1 Crepitación, 2 Sibilancia, 3 Ambas.
- Nombre del archivo: `101_1b1_Al_sc_Meditron` = paciente_registro_zona_modo_**equipo**.
- `soundfile.info(ruta)` lee frecuencia y duración **sin cargar el audio** (rápido).
- `np.loadtxt(..., ndmin=2)`: `ndmin=2` para que un archivo con una sola fila igual dé una matriz.
- `ciclos.merge(diagnosticos, on="paciente")`: une el diagnóstico a cada ciclo (como un JOIN de SQL).

| Dato | Valor |
|---|---|
| Grabaciones / pacientes / ciclos | 920 / 126 / 6 898 |
| Clases | Normal 52.8 %, Crepitación 27.0 %, Sibilancia 12.8 %, Ambas 7.3 % → [[desbalance-de-clases]] |
| EPOC | 64 pacientes, **83 % de los ciclos** y casi todas las anomalías |
| Equipos | AKGC417L 63 %, Meditron 21 %, 2 Littmann |
| Frecuencias | 44.1 kHz (824), 4 kHz (90), 10 kHz (6) |
| Duración de ciclo | mediana 2.5 s |

`pd.crosstab(diagnóstico, clase)`: tabla de conteos cruzados. `librosa.load(ruta, sr=4000, offset=inicio,
duration=duración)` carga solo ese trozo, remuestreado. `librosa.stft` + `amplitude_to_db` = espectrograma.

### C.2 Preprocesamiento
```python
for archivo, grupo in ciclos.groupby("archivo", sort=False):
    audio_completo, _ = librosa.load(archivo, sr=FRECUENCIA)      # una carga por grabación
    for indice, fila in grupo.iterrows():
        segmento = audio_completo[int(inicio * 4000):int(fin * 4000)][:20000]
        relleno[20000 - len(segmento):] = segmento                # silencio al inicio
        mfcc = librosa.feature.mfcc(y=relleno, sr=4000, n_mfcc=20, n_fft=256, hop_length=128)
```
- `groupby("archivo")` para cargar cada grabación **una vez** y cortar todos sus ciclos.
- `mfcc.T`: librosa da `(coeficientes, pasos)`; la RNN quiere `(pasos, coeficientes)` = **(157, 20)**.
- `secuencias.sort(...)`: se guardan con su índice original y se reordenan para que coincidan con `ciclos`.
- **Caché:** `np.savez_compressed` en Drive; la segunda vez se carga en segundos (la conversión tarda ≈ 90 s).
- Normalización por coeficiente: `X[mascara_train].mean(axis=(0, 1))` = media sobre ciclos **y** pasos → un valor por
  coeficiente.

**División por paciente** → [[division-por-grupos]]:
```python
divisor = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEMILLA)
indices_resto, indices_prueba = next(divisor.split(X_icbhi, y_icbhi, grupos_pacientes))
```
`next(...)` toma solo el primer pliegue (1/7 ≈ 15 % para prueba); se repite con 6 pliegues sobre el resto para la
validación. Resultado: 90 / 18 / 18 pacientes y 0 pacientes compartidos.

**Pesos de clase** → [[pesos-de-clase]]: `sqrt(n / (4 · n_clase))` → 0.69 / 0.97 / 1.42 / 1.71.

### C.3–C.4 Resultados
| | Keras F1 macro / acc | PyTorch F1 macro / acc |
|---|---|---|
| Siempre “Normal” | 0.180 / 0.564 | |
| RNN | 0.268 / 0.494 | 0.291 / 0.448 |
| LSTM | 0.244 / 0.444 | 0.287 / 0.451 |
| GRU | 0.283 / 0.448 | 0.239 / 0.471 |

**Rendimiento bajo, y es un resultado honesto:**
- Detecta algo de crepitación, casi nada de sibilancia y **nunca “Ambas”**; accuracy **por debajo** de “siempre Normal”.
- La pérdida de validación toca fondo en pocas épocas (≈ 1.17) y sube; ni siquiera mejora la de un modelo que solo
  conociera las proporciones de clase (≈ 1.10) → **no aprendió nada que generalice a pacientes nuevos**.
- Causas: 90 pacientes de entrenamiento; anomalías concentradas en EPOC; diferencias entre estetoscopios (acierto 0.39 con
  el AKGC417L vs 0.72 con el Meditron); prueba con proporciones distintas (21 % sibilancias vs 12 %).
- Acierta casi todo en pacientes sanos/URTI (casi todo normal) y solo el 40 % en EPOC.

**La historia de las ejecuciones (importante para el informe):**
| Ejecución | División ICBHI | Pesos | Acc. prueba | F1 macro |
|---|---|---|---|---|
| 1 | Pacientes al azar | “balanced” (0.44 … 3.24) | 0.31–0.37 | 0.24–0.30 |
| 2 y 3 (final) | `StratifiedGroupKFold` | Raíz de “balanced” | 0.44–0.49 | 0.24–0.29 |

En la primera, validación tenía 41 % de crepitaciones y prueba 64 % de normales (conjuntos muy distintos) y los pesos
grandes hacían predecir “Ambas” de más (precisión 0.05). El cambio se hizo **después de ver la prueba**: por eso se paró
ahí. Seguir ajustando hasta que la prueba salga bien es usar la prueba como validación.

---

## 5. Fase 5 — Comparaciones

### Tipos de red
| | RNN simple | LSTM | GRU |
|---|---|---|---|
| Jena (48 pasos) | Peor por poco | 2ª | **Mejor** |
| IMDB (250 pasos) | Claramente peor | **Mejor ≈** | **≈ Mejor** |
| ICBHI | Empate | Empate | Empate |
| Parámetros (relativo) | 1× | 4× | 3× |

**Regla práctica:** secuencias largas → LSTM/GRU; GRU suele ser la mejor relación calidad/costo; si el problema está en los
datos, cambiar de celda no lo arregla.

### Keras vs PyTorch
- **Resultados:** equivalentes (salvo la RNN simple en IMDB, por la inicialización ortogonal de Keras).
- **Velocidad en GPU:** PyTorch **2.5–19×** más rápido (datos ya en la GPU, `nn.RNN` con cuDNN; `SimpleRNN` de Keras no usa
  cuDNN y `fit` tiene un costo fijo por época). En CPU (Práctica 4) fue al revés.
- **No determinismo:** en GPU algunas operaciones de Keras/cuDNN no son deterministas: las cifras de Keras en IMDB
  cambiaron ≈ 1 punto entre ejecuciones con la misma semilla. Jena e ICBHI salieron idénticos.

| Aspecto | Keras | PyTorch |
|---|---|---|
| Capa recurrente | Devuelve el último estado | Devuelve todos → `[:, -1, :]` |
| Orden de ejes | `(lote, pasos, variables)` | Igual con `batch_first=True` |
| Early stopping / recorte / pesos de clase | Parámetros de `fit` y del optimizador | Programados a mano |
| Parámetros LSTM | 21 569 | 21 825 (dos sesgos) |

---

## 6. Resumen visual

```
Jena (420 551 × 14, cada 10 min)        IMDB (50 000 reseñas)                 ICBHI (920 wav, 126 pacientes, 6 898 ciclos)
  −9999→0, viento→vector, 1 h,            limpiar HTML, tokenizar,              remuestrear 4 kHz, cortar ciclos, 5 s,
  sen/cos, z-score, ventanas 48h→+6h      vocab 20 000, pad/trunc 250 (pre)     MFCC 157×20, z-score, división por paciente
  división cronológica 70/15/15           validación 5 000 estratificada         StratifiedGroupKFold, pesos √balanced
        │                                       │ Embedding(20 000, 64)                │
        └────────────── [SimpleRNN | LSTM | GRU](64) → Dropout 0.3 → Dense ─────────────┘
                         Adam 0.001 · clipnorm 1 · early stopping (paciencia 5) · Keras y PyTorch
        │                                       │                                      │
  RMSE 1.61–1.79 °C (persist. 3.99)       acc 0.80–0.86 (LSTM≈GRU>RNN)            F1 macro 0.24–0.29 (difícil)
```

## 7. Preguntas que te pueden hacer

- **¿Qué es una RNN?** Una red que lee una secuencia paso a paso y guarda un estado oculto que resume lo leído; usa los
  mismos pesos en todos los pasos.
- **¿Por qué LSTM/GRU y no RNN simple?** Por el gradiente desvaneciente: en secuencias largas la RNN simple olvida el
  principio. Las compuertas dejan pasar la información. En IMDB la RNN simple perdió 2.5–6 puntos.
- **¿LSTM o GRU?** Rinden parecido; GRU tiene 25 % menos parámetros (3 bloques en vez de 4) y fue la mejor en Jena.
- **¿Por qué no se baraja la serie de tiempo?** Porque se entrenaría con el futuro; y ventanas casi idénticas quedarían en
  entrenamiento y prueba.
- **¿Qué es la persistencia?** Predecir que dentro de 6 h hará lo mismo que ahora. Es el mínimo a superar (3.99 °C).
- **¿Por qué embeddings y no one-hot?** El one-hot serían vectores de 20 000 casi vacíos sin noción de parecido; el embedding
  usa 64 números aprendidos.
- **¿Por qué el relleno va al inicio?** Para que la red termine de leer en datos reales y su último estado no sea “ceros”.
- **¿Qué son los MFCC?** Un resumen del timbre del sonido en ventanitas de 32 ms: convierten 20 000 muestras en 157 pasos de
  20 números.
- **¿Por qué dividir por paciente?** Si un paciente está en entrenamiento y prueba, la red lo reconoce a él y no a la
  enfermedad: fuga.
- **¿Por qué ICBHI salió tan mal?** Pocos pacientes, anomalías concentradas en EPOC, diferencias entre estetoscopios y
  desbalance. Es un dataset difícil incluso para modelos mucho más grandes.
- **¿Por qué cambiaste la división después de la primera ejecución?** Validación y prueba tenían proporciones muy distintas
  a entrenamiento (se veía en la tabla de la división). Como el cambio se hizo después de ver la prueba, no se siguió
  ajustando.
- **¿Para qué el recorte del gradiente?** Para evitar gradientes explosivos en las RNN.
- **¿Qué framework es mejor?** Mismos resultados. Keras: menos código. PyTorch: más control y, en GPU, mucho más rápido aquí.

## Conceptos usados en esta práctica
**Nuevos:** [[red-neuronal-recurrente]] · [[lstm]] · [[gru]] · [[gradiente-desvaneciente]] · [[series-de-tiempo]] ·
[[codificacion-ciclica]] · [[tokenizacion]] · [[padding-de-secuencias]] · [[embeddings]] · [[mfcc]] ·
[[metricas-de-regresion]] · [[division-por-grupos]] · [[pesos-de-clase]]

**Ya vistos:** [[aprendizaje-supervisado]] · [[clasificacion]] · [[regresion]] · [[desbalance-de-clases]] ·
[[valores-faltantes]] · [[estandarizacion-z-score]] · [[one-hot-encoding]] · [[train-test-split]] ·
[[conjunto-de-validacion]] · [[fuga-de-informacion]] · [[correlacion-de-pearson]] · [[histograma-y-boxplot]] ·
[[funciones-de-activacion]] · [[dropout]] · [[funcion-de-perdida]] · [[optimizador-adam]] · [[descenso-del-gradiente]] ·
[[epocas-y-lotes]] · [[early-stopping]] · [[tensorflow-keras]] · [[pytorch]] · [[curvas-de-aprendizaje]] ·
[[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[sobreajuste]] · [[validacion-cruzada]]
