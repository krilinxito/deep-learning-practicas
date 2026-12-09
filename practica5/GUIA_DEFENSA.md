---
titulo: Guía de defensa y revisión — Práctica 5
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica5
conceptos: [red-neuronal-recurrente, lstm, gru, gradiente-desvaneciente, series-de-tiempo, codificacion-ciclica, tokenizacion, padding-de-secuencias, embeddings, mfcc, metricas-de-regresion, division-por-grupos, pesos-de-clase, aprendizaje-supervisado, clasificacion, regresion, desbalance-de-clases, valores-faltantes, estandarizacion-z-score, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, correlacion-de-pearson, histograma-y-boxplot, funciones-de-activacion, dropout, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, early-stopping, tensorflow-keras, pytorch, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, validacion-cruzada]
---

# Guía de defensa y revisión — Práctica 5: Redes Neuronales Recurrentes (RNN, LSTM, GRU) en series de tiempo, texto y sonido

> **Referencias de esta práctica:**
> - [[practica5/GUIA_DUMMIES|Guía conceptual completa]] (teoría en español llano)
> - [[practica5/GUIA_CODIGO|Guía línea por línea completa]] (las 40 celdas de código)
> - Notebook ejecutable: `practica5_rnn.ipynb` (65 celdas: 25 Markdown + 40 código · Colab GPU T4: `https://colab.research.google.com/drive/1z0SGUSNYakh5N7o0MEdcRnEshJ1eOapT`)
> - Informe entregado: `informe/informe_practica5.pdf` · Tabla maestra: `salidas/resultados_prueba.csv`

---

## La película completa en 1 minuto (para no memorizar nada)

Cuando el **orden importa** (clima hora por hora, palabras en una reseña, sonidos de una respiración), una foto fija no basta: necesitamos redes con **memoria paso a paso**. Aquí probamos las 3 familias recurrentes (**RNN simple, LSTM, GRU**) × **2 frameworks** (TensorFlow/Keras exigido + réplica exacta en PyTorch = **18 modelos**) en **3 dominios completamente distintos**:
1. **Qué diferencia a las 3 celdas recurrentes en cristiano:**
   - **RNN simple** ($1\times$ pesos): lee con una memoria cortita; cuando la secuencia es larga, el gradiente se diluye paso a paso ([[gradiente-desvaneciente]]) y olvida el principio.
   - **LSTM** ($4\times$ pesos): agrega una "cinta transportadora" de memoria larga + 3 compuertas (qué olvidar, qué guardar, qué sacar) para que lo importante viaje sin borrarse.
   - **GRU** ($3\times$ pesos, 25 % más liviana): simplifica LSTM a 2 compuertas y suele empatar o ganarle.
2. **Los 3 dominios y la trampa de fuga propia de cada uno:**
   - **Clima (Jena, regresión a +6 h con 48 h previas):** NO se puede barajar (ventanas consecutivas comparten 47 de 48 horas → verías el futuro) → **split cronológico 70/15/15**, viento a vector `(x, y)` y hora/año a `sin/cos`. Todas bajan el error de persistencia (`3.991 °C`) a menos de la mitad; gana **GRU** (`1.633` Keras / `1.605 °C` PyTorch).
   - **Texto (IMDB, sentimiento 50/50, 250 palabras):** texto crudo limpio + `Embedding(20000, 64)` + **pre-padding** (ceros al inicio para terminar leyendo palabras reales). Con 250 pasos brilla la teoría: **LSTM (`0.858`) y GRU (`0.857`) vencen claramente a SimpleRNN (`0.831` / `0.796`)**; además `1.28 M` pesos del Embedding hacen que sobreajuste rápido → `EarlyStopping` obligatorio.
   - **Sonido (ICBHI, 4 clases pulmonares desbalanceadas):** 20 [[mfcc|MFCC]] de ciclos de 5 s con silencio al inicio; NO se puede dividir por ciclos al azar porque el mismo paciente/estetoscopio caería en train y test → **`StratifiedGroupKFold` por paciente** (0 pacientes compartidos) + pesos suavizados $\sqrt{\text{balanced}}$ + **F1 macro**. Resultado honesto: el cuello de botella son los datos (solo 90 pacientes train, 83.3 % EPOC, 4 estetoscopios), así que ninguna celda pasa de F1 macro `0.24–0.29` (supera el `0.180` de decir siempre "Normal").

---

## Ficha rápida para el formulario y mapa de navegación

### Qué escribir en el formulario impreso
| Campo del formulario impreso | Texto exacto listo para copiar |
|---|---|
| **`DATASET SECUENCIAS:`** | **Weather Jena (Jena Climate 2009–2016)** — serie temporal climática multivariante (Instituto Max Planck, 420 551 filas cada 10 min → 70 129 horarias, 19 variables; regresión de temperatura a +6 h con ventanas de 48 h) |
| **`DATASET SONIDO:`** | **Respiratory Sound Database (ICBHI 2017)** — 920 grabaciones pulmonares de 126 pacientes (6 898 ciclos en 4 clases: Normal, Crepitación, Sibilancia, Ambas; 20 MFCC cada 32 ms → 157 × 20) |
| **`DATASET TEXTO:`** | **IMDB Reviews (Large Movie Review Dataset, Stanford)** — 50 000 reseñas crudas 50/50 (25k train + 25k test; clasificación binaria, vocabulario 20 000, 250 tokens + Embedding 64) |

> [!NOTE] Cómo presentar el criterio 3 (`Implementación del modelo (Tensorflow) — 40 %`)
> El requisito principal (`TensorFlow/Keras`) está 100 % cumplido (9 modelos `.keras`). Además replicamos exactos los 9 modelos en PyTorch (total **18 entrenamientos**) como valor añadido para comparar velocidad en GPU, parámetros e inicialización. En la defensa, muestra **primero** `crear_modelo_keras` / `entrenar_keras` y enseguida la réplica en PyTorch.

### Tabla resumen de la rúbrica oficial (Práctica 5)
| # | Criterio de la rúbrica | Peso | Celdas del notebook (`practica5_rnn.ipynb`) | Sección del informe (`informe_practica5.pdf`) |
|---|---|---|---|---|
| **1** | Selección y descripción del dataset | **20 %** | Celdas 1–3, **7–13** (Jena), **26–31** (IMDB), **42–47** (ICBHI) | §1 y §2 |
| **2** | Fase de análisis y preprocesamiento | **20 %** | **8–18** (Jena), **27–33** (IMDB), **43–51** (ICBHI) | §2 |
| **3** | Implementación del modelo (Tensorflow) *(+ réplica PyTorch)* | **40 %** | **4–6**, **19–20**, **34–35**, **52–53**, **63** | §3 |
| **4** | Resultados y análisis | **20 %** | **21–25**, **36–41**, **54–59**, **60–65** | §4, §5 y §6 |

### Mapa rápido de navegación ("¿Dónde haces X?")
| Dominio | Si el profesor pregunta "¿dónde...?" | Celda (Código #) | Funciones / variables clave | Salida |
|---|---|---|---|---|
| **Común** | Colab/local, Drive, Secrets de Kaggle y semillas | **Celda 3** (#1) | `EN_COLAB`, `DIR_DATOS`, `DIR_SALIDAS`, `SEMILLA = 42`, `dispositivo` | Crea `salidas/` |
| **Común** | Defines `SimpleRNN` / `LSTM` / `GRU` (Keras y PyTorch) | **Celda 5** (#2) | `crear_modelo_keras`, `RedRecurrente`, `UNIDADES = 64`, `TASA_DROPOUT = 0.3` | — |
| **Común** | Compilas/entrenas (clipnorm, early stopping, lotes GPU) | **Celda 6** (#3) | `entrenar_keras`, `lotes_pytorch`, `entrenar_pytorch`, `predecir_pytorch` | `historial_*.csv` |
| **Jena** | Descargas, cazas `-9999`, ciclos y correlaciones | **Celdas 8–12** (#4–#8) | `jena`, `columnas_negativas`, `correlaciones` | Gráficas EDA |
| **Jena** | Limpias `-9999`, viento `(x, y)`, `resample("1h")`, `sin/cos` | **Celda 15** (#9) | `jena_limpio`, `jena_horario`, `viento x/y`, `hora/año sen/cos` | `70 129 × 19` |
| **Jena** | Split cronológico 70/15/15, Z-score sin fuga y ventanas 48→+6 | **Celda 16** (#10) | `PASOS_ENTRADA = 48`, `HORIZONTE = 6`, `crear_ventanas`, `media_jena` | `(49037, 48, 19)` |
| **Jena** | Línea base de persistencia en °C | **Celda 18** (#11) | `a_grados`, `rmse_persistencia = 3.991` | Consola |
| **Jena** | 6 modelos, RMSE/MAE, gráfica semanal y error por hora | **Celdas 20, 22–24** (#12–#15) | `EPOCAS_JENA = 30`, `tabla_jena`, `error_por_hora` | `historial_jena_*.csv` |
| **IMDB** | Descargas `aclImdb_v1.tar.gz` y lees 50 000 `.txt` | **Celdas 27–28** (#16–#17) | `leer_resenas`, `textos_train_imdb` | `[12500, 12500]` |
| **IMDB** | Limpias `<br />`, tokenizas, longitudes y polaridad | **Celdas 29–30** (#18–#19) | `limpiar_y_tokenizar`, `largos`, `polaridad` | Histogramas |
| **IMDB** | Vocab 20 000, pre-padding 250 y split val estratificado | **Celda 33** (#20) | `TAMANO_VOCABULARIO = 20000`, `LARGO_SECUENCIA = 250`, `codificar_y_rellenar` | `(20000, 250)` |
| **IMDB** | 6 modelos, curvas, matrices, errores seguros y longitud | **Celdas 35, 37–40** (#21–#25) | `EPOCAS_IMDB = 10`, `seguridad`, `grupos` | `historial_imdb_*.csv` |
| **ICBHI** | Descargas Kaggle (deduplicando `.wav`), ciclos y STFT | **Celdas 43–46** (#26–#29) | `rutas_wav`, `ciclos`, `diagnosticos`, `FRECUENCIA = 4000` | 6 898 ciclos |
| **ICBHI** | Ciclos 5 s (silencio al inicio) + 20 MFCC con caché `.npz` | **Celda 49** (#30) | `DURACION_FIJA = 5.0`, `N_MFCC = 20`, `icbhi_mfcc.npz` | `(6898, 157, 20)` |
| **ICBHI** | Split por paciente (`StratifiedGroupKFold`), Z-score y pesos | **Celdas 50–51** (#31–#32) | `StratifiedGroupKFold`, `axis=(0, 1)`, `pesos_clases_icbhi` | 90 / 18 / 18 pac. |
| **ICBHI** | 6 modelos, F1 macro, 6 matrices y desglose equipo/diagnóstico | **Celdas 53, 55–58** (#33–#37) | `EPOCAS_ICBHI = 40`, `tabla_icbhi`, `groupby("equipo")` | `historial_icbhi_*.csv` |
| **Global** | Tabla de 18 modelos, gráfica y guardado `.keras` / `.pt` | **Celdas 61–63** (#38–#40) | `tabla_resultados`, `comparacion_modelos.png` | `resultados_prueba.csv`, 18 modelos |

---

## 1. Selección y descripción del dataset (20 %)

### La idea en cristiano
Elegimos un dataset representativo por cada tipo de secuencia (descargados 100 % por código) cubriendo **3 tareas distintas**:
- **Jena (Serie de tiempo → [[regresion]]):** estación del Instituto Max Planck (`420 551` filas cada 10 min, 2009–2017, 14 sensores climáticos). Predecimos la temperatura en **+6 h** usando las **48 h previas**. Métrica: **RMSE y MAE en °C**.
- **IMDB (Texto → [[clasificacion]] binaria):** `50 000` reseñas crudas (`25k` train / `25k` test, **50/50** balanceadas). Bajamos los `.txt` crudos (no `keras.datasets.imdb` ya numerado) para hacer a mano limpieza HTML, tokenización, vocabulario y padding. Secuencias largas (`250`) ponen a prueba el [[gradiente-desvaneciente]]. Métrica: **accuracy y F1**.
- **ICBHI 2017 (Sonido → [[clasificacion]] multiclase desbalanceada):** `920` `.wav` de auscultación de `126` pacientes (`6 898` ciclos respiratorios; 64 COPD/EPOC, 26 Healthy, 14 URTI, 7 Bronchiectasis, 6 Bronchiolitis, 6 Pneumonia, 2 LRTI, 1 Asthma). 4 clases: `clase = int(crepitacion) + 2 * int(sibilancia)` → `0` Normal (`52.8 %`), `1` Crepitación (`27.0 %`), `2` Sibilancia (`12.8 %`), `3` Ambas (`7.3 %`). Métrica: **F1 macro** (decir siempre "Normal" ya da `56.4 %` accuracy con F1 `0.180`).

> [!TIP] Cómo deducirlo si te quedas en blanco (trampas al cargar)
> - **Colab:** `DIR_DATOS` va en `/content/datos` (SSD rápido local para 50 000 `.txt` y 920 `.wav`) y `DIR_SALIDAS` en Drive (para no perder los 18 modelos al cerrar).
> - **ICBHI:** el ZIP de Kaggle trae subcarpetas repetidas con los mismos `.wav` → deduplicamos con `nombres_vistos = set()` (sin eso cargaríamos 1 840 archivos con fuga). Y `np.loadtxt(..., ndmin=2)` asegura tabla 2D aunque un `.txt` tenga 1 solo ciclo.

### Dónde mostrarlo y código clave
- **Notebook:** Celdas 3, 7–13 (Jena), 26–31 (IMDB), 42–47 (ICBHI). · **Informe:** §1–§2.
```python
# Celda 3 (#1) — Colab vs local y Secrets seguros
EN_COLAB = "google.colab" in sys.modules
if EN_COLAB:
    DIR_DATOS = "/content/datos"
    DIR_SALIDAS = "/content/drive/MyDrive/practica5/salidas"
    os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
SEMILLA = 42; keras.utils.set_random_seed(SEMILLA); torch.manual_seed(SEMILLA)
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

# Celdas 43–44 (#26–#27) — Deduplicar .wav + codificación binaria 4 clases
if os.path.basename(ruta) not in nombres_vistos:
    nombres_vistos.add(os.path.basename(ruta)); rutas_wav.append(ruta)
anotaciones = np.loadtxt(ruta[:-4] + ".txt", ndmin=2)
# clase = int(crepitacion) + 2 * int(sibilancia)  -> 0, 1, 2, 3
```
- **En vivo:** quitar `header=None` en `patient_diagnosis.csv` se come al paciente `101` como título y rompe el `merge`.

---

## 2. Fase de análisis y preprocesamiento (20 %)

### La idea en cristiano
Regla sagrada en los 3 dominios: **todo lo que aprende estadísticas** (medias/stds Z-score, vocabulario de IMDB, pesos de clase de ICBHI) **mira únicamente `train`**.

#### A. Weather Jena (Celdas 9–18)
- **Qué encontramos:** `0` `NaN`, pero sensores rotos marcados como **`-9999`** en viento (18 y 20 filas), **327 fechas duplicadas**, ciclos diario (~10 °C) y anual (−23 a +37 °C), y correlaciones altísimas con `T` (`Tpot 0.997`, `VPmax 0.951`, `Tdew 0.896`, `rho -0.963`).
- **Por qué cada paso tiene sentido físico:**
  1. `-9999 → 0.0` (no existe viento negativo).
  2. **Viento a `(x, y)` ANTES de promediar por hora:** porque el promedio de `359°` y `1°` daría `180°` (Sur en vez de Norte).
  3. Quitar duplicados, promediar a **1 hora** (`70 129` filas) e interpolar las **88 horas huecas**.
  4. **[[codificacion-ciclica]]** (`hora sen/cos`, `año sen/cos`) para que `23:00` y `00:00` queden pegados → **19 variables**.
  5. **Split cronológico 70/15/15** (`2009–2014-08-08` / `2014–2015-10-20` / `2015–2017-01-01`), Z-score **solo con train** (`media_T = 9.11 °C`, `std_T = 8.64 °C`), ventanas `48 h → +6 h` dentro de cada tramo (`49 037 / 10 466 / 10 467`).
  6. **Línea base de persistencia** ("en 6 h hará la misma temperatura que ahora"): **RMSE `3.991 °C` / MAE `2.993 °C`**.

#### B. IMDB Reviews (Celdas 28–33)
- **Qué encontramos:** media `233.7` palabras, mediana `174.0`, p90 `458.0`, máx `2 473`; `58.7 %` traen `<br />`; `87 171` palabras distintas en train; palabras muy polarizadas (`unfunny/waste/worst` vs `wonderful/outstanding/gem`).
- **Pipeline:** limpiar `<br />`, tokenizar con `r"[a-z0-9']+"` (conserva `don't`), armar vocabulario de **20 000** solo con train (`0=<PAD>`, `1=<OOV>`, cubre **97.2 %** del texto), quedarnos con las **últimas 250 palabras** (`[-250:]`, donde suele ir la conclusión, truncando `30.2 %`) con **pre-padding** (ceros a la izquierda para que la RNN acabe leyendo texto real), split estratificado manual (`2 500` neg + `2 500` pos porque `leer_resenas` llega ordenado `[12500 neg, 12500 pos]`), y [[embeddings|Embedding(20000, 64)]] en vez de one-hot gigante.

#### C. ICBHI 2017 (Celdas 44–51)
- **Qué encontramos:** 64 pacientes con **EPOC** concentran el **`83.3 %`** de los ciclos (y `85–97 %` de anomalías); 4 estetoscopios (`AKGC417L` 63 %, `Meditron` 21 %, `LittC2SE`, `Litt3200`) y 3 frecuencias (`44 100`, `4 000`, `10 000 Hz`). Duración media `2.70 s` (75 % `< 3.37 s`). En espectrogramas, crepitaciones = chasquidos verticales y sibilancias = líneas horizontales (200–400 Hz).
- **Pipeline:** remuestrear todo a **`4 000 Hz`** (Nyquist captura hasta `2 000 Hz`, donde vive el pulmón), fijar `5.0 s` (`20 000` muestras) con **silencio al inicio**, sacar **20 [[mfcc|MFCC]]** (`n_fft=256`, `hop_length=128`) y trasponer `mfcc.T` → `(6898, 157, 20)` (caché `icbhi_mfcc.npz`), dividir **por paciente** con doble `StratifiedGroupKFold` (`n_splits=7` → `1/7 ≈ 15 %` test; luego `n_splits=6` → `1/6` de `6/7 = 15 %` val → **90 train / 18 val / 18 test**, 0 pacientes en común), Z-score por coeficiente con **`axis=(0, 1)`** (si usaras `axis=0`, los pasos iniciales de silencio darían `std = 0 → NaN`!), y **pesos suavizados** `sqrt(N / (4 * n_c))`: Normal `0.69`, Crepitación `0.97`, Sibilancia `1.42`, Ambas `1.71`.

> [!TIP] Cómo deducirlo si te quedas en blanco (3 reglas de oro)
> - **¿Por qué pre-padding en IMDB e ICBHI?** Porque leemos el **último estado** `[:, -1, :]` sin máscara: si los ceros van al final, la red termina leyendo puro vacío y olvida la señal.
> - **¿Por qué `axis=(0, 1)` en ICBHI?** Colapsa ciclos y tiempo para sacar 1 media por canal MFCC `(20,)`; con `axis=0` el silencio inicial divide entre `0` (`NaN`).
> - **¿Por qué pesos con raíz cuadrada (`sqrt`)?** `"balanced"` puro disparaba el peso de `"Ambas"` y llenaba de falsos positivos (ejecución 1: acc `0.31–0.37`).

### Código clave explicado sin jerga
```python
# Jena (Celda 15–16) — viento (x,y), sin/cos, split cronológico y ventanas sin off-by-one
radianes = jena_limpio["wd (deg)"] * np.pi / 180
jena_limpio["viento x"] = jena_limpio["wv (m/s)"] * np.cos(radianes)
jena_limpio["viento y"] = jena_limpio["wv (m/s)"] * np.sin(radianes)
jena_horario = jena_limpio.resample("1h").mean().interpolate(method="linear")
media_jena = valores[:fin_train].mean(axis=0); desviacion_jena = valores[:fin_train].std(axis=0)
# Ventanas: for posicion in range(inicio, fin - PASOS_ENTRADA - HORIZONTE + 1):
#   X -> [posicion : posicion + 48],  y -> [posicion + 48 + 6 - 1, COLUMNA_OBJETIVO]

# IMDB (Celda 33) — últimas 250 palabras + pre-padding (int64 obligatorio para nn.Embedding)
numeros = numeros[-LARGO_SECUENCIA:]
matriz[fila, LARGO_SECUENCIA - len(numeros):] = numeros

# ICBHI (Celda 49–50) — silencio al inicio + MFCC.T + StratifiedGroupKFold + sqrt weights
relleno[MUESTRAS_FIJAS - len(segmento):] = segmento
mfcc = librosa.feature.mfcc(y=relleno, sr=FRECUENCIA, n_mfcc=N_MFCC, n_fft=256, hop_length=128)
# secuencias.append((indice, mfcc.T))  -> (157, 20)
media_mfcc = X_icbhi[mascara_train].mean(axis=(0, 1))
pesos_clases_icbhi[clase] = float(np.sqrt(len(y_train_icbhi) / (4 * conteo_train[clase])))
```

### ¿Qué pasa si cambiamos esto en vivo?
- **Jena: `train_test_split(..., shuffle=True)`** → fuga temporal masiva (ventanas vecinas comparten 47 de 48 h). **Subir `HORIZONTE`** → sube el RMSE. **Viento a `(x, y)` después de `resample`** → promedia `359°` y `1°` en `180°`.
- **IMDB: post-padding** sin `mask_zero=True` → últimos pasos son ceros, colapsa el último estado. **Sacar val con `[-5000:]`** → 100 % reseñas positivas por el orden de carga!
- **ICBHI: cambiar `N_MFCC`** → hay que renombrar/borrar `icbhi_mfcc.npz` o carga el caché viejo. **Split aleatorio por ciclos** → fuga por paciente/micrófono. **Quitar pesos** → predice siempre Normal (acc `~0.56`, F1 `~0.18`).

---

## 3. Implementación del modelo (Tensorflow) (40 %)

### La idea en cristiano
Mantenemos **todo idéntico menos la celda recurrente** (`SimpleRNN` vs `LSTM` vs `GRU`) para medir limpiamente su diferencia:
```text
[Embedding(20000, 64) solo en IMDB] → SimpleRNN | LSTM | GRU (64 unidades) → Dropout(0.3) → Dense / Linear de salida
```
- **Estabilidad compartida:** `UNIDADES = 64`, `TASA_DROPOUT = 0.3`, Adam (`lr = 0.001`), lote `128`, **recorte de gradiente L2 = `1.0`** (`clipnorm=1.0` / `clip_grad_norm_`, el cinturón contra gradientes explosivos en secuencias largas) y [[early-stopping]] sobre `val_loss` (`PACIENCIA = 5`, restaurando mejores pesos).

| Pieza | TensorFlow / Keras (principal) | PyTorch (réplica) | Clave intuitiva |
|---|---|---|---|
| **Capa recurrente** | `SimpleRNN(64)` / `LSTM(64)` / `GRU(64)` | `nn.RNN`/`LSTM`/`GRU(..., batch_first=True)` | Sin `batch_first=True` PyTorch mezcla lote con tiempo. |
| **Último estado** | `return_sequences=False` (defecto) | `salidas, _ = self.recurrente(x)` → `salidas[:, -1, :]` | Tirar el 2.º retorno con `_` hace que la misma línea sirva para RNN, GRU y LSTM. |
| **Salida + pérdida** | Jena: lineal + `"mse"` · IMDB: `"sigmoid"` + `"binary_crossentropy"` · ICBHI: `"softmax"` + `"sparse_categorical_crossentropy"` | `nn.Linear` **logits** + `MSELoss` / `BCEWithLogitsLoss` / `CrossEntropyLoss(weight=pesos)` | En Jena e IMDB PyTorch aplana con `salida.squeeze(1)` para evitar broadcasting `(N, N)`. |
| **Early stopping** | `EarlyStopping(..., restore_best_weights=True)` | Manual + `copy.deepcopy(modelo.state_dict())` | Sin `deepcopy` las referencias se sobreescriben. |
| **Pesos ICBHI** | `class_weight=pesos` (solo train) | `weight=pesos` en train, **sin `weight`** en val | Paridad exacta en `val_loss`. |
| **Parámetros (K / PT)** | Jena: `5 441` / `21 569` / `16 385`<br>IMDB: `1 288 321` / `1 313 089` / `1 305 025`<br>ICBHI: `5 700` / `22 020` / `16 772` | Jena: `5 505` / `21 825` / `16 385`<br>IMDB: `1 288 385` / `1 313 345` / `1 305 025`<br>ICBHI: `5 764` / `22 276` / `16 772` | PyTorch guarda 2 sesgos (`bias_ih`+`bias_hh`: `+64` RNN, `+256` LSTM); en GRU coinciden. En IMDB el Embedding aporta `1 280 000` (>97 %). |

> [!TIP] Cómo deducirlo si te quedas en blanco
> - En `calcular_metrica` de PyTorch (IMDB), ves `((salida > 0).float() == y)`: como $\sigma(0) = 0.5$, mirar si el **logit > 0** es exactamente igual que mirar si la **probabilidad > 0.5** sin perder tiempo llamando `sigmoid`.
> - En `lotes_pytorch` (GPU T4), cortar tensores ya cargados en VRAM sin `DataLoader` hizo a PyTorch **2.5–19× más rápido** que Keras.

### Código clave explicado sin jerga
```python
# Celda 5 (#2) — Keras y PyTorch lado a lado
def crear_modelo_keras(tipo, forma_entrada, salidas, activacion_salida,
                       tamano_vocabulario=None, dimension_embedding=None):
    capas = [keras.Input(shape=forma_entrada)]
    if tamano_vocabulario is not None:
        capas.append(layers.Embedding(tamano_vocabulario, dimension_embedding))
    capas.append({"RNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}[tipo](UNIDADES))
    capas.append(layers.Dropout(TASA_DROPOUT))
    capas.append(layers.Dense(salidas, activation=activacion_salida))
    return keras.Sequential(capas)

# PyTorch forward (Celda 5):
# if self.embedding is not None: x = self.embedding(x)
# salidas_por_paso, _ = self.recurrente(x)
# ultimo_paso = salidas_por_paso[:, -1, :]
# return self.salida(self.dropout(ultimo_paso))

# Celda 6 (#3) — Keras compile/fit + núcleo PyTorch
modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE, clipnorm=1.0),
               loss=perdida, metrics=metricas)
parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA, restore_best_weights=True)
# En PyTorch: zero_grad -> forward -> squeeze(1) -> loss -> backward -> clip_grad_norm_(..., 1.0) -> step
```
- **Config por dominio:** Jena `EPOCAS = 30`, `(48, 19) → 1`; IMDB `EPOCAS = 10`, `(250,) → Emb(20k, 64) → 1`; ICBHI `EPOCAS = 40`, `(157, 20) → 4`. Guardado de los 18 modelos en **Celda 63** (`.keras` y `.pt`).

### ¿Qué pasa si cambiamos esto en vivo?
- **Poner `return_sequences=True` sin apilar otra RNN:** devuelve 3D `(lote, pasos, 64)` y choca contra `y` (1 valor por secuencia). Para apilar 2 LSTM: `True` en la 1.ª y `False` en la 2.ª.
- **Hacerla bidireccional (bueno en IMDB/ICBHI, NO en pronóstico causal online):** Keras `layers.Bidirectional(layers.LSTM(UNIDADES))`; PyTorch `bidirectional=True` + `nn.Linear(UNIDADES * 2, salidas)`.
- **Quitar `clipnorm=1.0` / `clip_grad_norm_`:** riesgo de gradientes explosivos (`NaN`) en secuencias largas.
- **Cambiar `[:, -1, :]` por `[:, 0, :]`:** lee el primer paso (ceros en IMDB/ICBHI o hace 48 h en Jena) → colapsa.
- **Poner `"relu"` o `"sigmoid"` en Jena:** impide predecir temperaturas normalizadas negativas o fuera de `[0, 1]`.

---

## 4. Resultados y análisis (20 %)

### Tabla maestra exacta de los 18 modelos (`salidas/resultados_prueba.csv`)
| Dataset (referencia) | Modelo | Keras — principal / secundaria | Keras ép. / tiempo | PyTorch — principal / secundaria | PyTorch ép. / tiempo | Params (K / PT) |
|---|---|---|---|---|---|---|
| **Jena** *(persistencia: RMSE 3.991 / MAE 2.993 °C)* | RNN | RMSE `1.790` / MAE `1.365` °C | 25 / `74.1 s` | RMSE `1.710` / MAE `1.316` °C | 17 / `17.5 s` | 5 441 / 5 505 |
| **Jena** | LSTM | RMSE `1.728` / MAE `1.340` °C | 14 / `48.2 s` | RMSE `1.641` / MAE `1.259` °C | 16 / `18.0 s` | 21 569 / 21 825 |
| **Jena** | **GRU** | **RMSE `1.633` / MAE `1.257` °C** | 14 / `45.9 s` | **RMSE `1.605` / MAE `1.229` °C** | 17 / `18.7 s` | 16 385 / 16 385 |
| **IMDB** *(50/50)* | RNN | Acc `0.8311` / F1 `0.8273` | 8 / `37.0 s` | Acc `0.7961` / F1 `0.7979` | 10 / `5.5 s` | 1 288 321 / 1 288 385 |
| **IMDB** | **LSTM** | **Acc `0.8576` / F1 `0.8661`** | 7 / `24.6 s` | **Acc `0.8563` / F1 `0.8620`** | 10 / `7.8 s` | 1 313 089 / 1 313 345 |
| **IMDB** | GRU | Acc `0.8570` / F1 `0.8614` | 7 / `22.3 s` | Acc `0.8562` / F1 `0.8608` | 10 / `8.5 s` | 1 305 025 / 1 305 025 |
| **ICBHI** *(siempre Normal: F1 0.1802 / Acc 0.5635)* | **RNN** | F1 `0.2683` / Acc `0.4939` | 15 / `16.8 s` | **F1 `0.2907` / Acc `0.4475`** | 9 / `0.9 s` | 5 700 / 5 764 |
| **ICBHI** | LSTM | F1 `0.2441` / Acc `0.4442` | 6 / `4.8 s` | F1 `0.2868` / Acc `0.4508` | 8 / `0.9 s` | 22 020 / 22 276 |
| **ICBHI** | GRU | F1 `0.2825` / Acc `0.4475` | 11 / `8.6 s` | F1 `0.2387` / Acc `0.4707` | 7 / `0.8 s` | 16 772 / 16 772 |

### La historia que cuentan estos números (sin memorizar la tabla entera)
- **Jena (Celdas 22–25):** todas parten el error de persistencia (`3.991 °C`) a menos de la mitad; gana **GRU** (`1.633 / 1.605 °C`). En 48 pasos cortos, RNN simple queda cerca (`0.1–0.2 °C`). Error por hora (GRU Keras): mínimo de madrugada (**`1.05 °C` a las 06:00**) y máximo a las **15:00 (`1.61 °C`)** porque el sol/nubes no se miden. La persistencia se ve corrida 6 h y las RNN suavizan picos (efecto de MSE).
- **IMDB (Celdas 37–41):** con 250 pasos, **LSTM y GRU empatan (`~0.857`) y sacan `+2.5 a +6` pts a SimpleRNN** (prueba en vivo del gradiente desvaneciente). Sobreajustan rápido por el `Embedding` de `1.28 M` pesos (`train 0.95–0.98`, `val_loss` sube desde época 2–3). La accuracy baja con el largo (`0.875 → 0.866 → 0.839 → 0.821` en Keras LSTM), hay sesgo hacia "Positiva" (recall `0.921` pos vs `0.794` neg), y los 4 errores más confiados (`P ≈ 0.996–0.999`) son **ruido de etiqueta del dataset** (una reseña de *"9.5/10 pure genius"* etiquetada `0`).
- **ICBHI (Celdas 55–59) — por qué es un resultado negativo valioso:** F1 macro (`0.239–0.291`) vence a siempre Normal (`0.180`) porque detecta Crepitación (recall `0.40–0.58`), pero apenas ve Sibilancia (`0.04–0.09`) y **nunca predice Ambas (`0.000`, solo 13 casos)**. ¿Por qué? El diagnóstico del notebook lo prueba con números: **estetoscopio** (`0.391` en `AKGC417L` vs `0.721` en `Meditron`), **diagnóstico** (`0.397` en `COPD` vs `0.862` en `Healthy`) y **cambio de distribución** (`20.8 %` sibilancias en test vs `12.4 %` train). Tras corregir desde la ejecución 1 (`acc 0.31–0.37 → 0.44–0.49`), **paramos ahí a propósito** para no seguir afinando mirando test.
- **Keras vs PyTorch:** empatan en calidad salvo `SimpleRNN` en IMDB (`0.8311` vs `0.7961`) porque Keras usa inicialización **ortogonal** (conserva mejor el gradiente en 250 pasos) y PyTorch uniforme. En GPU T4, PyTorch fue **2.5–19× más rápido** (datos en VRAM sin `DataLoader` + cuDNN). En GPU Keras varió ~1 pt en IMDB por no determinismo de cuDNN.
- **Mejoras (Informe §6):** Jena (ventana más larga / multi-horizonte); IMDB (GloVe, BiLSTM o Transformers → P6); ICBHI (log-mel + CNN-RNN, normalización por grabación, *data augmentation* de audio).

### Código clave y trampas de evaluación (Celdas 23–24, 40, 56–58)
- `modelo.predict(...)[:, 0]` (Jena): aplana `(N, 1) → (N,)` para evitar broadcasting `(10467, 10467)`.
- `fechas[fin_val + PASOS_ENTRADA + HORIZONTE - 1:]`: alinea el error con la hora real del objetivo (+53 h).
- `errores[np.argsort(-seguridad)]` (IMDB): ordena los fallos más confiados primero para destapar ruido de etiqueta.
- `zero_division=0` y `labels=[0, 1, 2, 3]` (ICBHI): evita crash cuando una clase ("Ambas") nunca se predice.
- `plt.savefig(...)` siempre **antes** de `plt.show()` o guarda en blanco.
- **Trampa en vivo:** re-ejecutar Celdas 23, 38 o 56 sin resetear `resultados_globales = []` duplica filas y rompe las barras de Celda 62.

---

## 5. Banco rápido de preguntas trampa y tip de ejecución en vivo

1. **¿Por qué hay PyTorch si el formulario dice `(Tensorflow)`?** → Todo está completo en Keras (9 modelos `.keras`); PyTorch (9 `.pt`) es una réplica de valor añadido para comparar velocidad, parámetros e inicialización.
2. **¿Por qué LSTM/GRU ganan claro en IMDB, por poco en Jena y empatan en ICBHI?** → IMDB tiene 250 pasos (gradiente desvaneciente); Jena solo 48 pasos con señal reciente; en ICBHI el techo son los datos (90 pacientes, 4 estetoscopios, 83 % EPOC).
3. **¿Por qué `SimpleRNN` de Keras (`0.8311`) venció a PyTorch (`0.7961`) en IMDB?** → Inicialización recurrente **ortogonal** en Keras vs uniforme en PyTorch. Con compuertas (LSTM/GRU) empatan.
4. **¿Por qué PyTorch tiene +64 params en RNN y +256 en LSTM, pero igual en GRU?** → PyTorch guarda 2 sesgos (`bias_ih` + `bias_hh`), Keras 1 en RNN/LSTM y 2 en GRU (`reset_after=True` por cuDNN).
5. **¿Por qué pre-padding en IMDB e ICBHI?** → Porque leemos el último paso `[:, -1, :]` sin máscara; con post-padding terminaría leyendo ceros.
6. **¿Por qué no barajar Jena ni dividir ICBHI por ciclos?** → Fuga temporal (47/48 h compartidas) y fuga por paciente/estetoscopio.
7. **¿Por qué `Embedding(20000, 64)` en vez de one-hot?** → Evita vectores dispersos gigantes de 20 000 ceros y aprende similitud semántica en 64 dimensiones.
8. **¿Por qué viento `(x, y)` y hora/año `sin/cos`?** → Variables circulares: `359°` y `1°` (o `23:00` y `00:00`) son vecinos; promediar grados da `180°` falso.
9. **¿ICBHI con accuracy `0.45–0.49` (< `0.564` de siempre Normal) está mal?** → No: decir siempre Normal saca F1 macro `0.180` (0 anomalías); nuestras redes suben F1 a `0.24–0.29` y explican el techo por estetoscopio (`0.39` vs `0.72`) y EPOC (`0.40` vs `0.86`).
10. **¿Por qué no seguiste afinando ICBHI tras la ejecución 1?** → Porque ese ajuste se hizo tras mirar prueba; seguir afinando contaminaría el test convirtiéndolo en validación.

### Tip de ejecución en vivo (sin esperar 10 min)
`practica5_rnn.ipynb` no tiene bandera `MODO_PRUEBA` (corrió en Colab T4 en ~10 min). En vivo:
1. **Recarga al instante desde `DIR_SALIDAS`:**
   ```python
   gru_jena_keras = keras.models.load_model(os.path.join(DIR_SALIDAS, "modelo_jena_GRU_Keras.keras"))
   gru_jena_pt = RedRecurrente("GRU", 19, 1).to(dispositivo)
   gru_jena_pt.load_state_dict(torch.load(os.path.join(DIR_SALIDAS, "modelo_jena_GRU_PyTorch.pt"), map_location=dispositivo))
   gru_jena_pt.eval()
   ```
2. **Prueba relámpago en Colab T4:** pon `TIPOS_RNN = ["GRU"]` (Celda 5) y `EPOCAS = 2–3` (`< 1–3 s` en PyTorch, `~4–10 s` en Keras; ICBHI recarga `icbhi_mfcc.npz` en `< 1 s`).
3. **En PC local (Windows CPU):** muestra notebook ejecutado + `resultados_prueba.csv` + `informe_practica5.pdf`; si pide correr algo, usa 1 modelo y `EPOCAS = 1–2`.
