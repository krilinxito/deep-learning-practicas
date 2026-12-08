---
titulo: Guía de defensa y revisión — Práctica 5
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica5
conceptos: [red-neuronal-recurrente, lstm, gru, gradiente-desvaneciente, series-de-tiempo, codificacion-ciclica, tokenizacion, padding-de-secuencias, embeddings, mfcc, metricas-de-regresion, division-por-grupos, pesos-de-clase, aprendizaje-supervisado, clasificacion, regresion, desbalance-de-clases, valores-faltantes, estandarizacion-z-score, one-hot-encoding, train-test-split, conjunto-de-validacion, fuga-de-informacion, correlacion-de-pearson, histograma-y-boxplot, funciones-de-activacion, dropout, funcion-de-perdida, optimizador-adam, descenso-del-gradiente, epocas-y-lotes, early-stopping, tensorflow-keras, pytorch, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, validacion-cruzada]
---

# Guía de defensa y revisión — Práctica 5: Redes Neuronales Recurrentes (RNN, LSTM, GRU) en series de tiempo, texto y sonido

> **Referencias de esta práctica:**
> - [[practica5/GUIA_DUMMIES|Guía conceptual completa]] (teoría en español llano y narrativa de decisiones)
> - [[practica5/GUIA_CODIGO|Guía línea por línea completa]] (las 40 celdas de código explicadas línea por línea)
> - Notebook ejecutable: `practica5_rnn.ipynb` (65 celdas totales: 25 Markdown + 40 de código · Colab GPU T4: `https://colab.research.google.com/drive/1z0SGUSNYakh5N7o0MEdcRnEshJ1eOapT`)
> - Informe entregado: `informe/informe_practica5.pdf` (fuente: `informe/informe_practica5.tex`)
> - Salidas y tabla maestra: `salidas/resultados_prueba.csv` (y en Google Drive `Mi unidad/practica5/salidas/`: los 18 modelos `.keras`/`.pt`, 18 historiales `.csv`, `icbhi_mfcc.npz` y `comparacion_modelos.png`)

---

## Ficha rápida para el formulario y mapa de navegación

### Qué escribir en el formulario impreso
| Campo del formulario impreso | Texto exacto listo para copiar |
|---|---|
| **`DATASET SECUENCIAS:`** | **Weather Jena (Jena Climate 2009–2016)** — serie temporal climática multivariante (Instituto Max Planck, 420 551 filas cada 10 min → 70 129 filas horarias, 19 variables tras ingeniería; regresión de temperatura a +6 h con ventanas de 48 h) |
| **`DATASET SONIDO:`** | **Respiratory Sound Database (ICBHI 2017)** — 920 grabaciones pulmonares de 126 pacientes (6 898 ciclos respiratorios en 4 clases: Normal, Crepitación, Sibilancia, Ambas; 20 MFCC cada 32 ms → 157 × 20) |
| **`DATASET TEXTO:`** | **IMDB Reviews (Large Movie Review Dataset, Stanford)** — 50 000 reseñas de cine en texto crudo balanceadas 50/50 (25 000 train + 25 000 test; clasificación binaria de sentimiento, vocabulario 20 000, secuencias de 250 tokens + Embedding 64) |

> **Cómo presentar el criterio 3 (`Implementación del modelo (Tensorflow) — 40 %`) al docente:**
> El formulario impreso indica `(Tensorflow)` como requisito principal. En el notebook **se cumplió al 100 % en TensorFlow/Keras** (las 3 arquitecturas `SimpleRNN`, `LSTM` y `GRU` sobre los 3 datasets = 9 modelos `.keras`). Además, como valor añadido para el informe comparativo, se replicaron **exactamente las mismas 3 arquitecturas en PyTorch** (`RedRecurrente(nn.Module)` con paridad estricta de hiperparámetros, recorte de gradiente, early stopping y pesos de clase = otros 9 modelos `.pt`, total **18 entrenamientos**). Al defender el criterio 3, muestra **primero** `crear_modelo_keras` y `entrenar_keras` (TensorFlow/Keras) y enseguida resalta la réplica en PyTorch como verificación cruzada que permite comparar velocidad en GPU, conteo de parámetros e inicialización ortogonal vs. uniforme.

### Tabla resumen de la rúbrica oficial (Práctica 5)
| # | Criterio de la rúbrica | Peso | Celdas del notebook (`practica5_rnn.ipynb`) | Sección del informe (`informe_practica5.pdf`) |
|---|---|---|---|---|
| **1** | Selección y descripción del dataset | **20 %** | Celdas 1–3 (entorno), **7–13** (Jena), **26–31** (IMDB), **42–47** (ICBHI) | §1 (*Datasets y planteamiento*) y §2 (*Exploración*) |
| **2** | Fase de análisis y preprocesamiento | **20 %** | **8–18** (Jena), **27–33** (IMDB), **43–51** (ICBHI) | §2 (*Exploración y preprocesamiento*) |
| **3** | Implementación del modelo (Tensorflow) *(+ réplica en PyTorch)* | **40 %** | **4–6** (arquitecturas y bucles comunes), **19–20** (Jena), **34–35** (IMDB), **52–53** (ICBHI), **63** (guardado) | §3 (*Arquitectura y justificación*) |
| **4** | Resultados y análisis | **20 %** | **21–25** (Jena), **36–41** (IMDB), **54–59** (ICBHI), **60–65** (comparación global y conclusiones) | §4 (*Resultados*), §5 (*Análisis de resultados*) y §6 (*Conclusiones y mejoras*) |

### Mapa rápido de navegación ("¿Dónde haces X?")
| Dominio | Si el profesor pregunta "¿dónde...?" | Celda del notebook (Código #) | Funciones / variables clave | Archivo de salida |
|---|---|---|---|---|
| **Común** | Detectas Colab/local, montas Drive, cargas Kaggle y fijas semillas | **Celda 3** (Código #1) | `EN_COLAB`, `DIR_DATOS`, `DIR_SALIDAS`, `SEMILLA = 42`, `dispositivo` | Crea `salidas/` |
| **Común** | Defines `SimpleRNN` / `LSTM` / `GRU` en Keras y PyTorch | **Celda 5** (Código #2) | `crear_modelo_keras`, `class RedRecurrente(nn.Module)`, `UNIDADES = 64`, `TASA_DROPOUT = 0.3` | — |
| **Común** | Compilas/entrenas Keras y PyTorch (clipnorm, early stopping, lotes GPU) | **Celda 6** (Código #3) | `entrenar_keras`, `lotes_pytorch`, `entrenar_pytorch`, `calcular_metrica`, `predecir_pytorch`, `graficar_curvas` | `historial_*.csv` |
| **Jena** | Descargas, inspeccionas fechas, cazas `-9999` y graficas ciclos/correlaciones | **Celdas 8–12** (Código #4–#8) | `jena`, `columnas_negativas`, `diferencias`, `correlaciones` | Gráficas EDA |
| **Jena** | Limpias `-9999`, pasas viento a `(x, y)`, remuestreas `1h` y agregas `sin/cos` | **Celda 15** (Código #9) | `jena_limpio`, `jena_horario`, `viento x/y`, `hora sen/cos`, `año sen/cos` | 70 129 × 19 |
| **Jena** | Haces división cronológica 70/15/15, Z-score sin fuga y ventanas 48 h → +6 h | **Celda 16** (Código #10) | `PASOS_ENTRADA = 48`, `HORIZONTE = 6`, `crear_ventanas`, `media_jena`, `desviacion_jena` | `(49037, 48, 19)` |
| **Jena** | Calculas la línea base de persistencia en °C | **Celda 18** (Código #11) | `a_grados`, `prediccion_persistencia`, `rmse_persistencia = 3.991` | Consola |
| **Jena** | Entrenas los 6 modelos y evalúas RMSE/MAE, semana y error por hora | **Celdas 20, 22–24** (Código #12–#15) | `EPOCAS_JENA = 30`, `modelos_jena`, `tabla_jena`, `error_por_hora` | `historial_jena_*.csv` |
| **IMDB** | Descargas `aclImdb_v1.tar.gz` crudo y lees los 50 000 `.txt` | **Celdas 27–28** (Código #16–#17) | `leer_resenas`, `textos_train_imdb`, `etiquetas_train_imdb` | `[12500, 12500]` |
| **IMDB** | Limpias `<br />`, tokenizas, mides longitudes y calculas polaridad | **Celdas 29–30** (Código #18–#19) | `limpiar_y_tokenizar`, `largos`, `conteo_palabras`, `polaridad` | Histogramas + listas |
| **IMDB** | Armas vocabulario 20 000, pre-padding/truncado a 250 y split estratificado | **Celda 33** (Código #20) | `TAMANO_VOCABULARIO = 20000`, `LARGO_SECUENCIA = 250`, `codificar_y_rellenar`, `es_val` | `(20000, 250)` |
| **IMDB** | Entrenas los 6 modelos, graficas curvas, matrices, errores seguros y longitud | **Celdas 35, 37–40** (Código #21–#25) | `EPOCAS_IMDB = 10`, `modelos_imdb`, `probabilidades_imdb`, `seguridad`, `grupos` | `historial_imdb_*.csv` |
| **ICBHI** | Descargas de Kaggle (deduplicando `.wav`), lees ciclos y espectrogramas | **Celdas 43–46** (Código #26–#29) | `rutas_wav`, `ciclos`, `diagnosticos`, `NOMBRES_CLASES_ICBHI`, `FRECUENCIA = 4000` | 6 898 ciclos, STFT |
| **ICBHI** | Cortas ciclos a 5 s (silencio al inicio) y extraes 20 MFCC con caché | **Celda 49** (Código #30) | `DURACION_FIJA = 5.0`, `N_MFCC = 20`, `librosa.feature.mfcc`, `icbhi_mfcc.npz` | `(6898, 157, 20)` |
| **ICBHI** | Divides por paciente (`StratifiedGroupKFold`), normalizas y calculas pesos | **Celdas 50–51** (Código #31–#32) | `StratifiedGroupKFold`, `media_mfcc` (`axis=(0, 1)`), `pesos_clases_icbhi` | 90 / 18 / 18 pacientes |
| **ICBHI** | Entrenas los 6 modelos, evalúas F1 macro, 6 matrices y análisis por equipo | **Celdas 53, 55–58** (Código #33–#37) | `EPOCAS_ICBHI = 40`, `modelos_icbhi`, `tabla_icbhi`, `ciclos_prueba.groupby("equipo")` | `historial_icbhi_*.csv` |
| **Global** | Exportas tabla de 18 modelos, gráfica comparativa y guardas `.keras` / `.pt` | **Celdas 61–63** (Código #38–#40) | `tabla_resultados`, `comparacion_modelos.png`, `.save(...)`, `torch.save(...)` | `resultados_prueba.csv`, 18 modelos |

---

## 1. Selección y descripción del dataset (20 %)

### Qué responder y por qué
La práctica exige elegir **un dataset de cada tipo de secuencia** (serie de tiempo, texto y sonido) donde el **orden temporal importa** y un modelo de foto fija (MLP/CNN) no captura la dinámica secuencial sin rediseño. Los tres se descargan de forma **100 % programática** y cubren tres tareas de [[aprendizaje-supervisado]] distintas:

#### A. Secuencias / Serie de tiempo — Weather Jena (Jena Climate 2009–2016)
- **Fuente y tamaño:** estación meteorológica del Instituto Max Planck de Biogeoquímica en Jena (Alemania), versión oficial publicada por TensorFlow (`jena_climate_2009_2016.csv.zip`). Contiene **420 551 filas** medidas cada **10 minutos** (del `01/01/2009` al `01/01/2017`, 8 años) y **15 columnas** (`Date Time` + 14 variables meteorológicas `float64`: presión, temperatura `T (degC)`, temperatura potencial `Tpot`, punto de rocío, humedad, presiones de vapor, densidad del aire y viento).
- **Tarea y justificación:** [[regresion]] multivariante de [[series-de-tiempo]] — predecir la **temperatura dentro de 6 horas** usando las **48 horas previas** de todas las variables. Es el benchmark clásico para evaluar RNN/LSTM/GRU en series temporales porque presenta ciclos diario y anual claros y múltiples sensores correlacionados. Métrica principal: **RMSE en °C** (secundaria: MAE en °C, [[metricas-de-regresion]]).

#### B. Texto — IMDB Reviews (Large Movie Review Dataset, Stanford)
- **Fuente y tamaño:** Maas et al. (Stanford, 2011), descargado en **texto crudo** (`aclImdb_v1.tar.gz`, 50 000 archivos `.txt` separados en `train/` y `test/` con `neg/` y `pos/`). Son **25 000 reseñas de entrenamiento y 25 000 de prueba**, perfectamente balanceadas (**50 % / 50 %**, `[12500, 12500]`).
- **Tarea y justificación:** [[clasificacion]] binaria de sentimiento (negativa $\le 4/10$ vs. positiva $\ge 7/10$). Se descargó el texto crudo —y no `keras.datasets.imdb` ya numerado— para realizar a mano la limpieza de HTML (`<br />`), la [[tokenizacion]], el vocabulario y el [[padding-de-secuencias]]. Las secuencias largas (250 palabras) permiten comprobar en la práctica el efecto del [[gradiente-desvaneciente]] de la RNN simple frente a [[lstm|LSTM]] y [[gru|GRU]]. Métrica principal: **accuracy** (válida al estar 50/50 balanceado) y **F1** ([[metricas-de-clasificacion]]).

#### C. Sonido — Respiratory Sound Database (ICBHI 2017)
- **Fuente y tamaño:** desafío oficial ICBHI 2017 (`vbookshelf/respiratory-sound-database` vía `kagglehub`). Contiene **920 grabaciones `.wav`** de auscultación pulmonar de **126 pacientes**, cada una con un `.txt` pareado que anota cada ciclo respiratorio (`inicio`, `fin`, `crepitación`, `sibilancia`) y `patient_diagnosis.csv` con el diagnóstico médico (64 COPD/EPOC, 26 Healthy, 14 URTI, 7 Bronchiectasis, 6 Bronchiolitis, 6 Pneumonia, 2 LRTI, 1 Asthma). En total suma **6 898 ciclos respiratorios**.
- **Tarea y justificación:** [[clasificacion]] multiclase en **4 clases** (`clase = int(crepitacion) + 2 * int(sibilancia)` → `0` Normal `52.8 %`, `1` Crepitación `27.0 %`, `2` Sibilancia `12.8 %`, `3` Ambas `7.3 %`). Es un problema clínico real con fuerte [[desbalance-de-clases]], múltiples estetoscopios y tasas de muestreo heterogéneas (`44 100`, `4 000` y `10 000 Hz`). Métrica principal: **F1 macro** (no accuracy, porque predecir siempre "Normal" ya da `56.4 %` de accuracy con F1 macro `0.180`).

### Dónde mostrarlo
- **Notebook:** Celda 1 (resumen), **Celda 3** (Código #1: entorno, Colab/local, credenciales Kaggle, semillas), **Celdas 7–13** (Jena), **Celdas 26–31** (IMDB), **Celdas 42–47** (ICBHI).
- **Informe:** Sección 1 (*Datasets y planteamiento*) y primeros hallazgos de Sección 2 (*Exploración y preprocesamiento*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Entorno portátil Colab/local y semillas (Celda 3 / Código #1, extracto):**
```python
EN_COLAB = "google.colab" in sys.modules
if EN_COLAB:
    from google.colab import drive, userdata
    drive.mount("/content/drive")
    DIR_DATOS = "/content/datos"                                  # disco local de Colab (rápido, temporal)
    DIR_SALIDAS = "/content/drive/MyDrive/practica5/salidas"      # Drive (permanente)
    os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
    os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
else:
    DIR_DATOS = "datos"
    DIR_SALIDAS = "salidas"
...
SEMILLA = 42
keras.utils.set_random_seed(SEMILLA)
torch.manual_seed(SEMILLA)
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
```

**Bloque B — Carga de los 3 datasets (extractos reales de Celdas 8, 27, 43 y 44):**
```python
# Jena (Celda 8 / Código #4)
ruta_zip = keras.utils.get_file(
    "jena_climate_2009_2016.csv.zip",
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
    cache_dir=DIR_DATOS, cache_subdir="jena")
jena = pd.read_csv(ruta_zip)

# IMDB crudo (Celda 27 / Código #16)
def leer_resenas(particion):
    textos, etiquetas = [], []
    for etiqueta, carpeta in [(0, "neg"), (1, "pos")]:
        for ruta in sorted(glob.glob(os.path.join(carpeta_imdb, particion, carpeta, "*.txt"))):
            with open(ruta, encoding="utf8") as f:
                textos.append(f.read())
            etiquetas.append(etiqueta)
    return textos, np.array(etiquetas)

# ICBHI deduplicado + anotaciones de ciclos (Celdas 43–44 / Código #26–#27)
carpeta_icbhi = kagglehub.dataset_download("vbookshelf/respiratory-sound-database")
rutas_wav, nombres_vistos = [], set()
for ruta in sorted(glob.glob(os.path.join(carpeta_icbhi, "**", "*.wav"), recursive=True)):
    if os.path.basename(ruta) not in nombres_vistos:          # por si el zip trae carpetas repetidas
        nombres_vistos.add(os.path.basename(ruta))
        rutas_wav.append(ruta)
...
informacion = soundfile.info(ruta)
anotaciones = np.loadtxt(ruta[:-4] + ".txt", ndmin=2)
for inicio, fin, crepitacion, sibilancia in anotaciones:
    filas_ciclos.append({
        "archivo": ruta, "paciente": int(partes[0]), "zona": partes[2], "equipo": partes[4],
        "inicio": inicio, "fin": fin, "duracion": fin - inicio,
        "clase": int(crepitacion) + 2 * int(sibilancia),
    })
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `DIR_DATOS = "/content/datos"` vs `DIR_SALIDAS = "/content/drive/..."` | Datos en el SSD local de Colab (rápido para leer 50 000 `.txt` y 920 `.wav`); salidas en Drive para no perder modelos ni caché al cerrar sesión. |
| `userdata.get("KAGGLE_KEY")` | Lee la credencial desde *Secrets* de Colab para que la API key nunca quede expuesta en el notebook compartido. |
| `sorted(glob.glob(...))` | Orden alfabético determinista de archivos entre sistemas operativos. **Ojo en IMDB:** deja las 12 500 `neg` primero y las 12 500 `pos` después. |
| `if os.path.basename(ruta) not in nombres_vistos:` | El paquete de Kaggle de ICBHI duplica subcarpetas con los mismos `.wav`; sin este `set`, cargaríamos 1 840 archivos (el doble) causando [[fuga-de-informacion]]. |
| `soundfile.info(ruta)` | Lee frecuencia de muestreo y duración solo desde la cabecera del `.wav`, sin decodificar todo el audio (instantáneo). |
| `np.loadtxt(..., ndmin=2)` | Garantiza arreglo 2D incluso si un `.txt` tiene solo un ciclo respiratorio (sin `ndmin=2`, desempaquetar `for inicio, fin, ...` falla). |
| `int(crepitacion) + 2 * int(sibilancia)` | Codificación binaria limpia de 2 bits en 4 clases excluyentes (`0` Normal, `1` Crepitación, `2` Sibilancia, `3` Ambas). |

> Para el detalle completo de imports, lectura de `patient_diagnosis.csv` y gráficas iniciales, ver [[practica5/GUIA_CODIGO|la guía línea por línea (Celdas #1, #4, #16–#17, #26–#29)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **¿Qué pasa si quitas `if os.path.basename(ruta) not in nombres_vistos:` en Celda 43?** Se cargan 1 840 `.wav` duplicados, se duplica el tiempo de extracción de MFCC y los ciclos repetidos contaminarían la evaluación.
- **¿Qué pasa si usas `keras.datasets.imdb` en vez de `aclImdb_v1.tar.gz`?** Ya vendría pre-tokenizado con enteros: no podrías mostrar la limpieza de `<br />`, el conteo de palabras polarizadas ni el control manual del vocabulario.
- **¿Qué pasa si quitas `header=None` en `pd.read_csv(ruta_diagnosticos, header=None, ...)` (Celda 43)?** El primer paciente (`101,URTI`) se toma como cabecera de columna, perdiendo al paciente 101 y rompiendo el `merge(..., on="paciente")`.
- **¿Qué pasa si pones `DIR_DATOS` dentro de Google Drive?** Leer 50 000 `.txt` y 920 `.wav` por FUSE/Drive multiplica la latencia y puede causar desconexiones o *timeouts*.

---

## 2. Fase de análisis y preprocesamiento (20 %)

### Qué responder y por qué
Regla transversal en los tres dominios: **nada de lo que se aprende de los datos** (medias/desviaciones Z-score, vocabulario de IMDB, pesos de clase de ICBHI) **puede mirar validación ni prueba**, evitando cualquier [[fuga-de-informacion]].

#### A. Weather Jena (Serie de tiempo)
- **Hallazgos de la EDA (Celdas 9–13):**
  - Aunque `isna().sum().sum() == 0`, `describe()` revela **[[valores-faltantes]] ocultos codificados como `-9999`** en `wv (m/s)` (18 filas) y `max. wv (m/s)` (20 filas), inflando la desviación del viento a ~65 m/s.
  - Hay **327 fechas duplicadas**, saltos de 20–30 min y 2 retrocesos temporales.
  - Fuertes ciclos **anual** (−23 °C a +37 °C) y **diario** (~10 °C en julio).
  - [[correlacion-de-pearson|Correlación]] altísima con `T (degC)`: `Tpot (K)` (`0.997`), `VPmax` (`0.951`), `Tdew` (`0.896`), `rho` (`-0.963`, aire caliente = menos denso); viento y presión ≈ `0`.
- **Pipeline de preprocesamiento (Celdas 15–18):**
  1. Reemplazar `-9999` → `0.0` (no existe viento negativo).
  2. **Viento a vector cartesiano `(x, y)`** (`v·cos θ`, `v·sin θ`) **antes** de promediar por hora, porque la dirección en grados es circular (el promedio de 359° y 1° daría 180° = Sur en vez de Norte).
  3. Quitar duplicados, remuestrear a **1 hora** (`resample("1h").mean()` → **70 129 filas**, 6× menos ruido/cómputo) e interpolar linealmente las **88 horas vacías**.
  4. **[[codificacion-ciclica|Codificación cíclica]]** (`hora sen/cos`, `año sen/cos`) para que `23:00` y `00:00` (o dic y ene) queden contiguos → **19 variables**.
  5. **División cronológica 70 / 15 / 15** sin barajar (`2009–2014-08-08` train, `2014-08-08–2015-10-20` val, `2015-10-20–2017-01-01` test).
  6. **[[estandarizacion-z-score|Estandarización Z-score]]** usando `media_jena` y `desviacion_jena` **solo de `valores[:fin_train]`** (`media_T = 9.11 °C`, `desviacion_T = 8.64 °C`).
  7. **Ventanas deslizantes** (`PASOS_ENTRADA = 48`, `HORIZONTE = 6`) dentro de cada tramo sin cruzar fronteras → train `(49037, 48, 19)`, val `(10466, 48, 19)`, test `(10467, 48, 19)`.
  8. **Línea base de persistencia** ("en 6 h hará la misma T que ahora"): **RMSE `3.991 °C` / MAE `2.993 °C`**.

#### B. IMDB Reviews (Texto)
- **Hallazgos de la EDA (Celdas 28–31):**
  - Longitud muy asimétrica: media **233.7**, mediana **174.0**, percentil 90 = **458.0**, mínimo **10**, máximo **2 473** palabras. La distribución es igual en positivas y negativas (la longitud no delata la clase).
  - **58.7 %** (14 665) de las reseñas de entrenamiento contienen etiquetas HTML `<br />`.
  - **87 171 palabras distintas** en train; las más frecuentes son *stopwords* (`the`, `and`, `a`, `of`) y las más polarizadas (en $\ge 200$ reseñas) son muy claras (`unfunny`, `waste`, `pointless`, `worst` vs. `wonderful`, `outstanding`, `magnificent`, `gem`).
- **Pipeline de preprocesamiento (Celdas 29 y 33):**
  1. Limpieza (`lower().replace("<br />", " ")`) y **[[tokenizacion]]** con regex `r"[a-z0-9']+"` (conserva contracciones negativas como `don't`, `shouldn't`).
  2. **Vocabulario de 20 000 tokens** construido **solo con train**: `0 = <PAD>`, `1 = <OOV>`, `2..19999` las 19 998 palabras más frecuentes → cubre el **97.2 %** de las palabras del entrenamiento.
  3. **Truncado y [[padding-de-secuencias|pre-padding]] a `LARGO_SECUENCIA = 250`**: se conservan las **últimas 250 palabras** (`[-250:]`, truncando el **30.2 %** de reseñas) y el relleno con `0` va **al inicio** para que la RNN termine de leer palabras reales justo antes de entregar su último estado oculto.
  4. **Validación estratificada manual** (`2 500` negativas + `2 500` positivas con `RandomState(42).choice(..., replace=False)`) porque `X_completo_imdb` viene ordenado `[12500 neg, 12500 pos]` → train `(20000, 250)`, val `(5000, 250)`, test `(25000, 250)`.
  5. **[[embeddings|Embeddings]] vs. [[one-hot-encoding|One-hot]]:** un one-hot crearía vectores dispersos de 20 000 ceros/unos sin noción de similitud; `Embedding(20000, 64)` aprende vectores densos de 64 dimensiones.

#### C. Respiratory Sound Database / ICBHI 2017 (Sonido)
- **Hallazgos de la EDA (Celdas 44–47):**
  - Fuerte [[desbalance-de-clases]]: Normal `52.8 %` (3 642), Crepitación `27.0 %` (1 864), Sibilancia `12.8 %` (886), Ambas `7.3 %` (506).
  - **Dominio de un diagnóstico:** los 64 pacientes con **EPOC (COPD)** concentran el **83.3 %** de los ciclos y casi todas las anomalías (`95 %` crepitaciones, `85 %` sibilancias, `97 %` Ambas); los 26 sanos tienen 303 normales y solo 19 anormales.
  - **Heterogeneidad técnica:** 4 estetoscopios (`AKGC417L` 63 %, `Meditron` 21 %, `LittC2SE`, `Litt3200`) y 3 tasas de muestreo (`44 100 Hz` en 824 grabaciones, `4 000 Hz` en 90, `10 000 Hz` en 6).
  - Duración de ciclos: media `2.70 s`, mediana `2.54 s`, 75 % `< 3.37 s`, máx `16.16 s`. En espectrogramas STFT, las crepitaciones son chasquidos verticales y las sibilancias líneas horizontales (200–400 Hz).
- **Pipeline de preprocesamiento (Celdas 49–51):**
  1. **Remuestreo uniforme a `FRECUENCIA = 4000 Hz`:** por Nyquist captura hasta `2 000 Hz`, donde vive la señal pulmonar.
  2. **Segmentación a `DURACION_FIJA = 5.0 s` (`20 000` muestras):** recorte a 20 000 y **silencio al inicio (pre-padding)** igual que en IMDB.
  3. **Extracción de 20 [[mfcc|MFCC]]** (`n_fft=256` = 64 ms, `hop_length=128` = 32 ms) y trasposición `mfcc.T` → `(6898, 157, 20)` (guardado en caché `icbhi_mfcc.npz` en Drive).
  4. **[[division-por-grupos|División estratificada por paciente]]** con doble `StratifiedGroupKFold` (`n_splits=7` para test y `n_splits=6` sobre el resto para val) → **90 train (4 908 ciclos) / 18 val (1 085) / 18 prueba (905)** y **0 pacientes en común**.
  5. **Z-score por coeficiente MFCC** (`axis=(0, 1)`, solo sobre `mascara_train`) porque el MFCC #0 ronda `-500` y los demás `±50`.
  6. **[[pesos-de-clase|Pesos de clase suavizados]]** con raíz cuadrada (`sqrt(N / (4 * n_c))`): Normal `0.69`, Crepitación `0.97`, Sibilancia `1.42`, Ambas `1.71` (más estables que `"balanced"` puro, que sobrepredicía las clases raras en la ejecución 1).

### Dónde mostrarlo
- **Notebook:** Jena **Celdas 9–18** (Código #5–#11), IMDB **Celdas 29–33** (Código #18–#20), ICBHI **Celdas 44–51** (Código #27–#32).
- **Informe:** Sección 2 (*Exploración y preprocesamiento*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Jena: limpieza, viento vectorial, codificación cíclica y ventanas sin fuga (Celdas 15–16 / Código #9–#10):**
```python
# Celda 15 (Código #9) — limpieza, viento (x,y), remuestreo y sin/cos
for columna in columnas_negativas:
    jena_limpio.loc[jena_limpio[columna] == -9999, columna] = 0.0
radianes = jena_limpio["wd (deg)"] * np.pi / 180
jena_limpio["viento x"] = jena_limpio["wv (m/s)"] * np.cos(radianes)
jena_limpio["viento y"] = jena_limpio["wv (m/s)"] * np.sin(radianes)
...
jena_limpio = jena_limpio.drop_duplicates(subset="Date Time").set_index("Date Time")
jena_horario = jena_limpio.resample("1h").mean().interpolate(method="linear")
segundos = jena_horario.index.map(pd.Timestamp.timestamp).to_numpy()
jena_horario["hora sen"] = np.sin(segundos * 2 * np.pi / DIA)
jena_horario["hora cos"] = np.cos(segundos * 2 * np.pi / DIA)
jena_horario["año sen"] = np.sin(segundos * 2 * np.pi / ANIO)
jena_horario["año cos"] = np.cos(segundos * 2 * np.pi / ANIO)

# Celda 16 (Código #10) — split cronológico, Z-score solo train y ventanas
fin_train = int(n_total * 0.70)
fin_val = int(n_total * 0.85)
media_jena = valores[:fin_train].mean(axis=0)
desviacion_jena = valores[:fin_train].std(axis=0)
valores_normalizados = (valores - media_jena) / desviacion_jena

def crear_ventanas(datos, inicio, fin):
    X, y = [], []
    for posicion in range(inicio, fin - PASOS_ENTRADA - HORIZONTE + 1):
        X.append(datos[posicion:posicion + PASOS_ENTRADA])
        y.append(datos[posicion + PASOS_ENTRADA + HORIZONTE - 1, COLUMNA_OBJETIVO])
    return np.array(X, dtype="float32"), np.array(y, dtype="float32")
```

**Bloque B — IMDB: tokenización, pre-padding/truncado y validación estratificada (Celdas 29 y 33 / Código #18 y #20):**
```python
def limpiar_y_tokenizar(texto):
    texto = texto.lower().replace("<br />", " ")
    return re.findall(r"[a-z0-9']+", texto)

def codificar_y_rellenar(lista_tokens):
    matriz = np.zeros((len(lista_tokens), LARGO_SECUENCIA), dtype="int64")
    for fila in range(len(lista_tokens)):
        numeros = []
        for palabra in lista_tokens[fila]:
            numeros.append(palabra_a_numero.get(palabra, 1))
        numeros = numeros[-LARGO_SECUENCIA:]              # truncar: se conservan las últimas palabras
        matriz[fila, LARGO_SECUENCIA - len(numeros):] = numeros   # relleno con 0 al inicio
    return matriz
```

**Bloque C — ICBHI: extracción MFCC, división por paciente, Z-score y pesos (Celdas 49–50 / Código #30–#31):**
```python
# Celda 49 (Código #30) — silencio al inicio + MFCC + trasposición
for archivo, grupo in ciclos.groupby("archivo", sort=False):
    audio_completo, _ = librosa.load(archivo, sr=FRECUENCIA)
    for indice, fila in grupo.iterrows():
        segmento = audio_completo[int(fila["inicio"] * FRECUENCIA):int(fila["fin"] * FRECUENCIA)]
        segmento = segmento[:MUESTRAS_FIJAS]                                  # recortar
        relleno = np.zeros(MUESTRAS_FIJAS, dtype="float32")
        relleno[MUESTRAS_FIJAS - len(segmento):] = segmento                  # silencio al inicio
        mfcc = librosa.feature.mfcc(y=relleno, sr=FRECUENCIA, n_mfcc=N_MFCC, n_fft=256, hop_length=128)
        secuencias.append((indice, mfcc.T))                                   # (pasos, coeficientes)

# Celda 50 (Código #31) — StratifiedGroupKFold + Z-score + pesos suavizados
divisor = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEMILLA)
indices_resto, indices_prueba = next(divisor.split(X_icbhi, y_icbhi, grupos_pacientes))
divisor = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEMILLA)
posiciones_train, posiciones_val = next(divisor.split(X_icbhi[indices_resto], y_icbhi[indices_resto],
                                                      grupos_pacientes[indices_resto]))
media_mfcc = X_icbhi[mascara_train].mean(axis=(0, 1))
desviacion_mfcc = X_icbhi[mascara_train].std(axis=(0, 1))
X_icbhi_normalizado = (X_icbhi - media_mfcc) / desviacion_mfcc
for clase in range(4):
    pesos_clases_icbhi[clase] = float(np.sqrt(len(y_train_icbhi) / (4 * conteo_train[clase])))
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `fin - PASOS_ENTRADA - HORIZONTE + 1` y `posicion + PASOS_ENTRADA + HORIZONTE - 1` | Asegura que ninguna ventana cruce del tramo de train al de val/prueba y evita error *off-by-one* (el último paso de `X` es `posicion + 47`; `+ 6` es `posicion + 53`). |
| `valores[:fin_train].mean(axis=0)` | Estandarización sin [[fuga-de-informacion]]: validación y prueba se escalan con la media y desviación del pasado (train). |
| `dtype="int64"` en `codificar_y_rellenar` | `nn.Embedding` en PyTorch exige índices enteros (`torch.long`); en `float32` lanzaría `RuntimeError`. |
| `numeros[-LARGO_SECUENCIA:]` y `matriz[fila, LARGO_SECUENCIA - len(numeros):] = numeros` | Conserva el final de la reseña (donde suele ir el veredicto) y deja los ceros `<PAD>` a la izquierda para que la RNN acabe leyendo palabras reales. |
| `ciclos.groupby("archivo", sort=False)` + `secuencias.sort(...)` | Carga y remuestrea cada `.wav` **una sola vez** (~7× más rápido) y luego restaura el orden original para mantener alineación exacta con `ciclos["clase"]`. |
| `mfcc.T` | `librosa` entrega `(n_mfcc, pasos) = (20, 157)`, pero Keras y PyTorch (`batch_first=True`) esperan `(pasos, características) = (157, 20)`. |
| `mean(axis=(0, 1))` en ICBHI | Promedia sobre ciclos **y** pasos de tiempo para sacar 1 media y 1 std por coeficiente MFCC (forma `(20,)`). Con `axis=0` los primeros pasos de silencio darían `std = 0` → `NaN`! |
| `StratifiedGroupKFold(n_splits=7)` → `n_splits=6` | Reparte pacientes completos en `~1/7` prueba (`15 %`), `1/6` de `6/7 = 1/7` validación (`15 %`) y `5/7` entrenamiento (`70 %`), manteniendo `0` pacientes compartidos. |

> Para el resto de líneas (EDA de Jena, conteo de polaridad en IMDB, espectrogramas STFT y visualización MFCC), ver [[practica5/GUIA_CODIGO|la guía línea por línea (Celdas #5–#11, #18–#20, #27–#32)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Jena — cambiar longitud de ventana u horizonte:** en **Celda 16**, cambia `PASOS_ENTRADA = 48` (ej. a `24` o `72`) o `HORIZONTE = 6` (ej. a `12` o `24`). Al subir `HORIZONTE`, el error RMSE sube (predecir más lejos es más difícil) y el número de ventanas cambia ligeramente; el modelo se adapta solo porque lee `PASOS_ENTRADA` y `X_train_jena.shape[2]`.
- **Jena — hacer split aleatorio (`train_test_split(..., shuffle=True)`) sobre ventanas:** **trampa clásica de fuga temporal.** Dos ventanas consecutivas comparten 47 de sus 48 horas; una caería en train y la vecina en test, dando un RMSE falsamente bajo porque la red "ve el futuro".
- **Jena — convertir el viento a `(x, y)` *después* de `resample("1h").mean()`:** error físico: el promedio de `359°` y `1°` da `180°` (dirección opuesta).
- **IMDB — cambiar `LARGO_SECUENCIA` o pasar a post-padding (`matriz[fila, :len(numeros)] = numeros`):** bajar a `100` acelera pero trunca muchas más reseñas; subir a `500` agrava el [[gradiente-desvaneciente]] de la `SimpleRNN`. Usar **post-padding** sin `mask_zero=True` hace que en reseñas cortas los últimos pasos sean ceros y el estado final pierda la reseña.
- **IMDB — sacar validación con `X_completo_imdb[-5000:]`:** error grave: como `leer_resenas` ordena `[12500 neg, 12500 pos]`, toda la validación sería 100 % positiva!
- **ICBHI — cambiar `N_MFCC = 20` (ej. a `13` o `40`):** recuerda borrar o renombrar `icbhi_mfcc.npz` en `DIR_SALIDAS` para que **Celda 49** no cargue el caché viejo de 20 coeficientes! Con `40` añade ruido/sobreajuste; con `5` pierde detalle espectral.
- **ICBHI — dividir aleatoriamente por ciclos (`train_test_split(..., stratify=y_icbhi)`):** **fuga por paciente.** Ciclos del mismo paciente con el mismo estetoscopio caerían en train y test, inflando F1 sin generalizar a pacientes nuevos.
- **ICBHI — quitar `pesos_clases_icbhi` o quitar `np.sqrt(...)`:** sin pesos, la red predice casi siempre "Normal" (accuracy sube a ~0.56, pero F1 macro cae a ~0.18). Sin `np.sqrt` (`balanced` puro), el peso de "Ambas" se dispara y genera falsos positivos masivos (como en la ejecución 1: accuracy cayó a `0.31–0.37`).

---

## 3. Implementación del modelo (Tensorflow) (40 %)

> **Nota para la defensa:** Muestra **primero** la implementación en **TensorFlow/Keras** (`crear_modelo_keras` y `entrenar_keras`), que es el framework exigido en el formulario impreso, y **enseguida** su réplica exacta en **PyTorch** (`RedRecurrente` y `entrenar_pytorch`) que permite comparar ambos frameworks bajo los mismos hiperparámetros.

### Qué responder y por qué

#### Arquitectura común a los 3 dominios (y por qué aislar la celda)
Todos los modelos comparten exactamente el mismo esquema para que la comparación mida **solo el efecto de la celda recurrente**:
```text
[Embedding(20000, 64) solo en IMDB] → SimpleRNN | LSTM | GRU (64 unidades) → Dropout(0.3) → Dense / Linear de salida
```
- **¿Por qué 3 arquitecturas recurrentes?**
  - **[[red-neuronal-recurrente|RNN simple]] (`SimpleRNN` / `nn.RNN`):** un único estado oculto $h_t$, $1\times$ parámetros (`5 441` en Jena Keras). En secuencias largas sufre [[gradiente-desvaneciente]] porque el gradiente se multiplica por la misma matriz en cada paso y olvida el principio.
  - **[[lstm|LSTM]] (`LSTM` / `nn.LSTM`):** añade una celda de memoria $c_t$ y **3 compuertas** (olvido, entrada, salida) que crean una "autopista" para gradientes a largo plazo. Tiene **$4\times$ parámetros** recurrentes (`21 569` en Jena Keras).
  - **[[gru|GRU]] (`GRU` / `nn.GRU`):** fusiona $c_t$ y $h_t$ en un estado y usa **2 compuertas** (actualización y reinicio). Tiene **$3\times$ parámetros** recurrentes (`16 385` en Jena Keras, ≈25 % menos que LSTM) con rendimiento igual o superior.
- **Último estado oculto:** la capa recurrente lee la secuencia de izquierda a derecha y entrega su **último paso temporal** como resumen de la secuencia (por eso en IMDB e ICBHI el padding va al inicio).
- **Hiperparámetros comunes y estabilidad:** `UNIDADES = 64`, `TASA_DROPOUT = 0.3`, [[optimizador-adam|Adam]] (`TASA_APRENDIZAJE = 0.001`), `TAMANO_LOTE = 128`, **recorte del gradiente a norma L2 = 1.0** (evita gradientes explosivos típicos en RNN) y [[early-stopping|early stopping]] sobre `val_loss` (`PACIENCIA = 5`, restaurando los mejores pesos).

#### Comparativa directa: TensorFlow/Keras (principal) vs. PyTorch (réplica)
| Pieza del modelo | TensorFlow / Keras (criterio del formulario) | PyTorch (réplica comparativa) | Detalle técnico clave |
|---|---|---|---|
| **Definición** | `crear_modelo_keras` con `keras.Sequential` | `class RedRecurrente(nn.Module)` + `forward()` | En Keras las dimensiones se infieren solas; en PyTorch se pasa `entradas` explícito. |
| **Capa recurrente** | `layers.SimpleRNN(64)` / `LSTM(64)` / `GRU(64)` | `nn.RNN` / `nn.LSTM` / `nn.GRU(..., batch_first=True)` | Sin `batch_first=True`, PyTorch espera `(pasos, lote, entradas)` y mezcla los ejes. |
| **Último estado** | Por defecto (`return_sequences=False`) | `salidas_por_paso, _ = self.recurrente(x)` → `salidas_por_paso[:, -1, :]` | Ignorar el 2.º retorno (`_`) unifica RNN/GRU (`h_n`) y LSTM (`(h_n, c_n)`) sin `if`. |
| **Salida y pérdida** | **Jena:** `Dense(1, None)` + `"mse"`<br>**IMDB:** `Dense(1, "sigmoid")` + `"binary_crossentropy"`<br>**ICBHI:** `Dense(4, "softmax")` + `"sparse_categorical_crossentropy"` | `nn.Linear(64, salidas)` sin activación + `nn.MSELoss()`, `nn.BCEWithLogitsLoss()`, `nn.CrossEntropyLoss(weight=pesos)` | PyTorch deja **logits** y fusiona sigmoide/softmax dentro de la pérdida por estabilidad numérica; en inferencia (`predecir_pytorch`) aplica `sigmoid`/`softmax`. |
| **Recorte del gradiente** | `Adam(..., clipnorm=1.0)` | `torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)` entre `backward()` y `step()` | Frena la norma L2 del gradiente si supera `1.0`. |
| **Early stopping** | `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)` | Manual con `copy.deepcopy(modelo.state_dict())` + `load_state_dict` | Sin `deepcopy`, las referencias se sobrescriben y se perderían los mejores pesos. |
| **Pesos de clase (ICBHI)** | `class_weight=pesos_clases` en `fit()` (solo afecta train) | `CrossEntropyLoss(weight=pesos)` en train y `CrossEntropyLoss()` **sin pesos** en val | Paridad exacta: `val_loss` en ambos frameworks se mide sin ponderación. |
| **Parámetros (Jena / IMDB / ICBHI)** | Jena: `5 441` / `21 569` / `16 385`<br>IMDB: `1 288 321` / `1 313 089` / `1 305 025`<br>ICBHI: `5 700` / `22 020` / `16 772` | Jena: `5 505` / `21 825` / `16 385`<br>IMDB: `1 288 385` / `1 313 345` / `1 305 025`<br>ICBHI: `5 764` / `22 276` / `16 772` | PyTorch usa **2 sesgos** (`bias_ih` + `bias_hh`) por bloque en RNN (+64) y LSTM (+256); en GRU coinciden. En IMDB, `Embedding(20000, 64)` aporta `1 280 000` params (>97 %). |
| **Mini-lotes** | `fit(..., batch_size=128)` | `lotes_pytorch` (generador sobre tensores ya en GPU, sin `DataLoader`) | Como todo cabe en VRAM, evitar `DataLoader` hace a PyTorch 2.5–19× más rápido en GPU T4. |
| **Guardado** | `modelo.save("...keras")` (Celda 63) | `torch.save(modelo.state_dict(), "...pt")` (Celda 63) | 9 archivos `.keras` + 9 archivos `.pt` en `DIR_SALIDAS`. |

#### Configuración específica por dominio
- **A. Jena (Celda 20):** entrada `(48, 19)`, 1 salida lineal, `EPOCAS_JENA = 30`, `tarea = "regresion"`.
- **B. IMDB (Celda 35):** entrada `(250,)` enteros → `Embedding(20000, 64)` → `(250, 64)`, 1 salida sigmoide/logit, `EPOCAS_IMDB = 10` (sobreajusta muy rápido), `tarea = "binaria"`.
- **C. ICBHI (Celda 53):** entrada `(157, 20)`, 4 salidas softmax/logits, `EPOCAS_ICBHI = 40`, `pesos_clases_icbhi`, `tarea = "multiclase"`.

### Dónde mostrarlo
- **Notebook:** **Celda 5** (Código #2: `crear_modelo_keras` y `RedRecurrente`), **Celda 6** (Código #3: `entrenar_keras`, `lotes_pytorch`, `entrenar_pytorch`, `calcular_metrica`, `predecir_pytorch`), **Celdas 19–20** (Jena), **Celdas 34–35** (IMDB), **Celdas 52–53** (ICBHI), **Celda 63** (guardado de los 18 modelos).
- **Informe:** Sección 3 (*Arquitectura y justificación*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Definición en TensorFlow/Keras (primero) y PyTorch (Celda 5 / Código #2, completo):**
```python
TIPOS_RNN = ["RNN", "LSTM", "GRU"]
UNIDADES = 64
TASA_DROPOUT = 0.3
TASA_APRENDIZAJE = 0.001
PACIENCIA = 5
TAMANO_LOTE = 128

def crear_modelo_keras(tipo, forma_entrada, salidas, activacion_salida,
                       tamano_vocabulario=None, dimension_embedding=None):
    capas = [keras.Input(shape=forma_entrada)]
    if tamano_vocabulario is not None:
        capas.append(layers.Embedding(tamano_vocabulario, dimension_embedding))
    if tipo == "RNN":
        capas.append(layers.SimpleRNN(UNIDADES))
    elif tipo == "LSTM":
        capas.append(layers.LSTM(UNIDADES))
    else:
        capas.append(layers.GRU(UNIDADES))
    capas.append(layers.Dropout(TASA_DROPOUT))
    capas.append(layers.Dense(salidas, activation=activacion_salida))
    return keras.Sequential(capas)

class RedRecurrente(nn.Module):
    def __init__(self, tipo, entradas, salidas, tamano_vocabulario=None, dimension_embedding=None):
        super().__init__()
        self.embedding = None
        if tamano_vocabulario is not None:
            self.embedding = nn.Embedding(tamano_vocabulario, dimension_embedding)
            entradas = dimension_embedding
        if tipo == "RNN":
            self.recurrente = nn.RNN(entradas, UNIDADES, batch_first=True)
        elif tipo == "LSTM":
            self.recurrente = nn.LSTM(entradas, UNIDADES, batch_first=True)
        else:
            self.recurrente = nn.GRU(entradas, UNIDADES, batch_first=True)
        self.dropout = nn.Dropout(TASA_DROPOUT)
        self.salida = nn.Linear(UNIDADES, salidas)

    def forward(self, x):
        if self.embedding is not None:
            x = self.embedding(x)                     # (lote, pasos) -> (lote, pasos, dimension)
        salidas_por_paso, _ = self.recurrente(x)      # (lote, pasos, unidades)
        ultimo_paso = salidas_por_paso[:, -1, :]      # estado oculto del último paso
        return self.salida(self.dropout(ultimo_paso))  # logits / valor; sigmoide o softmax van en la pérdida
```

**Bloque B — Entrenamiento en TensorFlow/Keras y núcleo del bucle en PyTorch (Celda 6 / Código #3, extracto sustantivo):**
```python
def entrenar_keras(modelo, tarea, X_train, y_train, X_val, y_val, epocas, pesos_clases=None):
    if tarea == "regresion":
        perdida, metricas = "mse", ["mae"]
    elif tarea == "binaria":
        perdida, metricas = "binary_crossentropy", ["accuracy"]
    else:
        perdida, metricas = "sparse_categorical_crossentropy", ["accuracy"]
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=TASA_APRENDIZAJE, clipnorm=1.0),
                   loss=perdida, metrics=metricas)
    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA, restore_best_weights=True)

    inicio = time.time()
    historial = modelo.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epocas,
                           batch_size=TAMANO_LOTE, class_weight=pesos_clases, callbacks=[parada], verbose=0)
    return historial.history, time.time() - inicio
```
```python
# Núcleo del bucle manual en entrenar_pytorch (Celda 6 / Código #3)
for X_lote, y_lote in lotes_pytorch(X_train, y_train, TAMANO_LOTE, True, generador):
    optimizador.zero_grad()
    salida = modelo(X_lote)
    if tarea != "multiclase":
        salida = salida.squeeze(1)
    perdida = perdida_train(salida, y_lote)
    perdida.backward()
    torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)   # recorte del gradiente
    optimizador.step()
...
# Early stopping manual en PyTorch
if historial["val_loss"][-1] < mejor_perdida:
    mejor_perdida = historial["val_loss"][-1]
    mejores_pesos = copy.deepcopy(modelo.state_dict())
    epocas_sin_mejora = 0
else:
    epocas_sin_mejora = epocas_sin_mejora + 1
    if epocas_sin_mejora >= PACIENCIA:
        break
modelo.load_state_dict(mejores_pesos)
```

**Bloque C — Instanciación en los 3 dominios y guardado (extractos reales de Celdas 20, 35, 53 y 63):**
```python
# A. Jena (Celda 20)
modelo = crear_modelo_keras(tipo, (PASOS_ENTRADA, X_train_jena.shape[2]), 1, None)
modelo = RedRecurrente(tipo, X_train_jena.shape[2], 1)

# B. IMDB (Celda 35)
modelo = crear_modelo_keras(tipo, (LARGO_SECUENCIA,), 1, "sigmoid", TAMANO_VOCABULARIO, DIMENSION_EMBEDDING)
modelo = RedRecurrente(tipo, None, 1, TAMANO_VOCABULARIO, DIMENSION_EMBEDDING)

# C. ICBHI (Celda 53)
modelo = crear_modelo_keras(tipo, X_train_icbhi.shape[1:], 4, "softmax")
modelo = RedRecurrente(tipo, N_MFCC, 4)

# Guardado de los 18 modelos (Celda 63 / Código #40)
for dataset, modelos in [("jena", modelos_jena), ("imdb", modelos_imdb), ("icbhi", modelos_icbhi)]:
    for tipo, framework in modelos:
        nombre = os.path.join(DIR_SALIDAS, "modelo_" + dataset + "_" + tipo + "_" + framework)
        if framework == "Keras":
            modelos[(tipo, framework)].save(nombre + ".keras")
        else:
            torch.save(modelos[(tipo, framework)].state_dict(), nombre + ".pt")
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `layers.SimpleRNN(UNIDADES)` / `LSTM` / `GRU` | Por defecto llevan `return_sequences=False` y activación `tanh`: devuelven un vector `(lote, 64)` con el estado oculto final. |
| `forma_entrada = (LARGO_SECUENCIA,)` en IMDB | Entrada 1D de 250 índices enteros; `Embedding` la expande a 3D `(lote, 250, 64)`. Si se pasara `(250, 1)`, `Embedding` devolvería 4D y fallaría la RNN. |
| `clipnorm=1.0` / `clip_grad_norm_(..., 1.0)` | Evita que los gradientes exploten al multiplicarse a través de 48, 157 o 250 pasos temporales (BPTT). |
| `salidas_por_paso[:, -1, :]` | Extrae en PyTorch el estado oculto del último paso temporal (`-1`) de cada secuencia del lote. |
| `salida = salida.squeeze(1)` | Convierte `(lote, 1)` a `(lote,)` en Jena e IMDB para que coincida con la forma 1D de `y_lote` (sin ello `MSELoss` / `BCEWithLogitsLoss` hace *broadcasting* erróneo). |
| `((salida > 0).float() == y)` en `calcular_metrica` | Como $\sigma(0) = 0.5$, comparar `logit > 0` equivale exactamente a `probabilidad > 0.5` sin calcular `sigmoid`. |
| `perdida_val = nn.CrossEntropyLoss()` (sin `weight`) | Replica el comportamiento de `class_weight` en Keras, que solo pondera el entrenamiento y deja la validación sin pesos. |

> Para el detalle completo de `lotes_pytorch`, `predecir_pytorch`, `graficar_curvas` y `guardar_historiales`, ver [[practica5/GUIA_CODIGO|la guía línea por línea (Celdas #2–#3, #12, #21, #33, #40)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Cambiar `SimpleRNN` por `LSTM` o `GRU` (o entrenar solo uno):** en **Celda 5** el bucle ya recorre `TIPOS_RNN = ["RNN", "LSTM", "GRU"]`. Para probar solo uno rápido, cambia `TIPOS_RNN = ["GRU"]` (o pasa `tipo="LSTM"` directamente a `crear_modelo_keras`).
- **Cambiar `return_sequences=True` en Keras:** si solo cambias `layers.LSTM(UNIDADES, return_sequences=True)` en **Celda 5** sin agregar otra capa, la salida será 3D `(lote, pasos, 64)` y `Dense` devolverá `(lote, pasos, salidas)`, fallando contra `y` (1 valor por secuencia). Para **apilar dos capas recurrentes** correctamente, pon `return_sequences=True` en la **primera** y `False` en la **segunda**:
  ```python
  capas.append(layers.LSTM(UNIDADES, return_sequences=True))
  capas.append(layers.LSTM(UNIDADES))
  ```
- **Hacerla bidireccional (ideal en IMDB o ICBHI, NO en pronóstico causal online):** en Keras envuelve la capa con `layers.Bidirectional(layers.LSTM(UNIDADES))` (duplica la salida a 128); en PyTorch añade `bidirectional=True` y ajusta `nn.Linear(UNIDADES * 2, salidas)`.
- **Quitar `clipnorm=1.0` / `clip_grad_norm_(..., 1.0)`:** en secuencias largas (especialmente `SimpleRNN` en IMDB o ICBHI), el gradiente puede explotar y producir saltos bruscos en la pérdida o `NaN`.
- **Quitar `batch_first=True` en PyTorch:** interpreta el lote (`128`) como pasos temporales y los pasos (`48`/`250`/`157`) como tamaño de lote → error de dimensiones en la pérdida (o entrenamiento corrupto si llegaran a coincidir).
- **Cambiar `salidas_por_paso[:, -1, :]` por `salidas_por_paso[:, 0, :]`:** toma el **primer** paso (ceros de padding en IMDB/ICBHI, o hace 48 h en Jena) → el rendimiento colapsa.
- **Poner `activacion_salida = "relu"` o `"sigmoid"` en Jena:** con `"relu"` nunca predice temperaturas normalizadas negativas (todo el invierno falla); con `"sigmoid"` queda atrapado en `[0, 1]`.
- **Agregar `torch.sigmoid` o `nn.Softmax` en `forward()` de PyTorch manteniendo `BCEWithLogitsLoss` / `CrossEntropyLoss`:** aplica **doble activación**, aplasta los gradientes y arruina el entrenamiento.
- **Olvidar `optimizador.zero_grad()`, `modelo.eval()` o `copy.deepcopy(...)`:** sin `zero_grad()` los gradientes se acumulan entre lotes; sin `eval()` el `Dropout(0.3)` sigue apagando neuronas en validación/prueba; sin `deepcopy` `mejores_pesos` se sobrescribe y se anula el early stopping.

---

## 4. Resultados y análisis (20 %)

### Qué responder y por qué

#### Tabla maestra exacta de los 18 modelos en prueba (`salidas/resultados_prueba.csv`)
| Dataset (referencia) | Modelo | Keras — métrica principal / secundaria | Keras épocas / tiempo | PyTorch — métrica principal / secundaria | PyTorch épocas / tiempo | Parámetros (Keras / PyTorch) |
|---|---|---|---|---|---|---|
| **Jena** *(persistencia: RMSE 3.991 / MAE 2.993 °C)* | RNN | RMSE `1.790` / MAE `1.365` °C | 25 ép. / `74.1 s` | RMSE `1.710` / MAE `1.316` °C | 17 ép. / `17.5 s` | 5 441 / 5 505 |
| **Jena** | LSTM | RMSE `1.728` / MAE `1.340` °C | 14 ép. / `48.2 s` | RMSE `1.641` / MAE `1.259` °C | 16 ép. / `18.0 s` | 21 569 / 21 825 |
| **Jena** | **GRU** | **RMSE `1.633` / MAE `1.257` °C** | 14 ép. / `45.9 s` | **RMSE `1.605` / MAE `1.229` °C** | 17 ép. / `18.7 s` | 16 385 / 16 385 |
| **IMDB** *(balanceado 50/50)* | RNN | Acc `0.8311` / F1 `0.8273` | 8 ép. / `37.0 s` | Acc `0.7961` / F1 `0.7979` | 10 ép. / `5.5 s` | 1 288 321 / 1 288 385 |
| **IMDB** | **LSTM** | **Acc `0.8576` / F1 `0.8661`** | 7 ép. / `24.6 s` | **Acc `0.8563` / F1 `0.8620`** | 10 ép. / `7.8 s` | 1 313 089 / 1 313 345 |
| **IMDB** | GRU | Acc `0.8570` / F1 `0.8614` | 7 ép. / `22.3 s` | Acc `0.8562` / F1 `0.8608` | 10 ép. / `8.5 s` | 1 305 025 / 1 305 025 |
| **ICBHI** *(siempre Normal: F1 0.1802 / Acc 0.5635)* | **RNN** | F1 `0.2683` / Acc `0.4939` | 15 ép. / `16.8 s` | **F1 `0.2907` / Acc `0.4475`** | 9 ép. / `0.9 s` | 5 700 / 5 764 |
| **ICBHI** | LSTM | F1 `0.2441` / Acc `0.4442` | 6 ép. / `4.8 s` | F1 `0.2868` / Acc `0.4508` | 8 ép. / `0.9 s` | 22 020 / 22 276 |
| **ICBHI** | GRU | F1 `0.2825` / Acc `0.4475` | 11 ép. / `8.6 s` | F1 `0.2387` / Acc `0.4707` | 7 ép. / `0.8 s` | 16 772 / 16 772 |

#### A. Análisis de Weather Jena (Celdas 22–25)
- **Ganador y mejora:** todas las redes reducen el error de la persistencia (`3.991 °C`) a **menos de la mitad** (`1.605–1.790 °C`). Gana **GRU** en ambos frameworks (`1.633` Keras / `1.605 °C` PyTorch), seguido de LSTM y RNN simple. Con ventanas cortas de 48 pasos (donde lo útil está en las últimas ~24 h), la RNN simple queda a solo `0.1–0.2 °C`.
- **[[curvas-de-aprendizaje|Curvas]] y diagnóstico de residuos:** casi sin [[sobreajuste]] (`val_loss` queda incluso por debajo de `loss` por el Dropout y un periodo de validación algo más estable). En la gráfica semanal, la persistencia aparece **desplazada 6 horas**, mientras las RNN siguen el ciclo diario pero **suavizan picos y mínimos** (efecto de entrenar con MSE). El histograma de residuos está centrado en `0 °C`, y el MAE por hora del día (GRU Keras) es mínimo de madrugada (**`1.05 °C` a las 06:00**) y máximo a media tarde (**`1.61 °C` a las 15:00**), cuando el calentamiento depende de la nubosidad no medida.

#### B. Análisis de IMDB Reviews (Celdas 37–41)
- **Efecto empírico del [[gradiente-desvaneciente]]:** con **250 pasos**, **LSTM (`0.8576` / `0.8563`) y GRU (`0.8570` / `0.8562`) empatan** y superan claramente a la **RNN simple (`0.8311` / `0.7961`)** por **2.5 a 6 puntos**.
- **[[sobreajuste|Sobreajuste]] rápido:** el `Embedding` aporta `1.28 M` de parámetros para solo `20 000` reseñas de train; la accuracy de train llega a `0.95–0.98` mientras `val_loss` sube desde la época 2–3 → el [[early-stopping|early stopping]] fue indispensable.
- **Análisis de errores y longitud (Celdas 39–40):**
  - En LSTM Keras hay sesgo hacia "Positiva" (recall `0.921` pos vs. `0.794` neg; precision `0.818` pos vs. `0.909` neg).
  - La exactitud **cae con la longitud de la reseña** (en Keras LSTM: `0.875` en 0–100 palabras → `0.866` en 100–250 → `0.839` en 250–500 → `0.821` en 500–3000), y RNN simple es la peor en los 4 tramos. Las reseñas >250 palabras además están truncadas.
  - Los 4 errores "más seguros" (`P ≈ 0.996–0.999`) revelan **ruido de etiqueta del propio dataset**: p. ej. *"This movie was pure genius… I give it 9.5/10"* está etiquetada como negativa (`0`).

#### C. Análisis de ICBHI 2017 — un resultado negativo honesto (Celdas 55–59)
- **Lectura honesta:** ningún modelo generaliza bien a pacientes nuevos. El **F1 macro (`0.2387–0.2907`)** supera a siempre "Normal" (`0.1802`) porque detectan algo de **Crepitación** (recall `0.397–0.582` en Keras), pero la **accuracy (`0.4442–0.4939`) queda por debajo de siempre "Normal" (`0.5635`)**, casi no detectan **Sibilancia** (recall `0.043–0.085` en Keras) y **nunca predicen "Ambas"** (F1 = `0.000`, solo 13 casos en prueba).
- **Por qué no generaliza (evidencia directa del notebook):**
  1. `val_loss` toca fondo en pocas épocas (`1.1665–1.1872`) y sube —peor que la entropía de un modelo que solo conociera las proporciones de clase (`≈ 1.10`).
  2. **Pocos pacientes y concentración en EPOC:** solo 90 pacientes de entrenamiento y el `83.3 %` de los ciclos vienen de EPOC; las redes memorizan al paciente/micrófono.
  3. **Efecto del estetoscopio (Celda 58, RNN PyTorch):** exactitud de **`0.391`** con `AKGC417L` (606 ciclos) frente a **`0.721`** con `Meditron` (68 ciclos).
  4. **Por diagnóstico (Celda 58):** acierta `0.862` en `Healthy`, `0.766` en `Pneumonia` y `1.000` en `URTI` (casi todos normales), pero solo **`0.397`** en `COPD` (773 ciclos, donde están las anomalías).
  5. **Cambio de distribución entre pacientes:** aun con `StratifiedGroupKFold`, prueba tiene `20.8 %` de sibilancias (`188/905`) frente a `12.4 %` en train, y solo `1.4 %` de "Ambas" (`13/905`).
- **Comparación con la ejecución 1 (`practica5_rnn_ejecucion1.ipynb`):** con pacientes repartidos al azar y pesos `"balanced"` completos, la accuracy en prueba era `0.31–0.37` (F1 `0.24–0.30`) por sobrepredecir clases raras. Pasar a `StratifiedGroupKFold` + pesos $\sqrt{\text{balanced}}$ subió la accuracy ~12 puntos (`0.44–0.49`) con F1 similar; como el cambio se hizo tras ver la prueba, **se detuvo el ajuste ahí** para no usar el conjunto de prueba como validación.

#### D. Comparación global: arquitecturas, frameworks y mejoras (Celdas 61–65)
- **Regla práctica de arquitecturas:** en secuencias largas (IMDB) **LSTM y GRU vencen claramente a RNN simple**; **GRU** da la mejor relación calidad/parámetros (25 % menos pesos que LSTM, ganadora en Jena y empate en IMDB); cuando el cuello de botella está en los datos (ICBHI), cambiar de celda no resuelve el problema.
- **TensorFlow/Keras vs. PyTorch:**
  - **Resultados equivalentes**, salvo `SimpleRNN` en IMDB (`0.8311` Keras vs. `0.7961` PyTorch): Keras inicializa la matriz recurrente como **ortogonal** (preserva mejor la norma de la señal a lo largo de 250 pasos), mientras PyTorch usa inicialización uniforme. Con compuertas (LSTM/GRU), la diferencia desaparece.
  - **Velocidad en GPU T4:** PyTorch fue **2.5–19× más rápido** (Jena `~18 s` vs `46–74 s`; IMDB `5.5–8.5 s` vs `22.3–37.0 s`; ICBHI `0.8–0.9 s` vs `4.8–16.8 s`), porque los datos viven en GPU sin `DataLoader` y `nn.RNN` usa cuDNN, mientras `SimpleRNN` de Keras corre paso a paso.
  - **No determinismo en GPU:** con la misma semilla, Keras en IMDB varió ~1 punto entre corridas por operaciones no deterministas de cuDNN (Jena e ICBHI salieron idénticos).
- **Mejoras concretas (Informe §6):** Jena: mayor ventana o predicción multi-horizonte; IMDB: embeddings preentrenados (GloVe), RNN bidireccionales o Transformers; ICBHI: espectrogramas log-mel + CNN-RNN, normalización por grabación (para mitigar el estetoscopio), *data augmentation* de audio y división oficial del desafío.

### Dónde mostrarlo
- **Notebook:** Jena **Celdas 22–25** (Código #13–#15), IMDB **Celdas 37–41** (Código #22–#25), ICBHI **Celdas 55–59** (Código #34–#37), Global **Celdas 61–65** (Código #38–#39 + análisis y conclusiones).
- **Informe:** Sección 4 (*Resultados*), Sección 5 (*Análisis de resultados*) y Sección 6 (*Conclusiones y mejoras*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Jena: desnormalización y error por hora del día (Celdas 23–24 / Código #14–#15):**
```python
prediccion = modelo.predict(X_prueba_jena, batch_size=1000, verbose=0)[:, 0]  # Keras
prediccion = a_grados(prediccion)
...
errores_jena = predicciones_jena[(mejor_tipo, "Keras")] - real_prueba_jena
hora_del_dia = fechas[fin_val + PASOS_ENTRADA + HORIZONTE - 1:][:len(errores_jena)].hour
error_por_hora = pd.Series(np.abs(errores_jena)).groupby(np.array(hora_del_dia)).mean()
```

**Bloque B — IMDB: errores más seguros y exactitud por longitud (Celda 40 / Código #25):**
```python
errores = np.where((probabilidad > 0.5).astype(int) != y_prueba_imdb)[0]
seguridad = np.abs(probabilidad[errores] - 0.5)
orden = errores[np.argsort(-seguridad)]
...
grupos = [(0, 100), (100, 250), (250, 500), (500, 3000)]
for minimo, maximo in grupos:
    mascara = (largos_prueba >= minimo) & (largos_prueba < maximo)
    for tipo in TIPOS_RNN:
        acierto = ((probabilidades_imdb[(tipo, "Keras")][mascara] > 0.5).astype(int) == y_prueba_imdb[mascara]).mean()
```

**Bloque C — ICBHI: F1 macro vs. referencia trivial y desglose por estetoscopio/diagnóstico (Celdas 56 y 58 / Código #35 y #37):**
```python
prediccion = probabilidades.argmax(axis=1)
"valor": round(f1_score(y_prueba_icbhi, prediccion, average="macro"), 4)
print("Referencia: predecir siempre 'Normal' -> accuracy", round((y_prueba_icbhi == 0).mean(), 4),
      "| F1 macro", round(f1_score(y_prueba_icbhi, np.zeros_like(y_prueba_icbhi), average="macro"), 4))
...
mejor = max(filas_icbhi, key=lambda fila: fila["valor"])
ciclos_prueba = ciclos[mascara_prueba].copy()
ciclos_prueba["acierto"] = (prediccion_mejor == y_prueba_icbhi)
print(ciclos_prueba.groupby("equipo")["acierto"].agg(["mean", "count"]).round(3))
print(ciclos_prueba.groupby("diagnostico")["acierto"].agg(["mean", "count"]).round(3))
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `modelo.predict(..., verbose=0)[:, 0]` | Aplana `(N, 1)` a 1D `(N,)`. Sin `[:, 0]`, restar `prediccion - real_prueba_jena` haría *broadcasting* creando una matriz `(10467, 10467)`. |
| `fechas[fin_val + PASOS_ENTRADA + HORIZONTE - 1:]` | Alinea cada error con la **hora exacta del objetivo** (+6 h tras los 48 pasos); sin ese desplazamiento (+53 h = +5 h de reloj) el error de la tarde se asignaría a una hora falsa. |
| `errores[np.argsort(-seguridad)]` | El signo `-` ordena de **mayor a menor confianza equivocada** (`P ≈ 0.999` o `0.001`), destapando errores de etiqueta del dataset. |
| `f1_score(..., average="macro")` | Promedia el F1 de las 4 clases por igual (daría el mismo peso a "Ambas" que a "Normal"), desenmascarando la accuracy engañosa. |
| `zero_division=0` y `labels=[0, 1, 2, 3]` (Celda 57) | Evita advertencias y `ValueError` cuando un modelo nunca predice una clase minoritaria (como "Ambas"). |
| `plt.savefig(...)` **antes** de `plt.show()` (Celda 62) | Si `show()` va primero, limpia el lienzo y `comparacion_modelos.png` se guarda en blanco. |

> Para el detalle completo de matrices de confusión, tabla global y gráfica comparativa, ver [[practica5/GUIA_CODIGO|la guía línea por línea (Celdas #13–#15, #22–#25, #34–#39)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Cambiar el umbral `0.5` en IMDB (Celdas 38–39):** subirlo a `0.7` aumenta la *precision* de "Positiva" (y compensa el sesgo hacia positiva de LSTM), pero baja el *recall* de positivas; bajarlo a `0.3` hace lo opuesto.
- **Cambiar `average="macro"` por `"weighted"` o `"micro"` en ICBHI (Celda 56):** `"micro"` coincide con accuracy y `"weighted"` queda dominado por "Normal" (`56 %`), ocultando que "Sibilancia" y "Ambas" casi no se detectan.
- **Re-ejecutar la Celda 23, 38 o 56 sin reiniciar `resultados_globales = []` (Celda 6):** se duplican filas en `resultados_globales`, lo que duplica filas en `resultados_prueba.csv` y rompe la gráfica de barras de la **Celda 62** (`valores` tendría 6 elementos en vez de 3).

---

## 5. Banco rápido de preguntas trampa y tip de ejecución en vivo

### 10 preguntas trampa con respuesta directa
1. **¿Por qué el formulario dice `(Tensorflow)` pero tu notebook tiene también PyTorch?**
   Todo el requisito está implementado completo en TensorFlow/Keras (9 modelos `.keras`). Se replicó en PyTorch con los mismos hiperparámetros para comparar frameworks en el informe (velocidad en GPU, conteo de parámetros e inicialización), verificando que los resultados científicos son consistentes.
2. **¿Por qué `LSTM` y `GRU` ganan claramente en IMDB, apenas por poco en Jena y empatan en ICBHI?**
   En IMDB las secuencias tienen **250 pasos** y las compuertas vencen al [[gradiente-desvaneciente]] (+2.5 a +6 pts sobre `SimpleRNN`). En Jena son solo **48 pasos** con señal fuerte en las últimas horas (ventaja de `0.1–0.2 °C`). En ICBHI el cuello de botella son los **datos** (90 pacientes train, 4 estetoscopios, 83.3 % EPOC), no la memoria de la celda.
3. **¿Por qué `SimpleRNN` de Keras (`0.8311`) venció tanto a `nn.RNN` de PyTorch (`0.7961`) en IMDB si tienen la misma arquitectura?**
   Porque Keras inicializa la matriz recurrente como **ortogonal** (conserva mejor la magnitud del gradiente en 250 pasos), mientras que PyTorch usa inicialización **uniforme**. En LSTM y GRU las compuertas compensan eso y ambos frameworks empatan (`0.856–0.858`).
4. **¿Por qué PyTorch tiene más parámetros que Keras en RNN y LSTM, pero exactamente los mismos en GRU?**
   En `nn.RNN` y `nn.LSTM`, PyTorch mantiene **dos vectores de sesgo** por compuerta (`bias_ih` para la entrada y `bias_hh` para el estado oculto), mientras Keras usa uno solo (+64 en RNN, +256 en LSTM). En GRU ambos usan dos sesgos (en Keras `reset_after=True` por compatibilidad cuDNN), así que coinciden (`16 385` en Jena).
5. **¿Por qué el relleno con ceros (`padding` / silencio) va al INICIO en IMDB e ICBHI y no al final?**
   Porque tomamos solo el **último estado oculto** (`return_sequences=False` / `[:, -1, :]`) sin máscara. Si el relleno fuera al final, una reseña o ciclo corto terminaría leyendo decenas de ceros seguidos y el último estado olvidaría la señal real.
6. **¿Por qué no barajaste Jena ni dividiste ICBHI por ciclos al azar?**
   En ambos casos producirías **[[fuga-de-informacion]]**: en Jena las ventanas se solapan en 47 de 48 horas (entrenarías con el futuro); en ICBHI ciclos del mismo paciente y mismo estetoscopio caerían en train y test (la red reconocería al paciente/micrófono, no la anomalía pulmonar).
7. **¿Por qué usaste `Embedding(20000, 64)` en IMDB en vez de `one-hot`?**
   Con one-hot cada palabra sería un vector de 20 000 posiciones con 19 999 ceros (enorme en memoria y todas las palabras equidistantes). El `Embedding` aprende un vector denso de 64 números que agrupa palabras con sentimiento parecido.
8. **¿Por qué convertiste el viento a `(x, y)` y la hora/año a `sin`/`cos` en Jena?**
   Porque son variables **circulares** ([[codificacion-ciclica]]): `359°` y `1°` (o `23:00` y `00:00`) son vecinos reales, pero como números lineales están en extremos opuestos; además, promediar grados al remuestrear a `1h` daría direcciones físicamente falsas (`180°`).
9. **Si ICBHI dio accuracy `0.45–0.49`, peor que decir siempre "Normal" (`0.564`), ¿está mal hecho el modelo?**
   No: es un **resultado honesto** que demuestra el problema del [[desbalance-de-clases]] y la dificultad clínica real. Decir siempre "Normal" tiene F1 macro `0.180` (0 % de anomalías detectadas), mientras nuestras redes con pesos $\sqrt{\text{balanced}}$ suben el F1 macro a `0.24–0.29` detectando crepitaciones, y el análisis por estetoscopio (`0.39` vs `0.72`) y diagnóstico (`0.40` EPOC vs `0.86` sanos) explica exactamente por qué no generaliza más.
10. **¿Por qué no seguiste afinando ICBHI después del cambio entre la ejecución 1 y la final?**
    Porque el cambio (de split aleatorio de pacientes + pesos `balanced` a `StratifiedGroupKFold` + $\sqrt{\text{balanced}}$) se decidió **después de mirar el conjunto de prueba**. Seguir iterando mirando prueba la convertiría en validación y sesgaría la estimación final.

### Tip de ejecución en vivo (sin esperar 10 minutos)
> **Importante:** `practica5_rnn.ipynb` **no** tiene bandera `MODO_PRUEBA` / `PRACTICA5_PRUEBA`. La corrida completa (18 modelos) se ejecutó en **Google Colab con GPU T4** (~10 min con caché de MFCC, ~15 min la primera vez).

Si el profesor te pide ejecutar o probar algo en vivo durante la revisión, usa una de estas **3 salidas rápidas**:
1. **Recargar los modelos ya entrenados desde `DIR_SALIDAS`** (en Drive o local) sin reentrenar nada — ideal para cambiar un umbral, mostrar una predicción o inspeccionar capas al instante:
   ```python
   # Keras (.keras)
   gru_jena_keras = keras.models.load_model(os.path.join(DIR_SALIDAS, "modelo_jena_GRU_Keras.keras"))

   # PyTorch (.pt) — requiere instanciar la clase primero y cargar state_dict
   gru_jena_pt = RedRecurrente("GRU", 19, 1).to(dispositivo)
   gru_jena_pt.load_state_dict(torch.load(os.path.join(DIR_SALIDAS, "modelo_jena_GRU_PyTorch.pt"), map_location=dispositivo))
   gru_jena_pt.eval()
   ```
2. **Prueba relámpago de una modificación en Colab (GPU T4):**
   - Cambia temporalmente en **Celda 5** `TIPOS_RNN = ["GRU"]` (o el modelo que te pida) y en la celda del dataset baja las épocas (`EPOCAS_JENA = 2`, `EPOCAS_IMDB = 2` o `EPOCAS_ICBHI = 3`).
   - En GPU T4, **PyTorch** entrena ICBHI en `< 1 s`, IMDB en `~2 s` y Jena en `~3 s`; **Keras** en `~4–10 s`.
   - En ICBHI, **Celda 49** lee automáticamente `icbhi_mfcc.npz` en `< 1 s` (salvo que cambies `N_MFCC` o `DURACION_FIJA`, en cuyo caso hay que usar otro nombre de caché).
3. **Si abres el notebook en PC local (Windows, sin GPU para TensorFlow):**
   - Muestra el notebook ya ejecutado (con todas las gráficas y tablas guardadas) junto a `salidas/resultados_prueba.csv` e `informe/informe_practica5.pdf`.
   - Si te pide correr código en vivo en CPU, hazlo con `EPOCAS = 1–2` y un solo elemento en `TIPOS_RNN` (y en Colab verifica que el enlace esté compartido como *Lector* y los Secrets `KAGGLE_USERNAME` / `KAGGLE_KEY` activos si descargas ICBHI desde cero).
