---
titulo: Guía de defensa y revisión — Práctica 6
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica6
conceptos: [seq2seq, mecanismo-de-atencion, auto-atencion, transformer, codificacion-posicional, tokenizacion-subword, mascaras-de-atencion, teacher-forcing, decodificacion-voraz, bleu, inferencia-textual, rnn-bidireccional, fine-tuning, layer-norm-y-residuales, tokenizacion, padding-de-secuencias, embeddings, red-neuronal-recurrente, lstm, gru, gradiente-desvaneciente, transfer-learning, clasificacion, train-test-split, conjunto-de-validacion, fuga-de-informacion, dropout, funcion-de-perdida, optimizador-adam, epocas-y-lotes, early-stopping, pytorch, tensorflow-keras, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, regularizacion-l2, correlacion-de-pearson, fit-y-transform, division-por-grupos]
---

# Guía de defensa y revisión — Práctica 6: Seq2Seq y Transformers (Tatoeba y SNLI)

> **Referencias de esta práctica:**
> - [[practica6/GUIA_DUMMIES|Guía conceptual completa]] (explicación teórica, narrativa y resultados)
> - [[practica6/GUIA_CODIGO|Guía línea por línea completa]] (las 34 celdas de código comentadas línea por línea)
> - Notebook ejecutable: `practica6_seq2seq_transformers.ipynb` (54 celdas totales: 20 Markdown + 34 de código) · [Enlace Colab](https://colab.research.google.com/drive/1OiK0vL7sDElupSN7U9II69Ketie9GfU-)
> - Informe entregado: `informe/informe_practica6.pdf` (fuente en `informe/informe_practica6.tex`)

---

## Ficha rápida para el formulario y mapa de navegación

### Qué llenar en el formulario impreso
| Campo del formulario | Qué escribir exactamente |
|---|---|
| **`DATASET SEQ2SEQ`** | **Tatoeba inglés → español** (`spa-eng.zip`, ManyThings/Anki; **118 964** pares crudos → **118 961** únicos tras normalizar; **102 904** frases inglesas distintas; **10 286** frases únicas en prueba con hasta 24 referencias) |
| **`DATASET TRANSFORMERS`** | **SNLI** (*Stanford Natural Language Inference*, `stanfordnlp/snli`; **550 152** train → **549 367** con consenso → submuestra de **100 000** train, **9 842** val y **9 824** prueba oficiales; 3 clases balanceadas) |

> **Nota de alineación con la rúbrica — PyTorch vs. rótulo "(Tensorflow)" del formulario:**
> El criterio 3 del formulario impreso dice *"Implementación del modelo (Tensorflow)"*, pero **toda la Práctica 6 fue implementada en [[pytorch|PyTorch]]** (junto con Hugging Face `tokenizers` y `transformers`). Si el docente pregunta por el rótulo, responde con tres hechos concretos y verificables (ya documentados en el informe §1 y §5, y en la **Celda 54** del notebook):
> 1. **Límite real de cómputo:** inicialmente se corrió en la GPU gratuita de Colab, pero Colab cortó la sesión por límites de uso tras ~2 h. Al pasar a CPU local (Intel i5-12600H, 12 hilos), los 6 modelos tardaron **~5 h 15 min**; repetir los 6 modelos en Keras/TensorFlow habría duplicado el tiempo a más de 10 h sin aportar conclusiones nuevas sobre los datos.
> 2. **Encaje técnico de PyTorch + Hugging Face:** para arquitecturas no estándar (`Seq2SeqTorch` con `pack_padded_sequence` y atención Bahdanau, `TransformerTorch` Pre-LN con extracción de mapas de atención, decodificación voraz `traducir_voraz` y *fine-tuning* nativo de **BERT mini** con `AutoModelForSequenceClassification`), PyTorch permitió integrar los 6 modelos con una única infraestructura limpia.
> 3. **Comparación con [[tensorflow-keras|TensorFlow/Keras]] documentada:** el informe (§5) y la **Celda 54** contrastan ambos frameworks apoyándose en la **Práctica 5** (donde se implementaron los mismos modelos recurrentes en Keras y PyTorch con resultados equivalentes) y en la prueba previa de Colab que destapó una diferencia real de implementación: `nn.Embedding` en PyTorch arranca con `std=1.0` frente a `±0.05` en Keras, lo que al multiplicar por $\sqrt{d}=16$ tapaba la codificación posicional (`val_loss` `2.26` vs. `1.61` en Keras).

### Resumen cuantitativo de los 6 modelos (`salidas/resultados_prueba.csv`)
| Parte / Dataset | Modelo | Clase en notebook | Parámetros | Épocas | Tiempo CPU | Métrica principal | Métrica secundaria |
|---|---|---|---:|---:|---:|---:|---:|
| **A · Tatoeba** | Seq2Seq (GRU) | `Seq2SeqTorch(False)` | `6 941 504` | 12 | `45.5 min` | **BLEU `21.09`** | chrF `41.68` |
| **A · Tatoeba** | Seq2Seq + atención | `Seq2SeqTorch(True)` | `7 204 160` | 11 | `49.1 min` | **BLEU `34.27`** | chrF `56.23` |
| **A · Tatoeba** | Transformer | `TransformerTorch()` | `10 106 688` | 10 | `96.3 min` | **BLEU `42.69`** | chrF `62.56` |
| **B · SNLI** | *Ref: Clase mayoritaria* | — | — | — | — | acc. `0.3428` | — |
| **B · SNLI** | *Ref: Solo hipótesis* | `CountVectorizer` + `LogisticRegression` | — | — | segundos | acc. `0.6255` | — |
| **B · SNLI** | BiLSTM | `BiLSTMTorch()` | `3 614 211` | 5 | `23.2 min` | **acc. `0.6571`** | F1 macro `0.6552` |
| **B · SNLI** | Transformer (desde cero) | `TransformerClasificadorTorch()` | `4 670 211` | 6 | `70.3 min` | **acc. `0.7058`** | F1 macro `0.7033` |
| **B · SNLI** | **BERT mini** (*fine-tuning*) | `BertClasificador()` | `11 171 331` | 2 | `24.7 min` | **acc. `0.8112`** | F1 macro `0.8111` |

### Tabla resumen de la rúbrica oficial (Práctica 6)
| # | Criterio de la rúbrica | Peso | Sección de esta guía | Celdas del notebook | Sección del informe (`informe_practica6.pdf`) |
|---|---|---:|---|---|---|
| **1** | Selección y descripción del dataset | **20 %** | §1 | Celdas 1, 3, 7–8 (Parte A) y 28–29 (Parte B) | §1 (*Datasets y planteamiento*) |
| **2** | Fase de análisis y preprocesamiento | **20 %** | §2 | Celdas 9–16 (Parte A) y 30–37 (Parte B) | §2 (*Exploración y preprocesamiento*) |
| **3** | Implementación del modelo *(Tensorflow → PyTorch + HF)* | **40 %** | §3 | Celdas 5–6 (comunes), 18, 20, 23 (Parte A) y 39, 41, 43 (Parte B) | §3 (*Arquitectura y justificación*) |
| **4** | Resultados y análisis | **20 %** | §4 | Celdas 21, 23–27 (Parte A), 44–49 (Parte B), 51–54 (Global) | §4 (*Resultados*), §5 (*Análisis*) y §6 (*Conclusiones*) |

### Mapa rápido de navegación ("¿Dónde haces X?")

#### Configuración e infraestructura común
| Si el docente pregunta "¿dónde...?" | Celda (Código #) | Clases / funciones / variables clave | Salida en `salidas/` |
|---|---|---|---|
| Configuras Colab/local, `MODO_PRUEBA` y semillas | **Celda 3** (#1) | `EN_COLAB`, `MODO_PRUEBA` (`PRACTICA6_PRUEBA`), `SEMILLA = 42`, `dispositivo` | Crea `datos/` y `salidas/` |
| Defines codificación posicional y bloques Transformer Pre-LN | **Celda 5** (#2) | `codificacion_posicional`, `EmbeddingPosicionalTorch`, `BloqueCodificadorTorch`, `BloqueDecodificadorTorch`, `contar_parametros` | — |
| Recortas padding dinámico, entrenas con early stopping y guardas `.pt` | **Celda 6** (#3) | `largo_real`, `lotes_pytorch`, `perdida_y_aciertos`, `entrenar_pytorch`, `graficar_curvas`, `ya_entrenado`, `guardar_entrenado`, `cargar_entrenado` | `modelo_*.pt`, `historial_*.csv` |

#### Parte A — Seq2Seq: traducción inglés → español (Tatoeba)
| Si el docente pregunta "¿dónde...?" | Celda (Código #) | Clases / funciones / variables clave | Salida generada |
|---|---|---|---|
| Descargas y exploras `spa-eng.zip`, longitudes y vocabulario | **Celdas 8–10** (#4–#6) | `tatoeba`, `traducciones_por_frase`, `contar_palabras`, `palabras_minusculas`, `conteo_en`, `conteo_es` | `datos/spa-eng.zip` + 3 histogramas |
| Normalizas (NFC), haces split por frase inglesa y entrenas BPE | **Celdas 13–14** (#7–#8) | `normalizar`, `conjunto_de_frase`, `entrenar_tokenizador_bpe` (`Metaspace`), `tokenizador_en`, `tokenizador_es` | `salidas/tokenizador_bpe_en.json`, `tokenizador_bpe_es.json` (en #34) |
| Armas *teacher forcing*, padding a 32, referencias múltiples y máscaras | **Celdas 15–16** (#9–#10) | `LARGO_MAXIMO = 32`, `rellenar`, `datos_traduccion`, `X_prueba_fuente`, `referencias_prueba`, `mascara_padding`, `mascara_causal` | Visualización de máscaras |
| Defines Seq2Seq (sin/con atención Bahdanau) y Transformer enc–dec | **Celda 18** (#11) | `Seq2SeqTorch(con_atencion)`, `TransformerTorch`, `crear_modelo_traduccion` | `6.94 M` / `7.20 M` / `10.11 M` params |
| Entrenas (o cargas `.pt`) y graficas curvas de Tatoeba | **Celdas 20–21** (#12–#13) | `EPOCAS_TRADUCCION = 15`, `entrenar_pytorch(..., "traduccion", ...)`, `graficar_curvas` | `modelo_tatoeba_*_PyTorch.pt`, `historial_tatoeba_*.csv` |
| Decodificas vorazmente y calculas BLEU / chrF y BLEU por longitud | **Celdas 23–24** (#14–#15) | `ultimo_paso_argmax`, `traducir_voraz`, `bleu_y_chrf`, `GRUPOS_LARGO` | `salidas/bleu_por_longitud.png` |
| Inspeccionas ejemplos traducidos y dibujas mapas de atención | **Celdas 25–26** (#16–#17) | `traducciones_prueba`, `mapa_atencion`, `frase_ejemplo` | `salidas/mapas_atencion.png` |

#### Parte B — Transformers: inferencia textual (SNLI) y cierre global
| Si el docente pregunta "¿dónde...?" | Celda (Código #) | Clases / funciones / variables clave | Salida generada |
|---|---|---|---|
| Cargas SNLI, descartas `-1`, submuestreas 100k y auditas solapamiento | **Celdas 29–31** (#18–#20) | `datasets.load_dataset("stanfordnlp/snli")`, `TAMANO_TRAIN_SNLI = 100000`, `solapamiento`, `documentos_por_clase` | 3 gráficos exploratorios |
| Mides el sesgo de anotación con la línea base "solo hipótesis" | **Celda 33** (#21) | `CountVectorizer(ngram_range=(1, 2), min_df=3, binary=True)`, `LogisticRegression`, `exactitud_solo_hipotesis` | `0.6255` vs. `0.3428` |
| Entrenas WordPiece 10k, armas `[CLS] P [SEP] H [SEP]` y segmentos | **Celdas 36–37** (#22–#23) | `tokenizador_snli`, `TemplateProcessing`, `LARGO_SNLI = 64`, `codificar_snli` | `salidas/tokenizador_wordpiece_snli.json` (en #34) |
| Defines BiLSTM y Transformer Encoder desde cero | **Celda 39** (#24) | `BiLSTMTorch`, `TransformerClasificadorTorch` | `3.61 M` / `4.67 M` params |
| Entrenas BiLSTM + Transformer y haces *fine-tuning* de BERT mini | **Celdas 41, 43** (#25–#26) | `entrenar_pytorch(..., "clasificacion", ...)`, `NOMBRE_BERT`, `BertClasificador`, `entrenar_bert` (`AdamW` + warmup + AMP) | `modelo_snli_*_PyTorch.pt`, `historial_snli_*.csv` |
| Graficas curvas, evalúas prueba, matrices de confusión y subgrupos | **Celdas 44–48** (#27–#31) | `graficar_curvas`, `predecir_clases`, `ConfusionMatrixDisplay`, `classification_report`, `tiene_negacion` | `salidas/snli_confusion.png` |
| Exportas tabla global, comparativa 3 paneles y tokenizadores | **Celdas 51–53** (#32–#34) | `tabla_resultados`, `tokenizador_*.save(...)` | `salidas/resultados_prueba.csv`, `salidas/comparacion_modelos.png`, `*.json` |

---

## 1. Selección y descripción del dataset (20 %)

### Parte A — Seq2Seq: Tatoeba inglés → español

#### Qué responder y por qué
- **Origen y formato:** corpus paralelo **Tatoeba** (versión ManyThings/Anki publicada por TensorFlow en `spa-eng.zip`, archivo interno `spa.txt`), con una línea `inglés\tespañol` por par.
- **Tamaño y estructura:** **118 964 pares** originales (`0` duplicados exactos), con **102 904 frases inglesas distintas** y **113 322 frases españolas distintas**.
- **Por qué es ideal para [[seq2seq|Seq2Seq]]:**
  - Es una tarea genuina de secuencia a secuencia donde la entrada y la salida tienen longitudes variables y distinta estructura sintáctica (inglés → español).
  - Las frases son cortas (media ~6 palabras), lo que permite entrenar 3 arquitecturas completas (GRU sin atención, GRU + Bahdanau y Transformer) en CPU, pero contiene una cola de frases largas (hasta 47–49 palabras) suficiente para **evidenciar empíricamente el cuello de botella** del Seq2Seq sin atención.
  - **Desafíos lingüísticos reales:** **12 448 frases inglesas** tienen múltiples traducciones válidas (hasta **24** para *"I could kill you."* por el tuteo/ustedeo y pronombres del español) y el español duplica la riqueza morfológica del inglés por la conjugación verbal.

#### Dónde mostrarlo
- **Notebook:** Celda 1 (tabla resumen), Celda 7 (descripción), **Celda 8** (Código #4: descarga y estadísticas base).
- **Informe:** Sección 1 (*Datasets y planteamiento*).

### Parte B — Transformers: SNLI (Inferencia textual)

#### Qué responder y por qué
- **Origen y formato:** **Stanford Natural Language Inference** (Bowman et al., 2015), cargado desde Hugging Face (`stanfordnlp/snli`). Cada ejemplo es un par `(premise, hypothesis)` —la premisa es el pie de foto de Flickr30k y la hipótesis fue redactada por un humano— con etiqueta en 3 clases:
  - `0 = Implicación` (*entailment*): si la premisa es cierta, la hipótesis necesariamente lo es.
  - `1 = Neutral`: podría ser cierta o no con la información disponible.
  - `2 = Contradicción`: no pueden ser ciertas a la vez.
- **Tamaño y decisiones de partición:** el corpus oficial trae `550 152` pares de entrenamiento, `10 000` de validación y `10 000` de prueba. Tras eliminar los pares con etiqueta `-1` (donde los anotadores no llegaron a consenso: `785` en train, `158` en val, `176` en prueba), quedan `549 367` / `9 842` / `9 824`. Por límite de tiempo en CPU se tomó una **submuestra aleatoria reproducible (`SEMILLA = 42`) de `100 000` pares** para entrenamiento (`[33 451, 33 424, 33 125]`), manteniendo intactas las particiones oficiales de validación (`9 842`) y prueba (`9 824`).
- **Por qué es ideal para [[transformer|Transformers]]:** la [[inferencia-textual|inferencia textual (NLI)]] exige **comparar y alinear dos frases entre sí** (no basta clasificar un texto aislado), lo que la convierte en el benchmark clásico para un **Transformer Encoder** con `[CLS]` y segmentos (tipo BERT) y permite contrastar limpiamente RNN bidireccional vs. Transformer desde cero vs. [[fine-tuning|fine-tuning]] de BERT.

#### Dónde mostrarlo
- **Notebook:** Celda 28 (descripción), **Celda 29** (Código #18: carga de SNLI, limpieza de `-1`, submuestra y auditoría de premisas compartidas).
- **Informe:** Sección 1 (*Datasets y planteamiento*) y Sección 2 (*Exploración y preprocesamiento*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Carga y auditoría inicial de Tatoeba (Celda 8 / Código #4, extracto):**
```python
ruta_zip = os.path.join(DIR_DATOS, "spa-eng.zip")
if not os.path.exists(ruta_zip):
    urllib.request.urlretrieve("http://storage.googleapis.com/download.tensorflow.org/data/spa-eng.zip", ruta_zip)
with zipfile.ZipFile(ruta_zip) as archivo:
    nombre_txt = [nombre for nombre in archivo.namelist() if nombre.endswith("spa.txt")][0]
    lineas = archivo.read(nombre_txt).decode("utf-8").strip().split("\n")

pares = []
for linea in lineas:
    partes = linea.split("\t")
    pares.append((partes[0], partes[1]))
if MODO_PRUEBA:
    generador_prueba = np.random.RandomState(SEMILLA)
    pares = [pares[i] for i in sorted(generador_prueba.choice(len(pares), 4000, replace=False))]
...
traducciones_por_frase = tatoeba.groupby("ingles")["espanol"].nunique()
```

**Bloque B — Carga, filtrado de `-1` y submuestreo de SNLI (Celda 29 / Código #18, extracto):**
```python
snli = datasets.load_dataset("stanfordnlp/snli")
NOMBRES_CLASES_SNLI = ["Implicación", "Neutral", "Contradicción"]       # 0 = entailment, 1 = neutral, 2 = contradiction
TAMANO_TRAIN_SNLI = 100000
...
for particion, nombre in [("train", "train"), ("validation", "val"), ("test", "prueba")]:
    tabla = snli[particion].to_pandas()
    sin_etiqueta = (tabla["label"] == -1).sum()
    tabla = tabla[tabla["label"] != -1].reset_index(drop=True)
    if MODO_PRUEBA:
        tabla = tabla.sample(min(len(tabla), 4000 if nombre == "train" else 800), random_state=SEMILLA).reset_index(drop=True)
    elif nombre == "train":
        tabla = tabla.sample(TAMANO_TRAIN_SNLI, random_state=SEMILLA).reset_index(drop=True)
    tablas_snli[nombre] = tabla
...
premisas_compartidas = set(snli_train["premise"]) & set(tablas_snli["prueba"]["premise"])
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `archivo.read(nombre_txt).decode("utf-8")` | Lee `spa.txt` desde el `.zip` sin descomprimirlo en disco y lo decodifica en UTF-8 (imprescindible para `á, é, í, ó, ú, ñ, ¿, ¡`). |
| `traducciones_por_frase = tatoeba.groupby("ingles")["espanol"].nunique()` | Descubre las `12 448` frases inglesas con varias traducciones; esta auditoría obliga después a dividir por frase inglesa y usar referencias múltiples en BLEU. |
| `tabla = tabla[tabla["label"] != -1].reset_index(drop=True)` | Elimina los pares sin consenso humano (`-1`); dejar `-1` haría fallar `nn.CrossEntropyLoss` por índice fuera de rango `[0, 2]`. |
| `tabla.sample(TAMANO_TRAIN_SNLI, random_state=SEMILLA)` | Toma `100 000` pares equilibrados de train (y deja `val` y `prueba` oficiales intactos) para que el entrenamiento en CPU sea viable (~23–70 min por modelo). |
| `set(snli_train["premise"]) & set(tablas_snli["prueba"]["premise"])` | Verifica que casi no hay [[fuga-de-informacion|fuga de datos]] entre splits (solo `8` premisas compartidas en `9 824` pares de prueba). |

> Para el detalle completo de entorno y rutas (`EN_COLAB`, `MODO_PRUEBA`) y la carga completa, consulta [[practica6/GUIA_CODIGO|la guía línea por línea (Celdas #1, #4 y #18)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **¿Qué pasa si olvidamos filtrar `tabla["label"] != -1` en SNLI (Celda 29)?** PyTorch lanza un error en tiempo de ejecución (`IndexError` o `CUDA device-side assert`) dentro de `nn.CrossEntropyLoss` porque espera etiquetas en `{0, 1, 2}` y recibe `-1`.
- **¿Qué pasa si submuestreamos también `val` y `prueba` a 1 000 pares?** Las métricas pierden precisión estadística y dejan de ser comparables con el benchmark oficial de SNLI (`9 824` pares). Por eso el `elif nombre == "train":` solo recorta entrenamiento (salvo cuando `MODO_PRUEBA=1`).
- **¿Por qué en `MODO_PRUEBA` de Tatoeba (Celda 8) se hace `sorted(generador_prueba.choice(...))` en vez de `pares[:4000]`?** Porque `spa.txt` viene **ordenado de frases más cortas a más largas** (se comprueba en el tercer panel de la Celda 9). Tomar `pares[:4000]` entrenaría solo con frases de 1–2 palabras (*"Go."*, *"Hi."*).

---

## 2. Fase de análisis y preprocesamiento (20 %)

### Parte A — Seq2Seq (Tatoeba)

#### Qué responder y por qué
- **Hallazgos del EDA (Celdas 9–10):**
  - **Longitudes:** inglés media `6.31` palabras (p99 `14`, máx `47`), español media `6.08` (p99 `15`, máx `49`); [[correlacion-de-pearson|correlación]] `0.859`. Además `spa.txt` viene ordenado de frase corta a larga (si no se baraja, habría sesgo severo).
  - **Asimetría morfológica que justifica [[tokenizacion-subword]]:** inglés tiene `13 163` palabras distintas (`32.7 %` aparecen una sola vez; `2 061` cubren el 95 % del texto), mientras español tiene **`25 994`** (`41.2 %` una sola vez; **`5 544`** para el 95 %) debido a la conjugación (*habla, hablo, hablamos, hablaron, hablaba, hablará*).
- **Decisiones de preprocesamiento (Celdas 13–16):**
  1. **Normalización Unicode `NFC` + minúsculas + espacios simples** (`normalizar`): unifica caracteres con tilde (`á` como 1 código y no `a` + tilde combinada) y quita `3` duplicados que aparecieron tras pasar a minúsculas (`118 964 → 118 961`).
  2. **[[division-por-grupos|Split por frase inglesa]] 80 / 10 / 10 (evitar [[fuga-de-informacion]]):** se barajan las frases inglesas *únicas* y todas las traducciones de una misma frase van al mismo conjunto (`train: 95 176`, `val: 11 874`, `prueba: 11 911`). Si se hiciera split por fila, *"I'm tired."* aparecería en train y en prueba.
  3. **Tokenización subword BPE por idioma (`8 000` piezas, `Metaspace`, `min_frequency=2`):** entrenado **solo sobre `train`** ([[fit-y-transform|sin fuga de vocabulario]]). `Metaspace` reemplaza espacios por `▁` y los pega al inicio de cada palabra (*"hablaríamos"* → `['▁hablar', 'ía', 'mos']`; *"entendieron"* → `['▁entend', 'ieron']`), permitiendo reconstruir los espacios exactos al decodificar. Media de `1.08` piezas/palabra en inglés y `1.18` en español, prácticamente sin `[UNK]`.
  4. **Tokens especiales y [[teacher-forcing|teacher forcing]]:** `[PAD]=0, [UNK]=1, [BOS]=2, [EOS]=3`. Se descartan solo `69` pares (`0.06 %`) que superan `LARGO_MAXIMO = 32` piezas (`train: 95 118`, `val: 11 868`, `prueba: 11 906`). Al rellenar al final con `0`:
     - `fuente`: `[ids_en]` + ceros.
     - `destino_entrada`: `[BOS] + ids_es` + ceros.
     - `destino_salida`: `ids_es + [EOS]` + ceros (la misma secuencia desplazada un paso).
  5. **Referencias múltiples y [[mascaras-de-atencion|máscaras]]:** en prueba cada frase inglesa única (`10 286`) se traduce una sola vez y `sacrebleu` la compara contra **todas** sus traducciones válidas (hasta `24` columnas). Además se visualizan la máscara de padding (`fuente != 0`) y la máscara causal triangular.

#### Dónde mostrarlo
- **Notebook:** **Celdas 9–10** (Código #5–#6: longitudes, correlación, vocabulario), **Celdas 13–16** (Código #7–#10: normalización, split por frase, BPE, teacher forcing, referencias múltiples y gráfico de máscaras).
- **Informe:** Sección 2 (*Exploración y preprocesamiento*, viñeta Tatoeba).

### Parte B — Transformers (SNLI)

#### Qué responder y por qué
- **Hallazgos del EDA y sesgo de anotación (Celdas 30–33):**
  - **Balanceo:** clases perfectamente equilibradas (~33.3 % cada una; clase mayoritaria en prueba = **`34.28 %`**).
  - **Longitudes y solapamiento:** premisas media `12.86` palabras (p99 `31`), hipótesis media `7.42` (p99 `18`). Las hipótesis de **Implicación** son más cortas (`6.63` vs. `8.28` en Neutral) y tienen mayor solapamiento léxico con la premisa (**`0.622`** vs. `0.483` Neutral y `0.453` Contradicción).
  - **Palabras delatoras:** *outdoors* (`0.80`), *outside* (`0.66`), *something* (`0.66`) delatan Implicación; *friends* (`0.75`), *trying* (`0.72`) delatan Neutral; *sleeping* (`0.86`), *no* (`0.85`), *cat* (`0.82`) delatan Contradicción.
  - **Línea base "solo hipótesis" (`62.55 %`):** un clasificador simple (`CountVectorizer` 1–2-gramas binarios + `LogisticRegression`) entrenado **sin ver jamás la premisa** alcanza **`62.55 %`** en prueba (casi el doble del azar `34.28 %`). Demuestra los **artefactos de anotación** de SNLI y fija el piso mínimo real para saber si una red neuronal razona o solo explota atajos.
- **Decisiones de preprocesamiento (Celdas 36–37 y 43):**
  1. **WordPiece de `10 000` piezas** (algoritmo de BERT, continuaciones marcadas con `##`: *"snowdrift"* → `['snow', '##dr', '##ift']`), con `BertNormalizer(lowercase=True)` y `BertPreTokenizer()`, entrenado solo con `snli_train`.
  2. **Formato de par en una sola secuencia con segmentos:** `TemplateProcessing(pair="[CLS] $A [SEP] $B:1 [SEP]:1")` genera `[CLS] premisa [SEP] hipótesis [SEP]` y `type_ids` (`0` para premisa + primer `[SEP]`, `1` para hipótesis + segundo `[SEP]`).
  3. **Truncado y [[padding-de-secuencias|padding]] a `LARGO_SNLI = 64`:** media `25.9` piezas/par, p99 = `50.0`; con `64` solo se truncan `150` pares (`0.15 %`).
  4. **Tokenizador propio para BERT (Celda 43):** BERT mini usa obligatoriamente `AutoTokenizer.from_pretrained("google/bert_uncased_L-4_H-256_A-4")` (**30 522 piezas**) porque su matriz de embeddings preentrenada está indexada a ese vocabulario exacto; devuelve `[input_ids, token_type_ids, attention_mask]`.

#### Dónde mostrarlo
- **Notebook:** **Celdas 30–31** (Código #19–#20: longitudes, solapamiento y palabras delatoras), **Celda 33** (Código #21: línea base solo-hipótesis), **Celdas 36–37** (Código #22–#23: WordPiece 10k, segmentos y padding a 64), **Celda 43** (Código #26, líneas 1–16: `codificar_bert`).
- **Informe:** Sección 2 (*Exploración y preprocesamiento*, viñeta SNLI).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — BPE con `Metaspace` y *teacher forcing* en Tatoeba (Celdas 14–15 / Códigos #8–#9):**
```python
ESPECIALES = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
ID_PAD, ID_UNK, ID_BOS, ID_EOS = 0, 1, 2, 3

def entrenar_tokenizador_bpe(textos, tamano_vocabulario):
    tokenizador = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizador.pre_tokenizer = pre_tokenizers.Metaspace()     # el espacio se vuelve "▁" y se pega a la palabra siguiente
    tokenizador.decoder = decoders.Metaspace()                 # al decodificar, "▁" vuelve a ser espacio
    entrenador = trainers.BpeTrainer(vocab_size=tamano_vocabulario, special_tokens=ESPECIALES, min_frequency=2)
    tokenizador.train_from_iterator(textos, entrenador)
    return tokenizador
...
def rellenar(lista_ids, prefijo, sufijo):
    matriz = np.zeros((len(lista_ids), LARGO_MAXIMO), dtype="int64")      # 0 = [PAD]
    for fila in range(len(lista_ids)):
        secuencia = prefijo + lista_ids[fila] + sufijo
        matriz[fila, :len(secuencia)] = secuencia                           # relleno al final
    return matriz
...
fuente = rellenar([ids_en[i] for i in posiciones], [], [])
destino_entrada = rellenar([ids_es[i] for i in posiciones], [ID_BOS], [])
destino_salida = rellenar([ids_es[i] for i in posiciones], [], [ID_EOS])
```

**Bloque B — Línea base "solo hipótesis" y WordPiece + `TemplateProcessing` en SNLI (Celdas 33 y 36 / Códigos #21–#22):**
```python
vectorizador = CountVectorizer(ngram_range=(1, 2), min_df=3, binary=True)
X_hipotesis_train = vectorizador.fit_transform(snli_train["hypothesis"])
X_hipotesis_prueba = vectorizador.transform(tablas_snli["prueba"]["hypothesis"])
solo_hipotesis = LogisticRegression(max_iter=1000)
solo_hipotesis.fit(X_hipotesis_train, snli_train["label"])
...
tokenizador_snli = Tokenizer(models.WordPiece(unk_token="[UNK]"))
tokenizador_snli.normalizer = normalizers.BertNormalizer(lowercase=True)
tokenizador_snli.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
tokenizador_snli.decoder = decoders.WordPiece()
entrenador = trainers.WordPieceTrainer(vocab_size=TAMANO_VOCABULARIO_SNLI, special_tokens=ESPECIALES_SNLI)
tokenizador_snli.train_from_iterator(list(snli_train["premise"]) + list(snli_train["hypothesis"]), entrenador)
id_cls = tokenizador_snli.token_to_id("[CLS]")
id_sep = tokenizador_snli.token_to_id("[SEP]")
tokenizador_snli.post_processor = processors.TemplateProcessing(
    single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
    special_tokens=[("[CLS]", id_cls), ("[SEP]", id_sep)])
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `pre_tokenizers.Metaspace()` + `decoders.Metaspace()` | Marca el inicio de palabra con `▁` para que al unir subpalabras al decodificar se recuperen exactamente los espacios originales. |
| `special_tokens=ESPECIALES` con `"[PAD]"` en índice `0` | Garantiza que `ID_PAD == 0` coincida con `np.zeros(...)`, `fuente != 0` y `CrossEntropyLoss(ignore_index=0)`. |
| `destino_entrada = ... [ID_BOS], []` / `destino_salida = ... [], [ID_EOS]` | Implementa el desplazamiento de 1 paso del [[teacher-forcing]]: en la posición `t` el decoder recibe el token correcto anterior y predice el siguiente. |
| `fit_transform(train)` y `transform(prueba)` en `CountVectorizer` | Evita fuga de vocabulario de prueba hacia la línea base "solo hipótesis". |
| `pair="[CLS] $A [SEP] $B:1 [SEP]:1"` | Encadena premisa (`type_id=0`) e hipótesis (`type_id=1`) en una sola secuencia con `[CLS]` en la posición `0` para clasificar. |

> Para el split por frase inglesa (Celda 13 / #7), las referencias múltiples de `sacrebleu` (Celda 16 / #10) y `codificar_snli` (Celda 37 / #23), consulta [[practica6/GUIA_CODIGO|la guía línea por línea]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **¿Qué pasa si hacemos el split de Tatoeba por fila (`train_test_split(tatoeba)`) en vez de por frase inglesa (Celda 13)?** Las `12 448` frases inglesas con varias traducciones quedarían repartidas entre train y prueba: el modelo memorizaría frases vistas y el BLEU se inflaría artificialmente ([[fuga-de-informacion]]).
- **¿Qué pasa si en Tatoeba entrenamos el tokenizador BPE con todo `tatoeba["es"]` en vez de `tatoeba_train["es"]`?** Habría fuga de estadísticas subword desde prueba. Aunque el impacto en BLEU suele ser menor que fugar frases, viola la separación estricta de splits.
- **¿Qué pasa si le pasamos `X_train_snli` (codificado con nuestro WordPiece 10k) a `BertClasificador` en vez de `codificar_bert`?** Catástrofe silenciosa: los IDs `0..9999` apuntarían a palabras completamente distintas en la tabla preentrenada de 30 522 embeddings de BERT (recibiría texto sin sentido y colapsaría).
- **¿Por qué aquí el padding es al *final* (*post-padding*) y en la Práctica 5 era al *inicio* (*pre-padding*)?** En la P5 la RNN leía hasta el último paso sin empaquetar, así que los ceros al final habrían borrado el estado final. Aquí usamos `pack_padded_sequence` en las GRU/BiLSTM y máscaras explícitas (`fuente != 0`, `tokens != 0`) en atención y pérdida, por lo que el relleno al final se ignora de forma exacta y además `largo_real` puede recortarlo dinámicamente por lote.

---

## 3. Implementación del modelo — PyTorch + Hugging Face (40 %)

> Recuerda la nota inicial si preguntan por el rótulo "(Tensorflow)" del formulario: toda la implementación está en **PyTorch** (+ `transformers` para BERT) con justificación técnica y comparación directa frente a Keras en la Práctica 5 y en el informe §5.

### Infraestructura común y piezas del Transformer (Celdas 5–6 / Códigos #2–#3)

#### Qué responder y por qué
- **[[codificacion-posicional|Codificación posicional sinusoidal]] (`codificacion_posicional`):** la auto-atención trata la entrada como un conjunto sin orden (*permutation equivariant*); sumar senos (columnas pares) y cosenos (impares) con frecuencias $10000^{-2k/d}$ dota a cada posición de una huella única y permite captar distancias relativas sin añadir parámetros entrenables. Se guarda con `register_buffer` para que viaje con `.to(dispositivo)` pero no reciba gradientes.
- **El bug real de `sqrt(d)` con `nn.Embedding` en PyTorch:** siguiendo Vaswani et al. (2017), `EmbeddingPosicionalTorch.forward` escala los embeddings por $\sqrt{d} = \sqrt{256} = 16$. En PyTorch, `nn.Embedding` se inicializa por defecto con $\mathcal{N}(0, 1)$, así que al multiplicar por 16 los vectores quedaban en $\pm 16$ y **aplastaban** la codificación posicional ($\pm 1$): en la prueba de Colab el Transformer de PyTorch se quedaba en `val_loss = 2.26` frente a `1.61` en Keras (que inicia en `±0.05`). La solución exacta es `nn.init.normal_(self.embedding.weight, mean=0.0, std=dimension ** -0.5)` para que `embedding * √d` tenga desviación `~1.0`, en la misma escala que las ondas sinusoidales.
- **Bloques Pre-LN (`BloqueCodificadorTorch` y `BloqueDecodificadorTorch`):** aplican `LayerNorm` **antes** de cada subcapa (`x = x + dropout(subcapa(norma(x)))`) más una `LayerNorm` final tras el último bloque. Frente al Post-LN de 2017, [[layer-norm-y-residuales|Pre-LN]] deja una autopista directa para el gradiente y entrena estable sin requerir *warmup* delicado.
- **[[auto-atencion|Auto-atención multi-cabeza (Q, K, V)]] y [[mascaras-de-atencion|máscaras]]:**
  - Con `dimension = 256` y `CABEZAS = 4`, cada cabeza proyecta en `256 / 4 = 64` dimensiones y aprende relaciones distintas en paralelo.
  - **Convención crítica de PyTorch:** en `nn.MultiheadAttention`, `key_padding_mask=True` significa **ignorar** (al revés de nuestra máscara booleana `tokens != 0` donde `True` = token real y al revés de `attention_mask` de Hugging Face). Por eso siempre pasamos **`key_padding_mask=~mascara`**.
  - **Máscara causal en el decoder:** `torch.triu(torch.ones(pasos, pasos, dtype=torch.bool, device=x.device), diagonal=1)` marca `True` estrictamente encima de la diagonal para prohibir que el paso `i` mire los tokens futuros `i+1, ...` durante el *teacher forcing*.
- **Recorte dinámico de relleno (`largo_real` + `lotes_pytorch`):** aunque las matrices se almacenan con ancho `32` o `64`, cada mini-lote se corta exactamente hasta la última columna con algún token distinto de `0`. Acelera **2–3×** en CPU sin alterar ni un decimal del resultado.
- **Bucle `entrenar_pytorch`:** [[optimizador-adam|Adam]], `CrossEntropyLoss(ignore_index=0)` en traducción (y estándar en clasificación, donde `0` es *Implicación*, ¡no padding!), recorte de norma del gradiente a `1.0` (`clip_grad_norm_`), [[early-stopping|early stopping]] sobre `val_loss` con `PACIENCIA = 2` restaurando `copy.deepcopy(modelo.state_dict())`, y persistencia automática en `salidas/` (`ya_entrenado` / `guardar_entrenado` / `cargar_entrenado`).

#### Código clave — Piezas comunes del Transformer y entrenamiento (Celdas 5–6 / Códigos #2–#3)

**Bloque A — `EmbeddingPosicionalTorch` y bloques Pre-LN (Celda 5 / Código #2, extracto):**
```python
class EmbeddingPosicionalTorch(nn.Module):
    def __init__(self, tamano_vocabulario, dimension, largo_maximo, con_segmentos=False):
        super().__init__()
        self.dimension = dimension
        self.embedding = nn.Embedding(tamano_vocabulario, dimension)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=dimension ** -0.5)
        self.register_buffer("posiciones", torch.tensor(codificacion_posicional(largo_maximo, dimension)))
        self.segmentos = None
        if con_segmentos:
            self.segmentos = nn.Embedding(2, dimension)

    def forward(self, tokens, segmentos=None):
        x = self.embedding(tokens) * np.sqrt(self.dimension)
        x = x + self.posiciones[None, :tokens.shape[1], :]
        if self.segmentos is not None:
            x = x + self.segmentos(segmentos)
        return x

class BloqueCodificadorTorch(nn.Module):
    ...
    def forward(self, x, mascara):
        h = self.norma1(x)
        h, _ = self.atencion(h, h, h, key_padding_mask=~mascara, need_weights=False)   # PyTorch: True = ignorar
        x = x + self.dropout(h)
        h = self.ff2(torch.relu(self.ff1(self.norma2(x))))
        return x + self.dropout(h)

class BloqueDecodificadorTorch(nn.Module):
    ...
    def forward(self, x, salida_codificador, mascara_fuente):
        pasos = x.shape[1]
        futuro = torch.triu(torch.ones(pasos, pasos, dtype=torch.bool, device=x.device), diagonal=1)  # True = prohibido
        h = self.norma1(x)
        h, _ = self.auto_atencion(h, h, h, attn_mask=futuro, need_weights=False)
        x = x + self.dropout(h)
        h = self.norma2(x)
        h, pesos = self.atencion_cruzada(h, salida_codificador, salida_codificador, key_padding_mask=~mascara_fuente)
        self.pesos_atencion = pesos.detach()             # promedio de las cabezas, para graficar
        x = x + self.dropout(h)
        h = self.ff2(torch.relu(self.ff1(self.norma3(x))))
        return x + self.dropout(h)
```

**Bloque B — Pérdida con `ignore_index=0`, `largo_real` y paso de entrenamiento (Celda 6 / Código #3, extracto):**
```python
def largo_real(tensor):
    columnas_usadas = (tensor != 0).any(dim=0).nonzero()
    if len(columnas_usadas) == 0:
        return 1
    return int(columnas_usadas[-1]) + 1
...
if tarea == "traduccion":
    funcion_perdida = nn.CrossEntropyLoss(ignore_index=0)          # el relleno (0) no cuenta
else:
    funcion_perdida = nn.CrossEntropyLoss()
...
for lote, y_lote in lotes_pytorch(tensores_train, y_train, tamano_lote, True, generador, tarea):
    optimizador.zero_grad()
    logits = modelo(*lote)
    perdida, aciertos, cantidad = perdida_y_aciertos(logits, y_lote, tarea, funcion_perdida)
    perdida.backward()
    torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
    optimizador.step()
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `nn.init.normal_(self.embedding.weight, mean=0.0, std=dimension ** -0.5)` | Corrige el bug de escala de PyTorch: al multiplicar por $\sqrt{d}$ los embeddings quedan en $\sim \mathcal{N}(0,1)$, igual que la codificación posicional. |
| `self.register_buffer("posiciones", ...)` | Registra la matriz fija sinusoidal como *buffer*: se mueve con `.to(dispositivo)` y se guarda en `state_dict`, pero no se entrena. |
| `key_padding_mask=~mascara` | Invierte `mascara` (`True`=real → `True`=ignorar) para cumplir la convención de `nn.MultiheadAttention`. |
| `torch.triu(torch.ones(pasos, pasos, dtype=torch.bool, device=x.device), diagonal=1)` | Máscara causal del decoder: bloquea las columnas estrictamente posteriores a la fila actual (`diagonal=1`). |
| `self.pesos_atencion = pesos.detach()` | Guarda los pesos de atención cruzada desacoplados del grafo de autograd para graficar mapas sin fuga de memoria. |
| `nn.CrossEntropyLoss(ignore_index=0)` | Ignora el token `[PAD]=0` en la pérdida y los gradientes de traducción (en SNLI NO se usa porque `0` es *Implicación*). |

---

### Parte A — Modelos de traducción (Tatoeba)

#### Qué responder y por qué
Los tres modelos comparten `DIMENSION_TRADUCCION = 256`, vocabularios BPE de `8 000` piezas (`VOCAB_EN`, `VOCAB_ES`), lotes de `256` y hasta `15` épocas con paciencia `2`:
1. **`Seq2SeqTorch(con_atencion=False)` (`6 941 504` parámetros, `lr = 0.001`):**
   - Codificador [[gru|GRU]] (`256`) empaquetado con `pack_padded_sequence(..., enforce_sorted=False)` para que `ultimo_estado` sea exactamente el estado en el último token real de cada frase (no tras leer ceros).
   - El decodificador GRU (`256`) arranca desde ese único vector `ultimo_estado`: **el cuello de botella** que comprime toda la frase inglesa en 256 números.
2. **`Seq2SeqTorch(con_atencion=True)` (`7 204 160` parámetros, solo `+3.8 %`, `lr = 0.001`):**
   - Mismo par de GRU, pero conserva todos los `estados_codificador` (`pad_packed_sequence(..., total_length=fuente.shape[1])`) y añade [[mecanismo-de-atencion|atención aditiva de Bahdanau]]:
     $$e_{ij} = v^\top \tanh(W_q s_i + W_k h_j), \qquad c_i = \sum_j \mathrm{softmax}_j(e_{ij})\, h_j$$
   - **Detalle de eficiencia ("ubicación al estilo Luong"):** la consulta `s_i` es la *salida* del decodificador GRU, lo que permite correr la GRU del decoder una sola vez sobre toda la secuencia (en paralelo por lote) y vectorizar la atención con *broadcasting* `[:, :, None, :] + [:, None, :, :]` y `torch.bmm`, evitando un bucle lento paso a paso en Python. La función de puntaje sí es la aditiva de Bahdanau.
   - Los puntajes sobre `[PAD]` se anulan con `masked_fill(~mascara_fuente[:, None, :], -1e9)` antes del `softmax`.
3. **`TransformerTorch()` (`10 106 688` parámetros, `lr = 0.0005`):**
   - Encoder–decoder completo: `CAPAS_TRADUCCION = 3` bloques `BloqueCodificadorTorch` + `3` bloques `BloqueDecodificadorTorch`, `CABEZAS = 4`, `DIMENSION_FF_TRADUCCION = 512`, `LayerNorm` final en encoder y decoder y proyección lineal `256 → 8000`.
   - Usa tasa menor (`0.0005` vs. `0.001`) porque los productos punto de la atención son más sensibles a pasos grandes sin *warmup*.
4. **[[decodificacion-voraz|Decodificación voraz (*greedy*)]] (`traducir_voraz` y `ultimo_paso_argmax`, Celda 23):** en inferencia no existe la frase objetivo; se empieza con `[BOS]` (`ID_BOS = 2`) y en cada paso `0..31` se toma `logits[:, -1, :].argmax(dim=-1)`, se añade a `destino`, se congela con `[PAD]` toda fila que ya emitió `[EOS]` (`terminada`), y se corta el bucle cuando `terminada.all()`.

#### Dónde mostrarlo
- **Notebook:** **Celda 18** (Código #11: `Seq2SeqTorch` y `TransformerTorch`), **Celda 20** (Código #12: bucle de entrenamiento y checkpointing), **Celda 23** (Código #14: `ultimo_paso_argmax` y `traducir_voraz`).
- **Informe:** Sección 3 (*Arquitectura y justificación*, párrafo Traducción).

#### Código clave — `Seq2SeqTorch`, `TransformerTorch` y `traducir_voraz` (Celdas 18 y 23 / Códigos #11 y #14)
```python
class Seq2SeqTorch(nn.Module):
    ...
    def forward(self, fuente, destino):
        mascara_fuente = fuente != 0
        largos = mascara_fuente.sum(dim=1).cpu()
        empaquetado = nn.utils.rnn.pack_padded_sequence(self.embedding_fuente(fuente), largos, batch_first=True,
                                                        enforce_sorted=False)
        estados_codificador, ultimo_estado = self.codificador(empaquetado)
        estados_codificador, _ = nn.utils.rnn.pad_packed_sequence(estados_codificador, batch_first=True,
                                                                  total_length=fuente.shape[1])
        salida_decodificador, _ = self.decodificador(self.embedding_destino(destino), ultimo_estado)
        if self.con_atencion:
            consulta = self.W_q(salida_decodificador)[:, :, None, :]                      # (lote, T, 1, d)
            claves = self.W_k(estados_codificador)[:, None, :, :]                         # (lote, 1, S, d)
            puntajes = self.v(torch.tanh(consulta + claves)).squeeze(-1)                  # (lote, T, S)
            puntajes = puntajes.masked_fill(~mascara_fuente[:, None, :], -1e9)            # el relleno no recibe atención
            pesos = torch.softmax(puntajes, dim=-1)
            self.pesos_atencion = pesos.detach()
            contexto = torch.bmm(pesos, estados_codificador)                              # (lote, T, d)
            salida_decodificador = torch.tanh(self.combinar(torch.cat([salida_decodificador, contexto], dim=-1)))
        return self.salida(salida_decodificador)
```
```python
class TransformerTorch(nn.Module):
    ...
    def forward(self, fuente, destino):
        mascara_fuente = fuente != 0
        x = self.dropout(self.embedding_fuente(fuente))
        for bloque in self.codificador:
            x = bloque(x, mascara_fuente)
        salida_codificador = self.norma_codificador(x)
        y = self.dropout(self.embedding_destino(destino))
        for bloque in self.decodificador:
            y = bloque(y, salida_codificador, mascara_fuente)
        return self.salida(self.norma_decodificador(y))
```
```python
def traducir_voraz(modelo, X_fuente, tamano_lote=500):
    modelo.eval()
    traducciones = []
    for inicio in range(0, len(X_fuente), tamano_lote):
        fuente = X_fuente[inicio:inicio + tamano_lote]
        largo_fuente = max(1, int((fuente != 0).sum(axis=1).max()))
        fuente = fuente[:, :largo_fuente]
        destino = np.zeros((len(fuente), LARGO_MAXIMO + 1), dtype="int64")
        destino[:, 0] = ID_BOS
        terminada = np.zeros(len(fuente), dtype=bool)
        for paso in range(LARGO_MAXIMO):
            siguiente = ultimo_paso_argmax(modelo, fuente, destino[:, :paso + 1])
            siguiente[terminada] = ID_PAD
            destino[:, paso + 1] = siguiente
            terminada = terminada | (siguiente == ID_EOS)
            if terminada.all():
                break
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `pack_padded_sequence(..., largos, batch_first=True, enforce_sorted=False)` | Detiene la GRU en el último token real de cada frase sin exigir ordenar el lote por longitud; evita contaminar `ultimo_estado` con ceros. |
| `pad_packed_sequence(..., total_length=fuente.shape[1])` | Desempaqueta los estados de vuelta al ancho exacto de `mascara_fuente` para alinearlos en la atención. |
| `puntajes.masked_fill(~mascara_fuente[:, None, :], -1e9)` | Asigna $-\infty$ práctico a las columnas `[PAD]` para que `softmax` les dé peso `0.0`. |
| `torch.bmm(pesos, estados_codificador)` | Multiplicación matricial por lote `(B, T, S) @ (B, S, d) → (B, T, d)`: calcula el vector de contexto en cada paso del decoder. |
| `siguiente[terminada] = ID_PAD` y `terminada = terminada \| (siguiente == ID_EOS)` | En decodificación por lotes, congela las frases que ya emitieron `[EOS]` mientras las demás siguen generando. |

---

### Parte B — Modelos de inferencia textual (SNLI)

#### Qué responder y por qué
Como la salida es **una sola etiqueta** (3 clases), **no se necesita decoder**: basta un codificador que lea el par `[CLS] premisa [SEP] hipótesis [SEP]`.
1. **`BiLSTMTorch` (`3 614 211` parámetros, `lr = 0.001`, lotes `256`):**
   - Embedding `256` → [[rnn-bidireccional|LSTM bidireccional]] de `256` unidades por dirección empaquetada con `pack_padded_sequence`.
   - Concatena el último estado hacia adelante y hacia atrás (`torch.cat([ultimo_estado[0], ultimo_estado[1]], dim=1)`, `512` dimensiones) → `Dropout(0.3)` → `Linear(512, 3)`.
2. **`TransformerClasificadorTorch` (`4 670 211` parámetros, `lr = 0.0005`, lotes `256`):**
   - `EmbeddingPosicionalTorch(VOCAB_SNLI, 256, 64, con_segmentos=True)` (suma embedding + posición sinusoidal + embedding de segmento `0/1`) → `CAPAS_SNLI = 4` bloques `BloqueCodificadorTorch` (`CABEZAS = 4`, `DIMENSION_FF_SNLI = 512`, **bidireccional, sin máscara causal**) → `LayerNorm` → extrae **solo el vector de `[CLS]` en `x[:, 0, :]`** → `Dropout(0.1)` → `Linear(256, 3)`.
3. **`BertClasificador` — [[fine-tuning|fine-tuning]] de BERT mini (`11 171 331` parámetros):**
   - Carga `google/bert_uncased_L-4_H-256_A-4` (`AutoModelForSequenceClassification.from_pretrained(..., num_labels=3)`): **exactamente la misma arquitectura** de bloques (`4` capas, `H=256`, `4` cabezas) que nuestro Transformer desde cero, aislando limpiamente el efecto del **preentrenamiento** (los `11.2 M` frente a `4.7 M` vienen casi enteros del vocabulario WordPiece `30 522` vs. `10 000`).
   - El reporte de carga (`UNEXPECTED` en `cls.predictions.*` y `cls.seq_relationship.*`; `MISSING` en `classifier.weight/bias`) es completamente normal: se descartan las cabezas de preentrenamiento (MLM/NSP) y se crea una cabeza nueva aleatoria `256 → 3`.
   - **Entrenamiento especializado (`entrenar_bert`, Celda 43):** solo **`2` épocas**, lotes de `128`, **`AdamW(lr=1e-4, weight_decay=0.01)`** ([[regularizacion-l2|weight decay desacoplado]]), **`get_linear_schedule_with_warmup`** con **10 % de *warmup* lineal** (sube `lr` de `0` a `1e-4` para que la cabeza aleatoria inicial no destruya los pesos preentrenados, y luego decae a `0`), recorte de gradiente a `1.0` y precisión mixta automática (`torch.autocast` + `GradScaler`) activada solo si hay GPU.

#### Dónde mostrarlo
- **Notebook:** **Celda 39** (Código #24: `BiLSTMTorch` y `TransformerClasificadorTorch`), **Celda 41** (Código #25: entrenamiento de ambos), **Celda 43** (Código #26: `BertClasificador` y `entrenar_bert`).
- **Informe:** Sección 3 (*Arquitectura y justificación*, párrafo SNLI).

#### Código clave — `BiLSTMTorch`, `TransformerClasificadorTorch` y `entrenar_bert` (Celdas 39 y 43 / Códigos #24 y #26)
```python
class BiLSTMTorch(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SNLI, DIMENSION_SNLI)
        self.lstm = nn.LSTM(DIMENSION_SNLI, DIMENSION_SNLI, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.salida = nn.Linear(2 * DIMENSION_SNLI, 3)

    def forward(self, tokens):
        largos = (tokens != 0).sum(dim=1).cpu()
        empaquetado = nn.utils.rnn.pack_padded_sequence(self.embedding(tokens), largos, batch_first=True,
                                                        enforce_sorted=False)
        _, (ultimo_estado, _) = self.lstm(empaquetado)            # (2 direcciones, lote, 256)
        resumen = torch.cat([ultimo_estado[0], ultimo_estado[1]], dim=1)
        return self.salida(self.dropout(resumen))

class TransformerClasificadorTorch(nn.Module):
    ...
    def forward(self, tokens, segmentos):
        mascara = tokens != 0
        x = self.dropout(self.embedding(tokens, segmentos))
        for bloque in self.bloques:
            x = bloque(x, mascara)
        x = self.norma(x)
        return self.salida(self.dropout(x[:, 0, :]))
```
```python
class BertClasificador(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModelForSequenceClassification.from_pretrained(NOMBRE_BERT, num_labels=3)

    def forward(self, ids, segmentos, mascara):
        return self.bert(input_ids=ids, token_type_ids=segmentos, attention_mask=mascara).logits
...
optimizador = torch.optim.AdamW(modelo.parameters(), lr=0.0001, weight_decay=0.01)
pasos_totales = EPOCAS_BERT * ((len(y_train) + TAMANO_LOTE_BERT - 1) // TAMANO_LOTE_BERT)
programador = get_linear_schedule_with_warmup(optimizador, int(0.1 * pasos_totales), pasos_totales)
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `torch.cat([ultimo_estado[0], ultimo_estado[1]], dim=1)` | Une el último estado oculto de la lectura izquierda→derecha y derecha→izquierda (`256 + 256 = 512`). |
| `self.salida(self.dropout(x[:, 0, :]))` | Clasifica a partir del vector del token `[CLS]` (posición `0`), que tras 4 capas de auto-atención bidireccional resumió todo el par. |
| `self.bert(input_ids=ids, token_type_ids=segmentos, attention_mask=mascara).logits` | Pasa los tres tensores a BERT (en HF `attention_mask=1` es real y `0` es padding, opuesto a PyTorch) y extrae `.logits` `(lote, 3)`. |
| `AdamW(..., lr=0.0001, weight_decay=0.01)` + `get_linear_schedule_with_warmup` | Protege el conocimiento preentrenado contra el **olvido catastrófico**; `programador.step()` se llama **en cada lote**, no por época. |

> Para el detalle completo del bucle de `entrenar_bert` con `GradScaler`/`autocast` y el entrenamiento de BiLSTM/Transformer, consulta [[practica6/GUIA_CODIGO|la guía línea por línea (Celdas #24–#26)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Quitar la máscara causal (`attn_mask=futuro`) en `BloqueDecodificadorTorch` (Celda 5):** durante el entrenamiento con *teacher forcing* el paso `i` ve directamente la respuesta en `i+1` → **fuga del futuro**: `loss` baja casi a 0 haciendo trampa, pero en `traducir_voraz` (sin futuro) el BLEU colapsa.
- **Quitar `~` en `key_padding_mask=~mascara` (Celda 5):** invierte la máscara de PyTorch → el Transformer **ignora todas las palabras reales** y atiende solo a los `[PAD]` (o produce `NaN` cuando no hay padding en el lote tras el recorte dinámico).
- **Quitar `nn.init.normal_(..., std=dimension ** -0.5)` dejando `* np.sqrt(self.dimension)` (Celda 5):** reproduce exactamente el bug encontrado en Colab: los embeddings quedan en `±16` frente a `±1` de la codificación posicional, el modelo pierde la noción de orden y `val_loss` empeora gravemente (~`2.26` vs. `1.67`).
- **Quitar `ignore_index=0` en `CrossEntropyLoss` de traducción (Celda 6):** el modelo dedica gran parte de su capacidad y gradientes a predecir ceros de relleno `[PAD]`, infla artificialmente la exactitud y degrada la calidad real de la traducción. (Inversamente, poner `ignore_index=0` en SNLI ignoraría por completo la clase `0 = Implicación`!).
- **Cambiar `CABEZAS = 4` a `CABEZAS = 5` (Celda 18):** lanza inmediatamente `AssertionError: embed_dim must be divisible by num_heads` porque `256` no es divisible entre `5` (debe ser divisor de `256`: `1, 2, 4, 8, 16`).
- **Subir el `lr` de BERT de `0.0001` a `0.01` (Celda 43):** provoca **olvido catastrófico**: los gradientes grandes de la cabeza aleatoria destruyen los pesos preentrenados en los primeros lotes y BERT colapsa al azar (~33 %).
- **Usar `x[:, -1, :]` en vez de `x[:, 0, :]` en `TransformerClasificadorTorch` (Celda 39):** por el *post-padding*, la última columna `-1` suele ser `[PAD]` (no el final real de cada frase), mientras que `0` es siempre `[CLS]`.
- **Probar un cambio de arquitectura en vivo sin esperar horas:** activa la variable de entorno `PRACTICA6_PRUEBA=1` (o asigna `MODO_PRUEBA = True` en la Celda 3): recorta datos (`4 000` pares) y corre `1` época completa de todo el pipeline en ~4 min sin sobrescribir ni reutilizar los checkpoints reales (`ya_entrenado` devuelve `False` cuando `MODO_PRUEBA` es `True`).

---

## 4. Resultados y análisis (20 %)

### Parte A — Traducción (Tatoeba)

#### Qué responder y por qué
- **Evolución clara entre las tres generaciones (Celda 23 y `resultados_prueba.csv`):**
  - `Seq2Seq` (GRU): mejor `val_loss = 2.5241` (ép. 10/12), **BLEU `21.09`**, **chrF `41.68`**, `45.5 min`.
  - `Seq2Seq + atención` (Bahdanau): mejor `val_loss = 2.0740` (ép. 9/11), **BLEU `34.27` (+13.2 puntos con solo +3.8 % de parámetros)**, **chrF `56.23`**, `49.1 min`.
  - `Transformer` (3+3 Pre-LN): mejor `val_loss = 1.6662` (ép. 8/10), **BLEU `42.69` (+8.4 puntos adicionales)**, **chrF `62.56`**, `96.3 min`.
- **Evidencia del cuello de botella — BLEU por longitud (Celda 24, `salidas/bleu_por_longitud.png`):**

| Palabras EN | Frases prueba | Seq2Seq | Seq2Seq + atención | Transformer |
|---|---:|---:|---:|---:|
| `1–4` | `2 467` | `29.6` | `38.9` | **`49.9`** |
| `5–7` | `4 953` | `24.9` | `37.2` | **`46.2`** |
| `8–10` | `2 170` | `16.6` | `32.3` | **`39.6`** |
| `11–14` | `585` | `10.9` | `26.6` | **`33.5`** |
| `15–100` | `111` | **`7.1`** (−76 %) | `22.4` (−42 %) | **`27.1`** (−46 %) |

  Sin atención el BLEU cae a **un cuarto** (`29.6 → 7.1`) porque 256 números no pueden memorizar una frase de 15+ palabras. Con atención el decoder vuelve a consultar toda la fuente en cada paso (`7.1 → 22.4`) y el Transformer domina en todos los rangos.
- **Mapas de atención (Celda 26, `salidas/mapas_atencion.png`):** sobre *"i don't think that tom will be able to finish the report by tomorrow."*:
  - **Seq2Seq + atención:** muestra una **diagonal casi perfecta** (*no ↔ don't*, *podrá ↔ able*, *terminar ↔ finish*, *informe ↔ report*) aprendida **sin supervisión de alineación**.
  - **Transformer:** mapa de la última capa (promedio de 4 cabezas) más difuso porque la alineación se reparte entre capas y cabezas; además reproduce un fallo típico de la [[decodificacion-voraz]]: **repetición** (*"el reporte para el reporte para..."*).
- **Curvas y errores cualitativos (Celdas 21 y 25):** en los 3 modelos `val_loss` se estanca tras ~8–10 épocas mientras `train_loss` sigue bajando ([[sobreajuste]] frenado por *early stopping*). Errores reales observados: Seq2Seq inventa frases fluidas pero ajenas a la fuente (*"tom talks to you more than he talks to any other girl."* → *"tom le pidió a mary que te enseñara más de lo que le dan."*), sustituciones léxicas (*"el pan está llorado"*), repeticiones por decodificación voraz (*"el pan se fresco es fresco."*), y traducciones válidas penalizadas por [[bleu|BLEU]] (*"volveré a las 6:00."* frente a *"vuelvo a las seis y media."*), razón por la cual también se reporta **chrF**.

#### Dónde mostrarlo
- **Notebook:** **Celda 21** (curvas), **Celda 23** (tabla BLEU/chrF), **Celda 24** (`bleu_por_longitud.png`), **Celda 25** (ejemplos cualitativos), **Celda 26** (`mapas_atencion.png`), **Celda 27** (síntesis).
- **Informe:** §4 (Tabla 1 y Figura 1 `bleu_por_longitud.png`) y §5 (Figura 2 `mapas_atencion.png`). *(Las curvas también se guardaron en `informe/figuras/tatoeba_curvas.png`.)*

### Parte B — Inferencia textual (SNLI) y análisis comparativo global

#### Qué responder y por qué
- **Salto real contra líneas base (Celda 45 y `resultados_prueba.csv`):**
  - Clase mayoritaria: `0.3428` · **Solo hipótesis**: **`0.6255`**.
  - `BiLSTM`: `5` épocas, `23.2 min`, **accuracy `0.6571`**, F1 macro `0.6552` (apenas `+3.2` puntos sobre no leer la premisa).
  - `Transformer` desde cero (4 capas, 256, 4 cabezas): `6` épocas, `70.3 min`, **accuracy `0.7058`**, F1 macro `0.7033` (`+4.9` sobre BiLSTM).
  - **`BERT mini` preentrenado** (misma arquitectura 4/256/4): solo **`2` épocas**, **`24.7 min`**, **accuracy `0.8112`**, F1 macro `0.8111` (**`+10.5` puntos sobre el Transformer desde cero en un tercio del tiempo**).
- **Prueba diagnóstica por subgrupos (Celda 47) — quién razona y quién vive de atajos:**

| Subgrupo en prueba (`9 824` pares) | Pares | BiLSTM | Transformer | BERT mini |
|---|---:|---:|---:|---:|
| **`solo hipótesis acierta == False`** *(difíciles, sin atajo)* | `3 679` | **`0.341`** *(azar)* | `0.459` | **`0.668`** |
| `solo hipótesis acierta == True` *(con pista en hipótesis)* | `6 145` | `0.846` | `0.854` | `0.897` |
| `negacion == True` *(69.7 % son contradicción)* | `201` | `0.731` | `0.796` | `0.811` |
| `solapamiento alto >= 0.8` | `1 375` | `0.666` | `0.759` | `0.881` |
| `largo > 40` piezas | `678` | `0.624` | `0.667` | `0.791` |

  **Lectura clave:** en los `3 679` pares donde la hipótesis no delata la respuesta, la **BiLSTM saca `34.1 %` (= azar puro)**; prácticamente no usa la premisa. El Transformer desde cero mejora (`45.9 %` y sube mucho en solapamiento alto `0.666 → 0.759` al cruzar palabra a palabra). **BERT mini (`66.8 %`)** es el único que razona de forma consistente gracias al conocimiento semántico preentrenado.
- **[[matriz-de-confusion|Matrices de confusión]] y errores cualitativos (Celdas 46 y 48, `salidas/snli_confusion.png`):**
  - **Neutral** es la clase más difícil para los 3 modelos (F1: BiLSTM `0.647`, Transformer `0.664`, BERT `0.766`) porque exige detectar información que *falta* en la premisa.
  - Confusión grave Implicación ↔ Contradicción: BiLSTM **`703`** casos, Transformer **`542`**, BERT solo **`177`**.
  - Desacuerdos: **`2 087`** pares solo los acierta BERT frente a `573` solo BiLSTM (`1 282` ninguno). Los errores restantes de BERT requieren conocimiento del mundo (*"Marco Polo"* es un juego de pileta) o paráfrasis coloquiales (*gal / snug / chats*).
- **Síntesis comparativa RNN vs. Atención vs. Transformer y Keras vs. PyTorch (Celdas 51–54):**
  - El Transformer gana en ambas tareas pero tarda ~2× más por época en CPU (`10–12 min` frente a `4–5 min` de GRU/BiLSTM); su paralelización brilla sobre todo en GPU.
  - **Conclusión práctica:** hoy, en NLP, el factor decisivo es **Transformer preentrenado + *fine-tuning***; entrenar desde cero solo se justifica cuando no existe modelo preentrenado para el idioma o dominio.
  - **Mejoras concretas propuestas:** *beam search* y penalización de repeticiones en decodificación, entrenar SNLI con los `549 k` pares completos en GPU, y en traducción hacer *fine-tuning* de un modelo preentrenado (p. ej. MarianMT).

#### Dónde mostrarlo
- **Notebook:** **Celda 44** (curvas SNLI), **Celda 45** (tabla accuracy/F1), **Celda 46** (`snli_confusion.png` y `classification_report`), **Celda 47** (análisis por subgrupos), **Celda 48** (ejemplos BERT vs. BiLSTM), **Celdas 51–54** (`resultados_prueba.csv`, `comparacion_modelos.png`, guardado de tokenizadores y análisis comparativo).
- **Informe:** §4 (Tabla 1), §5 (Figura 3 `snli_confusion.png` y comparación de frameworks) y §6 (*Conclusiones y mejoras*). *(Curvas SNLI en `informe/figuras/snli_curvas.png`.)*

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Evaluación BLEU/chrF y extracción de mapas de atención (Celdas 23 y 26 / Códigos #14 y #17):**
```python
def bleu_y_chrf(hipotesis, referencias):
    return (sacrebleu.corpus_bleu(hipotesis, referencias).score,
            sacrebleu.corpus_chrf(hipotesis, referencias).score)
...
def mapa_atencion(nombre, frase):
    modelo = modelos_traduccion[nombre]
    fuente = np.array([tokenizador_en.encode(frase).ids])
    traduccion = traducir_voraz(modelo, fuente)[0]
    ids_traduccion = tokenizador_es.encode(traduccion).ids
    destino = np.array([[ID_BOS] + ids_traduccion])
    with torch.no_grad():
        modelo(torch.as_tensor(fuente).to(dispositivo), torch.as_tensor(destino).to(dispositivo))
    if nombre == "Transformer":
        pesos = modelo.decodificador[-1].pesos_atencion[0]          # último bloque, promedio de las 4 cabezas
    else:
        pesos = modelo.pesos_atencion[0]
```

**Bloque B — Diagnóstico de sesgo por subgrupos en SNLI (Celda 47 / Código #30, extracto):**
```python
snli_prueba["negacion"] = snli_prueba["hypothesis"].map(tiene_negacion)
snli_prueba["piezas"] = (X_prueba_snli != 0).sum(axis=1)
...
snli_prueba["solapamiento alto"] = np.array(solapamientos) >= 0.8
snli_prueba["largo"] = pd.cut(snli_prueba["piezas"], [0, 20, 30, 40, 200], labels=["≤20", "21–30", "31–40", ">40"])
snli_prueba["solo hipótesis acierta"] = prediccion_solo_hipotesis == y_prueba_snli

for nombre in MODELOS_SNLI:
    snli_prueba[nombre] = predicciones_snli[nombre] == y_prueba_snli
for agrupador in ["negacion", "solapamiento alto", "largo", "solo hipótesis acierta"]:
    tabla = snli_prueba.groupby(agrupador, observed=True)[MODELOS_SNLI].mean().round(3)
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `sacrebleu.corpus_bleu(hipotesis, referencias).score` | Calcula BLEU estándar reproducible (0–100) sobre todo el corpus contra las 24 columnas de referencias válidas. |
| `modelo.decodificador[-1].pesos_atencion[0]` | Extrae la matriz `(T, S)` de atención cruzada del último bloque del Transformer (promedio de las 4 cabezas) para graficar el mapa de calor. |
| `snli_prueba["solo hipótesis acierta"] = prediccion_solo_hipotesis == y_prueba_snli` | Separa los pares con atajo superficial (`6 145`) de los pares difíciles (`3 679`) donde realmente se mide comprensión premisa–hipótesis. |
| `snli_prueba.groupby(agrupador, observed=True)[MODELOS_SNLI].mean()` | Como cada columna modelo es booleana (`True/False`), su media es exactamente la `accuracy` del subgrupo. |

> Para el código de `predecir_clases` (Celda 45 / #28), `ConfusionMatrixDisplay` (Celda 46 / #29) y la gráfica comparativa final (Celda 52 / #33), consulta [[practica6/GUIA_CODIGO|la guía línea por línea]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **¿Qué pasa si calculamos BLEU solo con 1 referencia (`[referencias_prueba[0]]`) en vez de las 24 columnas?** El BLEU bajaría artificialmente para los 3 modelos porque traducciones perfectamente válidas en español (p. ej. *"puedes usar ese teléfono."* frente a *"puedes ocupar ese teléfono."*) serían penalizadas si no coinciden con la primera referencia.
- **¿Qué pasa si en `mapa_atencion` (Celda 26) cambiamos `modelo.decodificador[-1]` por `modelo.decodificador[0]` o `modelo.decodificador[1]`?** Verías mapas de atención cruzada diferentes (a menudo más nítidos o enfocados en alineación léxica directa en capas intermedias), confirmando por qué la última capa del Transformer se ve más difusa que la de Bahdanau.
- **¿Qué pasa si probamos otra frase inglesa en `frase_ejemplo` (Celda 26)?** Basta cambiar el string `frase_ejemplo` (en minúsculas, como `normalizar`) y reejecutar la Celda 26: traduce y grafica el mapa de ambos modelos en menos de 1 segundo usando los modelos ya cargados.

---

## 5. Banco rápido de preguntas trampa y ejecución en vivo

### 10 preguntas trampa frecuentes (con respuesta directa)
1. **El formulario dice "Implementación del modelo (Tensorflow)" — ¿por qué entregaste todo en PyTorch?**
   Colab cortó por límites de GPU tras ~2 h y en CPU los 6 modelos tardaron 5 h 15 min; duplicarlo en Keras superaba las 10 h. Además PyTorch + Hugging Face unificó Bahdanau, Transformer Pre-LN, decodificación voraz y BERT mini, y la comparación empírica TensorFlow/Keras vs. PyTorch se apoya en la Práctica 5 y en la diferencia real de inicialización de embeddings documentada en el informe §5.
2. **¿Por qué el Seq2Seq sin atención se desploma de BLEU `29.6` a `7.1` en frases de 15+ palabras?**
   Por el **cuello de botella**: el codificador GRU comprime toda la frase de entrada en un único vector `ultimo_estado` de 256 números. Con atención Bahdanau, el decoder consulta en cada paso todos los estados del encoder y el BLEU en 15+ palabras salta de `7.1` a `22.4` con solo `+3.8 %` de parámetros.
3. **Si la atención de tu `Seq2SeqTorch` usa la salida del decoder, ¿por qué dices que es Bahdanau?**
   La función de puntaje es **aditiva de Bahdanau** ($v^\top\tanh(W_q s_i + W_k h_j)$), no producto punto (Luong). Se colocó usando la salida de la GRU del decoder (ubicación estilo Luong) para ejecutar la GRU una sola vez por lote de forma vectorizada en vez de paso a paso en Python.
4. **¿Qué hace exactamente el `~` en `key_padding_mask=~mascara` y qué pasa si lo quitas?**
   En PyTorch `nn.MultiheadAttention`, `True` significa *"ignorar esta posición"*, mientras nuestra `mascara` (`tokens != 0`) tiene `True` en los tokens reales. Quitar `~` invierte la máscara: el modelo ignoraría las palabras reales y atendería solo al padding (o daría `NaN`).
5. **¿Por qué tuviste que reinicializar `nn.Embedding` con `std=dimension ** -0.5`?**
   Porque al multiplicar por $\sqrt{d}=16$ (como en Vaswani et al.), la inicialización por defecto de PyTorch ($\sigma=1$) llevaba los embeddings a $\pm 16$, ahogando la codificación posicional ($\pm 1$). Con $\sigma = d^{-1/2}$, `embedding * √d` queda en $\pm 1$ y el Transformer recupera la noción de orden (`val_loss` bajó de `2.26` a `1.67`).
6. **¿Qué diferencia hay entre *teacher forcing* y decodificación voraz, y por qué el Transformer repite palabras?**
   En *teacher forcing* (entrenamiento) el decoder recibe la palabra correcta anterior y predice en paralelo (protegido por la máscara causal). En decodificación voraz (inferencia) genera paso a paso eligiendo siempre el `argmax`: un error temprano se realimenta y puede caer en ciclos (*"el reporte para el reporte para..."*), mitigables con *beam search* o penalización de repeticiones.
7. **¿Por qué BPE en Tatoeba y WordPiece en SNLI en lugar de vocabulario por palabras?**
   En español hay el doble de palabras distintas que en inglés (`26 k` vs. `13 k`) por la conjugación verbal; un vocabulario por palabras llenaría todo de `[UNK]`. Subword (BPE `8 000` / WordPiece `10 000`) descompone palabras raras en morfemas frecuentes (`▁hablar + ía + mos`, `snow + ##dr + ##ift`) con vocabulario fijo. BPE une el par más frecuente; WordPiece el que más maximiza la verosimilitud del corpus (y es el algoritmo nativo de BERT).
8. **¿Por qué `65.7 %` de la BiLSTM en SNLI es en realidad un resultado pobre?**
   Porque la línea base "solo hipótesis" (sin leer la premisa) ya saca **`62.6 %`** explotando artefactos de anotación (*sleeping, no, cat*). En los `3 679` pares donde ese atajo falla, la BiLSTM cae a **`34.1 %`** (exactamente el azar de 3 clases), demostrando que casi no razona sobre la premisa.
9. **BERT mini tiene las mismas 4 capas, `d=256` y 4 cabezas que tu Transformer desde cero — ¿por qué gana `+10.5` puntos en solo 2 épocas y por qué tiene `11.2 M` vs. `4.7 M` parámetros?**
   Gana `+10.5` puntos (`70.6 % → 81.1 %`) por el **preentrenamiento** (MLM sobre libros y Wikipedia), que ya codifica relaciones semánticas y conocimiento del mundo. Los `11.2 M` parámetros (vs. `4.7 M`) se deben casi por completo a su vocabulario WordPiece de `30 522` piezas (`30 522 × 256 ≈ 7.8 M` en embeddings) frente a las `10 000` del modelo desde cero.
10. **¿Por qué entrenaste BERT con `AdamW`, `lr=1e-4` y *warmup* lineal del 10 %, y no con `lr=1e-3` durante 10 épocas?**
    La cabeza clasificadora `256 → 3` arranca aleatoria; con `lr` alto sin *warmup* los primeros gradientes destruirían los pesos preentrenados (**olvido catastrófico**). Con `AdamW`, *warmup* del 10 % y 2 épocas se adapta suavemente sin sobreajustar.

### Tip de ejecución en vivo (cargar `.pt` y probar en segundos sin reentrenar 5 horas)
Los 6 modelos ya están guardados en `salidas/modelo_*_PyTorch.pt` junto a sus historiales `historial_*.csv` y tokenizadores `*.json`:
1. **Si ejecutas el notebook completo en local con `salidas/` presente:** `ya_entrenado(...)` devuelve `True` en las **Celdas 20, 41 y 43**, así que **ningún modelo se reentrena**: se cargan los `.pt` en segundos (solo tarda ~4–5 min si reejecutas la Celda 23 traduciendo las `10 286` frases de prueba).
2. **Para probar una traducción o inferencia nueva en vivo en < 2 segundos** (tras haber corrido Celdas 3, 5, 6, 14, 18 y cargado los modelos, o directamente en una celda nueva al final):

```python
# --- Probar traducción en vivo con los 3 modelos ya guardados en salidas/ ---
frase = normalizar("I don't think he will come tomorrow.")
fuente = np.array([tokenizador_en.encode(frase).ids], dtype="int64")
for nombre in MODELOS_TRADUCCION:
    m = crear_modelo_traduccion(nombre)
    cargar_entrenado(m, "tatoeba", nombre, "PyTorch")
    print(f"{nombre:20s} ->", traducir_voraz(m, fuente)[0])

# --- Probar inferencia textual SNLI en vivo con BERT mini guardado ---
bert = BertClasificador()
cargar_entrenado(bert, "snli", "BERT preentrenado", "PyTorch")
premisa = "A dog is running through the snow."
hipotesis = "An animal is sleeping on a sofa."
enc = tokenizador_bert([premisa], [hipotesis], padding="max_length", truncation=True, max_length=LARGO_SNLI, return_tensors="np")
pred = predecir_clases(bert, [enc["input_ids"], enc["token_type_ids"], enc["attention_mask"]])[0]
print("SNLI BERT ->", NOMBRES_CLASES_SNLI[pred])
```
