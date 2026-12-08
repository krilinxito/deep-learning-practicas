---
titulo: Guía de defensa y revisión — Práctica 7
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica7
conceptos: [explicabilidad, grad-cam, gradientes-integrados, attention-rollout, lime, shap, tf-idf, arbol-de-decision, random-forest, xgboost, sesgo-y-equidad, roc-auc, batch-normalization, aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, train-test-split, conjunto-de-validacion, fuga-de-informacion, fit-y-transform, sobreajuste, pesos-de-clase, metricas-de-clasificacion, matriz-de-confusion, correlacion-de-pearson, histograma-y-boxplot, valores-faltantes, one-hot-encoding, estandarizacion-z-score, imagenes-como-datos, pipeline, series-de-tiempo, tokenizacion, padding-de-secuencias, tokenizacion-subword, column-transformer, red-neuronal, mlp, funciones-de-activacion, descenso-del-gradiente, optimizador-adam, funcion-de-perdida, epocas-y-lotes, curvas-de-aprendizaje, regularizacion-l2, dropout, early-stopping, cnn, convolucion, kernel-filtro, mapa-de-caracteristicas, max-pooling, padding-y-stride, aumento-de-datos, transfer-learning, red-neuronal-recurrente, lstm, gradiente-desvaneciente, embeddings, rnn-bidireccional, mecanismo-de-atencion, auto-atencion, transformer, mascaras-de-atencion, layer-norm-y-residuales, fine-tuning, pytorch, orden-de-ejes-nchw-nhwc]
---

# Guía de defensa y revisión — Práctica 7: Explicabilidad de la IA (XAI) en 4 dominios

> **Referencias de esta práctica:**
> - [[practica7/GUIA_DUMMIES|Guía conceptual completa]] (teoría en cristiano, narrativa y tablas de resultados)
> - [[practica7/GUIA_CODIGO|Guía línea por línea completa]] (las 48 celdas de código explicadas línea a línea)
> - Notebook ejecutable: `practica7_explicabilidad.ipynb` (96 celdas totales: 48 Markdown + 48 de código)
> - Informe entregado: `informe/informe_practica7.pdf` (3 páginas, compilado desde `informe/informe_practica7.tex`)

---

## Ficha rápida para el formulario y mapa de navegación

### Qué llenar en el formulario impreso (4 campos de datasets)

| Campo del formulario impreso | Qué anotar exactamente | Detalle clave (tamaño y tarea) |
|---|---|---|
| `DATASET VISIÓN POR COMPUTADORA:` | **CIFAR-10** | 60 000 fotos RGB `32×32×3` (`50k` train + `10k` test), 10 clases balanceadas |
| `DATASET SERIES TEMPORALES:` | **ECG5000** (PhysioNet BIDMC CHF) | 5 000 latidos × 140 instantes, 5 clases con desbalance severo (0.5 % `UB`) |
| `DATASET TEXTO:` | **PubMed 20k RCT** | 240 387 frases (20 000 resúmenes clínicos: `180 040` / `30 212` / `30 135`), 5 secciones |
| `DATASET SECUENCIA:` | **Adult Census Income** *(datos tabulares)* | 48 842 registros demográficos (`32 561` train + `16 281` test), clasificación binaria `>50K` |

> [!WARNING] Nota sobre `DATASET SECUENCIA:` en el formulario impreso
> En el formulario impreso —y en la tabla de datasets de `PRACTICA7.docx`— la 4.ª categoría aparece titulada por errata como **"Secuencia"**, pero dentro de esa misma tabla el enunciado lista exactamente cuatro datasets tabulares (*Titanic*, **Adult Census Income**, *Lending Club* y *Heart Disease*), y tanto el **Objetivo** como la **Fase 3** del enunciado se refieren explícitamente a **datos tabulares** (*Árboles de decisión / Random Forest / XGBoost*).
> - **Qué escribir en esa línea:** `Adult Census Income (datos tabulares)`.
> - **Si pregunta el profesor:** *"El 4.º bloque del enunciado tiene el título 'Secuencia' en la tabla pero corresponde a datos tabulares, y elegimos Adult Census Income —el segundo listado en esa misma tabla— porque permite evaluar árboles/XGBoost, SHAP/LIME y sesgo por sexo/raza."*

> [!NOTE] Nota de alineación sobre frameworks (`Pytorch y Tensorflow` en el criterio 3)
> El formulario conserva el rótulo genérico `(Pytorch y Tensorflow)`, mientras que en P7 entrenamos **11 modelos** combinando **[[pytorch|PyTorch]]** (MLP, CNN, BiLSTM + atención y BERT mini vía Hugging Face) con **scikit-learn y [[xgboost|XGBoost]]** (modelos interpretables, líneas base y tabulares), más **SHAP** y **LIME**.
> - **Justificación sólida (también en Informe §2 *Comparación de frameworks*):** (1) La comparativa directa Keras/TensorFlow vs. PyTorch ya se cubrió extensivamente en las Prácticas 3–5; (2) el foco de P7 es **[[explicabilidad|Explicabilidad (XAI)]]** en 4 dominios (56.69 min en CPU para 11 modelos): PyTorch permite escribir Grad-CAM (`autograd.grad` sobre mapas intermedios) y Gradientes Integrados en pocas líneas, incrustar la capa de atención dentro de `BiLSTMAtencion` y exponer las 16 cabezas `eager` de BERT mini; mientras scikit-learn/XGBoost entrenan en `<1.2 s` con `ColumnTransformer` sin fuga y soporte exacto de `shap.TreeExplainer`.

### Tabla resumen de la rúbrica oficial (Práctica 7)

| # | Criterio de la rúbrica | Peso | Celdas del notebook | Sección del informe (`informe_practica7.pdf`) |
|---|---|---|---|---|
| **1** | Selección y descripción del dataset | **20 %** | A: Celda 7 (#3) · B: Celdas 28–29 (#13–#14) · C: Celda 49 (#24) · D: Celda 70 (#35) | **§1** (*Planteamiento y datasets*, Tabla 1) |
| **2** | Fase de análisis y preprocesamiento | **20 %** | Común: Celdas 3, 5 (#1–#2) · A: Celdas 9, 12 (#4–#5) · B: Celda 32 (#15) · C: Celdas 50, 52, 55 (#25–#27) · D: Celdas 71, 74 (#36–#37) | **§1** (riesgos previos) y **§2** (*Preprocesamiento…*) |
| **3** | Implementación del modelo *(PyTorch + scikit-learn/XGBoost + módulos XAI)* | **40 %** | Común: Celda 5 (#2) · A: Celdas 14, 16, 19, 21, 23, 25 (#6–#7, #9–#12) · B: Celdas 34, 36, 39, 40, 42, 44, 46 (#16–#17, #19–#23) · C: Celdas 57, 58, 60, 63, 65, 67 (#28–#30, #32–#34) · D: Celdas 76, 78, 80, 82–83, 85–86, 88, 90 (#38–#46) | **§2** (*arquitecturas y módulos de explicabilidad*, *Comparación de frameworks*) |
| **4** | Resultados y análisis | **20 %** | A: Celdas 17, 21, 23, 25 (#8, #10–#12) · B: Celdas 37, 42, 44, 46 (#18, #21–#23) · C: Celdas 52, 57, 61, 63, 67 (#26, #28, #31–#32, #34) · D: Celdas 78, 82, 85–86, 88, 90 (#39, #41, #43–#46) · E: Celdas 93, 95, 96 (#47–#48) | **§3** (*Resultados y fidelidad*, Tablas 2–3, Figs. 1–2), **§4** (*Errores, sesgos y decisiones críticas*, Figs. 3–4) y **§5** (*Conclusiones*) |

### Mapa rápido de navegación ("¿Dónde haces X?")

| Dominio | Si el profesor pregunta "¿dónde...?" | Celda (Código #) | Clases / funciones / variables clave | Archivo en `salidas/` |
|---|---|---|---|---|
| **0. Común** | Configuras semillas, dispositivo y `MODO_PRUEBA` | **Celda 3** (#1) | `SEMILLA = 42`, `MODO_PRUEBA`, `dispositivo` | Crea `datos/`, `salidas/` |
| **0. Común** | Defines métricas, bucle PyTorch con caché y `prueba_de_borrado` | **Celda 5** (#2) | `metricas`, `registrar`, `entrenar_pytorch`, `prueba_de_borrado` | `modelo_*.pt`, `historial_*.csv` |
| **A. Visión** *(CIFAR-10)* | Cargas CIFAR-10 y mides sesgo de color en bordes | **Celdas 7, 9** (#3–#4) | `CIFAR10`, `media_canal`, `desviacion_canal`, `filas_color` | — |
| **A. Visión** | Normalizas NCHW, separas val y aplicas aumento de datos | **Celda 12** (#5) | `preparar_imagenes`, `aumentar_imagenes` (`flip` + `F.pad reflect`) | — |
| **A. Visión** | Defines y entrenas `MLPCifar` y `CNNCifar` (BatchNorm + GAP) | **Celdas 14, 16, 17** (#6–#8) | `bloque_convolucional`, `CNNCifar.mapas_y_logits`, `MLPCifar` | `modelo_cifar_CNN.pt`, `modelo_cifar_MLP.pt`, `historial_cifar_*.csv` |
| **A. Visión** | Implementas Grad-CAM, mapa de gradientes y analizas errores | **Celdas 19, 21** (#9–#10) | `grad_cam`, `mapa_de_gradientes`, `errores` | `gradcam_aciertos.png`, `gradcam_errores.png` |
| **A. Visión** | Pruebas "tapar el centro vs. borde" y fidelidad por borrado | **Celdas 23, 25** (#11–#12) | `mascara_centro`, `mascara_borde`, `borrar_pixeles` | `cifar_tapar_centro.png` |
| **B. Series** *(ECG5000)* | Descargas ECG5000, ves las 5 clases, redivides 70/15/15 y calculas pesos | **Celdas 28, 29, 32** (#13–#15) | `X_ecg`, `y_ecg`, `CLASES_ECG`, `pesos_clase_ecg` | `ecg_clases.png` |
| **B. Series** | Defines y entrenas RegLog, Random Forest y `BiLSTMAtencion` | **Celdas 34, 36, 37** (#16–#18) | `BiLSTMAtencion.logits_y_atencion`, evaluación clínica binaria | `modelo_ecg_BiLSTM_atencion.pt`, `historial_ecg_BiLSTM_atencion.csv` |
| **B. Series** | Calculas Gradientes Integrados (+ completitud), Oclusión y Atención | **Celdas 39, 40, 42** (#19–#21) | `gradientes_integrados`, `oclusion`, `atencion_lstm`, `corrcoef` | `ecg_explicaciones.png`, `ecg_importancia_global.png` |
| **B. Series** | Auditas los 3 falsos normales y mides fidelidad por borrado | **Celdas 44, 46** (#22–#23) | `falsos_normales`, `borrar_instantes` | — |
| **C. Texto** *(PubMed RCT)* | Cargas PubMed 20k RCT, exploras y entrenas línea base "solo posición" | **Celdas 49, 50, 52** (#24–#26) | `leer_pubmed`, `arbol_posicion` (`69.41 %` sin texto) | — |
| **C. Texto** | Vectorizas TF-IDF (uni+bigramas) y tokenizas WordPiece (`LARGO_BERT=64`) | **Celda 55** (#27) | `TfidfVectorizer`, `AutoTokenizer`, `codificar_textos` | — |
| **C. Texto** | Entrenas TF-IDF+RegLog y BERT mini (`eager` + warmup + recorte lote) | **Celdas 57, 58, 60, 61** (#28–#31) | `regresion_pubmed`, `modelo_bert`, `recortar_lote`, `entrenar_bert` | `modelo_pubmed_BERT_mini.pt`, `historial_pubmed_BERT_mini.csv`, `pubmed_confusion.png` |
| **C. Texto** | Comparas Atención `[CLS]`, *Attention Rollout*, 16 cabezas, LIME y fidelidad | **Celdas 63, 65, 67** (#32–#34) | `palabras_de_bert`, `atencion_por_palabra`, `lime_por_palabra` | `pubmed_explicaciones.png` |
| **D. Tabular** *(Adult)* | Cargas Adult, auditas `?`, redundancia `educacion` y sesgo sexo/raza | **Celdas 70, 71** (#35–#36) | `adult_train`, `adult_prueba`, tabla cruzada `relacion × sexo` | — |
| **D. Tabular** | Preprocesas sin fuga (`ColumnTransformer`, 91 cols) y mapeas atributo original | **Celda 74** (#37) | `preparar_adult`, `transformador_arboles`, `columna_original` | — |
| **D. Tabular** | Defines y entrenas RegLog, Árbol prof. 4, Random Forest y XGBoost | **Celdas 76, 78, 80** (#38–#40) | `modelos_adult`, `plot_tree`, `permutation_importance` | — |
| **D. Tabular** | Calculas TreeSHAP (+ aditividad), *beeswarm*, cascada, contrafactual y LIME | **Celdas 82, 83, 85, 86** (#41–#44) | `explicador_shap`, `shap_por_atributo`, `persona_cambiada`, `LimeTabularExplainer` | `shap_beeswarm.png`, `shap_cascada.png` |
| **D. Tabular** | Auditas equidad por sexo, XGBoost "ciego" (proxies) y fidelidad SHAP vs LIME | **Celdas 88, 90** (#45–#46) | `metricas_por_grupo`, `modelo_ciego`, `comparacion_sexo`, `borrar_atributos` | `adult_sesgo_sexo.png` |
| **E. Consolidado** | Tablas y gráficas finales de los 11 modelos y fidelidad en los 4 dominios | **Celdas 93, 95** (#47–#48) | `tabla_resultados`, `tabla_fidelidad`, `veces_mejor_que_azar` | `resultados_prueba.csv`, `fidelidad_explicaciones.csv`, `comparacion_modelos.png`, `fidelidad_explicaciones.png` |

---

## 1. Selección y descripción del dataset (20 %)

### Qué responder y por qué

El principio rector de la Práctica 7 es **un dataset representativo y con riesgo real de atajos o sesgos por cada uno de los 4 dominios del enunciado** ([[aprendizaje-supervisado]], [[clasificacion]]):

#### A. Visión por computadora — CIFAR-10
- **Qué es:** 50 000 fotos de entrenamiento + 10 000 de prueba en color `32×32×3` (`uint8`, `0–255`, [[imagenes-como-datos]]), **10 clases perfectamente balanceadas** (`5 000` train y `1 000` test por clase: `avión`, `auto`, `pájaro`, `gato`, `ciervo`, `perro`, `rana`, `caballo`, `barco`, `camión`).
- **Por qué se eligió:** es el estándar manejable en CPU donde el **contexto/fondo** (cielo azul, agua, pasto) correlaciona con la clase, creando el laboratorio perfecto para comprobar con [[grad-cam|Grad-CAM]] si la CNN mira el objeto o el fondo.

#### B. Series temporales médicas — ECG5000 (PhysioNet BIDMC CHF)
- **Qué es:** 5 000 latidos cardíacos individuales de un paciente con insuficiencia cardíaca congestiva (`chf07`, PhysioNet/UCR), cada uno de **140 instantes** ([[series-de-tiempo]]), `0` valores faltantes y ya estandarizados por latido (media `0.0`, desviación `0.996` → el `0` equivale a la **línea plana** del ECG).
- **Por qué se eligió (caso crítico médico):** presenta **[[desbalance-de-clases]] severo** en 5 clases: `Normal` (`2 919`, 58.4 %), `R-on-T` (`1 767`, 35.3 %), `SP` (`194`, 3.9 %), `PVC` (`96`, 1.9 %) y `UB` (`24`, **0.5 %**). Aquí un **falso normal** (dar por sano un latido arrítmico) es un error crítico de seguridad clínica.

#### C. Texto biomédico — PubMed 20k RCT
- **Qué es:** resúmenes reales de ensayos clínicos aleatorizados divididos por frase con su sección estructural: `METHODS` (33.0 %), `RESULTS` (32.2 %), `CONCLUSIONS` (15.1 %), `BACKGROUND` (12.1 %) y `OBJECTIVE` (7.7 %).
- **División oficial por resumen (sin [[fuga-de-informacion]]):** `180 040` frases de train (`15 000` resúmenes, media `12.0` frases/resumen), `30 212` de validación (`dev`, `2 500` resúmenes) y `30 135` de prueba (`test`, `2 500` resúmenes). Largo medio: 21.8 a 30.5 palabras por frase (máximo 296).
- **Por qué se eligió:** texto técnico biomédico con jerga verificable (`p = @`, `ci`, `randomly`, `to compare`) y un riesgo claro de **atajo estructural** por posición de frase.

#### D. Datos tabulares y equidad *(campo `DATASET SECUENCIA:`)* — Adult Census Income
- **Qué es:** censo de EE. UU. de 1994 (`32 561` filas train + `16 281` prueba, 14 atributos + etiqueta binaria `>50K` vs `<=50K`). Clase positiva `>50K`: **24.1 %** en train y **23.6 %** en prueba.
- **Por qué se eligió (caso crítico socioeconómico/financiero):** contiene **sesgos históricos reales** por sexo y raza y variables fuertemente correlacionadas (*proxies* como `relacion = Husband/Wife`), lo que permite auditar [[sesgo-y-equidad]], contrafactuales y la falacia de borrar columnas protegidas.

### Dónde mostrarlo
- **Notebook:** **Celda 7** (#3, CIFAR-10), **Celdas 28–29** (#13–#14, ECG5000 + `salidas/ecg_clases.png`), **Celda 49** (#24, PubMed 20k RCT) y **Celda 70** (#35, Adult Census Income).
- **Informe:** **Sección 1 (*Planteamiento y datasets*)**, Tabla 1.

### Código clave y líneas que te pueden señalar al azar

**Bloque — Carga de los 4 datasets (extracto de Celdas 7, 28, 49 y 70):**
```python
# A. CIFAR-10 (Celda 7 / Código #3)
cifar_train = torchvision.datasets.CIFAR10(root=DIR_DATOS, train=True, download=True)
cifar_prueba = torchvision.datasets.CIFAR10(root=DIR_DATOS, train=False, download=True)

# B. ECG5000 (Celda 28 / Código #13) — junta los 500 + 4 500 del ZIP oficial
with zipfile.ZipFile(ruta_ecg) as archivo:
    datos_ecg = np.vstack([np.loadtxt(archivo.open("ECG5000_TRAIN.txt")),
                           np.loadtxt(archivo.open("ECG5000_TEST.txt"))])
y_ecg = datos_ecg[:, 0].astype(int) - 1       # etiquetas originales 1..5 -> 0..4
X_ecg = datos_ecg[:, 1:].astype("float32")    # (5000, 140)

# C. PubMed 20k RCT (Celda 49 / Código #24) — conserva id_resumen y posicion_relativa
def leer_pubmed(ruta): ...  # parsea ###id_resumen y líneas "ETIQUETA\ttexto"

# D. Adult Census Income (Celda 70 / Código #35) — lee "?" como NaN y limpia punto final en test
adult_train = pd.read_csv(archivo.open("adult.data"), names=COLUMNAS_ADULT,
                          skipinitialspace=True, na_values="?")
adult_prueba["ingreso"] = adult_prueba["ingreso"].str.rstrip(".")
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `y_ecg = datos_ecg[:, 0].astype(int) - 1` | UCR numera clases `1..5`; PyTorch (`CrossEntropyLoss`) exige enteros `0..4`. Sin `- 1` lanza `IndexError`. |
| `np.vstack([TRAIN, TEST])` en ECG5000 | El split oficial UCR solo da 500 latidos a train (apenas 2 `UB`); unirlos permite re-dividir estratificado 70/15/15 en Celda 32. |
| `na_values="?"` y `skipinitialspace=True` en Adult | En el CSV del censo los campos tienen espacios tras la coma (`" Female"`) y los faltantes vienen como `"?"`. Sin ambos, `"Female"` y `" Female"` no coinciden y `"?"` pasaría como categoría normal. |
| `.str.rstrip(".")` en `adult_prueba["ingreso"]` | En `adult.test` la etiqueta trae un punto final (`">50K."`); sin quitarlo todos los positivos del test se convertirían en `0`. |

> Para el parseo completo de `leer_pubmed` y las URLs de descarga automática, consulta [[practica7/GUIA_CODIGO|la guía línea por línea (Celdas #3, #13, #24, #35)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **¿Qué pasa si quitas `.str.rstrip(".")` en Adult (Celda 70)?** `(adult_prueba["ingreso"] == ">50K")` daría `0 %` positivos en prueba y la evaluación colapsaría.
- **¿Qué pasa si no juntas `ECG5000_TRAIN.txt` y `TEST.txt` (Celda 28)?** Entrenarías con solo 500 latidos (2 ejemplos de `UB`), haciendo casi imposible aprender las arritmias minoritarias.
- **¿Qué pasa si divides PubMed por frase al azar en vez de respetar los archivos oficiales (Celda 49)?** Habría **[[fuga-de-informacion]]**: frases del mismo ensayo clínico aparecerían en train y test, inflando artificialmente el accuracy.

---

## 2. Fase de análisis y preprocesamiento (20 %)

### Qué responder y por qué

Cada dominio parte de una **auditoría exploratoria que anticipa un riesgo real** y define un **valor neutro con sentido físico/estadístico** para las pruebas posteriores de borrado e interpretabilidad:

#### A. Visión (CIFAR-10) — Celdas 9 y 12 (#4–#5)
- **Hallazgo exploratorio (sesgo de fondo en bordes):** antes de entrenar medimos el color RGB del marco de 4 píxeles por clase:
  - `barco` (`B - R = +0.091`) y `avión` (`+0.076`) tienen bordes fuertemente **azulados** (mar/cielo).
  - `rana` (`B - R = -0.103`, `G - B = +0.085`), `ciervo` (`G - B = +0.090`), `pájaro` (`+0.071`) y `caballo` (`+0.067`) tienen bordes **verdosos/terrosos**.
  - Estadísticas globales de train: media RGB `[0.491, 0.482, 0.447]`, desviación `[0.247, 0.243, 0.262]`.
- **Preprocesamiento:**
  1. Split estratificado `90/10` del train → **`45 000` train / `5 000` val**; las `10 000` oficiales quedan intactas como prueba.
  2. Escala `/ 255` + **[[estandarizacion-z-score]]** por canal usando media y desviación de train (`0` en el tensor normalizado = **gris medio** del dataset, neutro perfecto para tapar píxeles).
  3. Transposición `(N, 32, 32, 3) → (N, 3, 32, 32)` ([[orden-de-ejes-nchw-nhwc]] exigido por PyTorch).
  4. **[[aumento-de-datos]]** *solo en entrenamiento y solo para la CNN*: volteo horizontal (`p = 0.5`) + recorte aleatorio `32×32` tras `F.pad(..., (4,4,4,4), mode="reflect")`. Se guarda copia `uint8` original para superponer Grad-CAM.

#### B. Series temporales (ECG5000) — Celdas 29 y 32 (#14–#15)
- **Hallazgo exploratorio:** los 5 tipos de latido tienen perfiles morfológicos muy distintos en el complejo QRS y la onda terminal (`salidas/ecg_clases.png`), ya están alineados en fase y normalizados (`media 0.0`, `std 0.996` → `0` es la **línea plana**).
- **Preprocesamiento:**
  1. Re-división estratificada **70 / 15 / 15 %** (`3 500` train / `750` val / `750` prueba) asegurando las 5 clases en los tres splits (`UB`: `17 / 4 / 3`; `PVC`: `67 / 14 / 15`; `SP`: `136 / 29 / 29`).
  2. **[[pesos-de-clase]] inversos a la frecuencia** en train (`N / (5 * conteo)`): `Normal: 0.34`, `R-on-T: 0.57`, `SP: 5.15`, `PVC: 10.45`, `UB: 41.18`, para que `CrossEntropyLoss` no ignore arritmias raras.

#### C. Texto biomédico (PubMed 20k RCT) — Celdas 50, 52 y 55 (#25–#27)
- **Hallazgo exploratorio (atajo de posición):** un árbol de decisión (`max_depth=8`) que **no lee una sola palabra** y solo recibe `(linea, total_lineas, posicion_relativa)` saca **`69.41 %` accuracy** (`F1 macro 0.6258`) en test. Ese es el **piso honesto** que cualquier modelo de texto debe superar claramente.
- **Preprocesamiento dual:**
  1. **[[tf-idf|TF-IDF]]** (para línea base lineal): uni + bigramas (`ngram_range=(1, 2)`), `min_df=3`, `sublinear_tf=True`, `max_features=200000` → vocabulario de **`190 137` términos**, ajustado solo en `train`.
  2. **[[tokenizacion-subword|WordPiece]]** (para BERT mini): longitud máxima **`LARGO_BERT = 64`** piezas (`[CLS] ... [SEP]`) con [[padding-de-secuencias]] y [[mascaras-de-atencion]] (media `35.4`, p95 `73`, máx `294` → solo trunca el **`7.85 %`**). En CPU se muestrea **`60 000`** frases de train y **`5 000`** de val (evaluando siempre en las **`30 135`** de prueba completas).

#### D. Datos tabulares y equidad (Adult Census Income) — Celdas 71 y 74 (#36–#37)
- **Hallazgos exploratorios (calidad + sesgo + proxy):**
  - Faltantes (`?`) en train: `clase_trabajo` (`1 836`), `ocupacion` (`1 843`), `pais` (`583`).
  - Redundancia 100 %: cada nivel de `educacion` mapea exactamente a **1** único valor de `anios_educacion`.
  - **Desigualdad histórica en etiquetas:** `>50K` en **30.6 %** de hombres (`21 790`) vs. **10.9 %** de mujeres (`10 771`); por raza, `Asian-Pac-Islander` (`26.6 %`) y `White` (`25.6 %`) duplican a `Black` (`12.4 %`) y `Amer-Indian-Eskimo` (`11.6 %`).
  - **Proxy casi determinista `relacion × sexo`:** **`13 192` de `13 193`** `Husband` son hombres; **`1 566` de `1 568`** `Wife` son mujeres.
- **Preprocesamiento sin fuga:**
  1. Se descartan `fnlwgt` (peso muestral del censo, no rasgo individual) y `educacion` (redundante).
  2. [[valores-faltantes]] → categoría explícita `"Desconocido"` (la ausencia de ocupación tiene señal informativa).
  3. Split estratificado `85/15` del train oficial → **`27 676` train / `4 885` val** + **`16 281` prueba** oficial.
  4. **[[column-transformer|ColumnTransformer]]** ajustado **solo en train**: 5 numéricas passthrough + 7 categóricas en [[one-hot-encoding]] (`handle_unknown="ignore"`) → **`91` columnas** (`StandardScaler` se aplica **únicamente** dentro del `Pipeline` de Regresión Logística). Además se construye `columna_original` para reagrupar SHAP/LIME de las 91 columnas *one-hot* en los 12 atributos legibles.

### Dónde mostrarlo
- **Notebook:** Celdas **9, 12** (#4–#5, CIFAR), **32** (#15, ECG), **50, 52, 55** (#25–#27, PubMed), **71, 74** (#36–#37, Adult).
- **Informe:** **§1** (párrafo de hallazgos exploratorios) y **§2** (4 ítems de preprocesamiento).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — Estandarización NCHW y aumento de datos en CIFAR-10 (Celda 12 / Código #5):**
```python
def preparar_imagenes(imagenes):
    x = imagenes.astype("float32") / 255
    x = (x - media_canal.astype("float32")) / desviacion_canal.astype("float32")
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))         # NHWC -> NCHW

def aumentar_imagenes(lote):
    lote = lote.clone()
    voltear = torch.rand(len(lote)) < 0.5
    lote[voltear] = lote[voltear].flip(3)
    con_relleno = F.pad(lote, (4, 4, 4, 4), mode="reflect")
    desplazamientos = torch.randint(0, 9, (len(lote), 2))
    salida = torch.empty_like(lote)
    for i in range(len(lote)):
        fila, columna = desplazamientos[i, 0], desplazamientos[i, 1]
        salida[i] = con_relleno[i, :, fila:fila + 32, columna:columna + 32]
    return salida
```

**Bloque B — Pesos de clase en ECG5000 (Celda 32 / Código #15) y `ColumnTransformer` + mapa de columnas en Adult (Celda 74 / Código #37):**
```python
# Celda 32 (ECG5000): pesos inversamente proporcionales a la frecuencia de train
conteo_train = np.bincount(y_train_ecg, minlength=5)
pesos_clase_ecg = len(y_train_ecg) / (5 * conteo_train)

# Celda 74 (Adult): preprocesamiento sin fuga + mapeo de 91 columnas one-hot a 12 atributos
transformador_arboles = ColumnTransformer([("numericas", "passthrough", NUMERICAS_ADULT),
                                           ("categoricas", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                            CATEGORICAS_ADULT)], verbose_feature_names_out=False)
transformador_arboles.fit(atributos_train_adult)
nombres_columnas = list(transformador_arboles.get_feature_names_out())
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `x.transpose(0, 3, 1, 2)` | Cambia `(N, H, W, C)` a `(N, C, H, W)` que exige `nn.Conv2d`; `np.ascontiguousarray` evita copias lentas o errores de stride en PyTorch. |
| `lote[voltear].flip(3)` + `mode="reflect"` | Voltea en el eje ancho (`dim=3`) y rellena espejando el borde en vez de meter marcos negros artificiales. |
| `len(y_train_ecg) / (5 * conteo_train)` | Fórmula estándar de pesos balanceados: su media ponderada es `1` y da peso `41.18` a `UB` frente a `0.34` a `Normal`. |
| `transformador_arboles.fit(atributos_train_adult)` | Se ajusta **solo en train** ([[fit-y-transform]]) para evitar [[fuga-de-informacion]]; `handle_unknown="ignore"` evita fallar si test trae una categoría rara no vista. |
| `sublinear_tf=True` en `TfidfVectorizer` (Celda 55) | Reemplaza la frecuencia bruta `tf` por `1 + log(tf)` para que repetir una palabra 10 veces no domine la frase. |

> Para los detalles del split estratificado de ECG, el árbol "solo posición" de PubMed y el bucle completo de `columna_original`, ver [[practica7/GUIA_CODIGO|la guía línea por línea (Celdas #4–#5, #15, #26–#27, #36–#37)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **¿Qué pasa si aplicas `aumentar_imagenes` también a validación o prueba?** Las métricas de validación serían ruidosas y peores que la realidad porque evaluarías recortes aleatorios distintos en cada época.
- **¿Qué pasa si haces `fit_transform` del `ColumnTransformer` sobre train + prueba juntos?** Cometes [[fuga-de-informacion]]: el codificador conoce de antemano categorías exclusivas de prueba (y en `StandardScaler` contaminaría media/desviación).
- **¿Qué pasa si subes `LARGO_BERT` de `64` a `128` en Celda 55?** Reducirías el truncamiento de `7.85 %` a `<1 %`, pero la atención cuadrática ($O(T^2)$) haría el entrenamiento en CPU bastante más lento (aunque `recortar_lote` mitiga parte del coste).
- **¿Qué pasa si dejas `educacion` además de `anios_educacion` en Adult?** No rompe los árboles, pero divide la importancia SHAP entre dos columnas redundantes y genera multicolinealidad perfecta en la regresión logística.

---

## 3. Implementación del modelo y técnicas de explicabilidad (40 %)

### Qué responder y por qué

En total se implementan **11 modelos** (líneas base interpretables vs. modelos de caja negra) más un **motor común de evaluación y fidelidad** (`Celda 5`):
- **Motor común (Celda 5 / Código #2):**
  - `metricas(y_real, probabilidades)`: calcula **accuracy**, **F1 macro** y **[[roc-auc|ROC-AUC]]** (binario si `C==2`, multiclase `ovr`/`macro` si `C>2`).
  - `entrenar_pytorch(...)`: Adam + `CrossEntropyLoss(weight=...)` + [[early-stopping]] por `val_loss` + `copy.deepcopy` de mejores pesos + recorte de gradiente opcional + **caché automático** en `salidas/modelo_*.pt` y `salidas/historial_*.csv`.
  - `prueba_de_borrado(...)`: mide la **fidelidad** común en los 4 dominios comparando la caída de probabilidad al borrar el top-k señalado por el explicador frente a borrar la misma cantidad **al azar** (3 repeticiones).

#### A. Visión (CIFAR-10) — Celdas 14, 16, 19, 21, 23, 25
- **`MLPCifar` (línea base, `1 707 274` parámetros):** `Flatten → Linear(3072, 512) → ReLU → Dropout(0.3) → Linear(512, 256) → ReLU → Dropout(0.3) → Linear(256, 10)`. Destruye la vecindad espacial 2D.
- **`CNNCifar` (principal, `289 194` parámetros — casi `6×` menos que el MLP):** 3 bloques dobles `Conv2d(3×3, padding=1) + BatchNorm2d + ReLU` (`32 → 64 → 128` canales) con `max_pool2d(2)` (`32×32 → 16×16 → 8×8`), seguidos de **Global Average Pooling** (`mapas.mean(dim=(2, 3))`) + `Dropout(0.3)` + `Linear(128, 10)`.
  - **Clave XAI de diseño:** `mapas_y_logits` devuelve los 128 [[mapa-de-caracteristicas|mapas]] de `8×8` antes del GAP. Con GAP + una capa lineal, **[[grad-cam|Grad-CAM]] coincide matemáticamente con CAM**.
- **Métodos XAI implementados:**
  1. **`grad_cam`** (Celda 19): usa `torch.autograd.grad(puntajes.sum(), mapas)[0]`, promedia gradientes por mapa ($\alpha_k$), hace `torch.relu((pesos * mapas).sum(dim=1))`, interpola bilinealmente `8×8 → 32×32` y normaliza `[0, 1]`. *(Nota para preguntas sobre hooks: como nosotros definimos `CNNCifar`, `mapas_y_logits` evita fugas de memoria; en modelos preentrenados de terceros como ResNet se usan `register_forward_hook` + `register_full_backward_hook` y es obligatorio llamar `.remove()` al terminar.)*
  2. **`mapa_de_gradientes`** (*saliency*, Celda 19): $|\partial y^c / \partial x|$ tomando el máximo entre los 3 canales RGB.
  3. **Tapar centro vs. borde** (Celda 23): tapa exactamente `256` píxeles a `0` (gris medio) en el centro `16×16` (`[8:24, 8:24]`) frente a un marco exterior de `256` píxeles.
  4. **Prueba de borrado** (Celda 25): en 1 000 fotos al 10 % y 20 %, añadiendo ruido `1e-6` para desempatar zonas planas de Grad-CAM.

#### B. Series temporales (ECG5000) — Celdas 34, 36, 39, 44, 46
- **Líneas base interpretables/clásicas:** `LogisticRegression(class_weight="balanced", max_iter=3000)` y `RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1)`.
- **`BiLSTMAtencion` (principal, `142 598` parámetros):** [[rnn-bidireccional|BiLSTM]] de 2 capas (`unidades=64` por dirección → `128` dims, `dropout=0.2`) + capa de [[mecanismo-de-atencion]] (`Linear(128, 64) → Tanh → Linear(64, 1)` → `softmax` temporal) que resume la serie en $\sum_{t=1}^{140} \alpha_t h_t$ → `Dropout(0.3)` → `Linear(128, 5)`. Entrena con `pesos_clase_ecg`, `paciencia=8` y `recorte_gradiente=1.0`.
- **Métodos XAI implementados:**
  1. **`gradientes_integrados`** (Celda 39): referencia = línea plana de ceros (`torch.zeros_like`), `pasos=64` (y `200` para verificar **completitud**), rodeado de `with torch.backends.cudnn.flags(enabled=False):` para que funcione en GPU en modo `eval()`.
  2. **`oclusion`** (Celda 39): ventana deslizante de `10` muestras puesta a `0` con `paso=2`, promediando la caída de probabilidad por instante.
  3. **`atencion_lstm`** (Celda 39): extrae directamente $\alpha_t$ de `logits_y_atencion`.

#### C. Texto biomédico (PubMed 20k RCT) — Celdas 57, 58, 60, 63, 65, 67
- **Línea base transparente (Celda 57):** `LogisticRegression(C=2.0, max_iter=1000)` sobre TF-IDF (`190 137` términos); sus coeficientes dan de inmediato las palabras más diagnósticas de cada sección.
- **`BERT mini` (principal, `11 171 845` parámetros, Celdas 58 y 60):** `google/bert_uncased_L-4_H-256_A-4` (4 capas × 4 cabezas = 16 cabezas), cargado con **`attn_implementation="eager"`** (indispensable para que `output_attentions=True` devuelva las matrices de atención). *Fine-tuning* de 2 épocas con `AdamW(lr=1e-4, weight_decay=0.01)`, *warmup* lineal del 10 %, `clip_grad_norm_(..., 1.0)` y `recortar_lote` (recorte dinámico de padding por lote para acelerar en CPU).
- **Métodos XAI implementados (Celdas 63, 65, 67):**
  1. **Atención `[CLS]` (última capa):** fila `0` de la capa 4 promediada en las 4 cabezas.
  2. ***[[attention-rollout|Attention Rollout]]*:** recorre las 4 capas haciendo `matriz = 0.5 * atenciones[capa].mean(dim=0) + 0.5 * identidad`, renormalizando filas y multiplicando `rollout = matriz @ rollout`, tomando al final la fila `[CLS]`.
  3. **Alineación por palabra:** `palabras_de_bert` une subpalabras `##` y `codificado.word_ids(0)` suma la atención de las piezas de cada palabra para comparar a BERT en la misma unidad que LIME.
  4. **[[lime|LIME]] de texto:** `LimeTextExplainer(..., split_expression=r"\s+", bow=False)` (`1000` muestras para visualización, `300` en las 150 frases de fidelidad).

#### D. Datos tabulares y equidad (Adult) — Celdas 76, 78, 80, 82–90
- **4 modelos (Celda 76):**
  1. `Regresión logística`: `Pipeline([StandardScaler solo en numéricas, LogisticRegression(max_iter=3000, C=1.0)])`.
  2. `Árbol de decisión`: `DecisionTreeClassifier(max_depth=4)` (intrínsecamente interpretable; se dibuja completo en Celda 80 con `plot_tree`).
  3. `Random Forest`: `RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1)`.
  4. `XGBoost`: `XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, early_stopping_rounds=50, eval_metric="logloss")` (para automáticamente en ronda `429`).
- **Métodos XAI y equidad implementados:**
  1. **[[shap|TreeSHAP]] exacto (Celda 82):** `shap.TreeExplainer(modelos_adult["XGBoost"])` sobre `3 000` personas de prueba, comprobando **aditividad** contra `predict(..., output_margin=True)` y reagrupando las 91 columnas *one-hot* en los 12 atributos originales (`shap_por_atributo`).
  2. **Contrafactual de sexo (Celda 85):** toma una mujer real de prueba que gana `>50K` pero XGBoost clasifica mal (`<0.5`), dibuja su `waterfall` y evalúa el mismo registro cambiando únicamente `sexo = "Male"` (y `Wife → Husband` si aplicara).
  3. **[[lime|LIME]] tabular (Celda 86):** `LimeTabularExplainer(..., categorical_features=indices_categoricas, discretize_continuous=True)`.
  4. **Auditoría de equidad y XGBoost "ciego" (Celda 88):** `metricas_por_grupo` calcula `tasa real`, `tasa de selección` (paridad demográfica), `TPR` (igualdad de oportunidades), `FPR`, `precisión` y `accuracy` por sexo; luego entrena `modelo_ciego` excluyendo columnas `sexo_*` y `raza_*` y compara las brechas de SHAP medio por atributo.
  5. **Fidelidad tabular (Celda 90):** reemplaza los 3 atributos top de SHAP vs. LIME por **mediana** (numéricas) / **moda** (categóricas) de train en 300 personas.

### Dónde mostrarlo
- **Notebook:** Celda **5** (#2, motor común) · A: Celdas **14, 19, 23, 25** (#6, #9, #11–#12) · B: Celdas **34, 39, 46** (#16, #19, #23) · C: Celdas **58, 60, 63, 67** (#29–#30, #32, #34) · D: Celdas **76, 82, 85, 86, 88, 90** (#38, #41, #43–#46).
- **Informe:** **§2** (*Preprocesamiento, arquitecturas y módulos de explicabilidad*).

### Código clave y líneas que te pueden señalar al azar

**Bloque A — `prueba_de_borrado` común (Celda 5 / Código #2):**
```python
def prueba_de_borrado(funcion_probabilidad, entradas, clases, importancias, borrar, fraccion, repeticiones_azar=3):
    generador = np.random.RandomState(SEMILLA)
    cantidad, elementos = importancias.shape
    a_borrar = max(1, int(round(elementos * fraccion)))
    filas = np.arange(cantidad)
    p_original = funcion_probabilidad(entradas)[filas, clases]

    orden = np.argsort(-importancias, axis=1)
    mascara = np.zeros((cantidad, elementos), dtype=bool)
    for i in range(cantidad):
        mascara[i, orden[i, :a_borrar]] = True
    p_explicacion = funcion_probabilidad(borrar(entradas, mascara))[filas, clases]

    caidas_azar = []
    for repeticion in range(repeticiones_azar):
        mascara_azar = np.zeros((cantidad, elementos), dtype=bool)
        for i in range(cantidad):
            mascara_azar[i, generador.choice(elementos, a_borrar, replace=False)] = True
        p_azar = funcion_probabilidad(borrar(entradas, mascara_azar))[filas, clases]
        caidas_azar.append((p_original - p_azar).mean())
    return {"p_original": p_original.mean(), "caida_explicacion": (p_original - p_explicacion).mean(),
            "caida_azar": float(np.mean(caidas_azar))}
```

**Bloque B — `CNNCifar` + `grad_cam` (Celdas 14 y 19 / Códigos #6 y #9):**
```python
# Celda 14: últimos mapas 8x8 + Global Average Pooling
def mapas_y_logits(self, x):
    x = F.max_pool2d(self.bloque1(x), 2)          # 32x32 -> 16x16
    x = F.max_pool2d(self.bloque2(x), 2)          # 16x16 -> 8x8
    mapas = self.bloque3(x)                       # (N, 128, 8, 8): los mapas que usa Grad-CAM
    vector = mapas.mean(dim=(2, 3))               # global average pooling
    return mapas, self.salida(self.dropout(vector))

# Celda 19: Grad-CAM con autograd.grad
def grad_cam(modelo, imagenes, clases):
    modelo.eval()
    imagenes = torch.as_tensor(imagenes, dtype=torch.float32).to(dispositivo)
    clases = torch.as_tensor(clases, dtype=torch.long).to(dispositivo)
    mapas, logits = modelo.mapas_y_logits(imagenes)
    puntajes = logits[torch.arange(len(clases), device=dispositivo), clases]
    gradientes = torch.autograd.grad(puntajes.sum(), mapas)[0]          # (N, 128, 8, 8)
    pesos = gradientes.mean(dim=(2, 3), keepdim=True)                   # un peso por mapa
    cam = torch.relu((pesos * mapas).sum(dim=1, keepdim=True))          # (N, 1, 8, 8)
    cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)[:, 0]
    maximos = cam.flatten(1).max(dim=1).values.clamp(min=1e-8)
    return (cam / maximos[:, None, None]).detach().cpu().numpy()
```

> **Alternativa clásica con *hooks* (si pregunta cómo hacerlo en una ResNet preentrenada sin tocar `forward`):**
> `h_fwd = capa.register_forward_hook(guardar_mapas)` y `h_bwd = capa.register_full_backward_hook(guardar_grads)` → forward + `puntajes.sum().backward()` → **obligatorio** `h_fwd.remove(); h_bwd.remove()` al terminar para evitar fugas de memoria.

**Bloque C — `BiLSTMAtencion` + `gradientes_integrados` + `oclusion` (Celdas 34 y 39 / Códigos #16 y #19):**
```python
# Celda 34: atención temporal dentro de BiLSTMAtencion
def logits_y_atencion(self, x):
    estados, _ = self.lstm(x.unsqueeze(-1))                    # (N, 140, 128)
    puntajes = self.puntaje(estados).squeeze(-1)               # (N, 140)
    atencion = torch.softmax(puntajes, dim=1)                  # pesos que suman 1 en el tiempo
    resumen = (atencion.unsqueeze(-1) * estados).sum(dim=1)    # (N, 128)
    return self.salida(self.dropout(resumen)), atencion

# Celda 39: Gradientes Integrados (con truco cuDNN) y Oclusión deslizante
def gradientes_integrados(modelo, senales, clases, pasos=64):
    modelo.eval()
    senales = torch.as_tensor(senales, dtype=torch.float32).to(dispositivo)
    clases = torch.as_tensor(clases, dtype=torch.long).to(dispositivo)
    referencia = torch.zeros_like(senales)
    suma_gradientes = torch.zeros_like(senales)
    with torch.backends.cudnn.flags(enabled=False):
        for paso in range(1, pasos + 1):
            punto = (referencia + paso / pasos * (senales - referencia)).requires_grad_(True)
            puntajes = modelo(punto)[torch.arange(len(clases), device=dispositivo), clases]
            suma_gradientes = suma_gradientes + torch.autograd.grad(puntajes.sum(), punto)[0]
    return ((senales - referencia) * suma_gradientes / pasos).cpu().numpy()

def oclusion(modelo, senales, clases, ventana=10, paso=2):
    probabilidad_original = predecir_probabilidades(modelo, senales)[np.arange(len(clases)), clases]
    importancia = np.zeros(senales.shape)
    veces = np.zeros(senales.shape[1])
    for inicio_ventana in range(0, senales.shape[1] - ventana + 1, paso):
        tapadas = senales.copy()
        tapadas[:, inicio_ventana:inicio_ventana + ventana] = 0
        caida = probabilidad_original - predecir_probabilidades(modelo, tapadas)[np.arange(len(clases)), clases]
        importancia[:, inicio_ventana:inicio_ventana + ventana] += caida[:, None]
        veces[inicio_ventana:inicio_ventana + ventana] += 1
    return importancia / veces
```

**Bloque D — BERT `eager` + `atencion_por_palabra` (*Attention Rollout*) + LIME texto (Celdas 58 y 63 / Códigos #29 y #32):**
```python
# Celda 58: cargar BERT en modo eager para exponer atenciones
modelo_bert = AutoModelForSequenceClassification.from_pretrained(NOMBRE_BERT, num_labels=5, attn_implementation="eager")

# Celda 63: Atención [CLS], Attention Rollout (con conexión residual) y alineación por palabra
salida = modelo_bert(input_ids=codificado["input_ids"].to(dispositivo),
                     attention_mask=codificado["attention_mask"].to(dispositivo), output_attentions=True)
atenciones = torch.stack(salida.attentions)[:, 0].cpu()               # (capas, cabezas, T, T)
ultima = atenciones[-1].mean(dim=0)[0]                                # fila de [CLS], promedio de cabezas
identidad = torch.eye(atenciones.shape[-1])
rollout = identidad
for capa in range(atenciones.shape[0]):
    matriz = 0.5 * atenciones[capa].mean(dim=0) + 0.5 * identidad     # + identidad por la conexión residual
    matriz = matriz / matriz.sum(dim=-1, keepdim=True)
    rollout = matriz @ rollout
rollout = rollout[0]
```

**Bloque E — TreeSHAP + aditividad + contrafactual + equidad + XGBoost "ciego" (Celdas 82, 85 y 88 / Códigos #41, #43 y #45):**
```python
# Celda 82: TreeExplainer, comprobación de aditividad y agrupación de 91 columnas -> 12 atributos
explicador_shap = shap.TreeExplainer(modelos_adult["XGBoost"])
valores_shap = explicador_shap(X_shap)
margen = modelos_adult["XGBoost"].predict(X_shap, output_margin=True)
np.abs(valores_shap.base_values + valores_shap.values.sum(axis=1) - margen).max()  # 1.24e-05
shap_por_atributo = pd.DataFrame(valores_shap.values, columns=nombres_columnas).T.groupby(columna_original).sum().T

# Celda 85: contrafactual de sexo
persona_cambiada = datos_por_atributo.iloc[[persona]].copy()
persona_cambiada["sexo"] = "Male"

# Celda 88: métricas de equidad por grupo y modelo "ciego" sin sexo ni raza
def metricas_por_grupo(y_real, probabilidad, grupos): ...  # tasa real, tasa de selección, TPR, FPR, precisión, accuracy
columnas_ciegas = [c for c in nombres_columnas if not (c.startswith("sexo_") or c.startswith("raza_"))]
modelo_ciego.fit(X_train_adult[columnas_ciegas], y_train_adult, eval_set=[(X_val_adult[columnas_ciegas], y_val_adult)], verbose=False)
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `torch.relu((pesos * mapas).sum(dim=1, keepdim=True))` | Descarta aportes negativos en Grad-CAM: solo interesa qué regiones aumentan la evidencia **a favor** de la clase `c`. |
| `maximos = cam.flatten(1).max(dim=1).values.clamp(min=1e-8)` | Normaliza cada mapa de calor a `[0, 1]` evitando división por `0` si ReLU apagó toda la matriz. |
| `with torch.backends.cudnn.flags(enabled=False):` | Evita el `RuntimeError` de cuDNN al pedir `autograd.grad` de una LSTM en modo `eval()` en GPU. |
| `importancia / veces` en `oclusion` | Como la ventana (`10`) avanza de `2` en `2`, los bordes se tapan menos veces que el centro; dividir por `veces` corrige ese sesgo de solapamiento. |
| `0.5 * atenciones[capa].mean(dim=0) + 0.5 * identidad` | Modela la [[layer-norm-y-residuales|conexión residual]] ($x + \text{Atención}(x)$) y renormaliza por fila para que siga siendo una distribución que suma `1`. |
| `bow=False` en `LimeTextExplainer` (Celda 63) | Trata cada **posición** de palabra como independiente (si una palabra aparece dos veces, LIME puede borrar solo una ocurrencia), manteniéndose alineado con `word_ids` de BERT. |
| `output_margin=True` en XGBoost (Celda 82) | Pide la salida en escala **log-odds** (antes de la sigmoide), que es exactamente el espacio aditivo donde opera `TreeExplainer`. |
| `signo = np.where(clase_personas == 1, 1.0, -1.0)` (Celda 90) | SHAP positivo siempre empuja hacia `>50K`; si XGBoost predijo `<=50K` (`clase == 0`), multiplicar por `-1` alinea la importancia con la clase predicha antes de borrar. |

> Para el código completo de `entrenar_bert`, la visualización de las 16 cabezas (`Celda 65`) y la generación de gráficos SHAP (`Celda 83`), consulta [[practica7/GUIA_CODIGO|la guía línea por línea]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Quitar `torch.relu` en `grad_cam` (Celda 19):** el mapa mezclaría regiones a favor (positivas) y en contra (negativas) de la clase, perdiendo foco espacial y contaminando la normalización.
- **Usar `bloque1` (`32×32`) en vez de `bloque3` (`8×8`) para Grad-CAM (Celda 14):** ganaría nitidez espacial, pero `bloque1` solo detecta bordes/colores de bajo nivel, no conceptos semánticos completos del objeto.
- **Olvidar `hook.remove()` al implementar Grad-CAM con hooks:** cada llamada acumula un hook nuevo sobre la capa, filtrando tensores del grafo de autograd hasta agotar la RAM/VRAM.
- **Cambiar `pasos=64` a `pasos=5` en `gradientes_integrados` (Celda 39):** la integral de Riemann pierde precisión y falla la propiedad de completitud (la suma de atribuciones ya no cuadra con `puntaje(latido) - puntaje(ref)`).
- **Cambiar `referencia = torch.zeros_like(senales)` por `torch.ones_like(senales)` en IG (Celda 39):** cambiaría el significado de "ausencia de señal" a una señal plana elevada en `+1σ`, distorsionando qué partes del latido se consideran anómalas.
- **Subir `ventana=10` a `ventana=40` en `oclusion` (Celda 39):** el mapa saldría borroso (baja resolución temporal) porque cada borrado tapa casi un tercio del latido entero.
- **Quitar `+ 0.5 * identidad` en *Attention Rollout* (Celda 63):** ignoraría las conexiones residuales; tras multiplicar 4 matrices de atención, la masa colapsa casi por completo sobre tokens estructurales como `[SEP]` o puntos.
- **Quitar `attn_implementation="eager"` al cargar BERT (Celda 58):** en versiones recientes de `transformers` (SDPA por defecto), `output_attentions=True` devuelve `None` o falla con advertencia/error.
- **Quitar la columna `sexo` en Adult (ya hecho en Celda 88 con `modelo_ciego`):** se demuestra en vivo en `<2 s` que el ROC-AUC (`0.9278 → 0.9275`) y la brecha TPR (`6.8 → 6.4 pp`) apenas se mueven por las variables proxy (`estado_civil`, `relacion`).
- **Activar `PRACTICA7_PRUEBA=1` en vivo:** recorta muestras y épocas a 1 para demostrar el flujo sin esperar minutos, pero **nunca** sustituye las métricas oficiales guardadas en `salidas/`.

---

## 4. Resultados y análisis (20 %)

### A. Visión (CIFAR-10) — Celdas 17, 21, 23, 25

| Modelo | Parámetros | Épocas | Tiempo CPU | **Accuracy** | **F1 macro** | **ROC-AUC** |
|---|---|---|---|---|---|---|
| MLP | 1 707 274 | 19 | 1.33 min | 0.5223 | 0.5209 | 0.8913 |
| **CNN (BatchNorm + GAP)** | **289 194** | 19 | 19.91 min | **0.8390** | **0.8407** | **0.9866** |

- **Salto arquitectónico:** con **casi 6× menos parámetros**, la CNN supera al MLP en **+31.7 puntos** de accuracy. Brilla en vehículos (`barco` F1 `0.921`, `auto` `0.918`, `camión` `0.891`) y sufre más en animales similares (`gato` F1 `0.688`, `perro` `0.749`).
- **Grad-CAM vs. Gradientes (`gradcam_aciertos.png`, `gradcam_errores.png`):** Grad-CAM genera mapas semánticos limpios sobre el objeto y en los errores delata cuándo la red miró una parte ambigua o el entorno; los mapas de gradientes crudos se ven como estática ruidosa.
- **Prueba de "tapar el centro vs. borde" (`cifar_tapar_centro.png`, 256 px tapados):**
  - El *recall* colapsa en animales centrados: **`perro` `0.676 → 0.065`**, **`ciervo` `0.834 → 0.089`**, **`rana` `0.859 → 0.135`**, **`caballo` `0.849 → 0.211`**.
  - Resiste fuertemente en clases con contexto/borde característico: **`pájaro` `0.758`**, **`avión` `0.719`**, **`auto` `0.665`**, **`camión` `0.591`**, **`barco` `0.563`**.
  - Sobre las 10 000 fotos sin centro, la CNN predice **`pájaro` el 34.4 %** y **`avión` el 18.6 %** (53 % concentrado en dos clases de cielo/fondo).
- **Hallazgo clave de fidelidad — ¿por qué el azar supera a Grad-CAM en 32×32?**
  - Al 10 % (`p_orig = 0.867`): caída Grad-CAM **`0.316` (`0.83×`)**, Gradientes **`0.350` (`0.92×`)** frente a azar **`0.380`**. Al 20 %: Grad-CAM **`0.536` (`0.87×`)**, Gradientes **`0.550` (`0.89×`)** frente a azar **`0.615`**.
  - **Diagnóstico (no es un bug):** (1) en `32×32`, borrar 102–205 píxeles **dispersos** al azar mete ruido *sal y pimienta* fuera de distribución que rompe casi todos los filtros `3×3`; (2) Grad-CAM viene de `8×8` reescalado, así que borra un **parche compacto** en el centro dejando intactos los bordes/fondo que la CNN ya aprovecha. Lección: en baja resolución, las oclusiones estructuradas ("tapar el centro") son mucho más informativas que el borrado pixelar independiente.

### B. Series temporales (ECG5000) — Celdas 37, 39, 42, 44, 46

| Modelo | Tiempo | Accuracy (5 clases) | F1 macro | ROC-AUC (5 clases) | **Sensibilidad anormal** | Especificidad | **Falsos normales (de 312)** |
|---|---|---|---|---|---|---|---|
| Regresión logística | 0.5 s | 0.8987 | 0.5520 | 0.8117 | 0.978 | 0.973 | 7 |
| **Random Forest** | 0.9 s | **0.9507** | **0.6129** | **0.9688** | 0.984 | **0.998** | 5 |
| **BiLSTM + atención** | 4.25 min | 0.8947 | 0.5219 | 0.9314 | **0.990** | 0.968 | **3** |

- **Multiclase vs. decisión clínica crítica:** Random Forest gana en 5 clases porque los latidos de ECG5000 llegan pre-alineados (y el F1 macro es bajo en todos porque solo hay 3 latidos `UB` en prueba; F1 `0.00` en BiLSTM). Sin embargo, en la decisión crítica **anormal (clases 2–5) vs. normal**, los [[pesos-de-clase]] llevan a la **BiLSTM + atención** a la mayor **sensibilidad: `99.0 %`** (ROC-AUC binario **`0.9978`**), reduciendo los falsos normales a solo **3 de 312**.
- **Auditoría de los 3 falsos normales (Celda 44):**
  1. **Latido 576 (`SP` real):** `Normal: 0.96`, `SP: 0.01` → error silencioso y confiado.
  2. **Latido 680 (`PVC` real):** `Normal: 0.38`, `UB: 0.29`, `SP: 0.14`, `R-on-T: 0.12`, `PVC: 0.07` → ¡la masa acumulada de anomalía es **`0.62`**! Solo ganó `Normal` por fragmentarse la anomalía en 4 clases.
  3. **Latido 738 (`R-on-T` real):** `Normal: 0.54`, `SP: 0.18`, `UB: 0.18` → frontera de incertidumbre.
  - **Regla clínica accionable:** derivar a revisión médica cualquier latido con `P(Normal) < 0.70` atrapa **2 de los 3 fallos críticos** sin reentrenar.
- **Completitud y fidelidad en ECG5000 (`ecg_explicaciones.png`, `ecg_importancia_global.png`):**
  - **Completitud de IG comprobada** (5 latidos, 200 pasos): suma de atribuciones `[0.215, 5.096, 1.733, 0.881, 4.810]` vs. `puntaje(latido) - puntaje(ref)` `[0.206, 5.097, 1.729, 0.896, 4.801]`.
  - Correlación global de `|IG|` medio por instante: **`r = 0.433`** con Random Forest vs. solo **`r = 0.296`** con la atención de la propia BiLSTM.
  - **Fidelidad al 10 % (`p_orig = 0.800`, azar `0.059`):** **Gradientes Integrados `0.590` (`9.92×`)** > Oclusión `0.516` (`8.68×`) >> **Atención `0.183` (`3.08×`)**. Al 20 % (azar `0.132`): IG **`4.46×`** > Oclusión `3.39×` > Atención `2.28×`. La atención interna de la BiLSTM no equivale a importancia causal porque cada estado $h_t$ ya mezcló todo el latido.

### C. Texto biomédico (PubMed 20k RCT) — Celdas 52, 57, 61, 63, 67

| Modelo | Tiempo CPU | **Accuracy** | **F1 macro** | **ROC-AUC** |
|---|---|---|---|---|
| Solo posición (sin leer texto) | `< 1 s` | 0.6941 | 0.6258 | — |
| TF-IDF + regresión logística | 0.99 min | 0.8228 | 0.7603 | 0.9586 |
| **BERT mini (fine-tuning)** | 24.80 min | **0.8395** | **0.7794** | **0.9668** |

- **Desempeño y errores (`pubmed_confusion.png`):** ambos superan holgadamente el piso posicional (`69.41 %`). BERT mini lidera (+1.7 pp acc, +1.9 pp F1 macro) incluso entrenando con un tercio del train (`60k` frases), destacando en `METHODS` (F1 `0.914`) y `RESULTS` (`0.896`), mientras `OBJECTIVE` (F1 `0.621`, recall `0.536`) se confunde con `BACKGROUND`. Además, cuando frases de `CONCLUSIONS` o `METHODS` contienen patrones estadísticos como `( p = @ )`, atención y *rollout* se disparan en ese patrón y BERT predice `RESULTS` con 99 % de confianza.
- ***"Attention is not explanation"*** (150 frases de prueba, quitando las **3 palabras** top; `p_orig = 0.893`, azar `0.039`, `pubmed_explicaciones.png`):
  - Atención `[CLS]` (última capa): caída **`0.190` (`4.92×` azar)**.
  - *Attention Rollout*: caída **`0.210` (`5.43×` azar)** — mejora al considerar capas previas y residuales.
  - **LIME:** caída **`0.339` (`8.77×` azar)** — casi **1.8× más fiel** que la atención `[CLS]`. Confirma empíricamente a Jain y Wallace (2019): la atención enruta información (y se concentra en puntuación/`[SEP]`), pero no mide causalidad directa sobre la clase.

### D. Datos tabulares y equidad (Adult Census Income) — Celdas 78, 82, 85–90

| Modelo | Tiempo CPU | Interpretabilidad | **Accuracy** | **F1 macro** | **ROC-AUC** |
|---|---|---|---|---|---|
| **Árbol de decisión (prof. 4)** | 0.04 s | Intrínseca (reglas) | 0.8447 | 0.7562 | 0.8705 |
| Regresión logística | 0.17 s | Intrínseca (coeficientes) | 0.8524 | 0.7816 | 0.9049 |
| Random Forest (300 árboles) | 0.98 s | Importancia global | 0.8659 | 0.7961 | 0.9162 |
| **XGBoost** (ronda 429 / 2000) | 1.17 s | Post-hoc (SHAP / LIME) | **0.8736** | **0.8149** | **0.9278** |

- **Trade-off precisión vs. transparencia:** XGBoost gana en `1.17 s`, pero el árbol de profundidad 4 (leíble en 10 segundos) cede solo **2.9 pp** de accuracy.
- **SHAP exacto y contrafactual de sexo (`shap_beeswarm.png`, `shap_cascada.png`):**
  - **Aditividad comprobada:** error máximo entre `base + sum(SHAP)` y el *log-odds* de XGBoost = **`1.24 × 10⁻⁵`**.
  - Top `|SHAP|` medio (log-odds): `estado_civil` (**1.007**), `edad` (`0.746`), `anios_educacion` (`0.489`), `ganancia_capital` (`0.483`), `ocupacion` (`0.370`), `horas_semana` (`0.365`), `relacion` (`0.335`), `perdida_capital` (`0.160`), `sexo` (**0.149**, noveno).
  - **Contrafactual demoledor (Celda 85):** mujer real de prueba que **sí gana `>50K`** (41 años, 15 años educ., `Prof-specialty`, `State-gov`, 52 h/sem, `Widowed`, `Not-in-family`):
    - Tal cual (`Female`): XGBoost predice **`0.342`** (`<=50K`; SHAP `sexo_Female = -0.370`).
    - Cambiando **solo `sexo` a `Male`**: sube a **`0.607`** (`>50K`). **Voltea la decisión individual pese a ser noveno globalmente.**
- **SHAP vs. LIME en tabular (300 personas, 3 atributos top; `p_orig = 0.879`, azar `0.052`):**
  - **SHAP:** caída **`0.335` (`6.43×` azar)** vs. **LIME:** caída **`0.151` (`2.90×` azar)**. LIME pierde porque sobre 91 columnas *one-hot* discretizadas premia ausencias raras (`pais_Outlying-US=0`, `pais_France=0`, `estado_civil_Married-AF-spouse=0`).
- **La falacia del modelo "ciego" (`adult_sesgo_sexo.png`, Celda 88):**

| Modelo | Grupo | Tasa real | **Tasa selección** (paridad dem.) | **TPR** (igualdad oport.) | **FPR** | Accuracy | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **XGBoost completo** | Female (5 421) | 0.109 | **0.083** | **0.600** | 0.020 | 0.939 | **0.9278** |
| | Male (10 860) | 0.300 | **0.260** | **0.668** | 0.085 | 0.841 | |
| **XGBoost "ciego"** *(sin sexo ni raza)* | Female (5 421) | 0.109 | **0.086** | **0.598** | 0.023 | 0.936 | **0.9275** |
| | Male (10 860) | 0.300 | **0.254** | **0.662** | 0.080 | 0.842 | |

  - **Por qué no desaparece el sesgo:** la brecha de TPR apenas pasa de **`6.8 pp`** (`0.668 - 0.600`) a **`6.4 pp`** (`0.662 - 0.598`) y el AUC casi no se inmuta (`0.9278 → 0.9275`). Al auditar el SHAP medio por sexo, la brecha (`hombres - mujeres`) que antes llevaba `sexo` (`0.368`) es absorbida por **variables proxy**: **`estado_civil` salta de `0.878` a `1.004`**, acompañado de `edad` (`0.242`), `horas_semana` (`0.195`), `ganancia_capital` (`0.165`) y `relacion` (`0.072`, donde `Husband`/`Wife` delatan el sexo casi al 100 %).

### E. Consolidado transversal de los 4 dominios — Celdas 93, 95 y 96

**Fidelidad consolidada (`salidas/fidelidad_explicaciones.csv` / `salidas/fidelidad_explicaciones.png`):**

| Dominio | Modelo | Método XAI | Borrado | `p` original | Caída explicación | Caída azar | **Veces mejor que azar** |
|---|---|---|---|---|---|---|---|
| Visión (CIFAR-10) | CNN | Grad-CAM / Gradientes | 10 % px | 0.867 | 0.316 / 0.350 | 0.380 | 0.83× / 0.92× |
| Visión (CIFAR-10) | CNN | Grad-CAM / Gradientes | 20 % px | 0.867 | 0.536 / 0.550 | 0.615 | 0.87× / 0.89× |
| Series (ECG5000) | BiLSTM + atenc. | **Gradientes integrados** | 10 % / 20 % | 0.800 | **0.590** / **0.587** | 0.059 / 0.132 | **9.92×** / **4.46×** |
| Series (ECG5000) | BiLSTM + atenc. | Oclusión / Atención | 10 % | 0.800 | 0.516 / 0.183 | 0.059 | 8.68× / 3.08× |
| Texto (PubMed) | BERT mini | **LIME** / *Rollout* / At. `[CLS]` | 3 palabras | 0.893 | **0.339** / 0.210 / 0.190 | 0.039 | **8.77×** / 5.43× / 4.92× |
| Tabular (Adult) | XGBoost | **SHAP** / LIME | 3 atributos | 0.879 | **0.335** / 0.151 | 0.052 | **6.43×** / 2.90× |

- **3 conclusiones transversales (para cerrar fuerte):**
  1. **No existe un método XAI universal:** gana **IG (`9.92×`)** en series, **LIME (`8.77×`)** en texto con BERT y **TreeSHAP (`6.43×`)** en tabulares; en imágenes `32×32`, las oclusiones estructuradas ("tapar el centro") superan al borrado pixelar.
  2. **La atención no basta como explicación:** en dos arquitecturas distintas (BiLSTM en ECG y BERT en PubMed), los pesos de atención quedaron claramente por debajo de gradientes integrados y perturbaciones locales.
  3. **Decisiones críticas y regulación:** en medicina (ECG/imagen), combinar atribuciones fieles + umbrales de incertidumbre (`P(Normal) < 0.70`) evita falsos negativos y atajos de fondo; en finanzas/regulación (ej. AI Act), la ceguera al atributo (*fairness through unawareness*) no evita discriminación indirecta: hacen falta auditorías por subgrupo, contrafactuales y SHAP.

### Dónde mostrarlo
- **Notebook:** Celdas **17, 23, 25** (CIFAR), **37, 44, 46** (ECG), **52, 61, 67** (PubMed), **78, 82, 85, 88, 90** (Adult) y **93, 95, 96** (consolidado).
- **Salidas en disco:** `salidas/resultados_prueba.csv`, `salidas/fidelidad_explicaciones.csv`, `salidas/comparacion_modelos.png`, `salidas/fidelidad_explicaciones.png` y las 10 figuras específicas por dominio.
- **Informe:** **§3** (Tablas 2–3, Figs. 1–2), **§4** (Figs. 3–4) y **§5** (*Conclusiones*).

### Código clave y líneas que te pueden señalar al azar

**Bloque — Auditoría de falsos normales (Celda 44), fuga de sesgo a *proxies* (Celda 88) y razón de fidelidad (Celda 95):**
```python
# Celda 44 (Código #22): detección de los 3 falsos normales en ECG5000
falsos_normales = np.where((y_prueba_ecg != 0) & (prediccion_lstm == 0))[0]
for indice in falsos_normales:
    print("  latido", indice, "| real:", CLASES_ECG[y_prueba_ecg[indice]], "| probabilidades:",
          dict(zip(CLASES_ECG, probabilidades_lstm[indice].round(2))))

# Celda 88 (Código #45): brecha SHAP (hombres - mujeres) en XGBoost completo vs. "ciego"
es_mujer = (datos_por_atributo["sexo"] == "Female").to_numpy()
comparacion_sexo = pd.DataFrame({
    "SHAP medio hombres (con sexo)": shap_por_atributo[~es_mujer].mean(),
    "SHAP medio mujeres (con sexo)": shap_por_atributo[es_mujer].mean(),
    "SHAP medio hombres (ciego)": shap_ciego_atributo[~es_mujer].mean(),
    "SHAP medio mujeres (ciego)": shap_ciego_atributo[es_mujer].mean()})
comparacion_sexo["brecha (con sexo)"] = comparacion_sexo.iloc[:, 0] - comparacion_sexo.iloc[:, 1]
comparacion_sexo["brecha (ciego)"] = comparacion_sexo.iloc[:, 2] - comparacion_sexo.iloc[:, 3]

# Celda 95 (Código #48): métrica consolidada de fidelidad común a los 4 dominios
tabla_fidelidad = pd.DataFrame(fidelidad)
tabla_fidelidad["veces_mejor_que_azar"] = tabla_fidelidad["caida_explicacion"] / tabla_fidelidad["caida_azar"].clip(lower=1e-3)
```

| Línea crítica | Qué hace exactamente y por qué importa |
|---|---|
| `(y_prueba_ecg != 0) & (prediccion_lstm == 0)` | Aísla exactamente los latidos **anormales** (`1..4`) clasificados erróneamente como `Normal` (`0`) — el error de mayor riesgo médico. |
| `comparacion_sexo.iloc[:, 2] - comparacion_sexo.iloc[:, 3]` | Cuantifica en *log-odds* cuánto absorbe cada variable **proxy** (`estado_civil`: `0.878 → 1.004`) al eliminar `sexo` y `raza`. |
| `caida_explicacion / caida_azar.clip(lower=1e-3)` | Normaliza la prueba de borrado en una razón adimensional comparable entre dominios, evitando división por cero si la caída al azar fuera nula. |

> Para el detalle completo de los gráficos comparativos finales, consulta [[practica7/GUIA_CODIGO|la guía línea por línea (Celdas #22, #45, #47–#48)]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Aplicar el umbral clínico `P(Normal) < 0.70` en ECG5000 (Celda 44):** en una línea (`(probabilidades_lstm[falsos_normales, 0] < 0.70).sum()`) demuestras en vivo que **2 de los 3 falsos normales** (`680` con `0.38` y `738` con `0.54`) pasan a alerta automática (a costa de subir ligeramente las falsas alarmas a revisar).
- **Cambiar el umbral de clasificación en `metricas_por_grupo` de Adult (Celda 88):** sustituir `0.5` por umbrales calibrados por grupo o `0.4` cambia de inmediato `tasa de selección`, `TPR` y `FPR`, mostrando el *trade-off* clásico entre paridad demográfica, igualdad de oportunidades y precisión.
- **Probar otro borrado en la prueba de fidelidad (Celda 25 o 46):** añadir `0.05` o `0.3` a `for fraccion in [0.1, 0.2]:` muestra cómo, al borrar demasiado, incluso el azar derrumba la probabilidad y el cociente `veces_mejor_que_azar` converge hacia `1×`.

---

## Banco rápido de preguntas trampa y tip de ejecución en vivo

### 10 preguntas trampa (respuestas listas en 2–4 líneas)

1. **¿Qué diferencia hay entre interpretabilidad intrínseca y explicabilidad *post-hoc*, y entre local/global y específico/agnóstico?**
   **Intrínseca** = el modelo ya es legible por diseño (árbol prof. 4, regresión logística, TF-IDF lineal); ***post-hoc*** = explicas una caja negra después de entrenarla (Grad-CAM, IG, SHAP, LIME). **Local** explica una predicción concreta (la mujer del contrafactual) y **global** el patrón promedio (`|SHAP|` medio); **específico** usa la arquitectura interna (Grad-CAM, TreeSHAP, Rollout) y **agnóstico** solo consulta entradas y salidas (LIME, oclusión, prueba de borrado).
2. **Si Grad-CAM tiene `0.83×` contra el azar en la prueba de borrado de CIFAR-10, ¿tu Grad-CAM está mal programado?**
   No: en `gradcam_aciertos.png` se ve que localiza perfectamente el objeto. En `32×32`, borrar 10–20 % de píxeles **dispersos** al azar crea ruido de alta frecuencia fuera de distribución que destruye los filtros `3×3` en toda la foto, mientras Grad-CAM tapa un **parche compacto** en el centro dejando intactos los bordes/fondo que la red usa en clases como `pájaro` (`75.8 %` sin centro) y `avión` (`71.9 %`).
3. **¿Por qué pusiste Global Average Pooling (GAP) en `CNNCifar` en vez de aplanar `128×8×8` a una capa densa?**
   Por dos razones: reduce los parámetros casi **6×** frente al MLP (`289 k` vs `1.71 M`) evitando sobreajuste, y con GAP + una sola capa lineal cada mapa de `8×8` conserva su ubicación espacial y **Grad-CAM coincide matemáticamente con el CAM original**.
4. **En ECG5000, si Random Forest sacó `95.1 %` de accuracy y la BiLSTM `89.5 %`, ¿por qué defenderías la BiLSTM?**
   Porque en la decisión clínica crítica (**anormal vs. normal**), los [[pesos-de-clase]] permiten a la BiLSTM + atención alcanzar **`99.0 %` de sensibilidad** (AUC binario `0.9978`), dejando escapar solo **3 de 312** latidos anormales (vs. 5 en RF y 7 en RegLog). Además, 2 de esos 3 tenían baja confianza (`Normal 0.38` y `0.54`) y se rescatan con un umbral conservador `P(Normal) < 0.70`.
5. **¿Qué garantiza la completitud de Gradientes Integrados y por qué usas `torch.backends.cudnn.flags(enabled=False)`?**
   La completitud garantiza que la suma de las 140 atribuciones iguala exactamente `puntaje(latido) - puntaje(línea plana)` (lo comprobamos en 5 latidos y cuadra al segundo/tercer decimal). Desactivamos cuDNN solo durante IG porque en GPU la LSTM de cuDNN prohíbe calcular gradientes en modo `eval()`, y necesitamos `eval()` para apagar el [[dropout]].
6. **¿Por qué tu práctica demuestra *"Attention is not explanation"*?**
   En **dos** dominios distintos, borrar lo más atendido tumba mucho menos la probabilidad que borrar lo señalado por atribuciones o perturbaciones: en **ECG5000**, Atención da **`3.08×`** frente a **`9.92×`** de Gradientes Integrados; en **PubMed**, Atención `[CLS]` (`4.92×`) y *Rollout* (`5.43×`) quedan muy detrás de **LIME (`8.77×`)**. La atención enruta información interna, pero no equivale a causalidad sobre la salida.
7. **¿Por qué *Attention Rollout* suma `0.5 * identidad` antes de multiplicar las capas?**
   Porque cada bloque Transformer tiene una **conexión residual** ($x + \text{Atención}(x)$): parte de la representación de cada token pasa intacta a la siguiente capa. Sin la matriz identidad $I$ (y la renormalización por filas), multiplicar matrices de atención colapsa la masa sobre tokens estructurales como `[SEP]`.
8. **¿Por qué SHAP (`6.43×`) aplastó a LIME (`2.90×`) en datos tabulares, cuando LIME ganó en texto (`8.77×`)?**
   En texto, LIME trabaja sobre ~20 palabras limpias, mientras en Adult `TreeExplainer` calcula valores de Shapley **exactos** siguiendo los cortes reales de XGBoost (error de aditividad `1.24 × 10⁻⁵`). En cambio, LIME tabular perturba y discretiza 91 columnas *one-hot* sueltas, asignando peso ruidoso a ausencias irrelevantes como `pais_Outlying-US=0` o `pais_France=0`.
9. **Si `sexo` solo ocupa el 9.º lugar en importancia global (`|SHAP| = 0.149`), ¿cómo puede ser discriminatorio el modelo?**
   Porque el promedio global oculta impactos decisivos en personas cerca de la frontera de decisión: en el **contrafactual** de la Celda 85, una mujer real con salario `>50K` pasa de **`0.342` (`<=50K`) a `0.607` (`>50K`)** cambiando exclusivamente `sexo` a `Male` (`SHAP sexo_Female = -0.370`).
10. **¿Por qué quitar `sexo` y `raza` (XGBoost "ciego") no resolvió el sesgo de género en Adult?**
    Por **variables proxy** (*fairness through unawareness* es una falacia). Al quitar `sexo` y `raza`, el AUC apenas baja (`0.9278 → 0.9275`) y la brecha TPR sigue casi igual (`6.8 → 6.4 pp`). La tabla de SHAP por sexo demuestra que el modelo redirige esa señal hacia **`estado_civil`** (su brecha `H - M` sube de **`0.878` a `1.004`**) y **`relacion`** (donde `13 192/13 193` `Husband` son hombres y `1 566/1 568` `Wife` son mujeres).

### Tip de ejecución en vivo (cómo evitar los 56.69 minutos en CPU)

El entrenamiento completo desde cero en CPU tarda **56.69 min** (`19.91 min` CNN + `24.80 min` BERT + `4.25 min` BiLSTM + `1.33 min` MLP + `~5.4 min` XAI/fidelidad), pero **NO tienes que reentrenar nada en la defensa**:

1. **Caché automático ya incorporado en el notebook:** tanto `entrenar_pytorch` (Celda 5) como `entrenar_bert` (Celda 60) comprueban si existen `salidas/modelo_*.pt` y `salidas/historial_*.csv`. Si ya están en `salidas/`, **los cargan en `<2 s`** sin entrenar:
   - `salidas/modelo_cifar_MLP.pt` + `salidas/historial_cifar_MLP.csv`
   - `salidas/modelo_cifar_CNN.pt` + `salidas/historial_cifar_CNN.csv`
   - `salidas/modelo_ecg_BiLSTM_atencion.pt` + `salidas/historial_ecg_BiLSTM_atencion.csv`
   - `salidas/modelo_pubmed_BERT_mini.pt` + `salidas/historial_pubmed_BERT_mini.csv`
2. **Modelos ultrarrápidos para ejecutar o modificar en vivo (`<3 s`):**
   - **Todo Adult (4 modelos + XGBoost "ciego" + TreeSHAP + contrafactual):** los 4 modelos tardan **`2.3 s`** en total y SHAP unos pocos segundos. Es el mejor dominio si el profesor pide cambiar un parámetro y reentrenar frente a él.
   - **ECG5000 Regresión logística + Random Forest:** **`1.4 s`** en total; y con `modelo_ecg_BiLSTM_atencion.pt` recargado puedes correr IG, Oclusión o auditoría de los 3 falsos normales en segundos.
   - **CIFAR-10 Grad-CAM / tapar centro:** con `modelo_cifar_CNN.pt` recargado, recalcular `grad_cam` sobre 10 fotos (Celda 19) o correr `tapar el centro` (Celda 23) tarda solo unos segundos.
3. **Inspección instantánea de tablas consolidadas sin correr todo el notebook:**
```python
import pandas as pd
print(pd.read_csv("salidas/resultados_prueba.csv").round(4).to_string(index=False))
print(pd.read_csv("salidas/fidelidad_explicaciones.csv").round(3).to_string(index=False))
```
4. **Si el profesor pide verificar el flujo completo rápido:** lanzar con `PRACTICA7_PRUEBA=1` (Celda 3) recorta datos y épocas a `1` para demo técnica en pocos minutos — aclarando siempre que las métricas oficiales son las de `MODO_PRUEBA = False` guardadas en `salidas/`.
