---
titulo: Guía para dummies — Práctica 6
tags: [practica, guia]
categoria: practica
practica: practica6
conceptos: [seq2seq, mecanismo-de-atencion, auto-atencion, transformer, codificacion-posicional, tokenizacion-subword, mascaras-de-atencion, teacher-forcing, decodificacion-voraz, bleu, inferencia-textual, rnn-bidireccional, fine-tuning, layer-norm-y-residuales, tokenizacion, padding-de-secuencias, embeddings, red-neuronal-recurrente, lstm, gru, gradiente-desvaneciente, transfer-learning, clasificacion, train-test-split, conjunto-de-validacion, fuga-de-informacion, dropout, funcion-de-perdida, optimizador-adam, epocas-y-lotes, early-stopping, pytorch, tensorflow-keras, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste]
---

# Guía para dummies — Práctica 6: Seq2Seq y Transformers (traducción y inferencia textual)

> Acompaña al notebook `practica6_seq2seq_transformers.ipynb` y al informe `informe/informe_practica6.pdf`. Sigue el
> orden del notebook. Los conceptos enlazados [[transformer|así]] tienen su nota en `../conceptos/`. Lo ya explicado en
> prácticas anteriores (bucle de PyTorch, Dropout, early stopping, GRU/LSTM, embeddings, padding) se enlaza y no se repite.

---

## 0. Antes de empezar

### ¿Qué pide la práctica, en cristiano?
En la Práctica 5 una red recurrente leía una secuencia y daba **un** resultado (sentimiento, temperatura). Ahora:

1. **Seq2Seq:** entra una secuencia y **sale otra** (una frase en inglés → la misma en español). Luego se le agrega
   **atención** para que no se “olvide” de la frase de entrada.
2. **Transformers:** la arquitectura que tiró a la basura la recurrencia y se quedó **solo con la atención**. Es la
   base de BERT, GPT y compañía.

- Elegir **un dataset de cada lista** del enunciado: uno de Seq2Seq (elegimos **Tatoeba** inglés→español) y uno de
  Transformers (elegimos **SNLI**, inferencia textual).
- Las 5 fases de siempre: exploración, preprocesamiento (**tokenización subword**, **padding y máscaras**), modelo,
  entrenamiento/evaluación (**BLEU** en traducción, **accuracy/F1** en SNLI), análisis (RNN vs Seq2Seq vs Transformers).
- **Entrega:** notebook + **informe de 2–3 páginas** con la URL del notebook, comparación de frameworks y justificación
  de la arquitectura.

### Los 6 modelos
| Dataset | “Generación” RNN | RNN + atención | Transformer |
|---|---|---|---|
| Tatoeba (traducción) | Seq2Seq GRU | Seq2Seq GRU + atención Bahdanau | Transformer encoder–decoder |
| SNLI (3 clases) | BiLSTM | — | Transformer encoder desde cero **y** BERT mini preentrenado |

### Archivos
| Archivo | Qué es |
|---|---|
| `PRACTICA6.docx` | Enunciado |
| `practica6_seq2seq_transformers.ipynb` | Notebook final ejecutado, con todas las salidas e interpretaciones |
| `informe/informe_practica6.tex` / `.pdf` | Informe en LaTeX y su PDF |
| `informe/figuras/` | Figuras del informe (sacadas del notebook) |
| `salidas/` | Los 6 modelos (`.pt`), sus historiales (`.csv`), los 3 tokenizadores (`.json`), figuras y `resultados_prueba.csv` |
| `datos/` | `spa-eng.zip` de Tatoeba (SNLI y BERT quedan en el caché de Hugging Face) |
| `requirements.txt` | Versiones del entorno (`.venv`) |
| `GUIA_DUMMIES.md` | Esta guía |

**Enlace del notebook (va en el informe):** https://colab.research.google.com/drive/1OiK0vL7sDElupSN7U9II69Ketie9GfU-
→ Compartido como *Cualquier persona con el enlace: Lector*.

### Cómo se ejecutó (CPU local, ~5 h 15 min)
**La historia:** primero se preparó para Colab con GPU, como la Práctica 5. Después de ~2 h Colab cortó la sesión por
los **límites de uso** del plan gratis y no terminó. Se decidió:

- Correr en la **CPU de la PC** (i5-12600H, 12 hilos) y que tarde lo que tenga que tardar.
- Usar **solo PyTorch** (repetir todo en Keras duplicaba el tiempo). La comparación de frameworks se apoya en la
  Práctica 5.
- **Guardar cada modelo al terminar** (`salidas/modelo_*.pt` + `historial_*.csv`). Si la ejecución se corta, al volver
  a ejecutar se **carga** el modelo en vez de reentrenarlo (`ya_entrenado` / `cargar_entrenado`).
- Antes de la corrida larga, una **prueba rápida** con `PRACTICA6_PRUEBA=1` (pocos datos, 1 época, ~4 min) para
  atrapar errores sin perder horas.

Para reproducirlo:
```bash
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
```
Y en VS Code/Jupyter, kernel `.venv` → *Run All*. (Si `salidas/` ya tiene los modelos, tarda minutos: solo carga y evalúa.)

| Etapa | Tiempo |
|---|---|
| Seq2Seq / + atención / Transformer (Tatoeba) | 45 / 49 / 96 min |
| Traducir la prueba con los 3 | ~5 min |
| BiLSTM / Transformer / BERT (SNLI) | 23 / 70 / 25 min |

---

## 1. Configuración (sección 0)

| Pieza | Explicación |
|---|---|
| `EN_COLAB` | Igual que en la P5: si corre en Colab monta Drive e instala `sacrebleu`. En local usa `datos/` y `salidas/` |
| `MODO_PRUEBA` | Se lee de la variable de entorno `PRACTICA6_PRUEBA`. Recorta datos y épocas para probar el código |
| `HF_HUB_DISABLE_SYMLINKS_WARNING` | En Windows Hugging Face avisa que no puede crear enlaces simbólicos en su caché. Es inofensivo; se silencia |
| `tokenizers` | Librería de Hugging Face para **entrenar** tokenizadores BPE / WordPiece propios (muy rápida, está escrita en Rust) |
| `sacrebleu` | Implementación estándar de **BLEU** y chrF ([[bleu]]): así los números son comparables con los de otros trabajos |
| `datasets` | Descarga SNLI de Hugging Face con una línea |
| `transformers` | Carga BERT preentrenado (`AutoModelForSequenceClassification`) y su tokenizador |

### 1.1 Piezas comunes (sección 0.1)
Se definen una vez y las usan los dos datasets:

| Pieza | Qué hace | Concepto |
|---|---|---|
| `codificacion_posicional(largo, dimension)` | Matriz de senos y cosenos que “marca” cada posición | [[codificacion-posicional]] |
| `EmbeddingPosicionalTorch` | `embedding × √d + posición (+ segmento)` | [[embeddings]] |
| `BloqueCodificadorTorch` | LayerNorm → auto-atención multi-cabeza → suma residual → LayerNorm → FF (256→512→256) → suma | [[auto-atencion]], [[layer-norm-y-residuales]] |
| `BloqueDecodificadorTorch` | Igual + **máscara causal** en la auto-atención + **atención cruzada** al encoder | [[mascaras-de-atencion]] |
| `lotes_pytorch(..., recortar=...)` | Corta lotes como en la P5 y además **recorta el relleno sobrante** de cada lote | [[padding-de-secuencias]] |
| `entrenar_pytorch(...)` | Bucle de la P5: Adam, recorte del gradiente a 1, early stopping sobre `val_loss` (paciencia 2) | [[early-stopping]] |
| `guardar_entrenado` / `cargar_entrenado` | Guarda/carga `state_dict` + historial + tiempo | |

**Recortar el relleno por lote:** todas las frases se rellenan a 32 piezas, pero la mayoría tiene ~7. `largo_real`
busca la última columna con algún token real en el lote y corta ahí. Así un lote de frases cortas procesa 12 columnas y
no 32: entrena **2–3 veces más rápido** sin cambiar nada del resultado (el relleno no aportaba).

**Detalle del bloque — “Pre-LN”:** la normalización va **antes** de la atención y de la FF (`x + atención(norma(x))`).
El Transformer original la ponía después, pero esta variante entrena más estable sin necesidad de calentamiento
(*warmup*) y es la que usan GPT-2 y la mayoría de los modelos actuales.

**El bug del embedding (se encontró en Colab):** el Transformer de PyTorch salía mucho peor que el de Keras (val_loss
2.26 contra 1.61). Causa: `nn.Embedding` arranca con números de desviación 1, y al multiplicar por √256 = 16 quedan en
±16, mientras la codificación posicional está en ±1. **El modelo no “veía” el orden de las palabras.** Keras arranca con
valores chicos (±0.05). Arreglo: `nn.init.normal_(..., std=d**-0.5)` (como en el paper original).

---

## 2. Parte A — Seq2Seq: traducción inglés → español (Tatoeba)

### A.1 Exploración
- Se descarga `spa-eng.zip` (el de los tutoriales de TensorFlow, sacado de Tatoeba/ManyThings): **118 964 pares**, una
  línea `inglés \t español` cada uno.
- **Varias traducciones por frase:** 12 448 frases inglesas tienen más de una traducción (hasta 24: *“I could kill you.”*
  → te/lo/la/os/les podría matar…). Importante para el split y para BLEU.
- **Longitudes:** ~6 palabras de media en los dos idiomas, 99 % ≤ 15, máximo 47–49. Correlación inglés–español 0.86.
- **Vocabulario:** inglés 13 k palabras distintas, español **26 k**. Para cubrir el 95 % del texto: 2 061 contra 5 544.
  Un verbo inglés se vuelve muchas formas en español (*habla, hablo, hablamos, hablaba, hablará…*). → Esto justifica
  [[tokenizacion-subword]].

### A.2 Preprocesamiento
| Paso | Código | Explicación |
|---|---|---|
| Normalizar | `unicodedata.normalize("NFC", texto).lower()` | “á” puede venir como 1 carácter o como “a” + tilde: NFC lo unifica |
| Split **por frase inglesa** | se mezclan las frases inglesas **distintas** y se reparten 80/10/10 | Todas las traducciones de “I'm tired.” van al mismo conjunto → sin [[fuga-de-informacion]] |
| BPE | `models.BPE`, `BpeTrainer(vocab_size=8000)`, `pre_tokenizers.Metaspace()` | Un tokenizador por idioma, entrenado solo con train |
| Especiales | `[PAD]=0 [UNK]=1 [BOS]=2 [EOS]=3` | Inicio y fin de frase para el decoder |
| Teacher forcing | entrada decoder `[BOS] + frase`, salida `frase + [EOS]` | [[teacher-forcing]] |
| Máximo 32 piezas | se descartan 69 pares (0.06 %) | Párrafos raros que alargarían todo |
| Padding al **final** | `rellenar(...)` con 0 | A diferencia de la P5 (relleno al inicio), aquí hay **máscaras** y `pack_padded_sequence`: el relleno se ignora explícitamente |

**¿Qué es `Metaspace`?** Reemplaza el espacio por “▁” y lo pega a la palabra siguiente: `▁entend` `ieron`. Así el
tokenizador sabe dónde empezaba cada palabra y al decodificar reconstruye los espacios exactos.

**Resultado de BPE:** *“ellos no entendieron la pregunta.”* → `▁ellos ▁no ▁entend ieron ▁la ▁pregunta.`;
*“hablaríamos”* → `▁hablar ía mos`. Las palabras comunes quedan enteras y las raras se parten en trozos con sentido
(raíz + terminación). Una media de 1.08 piezas por palabra en inglés y 1.18 en español.

**Teacher forcing, con números** (frase “go.” → “ve.”):
```
fuente          : [951   0   0 ...]
destino entrada : [  2 112 206   0 ...]   <- [BOS] ve .
destino salida  : [112 206   3   0 ...]   <- ve . [EOS]   (lo mismo corrido un paso)
```
En la posición 0 el decoder ve `[BOS]` y debe predecir “ve”; en la 1 ve “ve” y debe predecir “.”; en la 2 ve “.” y
debe predecir `[EOS]`.

**Referencias múltiples:** en la prueba cada frase inglesa distinta se traduce **una vez** (10 286 frases) y BLEU la
compara con **todas** sus traducciones correctas.

### A.3 Los tres modelos → [[seq2seq]], [[mecanismo-de-atencion]], [[transformer]]

**Seq2Seq sin atención** (`Seq2SeqTorch(con_atencion=False)`):
```python
estados_codificador, ultimo_estado = self.codificador(empaquetado)          # GRU lee el inglés
salida_decodificador, _ = self.decodificador(embedding(destino), ultimo_estado)  # GRU escribe el español
return self.salida(salida_decodificador)                                     # Linear(256 → 8000)
```
| Pieza | Explicación |
|---|---|
| `pack_padded_sequence(..., largos, enforce_sorted=False)` | Le dice a la GRU dónde termina cada frase: así `ultimo_estado` es el estado en el **último token real**, no después de leer ceros |
| `ultimo_estado` | Un vector de 256 números que debe resumir **toda** la frase inglesa: el **cuello de botella** |
| El decoder arranca desde ese estado | Es todo lo que sabe de la frase de entrada |

**Seq2Seq + atención Bahdanau:** igual, pero en cada paso del decoder:
```python
consulta = self.W_q(salida_decodificador)[:, :, None, :]        # lo que el decoder "busca"   (lote, T, 1, d)
claves   = self.W_k(estados_codificador)[:, None, :, :]         # lo que ofrece cada palabra  (lote, 1, S, d)
puntajes = self.v(torch.tanh(consulta + claves)).squeeze(-1)    # e_ij = v·tanh(Wq s_i + Wk h_j)   (lote, T, S)
puntajes = puntajes.masked_fill(~mascara_fuente[:, None, :], -1e9)   # el relleno no recibe atención
pesos = torch.softmax(puntajes, dim=-1)                          # suman 1 sobre las palabras inglesas
contexto = torch.bmm(pesos, estados_codificador)                 # promedio ponderado de los estados
salida_decodificador = torch.tanh(self.combinar(torch.cat([salida_decodificador, contexto], dim=-1)))
```
| Pieza | Explicación |
|---|---|
| `[:, :, None, :]` + `[:, None, :, :]` | *Broadcasting*: suma cada paso del decoder (T) con cada palabra de la fuente (S) sin bucles |
| `masked_fill(..., -1e9)` | Un puntaje de −mil millones se vuelve 0 tras la softmax → el relleno no recibe atención |
| `torch.bmm(pesos, estados)` | Multiplicación de matrices por lote: el **vector de contexto**: “la parte de la frase inglesa que importa ahora” |
| “al estilo Luong” | La atención se calcula con la **salida** de la GRU y no con el estado anterior. Así la GRU del decoder corre **una sola vez** por lote (rápido) en vez de un bucle paso a paso en Python. La puntuación sí es la aditiva de Bahdanau |

**Transformer** (`TransformerTorch`): 3 bloques de encoder + 3 de decoder, 4 cabezas, $d$ = 256, FF 512.
- El encoder usa **auto-atención**: cada palabra inglesa mira a todas las demás ([[auto-atencion]]).
- El decoder usa auto-atención con **máscara causal** (la palabra 3 no puede mirar a la 4, que todavía no se generó) y
  **atención cruzada** al encoder en cada bloque ([[mascaras-de-atencion]]).
- No hay recurrencia: el orden lo da la [[codificacion-posicional]].

| Modelo | Parámetros | Tasa de aprendizaje |
|---|---|---|
| Seq2Seq | 6.94 M | 0.001 |
| + atención | 7.20 M (+4 %) | 0.001 |
| Transformer | 10.1 M | 0.0005 (la atención es más sensible a pasos grandes) |

La mayoría de los parámetros están en los embeddings y en la capa de salida (8 000 × 256 cada uno ≈ 2 M).

### A.4 Entrenamiento y evaluación
- Pérdida: `CrossEntropyLoss(ignore_index=0)` → las posiciones de relleno **no cuentan** en la pérdida.
- “Exactitud” = % de **piezas** acertadas con teacher forcing (no es la calidad de la traducción).
- **Traducción de verdad = [[decodificacion-voraz]]:** `traducir_voraz` empieza con `[BOS]`, pide la pieza más
  probable, la agrega y repite hasta `[EOS]` o 32 piezas. Se hace por lotes de 500 frases; las que ya terminaron se
  rellenan con `[PAD]`.
- **[[bleu]]** con `sacrebleu.corpus_bleu(hipotesis, referencias)`: compara n-gramas (1 a 4 palabras) con las
  referencias. **chrF** hace lo mismo con caracteres (más tolerante: “hablaba” y “hablaban” casi coinciden).

### Resultados
| Modelo | Épocas | Tiempo | Mejor val_loss | **BLEU** | chrF |
|---|---|---|---|---|---|
| Seq2Seq | 12 | 45 min | 2.52 | 21.1 | 41.7 |
| Seq2Seq + atención | 11 | 49 min | 2.07 | 34.3 | 56.2 |
| Transformer | 10 | 96 min | **1.67** | **42.7** | **62.6** |

**BLEU por longitud de la frase inglesa** (el gráfico clave de la práctica):

| Palabras | Frases | Seq2Seq | + atención | Transformer |
|---|---|---|---|---|
| 1–4 | 2 467 | 29.6 | 38.9 | 49.9 |
| 5–7 | 4 953 | 24.9 | 37.2 | 46.2 |
| 8–10 | 2 170 | 16.6 | 32.3 | 39.6 |
| 11–14 | 585 | 10.9 | 26.6 | 33.5 |
| 15+ | 111 | **7.1** | 22.4 | 27.1 |

Sin atención el BLEU se desploma con la longitud (cae a ¼). Es el **cuello de botella**: no se puede meter una frase
larga en 256 números. Con atención el decoder vuelve a mirar la frase en cada paso.

**Mapas de atención** (`mapas_atencion.png`, frase *“i don't think that tom will be able to finish the report by
tomorrow.”*):
- **Seq2Seq + atención:** diagonal casi perfecta (no↔don't, podrá↔able, terminar↔finish, informe↔report). **Nadie le
  enseñó qué palabra corresponde a cuál**: lo aprendió solo para bajar la pérdida.
- **Transformer:** más difuso (última capa, promedio de 4 cabezas; la alineación se reparte entre capas) y en esa frase
  **repite** *“el reporte para el reporte para…”*, un fallo típico de la decodificación voraz.

**Errores típicos:** palabras inventadas (*“el pan está llorado”*), frases fluidas pero ajenas a la fuente en el
Seq2Seq (*“me casas con mis amigos”*), repeticiones, y traducciones correctas que BLEU castiga (*“volveré a las 6:00”*).

---

## 3. Parte B — Transformers: inferencia textual (SNLI) → [[inferencia-textual]]

### B.1 Exploración
- `datasets.load_dataset("stanfordnlp/snli")`: 550 k pares de entrenamiento, 10 k de validación y 10 k de prueba.
  Cada par es una **premisa** (descripción de una foto) + una **hipótesis**, con etiqueta: **implicación** (si la premisa
  es cierta, la hipótesis también), **neutral** (no se puede saber) o **contradicción**.
- Etiqueta `-1` = los anotadores no se pusieron de acuerdo → se descartan (785 en train).
- **Submuestra de 100 000** pares de entrenamiento: por tiempo en CPU. Clases balanceadas (~33 % c/u).
- Premisas ~13 palabras, hipótesis ~7. Las de **implicación** son más cortas y comparten más palabras con la premisa
  (solapamiento 0.62 contra 0.45 en contradicción).
- **Palabras delatoras** en la hipótesis: *outdoors, someone, person* → implicación (generalizan); *friends, trying, for*
  → neutral (agregan información); *sleeping, no, cat, not* → contradicción.

**Línea base “solo hipótesis”:** `CountVectorizer(ngram_range=(1, 2), binary=True)` + `LogisticRegression` mirando
**solo la hipótesis** → **62.6 %** (el azar es 34 %). Es el famoso **sesgo de anotación** de SNLI: la gente que escribía
contradicciones usaba mucho “no” o “sleeping”. Un modelo puede sacar buena nota sin leer la premisa. Por eso se usa
esta línea base como **piso** y se analiza en qué pares la línea base falla.

### B.2 Preprocesamiento
| Paso | Código | Explicación |
|---|---|---|
| WordPiece | `models.WordPiece`, `WordPieceTrainer(vocab_size=10000)` | El algoritmo de BERT. Las continuaciones llevan `##`: *snowdrift* → `snow ##dr ##ift` |
| Normalizar | `BertNormalizer(lowercase=True)` + `BertPreTokenizer()` | Minúsculas y signos separados, como BERT *uncased* |
| Par en una secuencia | `TemplateProcessing(pair="[CLS] $A [SEP] $B:1 [SEP]:1")` | `[CLS] premisa [SEP] hipótesis [SEP]`; `:1` = segmento 1 para la hipótesis |
| Segmentos | `type_ids` → 0 premisa, 1 hipótesis | Un embedding extra le dice al modelo de qué frase es cada pieza |
| Largo 64 | `enable_truncation(64)` + `enable_padding(length=64)` | Media 26 piezas, percentil 99 = 50; se truncan 150 pares (0.15 %) |
| Máscara | `ids != 0` | La auto-atención no mira el relleno → [[mascaras-de-atencion]] |
| BERT | `AutoTokenizer.from_pretrained(...)` | BERT trae **su propio** WordPiece de 30 522 piezas: sus embeddings solo sirven con él |

### B.3 Modelos
| Modelo | Qué es | Clasifica con |
|---|---|---|
| **BiLSTM** | LSTM de 256 que lee hacia adelante + otra hacia atrás → [[rnn-bidireccional]] | Últimos estados de las 2 direcciones (512) → Dense(3) |
| **Transformer encoder** | Embedding + posición + segmento → 4 bloques de encoder (4 cabezas, $d$ 256, FF 512) | Vector de la posición `[CLS]` → Dense(3) |
| **BERT mini** | `google/bert_uncased_L-4_H-256_A-4`: los **mismos** tamaños, pero ya entrenado con libros y Wikipedia | Igual (`AutoModelForSequenceClassification(num_labels=3)`) → [[fine-tuning]] |

**¿Por qué `[CLS]`?** Es una pieza “vacía” al principio. Como en cada bloque atiende a todas las demás, al final su
vector resume el par entero. No hace falta promediar.

**¿Por qué solo encoder?** Hay que dar **una etiqueta**, no generar texto. El decoder solo hace falta para generar (parte A).

**BERT — el reporte de carga:** `UNEXPECTED` son las “cabezas” del preentrenamiento (adivinar palabras tapadas), que
no se usan. `MISSING classifier.*` es la capa nueva de 3 clases, que arranca al azar. Ambas cosas son normales.

**Entrenamiento de BERT** (`entrenar_bert`): AdamW (Adam con *weight decay* bien aplicado), tasa 1e-4, **calentamiento
lineal** el primer 10 % de los pasos y luego decaimiento lineal a 0 (`get_linear_schedule_with_warmup`). Los pesos
preentrenados son valiosos: pasos grandes al principio, cuando la capa nueva todavía es aleatoria, los arruinarían.
`autocast` / `GradScaler` (precisión mixta) solo se activan si hay GPU.

### B.4 Resultados
| Modelo | Épocas | Tiempo | **Accuracy** | F1 macro |
|---|---|---|---|---|
| Clase mayoritaria | — | — | 0.343 | — |
| Solo hipótesis | — | segundos | 0.626 | — |
| BiLSTM | 5 | 23 min | 0.657 | 0.655 |
| Transformer desde cero | 6 | 70 min | 0.706 | 0.703 |
| **BERT mini** | 2 | 25 min | **0.811** | **0.811** |

**Análisis por grupos** (exactitud en prueba):

| Grupo | BiLSTM | Transformer | BERT |
|---|---|---|---|
| Pares que “solo hipótesis” **falla** (3 679) | **0.34** | 0.46 | **0.67** |
| Pares que “solo hipótesis” acierta (6 145) | 0.85 | 0.85 | 0.90 |
| Hipótesis con negación (201) | 0.73 | 0.80 | 0.81 |
| Solapamiento alto (1 375) | 0.67 | 0.76 | 0.88 |
| Pares de más de 40 piezas (678) | 0.62 | 0.67 | 0.79 |

Lectura: en los pares “difíciles” (sin pista en la hipótesis) la BiLSTM acierta lo mismo que el azar: **no está
usando la premisa**, vive de los atajos. El Transformer algo mejor. BERT es el único que razona de verdad en muchos de
esos casos. La negación es “fácil” para todos porque en SNLI casi siempre significa contradicción (70 %).

**Matrices de confusión:** **Neutral** es la clase más difícil para todos (hay que notar información que **falta**).
Los errores de BERT a veces son discutibles incluso para una persona.

---

## 4. Fase 5 — Comparaciones

### RNN vs Seq2Seq con atención vs Transformers
| | RNN (Seq2Seq / BiLSTM) | + atención | Transformer |
|---|---|---|---|
| Cómo pasa la información | Todo por un vector final | El decoder consulta todos los estados del encoder | Todas las posiciones se consultan entre sí, en cada capa |
| Frases largas | Mal | Bien | Mejor |
| Paralelizable | No (paso a paso) | No | **Sí** (toda la secuencia a la vez) |
| Orden | Viene de la recurrencia | Igual | Hay que agregarlo (codificación posicional) |
| Tiempo/época en esta CPU | 4 min | 4.5 min | 10 min |
| Tatoeba BLEU | 21.1 | 34.3 | 42.7 |
| SNLI accuracy | 65.7 % | — | 70.6 % (81.1 % preentrenado) |

**Regla práctica:** hoy, para texto, Transformer **preentrenado** + *fine-tuning*. Entrenar desde cero solo si no hay
modelo preentrenado para tu idioma/tarea. La atención es la idea que hizo posible todo lo demás.

### Keras vs PyTorch
Esta vez solo PyTorch (motivo: tiempo en CPU tras los cortes de Colab). Lo aprendido:

| Aspecto | Keras | PyTorch |
|---|---|---|
| Atención | `layers.MultiHeadAttention`, máscaras automáticas con `mask_zero=True` | `nn.MultiheadAttention`; máscaras explícitas y **al revés**: `key_padding_mask=True` significa **ignorar** (por eso `~mascara`) |
| Bucle | `fit` + callbacks | A mano (más código, más control: el decoder voraz y los mapas de atención salen fácil) |
| Preentrenados | KerasNLP | **Hugging Face** nativo (BERT en 2 líneas) |
| Inicialización de `Embedding` | Uniforme ±0.05 | Normal(0, 1) — cuidado al multiplicar por √d |
| En la P5 (mismos modelos en los dos) | Menos código | Más rápido en GPU |

---

## 5. Resumen visual

```
Tatoeba (118 964 pares en→es)                          SNLI (550 k pares → 100 k; premisa + hipótesis, 3 clases)
  NFC + minúsculas, split por frase inglesa 80/10/10      descartar -1, split oficial, línea base solo-hipótesis 62.6 %
  BPE 8 000 por idioma, [BOS]/[EOS], máx 32 piezas        WordPiece 10 000, [CLS] P [SEP] H [SEP] + segmentos, 64 piezas
  teacher forcing, relleno al final + máscaras            relleno al final + máscara de atención
        │                                                        │
  ┌─────┼───────────────────────────┐              ┌─────────────┼──────────────────────┐
  GRU→GRU     GRU→GRU+Bahdanau   Transformer 3+3     BiLSTM   Transformer enc. ×4   BERT mini (preentrenado)
  BLEU 21.1   BLEU 34.3          BLEU 42.7           65.7 %   70.6 %                81.1 %
        Adam · clip 1 · early stopping (paciencia 2) · PyTorch en CPU · decodificación voraz · sacreBLEU
```

## 6. Preguntas que te pueden hacer

- **¿Qué es un Seq2Seq?** Dos redes: un **encoder** que lee la frase de entrada y un **decoder** que escribe la de
  salida palabra por palabra. Entrada y salida pueden tener distinto largo.
- **¿Qué problema resuelve la atención?** El cuello de botella: sin ella toda la frase pasa por un único vector. Con
  atención, en cada paso el decoder hace un promedio ponderado de todos los estados del encoder. BLEU en frases de 15+
  palabras: 7 → 22.
- **¿Bahdanau vs Luong?** Bahdanau puntúa con una mini red (`v·tanh(W_q s + W_k h)`, “aditiva”); Luong con un producto
  punto (“multiplicativa”). El Transformer usa producto punto escalado.
- **¿Qué es la auto-atención?** Atención de una secuencia **consigo misma**: cada palabra arma su representación mirando
  a todas las demás (“*it*” mira a “*the animal*”). Con Q, K, V: $\mathrm{softmax}(QK^\top/\sqrt{d_k})\,V$.
- **¿Para qué varias cabezas?** Cada cabeza puede mirar relaciones distintas (sintaxis, correferencia, posición) en
  paralelo; se concatenan.
- **¿Por qué el Transformer necesita codificación posicional?** La atención es un promedio: no sabe el orden. Sin
  posición, “el perro muerde al hombre” y “el hombre muerde al perro” serían iguales.
- **¿Qué hace la máscara causal?** Impide que el decoder mire palabras futuras al entrenar (con teacher forcing tiene la
  frase entera delante). Sin ella “copiaría” la respuesta.
- **¿Qué es teacher forcing?** Al entrenar, darle al decoder la palabra **correcta** anterior en vez de la que él
  predijo. Entrena rápido y en paralelo; al traducir hay que generar paso a paso.
- **¿Por qué subword y no palabras?** Vocabulario fijo y chico sin palabras desconocidas; las palabras raras se arman
  con trozos (*hablar + ía + mos*). Clave en español por la conjugación.
- **¿BPE vs WordPiece?** Los dos unen pares frecuentes. BPE une el par más **frecuente**; WordPiece el que más aumenta la
  **probabilidad** del texto (frecuencia del par / frecuencias de las partes). WordPiece marca continuaciones con `##`.
- **¿Qué mide BLEU?** Qué fracción de n-gramas (1–4 palabras) de la traducción aparecen en las referencias, con una
  penalización si es demasiado corta. 0–100. Más de 40 ya es una traducción comprensible y buena.
- **¿Por qué el Transformer repite palabras?** Decodificación voraz: siempre elige lo más probable y puede entrar en un
  bucle. *Beam search* o penalizar repeticiones lo atenúa.
- **¿Qué es SNLI y por qué la línea base solo-hipótesis?** Inferencia textual: ¿la premisa implica, contradice o es
  neutral respecto a la hipótesis? La línea base muestra que hay pistas en la hipótesis sola (62.6 %), así que 65 % no
  es “razonar”.
- **¿Por qué BERT gana tanto con la misma arquitectura?** Por el **preentrenamiento**: ya aprendió inglés con millones de
  frases. Solo hay que ajustarlo a la tarea ([[fine-tuning]] = [[transfer-learning]] para texto).
- **¿Por qué solo PyTorch?** Colab gratis cortó por límites de uso; en CPU, repetir en Keras duplicaba las 5 h.
- **¿Por qué no se usaron los 550 k pares de SNLI?** Tiempo: una época del Transformer con 100 k ya tardó 12 min en CPU.

## Conceptos usados en esta práctica
**Nuevos:** [[seq2seq]] · [[mecanismo-de-atencion]] · [[auto-atencion]] · [[transformer]] · [[codificacion-posicional]] ·
[[tokenizacion-subword]] · [[mascaras-de-atencion]] · [[teacher-forcing]] · [[decodificacion-voraz]] · [[bleu]] ·
[[inferencia-textual]] · [[rnn-bidireccional]] · [[fine-tuning]] · [[layer-norm-y-residuales]]

**Ya vistos:** [[tokenizacion]] · [[padding-de-secuencias]] · [[embeddings]] · [[red-neuronal-recurrente]] · [[lstm]] ·
[[gru]] · [[gradiente-desvaneciente]] · [[transfer-learning]] · [[clasificacion]] · [[train-test-split]] ·
[[conjunto-de-validacion]] · [[fuga-de-informacion]] · [[dropout]] · [[funcion-de-perdida]] · [[optimizador-adam]] ·
[[epocas-y-lotes]] · [[early-stopping]] · [[pytorch]] · [[tensorflow-keras]] · [[curvas-de-aprendizaje]] ·
[[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[sobreajuste]]
