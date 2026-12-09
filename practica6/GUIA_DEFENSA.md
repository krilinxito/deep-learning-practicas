---
titulo: Guía de defensa y revisión — Práctica 6
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica6
conceptos: [seq2seq, mecanismo-de-atencion, auto-atencion, transformer, codificacion-posicional, tokenizacion-subword, mascaras-de-atencion, teacher-forcing, decodificacion-voraz, bleu, inferencia-textual, rnn-bidireccional, fine-tuning, layer-norm-y-residuales, tokenizacion, padding-de-secuencias, embeddings, red-neuronal-recurrente, lstm, gru, gradiente-desvaneciente, transfer-learning, clasificacion, train-test-split, conjunto-de-validacion, fuga-de-informacion, dropout, funcion-de-perdida, optimizador-adam, epocas-y-lotes, early-stopping, pytorch, tensorflow-keras, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, regularizacion-l2, correlacion-de-pearson, fit-y-transform, division-por-grupos]
---

# Guía de defensa y revisión — Práctica 6: Seq2Seq y Transformers (Tatoeba y SNLI)

> **Referencias de esta práctica:**
> - [[practica6/GUIA_DUMMIES|Guía conceptual completa]] (teoría y narrativa en cristiano)
> - [[practica6/GUIA_CODIGO|Guía línea por línea completa]] (las 34 celdas de código)
> - Notebook ejecutable: `practica6_seq2seq_transformers.ipynb` (54 celdas: 20 Markdown + 34 código) · [Enlace Colab](https://colab.research.google.com/drive/1OiK0vL7sDElupSN7U9II69Ketie9GfU-)
> - Informe entregado: `informe/informe_practica6.pdf`

---

## La película completa en 1 minuto (para no memorizar nada)

La Práctica 6 cuenta **la evolución completa del NLP moderno en 4 capítulos**, probada en **2 tareas** (traducir inglés → español en **Tatoeba**, y detectar si dos frases se implican/contradicen en **SNLI**):
1. **Capítulo 1 — [[seq2seq|Seq2Seq]] básico (el teléfono descompuesto):** el codificador GRU lee toda la frase en inglés y trata de meterla entera en **un solo resumen de 256 números** (*cuello de botella*). En frases cortas (`1–4` palabras) zafa (BLEU `29.6`), pero en frases largas (`15+`) se desploma a **`7.1`** (−76 %).
2. **Capítulo 2 — [[mecanismo-de-atencion|Atención]] (poder volver a mirar el pizarrón):** agregando solo **`+3.8 %` de parámetros** (atención Bahdanau), el decodificador puede volver a consultar **todas** las palabras inglesas en cada paso. El BLEU salta de **`21.09 → 34.27`** (`+13.2` pts; en frases largas de `7.1 → 22.4`) y el mapa de atención dibuja una diagonal casi perfecta sin que nadie le enseñara alineaciones.
3. **Capítulo 3 — [[transformer|Transformer]] (todos miran a todos en paralelo):** tira la recurrencia paso a paso y usa [[auto-atencion]] multi-cabeza (`4` cabezas) + **[[codificacion-posicional|codificación posicional sinusoidal]]** (porque si no, perdería el orden) + **[[mascaras-de-atencion|máscaras]]** (padding para ignorar ceros y máscara causal triangular para no espiar el futuro durante *teacher forcing*). En Tatoeba sube otro escalón hasta **BLEU `42.69`** (`+8.4` pts).
4. **Capítulo 4 — Preentrenamiento + [[fine-tuning|fine-tuning]] (BERT mini en SNLI):**
   - Primero descubrimos una trampa real del dataset SNLI: un clasificador simple que **ni siquiera lee la premisa** ("solo hipótesis") ya saca **`62.55 %`** (frente al azar `34.28 %`) explotando palabras delatoras (*sleeping, no, cat*).
   - Nuestra **BiLSTM** apenas saca **`65.71 %`** — y en los `3 679` pares sin atajo cae al **`34.1 %` (azar puro!)**.
   - El **Transformer desde cero** sube a **`70.58 %`** (`45.9 %` en los difíciles).
   - **BERT mini** (exactamente las mismas `4` capas, `d=256`, `4` cabezas, pero preentrenado) llega a **`81.12 %`** (`66.8 %` en los difíciles) en solo **2 épocas** (`24.7 min`, un tercio del tiempo!).

---

## Ficha rápida para el formulario y mapa de navegación

### Qué llenar en el formulario impreso
| Campo del formulario | Qué escribir exactamente |
|---|---|
| **`DATASET SEQ2SEQ`** | **Tatoeba inglés → español** (`spa-eng.zip`, ManyThings/Anki; **118 964** pares crudos → **118 961** únicos tras normalizar; **102 904** frases inglesas distintas; **10 286** frases únicas en prueba con hasta 24 referencias) |
| **`DATASET TRANSFORMERS`** | **SNLI** (*Stanford Natural Language Inference*, `stanfordnlp/snli`; **550 152** train → **549 367** con consenso → submuestra de **100 000** train, **9 842** val y **9 824** prueba oficiales; 3 clases balanceadas) |

> [!NOTE] Si preguntan por el rótulo "(Tensorflow)" del criterio 3
> Toda la P6 está en **[[pytorch|PyTorch]] + Hugging Face** (`tokenizers` y `transformers`), documentado en Informe §1/§5 y Celda 54:
> 1. **Cómputo real:** Colab cortó la GPU gratuita tras ~2 h; en CPU local (i5-12600H, 12 hilos) los 6 modelos tardaron **~5 h 15 min** — duplicarlo en Keras pasaba de 10 h sin aportar conclusiones nuevas.
> 2. **Encaje técnico:** PyTorch + HF unifica limpiamente `pack_padded_sequence`, Bahdanau, Transformer Pre-LN con mapas de atención, `traducir_voraz` y *fine-tuning* nativo de BERT mini.
> 3. **Comparativa Keras vs PyTorch ya documentada:** en P5 + prueba previa en Colab donde descubrimos un bug real de escala (`nn.Embedding` inicia con `std=1.0` en PyTorch vs `±0.05` en Keras → al multiplicar por $\sqrt{256}=16$ ahogaba la señal posicional: `val_loss 2.26` vs `1.61`).

### Resumen cuantitativo de los 6 modelos (`salidas/resultados_prueba.csv`)
| Parte / Dataset | Modelo | Clase | Parámetros | Épocas | Tiempo CPU | Métrica principal | Secundaria |
|---|---|---|---:|---:|---:|---:|---:|
| **A · Tatoeba** | Seq2Seq (GRU) | `Seq2SeqTorch(False)` | `6 941 504` | 12 | `45.5 min` | **BLEU `21.09`** | chrF `41.68` |
| **A · Tatoeba** | Seq2Seq + atención | `Seq2SeqTorch(True)` | `7 204 160` | 11 | `49.1 min` | **BLEU `34.27`** | chrF `56.23` |
| **A · Tatoeba** | Transformer | `TransformerTorch()` | `10 106 688` | 10 | `96.3 min` | **BLEU `42.69`** | chrF `62.56` |
| **B · SNLI** | *Ref: Mayoritaria / Solo hipótesis* | — / `CountVectorizer+RegLog` | — | — | seg. | `0.3428` / **`0.6255`** | — |
| **B · SNLI** | BiLSTM | `BiLSTMTorch()` | `3 614 211` | 5 | `23.2 min` | **acc. `0.6571`** | F1 `0.6552` |
| **B · SNLI** | Transformer (desde cero) | `TransformerClasificadorTorch()` | `4 670 211` | 6 | `70.3 min` | **acc. `0.7058`** | F1 `0.7033` |
| **B · SNLI** | **BERT mini** (*fine-tuning*) | `BertClasificador()` | `11 171 331` | 2 | `24.7 min` | **acc. `0.8112`** | F1 `0.8111` |

### Tabla resumen de la rúbrica oficial (Práctica 6)
| # | Criterio de la rúbrica | Peso | Celdas del notebook | Sección del informe (`informe_practica6.pdf`) |
|---|---|---:|---|---|
| **1** | Selección y descripción del dataset | **20 %** | Celdas 1, 3, 7–8 (A) y 28–29 (B) | §1 |
| **2** | Fase de análisis y preprocesamiento | **20 %** | Celdas 9–16 (A) y 30–37 (B) | §2 |
| **3** | Implementación del modelo *(PyTorch + HF)* | **40 %** | Celdas 5–6, 18, 20, 23 (A) y 39, 41, 43 (B) | §3 |
| **4** | Resultados y análisis | **20 %** | Celdas 21, 23–27 (A), 44–49 (B), 51–54 | §4, §5 y §6 |

### Mapa rápido de navegación ("¿Dónde haces X?")
| Bloque | Si el docente pregunta "¿dónde...?" | Celda (Código #) | Clases / funciones clave | Salida |
|---|---|---|---|---|
| **Común** | Colab/local, `MODO_PRUEBA` (`PRACTICA6_PRUEBA`) y semillas | **Celda 3** (#1) | `SEMILLA = 42`, `dispositivo` | Crea `datos/`, `salidas/` |
| **Común** | Codificación posicional y bloques Transformer Pre-LN | **Celda 5** (#2) | `EmbeddingPosicionalTorch`, `BloqueCodificadorTorch`, `BloqueDecodificadorTorch` | — |
| **Común** | Recorte dinámico, bucle PyTorch + early stopping + caché `.pt` | **Celda 6** (#3) | `largo_real`, `lotes_pytorch`, `entrenar_pytorch`, `cargar_entrenado` | `modelo_*.pt`, `historial_*.csv` |
| **A · Tatoeba** | Descarga `spa-eng.zip`, longitudes, vocabulario | **Celdas 8–10** (#4–#6) | `tatoeba`, `traducciones_por_frase` | 3 histogramas |
| **A · Tatoeba** | Normalización NFC, split por frase inglesa y BPE `8 000` | **Celdas 13–14** (#7–#8) | `normalizar`, `conjunto_de_frase`, `entrenar_tokenizador_bpe` (`Metaspace`) | `tokenizador_bpe_*.json` |
| **A · Tatoeba** | *Teacher forcing*, padding `32`, 24 referencias y máscaras | **Celdas 15–16** (#9–#10) | `LARGO_MAXIMO = 32`, `rellenar`, `referencias_prueba`, máscaras | Gráfica máscaras |
| **A · Tatoeba** | `Seq2SeqTorch` (sin/con Bahdanau) y `TransformerTorch` | **Celda 18** (#11) | `Seq2SeqTorch(con_atencion)`, `TransformerTorch` | `6.94M` / `7.20M` / `10.11M` |
| **A · Tatoeba** | Entrenamiento, curvas, `traducir_voraz`, BLEU/chrF y mapas | **Celdas 20–26** (#12–#17) | `traducir_voraz`, `bleu_y_chrf`, `mapa_atencion` | `bleu_por_longitud.png`, `mapas_atencion.png` |
| **B · SNLI** | Carga SNLI, filtra `-1`, submuestra 100k y audita fugas | **Celdas 29–31** (#18–#20) | `TAMANO_TRAIN_SNLI = 100000`, `solapamiento` | 3 gráficos EDA |
| **B · SNLI** | Línea base "solo hipótesis" (`62.55 %`) | **Celda 33** (#21) | `CountVectorizer(1,2)`, `LogisticRegression` | `0.6255` vs `0.3428` |
| **B · SNLI** | WordPiece 10k, `[CLS] P [SEP] H [SEP]` y segmentos `0/1` | **Celdas 36–37** (#22–#23) | `tokenizador_snli`, `TemplateProcessing`, `LARGO_SNLI = 64` | `tokenizador_wordpiece_snli.json` |
| **B · SNLI** | `BiLSTMTorch`, `TransformerClasificadorTorch` y `BertClasificador` | **Celdas 39, 41, 43** (#24–#26) | `entrenar_bert` (`AdamW` + warmup 10 % + AMP) | `modelo_snli_*.pt` |
| **B · SNLI** | Curvas, matrices, análisis por subgrupos y tabla global | **Celdas 44–53** (#27–#34) | `snli_confusion.png`, `tiene_negacion`, `resultados_prueba.csv` | `comparacion_modelos.png` |

---

## 1. Selección y descripción del dataset (20 %)

### La idea en cristiano
- **Parte A — Tatoeba (`spa-eng.zip`):** **118 964** pares inglés → español (`102 904` frases inglesas únicas). Media de ~6 palabras (cabe en CPU), pero con cola hasta 47–49 palabras para que se note el derrumbe del Seq2Seq sin atención. **Detalle clave:** **12 448** frases inglesas tienen varias traducciones válidas (hasta **24** para *"I could kill you."* por tú/usted/vos) y el español tiene el doble de palabras únicas (`25 994` vs `13 163`) por la conjugación verbal.
- **Parte B — SNLI (`stanfordnlp/snli`):** pares `(premisa, hipótesis)` con 3 clases equilibradas (~33.3 %): `0 = Implicación`, `1 = Neutral`, `2 = Contradicción`. Primero quitamos etiqueta `-1` (sin consenso humano: `785` train, `158` val, `176` test → quedan `549 367 / 9 842 / 9 824`), y submuestreamos **`100 000`** pares en train para que corra en CPU, dejando intactas `val` (`9 842`) y `prueba` (`9 824`) oficiales (solo `8` premisas compartidas train/test).

> [!TIP] Cómo deducirlo si te quedas en blanco
> - **¿Por qué quitar `label == -1` en SNLI?** Si llega `-1` a `nn.CrossEntropyLoss`, se sale de `{0, 1, 2}` y explota con `IndexError`.
> - **¿Por qué en `MODO_PRUEBA` de Tatoeba muestreamos al azar y NO tomamos `pares[:4000]`?** Porque `spa.txt` viene ordenado de frases cortitas a largas: los primeros 4 000 son solo *"Go."*, *"Hi."*.

---

## 2. Fase de análisis y preprocesamiento (20 %)

### La idea en cristiano

#### A. Tatoeba (Celdas 9–16)
1. **Normalizar (`NFC` + minúsculas):** une tildes partidas (`a + ´ → á`) y elimina 3 duplicados (`118 964 → 118 961`).
2. **Split por frase inglesa (80/10/10):** todas las traducciones de una misma frase inglesa van al mismo split (`95 176 / 11 874 / 11 911`). Si partieras por fila, la misma frase inglesa caería en train y en test (**[[fuga-de-informacion]]**).
3. **[[tokenizacion-subword|BPE]] (`8 000` piezas por idioma, solo sobre `train`):** por la conjugación del español (`26 k` palabras), un diccionario por palabra llenaría todo de `[UNK]`. BPE corta en trozos frecuentes (`▁hablar + ía + mos`), usando `Metaspace` (`▁`) para reconstruir los espacios exactos al decodificar (`1.08` piezas/palabra EN, `1.18` ES).
4. **[[teacher-forcing|Teacher forcing]] y padding `32`:** `[PAD]=0, [UNK]=1, [BOS]=2, [EOS]=3` (solo descartamos `69` pares > 32 = `0.06 %`). Al desplazar 1 paso: `destino_entrada = [BOS] + ids_es`, `destino_salida = ids_es + [EOS]`.
5. **Referencias múltiples en test:** cada frase inglesa única (`10 286`) se traduce 1 vez y `sacrebleu` la compara contra **todas** sus traducciones válidas (hasta 24).

#### B. SNLI (Celdas 30–37 y 43)
1. **Desenmascarar atajos del dataset (Celda 33):** las hipótesis de Implicación son más cortas (`6.63` vs `8.28`) y repiten más palabras de la premisa (`0.622` vs `0.453`); palabras como *sleeping* (`0.86`), *no* (`0.85`), *cat* (`0.82`) delatan Contradicción. Por eso un simple `CountVectorizer(1,2) + LogisticRegression` que **solo mira la hipótesis** ya saca **`62.55 %`** (piso real a batir).
2. **WordPiece `10 000`** (solo con train, continuaciones con `##`: `snow + ##dr + ##ift`) + `TemplateProcessing` formando **`[CLS] premisa [SEP] hipótesis [SEP]`** con `type_ids` (`0` para premisa, `1` para hipótesis) y padding a **`LARGO_SNLI = 64`** (p99 = 50, trunca solo `0.15 %`).
3. **BERT mini usa SU propio tokenizador (`30 522` piezas):** pasarle IDs de nuestro WordPiece 10k apuntaría a palabras aleatorias en su tabla preentrenada y colapsaría.

> [!TIP] ¿Por qué aquí el padding es al FINAL (*post-padding*) y en P5 era al INICIO (*pre-padding*)?
> En P5 leíamos el último paso sin empaquetar ni enmascarar. Aquí usamos `pack_padded_sequence` (en GRU/BiLSTM) y máscaras explícitas (`fuente != 0`, `tokens != 0`) en atención y pérdida, así los ceros del final se ignoran exacto y además **`largo_real` recorta el padding sobrante en cada lote** acelerando **2–3×** en CPU sin cambiar ni un decimal.

---

## 3. Implementación del modelo — PyTorch + Hugging Face (40 %)

### Las 4 piezas que hacen que el Transformer funcione (Celdas 5–6)
1. **Codificación posicional sinusoidal (`register_buffer`):** como la auto-atención mira todas las palabras a la vez sin orden, sumamos ondas `sin`/`cos` fijas (sin parámetros entrenables) para marcar la posición de cada palabra.
2. **El fix real de `nn.Embedding` con $\sqrt{d}$:** al multiplicar embeddings por $\sqrt{256} = 16$, la inicialización por defecto de PyTorch ($\sigma=1$) los dejaba en `±16`, **ahogando** la señal posicional (`±1`) → en Colab `val_loss` se trababa en `2.26`. Al iniciar con `std = dimension ** -0.5`, `emb * √d` queda en `±1` y `val_loss` bajó a **`1.67`**.
3. **Pre-LN (`BloqueCodificadorTorch` / `BloqueDecodificadorTorch`):** `LayerNorm` va **antes** de cada subcapa (`x + drop(sub(norma(x)))`) + `LayerNorm` final → autopista limpia para gradientes, entrena estable sin *warmup* delicado.
4. **Las dos máscaras:**
   - **Padding (`key_padding_mask=~mascara`):** en PyTorch `True` = *ignorar* (al revés de `tokens != 0` y de Hugging Face!). Sin `~` ignora las palabras reales y atiende solo al `[PAD]`.
   - **Causal (`torch.triu(..., diagonal=1)`):** tapa todo lo que esté a la derecha de la diagonal (`j > i`) para que el decoder no espíe la palabra siguiente durante *teacher forcing*.

### Los 6 modelos en dos líneas cada uno (Celdas 18, 23, 39, 43)
- **Tatoeba (`d=256`, `vocab=8000`, lote `256`, paciencia `2`):**
  1. `Seq2SeqTorch(False)` (`6.94 M`, `lr=1e-3`): GRU empaquetada → único vector `ultimo_estado` → decoder GRU.
  2. `Seq2SeqTorch(True)` (`7.20 M`, `+3.8 %`): igual + **atención aditiva de Bahdanau** ($v^\top \tanh(W_q s_i + W_k h_j)$), colocada sobre la salida de la GRU del decoder (estilo Luong) para vectorizarla de golpe con `torch.bmm` en vez de bucle paso a paso; `[PAD]` tapado con `masked_fill(..., -1e9)`.
  3. `TransformerTorch()` (`10.11 M`, `lr=5e-4`): 3 bloques encoder + 3 decoder Pre-LN (`4` cabezas, FF `512`).
  - **Inferencia (`traducir_voraz`, Celda 23):** arranca con `[BOS]`, elige `argmax` paso a paso, congela con `[PAD]` las filas que ya sacaron `[EOS]` (`terminada`) y frena cuando `terminada.all()`.
- **SNLI (solo encoder, salida de 3 clases):**
  4. `BiLSTMTorch` (`3.61 M`, `lr=1e-3`): BiLSTM empaquetada → concatena ida + vuelta (`torch.cat([h[0], h[1]], dim=1)` = `512`) → `Linear(512, 3)`.
  5. `TransformerClasificadorTorch` (`4.67 M`, `lr=5e-4`): `EmbeddingPosicionalTorch(..., con_segmentos=True)` → 4 bloques encoder bidireccionales → clasifica desde **`[CLS]` (`x[:, 0, :]`)**.
  6. `BertClasificador` (`11.17 M`): `google/bert_uncased_L-4_H-256_A-4` (mismas `4` capas / `256` / `4` cabezas; los `11.2 M` vs `4.7 M` vienen casi todos del vocabulario `30 522 × 256 ≈ 7.8 M`). Avisos `UNEXPECTED`/`MISSING` son normales (cambia cabeza MLM por cabeza `256→3`). Entrenado solo **2 épocas**, `AdamW(lr=1e-4, weight_decay=0.01)` + **`get_linear_schedule_with_warmup` (10 % warmup por lote)** para evitar **olvido catastrófico** + AMP en GPU.

### Código clave y trampas en vivo
```python
# Celda 5 (#2) — Fix de escala + máscaras
nn.init.normal_(self.embedding.weight, mean=0.0, std=dimension ** -0.5)
h, _ = self.atencion(h, h, h, key_padding_mask=~mascara, need_weights=False)
futuro = torch.triu(torch.ones(pasos, pasos, dtype=torch.bool, device=x.device), diagonal=1)

# Celda 6 (#3) — Pérdida: ignore_index=0 SOLO en traducción (en SNLI 0 es Implicación!)
funcion_perdida = nn.CrossEntropyLoss(ignore_index=0) if tarea == "traduccion" else nn.CrossEntropyLoss()

# Celda 18 (#11) — Atención Bahdanau vectorizada
puntajes = self.v(torch.tanh(consulta + claves)).squeeze(-1)
puntajes = puntajes.masked_fill(~mascara_fuente[:, None, :], -1e9)
contexto = torch.bmm(torch.softmax(puntajes, dim=-1), estados_codificador)
```
- **Quitar `attn_mask=futuro`:** hace trampa mirando el futuro en entrenamiento (`loss → 0`) y colapsa en `traducir_voraz`.
- **Quitar `~` en `key_padding_mask`:** atiende solo al `[PAD]` (o saca `NaN`).
- **Poner `CABEZAS = 5`:** `AssertionError` (`256` debe ser divisible entre `num_heads`).
- **Subir `lr` de BERT a `0.01`:** olvido catastrófico → colapsa al azar (`~33 %`).
- **Usar `x[:, -1, :]` en `TransformerClasificadorTorch`:** por el post-padding leería `[PAD]` en vez de `[CLS]` (`x[:, 0, :]`).

---

## 4. Resultados y análisis (20 %)

### Parte A — Tatoeba: cómo la atención mata al cuello de botella
| Palabras EN | Frases | Seq2Seq | Seq2Seq + atención | Transformer |
|---|---:|---:|---:|---:|
| `1–4` | `2 467` | `29.6` | `38.9` | **`49.9`** |
| `5–7` | `4 953` | `24.9` | `37.2` | **`46.2`** |
| `8–10` | `2 170` | `16.6` | `32.3` | **`39.6`** |
| `11–14` | `585` | `10.9` | `26.6` | **`33.5`** |
| `15–100` | `111` | **`7.1`** (−76 %) | `22.4` (−42 %) | **`27.1`** (−46 %) |

- **Mapas de atención (Celda 26, *"i don't think that tom will be able to finish the report by tomorrow."*):** Bahdanau dibuja una diagonal nítida (*no↔don't*, *podrá↔able*, *terminar↔finish*, *informe↔report*); en Transformer la última capa (`decodificador[-1]`, promedio de 4 cabezas) se ve más difusa porque la alineación se reparte entre capas/cabezas, y la [[decodificacion-voraz]] produce el fallo típico de repetición (*"el reporte para el reporte para..."* — mitigable con *beam search* o penalización de repeticiones).
- También reportamos **chrF** (`41.68 → 56.23 → 62.56`) porque BLEU castiga traducciones válidas con sinónimos (*"volveré a las 6:00"* vs *"vuelvo a las seis y media"*).

### Parte B — SNLI: quién razona de verdad y quién hace trampa (Celda 47)
| Subgrupo en prueba (`9 824` pares) | Pares | BiLSTM | Transformer | BERT mini |
|---|---:|---:|---:|---:|
| **`solo hipótesis acierta == False`** *(difíciles, sin atajo)* | `3 679` | **`0.341`** *(azar)* | `0.459` | **`0.668`** |
| `solo hipótesis acierta == True` *(con atajo)* | `6 145` | `0.846` | `0.854` | `0.897` |
| `negacion == True` *(69.7 % contradicción)* | `201` | `0.731` | `0.796` | `0.811` |
| `solapamiento alto >= 0.8` | `1 375` | `0.666` | `0.759` | `0.881` |
| `largo > 40` piezas | `678` | `0.624` | `0.667` | `0.791` |

- **Neutral** es la clase más difícil en los 3 (F1 `0.647 / 0.664 / 0.766`: exige notar información *ausente*). Errores graves Implicación ↔ Contradicción caen de **`703` (BiLSTM) → `542` (Transformer) → `177` (BERT)**. BERT acierta **`2 087`** pares que BiLSTM falla (vs `573` al revés); sus fallos residuales requieren conocimiento del mundo (*"Marco Polo"* como juego de pileta) o jerga (*gal/snug*).
- **Conclusión práctica:** en NLP moderno manda **Transformer preentrenado + *fine-tuning***; entrenar desde cero solo conviene si no existe modelo preentrenado para el dominio. Mejoras: *beam search*, usar los `549 k` pares completos de SNLI en GPU y *fine-tuning* de MarianMT en traducción.

---

## 5. Banco rápido de preguntas trampa y tip de ejecución en vivo

1. **¿Por qué PyTorch si el formulario dice `(Tensorflow)`?** → Colab cortó tras ~2 h y en CPU los 6 modelos ya tomaron `5 h 15 min`; PyTorch + HF unifica todo, y la comparativa con Keras se documentó en P5 y en el bug de escala de embeddings (Informe §5).
2. **¿Por qué Seq2Seq se hunde de `29.6` a `7.1` en 15+ palabras?** → Cuello de botella: comprimir toda la frase en 256 números; Bahdanau consulta toda la fuente en cada paso y salta a `22.4` con solo `+3.8 %` de pesos.
3. **¿Por qué dices Bahdanau si usa la salida del decoder?** → La función de puntaje es **aditiva de Bahdanau** ($v^\top\tanh(W_q s_i + W_k h_j)$); colocarla tras la GRU del decoder (estilo Luong) permite vectorizar en paralelo sin bucle Python.
4. **¿Qué hace `~` en `key_padding_mask=~mascara`?** → PyTorch ignora donde hay `True`, al revés de `tokens != 0`. Quitar `~` ignora las palabras reales y mira solo el padding.
5. **¿Por qué reinicializar `nn.Embedding` con `std=dimension ** -0.5`?** → Porque `emb * √256` con $\sigma=1$ dejaba los embeddings en `±16` tapando la codificación posicional (`±1`). Con $d^{-1/2}$ quedan en `±1` (`val_loss 2.26 → 1.67`).
6. **¿Teacher forcing vs decodificación voraz?** → Entrenando el decoder ve la palabra real anterior en paralelo (con máscara causal); en inferencia elige `argmax` paso a paso y un error puede realimentarse en bucles repetitivos.
7. **¿Por qué BPE (`8k`) y WordPiece (`10k`) en vez de palabras completas?** → Por la riqueza morfológica del español (`26k` vs `13k`), cortando palabras raras en morfemas frecuentes sin llenar todo de `[UNK]`.
8. **¿Por qué `65.7 %` de BiLSTM en SNLI es pobre?** → Porque "solo hipótesis" (sin leer la premisa) ya saca `62.6 %`; en los `3 679` pares sin atajo, BiLSTM saca `34.1 %` (azar puro).
9. **¿Por qué BERT mini (mismas 4/256/4) gana `+10.5` pts en 2 épocas y tiene `11.2 M` vs `4.7 M` params?** → Gana por el preentrenamiento (MLM en libros/Wikipedia); el salto de parámetros viene casi entero de su vocabulario de `30 522` piezas (`~7.8 M` en embeddings) vs `10 000`.
10. **¿Por qué `AdamW`, `lr=1e-4` y warmup 10 % en BERT?** → Protege los pesos preentrenados contra el **olvido catastrófico** mientras se acomoda la cabeza clasificadora aleatoria nueva.

### Tip de supervivencia en vivo (< 2 s sin reentrenar 5 horas)
Con `salidas/` presente, `ya_entrenado(...)` recarga los 6 `.pt` al instante. Para traducir una frase nueva o probar SNLI con BERT en vivo (`< 2 s`):
```python
# Traducción en vivo con los 3 modelos guardados
frase = normalizar("I don't think he will come tomorrow.")
fuente = np.array([tokenizador_en.encode(frase).ids], dtype="int64")
for nombre in MODELOS_TRADUCCION:
    m = crear_modelo_traduccion(nombre)
    cargar_entrenado(m, "tatoeba", nombre, "PyTorch")
    print(f"{nombre:20s} ->", traducir_voraz(m, fuente)[0])

# Inferencia SNLI en vivo con BERT mini guardado
bert = BertClasificador()
cargar_entrenado(bert, "snli", "BERT preentrenado", "PyTorch")
enc = tokenizador_bert(["A dog is running through the snow."], ["An animal is sleeping on a sofa."],
                       padding="max_length", truncation=True, max_length=LARGO_SNLI, return_tensors="np")
pred = predecir_clases(bert, [enc["input_ids"], enc["token_type_ids"], enc["attention_mask"]])[0]
print("SNLI BERT ->", NOMBRES_CLASES_SNLI[pred])
```
- Para probar otra frase en `mapa_atencion` (Celda 26): cambia `frase_ejemplo` y corre esa celda (`< 1 s`). Para demo técnica completa rápida: `PRACTICA6_PRUEBA=1` (1 época recortada, sin pisar checkpoints reales).
