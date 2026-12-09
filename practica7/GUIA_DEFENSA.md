---
titulo: Guía de defensa y revisión — Práctica 7
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica7
conceptos: [explicabilidad, grad-cam, gradientes-integrados, attention-rollout, lime, shap, tf-idf, arbol-de-decision, random-forest, xgboost, sesgo-y-equidad, roc-auc, batch-normalization, aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, train-test-split, conjunto-de-validacion, fuga-de-informacion, fit-y-transform, sobreajuste, pesos-de-clase, metricas-de-clasificacion, matriz-de-confusion, correlacion-de-pearson, histograma-y-boxplot, valores-faltantes, one-hot-encoding, estandarizacion-z-score, imagenes-como-datos, pipeline, series-de-tiempo, tokenizacion, padding-de-secuencias, tokenizacion-subword, column-transformer, red-neuronal, mlp, funciones-de-activacion, descenso-del-gradiente, optimizador-adam, funcion-de-perdida, epocas-y-lotes, curvas-de-aprendizaje, regularizacion-l2, dropout, early-stopping, cnn, convolucion, kernel-filtro, mapa-de-caracteristicas, max-pooling, padding-y-stride, aumento-de-datos, transfer-learning, red-neuronal-recurrente, lstm, gradiente-desvaneciente, embeddings, rnn-bidireccional, mecanismo-de-atencion, auto-atencion, transformer, mascaras-de-atencion, layer-norm-y-residuales, fine-tuning, pytorch, orden-de-ejes-nchw-nhwc]
---

# Guía de defensa y revisión — Práctica 7: Explicabilidad de la IA (XAI) en 4 dominios

> **Referencias de esta práctica:**
> - [[practica7/GUIA_DUMMIES|Guía conceptual completa]] (teoría en cristiano y tablas completas)
> - [[practica7/GUIA_CODIGO|Guía línea por línea completa]] (las 48 celdas de código)
> - Notebook ejecutable: `practica7_explicabilidad.ipynb` (96 celdas: 48 Markdown + 48 código)
> - Informe entregado: `informe/informe_practica7.pdf` (3 páginas)

---

## La película completa en 1 minuto (para no memorizar nada)

En las Prácticas 1–6 aprendimos a hacer modelos que **acierten**. En la Práctica 7 hacemos la pregunta de adulto responsable: **¿están acertando por las razones correctas, o están haciendo trampa?** Para responderlo auditamos **11 modelos** en **4 dominios** usando un **"detector de mentiras" común** (`prueba_de_borrado`: si borras lo que el explicador dice que es clave, la confianza del modelo debe desplomarse mucho más que borrando al azar):

1. **Visión (CIFAR-10 — CNN con BatchNorm + GAP vs MLP):**
   - **El truco XAI:** **[[grad-cam|Grad-CAM]]** pinta un mapa de calor de qué zona encendió los últimos mapas `8×8` de la CNN (y con GAP coincide exacto con CAM).
   - **El hallazgo:** la CNN saca **`83.9 %`** con 6× menos pesos que el MLP (`52.2 %`). Al **tapar el centro** `16×16`, animales centrados colapsan (`perro 0.676 → 0.065`), pero **`pájaro` (`0.758`) y `avión` (`0.719`) resisten** usando el cielo/fondo! Y en `32×32`, borrar píxeles dispersos al azar mete ruido *sal y pimienta* que rompe los filtros `3×3` más que un parche compacto de Grad-CAM (`0.83×`) → lección real sobre baja resolución.
2. **Series médicas (ECG5000 — BiLSTM + Atención vs RF/RegLog):**
   - **El reto clínico:** en 5 clases gana RF (`95.1 %`), pero en lo que salva vidas (**anormal vs normal**), nuestra **BiLSTM + atención con pesos de clase** logra **`99.0 %` sensibilidad** (solo **3 falsos normales de 312**), y auditar esos 3 revela que una regla simple `P(Normal) < 0.70` atrapa 2 de 3 sin reentrenar!
   - **El hallazgo XAI:** **[[gradientes-integrados|Gradientes Integrados]] (`9.92×` azar)** y **Oclusión (`8.68×`)** aplastan a la **Atención interna (`3.08×`)** → la atención NO equivale a importancia causal.
3. **Texto biomédico (PubMed 20k RCT — BERT mini vs TF-IDF + RegLog):**
   - **El atajo previo:** un árbol que **no lee ni una palabra** (solo posición de la frase en el resumen) ya saca **`69.41 %`**; TF-IDF (`82.28 %`) y BERT mini (`83.95 %`) lo superan claro.
   - **El hallazgo XAI (*"Attention is not explanation"*):** borrar las 3 palabras top de **[[lime|LIME]] (`8.77×` azar)** casi duplica a **Atención `[CLS]` (`4.92×`)** y supera a ***[[attention-rollout|Attention Rollout]]* (`5.43×`)**.
4. **Tabular y equidad (Adult Census — Árbol prof. 4, RegLog, RF, XGBoost):**
   - **El hallazgo XAI:** **[[shap|TreeSHAP]] (`6.43×`)** aplasta a **LIME (`2.90×`)** porque sigue los cortes exactos de XGBoost (`aditividad 1.24e-5`), mientras LIME se pierde entre 91 columnas one-hot.
   - **El golpe de equidad:** aunque `sexo` es 9.º globalmente, en el **contrafactual** una mujer real que gana `>50K` pasa de **`0.342` (`<=50K`) a `0.607` (`>50K`)** cambiando solo `sexo → Male`. Y entrenar un **XGBoost "ciego"** borrando `sexo` y `raza` **NO elimina el sesgo** (brecha TPR `6.8 → 6.4 pp`) porque el modelo lo esconde en **proxies** (`estado_civil` salta `0.878 → 1.004`, y `relacion = Husband/Wife` delata el sexo al 99.9 %).

---

## Ficha rápida para el formulario y mapa de navegación

### Qué llenar en el formulario impreso (4 campos de datasets)
| Campo del formulario impreso | Qué anotar exactamente | Detalle clave |
|---|---|---|
| `DATASET VISIÓN POR COMPUTADORA:` | **CIFAR-10** | 60 000 fotos RGB `32×32×3` (`50k/10k`), 10 clases balanceadas |
| `DATASET SERIES TEMPORALES:` | **ECG5000** (PhysioNet BIDMC CHF) | 5 000 latidos × 140 instantes, 5 clases con desbalance severo (`0.5 %` `UB`) |
| `DATASET TEXTO:` | **PubMed 20k RCT** | 240 387 frases (20 000 resúmenes: `180 040 / 30 212 / 30 135`), 5 secciones |
| `DATASET SECUENCIA:` | **Adult Census Income** *(datos tabulares)* | 48 842 registros (`32 561 / 16 281`), clasificación binaria `>50K` |

> [!WARNING] Nota sobre `DATASET SECUENCIA:` en el formulario impreso
> En el formulario y en `PRACTICA7.docx` la 4.ª categoría aparece por errata titulada **"Secuencia"**, pero dentro de esa misma tabla lista 4 datasets tabulares (*Titanic*, **Adult Census Income**, *Lending Club*, *Heart Disease*) y la Fase 3 pide explícitamente Árboles / Random Forest / XGBoost. Escribe **`Adult Census Income (datos tabulares)`**.

> [!NOTE] Nota sobre frameworks (`Pytorch y Tensorflow` en el criterio 3)
> La comparativa Keras vs PyTorch ya se hizo en P3–P5. Aquí entrenamos **11 modelos** en **[[pytorch|PyTorch]]** (MLP, CNN, BiLSTM+Atención, BERT mini — ideal para `autograd.grad` en Grad-CAM/IG y cabezas `eager`) + **scikit-learn / [[xgboost|XGBoost]]** (`< 1.2 s`, `ColumnTransformer` sin fuga y `shap.TreeExplainer` exacto) + **SHAP** y **LIME** (`56.69 min` CPU en total).

### Tabla resumen de la rúbrica oficial (Práctica 7)
| # | Criterio de la rúbrica | Peso | Celdas del notebook | Informe (`informe_practica7.pdf`) |
|---|---|---|---|---|
| **1** | Selección y descripción del dataset | **20 %** | A: 7 (#3) · B: 28–29 (#13–#14) · C: 49 (#24) · D: 70 (#35) | §1 (Tabla 1) |
| **2** | Fase de análisis y preprocesamiento | **20 %** | Común: 3, 5 · A: 9, 12 · B: 32 · C: 50, 52, 55 · D: 71, 74 | §1 y §2 |
| **3** | Implementación del modelo *(PyTorch + sklearn/XGBoost + XAI)* | **40 %** | Común: 5 · A: 14, 16, 19, 21, 23, 25 · B: 34, 36, 39–46 · C: 57–67 · D: 76–90 | §2 |
| **4** | Resultados y análisis | **20 %** | A: 17, 21–25 · B: 37, 42–46 · C: 52, 57, 61–67 · D: 78–90 · E: 93–96 | §3, §4 y §5 |

### Mapa rápido de navegación ("¿Dónde haces X?")
| Dominio | Si el profesor pregunta "¿dónde...?" | Celda (#) | Clases / funciones clave | Salida |
|---|---|---|---|---|
| **0. Común** | Semillas, `MODO_PRUEBA`, `entrenar_pytorch`, `prueba_de_borrado` | **3, 5** (#1–#2) | `SEMILLA = 42`, `metricas`, `prueba_de_borrado` | `modelo_*.pt`, `historial_*.csv` |
| **A. Visión** | CIFAR-10, sesgo de bordes, NCHW + aumento, `MLPCifar`/`CNNCifar` | **7, 9, 12, 14–17** (#3–#8) | `preparar_imagenes`, `aumentar_imagenes`, `CNNCifar.mapas_y_logits` | `modelo_cifar_*.pt` |
| **A. Visión** | `grad_cam`, `mapa_de_gradientes`, tapar centro/borde, fidelidad | **19, 21, 23, 25** (#9–#12) | `grad_cam`, `mascara_centro`, `borrar_pixeles` | `gradcam_*.png`, `cifar_tapar_centro.png` |
| **B. Series** | ECG5000, split 70/15/15, pesos, RegLog/RF/`BiLSTMAtencion` | **28–37** (#13–#18) | `pesos_clase_ecg`, `BiLSTMAtencion.logits_y_atencion` | `ecg_clases.png`, `modelo_ecg_*.pt` |
| **B. Series** | IG (+ completitud), Oclusión, Atención, 3 falsos normales, fidelidad | **39–46** (#19–#23) | `gradientes_integrados`, `oclusion`, `falsos_normales` | `ecg_explicaciones.png` |
| **C. Texto** | PubMed, árbol "solo posición" (`69.41 %`), TF-IDF, BERT mini `eager` | **49–61** (#24–#31) | `arbol_posicion`, `TfidfVectorizer`, `modelo_bert`, `recortar_lote` | `modelo_pubmed_BERT_mini.pt` |
| **C. Texto** | Atención `[CLS]`, *Rollout*, 16 cabezas, LIME y fidelidad | **63, 65, 67** (#32–#34) | `palabras_de_bert`, `atencion_por_palabra`, `lime_por_palabra` | `pubmed_explicaciones.png` |
| **D. Tabular** | Adult, auditoría `?`/sexo/proxies, `ColumnTransformer` (91 cols) | **70, 71, 74** (#35–#37) | `preparar_adult`, `transformador_arboles`, `columna_original` | — |
| **D. Tabular** | 4 modelos, TreeSHAP + aditividad, contrafactual, LIME, "ciego", fidelidad | **76–90** (#38–#46) | `explicador_shap`, `persona_cambiada`, `modelo_ciego`, `comparacion_sexo` | `shap_*.png`, `adult_sesgo_sexo.png` |
| **E. Global** | Tablas y gráficas consolidadas (11 modelos + fidelidad 4 dominios) | **93, 95** (#47–#48) | `tabla_resultados`, `tabla_fidelidad`, `veces_mejor_que_azar` | `resultados_prueba.csv`, `fidelidad_*.csv` |

---

## 1. Selección y descripción del dataset (20 %)

### Los 4 datasets y por qué cada uno trae un riesgo real para XAI
- **A. CIFAR-10 (Visión):** `50k/10k` fotos RGB `32×32×3`, 10 clases balanceadas → laboratorio ideal para ver si la CNN mira el objeto o el fondo (cielo/agua/pasto).
- **B. ECG5000 (Series médicas):** `5 000` latidos × `140` instantes (paciente `chf07`, PhysioNet), `0` nulos, ya normalizados (`media 0.0`, `std 0.996` → `0` = línea plana). Desbalance severo: `Normal` (`58.4 %`), `R-on-T` (`35.3 %`), `SP` (`3.9 %`), `PVC` (`1.9 %`), `UB` (**`0.5 %`**, solo 24 latidos). Unimos `TRAIN` (500) + `TEST` (4 500) con `np.vstack` para re-dividir 70/15/15 (si no, `UB` solo tendría 2 ejemplos en train!) y restamos `1` (`1..5 → 0..4` para PyTorch).
- **C. PubMed 20k RCT (Texto biomédico):** `180 040 / 30 212 / 30 135` frases de `20 000` resúmenes (división oficial por resumen = cero fuga), 5 secciones (`METHODS` 33 %, `RESULTS` 32.2 %, `CONCLUSIONS` 15.1 %, `BACKGROUND` 12.1 %, `OBJECTIVE` 7.7 %). Jerga clínica verificable + riesgo de atajo por posición de frase.
- **D. Adult Census Income (Tabular y equidad):** `32 561 / 16 281` personas, 14 atributos, etiqueta `>50K` (`24.1 %` train / `23.6 %` test). Trae sesgos históricos por sexo/raza y variables *proxy*. **Dos trampas de lectura en Celda 70:** `skipinitialspace=True` + `na_values="?"` (espacios y `?` en el CSV) y `.str.rstrip(".")` en `adult.test` (las etiquetas de test traen punto `">50K."`; sin quitarlo daría `0 %` positivos en test!).

---

## 2. Fase de análisis y preprocesamiento (20 %)

### Qué descubrió el EDA y qué "valor neutro" eligió cada dominio
- **A. CIFAR-10 (Celdas 9, 12):** marco de 4 px en bordes delata la clase (`barco` `B-R=+0.091`, `avión` `+0.076` azulados; `rana` `B-R=-0.103`, `ciervo` `G-B=+0.090` verdosos). Split 90/10 (`45k/5k`), `/ 255` + Z-score por canal (media `[0.491, 0.482, 0.447]`, std `[0.247, 0.243, 0.262]` → **`0` = gris medio neutro**), NCHW, y aumento solo en train de CNN (`flip(3)` + `F.pad(..., mode="reflect")` + recorte `32×32`).
- **B. ECG5000 (Celdas 29, 32):** split estratificado 70/15/15 (`3 500 / 750 / 750`; `UB`: `17/4/3`). **Valor neutro = `0`** (línea plana). [[pesos-de-clase]] inversos `N / (5 * conteo)`: `Normal 0.34`, `R-on-T 0.57`, `SP 5.15`, `PVC 10.45`, **`UB 41.18`**.
- **C. PubMed (Celdas 50, 52, 55):** árbol "solo posición" saca **`69.41 %`** sin leer texto. TF-IDF uni+bigramas (`min_df=3`, `sublinear_tf=True`, `190 137` términos solo en train); WordPiece de BERT a `LARGO_BERT = 64` (solo trunca `7.85 %`), muestreo `60k` train / `5k` val en CPU y evaluación siempre sobre las **`30 135`** de prueba completas.
- **D. Adult (Celdas 71, 74):** faltantes `?` → `"Desconocido"`; se borran `fnlwgt` (peso muestral) y `educacion` (100 % redundante con `anios_educacion`). Desigualdad histórica: `>50K` en `30.6 %` hombres vs `10.9 %` mujeres; **`13 192 / 13 193` `Husband` son hombres y `1 566 / 1 568` `Wife` son mujeres** (proxy brutal). Split 85/15 (`27 676 / 4 885` + `16 281` test); `ColumnTransformer` solo en train → **91 columnas** (5 passthrough + 7 one-hot; `StandardScaler` solo en RegLog) + diccionario `columna_original` para reagrupar las 91 columnas en los **12 atributos** legibles.

---

## 3. Implementación de los 11 modelos y técnicas XAI (40 %)

### Los 6 métodos XAI explicados con analogías (para no memorizar)
1. **[[grad-cam|Grad-CAM]] (Visión, Celda 19):** pregunta a los 128 mapas `8×8` de la última conv: *"¿cuánto sube la clase `c` si enciendo este mapa?"* (`pesos = gradientes.mean(dim=(2,3))`), hace la suma ponderada, corta negativos con `ReLU` (solo evidencia **a favor**), agranda a `32×32` y normaliza `[0, 1]`. Como `CNNCifar` usa **Global Average Pooling** (`mapas.mean(dim=(2,3))`) + `Linear(128, 10)`, reduce `6×` los pesos (`289 194` vs `1.71 M` del MLP) y hace que Grad-CAM coincida matemáticamente con CAM. *(En una ResNet de terceros se haría con `register_forward_hook` + `register_full_backward_hook` + `.remove()` obligatorio.)*
2. **[[gradientes-integrados|Gradientes Integrados]] (ECG, Celda 39):** va subiendo el latido poco a poco en `64` pasos desde la línea plana `0` hasta el latido real y suma cuánto empuja cada instante. Cumple **completitud** (suma de los 140 aportes = `puntaje(latido) - puntaje(0)`). Envuelto en `with torch.backends.cudnn.flags(enabled=False):` porque cuDNN en GPU prohíbe derivar una LSTM en `eval()`.
3. **Oclusión deslizante (ECG, Celda 39):** tapa una ventana de `10` instantes con ceros avanzando de `2` en `2` y mide cuánto cae la probabilidad (divide entre `veces` porque los bordes se tapan menos que el centro).
4. **Atención `[CLS]` y *[[attention-rollout|Attention Rollout]]* (BERT PubMed, Celda 63):** requiere `attn_implementation="eager"` para exponer las 16 cabezas (`4 × 4`). *Rollout* multiplica la atención a través de las 4 capas sumando **`0.5 * identidad`** en cada capa por la conexión residual ($x + \text{Atención}(x)$) y renormalizando filas; luego `codificado.word_ids(0)` agrupa subpalabras `##` por palabra original.
5. **[[lime|LIME]] (PubMed `bow=False`, Adult tabular):** perturba localmente el ejemplo (borrando palabras o cambiando columnas) y entrena una mini-recta interpretable alrededor de esa predicción.
6. **[[shap|TreeSHAP]] (XGBoost Adult, Celda 82):** basado en teoría de juegos, reparte con exactitud cuánto empujó cada columna en espacio **log-odds** (`output_margin=True`, error de aditividad **`1.24 × 10⁻⁵`**) y reagrupa 91 columnas one-hot en 12 atributos.
- **El detector de mentiras común (`prueba_de_borrado`, Celda 5):** borra el top-k más importante vs el mismo número al azar (3 repeticiones) y calcula `veces_mejor_que_azar = caida_explicacion / caida_azar`. *(En Adult Celda 90 multiplicamos SHAP por `signo = +1 / -1` según la clase predicha porque SHAP siempre apunta hacia `>50K`.)*

---

## 4. Resultados, fidelidad y conclusiones en los 4 dominios (20 %)

### Resumen de los 11 modelos
| Dominio | Modelo | Tiempo CPU | **Accuracy** | **F1 macro** | **ROC-AUC** | Dato estrella |
|---|---|---:|---:|---:|---:|---|
| **CIFAR-10** | MLP (`1.71 M`) | `1.33 min` | `0.5223` | `0.5209` | `0.8913` | Pierde geometría 2D |
| **CIFAR-10** | **CNN BN+GAP (`289k`)** | `19.91 min` | **`0.8390`** | **`0.8407`** | **`0.9866`** | `+31.7` pts con 6× menos pesos |
| **ECG5000** | Regresión logística | `0.5 s` | `0.8987` | `0.5520` | `0.8117` | Sens. anormal `0.978` · 7 falsos normales |
| **ECG5000** | **Random Forest** | `0.9 s` | **`0.9507`** | **`0.6129`** | **`0.9688`** | Sens. `0.984` · 5 falsos normales |
| **ECG5000** | **BiLSTM + atención (`142k`)** | `4.25 min` | `0.8947` | `0.5219` | `0.9314` | **Sens. `0.990` (AUC bin `0.9978`) · solo 3 falsos normales** |
| **PubMed** | *Solo posición (sin texto)* | `< 1 s` | `0.6941` | `0.6258` | — | Piso de atajo estructural |
| **PubMed** | TF-IDF + RegLog | `0.99 min` | `0.8228` | `0.7603` | `0.9586` | Coeficientes transparentes |
| **PubMed** | **BERT mini (`11.17 M`)** | `24.80 min` | **`0.8395`** | **`0.7794`** | **`0.9668`** | Lidera (`METHODS 0.914`, `RESULTS 0.896`) |
| **Adult** | Árbol prof. 4 | `0.04 s` | `0.8447` | `0.7562` | `0.8705` | Leíble en 10 s (solo −2.9 pp vs XGB) |
| **Adult** | Regresión logística | `0.17 s` | `0.8524` | `0.7816` | `0.9049` | Intrínsecamente interpretable |
| **Adult** | Random Forest | `0.98 s` | `0.8659` | `0.7961` | `0.9162` | — |
| **Adult** | **XGBoost (ronda 429)** | `1.17 s` | **`0.8736`** | **`0.8149`** | **`0.9278`** | Ganador tabular |

### Fidelidad consolidada (`salidas/fidelidad_explicaciones.csv`)
| Dominio | Modelo | Método XAI | Borrado | `p` orig. | Caída XAI | Caída azar | **Veces mejor que azar** |
|---|---|---|---|---:|---:|---:|---:|
| Visión | CNN | Grad-CAM / Gradientes | 10 % px | `0.867` | `0.316` / `0.350` | `0.380` | `0.83×` / `0.92×` |
| Visión | CNN | Grad-CAM / Gradientes | 20 % px | `0.867` | `0.536` / `0.550` | `0.615` | `0.87×` / `0.89×` |
| Series | BiLSTM+at. | **Gradientes integrados** | 10 % / 20 % | `0.800` | **`0.590`** / **`0.587`** | `0.059` / `0.132` | **`9.92×`** / **`4.46×`** |
| Series | BiLSTM+at. | Oclusión / Atención | 10 % | `0.800` | `0.516` / `0.183` | `0.059` | `8.68×` / `3.08×` |
| Texto | BERT mini | **LIME** / *Rollout* / At. `[CLS]` | 3 palabras | `0.893` | **`0.339`** / `0.210` / `0.190` | `0.039` | **`8.77×`** / `5.43×` / `4.92×` |
| Tabular | XGBoost | **SHAP** / LIME | 3 atributos | `0.879` | **`0.335`** / `0.151` | `0.052` | **`6.43×`** / `2.90×` |

### Los 4 hallazgos que te aseguran el 100 en la defensa
1. **CIFAR-10 — Tapar centro vs borde (256 px) y por qué Grad-CAM da `0.83×`:** al tapar el centro colapsan `perro` (`0.676 → 0.065`), `ciervo` (`0.089`), `rana` (`0.135`), `caballo` (`0.211`), mientras resisten `pájaro` (`0.758`), `avión` (`0.719`), `auto` (`0.665`), `barco` (`0.563`) — sobre las 10k fotos sin centro predice `pájaro` (34.4 %) o `avión` (18.6 %) el **53 %** de las veces! Y en `32×32`, el azar gana al borrado pixelar porque salpicar píxeles sueltos mete ruido *sal y pimienta* fuera de distribución que rompe los filtros `3×3`, mientras Grad-CAM tapa un parche compacto dejando el fondo intacto.
2. **ECG5000 — Auditoría de los 3 falsos normales (Celda 44):** Latido `576` (`SP`: `Normal 0.96`, fallo confiado); Latido `680` (`PVC`: `Normal 0.38`, suma de anomalías **`0.62`** fragmentada en 4 clases!); Latido `738` (`R-on-T`: `Normal 0.54`). Regla clínica **`P(Normal) < 0.70`** rescata **2 de 3** sin reentrenar. Además, `|IG|` correlaciona más con RF (`r=0.433`) que con la propia atención (`r=0.296`).
3. **PubMed — *"Attention is not explanation"*:** BERT cae en atajos estadísticos (`( p = @ )` → predice `RESULTS` al 99 % aunque sea `CONCLUSIONS`), y borrar las 3 palabras top de **LIME (`8.77×`)** tumba casi el doble que Atención `[CLS]` (`4.92×`) y supera a *Rollout* (`5.43×`).
4. **Adult — Contrafactual + falacia del modelo "ciego" (Celdas 85 y 88):**
   - Top `|SHAP|` medio: `estado_civil` (`1.007`), `edad` (`0.746`), `anios_educacion` (`0.489`), `ganancia_capital` (`0.483`), `ocupacion` (`0.370`), `horas_semana` (`0.365`), `relacion` (`0.335`), `perdida_capital` (`0.160`), `sexo` (`0.149`, 9.º).
   - **Contrafactual:** mujer real (`>50K`, 41 años, 15 años educ., `Prof-specialty`, 52 h/sem, `Widowed`): `0.342` (`<=50K`, `SHAP sexo_Female = -0.370`) → cambiando solo `sexo = "Male"` sube a **`0.607` (`>50K`)**.
   - **XGBoost completo vs "ciego" (sin sexo ni raza):** Female TPR `0.600 → 0.598`, Male TPR `0.668 → 0.662` (brecha apenas baja `6.8 → 6.4 pp`), AUC `0.9278 → 0.9275`, selección Female `0.083 → 0.086` vs Male `0.260 → 0.254`. ¿Dónde se escondió la brecha de `sexo` (`0.368`)? En **`estado_civil` (`0.878 → 1.004`)**, `edad` (`0.242`), `horas_semana` (`0.195`), `ganancia_capital` (`0.165`) y `relacion` (`0.072`).

---

## Banco rápido de preguntas trampa y tip de ejecución en vivo

1. **Intrínseca vs *post-hoc*, local vs global, específico vs agnóstico:** Intrínseca = legible por diseño (árbol prof. 4, RegLog, TF-IDF); *post-hoc* = explica caja negra después (Grad-CAM, IG, SHAP, LIME). Local = 1 ejemplo; global = promedio del dataset. Específico = entra al modelo (Grad-CAM, TreeSHAP, Rollout); agnóstico = solo consulta entradas/salidas (LIME, oclusión, prueba de borrado).
2. **¿Tu Grad-CAM está mal por dar `0.83×` vs azar?** → No: localiza bien el objeto (`gradcam_aciertos.png`), pero en `32×32` borrar píxeles dispersos mete ruido *sal y pimienta* fuera de distribución que rompe todos los filtros `3×3`, mientras Grad-CAM tapa un bloque central dejando los bordes/fondo intactos.
3. **¿Por qué GAP en `CNNCifar` en vez de `Flatten`?** → Reduce 6× los pesos (`289k` vs `1.71M`) y hace que Grad-CAM coincida exactamente con CAM.
4. **Si RF sacó `95.1 %` y BiLSTM `89.5 %` en ECG, ¿por qué defender la BiLSTM?** → En el error que importa clínicamente (anormal vs normal), la BiLSTM + pesos alcanza **`99.0 %` sensibilidad** (solo 3 falsos normales de 312, vs 5 RF y 7 RegLog) y con `P(Normal) < 0.70` rescata 2 de esos 3.
5. **¿Completitud de IG y por qué `cudnn.flags(enabled=False)`?** → Completitud garantiza que la suma de las 140 atribuciones cuadra con `puntaje(latido) - puntaje(0)` (verificado en 5 latidos); apagar cuDNN solo en ese bloque evita que cuDNN en GPU prohíba derivar una LSTM en `eval()`.
6. **¿Por qué demuestras *"Attention is not explanation"*?** → En dos arquitecturas distintas, la atención queda muy por debajo en fidelidad: ECG Atención `3.08×` vs IG `9.92×`; PubMed Atención `[CLS]` `4.92×` / *Rollout* `5.43×` vs LIME `8.77×`.
7. **¿Por qué *Rollout* suma `0.5 * identidad`?** → Por las conexiones residuales ($x + \text{Atención}(x)$); sin `I`, multiplicar 4 capas colapsa casi toda la atención en `[SEP]` o puntuación.
8. **¿Por qué SHAP (`6.43×`) gana a LIME (`2.90×`) en tabular si LIME ganó en texto (`8.77×`)?** → En texto LIME trabaja sobre ~20 palabras limpias; en tabular `TreeExplainer` calcula Shapley exactos en los cortes de XGBoost (`aditividad 1.24e-5`), mientras LIME se marea con 91 columnas one-hot premiando ausencias raras (`pais_France=0`).
9. **¿Cómo puede discriminar `sexo` si es 9.º globalmente (`0.149`)?** → El promedio global tapa casos de frontera: en el contrafactual, cambiar solo `sexo` voltea la predicción de `0.342` (`<=50K`) a `0.607` (`>50K`).
10. **¿Por qué borrar `sexo` y `raza` no arregla el sesgo?** → *Fairness through unawareness* falla por los **proxies**: el AUC casi no cambia (`0.9278 → 0.9275`), la brecha TPR sigue en `6.4 pp` y el peso del sexo migra a `estado_civil` (`0.878 → 1.004`) y `relacion` (`Husband`/`Wife`).

### Tip de supervivencia en vivo (evitar 56.69 min en CPU)
- **Caché automático:** `entrenar_pytorch` y `entrenar_bert` cargan los `.pt` de `salidas/` en `< 2 s` (no borres `salidas/`!).
- **Lo mejor para correr y modificar en vivo (`< 3 s`):** **todo Adult** (los 4 modelos tardan **`2.3 s`** + SHAP/contrafactual/modelo ciego al instante), **ECG RegLog+RF** (`1.4 s`) + auditoría de los 3 falsos normales, o **CIFAR Grad-CAM / tapar centro** recargando `modelo_cifar_CNN.pt`.
- **Tablas instantáneas:**
  ```python
  import pandas as pd
  print(pd.read_csv("salidas/resultados_prueba.csv").round(4).to_string(index=False))
  print(pd.read_csv("salidas/fidelidad_explicaciones.csv").round(3).to_string(index=False))
  ```
- Para demo rápida del flujo entero: `PRACTICA7_PRUEBA=1` (aclarando que las métricas oficiales son `MODO_PRUEBA = False`).
