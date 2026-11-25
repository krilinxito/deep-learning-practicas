---
titulo: Guía para dummies — Práctica 7
tags: [practica, guia]
categoria: practica
practica: practica7
conceptos: [explicabilidad, grad-cam, gradientes-integrados, attention-rollout, lime, shap, sesgo-y-equidad, roc-auc, batch-normalization, tf-idf, arbol-de-decision, random-forest, xgboost, cnn, mlp, mapa-de-caracteristicas, aumento-de-datos, orden-de-ejes-nchw-nhwc, estandarizacion-z-score, lstm, rnn-bidireccional, mecanismo-de-atencion, series-de-tiempo, pesos-de-clase, desbalance-de-clases, transformer, auto-atencion, fine-tuning, tokenizacion-subword, one-hot-encoding, column-transformer, valores-faltantes, clasificacion, train-test-split, conjunto-de-validacion, fuga-de-informacion, early-stopping, dropout, optimizador-adam, curvas-de-aprendizaje, metricas-de-clasificacion, matriz-de-confusion, pytorch]
---

# Guía para dummies — Práctica 7: Explicabilidad de la IA en distintos dominios

> Acompaña al notebook `practica7_explicabilidad.ipynb` y al informe `informe/informe_practica7.pdf`. Sigue el orden
> del notebook. Los conceptos enlazados [[explicabilidad|así]] tienen su nota en `../conceptos/`. Lo ya explicado en
> prácticas anteriores (bucle de PyTorch, CNN, LSTM, BERT y su *fine-tuning*, early stopping, one-hot) se enlaza y no
> se repite.

---

## 0. Antes de empezar

### ¿Qué pide la práctica, en cristiano?
Hasta ahora la pregunta era “¿cuánto acierta el modelo?”. Ahora es **“¿por qué decide lo que decide?”**. En medicina o
en un crédito no alcanza con un 90 %: hay que poder explicar cada decisión y revisar si el modelo usa un motivo
razonable o un **atajo** (el fondo de la foto, el sexo de la persona). Eso es la [[explicabilidad]].

- Elegir **un dataset de cada dominio** del enunciado: visión, series temporales, texto especializado y tabular.
- Para cada uno, las 5 fases de siempre, con un modelo del tipo que pide el enunciado (CNN, RNN/LSTM, BERT, árboles)
  y **la herramienta de explicabilidad que le corresponde** (Grad-CAM, atención, SHAP…).
- Métricas: **Accuracy, F1 y ROC-AUC** ([[roc-auc]] es nueva). BLEU no aplica (no hay traducción).
- **Análisis:** comparar dominios, interpretar errores y **sesgos**, y discutir cómo la explicación ayuda a justificar
  decisiones críticas.
- **Entrega:** notebook + informe de 2–3 páginas con la URL del notebook, comparación de frameworks y justificación de
  arquitecturas.

### Los cuatro dominios
| Dominio | Dataset | Modelos (base → principal) | Explicabilidad |
|---|---|---|---|
| Visión | CIFAR-10 (60 000 fotos, 10 clases) | MLP → **CNN** con BatchNorm | **Grad-CAM**, mapa de gradientes, “tapar el centro” |
| Series | ECG5000 de PhysioNet (5 000 latidos, 5 clases) | Reg. logística, Random Forest → **BiLSTM + atención** | **Gradientes integrados**, oclusión, pesos de atención |
| Texto | PubMed 20k RCT (frases de resúmenes médicos, 5 secciones) | Solo posición, TF-IDF + reg. logística → **BERT mini** | **Atención**, *attention rollout*, **LIME** |
| Tabular | Adult Census Income (48 842 personas) | Reg. logística, árbol, Random Forest → **XGBoost** | **SHAP**, LIME, auditoría de **sesgo por sexo** |

Y algo que une todo: una **prueba de borrado** común para medir si cada explicación es **fiel** (Parte E).

### Archivos
| Archivo | Qué es |
|---|---|
| `PRACTICA7.docx` | Enunciado |
| `practica7_explicabilidad.ipynb` | Notebook final ejecutado, con todas las salidas y las celdas “Lectura de …” |
| `informe/informe_practica7.tex` / `.pdf` | Informe en LaTeX y su PDF |
| `informe/figuras/` | Figuras del informe (sacadas de `salidas/`) |
| `salidas/` | Modelos (`modelo_*.pt`, no se suben), historiales, figuras, `resultados_prueba.csv` y `fidelidad_explicaciones.csv` |
| `datos/` | CIFAR-10, `ECG5000.zip`, los 3 `.txt` de PubMed y `adult.zip` (no se suben: el notebook los baja) |
| `requirements.txt` | Versiones del entorno (`.venv`) |
| `GUIA_DUMMIES.md` | Esta guía |

**Enlace del notebook (va en el informe):** *pendiente: subir el notebook a Colab/Drive, compartirlo como “Cualquier
persona con el enlace: Lector” y pegar la URL aquí y en `\enlacenotebook` del informe.*

### Cómo se ejecutó (PC de escritorio con GPU, ~20 min desde cero)
**La novedad:** es la primera práctica en la **GPU de la PC** (GTX 1660 Super, 6 GB). Las P5–P6 sufrieron con los
cortes de Colab y la lentitud de la CPU; ahora BERT entrena con **las 180 000 frases** en 9 minutos.

- **Instalación:** Python 3.12 en un `.venv`. Ojo: `torch==2.15.0` solo existe con CUDA 13.2 (`cu132`); los índices
  `cu126`/`cu128` llegan hasta la 2.14. CUDA 13 sigue soportando la arquitectura Turing (`sm_75`) de la 1660.
  ```bash
  py -3.12 -m venv .venv
  .venv\Scripts\pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
  .venv\Scripts\pip install -r requirements.txt
  ```
- **Prueba rápida** primero (`PRACTICA7_PRUEBA=1`, 2.4 min) en una copia en `prueba_rapida/`: atrapó un error (en
  modo prueba BERT no acertaba ninguna frase de alguna clase y la celda de ejemplos fallaba) y mostró que con 64 piezas
  se truncaba el 8 % de las frases (se pasó a 128).
- **Corrida completa** con nbclient en segundo plano. Cada modelo se guarda al terminar y se recarga si ya existe.

| Etapa | Tiempo (GPU) |
|---|---|
| MLP / CNN en CIFAR-10 | 0.4 / 3.4 min (~9 s por época la CNN) |
| BiLSTM en ECG5000 | 0.5 min (58 épocas de ~0.5 s) |
| TF-IDF + regresión / BERT mini en PubMed | 0.9 / 9.2 min |
| Modelos de Adult (los 4) | segundos |
| Explicaciones y pruebas de borrado | ~5 min |

**Dos correcciones después de la primera corrida** (quedan contadas en el notebook, porque enseñan algo):
1. **La BiLSTM estaba subentrenada** (accuracy 0.885): el early stopping usaba la pérdida **con pesos de clase**, y
   los 4 latidos UB de validación (peso ×41) la hacían saltar. Se pasó a pesos **suavizados** (raíz) y a medir la
   validación **sin pesos** → 0.941.
2. **La prueba de borrado de visión daba al revés:** borrar píxeles al azar bajaba la confianza más que borrar lo que
   marca Grad-CAM. Era un artefacto (ver Parte A.4.3); se pasó a borrar **por parches**.

---

## 1. Configuración y piezas comunes (secciones 0 y 0.1)

| Pieza | Explicación |
|---|---|
| `MODO_PRUEBA` | De la variable de entorno `PRACTICA7_PRUEBA`: 3 000 fotos, 2 000 frases para BERT, 1 época |
| `dispositivo` | `"cuda"` si hay GPU. Todo el código funciona igual en CPU (más lento; BERT usaría 60 000 frases) |
| `HF_HUB_DISABLE_SYMLINKS_WARNING` | Silencia un aviso inofensivo de Hugging Face en Windows |
| `xgboost`, `shap`, `lime` | Librerías nuevas: árboles potenciados y las dos herramientas de explicabilidad “oficiales” |
| `metricas(y, probabilidades)` | Accuracy, **F1 macro** y **ROC-AUC** (binaria o *one-vs-rest* promediada) |
| `registrar(...)` | Agrega una fila a la tabla final de resultados |
| `entrenar_pytorch(...)` | El bucle de la P5/P6 (Adam, early stopping, guardar/cargar). Novedad: si hay **pesos de clase**, entrena con ellos pero valida **sin** ellos |
| `prueba_de_borrado(...)` | La prueba de fidelidad común (abajo) |

### La prueba de borrado, en cristiano
Una explicación dice “esto es lo importante”. ¿Cómo sé que no miente? **Lo borro y veo si al modelo le importa.**

1. Para cada ejemplo, ordenar sus elementos (parches de la foto, instantes del latido, palabras, atributos) según la
   explicación.
2. Borrar el k % **más importante** (ponerlo en un valor “neutro”: gris, línea plana, la palabra fuera, el valor
   típico) y medir cuánto **cae la probabilidad** de la clase que el modelo había predicho.
3. Dos controles: borrar la misma cantidad **al azar**, y borrar lo **menos** importante.

Si la explicación es fiel: **cae mucho (más importante) > cae algo (azar) > casi no cae (menos importante)**.

---

## 2. Parte A — Visión: CIFAR-10 con CNN y Grad-CAM

### A.1 Exploración
- 60 000 fotos de 32×32 en color, 10 clases **balanceadas** (5 000 por clase en entrenamiento). Ya usado en la P4.
- **¿Hay pistas en el fondo?** Se mide el color medio del **borde** de cada foto (donde casi siempre está el fondo).
  Avión y barco tienen bordes más azules (cielo, agua); ciervo, rana y pájaro más verdes (pasto); auto y camión, gris
  (calle). → Una red podría “hacer trampa” mirando el fondo. Es lo que se va a investigar.

### A.2 Preprocesamiento
| Paso | Código | Explicación |
|---|---|---|
| Validación | `train_test_split(..., test_size=0.1, stratify=...)` | 45 000 / 5 000; la prueba oficial de 10 000 queda aparte |
| Estandarizar por canal | `(x/255 − media) / desviación` | [[estandarizacion-z-score]]. Detalle útil: el **0** queda en “gris medio”, que es el valor que se usa para “borrar” |
| NHWC → NCHW | `x.transpose(0, 3, 1, 2)` | PyTorch quiere los canales primero ([[orden-de-ejes-nchw-nhwc]]) |
| Aumento de datos | `aumentar_imagenes`: volteo horizontal + recorte con 4 píxeles de relleno reflejado | [[aumento-de-datos]]; solo en entrenamiento y solo para la CNN |

### A.3 Modelos
- **MLP** (línea base): 3 072 → 512 → 256 → 10. 1.7 M parámetros.
- **CNN**: 3 bloques de (Conv 3×3 → **BatchNorm** → ReLU) × 2, con 32/64/128 filtros y max pooling entre bloques
  (32 → 16 → 8). Al final, **global average pooling** (cada uno de los 128 mapas de 8×8 se promedia a un número) y una
  capa de 10. Solo 289 k parámetros. → [[batch-normalization]] (nuevo): normaliza las activaciones de cada lote para
  que el entrenamiento sea estable.
- **El “módulo de explicabilidad”:** el método `mapas_y_logits` devuelve, además de la predicción, los **128 mapas de
  8×8** del último bloque. Es lo que necesita Grad-CAM, porque esos mapas todavía saben **dónde** está cada cosa.

### A.4 Entrenamiento y resultados
Adam 0.001, lotes de 128, early stopping (paciencia 4).

| Modelo | Accuracy | F1 macro | ROC-AUC | Épocas |
|---|---|---|---|---|
| MLP | 0.534 | 0.534 | 0.894 | 24 |
| **CNN** | **0.855** | **0.855** | **0.988** | 23 (mejor: 19) |

La clase más difícil es **gato** (recall 0.60): 246 gatos se confunden con perros.

### A.4.1 Grad-CAM, paso a paso ([[grad-cam]])
```python
mapas, logits = modelo.mapas_y_logits(imagenes)              # mapas (N, 128, 8, 8)
puntajes = logits[range(N), clases]                          # el logit de la clase que quiero explicar
gradientes = torch.autograd.grad(puntajes.sum(), mapas)[0]   # ¿cuánto sube el puntaje si sube cada mapa?
pesos = gradientes.mean(dim=(2, 3), keepdim=True)            # un peso por mapa
cam = torch.relu((pesos * mapas).sum(dim=1))                 # suma ponderada, solo lo positivo
cam = F.interpolate(cam, size=(32, 32), mode="bilinear")     # de 8x8 a 32x32 para pintarlo sobre la foto
```
- `torch.autograd.grad` calcula un gradiente **sin** tocar los pesos del modelo (no hay `optimizer.step()`).
- Se usa el **logit** (antes del softmax): con la probabilidad, si la red está 100 % segura el gradiente es ~0.
- El **mapa de gradientes** (*saliency*) es más simple: el gradiente del puntaje respecto de cada **píxel** de la foto.

**Qué se vio:**
- **Aciertos:** el calor cae sobre el objeto (la cornamenta del ciervo, la cara del gato y del perro). El mapa de
  gradientes es un granulado casi ilegible.
- **Errores:** algunos son del **dataset**: una foto etiquetada “gato” es una **rana** (la red dice rana al 100 % y el
  mapa está sobre la rana). Otros tienen una explicación lógica: un gato delante de un monitor → “camión”, y el
  Grad-CAM está sobre el **monitor**.

### A.4.2 “Tapar el centro”: ¿la red usa el fondo?
Se tapa (gris) el cuadrado central de 16×16 (donde suele estar el objeto) y, por separado, un marco del mismo número
de píxeles en el borde.

| Clase | Foto completa | Borde tapado | Centro tapado |
|---|---|---|---|
| rana | 0.876 | 0.664 | **0.114** |
| auto | 0.940 | 0.923 | **0.181** |
| pájaro | 0.808 | 0.678 | **0.727** |
| camión | 0.906 | 0.916 | **0.823** |
| barco / avión | 0.897 / 0.912 | 0.733 / 0.814 | 0.645 / 0.539 |

→ Rana y auto se derrumban: la red mira el objeto. **Pájaro, camión, barco y avión se siguen reconociendo sin el
objeto**: la red usa el **contexto** (cielo, agua, calle, ramas). Con el centro tapado dice “pájaro” en el 28 % de
todas las fotos: “mancha gris sobre fondo natural” = pájaro.

### A.4.3 ¿Es fiel Grad-CAM? (prueba de borrado)
| Borrando… | Lo más importante | Al azar | Lo menos importante |
|---|---|---|---|
| 10 % de la foto, Grad-CAM | **0.287** | 0.122 | 0.019 |
| 20 % de la foto, Grad-CAM | **0.496** | 0.270 | 0.050 |
| 20 %, mapa de gradientes | 0.414 | 0.270 | 0.090 |

**La trampa del borrado por píxel:** en la primera versión se borraban píxeles sueltos, y borrar el 10 % **al azar**
bajaba la confianza **más** (0.47) que borrar lo que marcaba Grad-CAM (0.31). ¿Grad-CAM estaba mal? No: cientos de
píxeles grises salpicados convierten la foto en ruido que la red **nunca vio** (entrada *fuera de distribución*);
Grad-CAM, en cambio, borra una mancha compacta. Borrando **parches de 4×4** en los tres casos, la comparación es justa
y Grad-CAM gana claramente. Moraleja: **la forma de medir también hay que validarla**.

---

## 3. Parte B — Series temporales: ECG5000 con BiLSTM + atención

### B.1 Exploración
- **ECG5000** (UCR, sacado de PhysioNet, registro *chf07* de un paciente con insuficiencia cardíaca): 5 000 latidos,
  cada uno recortado a **140 muestras** y normalizado.
- Clases: **Normal** (58.4 %), **R-on-T** (35.3 %, extrasístole que cae sobre la onda T: peligrosa), **SP** (3.9 %),
  **PVC** (1.9 %), **UB** (0.5 % = 24 latidos). → [[desbalance-de-clases]] fuerte.
- **Formas:** el normal tiene una caída profunda al principio (QRS) y un pico hacia la muestra 105 (onda T); en R-on-T
  ese pico no está y el latido cae fuerte al final.
- **Caso crítico:** un latido anormal clasificado como normal (el monitor no avisa).

### B.2 Preprocesamiento
| Paso | Explicación |
|---|---|
| División 70/15/15 **estratificada** | La oficial dejaba 500 para entrenar y 2 UB; así las 5 clases están en los tres conjuntos (en la prueba: 15 PVC, 29 SP, **3 UB**) |
| Sin normalizar | Ya viene con media 0 y desviación 1; el 0 = “línea plana” sirve de **referencia** para los gradientes integrados |
| Pesos de clase | “balanced” en la regresión y el bosque; **raíz** de los balanced en la BiLSTM (UB ×6 en vez de ×41) → [[pesos-de-clase]] |

### B.3 Modelos
- **Regresión logística** y **Random Forest** (300 árboles, [[random-forest]]) con cada muestra del latido como
  columna.
- **BiLSTM + atención** (142 k parámetros): una [[lstm]] bidireccional de 2 capas ([[rnn-bidireccional]]) recorre el
  latido; en vez de quedarse con el último estado, una capa de **atención** ([[mecanismo-de-atencion]]) le da un peso a
  cada uno de los 140 instantes y suma: `resumen = Σ atención_t · estado_t`. **Esos pesos son el módulo de
  visualización** que pide el enunciado: dicen qué instantes eligió mirar el modelo.

### B.4 Resultados
| Modelo | Accuracy | F1 macro | ROC-AUC | Anormales dados por normales |
|---|---|---|---|---|
| Regresión logística | 0.899 | 0.552 | 0.812 | 7 de 312 |
| Random Forest | **0.951** | 0.613 | 0.969 | 5 de 312 |
| **BiLSTM + atención** | 0.941 | **0.648** | **0.974** | **1 de 312** |

- Normal contra anormal es fácil (sensibilidad de la BiLSTM 0.997); lo difícil es **qué** anormalidad: PVC (F1
  0.52), SP (0.51), UB (0.29, acierta 1 de 3).
- La **curva** muestra la pérdida de entrenamiento por encima de la de validación: no es raro, son pérdidas distintas
  (entrenamiento con pesos y dropout; validación sin pesos).

### B.4.1 Tres explicaciones por instante
| Método | Cómo | Tipo |
|---|---|---|
| **Gradientes integrados** ([[gradientes-integrados]]) | Ir de la línea plana al latido en *m* pasos sumando gradientes; × (latido − referencia) | Mira dentro (gradientes) |
| **Oclusión** | Tapar una ventana de 10 muestras, ver cuánto baja la probabilidad, deslizar | Agnóstico (solo entrada/salida) |
| **Atención** | Los pesos que el propio modelo calculó | Incorporado al modelo |

- **Truco técnico:** en GPU, la LSTM de cuDNN no deja hacer `backward` en modo `eval`. Por eso
  `gradientes_integrados` envuelve el cálculo en `torch.backends.cudnn.flags(enabled=False)`.
- **Comprobación de completitud** (la suma de las atribuciones debe dar puntaje(latido) − puntaje(línea plana)): con
  200 pasos cierra en 4 de 5 latidos; el cuarto da 11.06 contra 8.71, y con **2 000 pasos** da 8.69. No es un error: la
  integral se aproxima con una suma y en ese latido el puntaje cambia de golpe.
- **Qué mira el modelo:** para **Normal**, la caída inicial (QRS, muestras 3–10); para **R-on-T**, la caída final
  (120–140; la atención media de R-on-T tiene su pico en ~125). Coincide con lo que se veía en la exploración. Las
  explicaciones concuerdan entre sí (correlación |IG| – atención 0.69; con la importancia del bosque, 0.42).
- **El único falso normal:** un PVC con forma casi normal (P(normal) = 0.84); la atribución hacia PVC aparece en un
  pico tardío. Es el caso que un sistema real debería mandar a un cardiólogo, **con la explicación a la vista**.

### B.4.3 Fidelidad
| Borrando el 10 % | Lo más importante | Al azar | Lo menos importante |
|---|---|---|---|
| Oclusión | **0.665** | 0.053 | −0.038 |
| Gradientes integrados | 0.591 | 0.053 | 0.031 |
| Atención | 0.357 | 0.053 | 0.043 |

La atención señala zonas relevantes, pero **ordena peor**: con el 20 %, borrar lo **menos** atendido baja la confianza
más que borrar al azar (0.115 contra 0.097). Cada estado de la LSTM ya mezcló información de sus vecinos, así que un
instante “poco atendido” puede ser decisivo. → La atención es **plausible**, la oclusión y los gradientes son **fieles**.

---

## 4. Parte C — Texto: PubMed 20k RCT con BERT, atención y LIME

### C.1 Exploración
- **PubMed 20k RCT** (Dernoncourt y Lee, 2017): 20 000 resúmenes de ensayos clínicos partidos en frases (180 040 de
  entrenamiento, 30 212 de validación, 30 135 de prueba). Cada frase tiene la **sección** a la que pertenece:
  BACKGROUND, OBJECTIVE, METHODS, RESULTS o CONCLUSIONS. Los números vienen reemplazados por `@`.
- Clases: METHODS 33 %, RESULTS 32 %, CONCLUSIONS 15 %, BACKGROUND 12 %, OBJECTIVE 8 %.
- **La posición delata la sección** (objetivos al principio, conclusiones al final): un árbol que solo ve **dónde está**
  la frase, sin leerla, acierta **69.4 %**. Es la misma idea que el “solo hipótesis” de SNLI en la P6: una línea base
  que muestra cuánto se puede acertar sin “entender”. Los modelos de texto **no** ven la posición.

### C.2 Preprocesamiento
| Paso | Explicación |
|---|---|
| División oficial, **por resumen** | Las frases de un resumen no quedan repartidas entre conjuntos ([[fuga-de-informacion]]) |
| **TF-IDF** ([[tf-idf]], nuevo) | Uni y bigramas que aparecen en ≥ 3 frases → 190 137 columnas. Peso alto si la palabra es frecuente en la frase y rara en el resto |
| WordPiece de BERT | [[tokenizacion-subword]], `[CLS] frase [SEP]`, 128 piezas como máximo (se trunca el 0.49 %), máscara de atención; cada lote se recorta a su frase más larga |
| `word_ids` / `palabras_de_bert` | Para comparar métodos se trabaja por **palabra**: las piezas `##` se suman a su palabra |

### C.3–C.4 Modelos y resultados
| Modelo | Accuracy | F1 macro | ROC-AUC | Tiempo |
|---|---|---|---|---|
| Solo posición (árbol) | 0.694 | 0.626 | — | segundos |
| TF-IDF + regresión logística | 0.823 | 0.760 | 0.959 | 0.9 min |
| **BERT mini** ([[fine-tuning]], 2 épocas, 180 k frases) | **0.855** | **0.797** | **0.972** | 9.2 min |

- BERT se carga con `attn_implementation="eager"` para que devuelva los **pesos de atención**
  (`output_attentions=True`); la implementación rápida por defecto (`sdpa`) no los calcula.
- **La línea base ya se explica sola:** los coeficientes de la regresión son un manual de estilo científico.
  OBJECTIVE = *compare, whether, to evaluate*; RESULTS = *ci, significantly, vs, respectively*; CONCLUSIONS = *should,
  may, can, future*.
- **Error más común:** OBJECTIVE → BACKGROUND (852 de 2 333): las dos van al principio y hablan del problema.

### C.4.1 Tres explicaciones por palabra
- **Atención de `[CLS]` en la última capa** (promedio de las 4 cabezas): a qué palabras “mira” el token que decide.
- **Attention rollout** ([[attention-rollout]], nuevo): multiplica las matrices de atención de **las 4 capas** (sumando
  la identidad por las conexiones residuales) para seguir el flujo desde las palabras hasta `[CLS]`.
- **LIME** ([[lime]], nuevo): genera 1 000 versiones de la frase **quitando palabras al azar**, ve cómo cambia la
  probabilidad y ajusta una regresión lineal; sus coeficientes son la importancia de cada palabra.

**Qué se vio:** en los aciertos, los tres métodos marcan palabras con sentido (*aimed*, *assess* en OBJECTIVE;
*decreased significantly* en RESULTS). En los dos errores con más confianza, todos señalan **“p = @”** o **“@ % vs
@ %”**: BERT dice RESULTS porque hay valores p y porcentajes, y las etiquetas (CONCLUSIONS, OBJECTIVE) son discutibles.
La explicación permite distinguir **error del modelo** de **error del dataset**.

**Las 16 cabezas:** cada una aprende un patrón: mirar a la palabra anterior o siguiente (diagonales corridas), a sí
misma, todo a `[CLS]`, o relaciones de contenido en las últimas capas ([[auto-atencion]]).

### C.4.2 ¿La atención es una explicación?
| Quitando 3 palabras | Más importantes | Menos importantes |
|---|---|---|
| Atención `[CLS]` | 0.156 | 0.001 |
| Rollout | 0.157 | 0.006 |
| **LIME** | **0.343** | −0.031 |
| Al azar | 0.035 | |

La atención es ~4.5 veces mejor que el azar, pero LIME (que **le pregunta al modelo**) es ~10 veces mejor. Es el debate
*“Attention is not explanation”* (Jain y Wallace, 2019): los pesos dicen **de dónde** se copia información, no **cuánto
influye** cada palabra en la decisión.

---

## 5. Parte D — Tabular: Adult Census Income con árboles, XGBoost y SHAP

### D.1 Exploración
- Censo de EE. UU. de 1994: 32 561 + 16 281 personas, 14 atributos. ¿Gana más de 50 000 al año? (24 % sí).
- **Por qué este dataset:** tiene **sexo y raza**, y sirve de modelo de una decisión **financiera** (dar un crédito).
- Brecha en los datos: gana > 50K el **30.6 % de los hombres** y el **10.9 % de las mujeres**.
- **El sexo se esconde en otra columna:** `relacion` = *Husband* son 13 192 hombres y 1 mujer; *Wife*, 1 566 mujeres y 2
  hombres. Es una **variable proxy**.

### D.2 Preprocesamiento
| Paso | Explicación |
|---|---|
| Quitar `fnlwgt` y `educacion` | `fnlwgt` es un peso de muestreo, no un atributo; `educacion` = `anios_educacion` |
| `?` → “Desconocido” | [[valores-faltantes]] en categóricas |
| One-hot dentro de un `ColumnTransformer` | [[one-hot-encoding]], [[column-transformer]] → 91 columnas; ajustado solo con entrenamiento |
| `columna_original` | A qué atributo pertenece cada columna one-hot, para **sumar** sus valores SHAP |

### D.3–D.4 Modelos y resultados
| Modelo | Accuracy | F1 macro | ROC-AUC | Interpretabilidad |
|---|---|---|---|---|
| Regresión logística | 0.852 | 0.782 | 0.905 | Coeficientes |
| **Árbol de decisión** (prof. 4) | 0.845 | 0.756 | 0.871 | **Se dibuja y se lee** ([[arbol-de-decision]]) |
| Random Forest | 0.866 | 0.796 | 0.916 | Importancias |
| **XGBoost** (429 árboles) | **0.874** | **0.815** | **0.928** | Caja negra → SHAP ([[xgboost]]) |

**XGBoost en cristiano:** árboles chicos en fila; cada uno corrige lo que los anteriores dejaron mal. El *early
stopping* (con la validación) dejó de agregar árboles en el 429.

**El árbol se lee como reglas:** “¿está casado/a? → no → ¿ganancia de capital > 7 074? → sí → 96 % gana > 50K”.
Pierde solo 3 puntos contra XGBoost y **no necesita** ninguna herramienta para explicarse.

### D.4.2 SHAP ([[shap]], nuevo)
Valores de Shapley: el aporte de cada atributo a la predicción de **una persona**, promediado sobre todos los órdenes en
que se pueden “agregar” los atributos. `shap.TreeExplainer` los calcula **exactos** para árboles.
`valor base + suma de SHAP = predicción` (en log-odds): se comprobó con error 1.2e-5.

- **Beeswarm:** estado civil (casado/a suma, soltero/a resta), edad, educación y ganancia de capital son lo que más
  pesa.
- **Dependencia:** la edad sube hasta los ~50 y después baja; las horas suman recién por encima de 40. Efectos **no
  lineales** que una regresión no capta.
- **Cascada de una persona (caso crítico):** mujer, 41 años, 15 años de educación, profesional, 52 horas semanales,
  viuda. Gana > 50K pero el modelo le da **0.342**. Suma: educación +1.76, horas +0.50. Resta: viuda −0.75, **mujer
  −0.45**, raza −0.22. **Cambiando solo el sexo** → **0.607**: como hombre “le darían el crédito”.
- **LIME en tablas con one-hot sale mal:** lo dominan “ganancia_capital ≤ 0” y la ausencia de países raros
  (*pais_France = 0*), y a la educación le da +0.10. LIME cambia cada columna one-hot por separado y arma personas
  imposibles.

### D.4.3 Sesgo por sexo ([[sesgo-y-equidad]], nuevo)
| | Hombres | Mujeres |
|---|---|---|
| Tasa real > 50K | 0.300 | 0.109 |
| **Tasa de selección** (el modelo dice > 50K) | 0.260 | 0.083 |
| **TPR** (de quienes sí ganan > 50K, a cuántos se lo reconoce) | 0.668 | **0.600** |
| FPR | 0.085 | 0.020 |

- **Igualdad de oportunidades** pide el mismo TPR: a las mujeres se les reconoce 7 puntos menos.
- **XGBoost “ciego”** (sin sexo ni raza): mismo AUC (0.9275) y **las mismas brechas** (TPR 0.662 / 0.598). Con SHAP se
  ve adónde se fue el efecto: la brecha hombres − mujeres del **estado civil** sube de 0.88 a 1.00. Quitar la columna
  no sirve si hay proxies (*fairness through unawareness*).
- La importancia por **permutación** le da al sexo casi 0 (0.0008 de AUC): mezclar solo esa columna no hace nada
  porque el modelo lo “recupera” de `relacion`. Por eso hace falta SHAP y el contrafactual.

**Fidelidad:** reemplazando los 3 atributos más importantes por su valor típico, la probabilidad cae 0.335 con SHAP,
0.151 con LIME y 0.052 al azar.

---

## 6. Parte E — Análisis: los cuatro dominios juntos

### E.1 Desempeño
| Dominio | Mejor | Accuracy | F1 macro | ROC-AUC | Comentario |
|---|---|---|---|---|---|
| Visión | CNN | 0.855 | 0.855 | 0.988 | +32 puntos sobre el MLP |
| Series | BiLSTM | 0.941 | 0.648 | 0.974 | El Random Forest empata (0.951 / 0.613 / 0.969) |
| Texto | BERT mini | 0.855 | 0.797 | 0.972 | +3 sobre TF-IDF |
| Tabular | XGBoost | 0.874 | 0.815 | 0.928 | Árbol legible a 3 puntos |

**Regla práctica:** el *deep learning* gana claramente con imágenes y texto; con tablas o series cortas y pocos datos,
los modelos clásicos (y hasta uno legible) quedan muy cerca.

### E.2 Fidelidad
![[practica7/salidas/fidelidad_explicaciones.png]]

- Todas las explicaciones superan al azar, y borrar lo que marcan como irrelevante casi no cambia nada.
- Los métodos que **interrogan al modelo** (oclusión, gradientes integrados, Grad-CAM, LIME en texto, SHAP) son más
  fieles que los **pesos de atención**.
- Un método no es bueno o malo en sí: LIME es el mejor en texto y el peor en tabular con one-hot.

### Comparación de frameworks
Solo PyTorch (+ scikit-learn, XGBoost, Hugging Face, SHAP y LIME). La comparación Keras/PyTorch del informe se apoya en
la P5. Lo que aportó PyTorch en esta práctica:

| Aspecto | En la práctica |
|---|---|
| Grad-CAM y gradientes integrados “a mano” | `torch.autograd.grad` da el gradiente respecto de **cualquier** tensor (mapas internos o la entrada) en una línea |
| Modelos con salida extra | `mapas_y_logits`, `logits_y_atencion`: devolver lo que se quiera explicar es solo un `return` más |
| Hugging Face | BERT y sus atenciones (`output_attentions=True`) sin código extra |
| SHAP / LIME | Agnósticos al framework: piden una función `entrada → probabilidades` |
| GPU | `.to(dispositivo)`; la trampa fue cuDNN + `backward` en `eval` en la LSTM |

En Keras, Grad-CAM se hace con `tf.GradientTape` y un modelo auxiliar que devuelva la capa intermedia (más
ceremonioso). SHAP tiene `DeepExplainer` para los dos frameworks.

---

## 7. Resumen visual

```
CIFAR-10 (60 k fotos)        ECG5000 (5 k latidos)          PubMed RCT (240 k frases)      Adult (49 k personas)
 estandarizar por canal       70/15/15 estratificado         split por resumen              one-hot + ColumnTransformer
 + aumento de datos           pesos de clase (raíz)          TF-IDF | WordPiece 128         sin fnlwgt/educacion
        │                            │                              │                              │
 MLP 0.534 → CNN 0.855        LR 0.899 · RF 0.951 ·           posición 0.694 · TF-IDF 0.823   árbol 0.845 · RF 0.866 ·
 (BatchNorm + GAP)            BiLSTM+atención 0.941           → BERT mini 0.855               XGBoost 0.874
        │                            │                              │                              │
 Grad-CAM · gradientes ·      gradientes integrados ·         atención [CLS] · rollout ·      SHAP (exacto) · LIME ·
 tapar centro/borde           oclusión · atención             LIME · 16 cabezas               contrafactual · equidad
        │                            │                              │                              │
 usa el contexto en           QRS → normal, caída final →     “p = @” → RESULTS;              sexo resta; quitarlo no
 pájaro/camión/avión          R-on-T; 1 falso normal           etiquetas dudosas               arregla (proxies)
        └──────────────── prueba de borrado común: más importante > azar > menos importante ────────────────┘
                                  PyTorch en GPU (GTX 1660 Super) · ~20 min en total
```

## 8. Preguntas que te pueden hacer

- **¿Qué es la explicabilidad y por qué importa?** Poder decir **por qué** un modelo decidió algo. Importa porque un
  modelo puede acertar por un atajo (el fondo, el sexo) y porque en decisiones críticas hay que justificar cada caso.
- **¿Interpretable vs explicable?** Interpretable *por sí mismo*: el modelo ya se lee (árbol chico, regresión).
  Explicación *post-hoc*: una herramienta aparte abre una caja negra (SHAP sobre XGBoost, Grad-CAM sobre la CNN).
- **¿Local vs global?** Local = una predicción (la cascada SHAP de una persona). Global = el modelo entero (beeswarm,
  importancias).
- **¿Cómo funciona Grad-CAM?** Gradiente del puntaje de la clase respecto de los mapas de la última capa convolucional
  → un peso por mapa → suma ponderada → ReLU → se agranda y se pinta sobre la foto.
- **¿Por qué Grad-CAM usa la última capa convolucional?** Porque sus mapas ya detectan cosas de alto nivel (partes de
  objetos) y todavía conservan **dónde** están. Después del *pooling* global se pierde la posición.
- **¿Qué son los gradientes integrados y qué es la completitud?** Suman los gradientes a lo largo del camino desde una
  referencia (línea plana) hasta la entrada. Completitud: las atribuciones suman exactamente puntaje(entrada) −
  puntaje(referencia). Sirve para comprobar el código.
- **¿Qué es SHAP?** Reparte la predicción entre los atributos con valores de Shapley (teoría de juegos): base + suma de
  SHAP = predicción. Para árboles es exacto y rápido.
- **¿Qué es LIME?** Perturba el ejemplo muchas veces, mira las respuestas del modelo y ajusta una recta local. Sirve
  para cualquier modelo, pero es aproximado y aleatorio.
- **¿SHAP o LIME?** En árboles, SHAP (exacto, aditivo, más fiel: 0.335 contra 0.151). LIME es útil cuando no hay un
  SHAP exacto (texto con BERT, donde fue el más fiel).
- **¿La atención es una explicación?** Es una **pista**: dice a dónde mira el modelo, no cuánto influye cada parte. En
  esta práctica fue menos fiel que LIME (texto) y que la oclusión (ECG).
- **¿Qué es la prueba de borrado?** Borrar lo que la explicación marca como importante y ver cuánto cae la confianza,
  comparado con borrar al azar y con borrar lo menos importante.
- **¿Por qué en visión se borra por parches?** Porque borrar píxeles sueltos al azar deja la foto “rara” (fuera de
  distribución) y la confianza cae por eso, no por lo borrado; con píxeles la conclusión se invertía.
- **¿Qué es un atajo (*shortcut*)?** Una pista fácil que correlaciona con la etiqueta pero no es la razón: el cielo
  para “avión”, la posición de la frase para “conclusión”, el sexo para el ingreso.
- **¿Cómo se mide el sesgo?** Comparando por grupo la tasa de selección (paridad demográfica), el TPR (igualdad de
  oportunidades) y el FPR. Y con contrafactuales: cambiar solo el sexo y volver a predecir.
- **¿Por qué no alcanza con quitar la columna sexo?** Porque otras columnas lo delatan (*Husband/Wife*). El modelo
  ciego tuvo las mismas brechas.
- **¿Qué son los pesos de clase “suavizados”?** La raíz cuadrada de los “balanced”: siguen favoreciendo a las clases
  raras pero sin pesos extremos (×41) que vuelven inestable el entrenamiento.
- **¿Por qué la LSTM de cuDNN da error con gradientes integrados?** cuDNN solo permite `backward` de una RNN en modo
  entrenamiento; en `eval` hay que desactivarlo (`torch.backends.cudnn.flags(enabled=False)`).
- **¿Por qué ROC-AUC además de accuracy y F1?** Mide qué tan bien **ordena** las probabilidades, sin depender del
  umbral 0.5. En multiclase: una curva por clase contra el resto, promediadas.
- **¿Por qué BERT mini y no BioBERT?** BioBERT/PubMedBERT tienen 110 M parámetros (10 veces más): en una GPU de 6 GB
  entra, pero tarda mucho más; BERT mini permite comparar directo con la P6. Es la mejora natural.

## Conceptos usados en esta práctica
**Nuevos:** [[explicabilidad]] · [[grad-cam]] · [[gradientes-integrados]] · [[attention-rollout]] · [[lime]] ·
[[shap]] · [[sesgo-y-equidad]] · [[roc-auc]] · [[batch-normalization]] · [[tf-idf]] · [[arbol-de-decision]] ·
[[random-forest]] · [[xgboost]]

**Ya vistos:** [[cnn]] · [[mlp]] · [[mapa-de-caracteristicas]] · [[aumento-de-datos]] · [[orden-de-ejes-nchw-nhwc]] ·
[[estandarizacion-z-score]] · [[lstm]] · [[rnn-bidireccional]] · [[mecanismo-de-atencion]] · [[series-de-tiempo]] ·
[[pesos-de-clase]] · [[desbalance-de-clases]] · [[transformer]] · [[auto-atencion]] · [[fine-tuning]] ·
[[tokenizacion-subword]] · [[one-hot-encoding]] · [[column-transformer]] · [[valores-faltantes]] · [[clasificacion]] ·
[[train-test-split]] · [[conjunto-de-validacion]] · [[fuga-de-informacion]] · [[early-stopping]] · [[dropout]] ·
[[optimizador-adam]] · [[curvas-de-aprendizaje]] · [[metricas-de-clasificacion]] · [[matriz-de-confusion]] ·
[[pytorch]]
