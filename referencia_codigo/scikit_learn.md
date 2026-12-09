---
titulo: Tutorial desde 0 — scikit-learn, XGBoost y XAI tabular (P1–P7)
tags: [referencia, codigo, scikit-learn, defensa]
categoria: referencia
---

# Tutorial desde 0: scikit-learn, XGBoost y XAI tabular (P1–P7)

> **Cómo usar esta guía:** este es un **tutorial desde cero**. No asume que ya sabes usar `scikit-learn`, `XGBoost`, `SHAP` ni `LIME`. Primero te enseña su filosofía con un ejemplo de juguete de 4 filas, luego recorre paso a paso todo lo que usas en **P1–P7**, y al final tienes un **⚡ Resumen exprés de 2 minutos** para repasar antes de entrar.
> **¿Ya la leíste?** Salta directo al [[#⚡ Resumen exprés (chuleta de 2 minutos antes de entrar)]].

---

## Capítulo 0 — ¿Qué es scikit-learn y cómo funciona con un ejemplo de 4 filas?

**Scikit-learn (`sklearn`)** es la caja de herramientas estándar de Python para Machine Learning clásico: sirve para **limpiar tablas**, **dividir datos sin hacer trampa**, **entrenar modelos clásicos/árboles** y **medir qué tan bien funcionó cualquier modelo** (incluso redes hechas en Keras o PyTorch).

Su genialidad es que **casi todas sus piezas hablan el mismo idioma de 3 verbos**:
1. **Crear el objeto vacío** eligiendo su configuración (todavía no vio ningún dato).
2. **`.fit(datos)`** → *estudia los datos y aprende su receta interna* (ej. saca el promedio, descubre categorías o ajusta pesos). Todo lo que aprendió queda guardado en atributos que terminan en guion bajo `_` (como `.mean_`, `.n_iter_`).
3. **`.transform(datos)`** (si es un limpiador) o **`.predict(datos)`** (si es un modelo) → *aplica la receta aprendida*.

### Ejemplo mínimo desde 0 (en 6 líneas)
Imagina que tienes alturas en centímetros `[160, 170, 180]` y quieres llevarlas a Z-score (media `0`, desviación `1`):
```python
from sklearn.preprocessing import StandardScaler
import numpy as np

alturas_train = np.array([[160], [170], [180]])   # tabla 2D (3 filas × 1 col)
escalador = StandardScaler()                      # 1. Creamos el objeto vacío
escalador.fit(alturas_train)                      # 2. Aprende: media=170, std=8.16
print(escalador.transform(alturas_train))         # 3. Aplica -> [[-1.22], [0.0], [1.22]]

persona_nueva = np.array([[175]])
print(escalador.transform(persona_nueva))         # Usa la MISMA media=170 de train -> [[0.61]]
```
*(Atajo: `escalador.fit_transform(alturas_train)` hace `.fit()` y `.transform()` juntos en 1 línea, pero **SOLO se usa en entrenamiento**.)*

---

## Capítulo 1 — La regla sagrada: el examen sin hacer trampa (`fit` vs `transform`)

Piensa en tus datos como preparar un examen universitario:
- **`train`** = tus **apuntes de estudio**.
- **`val`** = los **simulacros de examen** (para elegir hiperparámetros y cuándo parar).
- **`test`** = el **examen final sellado** que solo se abre al final para poner nota honesta.

```python
# ✅ CORRECTO (P6 CountVectorizer, P7 TfidfVectorizer / ColumnTransformer)
X_train_proc = preprocesador.fit_transform(X_train)   # estudia SOLO los apuntes
X_test_proc  = preprocesador.transform(X_test)        # aplica lo aprendido al examen

# ❌ PROHIBIDO — FUGA DE INFORMACIÓN (DATA LEAKAGE)
X_todo = StandardScaler().fit_transform(X)            # ¡sacó promedios espiando test antes de dividir!
X_test_mal = preprocesador.fit_transform(X_test)      # ¡inventó otra escala distinta para test!
```

> [!TIP] Prueba mental de 3 segundos para saber si algo es trampa
> Pregúntate: *"Si mañana en producción llega **1 solo cliente/paciente nuevo**, ¿podría hacer esto?"*
> - No puedes sacar la desviación estándar de 1 sola persona (`fit_transform(X_test)` es absurdo).
> - No podías conocer a ese paciente ayer (`fit_transform(X)` antes del split es espiar el futuro).
> - Lo único honesto es **aprender en `train` (`fit_transform`) y aplicar en lo nuevo (`transform`)**.

---

## Capítulo 2 — Cómo partir los datos (`train_test_split`, CV y grupos)

### 2.1. Partición normal con `train_test_split`
Corta tus datos en entrenamiento y prueba de una vez:
```python
# P2 (Pokémon 80/20), P3 (Fashion 50k/10k), P4 (CIFAR/SVHN 90/10), P7 (ECG 70/15/15, Adult 85/15)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEMILLA
)
```
- **`stratify=y` (vital con desbalance):** como repartir una baraja donde solo hay 2 ases y asegurarte de que ambos montones reciban la misma proporción.
  - P2 Pokémon (`8.12 %` legendarios), P4 SVHN (`2.98:1`), P7 Adult (`24.1 %` `>50K`) y P7 ECG5000 (`UB` es solo **`0.5 %`**, 24 latidos en total: sin `stratify=y`, `test` podría quedar con **0** ejemplos de `UB`).
- **`random_state=42`:** fija el azar para que siempre salga el mismo corte.

### 2.2. Cuándo está PROHIBIDO barajar al azar
1. **Series temporales (P5 Jena) = espiar el futuro:** ventanas consecutivas de 48 h comparten **47 de 48 horas**. Si barajas, las `13:00` cae en `train` y las `14:00` en `test` → **split cronológico estricto 70/15/15 sin barajar**.
2. **Datos agrupados (P5 ICBHI, P6 Tatoeba, P7 PubMed) = memorizar al individuo:** varios audios del mismo paciente/estetoscopio (ICBHI), varias traducciones de la misma frase inglesa (Tatoeba) o frases del mismo resumen clínico (PubMed) deben caer **todos juntos** en el mismo conjunto → **split por grupo** (`StratifiedGroupKFold` o split oficial por documento/frase).

### 2.3. Validación cruzada (`StratifiedKFold`) y torneo de modelos (`GridSearchCV`, P2)
Cuando tienes pocos datos (como 640 Pokémon en P2, con solo 52 legendarios en train), un solo simulacro puede salir bien o mal por pura suerte.
- **`StratifiedKFold(n_splits=5)`** parte `X_train` en **5 pliegues** manteniendo el `8.12 %` en cada uno: hace 5 rondas donde 4 pliegues entrenan y el 5.º valida, y te da el promedio ± desviación.
- **`GridSearchCV`** corre un **torneo interno SOLO dentro de `X_train`**: prueba todas las combinaciones (`4 × 2 × 3 = 24 comb. × 5 pliegues = 120 redes`), elige la mejor y la reentrena en el 100 % de `X_train` (`refit=True` por defecto).

```python
validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
f1_pliegues = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="f1")

parametros = {
    "red__hidden_layer_sizes": [(10,), (25,), (50, 25), (100, 50)],
    "red__learning_rate_init": [0.001, 0.01],
    "red__alpha": [0.0001, 0.01, 1.0],
}
busqueda = GridSearchCV(modelo, parametros, cv=validacion, scoring="f1", return_train_score=True)
busqueda.fit(X_train, y_train)
mejor_modelo = busqueda.best_estimator_
```
- **3 trampas clásicas de CV:**
  1. `shuffle=False` + `random_state=42` → lanza **`ValueError`** (contradicción).
  2. **`mean_test_score` en `cv_results_`** NO es `X_test`: es la media de los pliegues de **validación** dentro de `X_train`.
  3. **`return_train_score=True`** guarda la nota de train para diagnosticar sobreajuste (`~1.0` vs `0.76`) vs subajuste (`alpha=1.0`: `0.865` vs `0.633`).

### 2.4. `StratifiedGroupKFold` (P5 ICBHI — el truco del `7` y el `6`)
Para repartir **126 pacientes** en `~70 / 15 / 15` sin partir nunca a un paciente por la mitad y balanceando las 4 clases:
1. Partes el pastel en **7 porciones** (`n_splits=7`) y sacas 1 para `test` (`1/7 ≈ 15 %`, 18 pacientes). Quedan 6 porciones (`indices_resto`).
2. Partes esas 6 en **6** (`n_splits=6`) y sacas 1 para `val` (`1/7 ≈ 15 %`, 18 pacientes) y 5 para `train` (90 pacientes).
```python
divisor = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEMILLA)
indices_resto, indices_prueba = next(divisor.split(X_icbhi, y_icbhi, grupos_pacientes))
divisor = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEMILLA)
pos_train, pos_val = next(divisor.split(X_icbhi[indices_resto], y_icbhi[indices_resto],
                                        grupos_pacientes[indices_resto]))
```

---

## Capítulo 3 — Limpiar tablas automáticamente (`ColumnTransformer` + `Pipeline`)

### 3.1. Las 3 piezas de limpieza (en orden lógico)
1. **`SimpleImputer` (tapar huecos `NaN`):** va primero porque nadie más sabe operar con `NaN`. Exige tabla 2D (`df[["col"]]`). En P2 rellena `Type2` (`48.25 %` vacío) con `strategy="constant", fill_value="None"`. (También existe `"median"` para numéricas con outliers y `"most_frequent"`.)
2. **`OneHotEncoder` (palabras → interruptores `0/1`):** convierte categorías (`Fire`, `Water`…) en columnas `0/1` para no inventar órdenes falsos.
   - `handle_unknown="ignore"` es obligatorio: si en `val`/`test` aparece una categoría que no estuvo en `train` (ej. `Type1="Flying"` en P2 o `pais="Holand-Netherlands"` en P7 Adult), pone ceros en vez de romper con `ValueError: Found unknown categories`.
   - `sparse_output=False` entrega array denso normal para poder armar DataFrames (P1, P7).
3. **`StandardScaler` (Z-score $z = (x - \mu)/\sigma$):** deja cada columna numérica en media `0` y desv. `1` usando **`ddof=0`** (poblacional, $\div n$; a diferencia de `pandas.std()` y Weka que usan `ddof=1`, $\div (n-1)$).
   - **Cuándo SÍ escalar:** modelos con gradientes/distancias (`MLPClassifier`, `LogisticRegression`, redes neuronales). En P2, quitar `StandardScaler` hundió el F1 de **`0.699` a `0.435`**.
   - **Cuándo NO escalar:** árboles (`DecisionTree`, `RandomForest`, `XGBoost`), porque solo preguntan orden (`edad > 35?`). En P7 Adult los dejamos en `"passthrough"` para leer reglas y gráficos SHAP en años y dólares reales. *(Y en imágenes `uint8` usamos `/ 255.0`, que tiene rango físico fijo `[0, 255]` y cero fuga.)*

### 3.2. La fábrica completa: `ColumnTransformer` (en paralelo) + `Pipeline` (en serie)

```text
Tabla cruda (columnas mezcladas)
     │
     ├── Carril A (numéricas)   ──► [ StandardScaler ] o [ "passthrough" ] ──┐
     │                                                                       ├──► Pipeline (en serie) ──► [ Modelo ]
     └── Carril B (categóricas) ──► [ SimpleImputer ──► OneHotEncoder ]    ──┘
           └─────────── ColumnTransformer (en paralelo) ────────────────┘
```

```python
# P2 Pokémon — 2 carriles paralelos + red neuronal en serie
procesador_categorico = Pipeline([
    ("imputador", SimpleImputer(strategy="constant", fill_value="None")),
    ("one_hot", OneHotEncoder(handle_unknown="ignore")),
])
preprocesador = ColumnTransformer([
    ("numericas", StandardScaler(), columnas_numericas),       # en ablación P2: "passthrough"
    ("categoricas", procesador_categorico, columnas_categoricas),
])
modelo = Pipeline([
    ("preprocesamiento", preprocesador),
    ("red", MLPClassifier(hidden_layer_sizes=(50, 25), activation="relu", solver="adam",
                          max_iter=500, random_state=SEMILLA)),
])
modelo.fit(X_train, y_train)          # fit_transform(X_train) -> red.fit(...)
modelo.predict(X_test)                # transform(X_test)      -> red.predict(...)
modelo.named_steps["red"].n_iter_     # accede al paso interno (modelo.n_iter_ da AttributeError)
```
- **Por qué el `Pipeline` blinda la validación cruzada:** `cross_val_score` y `GridSearchCV` clonan el `Pipeline` entero en cada pliegue, ajustando medias y categorías **solo en los 4 pliegues de entrenamiento**.
- **`remainder` en `ColumnTransformer`:** por defecto `"drop"` (borra columnas no listadas); en P7 RegLog usamos `remainder="passthrough"` para escalar solo las 5 numéricas y dejar intactas las 86 dummies. `.get_feature_names_out()` devuelve los nombres finales (`verbose_feature_names_out=False` en P7 para nombres limpios en SHAP).
- **Sintaxis `paso__parametro` (doble guion bajo `__`):** significa *"entra al paso `'red'` y modifica `alpha`"*. Sin `"red__"`, `GridSearchCV` lanza `ValueError: Invalid parameter`.

---

## Capítulo 4 — Convertir texto a números sin redes (`CountVectorizer` vs `TfidfVectorizer`)

Las computadoras no leen letras. Si tienes un modelo clásico (como `LogisticRegression`), conviertes cada frase en una fila de números de dos maneras (matrices **dispersas**, casi todo ceros):

```python
# P6 SNLI (Celda 33) — línea base "solo hipótesis" (62.55 % acc sin leer la premisa!)
vectorizador = CountVectorizer(ngram_range=(1, 2), min_df=3, binary=True)
X_hip_train  = vectorizador.fit_transform(snli_train["hypothesis"])
X_hip_prueba = vectorizador.transform(tablas_snli["prueba"]["hypothesis"])

# P7 PubMed (Celda 55) — línea base transparente (190 137 términos, 82.28 % acc)
vectorizador = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000)
X_tfidf_train  = vectorizador.fit_transform(pubmed["train"]["texto"])
X_tfidf_prueba = vectorizador.transform(pubmed["test"]["texto"])
```
- **`CountVectorizer`:** lista de asistencia (cuenta cada palabra/par, o `0/1` con `binary=True`). `"the"` pesa igual que `"sleeping"`.
- **`TfidfVectorizer`:** premia palabras frecuentes en *esta* frase (**TF**) pero **raras en el resto del corpus** (**IDF**), bajando el volumen a `"the"`/`"of"` y subiéndolo a pistas clínicas (`"randomly"`, `"p = @"`). `sublinear_tf=True` cambia `tf` por $1 + \log(\text{tf})$ para que repetir una palabra 10 veces no domine la frase.
- **`ngram_range=(1, 2)`:** incluye palabras sueltas y pares consecutivos (`"no"`, `"not good"`). `min_df=3`: ignora erratas que salen en menos de 3 documentos.
- **Diferencia con `nn.Embedding` (P5–P7):** Count/TF-IDF son "bolsas de palabras" (pierden el orden y son matrices dispersas enormes); `Embedding` aprende vectores densos conservando orden y similitud semántica.

---

## Capítulo 5 — Cómo piensan tus 5 modelos clásicos y árboles (P2, P6, P7)

| Modelo | Cómo piensa (en 1 línea) | Uso real y notas clave |
|---|---|---|
| **`LogisticRegression`** | Traza **una frontera recta** ponderando cada columna con un peso `+` o `-`. | P6 SNLI solo hipótesis (`0.6255`); P7 ECG (`0.8987`), PubMed (`0.8228`), Adult (`0.8524`, AUC `0.9049`). **Transparente**; `C` menor = más regularización L2; requiere escalar en tabular (`Pipeline` en Adult). |
| **`MLPClassifier`** | Apila varias capas de rectas dobladas (`relu`) para curvas complejas. | P2 Pokémon (CV F1 `0.760`, test F1 `0.52`). Atributos `.loss_curve_`, `.n_iter_`. Muy sensible a escala; sin GPU ni control fino de capas. |
| **`DecisionTreeClassifier`** | Un juego de **"¿Quién es quién?"** con preguntas sí/no (`edad > 35?`). | P7 PubMed atajo posicional (`0.6941`, `max_depth=8`); P7 Adult (`0.8447`, `max_depth=4`, `0.04 s`, dibujado con `plot_tree`). **100 % legible**; sin `max_depth` sobreajusta memorizando filas. |
| **`RandomForestClassifier`** | **300 árboles independientes votando en democracia** (*bagging*). | P7 ECG (`0.9507` acc, `min_samples_leaf=2`, `class_weight="balanced"`); P7 Adult (`0.8659`, AUC `0.9162`, `0.98 s`). Muy robusto, no requiere escalar; su `.feature_importances_` (Gini) se sesga a variables continuas. |
| **`XGBClassifier`** (`xgboost`) | **Carrera de relevos de árboles** (*boosting*): cada árbol nuevo corrige los errores de los anteriores. | P7 Adult (**`0.8736`**, F1 `0.8149`, **AUC `0.9278`**, `n_estimators=2000`, `lr=0.05`, `max_depth=5`, `subsample=0.8`, `colsample_bytree=0.8`, `early_stopping_rounds=50` sobre `eval_set=[(X_val, y_val)]` → para en ronda `429`, `1.17 s`). |

- **`.predict(X)` vs `.predict_proba(X)`:** `.predict()` cierra el veredicto (`0/1` o `0..C-1` en umbral `0.5`); `.predict_proba()` devuelve la matriz `(N, C)` de probabilidades (obligatoria para `roc_auc_score`, mover umbrales como `>= 0.3` en P2 o `P(Normal) < 0.70` en P7 ECG, y LIME). En XGBoost, `.predict(X, output_margin=True)` devuelve **log-odds** (antes de la sigmoide).

---

## Capítulo 6 — Métricas de evaluación sin fórmulas de memoria (`sklearn.metrics`)

> [!WARNING] Regla inquebrantable: siempre `(y_true, y_pred)` — primero la VERDAD, luego tu PREDICCIÓN
> Si los inviertes **no da error**, pero transpone la matriz de confusión e intercambia *precision* por *recall*.

- **Accuracy:** % de aciertos totales. Funciona con clases balanceadas (Fashion-MNIST, CIFAR-10, IMDB, SNLI), pero **miente con desbalance** (decir siempre "No legendario" da **`91.88 %`** en P2; siempre "Normal" da **`56.4 %`** en P5 ICBHI).
- **Precision vs Recall (analogía de la alarma de incendios):**
  - **Precision** ($\frac{VP}{VP+FP}$): *"Cuando sonó la alarma, ¿cuántas veces hubo fuego real?"*
  - **Recall / Sensibilidad / TPR** ($\frac{VP}{VP+FN}$): *"De todos los fuegos reales, ¿cuántos detecté?"*
- **F1 (`f1_score(..., average=...)` — analogía de elecciones):**
  - `"binary"` = solo la clase positiva `1` (P2, P5 IMDB).
  - `"macro"` = *un país, un voto*: promedio simple entre clases → **ideal con desbalance multiclase** (P5 ICBHI, P7 ECG) porque una clase rara pesa igual que la mayoría.
  - `"weighted"` = *voto por población*: pondera por tamaño → la clase mayoritaria esconde fallos en las raras.
  - `"micro"` = suma global de VP/FP/FN (= `accuracy` en multiclase de 1 etiqueta).
- **ROC-AUC (`roc_auc_score` — ranking de sospechosos):** si tomas al azar 1 positivo y 1 negativo, ¿qué probabilidad hay de que el modelo haya puesto al positivo con puntaje más alto? (`0.5` = moneda al aire, `1.0` = perfecto). Evalúa todos los umbrales a la vez → **EXIGE probabilidades**, nunca `.predict()`!
  - Binario: `roc_auc_score(y_real, probs[:, 1])` (Adult; en ECG binario `1 - probs[:, 0]`).
  - Multiclase: `roc_auc_score(y_real, probs, multi_class="ovr", average="macro")`.
- **Matriz de confusión (`ConfusionMatrixDisplay`):** **Filas = realidad (`True`), Columnas = predicción (`Predicted`)**. Usa `values_format="d"` para evitar `1.1e+04`, y `zero_division=0` + `labels=[...]` en `classification_report` si alguna clase tuvo 0 predicciones (ICBHI).
- **Regresión (P5 Jena en °C):** **MAE** promedia el error tal cual; **RMSE** ($\sqrt{\text{MSE}}$) eleva primero al cuadrado antes de promediar, así un error grande (`10 °C`) castiga **4×** más que uno de `5 °C` (siempre $\text{RMSE} \ge \text{MAE}$).

---

## Capítulo 7 — Explicabilidad tabular y de texto desde 0 (P7)

1. **`permutation_importance` ("desconectar un cable en el examen"):** en **`test`** (jamás en `train`, o premiaría memorización), baraja una columna al azar y mide cuánto cae `roc_auc`. Global y agnóstica, sin signo (`+`/`-`).
2. **`shap.TreeExplainer` ("repartir el mérito justo en un equipo"):** calcula valores de Shapley **exactos** para XGBoost en espacio **log-odds** (`output_margin=True`, antes de la curva sigmoide no lineal). Cumple **aditividad exacta**: $\text{base\_value} + \sum \text{SHAP}_j = f(x)$ (error máximo `1.24e-5` en P7 Adult!), lo que nos permite **sumar las 91 dummies one-hot** para recuperar los **12 atributos** legibles (`shap_por_atributo`). Fidelidad en Adult: **`6.43×` azar**.
3. **`LimeTabularExplainer` / `LimeTextExplainer` ("lupa local con una recta"):** se para en 1 ejemplo, crea miles de vecinos perturbándolo y ajusta una mini-recta local.
   - En Adult tabular (`categorical_features=...` obligatorio para no inventar `sexo_Female = 0.73`), pierde contra SHAP (**`2.90×` azar**) porque entre 91 columnas one-hot premia ausencias raras (`pais_France=0`).
   - En PubMed texto (`bow=False` para tratar cada posición de palabra por separado y alinear con `word_ids` de BERT), **gana con `8.77×` azar** superando a Atención `[CLS]` (`4.92×`) y *Rollout* (`5.43×`).

---

## Capítulo 8 — Simulador de 12 preguntas relámpago

1. **`StandardScaler().fit_transform(X)` antes del split:** fuga de información — medias/desviaciones espiaron `test`.
2. **`Pipeline` dentro de `cross_val_score`/`GridSearchCV`:** clona y ajusta el preprocesamiento dentro de cada pliegue → cero fuga entre pliegues.
3. **`"red__alpha"` y `mean_test_score` en `GridSearchCV`:** `__` apunta al paso `"red"` del `Pipeline`; `mean_test_score` es el promedio de los pliegues de **validación** internos, NO `X_test`.
4. **Quitar `handle_unknown="ignore"` en `OneHotEncoder`:** crashea con `ValueError: Found unknown categories` si aparece `Flying` o `Holand-Netherlands` en val/test.
5. **Por qué NO `train_test_split` aleatorio en Jena ni ICBHI:** fuga temporal (47/48 h compartidas → split cronológico) y fuga por paciente/estetoscopio (`StratifiedGroupKFold`).
6. **`StandardScaler` vs `pandas.std()`:** `ddof=0` (divide entre $n$) vs `ddof=1` (divide entre $n-1$, igual que Weka).
7. **Por qué escalar MLP/RegLog y NO árboles:** gradientes y L2 dependen de la escala (sin escalar, P2 cae `0.699 → 0.435`); los árboles solo comparan orden (`>`) y dejar `"passthrough"` mantiene reglas y SHAP legibles.
8. **F1 `"macro"` vs `"weighted"` vs `"binary"`:** `"binary"` solo clase `1`; `"macro"` pesa todas las clases igual (ideal desbalance); `"weighted"` queda dominado por la mayoría.
9. **Pasar `.predict()` en vez de `.predict_proba()[:, 1]` a `roc_auc_score`:** fallo silencioso que colapsa el ranking a un solo umbral (`0.5`), subestimando el AUC real.
10. **Invertir `(y_true, y_pred)` en `confusion_matrix` / `classification_report`:** fallo silencioso que transpone la matriz e intercambia precision por recall.
11. **`CountVectorizer` vs `TfidfVectorizer` vs `Embedding`:** bolsa dispersa sin orden (Count cuenta crudo; TF-IDF pondera rareza IDF y `sublinear_tf` suaviza repeticiones) vs vectores densos con orden y semántica (`Embedding`).
12. **Por qué verificar aditividad de TreeSHAP con `output_margin=True`:** los árboles suman en log-odds **antes** de la sigmoide no lineal (`error 1.24e-5`).

---

## ⚡ Resumen exprés (chuleta de 2 minutos antes de entrar)

- **Regla sagrada:** `.fit()` / `.fit_transform()` **SOLO en `train`**; `.transform()` / `.predict()` en `val` y `test`.
- **Splits:** normal → `train_test_split(..., stratify=y, random_state=42)`; series temporales → **cronológico** (P5 Jena); grupos/pacientes/documentos → **`StratifiedGroupKFold`** (`n_splits=7` → `n_splits=6` para 70/15/15 en P5 ICBHI).
- **Preprocesamiento:** orden `SimpleImputer` (2D `df[["col"]]`) → `OneHotEncoder(handle_unknown="ignore")` → `StandardScaler` (`ddof=0`; **SÍ** en MLP/RegLog, **NO** en árboles). `ColumnTransformer` = **en paralelo**; `Pipeline` = **en serie** (blinda CV; parámetros con `paso__param`).
- **Texto clásico:** `CountVectorizer` cuenta crudo; `TfidfVectorizer(sublinear_tf=True)` premia rareza IDF y amortigua repeticiones.
- **Modelos:** RegLog (frontera recta, `C` menor = más L2), MLP (curvas, sensible a escala), Árbol (reglas legibles con `max_depth`), RF (300 árboles independientes), XGBoost (relevos con `early_stopping_rounds` en `val`). `.predict_proba()` obligatorio para ROC-AUC y umbrales.
- **Métricas:** siempre **`(y_true, y_pred)`**. Desbalance multiclase → **F1 `macro`**. Matriz: **filas = verdad, columnas = predicción**. Regresión: **RMSE** castiga outliers más que **MAE**.
- **XAI:** `permutation_importance` en **`test`**; `TreeExplainer` exacto en **log-odds (`output_margin=True`)** (`6.43×` en Adult); `LIME` local/agnóstico (`8.77×` en PubMed con `bow=False`, `2.90×` en Adult).
