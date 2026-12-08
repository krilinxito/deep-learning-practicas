---
titulo: Referencia rápida de código — scikit-learn, XGBoost y XAI tabular
tags: [referencia, codigo, scikit-learn, defensa]
categoria: referencia
---

# Referencia rápida de código — scikit-learn, XGBoost y XAI tabular

> **Guía de defensa oral (escaneo en segundos):** cada clase, parámetro y trampa coincide con lo usado en **P2** (Pokémon), **P3** (Fashion-MNIST), **P4** (CIFAR-10/SVHN), **P5** (Jena/IMDB/ICBHI), **P6** (Tatoeba/SNLI) y **P7** (CIFAR/ECG5000/PubMed/Adult).

---

## 1. La regla sagrada: `fit` vs `transform` vs `fit_transform` (y fuga de información)

| Método | Qué hace internamente | Dónde se llama |
|---|---|---|
| `.fit(X_train[, y_train])` | **Aprende** parámetros de los datos (medias/stds, categorías, vocabulario o pesos del modelo). **No modifica `X`**. | **Solo en `train`** |
| `.transform(X)` | **Aplica** la transformación usando los parámetros ya aprendidos en `.fit()`. Jamás recalcula nada. | `train` (si ya hiciste `fit`), **`val`** y **`test`** |
| `.fit_transform(X_train)` | Atajo de `.fit(X_train)` + `.transform(X_train)` en un paso. | **EXCLUSIVO de `train`** |
| `.predict(X)` / `.predict_proba(X)` | En estimadores/pipelines, aplica internamente `.transform(X)` y predice clases o probabilidades. | `train`, `val`, `test` |

```python
# CORRECTO (sin fuga) — P6 CountVectorizer, P7 TfidfVectorizer / ColumnTransformer
X_train_proc = preprocesador.fit_transform(X_train)   # aprende SOLO de train
X_test_proc  = preprocesador.transform(X_test)        # aplica parámetros de train

# PROHIBIDO (FUGA DE INFORMACIÓN / DATA LEAKAGE)
X_todo = StandardScaler().fit_transform(X)            # media/std vieron test ANTES del split!
X_test_mal = preprocesador.fit_transform(X_test)      # recalcula otra escala distinta en test!
```

> [!WARNING] ¿Qué ocurre si haces `fit` sobre todo el dataset antes de dividir?
> 1. **Fuga de información:** las medias/desviaciones (`StandardScaler`), categorías (`OneHotEncoder`) o frecuencias de palabras (`TfidfVectorizer` / `CountVectorizer`) absorben información estadística de `val`/`test`.
> 2. **Evaluación tramposa:** las métricas en `test` salen artificialmente infladas y en producción (donde llegan datos de uno en uno) el rendimiento cae.

---

## 2. División de datos y Validación Cruzada (sin fuga)

### A. `train_test_split` — cuándo SÍ y cuándo NO usarlo

```python
# P2 (Pokémon 80/20), P3 (Fashion-MNIST 50k/10k), P4 (CIFAR/SVHN 90/10), P7 (ECG5000 70/15/15, Adult 85/15)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEMILLA
)
```

- **`stratify=y` (VITAL con desbalance):** mantiene exactamente la misma proporción de clases en `train` y `test` (ej. P2 Pokémon `8.12 %` legendarios; P4 SVHN `2.98:1`; P7 Adult `24.1 %` `>50K`; P7 ECG5000 `0.5 %` clase `UB`, solo 24 latidos en todo el dataset — sin `stratify=y`, `test` podría quedar con **0** ejemplos de `UB`).
- **`random_state=SEMILLA` (`42`):** garantiza la misma partición en cada corrida.
- **Cuándo está PROHIBIDO el split aleatorio (`train_test_split`):**
  1. **Series temporales (P5 Jena):** ventanas consecutivas comparten 47 de 48 horas; un split aleatorio mete el futuro en `train` → **split cronológico estricto 70/15/15 sin barajar**.
  2. **Datos agrupados (P5 ICBHI, P6 Tatoeba, P7 PubMed):** si un mismo paciente (ICBHI), una misma frase inglesa con varias traducciones (Tatoeba) o frases del mismo resumen clínico (PubMed) caen en `train` y `test`, el modelo memoriza al grupo → **split por grupo** (`StratifiedGroupKFold` o split oficial por documento/frase).

### B. `StratifiedKFold`, `cross_val_score` y `GridSearchCV` (P2 Pokémon)

```python
validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

# Evalúa el Pipeline clonándolo 5 veces (ajusta preprocesamiento DENTRO de cada pliegue)
f1_pliegues = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="f1")

# Búsqueda de hiperparámetros (24 comb. x 5 pliegues = 120 redes) SOLO sobre X_train
parametros = {
    "red__hidden_layer_sizes": [(10,), (25,), (50, 25), (100, 50)],
    "red__learning_rate_init": [0.001, 0.01],
    "red__alpha": [0.0001, 0.01, 1.0],
}
busqueda = GridSearchCV(modelo, parametros, cv=validacion, scoring="f1", return_train_score=True)
busqueda.fit(X_train, y_train)
mejor_modelo = busqueda.best_estimator_   # ya reentrenado en todo X_train (refit=True por defecto)
```

| Detalle trampa | Qué responder al instante |
|---|---|
| `StratifiedKFold` vs `KFold` | `KFold` no preserva el `8.12 %` de legendarios por pliegue; un pliegue podría quedar con 4 positivos y otro con 16, disparando la varianza de F1. |
| `shuffle=False` + `random_state=42` | Lanza **`ValueError`** en scikit-learn (`random_state` no tiene efecto sin barajar). |
| `mean_test_score` en `cv_results_` | **NO es `X_test`**: en terminología de sklearn es la media sobre los **pliegues de validación** dentro de `X_train`. `X_test` nunca entra a `busqueda.fit()`. |
| `return_train_score=True` | Guarda `mean_train_score` para diagnosticar **sobreajuste** (train `~1.0` vs val `0.76`) vs **subajuste** (`alpha=1.0`, train `0.865` / val `0.633`). |

### C. `StratifiedGroupKFold` (P5 ICBHI — pacientes completos sin fuga)

```python
# Separa 126 pacientes en ~70/15/15 (90 train / 18 val / 18 test) con 0 pacientes repetidos
divisor = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEMILLA)
indices_resto, indices_prueba = next(divisor.split(X_icbhi, y_icbhi, grupos_pacientes))

divisor = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEMILLA)
pos_train, pos_val = next(divisor.split(X_icbhi[indices_resto], y_icbhi[indices_resto],
                                        grupos_pacientes[indices_resto]))
```

- **Qué garantiza:** todos los ciclos respiratorios de un mismo paciente (`grupos_pacientes`) caen en el mismo conjunto **y** trata de equilibrar las 4 clases entre splits. `next(divisor.split(...))` toma el primer pliegue (`1/7 ≈ 15 %` para test; `1/6` de `6/7 = 1/7 ≈ 15 %` para val).

---

## 3. Preprocesamiento, `ColumnTransformer` y `Pipeline`

### A. Transformadores individuales

| Clase | Fórmula / comportamiento | Parámetros clave en el repo | Trampa típica de defensa |
|---|---|---|---|
| `SimpleImputer` | Rellena `NaN` aprendiendo en `train`. Exige entrada **2D** (`df[["col"]]`). | `strategy="constant", fill_value="None"` (P2 `Type2`, 48.25 % nulo estructural). También `"median"` (numéricas con outliers) y `"most_frequent"` (categóricas). | Debe ir **antes** de `OneHotEncoder` o `StandardScaler`. |
| `StandardScaler` | Z-score: $z = \frac{x - \mu}{\sigma}$ con **`ddof=0`** (desviación poblacional, divide entre $n$). | Sin parámetros obligatorios. Usado en P2 (`MLPClassifier`) y P7 (`LogisticRegression` en Adult). | `pandas.std()` usa `ddof=1` (muestral, como Weka). **Cuándo Z-score vs Min-Max (`/ 255.0`):** Z-score para tablas con escalas/unidades distintas (`HP` vs `ganancia_capital`); Min-Max `/ 255.0` para imágenes `uint8` con rango teórico fijo `[0, 255]` (y no aprende nada → cero fuga). **Los árboles no necesitan escalar.** |
| `OneHotEncoder` | Convierte cada categoría en columnas binarias `0/1`. | `handle_unknown="ignore"` (P2 y P7); `sparse_output=False` (P7 Adult, devuelve array denso para crear `DataFrame` con nombres de columnas). | **Si quitas `handle_unknown="ignore"`:** en cuanto aparezca una categoría no vista en `train` (ej. `Type1="Flying"` en un pliegue de P2 o `pais="Holand-Netherlands"` en P7 Adult), lanza **`ValueError: Found unknown categories`**. Con `"ignore"`, codifica toda la fila en ceros sin romper. |

### B. `ColumnTransformer` (paralelo por columnas) + `.get_feature_names_out()`

```python
# P2 Pokémon — 2 carriles paralelos (6 numéricas + 3 categóricas -> 49 columnas)
procesador_categorico = Pipeline([
    ("imputador", SimpleImputer(strategy="constant", fill_value="None")),
    ("one_hot", OneHotEncoder(handle_unknown="ignore")),
])
preprocesador = ColumnTransformer([
    ("numericas", StandardScaler(), columnas_numericas),       # en ablación P2: "passthrough"
    ("categoricas", procesador_categorico, columnas_categoricas),
])

# P7 Adult — 5 numéricas intactas para árboles + 7 categóricas one-hot -> 91 columnas
transformador_arboles = ColumnTransformer([
    ("numericas", "passthrough", NUMERICAS_ADULT),
    ("categoricas", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS_ADULT),
], verbose_feature_names_out=False)
nombres_columnas = list(transformador_arboles.get_feature_names_out())
```

- **`remainder`:** por defecto es `"drop"` (descarta columnas no listadas). En P7 Regresión Logística se usa `remainder="passthrough"` para escalar solo índices `0..4` y dejar pasar las `86` dummies `0/1` sin tocar.
- **`get_feature_names_out()`:** devuelve los nombres exactos de las columnas transformadas (con prefijos `numericas__HP`, `categoricas__Type1_Fire` en P2; o nombres limpios sin prefijo con `verbose_feature_names_out=False` en P7 para `plot_tree` y SHAP).

### C. `Pipeline` (serie) — por qué elimina la fuga en CV y sintaxis `paso__parametro`

```python
# P2 Pokémon: serie completa (preprocesamiento -> red)
modelo = Pipeline([
    ("preprocesamiento", preprocesador),
    ("red", MLPClassifier(hidden_layer_sizes=(50, 25), activation="relu", solver="adam",
                          max_iter=500, random_state=SEMILLA)),
])
modelo.fit(X_train, y_train)                   # fit_transform(X_train) -> red.fit(...)
modelo.predict(X_test)                         # transform(X_test)      -> red.predict(...)
modelo.named_steps["red"].n_iter_              # baja al estimador interno (modelo.n_iter_ da AttributeError)
```

- **`Pipeline` vs `ColumnTransformer`:** `Pipeline` encadena pasos **en serie** (uno tras otro sobre los mismos datos); `ColumnTransformer` aplica transformadores **en paralelo a distintos grupos de columnas** y concatena horizontalmente.
- **Por qué elimina la fuga dentro de CV:** al pasar el `Pipeline` a `cross_val_score` o `GridSearchCV`, en cada uno de los 5 pliegues scikit-learn ejecuta `fit_transform` **solo sobre los 4 pliegues de entrenamiento** y `transform` sobre el pliegue de validación. Escalar fuera antes de CV filtra medias del pliegue de validación.
- **Sintaxis `paso__parametro` (doble guion bajo `__`):** en `GridSearchCV`, conecta el nombre del paso en el `Pipeline` con el parámetro del estimador (`"red__alpha"`, `"red__hidden_layer_sizes"`, `"red__learning_rate_init"`). Sin el prefijo `red__`, lanza `ValueError: Invalid parameter`.

---

## 4. Vectorización de texto (P6 y P7)

```python
# P6 SNLI (Celda 33) — línea base "solo hipótesis" (62.55 % acc sin leer la premisa!)
vectorizador = CountVectorizer(ngram_range=(1, 2), min_df=3, binary=True)
X_hip_train  = vectorizador.fit_transform(snli_train["hypothesis"])
X_hip_prueba = vectorizador.transform(tablas_snli["prueba"]["hypothesis"])

# P7 PubMed 20k RCT (Celda 55) — línea base interpretable (190 137 términos, 82.28 % acc)
vectorizador = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000)
X_tfidf_train  = vectorizador.fit_transform(pubmed["train"]["texto"])
X_tfidf_prueba = vectorizador.transform(pubmed["test"]["texto"])
```

| Método | Qué produce | Parámetros clave | Diferencia conceptual clave |
|---|---|---|---|
| **`CountVectorizer`** (P6) | Matriz **dispersa** `(N, V)` con conteos de palabras/n-gramas (o `0/1` con `binary=True`). | `ngram_range=(1, 2)` (unigramas+bigramas), `min_df=3` (ignora palabras en <3 docs), `binary=True`. | Trata todas las palabras igual: `"the"` pesa tanto como `"sleeping"` o `"no"`. |
| **`TfidfVectorizer`** (P7) | Matriz **dispersa** `(N, V)` ponderada por $\text{TF} \times \text{IDF}$: premia palabras frecuentes en la frase pero **raras en el corpus**. | `sublinear_tf=True` usa $1 + \log(\text{tf})$ (evita que repetir una palabra 10× domine), `max_features=200000`. | Reduce automáticamente el peso de *stopwords* (`the`, `of`) y destaca jerga médica (`randomly`, `p = @`, `ci`). |
| **`nn.Embedding` / `layers.Embedding`** (P5, P6, P7) | Tensor **denso** `(lote, pasos, d)` de vectores aprendidos por gradiente (ej. `d=64` o `256`). | `vocab_size`, `embedding_dim`. | **Conserva el orden secuencial** y aprende similitud semántica entre palabras; BoW/TF-IDF **destruyen el orden** (bolsa de palabras) y todas las columnas son ortogonales. |

---

## 5. Modelos clásicos y árboles (P2, P6 y P7)

| Modelo | Parámetros clave en el repo | Dónde se usa | `.predict()` vs `.predict_proba()` | Ventaja / límite |
|---|---|---|---|---|
| **`LogisticRegression`** | `max_iter=1000` o `3000`, `C=1.0` o `2.0` (inverso de regularización L2: menor `C` = más regularización), `class_weight="balanced"` (P7 ECG). | P6 SNLI solo hipótesis (`0.6255`); P7 ECG (`0.8987`), PubMed TF-IDF (`0.8228`), Adult (`0.8524`, AUC `0.9049`). | `.predict()` devuelve clase; `.predict_proba()` devuelve `(N, C)` vía sigmoide/softmax. | **Intrínsecamente interpretable** (coeficientes con signo) y muy rápida; **requiere escalar** en tabular (P7 Adult usa `Pipeline` con `StandardScaler`) y solo separa fronteras lineales. |
| **`MLPClassifier`** | `hidden_layer_sizes=(50, 25)` / `(25,)`, `activation="relu"`, `solver="adam"`, `max_iter=500`, `alpha=0.01` (L2), `learning_rate_init=0.001`, `random_state=42`. Atributos: `.loss_curve_`, `.n_iter_`. | P2 Pokémon (mejor CV F1 `0.760`, test F1 `0.52`). | `.predict()` usa umbral `0.5`; `.predict_proba()[:, 1]` permite bajar umbral (ej. `>= 0.3`) para subir recall. | Captura no linealidades; **muy sensible a escala** (sin `StandardScaler` F1 cae de `0.699` a `0.435`), sin soporte GPU ni control fino de capas (para eso Keras/PyTorch). |
| **`DecisionTreeClassifier`** | `max_depth=4` (Adult) / `8` (PubMed solo posición), `random_state=42`. Visualización: `plot_tree(..., feature_names=..., class_names=..., filled=True, proportion=True, impurity=False)`. | P7 PubMed atajo posicional (`0.6941` sin texto); P7 Adult (`0.8447`, AUC `0.8705`, `0.04 s`). | `.predict()` = clase mayoritaria de la hoja; `.predict_proba()` = proporciones de clase en la hoja. | **100 % transparente** en reglas humanas (sin escalar); si quitas `max_depth` (`None`) **sobreajusta** memorizando y pierde toda legibilidad. |
| **`RandomForestClassifier`** | `n_estimators=300`, `min_samples_leaf=2` (ECG) / `5` (Adult), `class_weight="balanced"` (ECG), `n_jobs=-1`, `random_state=42`. Atributo: `.feature_importances_` (MDI/Gini). | P7 ECG (`0.9507` acc, mejor en 5 clases); P7 Adult (`0.8659`, AUC `0.9162`, `0.98 s`). | Promedia probabilidades de los 300 árboles independientes (bagging). | Robusto, casi no requiere escalado ni tuning fino; caja negra respecto a reglas simples e importancia Gini sesgada hacia variables continuas/de alta cardinalidad. |
| **`XGBClassifier`** (`xgboost`) | `n_estimators=2000`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric="logloss"`, `early_stopping_rounds=50`, `n_jobs=-1` *(para desbalance severo existe `scale_pos_weight = neg / pos`)*. Entrena con `eval_set=[(X_val, y_val)]`. | P7 Adult (`0.8736` acc, F1 `0.8149`, **AUC `0.9278`**, para en `best_iteration=429`, `1.17 s`) + `modelo_ciego`. | `.predict_proba()[:, 1]` = probabilidad sigmoide; `.predict(X, output_margin=True)` = **log-odds** (espacio aditivo exacto de TreeSHAP). | Rey en datos tabulares + soporte exacto de `shap.TreeExplainer`; necesita `eval_set` de **validación** (jamás `test`!) para `early_stopping_rounds` y requiere XAI post-hoc. |

> [!TIP] `.predict()` vs `.predict_proba()` (regla de bolsillo)
> - `.predict(X)` devuelve **etiquetas discretas** (`0/1` o `0..C-1`) aplicando umbral fijo `0.5` (o `argmax`).
> - `.predict_proba(X)` devuelve matriz `(N, C)` con probabilidades que suman `1` por fila. Es **obligatorio** para `roc_auc_score`, `RocCurveDisplay`, mover el umbral de decisión (`(probs[:, 1] >= 0.3).astype(int)`), auditorías de confianza (P5 IMDB, P7 ECG `P(Normal) < 0.70`) y LIME.

---

## 6. Métricas de evaluación y XAI tabular (usadas en TODO el repo, incluso con Keras y PyTorch)

> **Regla de oro de firma en scikit-learn:** **SIEMPRE `(y_true, y_pred)`** — primero lo real, segundo lo predicho. Invertirlos es un **fallo silencioso**: intercambia *precision* por *recall* y transpone la matriz de confusión.

### A. Clasificación (`sklearn.metrics`)

| Función | Uso real en el repo | Detalle crítico de defensa |
|---|---|---|
| `accuracy_score(y_true, y_pred)` | P2–P7 | Válida con clases balanceadas (Fashion-MNIST, CIFAR-10, IMDB, SNLI). **Engañosa con desbalance:** decir siempre `"No legendario"` da `91.88 %` en P2; siempre `"Normal"` da `56.4 %` en P5 ICBHI. |
| `precision_score` / `recall_score` | P2, P7 ECG (`sensibilidad`, `especificidad`), P7 Adult equidad (`TPR`, `precisión`) | **Precision** = de los que predije positivos, cuántos acerté ($\frac{VP}{VP+FP}$). **Recall / Sensibilidad / TPR** = de los positivos reales, cuántos atrapé ($\frac{VP}{VP+FN}$). Usar `zero_division=0` si una clase nunca se predice. |
| `f1_score(y_true, y_pred, average=...)` | P2 (`binary`), P3/P4/P5 ICBHI/P6/P7 (`macro`), P5 IMDB (`binary`) | **Pregunta clásica de 100 o 0 — diferencia de `average`:**<br>• **`"binary"`** (defecto en 2 clases): F1 **solo de la clase positiva `1`** (P2 Pokémon, P5 IMDB).<br>• **`"macro"`**: promedio **sin ponderar** del F1 de cada clase; la clase rara (`UB` 0.5 % en ECG o `Ambas` 7.3 % en ICBHI) pesa igual que la mayoritaria → **la mejor con desbalance multiclase**.<br>• **`"weighted"`**: pondera por soporte (cantidad real de cada clase) → queda dominado por la clase mayoritaria.<br>• **`"micro"`**: suma global de VP/FP/FN → en clasificación multiclase de etiqueta única equivale numéricamente a **`accuracy`**. |
| `roc_auc_score(y_true, y_score)` + `RocCurveDisplay` | P7 (los 4 dominios: CIFAR, ECG, PubMed, Adult) | **EXIGE probabilidades/scores, NO clases `0/1`!**<br>• Binario: `roc_auc_score(y_real, probs[:, 1])` (P7 Adult; en ECG binario `1 - probs[:, 0]`).<br>• Multiclase: `roc_auc_score(y_real, probs, multi_class="ovr", average="macro")`.<br>Mide capacidad de ordenar positivos encima de negativos **en todos los umbrales** (`0.5` = azar, `1.0` = perfecto). |
| `classification_report(...)` | P2–P7 | Imprime `precision`, `recall`, `f1-score` y `support` por clase + `macro avg` y `weighted avg`. Pasa siempre `labels=[...]`, `target_names=[...]`, `digits=3`, `zero_division=0` (P5 ICBHI evita `ValueError`/`UndefinedMetricWarning` cuando `"Ambas"` tiene 0 predicciones). |
| `confusion_matrix` + `ConfusionMatrixDisplay` | P2–P7 | **Orientación obligatoria: FILAS = clases reales (`True label`), COLUMNAS = clases predichas (`Predicted label`).** Diagonal = aciertos. Usar `values_format="d"` en `ConfusionMatrixDisplay.from_predictions(...)` para evitar notación científica (`1.1e+04`) en datasets grandes (P5 IMDB). |

### B. Regresión (P5 Weather Jena — en °C tras desnormalizar con `a_grados`)

```python
rmse = np.sqrt(mean_squared_error(real_prueba_jena, prediccion))  # principal: GRU 1.605–1.633 °C vs persistencia 3.991 °C
mae  = mean_absolute_error(real_prueba_jena, prediccion)          # secundaria: GRU 1.229–1.257 °C vs persistencia 2.993 °C
```

- **MAE vs RMSE:** ambos quedan en las **mismas unidades del objetivo (°C)**, pero **RMSE eleva al cuadrado los errores antes de promediar**, por lo que **penaliza mucho más los errores grandes** (picos/cambios bruscos de clima). Siempre $\text{RMSE} \ge \text{MAE}$.

### C. Importancia de variables y XAI tabular / texto (P7)

```python
# 1. Importancia por permutación (SIEMPRE sobre prueba, nunca sobre train!)
permutacion = permutation_importance(
    modelos_adult["XGBoost"], X_prueba_adult.iloc[muestra], y_prueba_adult[muestra],
    scoring="roc_auc", n_repeats=5, random_state=SEMILLA, n_jobs=1
)

# 2. TreeSHAP exacto + comprobación de aditividad en log-odds (P7 Adult, Celda 82)
explicador_shap = shap.TreeExplainer(modelos_adult["XGBoost"])
valores_shap = explicador_shap(X_shap)
margen = modelos_adult["XGBoost"].predict(X_shap, output_margin=True)
# Aditividad exacta: base_values + sum(shap_values) == f(x) en log-odds (error máx 1.24e-05!)
error = np.abs(valores_shap.base_values + valores_shap.values.sum(axis=1) - margen).max()
# Reagrupar 91 columnas one-hot -> 12 atributos originales sumando SHAP (válido por aditividad)
shap_por_atributo = pd.DataFrame(valores_shap.values, columns=nombres_columnas).T.groupby(columna_original).sum().T

# 3. LIME tabular (P7 Adult, Celda 86) y LIME texto (P7 PubMed, Celda 63)
explicador_lime_tabla = LimeTabularExplainer(
    X_train_adult.to_numpy(), feature_names=nombres_columnas, class_names=["<=50K", ">50K"],
    categorical_features=indices_categoricas, discretize_continuous=True, random_state=SEMILLA
)
explicador_lime_texto = LimeTextExplainer(
    class_names=CLASES_PUBMED, split_expression=r"\s+", bow=False, random_state=SEMILLA
)
```

| Técnica XAI | Tipo | Clave técnica para la defensa | Resultado real en P7 |
|---|---|---|---|
| **`permutation_importance`** | Global, agnóstica | Baraja una columna a la vez en **prueba** y mide la caída de `roc_auc`. Si se calcula en `train`, premia columnas memorizadas por sobreajuste. No da signo ni explicación local. | Complementa a `feature_importances_` (Gini/MDI de RF, que se calcula en train y se sesga por cardinalidad). |
| **`shap.TreeExplainer`** | Local + global, específica de árboles | Calcula valores de Shapley **exactos y deterministas** en segundos. Cumple **aditividad**: $\text{base\_value} + \sum_j \text{SHAP}_j = f(x)$ en **log-odds** (`output_margin=True`). Permite sumar dummies one-hot para volver a los 12 atributos. | **Fidelidad `6.43×` azar** (Adult); error aditividad `1.24e-5`; `beeswarm` (global) + `waterfall` (local/contrafactual mujer `0.342 → 0.607`). |
| **`LimeTabularExplainer`** | Local, agnóstica | Perturba alrededor de 1 fila (`num_samples=5000`) y ajusta un modelo lineal local. Obligatorio pasar `categorical_features` para no inventar `sexo_Female = 0.73`. Estocástico (depende de semilla/muestras). | **Fidelidad `2.90×` azar** (pierde vs SHAP en Adult por premiar ausencias raras en 91 columnas one-hot). |
| **`LimeTextExplainer`** | Local, agnóstica | Borra palabras y ajusta recta local. **`bow=False`** trata cada posición de palabra por separado para alinear 1-a-1 con `word_ids` de BERT. | **Fidelidad `8.77×` azar** (PubMed) — vence a Atención `[CLS]` (`4.92×`) y *Rollout* (`5.43×`). |

---

## 7. Simulador de preguntas relámpago del profe (12 preguntas de 100 o 0)

1. **¿Qué pasa si haces `StandardScaler().fit_transform(X)` antes de `train_test_split`?**
   Cometes **fuga de información**: la media y desviación incorporan datos de `test`, inflando artificialmente las métricas de evaluación.
2. **¿Por qué usas `Pipeline` dentro de `cross_val_score` y `GridSearchCV`?**
   Porque clona el preprocesamiento y ejecuta `fit_transform` **solo sobre los 4 pliegues de entrenamiento** en cada vuelta de CV, evitando fuga hacia el pliegue de validación.
3. **En `GridSearchCV`, ¿por qué la clave se escribe `"red__alpha"` con doble guion bajo y qué es `mean_test_score`?**
   El doble guion bajo apunta al parámetro `alpha` del paso llamado `"red"` dentro del `Pipeline` (sin él da `ValueError`). Y `mean_test_score` es el promedio sobre los **pliegues de validación** de `X_train`, nunca sobre `X_test`.
4. **¿Qué ocurre si quitas `handle_unknown="ignore"` en `OneHotEncoder`?**
   Si en validación o prueba aparece una categoría ausente en entrenamiento (ej. `Type1="Flying"` en P2 o `pais="Holand-Netherlands"` en P7), `transform()` crashea con `ValueError: Found unknown categories`.
5. **¿Por qué NO usaste `train_test_split` aleatorio ni en Weather Jena ni en ICBHI (P5)?**
   En Jena las ventanas se solapan en 47 de 48 horas (fuga del futuro → split cronológico); en ICBHI varios ciclos pertenecen al mismo paciente y estetoscopio (fuga por paciente → `StratifiedGroupKFold`).
6. **¿Por qué `StandardScaler` de scikit-learn difiere ligeramente en decimales de `pandas.std()`?**
   Porque `StandardScaler` usa desviación estándar **poblacional** (`ddof=0`, divide entre $n$), mientras `pandas.std()` (y Weka) usa la **muestral** (`ddof=1`, divide entre $n - 1$).
7. **¿Por qué escalaste para `MLPClassifier` y `LogisticRegression`, pero dejaste las numéricas sin escalar (`"passthrough"`) para Árbol, Random Forest y XGBoost?**
   Las redes y modelos lineales usan gradientes y penalización L2 sensibles a la escala (sin escalar el F1 de P2 cayó de `0.699` a `0.435`); los árboles solo hacen cortes de orden (`edad > 35`), son invariantes a escalado monótono y sin escalar sus reglas y gráficos SHAP quedan en unidades reales.
8. **¿Qué diferencia crítica hay entre `f1_score(..., average="macro")`, `"weighted"` y `"binary"`?**
   `"binary"` evalúa solo la clase positiva `1`; `"macro"` promedia el F1 de todas las clases por igual (ideal con desbalance multiclase como ICBHI o ECG5000); `"weighted"` pondera por frecuencia y queda dominado por la clase mayoritaria.
9. **¿Qué pasa si le pasas `modelo.predict(X_test)` (clases `0/1`) en vez de `modelo.predict_proba(X_test)[:, 1]` a `roc_auc_score`?**
   No crashea (**fallo silencioso**), pero calcula el área de una curva ROC degenerada de un solo umbral (`0.5`) en vez de evaluar el ranking probabilístico en todos los umbrales, subestimando gravemente el AUC real.
10. **En `confusion_matrix(y_true, y_pred)`, ¿qué son las filas y qué son las columnas, y qué pasa si inviertes el orden?**
    **Filas = etiquetas reales**, **columnas = predicciones**. Si inviertes a `(y_pred, y_true)` no lanza error, pero transpone la matriz e intercambia *precision* con *recall* en `classification_report`.
11. **¿Qué diferencia hay entre `CountVectorizer`, `TfidfVectorizer` y `nn.Embedding`?**
    `CountVectorizer` y `TfidfVectorizer` producen matrices **dispersas** sin orden de palabras (TF-IDF además penaliza palabras comunes en muchos documentos con IDF y amortigua repeticiones con `sublinear_tf=True`); `nn.Embedding` aprende vectores **densos** que alimentan redes secuenciales/Transformers preservando orden y similitud semántica.
12. **¿Por qué comprobaste la aditividad de `shap.TreeExplainer` contra `XGBClassifier.predict(..., output_margin=True)` y no contra `predict_proba`?**
    Porque `TreeExplainer` reparte la predicción de los árboles en espacio **log-odds** (antes de la sigmoide no lineal), donde `base_value + sum(SHAP) == margen` se cumple de forma exacta (error `1.24e-5` en P7 Adult).
