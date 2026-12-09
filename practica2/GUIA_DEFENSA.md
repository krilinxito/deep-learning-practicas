---
titulo: Guía de defensa y revisión — Práctica 2
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica2
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, tipos-de-variables, valores-faltantes, outliers, mediana-y-cuartiles, histograma-y-boxplot, one-hot-encoding, estandarizacion-z-score, train-test-split, fuga-de-informacion, fit-y-transform, pipeline, column-transformer, mlp, red-neuronal, funciones-de-activacion, optimizador-adam, descenso-del-gradiente, funcion-de-perdida, epocas-y-lotes, curvas-de-aprendizaje, validacion-cruzada, grid-search, regularizacion-l2, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste]
---

# Guía de defensa y revisión — Práctica 2: Pipelines, validación cruzada y MLPClassifier (Pokémon)

> **Documentos relacionados:**
> - Teoría en cristiano: [[practica2/GUIA_DUMMIES|Guía conceptual completa]]
> - Las 26 celdas de código una por una: [[practica2/GUIA_CODIGO|Guía línea por línea completa]]
> - Notebook ejecutable: `practica2_pokemon.ipynb` (42 celdas: 16 Markdown + 26 código)
> - Informe entregado: `informe/informe_practica2.pdf` · Tabla de búsqueda: `salidas/resultados_gridsearch.csv`

---

## La película completa en 1 minuto (para no memorizar nada)

En la Práctica 1 limpiamos Pokémon a mano. En la Práctica 2 damos el salto profesional: **empaquetamos toda la limpieza + la red neuronal en una sola "cinta transportadora" (`Pipeline`)** para entrenar bien y sin hacer trampa:
1. **El problema con los datos crudos:** siguen siendo los **800 Pokémon** (65 legendarios = **8.12 %**), con 6 stats numéricas, 3 categóricas y 386 huecos en `Type2`. Esta vez **no limpiamos nada antes de dividir**: metemos las 9 columnas crudas (`X`) directo al `Pipeline`.
2. **La cinta transportadora (`ColumnTransformer` + `Pipeline`):**
   - Por el carril izquierdo entran las 6 numéricas → `StandardScaler`.
   - Por el carril derecho entran las 3 categóricas → `SimpleImputer("None")` → `OneHotEncoder(handle_unknown="ignore")`.
   - Salen **49 columnas limpias** y entran directo a una red neuronal [[mlp|`MLPClassifier`]].
   - **La gran ganancia:** cada vez que entrenas (o haces validación cruzada), el `Pipeline` ajusta medias y categorías **solo con los datos de entrenamiento** → **cero [[fuga-de-informacion]] automática**.
3. **Por qué un solo test (160 filas) no alcanza:** en `X_test` solo caen **13 legendarios**, así que acertar o fallar 1 Pokémon mueve el recall ~8 puntos. Por eso usamos [[validacion-cruzada]] estratificada de 5 pliegues sobre `X_train` (640 filas) mirando **F1** (porque accuracy es tramposa: decir siempre "no legendario" ya da 91.88 %).
4. **Los 3 descubrimientos numéricos que cuentan toda la historia:**
   - **Ablación (¿qué importa más?):** quitar `StandardScaler` hunde el F1 de **0.699 → 0.435 (-26.4 pts)** y estanca la pérdida; quitar las categóricas lo baja a **0.629 (-7.0 pts)**. El preprocesamiento importa muchísimo más que tunear hiperparámetros.
   - **`GridSearchCV` (120 redes):** con solo 640 filas, una red más chica y regularizada (**`(25,) | lr=0.001 | alpha=0.01`**) vence a la base `(50, 25)` subiendo el F1 de CV de **0.699 → 0.760 (+6.1 pts)** y bajando la varianza.
   - **Revisar los errores con nombre y apellido:** en test (F1 = 0.52), los 7 FN están en el borde `580–600` y 3 de los 4 FP son ***Mew, Manaphy y Cresselia*** (míticos que el CSV etiquetó como `False` → **ruido de etiqueta**, no fallo del pipeline).

---

## Ficha rápida para el formulario y Mapa de navegación del notebook

### Resumen de la rúbrica oficial (Práctica 2)

| # | Criterio de la rúbrica | Peso | Sección en esta guía | Celdas del notebook | Sección del informe |
|---|---|---|---|---|---|
| 1 | Selección adecuada del dataset y enlace a Kaggle | **10 %** | [[#1. Selección adecuada del dataset y enlace a Kaggle (10 %)\|Sección 1]] | Celdas 1, 2 (Code #1), 3, 4 (Code #2) | Cabecera y §1 |
| 2 | Exploración y análisis inicial de los datos | **20 %** | [[#2. Exploración y análisis inicial de los datos (20 %)\|Sección 2]] | Celdas 4–16 (Code #2–#9) | §1 |
| 3 | Implementación del pipeline y preprocesamiento | **25 %** | [[#3. Implementación del pipeline y preprocesamiento (25 %)\|Sección 3]] | Celdas 17–27 (Code #10–#15) | §2 y §3 (inicio) |
| 4 | Aplicación de validación cruzada y análisis de resultados | **25 %** | [[#4. Aplicación de validación cruzada y análisis de resultados (25 %)\|Sección 4]] | Celdas 28–42 (Code #16–#26) | §3 y §4 |
| 5 | Reporte y conclusiones | **20 %** | [[#5. Reporte y conclusiones (20 %)\|Sección 5]] | Celda 42 (MD) + PDF + CSV | §1–§5 completos |

### Números clave de un vistazo
- **Dataset:** *Pokémon with Stats* (`PokemonData.csv`), **800 × 12** — `https://www.kaggle.com/datasets/abcsds/pokemon`
- **Entradas y etiqueta:** `X = (800, 9)` (6 numéricas + 3 categóricas) → **49 columnas** tras `ColumnTransformer` (6 escaladas + 43 One-Hot); `y = Legendary` (`0/1`, **735 vs 65** → 91.88 % vs 8.12 %).
- **División:** 80/20 estratificado (`SEMILLA = 42`) → **640 train** (52 legendarios) / **160 test** (13 legendarios).
- **CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` solo sobre `X_train` (~10–11 legendarios/pliegue).
- **Modelo base `(50, 25)`:** 157 épocas · CV Acc **0.955 ± 0.008** · CV F1 **0.699 ± 0.057** · Test Acc **0.925**, Prec **0.55**, Rec **0.46**, F1 **0.50** (142 VN, 5 FP, 7 FN, 6 VP).
- **Ablación (F1 CV):** Completo **0.699 ± 0.057** · Sin categóricas **0.629 ± 0.114** · Sin escalar **0.435 ± 0.158** (132 épocas, pérdida estancada en ~0.1).
- **Mejor `GridSearchCV` (24 × 5 = 120 redes):** `(25,) | lr=0.001 | alpha=0.01` → CV F1 **0.760 ± 0.036** (train 0.998) · Test Acc **0.9313**, Prec **0.60**, Rec **0.46**, F1 **0.52** (143 VN, 4 FP, 7 FN, 6 VP).

### Mapa rápido del notebook ("¿Dónde haces X?")

| ¿Dónde haces...? | Celda (Total / Código) | Variables / funciones clave | Salida / evidencia |
|---|---|---|---|
| Imports, `ConvergenceWarning`, `SEMILLA = 42` | Celda 2 (Code #1) | `ColumnTransformer`, `Pipeline`, `MLPClassifier`, `StratifiedKFold`, `GridSearchCV`, `SEMILLA` | Crea `salidas/`, silencia solo `ConvergenceWarning` |
| Enlace a Kaggle y justificación del dataset | Celda 3 (MD) | URL Kaggle `abcsds/pokemon` | Numéricas + categóricas + faltantes + desbalance |
| Carga CSV y vista inicial (`shape`, `head`, `info`, `describe`) | Celdas 4–6 (Code #2–#4) | `df`, `pd.read_csv(..., encoding="utf-8-sig")` | `(800, 12)`, `str` (pandas 3), `Generation` como `int64` |
| Conteo de valores faltantes | Celda 8 (Code #5) | `faltantes`, `porcentaje`, `tabla_faltantes` | Solo `Type2`: **386 (48.25 %)** |
| Detección de outliers (IQR) + Boxplot | Celdas 10–11 (Code #6–#7) | `columnas_numericas`, `q1`, `q3`, `iqr`, `plt.boxplot` | HP 19, Def 13, SpAtk 10, Atk 7, SpDef 7, Speed 2 (se conservan) |
| Distribución de la clase `Legendary` | Celda 13 (Code #8) | `conteo`, `df["Legendary"].value_counts()` | 735 (91.88 %) vs 65 (8.12 %) + barras |
| Separar `X` (crudo, 9 cols) e `y` (`0/1`) | Celda 15 (Code #9) | `columnas_categoricas`, `X`, `y` | `X: (800, 9)`, `y: (800,)` con `[0, 1]` |
| `ColumnTransformer` + sub-pipeline categórico | Celda 17 (Code #10) | `procesador_categorico`, `preprocesador`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler` | 2 carriles (`numericas`, `categoricas`) |
| `Pipeline` completo + `MLPClassifier` base | Celda 19 (Code #11) | `modelo` (`preprocesamiento` + `red`) | Diagrama interactivo (`(50, 25)`, `relu`, `adam`, `max_iter=500`) |
| Split 80/20 estratificado | Celda 21 (Code #12) | `train_test_split(..., stratify=y)` | Train `(640, 9)` y Test `(160, 9)`, ambos 8.12 % |
| Entrenamiento base, métricas y matriz de confusión | Celdas 23–24 (Code #13–#14) | `modelo.fit`, `n_iter_`, `classification_report`, `ConfusionMatrixDisplay` | 157 ép., Acc train 1.0 / test 0.925, F1 0.50 (142/5/7/6) |
| Verificar las 49 columnas que recibe la red | Celda 26 (Code #15) | `preprocesador_ajustado`, `get_feature_names_out()` | `(640, 49)` y prefijos `numericas__` / `categoricas__` |
| Validación cruzada 5 pliegues + gráfico pareado | Celdas 28–29 (Code #16–#17) | `validacion`, `StratifiedKFold`, `cross_val_score` | Acc **0.955 ± 0.008**, F1 **0.699 ± 0.057** |
| Ablación del preprocesamiento + boxplot + `loss_curve_` | Celdas 31–33 (Code #18–#20) | `armar_pipeline`, `variantes`, `modelo_sin_escalar`, `loss_curve_` | Completo 0.699 · Sin escalar 0.435 (132 ép.) · Sin cat. 0.629 |
| `GridSearchCV` (24 comb.) + CSV + gráfica train vs val | Celdas 35–37 (Code #21–#23) | `parametros`, `busqueda`, `cv_results_`, `tabla_resultados` | Ganador `(25,) \| lr=0.001 \| alpha=0.01` → **0.760 ± 0.036**; CSV |
| Evaluación final del mejor modelo en `X_test` + matriz | Celdas 39–40 (Code #24–#25) | `mejor_modelo = busqueda.best_estimator_` | Acc test 0.9313, Prec 0.60, Rec 0.46, F1 0.52 (143/4/7/6) |
| Análisis cualitativo de errores (FN y FP por nombre) | Celda 41 (Code #26) | `falsos_negativos`, `falsos_positivos`, `indice`, `posicion`, `df.loc` | 7 FN (580–600) y 4 FP (Mega Gardevoir + Mew, Manaphy, Cresselia) |
| Interpretación final y 4 conclusiones | Celda 42 (MD) | Tabla comparativa base vs mejor + 4 conclusiones | Sobreajuste vs subajuste, ruido de etiqueta, mejoras |

---

## 1. Selección adecuada del dataset y enlace a Kaggle (10 %)

### La idea en cristiano
Reutilizamos el dataset de Pokémon de la Práctica 1 porque tiene justo el "combo" que demuestra para qué existe un `ColumnTransformer` + `Pipeline`: columnas numéricas y categóricas mezcladas, huecos en `Type2` y un desbalance del 8.12 % que te obliga a usar estratificación y F1. Además, desde la Celda 2 fijamos `SEMILLA = 42` en todo para que cada experimento sea reproducible.

> [!TIP] Cómo deducirlo si te quedas en blanco
> ¿Por qué silenciamos **solo** `ConvergenceWarning` y no todos los warnings? Porque durante 120 corridas de `GridSearchCV` es normal que alguna red mala llegue a `max_iter=500` y llene la pantalla de avisos, pero NO queremos ocultar warnings reales (como divisiones por cero).

### Qué responder con tus datos reales
- **Dataset:** *Pokémon with Stats* (`PokemonData.csv`, **800 × 12**), Kaggle: `https://www.kaggle.com/datasets/abcsds/pokemon`.
- **Problema:** [[aprendizaje-supervisado]], [[clasificacion]] binaria sobre `Legendary` (`1`/`0`), con 6 numéricas + 3 categóricas + faltantes estructurales en `Type2` + desbalance 8.12 %.

### Dónde mostrarlo
- **Notebook:** Celdas 1, 2 (Code #1), 3 (MD) y 4 (Code #2).
- **Informe:** Cabecera (URL Kaggle) y §1 de `informe/informe_practica2.pdf`.

### Código clave explicado sin jerga
```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
os.makedirs("salidas", exist_ok=True)
SEMILLA = 42

df = pd.read_csv("PokemonData.csv", encoding="utf-8-sig")
print("Filas y columnas:", df.shape)
df.head()
```
- `encoding="utf-8-sig"` limpia el BOM invisible (`\ufeff`) del inicio del CSV.
- `SEMILLA = 42` fija split, 5 pliegues y pesos iniciales del MLP.

> Detalle completo en [[practica2/GUIA_CODIGO|Guía de código — Celdas #1 y #2]].

### ¿Qué pasa si cambiamos esto en vivo?
- **Quitar `-sig` (`encoding="utf-8"`):** la primera columna queda como `"\ufeffNum"`; cualquier `df["Num"]` lanza `KeyError`.
- **Quitar `category=ConvergenceWarning`:** silenciaría **todos** los avisos de Python/sklearn a ciegas (mala práctica).
- **Cambiar `SEMILLA = 42` por `7` o `None`:** con `7` cambian qué 13 legendarios caen en test (y varían unos puntos las métricas — justo por eso usamos CV); con `None` cambia en cada ejecución.

---

## 2. Exploración y análisis inicial de los datos (20 %)

### La idea en cristiano
Miramos los datos para justificar cada decisión del pipeline **antes** de construirlo:
- Hay 6 stats en escalas grandes (`1–255`) que convivirán con columnas `0/1` → necesita `StandardScaler`.
- `Type2` tiene **386 huecos (48.25 %)** porque muchos Pokémon tienen un solo tipo → imputar `"None"`.
- `Generation` viene como entero `1..6`, pero es una categoría nominal → va al carril categórico.
- Hay outliers reales (Blissey, Shuckle, legendarios, Megas) → **se conservan todos**.
- Solo **8.12 %** son legendarios → accuracy es engañosa (decir siempre "no" ya da **91.88 %** con F1 = `0.0`) → evaluamos con **F1** y estratificamos siempre.
- **Gran diferencia con P1:** aquí separamos `X` (las 9 columnas crudas, sin `Num`/`Name`/`Legendary`) e `y` (`0/1`) **sin transformar nada a mano** antes del split.

> [!TIP] Cómo deducirlo si te quedas en blanco
> ¿Por qué aquí no hizo falta `df["Generation"].astype(str)` como en P1? Porque al meter `Type1`, `Type2` y `Generation` juntos en `SimpleImputer(..., fill_value="None")`, el bloque sale como arreglo `object` y `OneHotEncoder` trata cada entero `1..6` como categoría discreta sin quejarse.

### Qué responder con tus datos reales
- **Esquema:** `800 × 12` (en pandas 3 el texto figura como `str`). `HP` 1–255, `Attack` 5–190, `Defense` 5–230, `SpAtk` 10–194, `SpDef` 20–230, `Speed` 5–180.
- **Outliers ($1.5 \times \text{IQR}$):** `HP` **19** (`5.0–125.0`), `Defense` **13** (`-10.0–150.0`), `SpAtk` **10** (`-18.125–162.875`), `Attack` **7** (`-12.5–167.5`), `SpDef` **7** (`-10.0–150.0`), `Speed` **2** (`-22.5–157.5`).
- **Clases:** **735 no legendarios (91.88 %)** vs **65 legendarios (8.12 %)**.

### Dónde mostrarlo
- **Notebook:** Celdas 4–6 (`head`, `info`, `describe`), Celda 8 (faltantes), Celdas 10–11 (IQR + boxplot), Celda 13 (clases + barras) y Celda 15 (separación `X`, `y`).
- **Informe:** §1 de `informe/informe_practica2.pdf`.

### Código clave explicado sin jerga
```python
# Celda 8 (Code #5) — Valores faltantes
faltantes = df.isna().sum()
porcentaje = faltantes / len(df) * 100
tabla_faltantes = pd.DataFrame({"faltantes": faltantes, "porcentaje (%)": porcentaje.round(2)})

# Celda 10 (Code #6) — Outliers con regla IQR
columnas_numericas = ["HP", "Attack", "Defense", "SpAtk", "SpDef", "Speed"]
for columna in columnas_numericas:
    q1 = df[columna].quantile(0.25)
    q3 = df[columna].quantile(0.75)
    iqr = q3 - q1
    limite_inferior = q1 - 1.5 * iqr
    limite_superior = q3 + 1.5 * iqr
    cantidad_outliers = 0
    for valor in df[columna]:
        if valor < limite_inferior or valor > limite_superior:
            cantidad_outliers = cantidad_outliers + 1
    print(columna, "| límites:", limite_inferior, "a", limite_superior, "| outliers:", cantidad_outliers)

# Celda 13 (Code #8) — Desbalance de clases
conteo = df["Legendary"].value_counts()
total = len(df)
print("No legendarios:", conteo[False], "->", round(conteo[False] / total * 100, 2), "%")
print("Legendarios   :", conteo[True], "->", round(conteo[True] / total * 100, 2), "%")

# Celda 15 (Code #9) — Separación X (crudo) e y (0/1)
columnas_categoricas = ["Type1", "Type2", "Generation"]
X = df[columnas_numericas + columnas_categoricas]
y = df["Legendary"].astype(int)
```
- `y = df["Legendary"].astype(int)`: pasar `True/False` a `1/0` asegura que `scoring="f1"` sepa sin ambigüedad que la clase positiva es `1`.

> Detalle completo en [[practica2/GUIA_CODIGO|Guía de código — Celdas #3 a #9]].

### ¿Qué pasa si cambiamos esto en vivo?
- **Borrar filas con outliers:** eliminarías justamente legendarios y Megas (los 65 positivos se achican todavía más).
- **Cambiar `or` por `and` en la condición IQR:** nadie es menor que el piso y mayor que el techo a la vez → imprime `0` en silencio.
- **Meter `"Legendary"` en `X`:** le das las respuestas dentro de las preguntas → 100 % tramposo e inútil.
- **Meter `"Name"` en `X`:** `OneHotEncoder` crea 800 columnas de nombres; en test todos los nombres son desconocidos (salen ceros) y en train solo memoriza.

---

## 3. Implementación del pipeline y preprocesamiento (25 %)

### La idea en cristiano
Piensa en el `ColumnTransformer` como **dos carriles paralelos de peaje** y en el `Pipeline` como **una cinta transportadora en serie**:
```text
X (9 cols crudas) ──┬── Carril numéricas (6)   → StandardScaler() ───────────────────────┐
                    └── Carril categóricas (3) → SimpleImputer("None") → OneHotEncoder() ┴─► 49 cols ─► MLPClassifier
```
- **¿Por qué eso evita la [[fuga-de-informacion]] automáticamente?** Porque cuando llamas `modelo.fit(X_train, y_train)`, el `Pipeline` ajusta el escalador y las categorías **solo mirando `X_train`** (`fit_transform`), y cuando llamas `modelo.predict(X_test)`, solo aplica lo ya aprendido (`transform`).
- **Por qué ya sospechábamos [[sobreajuste]] desde el diseño:** la red base `(50, 25)` tiene $(49+1)\cdot 50 + (50+1)\cdot 25 + (25+1)\cdot 1 = \mathbf{3\,801}$ **pesos** para apenas **640 filas** de entrenamiento → le sobra capacidad para memorizar las 640 filas (`Acc train = 1.000`).

> [!TIP] Cómo deducirlo si te quedas en blanco
> - **`Pipeline`** = pasos **uno detrás del otro** (en serie).
> - **`ColumnTransformer`** = pasos **en paralelo** a distintos grupos de columnas, pegando los resultados lado a lado.
> - **`handle_unknown="ignore"`** = cinturón de seguridad: si un tipo raro (como `Flying`, que solo tiene 4 Pokémon) no cayó en `train` pero sí en `val/test`, pone ceros en vez de romper con `ValueError`.

### Qué responder con tus datos reales
- **Salida del preprocesador:** **49 columnas** (`6` escaladas + `18` Type1 + `19` Type2 con `"None"` + `6` Generation), verificadas en Celda 26 (`(640, 49)`).
- **MLP base:** `hidden_layer_sizes=(50, 25)`, `activation="relu"`, `solver="adam"`, `max_iter=500`, `random_state=SEMILLA` (por defecto `alpha=0.0001`, `learning_rate_init=0.001`, `tol=1e-4`, `n_iter_no_change=10`).
- **Split 80/20 estratificado:** **640 train** (52 legendarios, 8.12 %) y **160 test** (13 legendarios, 8.12 %).
- **Resultado base:** paró en **157 épocas**; Acc train **1.000** vs Acc test **0.925** (solo +0.6 pts sobre el 0.919 trivial); en Legendario: Precisión **0.55**, Recall **0.46**, **F1 = 0.50** (matriz: **142 VN, 5 FP, 7 FN, 6 VP** → atrapa 6 de 13 y se le escapan 7).

### Dónde mostrarlo
- **Notebook:** Celdas 17, 19, 21, 23–24 y 26.
- **Informe:** §2 (Tabla 1) y comienzo de §3.

### Código clave explicado sin jerga
```python
# Celda 17 (Code #10) — Sub-pipeline categórico + ColumnTransformer
procesador_categorico = Pipeline([
    ("imputador", SimpleImputer(strategy="constant", fill_value="None")),
    ("one_hot", OneHotEncoder(handle_unknown="ignore")),
])
preprocesador = ColumnTransformer([
    ("numericas", StandardScaler(), columnas_numericas),
    ("categoricas", procesador_categorico, columnas_categoricas),
])

# Celda 19 (Code #11) — Pipeline completo
modelo = Pipeline([
    ("preprocesamiento", preprocesador),
    ("red", MLPClassifier(hidden_layer_sizes=(50, 25), activation="relu", solver="adam",
                          max_iter=500, random_state=SEMILLA)),
])
modelo

# Celda 21 (Code #12) — División estratificada 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEMILLA
)

# Celda 23 (Code #13) — Entrenamiento y evaluación base
modelo.fit(X_train, y_train)
prediccion_train = modelo.predict(X_train)
prediccion_test = modelo.predict(X_test)
print("Iteraciones de la red:", modelo.named_steps["red"].n_iter_)
print("Accuracy entrenamiento:", round(accuracy_score(y_train, prediccion_train), 4))
print("Accuracy prueba       :", round(accuracy_score(y_test, prediccion_test), 4))
print(classification_report(y_test, prediccion_test, target_names=["No legendario", "Legendario"]))

# Celda 26 (Code #15) — Inspección de las 49 columnas
preprocesador_ajustado = modelo.named_steps["preprocesamiento"]
matriz_procesada = preprocesador_ajustado.transform(X_train)
nombres_columnas = preprocesador_ajustado.get_feature_names_out()
```
- `modelo.named_steps["red"].n_iter_`: baja dentro de la caja `Pipeline` para pedirle al paso `"red"` cuántas épocas tardó (`157`).
- En Celda 26 usamos `.transform(X_train)` (no `.fit_transform()`) porque ya se ajustó dentro de `modelo.fit()`.

> Detalle completo en [[practica2/GUIA_CODIGO|Guía de código — Celdas #10 a #15]].

### ¿Qué pasa si cambiamos esto en vivo?
- **Quitar `handle_unknown="ignore"`:** si `Type1 = Flying` cae solo en validación/test y no en train, lanza `ValueError: Found unknown categories`.
- **Invertir `imputador` y `one_hot`:** el `OneHotEncoder` recibiría `NaN` antes de rellenarlos → orden obligatorio **imputar → codificar**.
- **Cambiar `activation="relu"` por `"identity"`:** sin no-linealidad, 2 capas ocultas colapsan matemáticamente a un simple clasificador lineal.
- **Poner `(500, 500, 500)` o bajar `max_iter=10`:** `(500, 500, 500)` mete cientos de miles de pesos para 640 filas (lento y más sobreajuste); `max_iter=10` corta demasiado pronto ([[subajuste]]).
- **Quitar `stratify=y`:** la proporción 8.12 % se descalibra por azar.
- **Escribir `modelo.n_iter_` directo:** `AttributeError`, porque `n_iter_` vive dentro del `MLPClassifier`, no en el `Pipeline`.
- **Invertir `classification_report(prediccion_test, y_test)`:** fallo silencioso que cambia precisión por recall y falsea `support` (siempre va `(y_true, y_pred)`).

---

## 4. Aplicación de validación cruzada y análisis de resultados (25 %)

### La idea en cristiano
Aquí respondemos **tres preguntas experimentales reales**, todas usando `StratifiedKFold(n_splits=5)` **solo sobre `X_train`** (640 filas → 5 exámenes internos de 128 filas con ~10–11 legendarios cada uno; `X_test` sigue bajo llave):

1. **¿Qué tan estable es el modelo base?** En CV de 5 pliegues da Accuracy **0.955 ± 0.008** (falsa sensación de tranquilidad), pero F1 **0.699 ± 0.057** (oscila entre `0.588` y `0.750` porque son pocos legendarios).
2. **Ablación: ¿de verdad sirvió limpiar y escalar?** Quitamos una pieza a la vez manteniendo exactamente los mismos 5 pliegues:
   - **Sin escalar (`"passthrough"`):** el F1 se desploma de **0.699 → 0.435 ± 0.158** (-26.4 pts). Aunque paró en 132 épocas (menos que 157), **no fue más rápido: se quedó atascado** en una pérdida ~0.1 (100× peor que `0.003`) porque mezclar stats `5–255` con `0/1` hace zigzaguear los gradientes.
   - **Sin categóricas:** baja a **0.629 ± 0.114** (-7.0 pts) porque `Type1`/`Type2`/`Generation` sí dan pistas reales (`37.5 %` de `Dragon` y `24.6 %` de `Psychic` son legendarios).
3. **`GridSearchCV` (torneo de 24 configuraciones × 5 pliegues = 120 redes):**
   - Probamos 4 tamaños `[(10,), (25,), (50, 25), (100, 50)]` × 2 `lr` `[0.001, 0.01]` × 3 castigos L2 `alpha` `[0.0001, 0.01, 1.0]` optimizando `scoring="f1"`.
   - **Ganó una red más simple y regularizada:** **`(25,) | lr=0.001 | alpha=0.01`** → **F1 val = 0.760 ± 0.036** (train 0.998), superando en **+6.1 pts** al modelo base (puesto #17, `0.699 ± 0.057`). Los puestos #1 a #5 están empatados dentro de su margen de error (`0.734–0.760`).
   - **Cómo vemos sobreajuste vs subajuste en la misma gráfica:** casi todos memorizan train (`≈ 1.00`) vs val (`0.70–0.76`) → **[[sobreajuste]]**; pero con redes chicas + castigo fuerte (`alpha=1.0, lr=0.001`), `(25,)` cae a `0.910 / 0.666` (#23) y `(10,)` a `0.865 / 0.633` (#24) → **[[subajuste]]** (ya ni aprenden bien train).

> [!TIP] Cómo deducirlo si te quedas en blanco (las 2 "aparentes contradicciones")
> 1. **¿Por qué sin escalar paró en 132 épocas y con escalado en 157?** Porque `MLPClassifier` frena si pasa 10 épocas sin mejorar `1e-4` — sin escalar se rindió estancado en pérdida `~0.1`; con escalado siguió bajando suavemente hasta `~0.003`.
> 2. **¿Por qué F1 test (`0.52`) salió menor que F1 CV (`0.760`)?** Primero, en test solo hay **13 legendarios** (1 fallo pesa ~8 pts de recall); segundo, elegir el #1 entre 24 candidatos siempre mete un pelito de optimismo en CV; y tercero, al mirar con nombre y apellido los 4 FP de test, ¡3 son ***Mew, Manaphy y Cresselia*** (míticos mal marcados como `False` en el CSV)!

### Qué responder con tus datos reales
| Variante / Experimento | F1 CV (5 pliegues) | Desviación | Épocas / detalle |
|---|---|---|---|
| **Completo (`StandardScaler` + `OneHotEncoder`)** | **0.699** | **0.057** | 157 ép., pérdida baja suave a ~0.003 |
| Sin categóricas (solo 6 stats escaladas) | 0.629 | 0.114 | Pierde señal de `Dragon`/`Psychic`/Gen |
| Sin escalar (`"passthrough"` + One-Hot) | **0.435** | **0.158** | 132 ép., estancada en ~0.1 |
| **Mejor `GridSearchCV` `(25,) \| lr=0.001 \| alpha=0.01`** | **0.760** | **0.036** | Train 0.998 · Test Acc **0.9313**, Prec **0.60**, Rec **0.46**, F1 **0.52** (143 VN, 4 FP, 7 FN, 6 VP) |

- **Detalle de los errores de test (Celda 41):**
  - **7 Falsos Negativos:** *Moltres, Cobalion, Articuno, Regirock, Zygarde50% Forme, Darkrai, Diancie* (todos en el piso `580–600`).
  - **4 Falsos Positivos:** *GardevoirMega Gardevoir* (618) y ***Mew, Manaphy, Cresselia*** (600, ruido de etiqueta).

### Dónde mostrarlo
- **Notebook:** Celdas 28–29 (CV base), 31–33 (ablación + `loss_curve_`), 35–37 (`GridSearchCV` + CSV + gráfica train vs val), 39–41 (evaluación final en `X_test`, matriz y tabla FN/FP).
- **Archivos:** `salidas/resultados_gridsearch.csv`.
- **Informe:** §3 (Tabla 2, Fig. 1) y §4 (Tablas 3–4, Figs. 2–3).

### Código clave explicado sin jerga
```python
# Celda 28 (Code #16) — CV estratificada solo sobre X_train
validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
accuracy_pliegues = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="accuracy")
f1_pliegues = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="f1")

# Celda 31 (Code #18) — Fábrica de pipelines para ablación
def armar_pipeline(escalar, usar_categoricas):
    transformaciones = []
    if escalar:
        transformaciones.append(("numericas", StandardScaler(), columnas_numericas))
    else:
        transformaciones.append(("numericas", "passthrough", columnas_numericas))
    if usar_categoricas:
        transformaciones.append(("categoricas", procesador_categorico, columnas_categoricas))
    return Pipeline([
        ("preprocesamiento", ColumnTransformer(transformaciones)),
        ("red", MLPClassifier(hidden_layer_sizes=(50, 25), activation="relu", solver="adam",
                              max_iter=500, random_state=SEMILLA)),
    ])

# Celda 33 (Code #20) — Curva de pérdida en escala logarítmica
modelo_sin_escalar = armar_pipeline(False, True)
modelo_sin_escalar.fit(X_train, y_train)
plt.plot(modelo.named_steps["red"].loss_curve_, color=COLOR_AZUL, label="Con StandardScaler")
plt.plot(modelo_sin_escalar.named_steps["red"].loss_curve_, color=COLOR_NARANJA, label="Sin escalar")
plt.yscale("log")

# Celda 35 (Code #21) — GridSearchCV sobre el Pipeline
parametros = {
    "red__hidden_layer_sizes": [(10,), (25,), (50, 25), (100, 50)],
    "red__learning_rate_init": [0.001, 0.01],
    "red__alpha": [0.0001, 0.01, 1.0],
}
busqueda = GridSearchCV(modelo, parametros, cv=validacion, scoring="f1", return_train_score=True)
busqueda.fit(X_train, y_train)

# Celda 36 (Code #22) — Guardar tabla ordenada
resultados = pd.DataFrame(busqueda.cv_results_)
tabla_resultados = resultados[["combinacion", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]]
tabla_resultados = tabla_resultados.sort_values("rank_test_score")
tabla_resultados.to_csv("salidas/resultados_gridsearch.csv", index=False)

# Celda 39 (Code #24) — Evaluación final (refit=True ya reentrenó en todo X_train)
mejor_modelo = busqueda.best_estimator_
prediccion_train_final = mejor_modelo.predict(X_train)
prediccion_test_final = mejor_modelo.predict(X_test)

# Celda 41 (Code #26) — Sincronizar índice original (0..799) con posición NumPy (0..159)
posicion = 0
for indice in X_test.index:
    real = y_test[indice]
    predicho = prediccion_test_final[posicion]
    if real == 1 and predicho == 0:
        falsos_negativos.append(indice)
    if real == 0 and predicho == 1:
        falsos_positivos.append(indice)
    posicion = posicion + 1
print(df.loc[falsos_negativos, columnas_mostrar].to_string())
```
- `"passthrough"`: palabra clave de `ColumnTransformer` que deja pasar las 6 stats crudas sin tocarlas.
- `"red__hidden_layer_sizes"`: el doble guion bajo `__` significa *"entra al paso llamado `red` del `Pipeline` y modifica este parámetro"*. La coma en `(10,)` y `(25,)` crea una tupla de 1 capa oculta.
- `mean_test_score` en `cv_results_`: **trampa de nombre de sklearn** — es el promedio de los 5 pliegues de **validación** dentro de `X_train`, **NO** `X_test`.
- `indice` vs `posicion` en Celda 41: `X_test`/`y_test` (Pandas) guardan los números de fila originales del CSV (`0..799`, útiles para leer `"Name"` con `df.loc`), mientras `prediccion_test_final` (NumPy) va del `0` al `159`.

> Detalle completo en [[practica2/GUIA_CODIGO|Guía de código — Celdas #16 a #26]].

### ¿Qué pasa si cambiamos esto en vivo?
- **Cambiar `n_splits=5` por `10` o `3`:** con `10` quedan solo ~5 legendarios por pliegue (muy ruidoso y 240 redes); con `3` entrena con menos positivos (~35). `5` es el punto justo.
- **Cambiar `StratifiedKFold` por `KFold`:** un pliegue puede quedar con 4 legendarios y otro con 16 → dispara la varianza de F1.
- **Poner `shuffle=False` dejando `random_state=SEMILLA`:** `ValueError` inmediato (sin barajar no hay nada aleatorio).
- **Sacar el escalador fuera del `Pipeline` antes de `cross_val_score`:** fuga entre pliegues (medias ven el pliegue de validación).
- **Pasar `X, y` (800 filas) a `GridSearchCV`:** contamina el examen final `X_test`.
- **Cambiar `"passthrough"` por `"drop"`:** borra las 6 stats en vez de pasarlas crudas.
- **Quitar el prefijo `red__`:** `ValueError: Invalid parameter` porque el objeto es un `Pipeline`, no el MLP suelto.
- **Cambiar `scoring="f1"` por `"accuracy"`:** con 91.9 % negativos puede premiar modelos tímidos que detectan menos legendarios.
- **Quitar `return_train_score=True` o poner `refit=False`:** `KeyError` en Celda 36 (`mean_train_score`) o `AttributeError` en Celda 39 (`best_estimator_` no existe).
- **Usar `prediccion_test_final[indice]` en Celda 41:** `IndexError` (porque `indice` llega a 799 y el array mide 160), o peor: si `indice < 160`, lee la predicción de otro Pokémon.

---

## 5. Reporte y conclusiones (20 %)

### Las 4 conclusiones que cierran toda la historia (Celda 42 y §5 PDF)
1. **El preprocesamiento manda:** escalar subió F1 CV **+26.4 pts** (`0.435 → 0.699`); codificar categóricas sumó **+7.0 pts** (`0.629 → 0.699`); tunear hiperparámetros con `GridSearchCV` sumó **+6.1 pts** (`0.699 → 0.760`). Ninguna arquitectura rescata datos mal preprocesados.
2. **Por qué usar `Pipeline` + `ColumnTransformer`:** un solo objeto reproducible (`SEMILLA = 42`), listo para `cross_val_score`/`GridSearchCV` y **a prueba de [[fuga-de-informacion]]** por diseño.
3. **Por qué importa la [[validacion-cruzada]]:** desenmascara la fragilidad de un split chico (13 legendarios en test), destapa el espejismo de la accuracy (0.955) y permite distinguir [[sobreajuste]] (`train ≈ 1.0` vs `val ≈ 0.75`) de [[subajuste]] (`alpha=1.0`, `0.865 / 0.633`).
4. **Límites reales y mejoras:** pocos positivos (52 en train) + ruido de etiqueta en míticos (*Mew, Manaphy, Cresselia*). Mejoras: bajar el umbral de `predict_proba` para subir recall, pesos de clase o SMOTE dentro del pipeline, `early_stopping=True` y comparar contra regresión logística o árboles.

### Resumen cuantitativo consolidado

| Experimento / Modelo | F1 train (CV) | F1 val (CV 5 pliegues) | Acc. test | Prec. / Rec. / F1 test | Diagnóstico |
|---|---|---|---|---|---|
| Base `(50, 25)` — Sin escalar | — | 0.435 ± 0.158 | — | — | Estancada (132 ép., pérdida ~0.1) |
| Base `(50, 25)` — Sin categóricas | — | 0.629 ± 0.114 | — | — | Pierde señal de tipo/gen |
| Base `(50, 25)` — Completo (`alpha=0.0001`) | 1.000 | 0.699 ± 0.057 | 0.925 | 0.55 / 0.46 / 0.50 | Sobreajuste (142 VN, 5 FP, 7 FN, 6 VP) |
| Peor `GridSearchCV` `(10,) \| lr=0.001 \| alpha=1.0` | 0.865 | 0.633 ± 0.074 | — | — | **Subajuste** |
| **Mejor `GridSearchCV` `(25,) \| lr=0.001 \| alpha=0.01`** | **0.998** | **0.760 ± 0.036** | **0.9313** | **0.60 / 0.46 / 0.52** | Menor sobreajuste y varianza (143 VN, 4 FP, 7 FN, 6 VP) |

### Pruebas rápidas de mejora en vivo
- **Activar `early_stopping=True` (Celda 19):** reserva un 10 % interno de train para frenar antes de memorizar al 100 % (aunque con 52 legendarios esa validación interna es muy chiquita).
- **Subir recall bajando el umbral (Celda 39):** `(mejor_modelo.predict_proba(X_test)[:, 1] >= 0.3).astype(int)` → atrapa más legendarios (sube recall, bajan FN) aceptando algún FP extra.
- **Cambiar la red por un modelo clásico sin tocar el preprocesador (Celda 19):** reemplazar `"red"` por `LogisticRegression(class_weight="balanced", max_iter=500)`.

---

## Banco rápido de preguntas trampa (razonando la respuesta)

1. **"En Celda 36 dice `mean_test_score`, ¿entonces `GridSearchCV` usó `X_test`?"**
   - *Cómo decirlo:* "No, es solo cómo sklearn nombra al pliegue de validación en `cv_results_`. `X_test` jamás entra a `busqueda.fit(X_train, y_train)` y solo se toca en la Celda 39."
2. **"Sin escalar paró en 132 épocas y escalado en 157, ¿sin escalar convergió más rápido?"**
   - *Cómo decirlo:* "Al revés: se estancó temprano. `MLPClassifier` frena si pasa 10 épocas sin mejorar `1e-4`; sin escalar quedó trabada en pérdida ~0.1 (100× peor) y el F1 cayó a 0.435."
3. **"¿Por qué F1 en test (0.52) es menor que en CV (0.760)?"**
   - *Cómo decirlo:* "En test solo hay 13 legendarios (cada fallo mueve ~8 pts), 3 de los 4 FP son míticos mal etiquetados como `False` (*Mew, Manaphy, Cresselia*), y elegir el ganador entre 24 modelos en CV siempre tiene un ligero sesgo optimista."
4. **"92.5 % de accuracy en test ya suena altísimo, ¿no?"**
   - *Cómo decirlo:* "No, porque el 91.88 % no son legendarios: decir siempre 'no' ya da 91.88 % con F1 = 0.0. El modelo base solo detecta 6 de 13 legendarios (F1 = 0.50)."
5. **"¿Por qué ganó `(25,)` frente a `(50, 25)` o `(100, 50)`?"**
   - *Cómo decirlo:* "Con 640 filas (52 legendarios), `(50, 25)` ya tiene 3 801 pesos y sobreajusta. Una red más chica con L2 moderado (`alpha=0.01`) generalizó mejor y con menor varianza (`0.760 ± 0.036` vs `0.699 ± 0.057`)."
6. **"¿Diferencia exacta entre `Pipeline` y `ColumnTransformer`?"**
   - *Cómo decirlo:* "`Pipeline` encadena pasos **en serie** (uno tras otro); `ColumnTransformer` manda subconjuntos distintos de columnas por carriles **en paralelo** y pega las salidas."
7. **"¿Qué pasa si escalas todo antes de `StratifiedKFold`?"**
   - *Cómo decirlo:* "Fuga de información: en cada pliegue de validación, las medias y desviaciones ya habrían espiado esos datos, inflando el F1."
8. **"¿Por qué usaste `posicion` además de `indice` en el bucle de errores (Celda 41)?"**
   - *Cómo decirlo:* "`X_test`/`y_test` (Pandas) conservan el índice original del CSV (`0..799`), mientras `prediccion_test_final` (NumPy) va de `0..159`. `posicion` lee la predicción y `indice` rescata el nombre del Pokémon en `df.loc`."

---

## Conceptos usados en esta práctica
[[aprendizaje-supervisado]] · [[clasificacion]] · [[caracteristicas-y-etiqueta]] · [[desbalance-de-clases]] · [[tipos-de-variables]] · [[valores-faltantes]] · [[outliers]] · [[mediana-y-cuartiles]] · [[histograma-y-boxplot]] · [[one-hot-encoding]] · [[estandarizacion-z-score]] · [[train-test-split]] · [[fuga-de-informacion]] · [[fit-y-transform]] · [[pipeline]] · [[column-transformer]] · [[mlp]] · [[red-neuronal]] · [[funciones-de-activacion]] · [[optimizador-adam]] · [[descenso-del-gradiente]] · [[funcion-de-perdida]] · [[epocas-y-lotes]] · [[curvas-de-aprendizaje]] · [[validacion-cruzada]] · [[grid-search]] · [[regularizacion-l2]] · [[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[sobreajuste]] · [[subajuste]]
