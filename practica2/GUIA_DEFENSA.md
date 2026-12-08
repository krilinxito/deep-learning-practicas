---
titulo: Guía de defensa y revisión — Práctica 2
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica2
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, tipos-de-variables, valores-faltantes, outliers, mediana-y-cuartiles, histograma-y-boxplot, one-hot-encoding, estandarizacion-z-score, train-test-split, fuga-de-informacion, fit-y-transform, pipeline, column-transformer, mlp, red-neuronal, funciones-de-activacion, optimizador-adam, descenso-del-gradiente, funcion-de-perdida, epocas-y-lotes, curvas-de-aprendizaje, validacion-cruzada, grid-search, regularizacion-l2, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste]
---

# Guía de defensa y revisión — Práctica 2: Pipelines, validación cruzada y MLPClassifier (Pokémon)

> **Documentos relacionados:**
> - Teoría y explicación paso a paso: [[practica2/GUIA_DUMMIES|Guía conceptual completa]]
> - Desglose de las 26 celdas de código: [[practica2/GUIA_CODIGO|Guía línea por línea completa]]
> - Notebook ejecutable: `practica2_pokemon.ipynb` (42 celdas totales: 16 Markdown + 26 código)
> - Informe entregado: `informe/informe_practica2.pdf`
> - Resultados completos de `GridSearchCV`: `salidas/resultados_gridsearch.csv`
>
> **Referencia de estructura:** Esta guía cubre el **100 % de los criterios de la Práctica 2** en el orden de la rúbrica de referencia, lista para defender decisiones, señalar cualquier línea de código y probar cambios en vivo.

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

### Números clave de un vistazo (para llenar el formulario sin buscar)
- **Dataset:** *Pokémon with Stats* (`PokemonData.csv`), **800 filas × 12 columnas** — Kaggle: `https://www.kaggle.com/datasets/abcsds/pokemon`
- **Entradas y etiqueta:** `X = (800, 9)` (6 numéricas + 3 categóricas) → **49 columnas** tras `ColumnTransformer` (6 escaladas + 43 One-Hot); `y = Legendary` (`0/1`, **735 vs 65** → 91.88 % vs 8.12 %).
- **División:** 80/20 estratificado (`SEMILLA = 42`) → **640 train** (52 legendarios) / **160 test** (13 legendarios).
- **Validación cruzada:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` sobre `X_train` (640 filas, ~10–11 legendarios por pliegue).
- **Modelo base `(50, 25)`:** 157 épocas · CV Accuracy **0.955 ± 0.008** · CV F1 **0.699 ± 0.057** · Test Acc **0.925**, Prec **0.55**, Rec **0.46**, F1 **0.50** (142 VN, 5 FP, 7 FN, 6 VP).
- **Ablación (F1 CV):** Completo **0.699 ± 0.057** · Sin categóricas **0.629 ± 0.114** · Sin escalar **0.435 ± 0.158** (132 épocas, estancada en ~0.1).
- **Mejor `GridSearchCV` (24 comb. × 5 = 120 redes):** `(25,) | lr=0.001 | alpha=0.01` → CV F1 **0.760 ± 0.036** (train 0.998) · Test Acc **0.9313**, Prec **0.60**, Rec **0.46**, F1 **0.52** (143 VN, 4 FP, 7 FN, 6 VP).

### Mapa rápido del notebook ("¿Dónde haces X?")

| ¿Dónde haces...? | Celda (Total / Código) | Variables / funciones clave | Salida / evidencia |
|---|---|---|---|
| Imports, `ConvergenceWarning`, `SEMILLA = 42` | Celda 2 (Code #1) | `ColumnTransformer`, `Pipeline`, `MLPClassifier`, `StratifiedKFold`, `GridSearchCV`, `SEMILLA` | Crea `salidas/`, silencia solo `ConvergenceWarning` |
| Enlace a Kaggle y justificación del dataset | Celda 3 (MD) | URL Kaggle `abcsds/pokemon` | Justificación: numéricas + categóricas + faltantes + desbalance |
| Carga CSV y vista inicial (`shape`, `head`, `info`, `describe`) | Celdas 4–6 (Code #2–#4) | `df`, `pd.read_csv(..., encoding="utf-8-sig")` | `(800, 12)`, `str` (pandas 3), `Generation` como `int64` |
| Conteo de valores faltantes | Celda 8 (Code #5) | `faltantes`, `porcentaje`, `tabla_faltantes` | Solo `Type2`: **386 (48.25 %)** |
| Detección de outliers (IQR) + Boxplot | Celdas 10–11 (Code #6–#7) | `columnas_numericas`, `q1`, `q3`, `iqr`, `plt.boxplot` | HP 19, Def 13, SpAtk 10, Atk 7, SpDef 7, Speed 2 (se conservan) |
| Distribución de la clase `Legendary` | Celda 13 (Code #8) | `conteo`, `df["Legendary"].value_counts()` | 735 (91.88 %) vs 65 (8.12 %) + gráfico de barras |
| Separar `X` (crudo, 9 cols) e `y` (`0/1`) | Celda 15 (Code #9) | `columnas_categoricas`, `X`, `y` | `X: (800, 9)`, `y: (800,)` con clases `[0, 1]` |
| `ColumnTransformer` + sub-pipeline categórico | Celda 17 (Code #10) | `procesador_categorico`, `preprocesador`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler` | 2 carriles (`numericas`, `categoricas`) |
| `Pipeline` completo + `MLPClassifier` base | Celda 19 (Code #11) | `modelo` (`preprocesamiento` + `red`) | Diagrama interactivo de `Pipeline` (`(50, 25)`, `relu`, `adam`, `max_iter=500`) |
| Split 80/20 estratificado | Celda 21 (Code #12) | `train_test_split(..., stratify=y)` | Train `(640, 9)` y Test `(160, 9)`, ambos 8.12 % |
| Entrenamiento base, métricas y matriz de confusión | Celdas 23–24 (Code #13–#14) | `modelo.fit`, `n_iter_`, `classification_report`, `ConfusionMatrixDisplay` | 157 épocas, Acc train 1.0 / test 0.925, F1 0.50 (142/5/7/6) |
| Verificar las 49 columnas que recibe la red | Celda 26 (Code #15) | `preprocesador_ajustado`, `get_feature_names_out()` | `(640, 49)` y prefijos `numericas__` / `categoricas__` |
| Validación cruzada 5 pliegues + gráfico pareado | Celdas 28–29 (Code #16–#17) | `validacion`, `StratifiedKFold`, `cross_val_score` | Acc **0.955 ± 0.008**, F1 **0.699 ± 0.057** |
| Ablación del preprocesamiento + boxplot + `loss_curve_` | Celdas 31–33 (Code #18–#20) | `armar_pipeline`, `variantes`, `modelo_sin_escalar`, `loss_curve_` | Completo 0.699 · Sin escalar 0.435 (132 ép.) · Sin cat. 0.629 |
| `GridSearchCV` (24 comb.) + CSV + gráfica train vs val | Celdas 35–37 (Code #21–#23) | `parametros`, `busqueda`, `cv_results_`, `tabla_resultados` | Ganador `(25,) \| lr=0.001 \| alpha=0.01` → **0.760 ± 0.036**; guarda CSV |
| Evaluación final del mejor modelo en `X_test` + matriz | Celdas 39–40 (Code #24–#25) | `mejor_modelo = busqueda.best_estimator_` | Acc test 0.9313, Prec 0.60, Rec 0.46, F1 0.52 (143/4/7/6) |
| Análisis cualitativo de errores (FN y FP por nombre) | Celda 41 (Code #26) | `falsos_negativos`, `falsos_positivos`, `indice`, `posicion`, `df.loc` | 7 FN (borde 580–600) y 4 FP (Mega Gardevoir + Mew, Manaphy, Cresselia) |
| Interpretación final y 4 conclusiones | Celda 42 (MD) | Tabla comparativa base vs mejor + 4 conclusiones | Sobreajuste vs subajuste, ruido de etiqueta, mejoras |

---

## 1. Selección adecuada del dataset y enlace a Kaggle (10 %)

### Qué responder y por qué
- **Dataset y enlace:** *Pokémon with Stats* (`PokemonData.csv`, reutilizado de la Práctica 1), con enlace directo a Kaggle: `https://www.kaggle.com/datasets/abcsds/pokemon` (**800 Pokémon** de generaciones 1 a 6, **12 columnas**).
- **Por qué es adecuado para esta práctica:**
  - Es un problema claro de [[aprendizaje-supervisado]] de [[clasificacion]] binaria: predecir `Legendary` (`True`/`False` → `1`/`0`).
  - Mezcla [[tipos-de-variables]] distintas: **6 numéricas** (`HP`, `Attack`, `Defense`, `SpAtk`, `SpDef`, `Speed`) y **3 categóricas** (`Type1`, `Type2`, `Generation`), exactamente lo que justifica usar un [[column-transformer|`ColumnTransformer`]].
  - Presenta [[valores-faltantes]] estructurales (`Type2`), permitiendo demostrar la imputación automatizada dentro del [[pipeline]].
  - Tiene fuerte [[desbalance-de-clases]] (~8.12 % legendarios), lo que obliga a aplicar estratificación y a evaluar con F1 en lugar de conformarse con *accuracy*.
- **Control experimental:** se fija una única semilla `SEMILLA = 42` en todas las operaciones aleatorias (`train_test_split`, `StratifiedKFold`, `MLPClassifier`) y se silencia únicamente `ConvergenceWarning` (para evitar decenas de avisos durante las 120 corridas de `GridSearchCV` sin ocultar advertencias reales).

### Dónde mostrarlo
- **Notebook:** Celda 1 (portada), Celda 2 (Code #1, imports y constantes), Celda 3 (MD, enlace Kaggle y justificación) y Celda 4 (Code #2, carga del CSV).
- **Informe:** Cabecera (enlace Kaggle) y §1 (*Planteamiento y exploración inicial*) de `informe/informe_practica2.pdf`.

### Código clave y líneas que te pueden señalar al azar

**Celdas 2 (Code #1) y 4 (Code #2) — Configuración reproducible y carga segura:**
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

| Línea crítica | Qué hace y por qué está ahí |
|---|---|
| `warnings.filterwarnings("ignore", category=ConvergenceWarning)` | Silencia **solo** el aviso de `MLPClassifier` cuando alcanza `max_iter=500` sin converger (frecuente en variantes sin escalar o combinaciones malas de `GridSearchCV`), dejando visibles otros warnings importantes. |
| `SEMILLA = 42` | Semilla única para reproducir exactamente el split 80/20, los 5 pliegues y los pesos iniciales de la red. |
| `pd.read_csv("PokemonData.csv", encoding="utf-8-sig")` | Lee el CSV eliminando el carácter invisible BOM (`\ufeff`) al inicio del archivo para que la primera columna se llame `"Num"` limpiamente. |

> Para el detalle del resto de imports y constantes de color, ver [[practica2/GUIA_CODIGO|Guía de código — Celdas #1 y #2]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Cambiar `encoding="utf-8-sig"` por `"utf-8"`:** la primera columna aparece como `"\ufeffNum"` en `df.head()` y `df.info()`. Aunque `Num` no entra en `X`, cualquier acceso `df["Num"]` fallaría con `KeyError`.
- **Quitar `category=ConvergenceWarning` (`warnings.filterwarnings("ignore")`):** ocultaría **todas** las advertencias de Python/Pandas/scikit-learn (por ejemplo divisiones por cero en precisión/F1 o deprecaciones). Nunca conviene silenciar todo a ciegas.
- **Cambiar `SEMILLA = 42` por `7` o `None`:** con `7` sigue siendo reproducible pero cambian los 13 legendarios que caen en `X_test` y los pesos iniciales (variando las métricas de test unos puntos); con `None` cada corrida cambia. Precisamente por esa sensibilidad existe la validación cruzada.

---

## 2. Exploración y análisis inicial de los datos (20 %)

### Qué responder y por qué
- **Esquema y escalas (`df.info()`, `df.describe()`):**
  - 800 filas × 12 columnas; en pandas 3 las columnas de texto (`Name`, `Type1`, `Type2`) figuran como `str` (no `object`).
  - `Generation` viene como `int64` (`1..6`), pero conceptualmente es **categórica nominal** (Gen 6 no vale el doble que Gen 3), por lo que va a `columnas_categoricas`.
  - Las 6 estadísticas base tienen escalas y dispersiones distintas (`HP` 1–255, `Attack` 5–190, `Defense` 5–230, `SpAtk` 10–194, `SpDef` 20–230, `Speed` 5–180) frente a las futuras columnas `0/1` de One-Hot → justifica [[estandarizacion-z-score|`StandardScaler`]].
- **[[valores-faltantes|Valores faltantes]]:** únicamente `Type2` tiene nulos: **386 de 800 (48.25 %)**. Es un faltante *estructural* (Pokémon de un único tipo), no un dato perdido; se imputa con `"None"` dentro del pipeline.
- **[[outliers|Valores atípicos]] ([[mediana-y-cuartiles|regla 1.5 × IQR]] + [[histograma-y-boxplot|boxplot]]):**
  - Conteo: `HP` **19** (`5.0–125.0`), `Defense` **13** (`-10.0–150.0`), `SpAtk` **10** (`-18.125–162.875`), `Attack` **7** (`-12.5–167.5`), `SpDef` **7** (`-10.0–150.0`), `Speed` **2** (`-22.5–157.5`).
  - **Decisión:** **se conservan todos**. Son valores reales del dominio (Blissey 255 HP, Shuckle 230 Defense, legendarios y formas Mega); eliminarlos recortaría justamente la clase minoritaria.
- **[[desbalance-de-clases|Distribución de clases (`Legendary`)]]:** **735 no legendarios (91.88 %)** vs **65 legendarios (8.12 %)**. Un modelo trivial que diga siempre `"No legendario"` obtiene **91.88 % de accuracy** con **F1 = 0.0** → obliga a usar particiones estratificadas (`stratify=y`, `StratifiedKFold`) y optimizar **F1** de la clase legendaria.
- **Separación [[caracteristicas-y-etiqueta|`X` e `y`]]:** `X` conserva solo las **9 columnas útiles en crudo** (`6 numéricas + 3 categóricas`), excluyendo `Num` y `Name` (identificadores que inducen memorización) y `Legendary` (la etiqueta). `y` convierte `True/False` en `1/0`. A diferencia de la Práctica 1, **no se transforma nada a mano antes del split**.

### Dónde mostrarlo
- **Notebook:** Celdas 4–6 (`head`, `info`, `describe`), Celda 8 (faltantes), Celdas 10–11 (IQR + boxplot), Celda 13 (clases + barras) y Celda 15 (separación `X`, `y`).
- **Informe:** §1 (*Planteamiento y exploración inicial*) de `informe/informe_practica2.pdf`.

### Código clave y líneas que te pueden señalar al azar

**Celdas 8 (Code #5), 10 (Code #6), 13 (Code #8) y 15 (Code #9) — Faltantes, IQR, clases y separación `X`/`y`:**
```python
# Celda 8 (Code #5) — Valores faltantes
faltantes = df.isna().sum()
porcentaje = faltantes / len(df) * 100
tabla_faltantes = pd.DataFrame({"faltantes": faltantes, "porcentaje (%)": porcentaje.round(2)})

# Celda 10 (Code #6) — Detección de outliers con regla IQR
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

| Línea crítica | Qué hace y por qué está ahí |
|---|---|
| `iqr = q3 - q1` y `q1 - 1.5 * iqr` / `q3 + 1.5 * iqr` | Regla de Tukey sobre cuartiles; identifica extremos en cada estadística sin depender de la media (que es sensible a extremos). |
| `if valor < limite_inferior or valor > limite_superior:` | Usa `or` porque un valor es atípico si sale por la cola inferior **o** por la superior. |
| `columnas_categoricas = ["Type1", "Type2", "Generation"]` | Incluye `Generation` como categórica (no en `columnas_numericas`) para que reciba One-Hot en vez de escala lineal. |
| `X = df[columnas_numericas + columnas_categoricas]` | Concatena las 2 listas (9 columnas) y excluye `Num`, `Name` y `Legendary`. `X` queda crudo para que el `Pipeline` haga todo. |
| `y = df["Legendary"].astype(int)` | Convierte booleanos a `0` y `1`, requerido de forma limpia para `scoring="f1"` (clase positiva = `1`). |

> Para los gráficos de boxplot (Celda #7), barras de clases (Celda #8) y `df.info()`/`df.describe()` (Celdas #3–#4), ver [[practica2/GUIA_CODIGO|Guía de código — Celdas #3 a #9]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Eliminar las filas con outliers antes de entrenar:** borras legendarios y formas Mega (que tienen stats extremos por diseño), achicando aún más los 65 casos positivos y empeorando la capacidad de la red para reconocer legendarios.
- **Cambiar `or` por `and` en la condición IQR:** fallo silencioso → imprime `0` outliers en las 6 columnas (ningún número es menor que el mínimo y mayor que el máximo a la vez).
- **Incluir `"Legendary"` en `X`:** fuga total de etiqueta → 100 % accuracy y F1 = 1.0 artificiales, modelo inútil en producción.
- **Incluir `"Name"` en `X`:** `OneHotEncoder` crea 800 columnas binarias (una por Pokémon); en test todos los nombres son desconocidos (`handle_unknown="ignore"` los vuelve ceros) y solo induce memorización en train.
- **¿Por qué aquí no hizo falta `df["Generation"].astype(str)` como en la Práctica 1?** Porque `SimpleImputer(..., fill_value="None")` sobre el bloque mixto de 3 columnas produce un arreglo `object` y `OneHotEncoder` trata cada entero `1..6` como categoría discreta sin error.

---

## 3. Implementación del pipeline y preprocesamiento (25 %)

### Qué responder y por qué
- **Flujo automatizado ([[pipeline]] + [[column-transformer]]):**
  - `ColumnTransformer` separa `X` (9 columnas) en 2 carriles paralelos y vuelve a unir la salida horizontalmente:
    1. **Carril `numericas` (6 cols):** `StandardScaler()` → lleva cada estadística a media 0 y desviación 1 ([[estandarizacion-z-score]]).
    2. **Carril `categoricas` (3 cols):** sub-pipeline `procesador_categorico` en serie: `SimpleImputer(strategy="constant", fill_value="None")` → `OneHotEncoder(handle_unknown="ignore")` → produce **43 columnas binarias** (18 `Type1` + 19 `Type2` con `"None"` + 6 `Generation`, [[one-hot-encoding]]).
  - Salida total del `preprocesador`: **49 entradas numéricas** (verificada en Celda 26 con `transform(X_train).shape == (640, 49)` y `get_feature_names_out()`).
- **Red neuronal base ([[mlp|`MLPClassifier`]]):**
  - `hidden_layer_sizes=(50, 25)`: 2 capas ocultas (50 → 25 neuronas); entrada (49) y salida (1 sigmoide binaria) se deducen automáticamente.
  - `activation="relu"` ([[funciones-de-activacion]]), `solver="adam"` ([[optimizador-adam]] / [[descenso-del-gradiente]]), `max_iter=500` ([[epocas-y-lotes]]), `random_state=SEMILLA`. Valores por defecto relevantes: `alpha=0.0001` ([[regularizacion-l2]]), `learning_rate_init=0.001`, parada temprana por tolerancia (`tol=1e-4`, `n_iter_no_change=10`).
  - **Capacidad:** $49\cdot 50 + 50 + 50\cdot 25 + 25 + 25\cdot 1 + 1 = \mathbf{3\,801}$ **pesos** para 640 filas → anticipa [[sobreajuste]].
- **División [[train-test-split]] 80/20 estratificada:** **640 filas en entrenamiento** (52 legendarios, 8.12 %) y **160 filas en prueba** (13 legendarios, 8.12 %).
- **Cero [[fuga-de-informacion]] automática ([[fit-y-transform]]):**
  - `modelo.fit(X_train, y_train)` ejecuta `preprocesador.fit_transform(X_train)` (medias, desviaciones y categorías aprendidas **solo** con train) y luego `red.fit(...)`.
  - `modelo.predict(X_test)` ejecuta `preprocesador.transform(X_test)` (sin reajustar jamás) y luego `red.predict(...)`.
- **Desempeño del modelo base en la partición inicial:**
  - Convergió en **157 épocas** (antes de 500).
  - Accuracy entrenamiento = **1.000** vs Accuracy prueba = **0.925** (apenas +0.6 pts sobre el 0.919 trivial).
  - Clase legendaria en prueba ([[metricas-de-clasificacion]]): Precisión **0.55**, Recall **0.46**, **F1 = 0.50**.
  - [[matriz-de-confusion|Matriz de confusión]]: **142 VN, 5 FP, 7 FN, 6 VP** (atrapa 6 de 13 legendarios y se le escapan 7).

### Dónde mostrarlo
- **Notebook:** Celda 17 (`ColumnTransformer`), Celda 19 (`Pipeline` + `MLPClassifier` + diagrama visual), Celda 21 (`train_test_split`), Celdas 23–24 (`fit`, reporte y matriz de confusión) y Celda 26 (inspección de las 49 columnas).
- **Informe:** §2 (*Arquitectura del Pipeline sin fuga de datos*, Tabla 1) y comienzo de §3 de `informe/informe_practica2.pdf`.

### Código clave y líneas que te pueden señalar al azar

**Celdas 17 (Code #10), 19 (Code #11), 21 (Code #12), 23 (Code #13) y 26 (Code #15):**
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

# Celda 26 (Code #15) — Inspección de las 49 entradas que llegan a la red
preprocesador_ajustado = modelo.named_steps["preprocesamiento"]
matriz_procesada = preprocesador_ajustado.transform(X_train)
nombres_columnas = preprocesador_ajustado.get_feature_names_out()
```

| Línea crítica | Qué hace y por qué está ahí |
|---|---|
| `OneHotEncoder(handle_unknown="ignore")` | Si en un pliegue de CV o en test aparece una categoría no vista en train (ej. `Type1 = Flying`, que solo tiene 4 Pokémon), codifica todo ceros en vez de romper con `ValueError`. |
| `ColumnTransformer([("numericas", ...), ("categoricas", ...)])` | Enruta cada grupo de columnas a su transformador y une la salida. Por defecto `remainder="drop"`, descartando cualquier columna no declarada. |
| `modelo.fit(X_train, y_train)` / `modelo.predict(X_test)` | Ejecuta `fit_transform` solo en train y únicamente `transform` en test: previene fuga de información de forma estructural. |
| `modelo.named_steps["red"].n_iter_` | Baja un nivel dentro del `Pipeline` para leer un atributo aprendido (`_`) del `MLPClassifier` (157 épocas). |
| `preprocesador_ajustado.transform(X_train)` | Usa `.transform()` (NO `.fit_transform()`) porque el preprocesador ya se ajustó dentro de `modelo.fit`. Confirma `(640, 49)` y prefijos `numericas__` / `categoricas__`. |

> Para la matriz de confusión del modelo base (Celda #14) y detalles línea a línea, ver [[practica2/GUIA_CODIGO|Guía de código — Celdas #10 a #15]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Quitar `handle_unknown="ignore"` en `OneHotEncoder()`:** si un tipo raro (como `Flying`) cae solo en validación/test y no en train, lanza `ValueError: Found unknown categories` durante CV o predicción.
- **Invertir `imputador` y `one_hot` en `procesador_categorico`:** `OneHotEncoder` procesaría los `NaN` antes (o fallaría al mezclar matriz dispersa con `"None"`); el orden **imputar → codificar** es obligatorio.
- **Cambiar `activation="relu"` por `"identity"`:** toda red multicapa con activación lineal colapsa matemáticamente a un clasificador lineal simple; pierde capacidad para patrones no lineales.
- **Cambiar `hidden_layer_sizes=(50, 25)` por `(500, 500, 500)`:** cientos de miles de pesos para 640 filas → entrenamiento lento y mayor sobreajuste sin mejora en generalización.
- **Bajar `max_iter=500` a `max_iter=10`:** corta el aprendizaje prematuramente → **[[subajuste]]** incluso en entrenamiento.
- **Quitar `stratify=y` en `train_test_split`:** la proporción de legendarios en test puede desviarse al azar del 8.12 %, sesgando la evaluación.
- **Escribir `modelo.n_iter_` en vez de `modelo.named_steps["red"].n_iter_`:** lanza `AttributeError` porque `n_iter_` pertenece al `MLPClassifier`, no al `Pipeline`.
- **Invertir `classification_report(prediccion_test, y_test)`:** **fallo silencioso grave** — intercambia precisión por recall y falsea `support`. En scikit-learn siempre va `(y_true, y_pred)`.

---

## 4. Aplicación de validación cruzada y análisis de resultados (25 %)

### Qué responder y por qué
- **Por qué hace falta [[validacion-cruzada]]:** con solo 13 legendarios en `X_test`, 1 solo acierto o fallo mueve el recall ~8 puntos. Se aplica `StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)` **únicamente sobre `(X_train, y_train)`** (640 filas → 5 pliegues de 128 filas con ~10–11 legendarios cada uno). `X_test` **jamás se toca** hasta el final.
- **Validación cruzada del modelo base (Celda 28):**
  - Accuracy por pliegue: `[0.969, 0.953, 0.945, 0.953, 0.953]` → **0.955 ± 0.008** (muy estable, pero engañosa por el desbalance).
  - F1 (legendario) por pliegue: `[0.750, 0.700, 0.588, 0.727, 0.727]` → **0.699 ± 0.057** (oscila 16 puntos entre pliegues por el bajo soporte positivo).
- **Estudio de ablación del preprocesamiento (Celdas 31–33):** comparando 3 variantes con los **mismos 5 pliegues** y la misma red `(50, 25)`:

| Variante del pipeline | F1 medio (CV 5 pliegues) | Desviación | Épocas (train) | Interpretación |
|---|---|---|---|---|
| **Completo (`StandardScaler` + `OneHotEncoder`)** | **0.699** | **0.057** | 157 | Pérdida baja suave y continua hasta ~0.003 |
| Sin categóricas (solo 6 stats escaladas) | 0.629 | 0.114 | — | Quitar `Type1`/`Type2`/`Generation` pierde señal real (37.5 % de `Dragon` y 24.6 % de `Psychic` son legendarios) |
| Sin escalar (`"passthrough"` + One-Hot) | **0.435** | **0.158** | 132 | Stats 5–255 mezclados con 0/1 producen gradientes en zigzag; la [[curvas-de-aprendizaje\|curva de pérdida]] arranca en ~1.8 y **se estanca** en ~0.1 |

- **Búsqueda de hiperparámetros con [[grid-search|`GridSearchCV`]] (Celdas 35–37):**
  - Rejilla: `hidden_layer_sizes` ∈ `[(10,), (25,), (50, 25), (100, 50)]` × `learning_rate_init` ∈ `[0.001, 0.01]` × `alpha` ([[regularizacion-l2]]) ∈ `[0.0001, 0.01, 1.0]` = **24 combinaciones × 5 pliegues = 120 redes entrenadas**, optimizando `scoring="f1"` con `return_train_score=True`.
  - **Ganador (#1):** **`(25,) | lr=0.001 | alpha=0.01`** → **F1 val = 0.760 ± 0.036** (F1 train = 0.998). Supera en **+6.1 puntos** y menor varianza al modelo base (`(50, 25) | lr=0.001 | alpha=0.0001`, puesto #17 con `0.699 ± 0.057`).
  - **Empates en el top 5:** puestos #1 a #5 están entre `0.734` y `0.760`, diferencias menores que su desviación estándar (`±0.036–0.051`).
  - **Diagnóstico [[sobreajuste]] vs [[subajuste]]:**
    - Casi todas las combinaciones tienen `mean_train_score ≈ 1.00` vs validación `0.70–0.76` → **sobreajuste** (memorizan las 640 filas; redes grandes `(100, 50)` no mejoran).
    - Redes pequeñas con regularización fuerte (`alpha=1.0`, `lr=0.001`): `(25,)` cae a train `0.910` / val `0.666` (#23) y `(10,)` cae a train `0.865` / val `0.633` (#24) → **subajuste**.
- **Evaluación definitiva en `X_test` y análisis de errores (Celdas 39–41):**
  - `mejor_modelo = busqueda.best_estimator_` (ya reentrenado en los 640 de `X_train` por `refit=True` por defecto).
  - En `X_test` (160 filas, 13 legendarios): Acc train **1.000**, Acc test **0.9313** (vs 0.925 base), Precisión **0.60** (sube desde 0.55), Recall **0.46**, **F1 = 0.52** (matriz: **143 VN, 4 FP, 7 FN, 6 VP**, 1 FP menos que el base).
  - **Por qué F1 test (0.52) < F1 CV (0.760):** en test solo hay 13 legendarios (cada fallo quita ~8 pts de recall) y elegir el mejor entre 24 modelos en CV introduce un ligero sesgo optimista. La CV (5 pliegues) es la estimación más confiable.
  - **Hallazgo cualitativo de errores (Celda 41):**
    - **7 Falsos Negativos:** *Moltres, Cobalion, Articuno, Regirock, Zygarde50% Forme, Darkrai, Diancie* — todos suman 580–600 (el límite inferior de los legendarios).
    - **4 Falsos Positivos:** *GardevoirMega Gardevoir* (618) y ***Mew, Manaphy, Cresselia*** (600) — míticos/legendarios en los videojuegos que el CSV marca como `False`. Parte del error residual es **ruido en la etiqueta**, no fallo del pipeline.

### Dónde mostrarlo
- **Notebook:** Celdas 28–29 (CV base + gráfico), Celdas 31–33 (ablación + boxplot + `loss_curve_`), Celdas 35–37 (`GridSearchCV` + CSV + gráfica horizontal train vs val), Celdas 39–41 (evaluación final en `X_test`, matriz de confusión y tabla de FN/FP).
- **Archivos:** `salidas/resultados_gridsearch.csv` (24 filas ordenadas por ranking).
- **Informe:** §3 (Tabla 2, Fig. 1) y §4 (Tablas 3 y 4, Figs. 2 y 3) de `informe/informe_practica2.pdf`.

### Código clave y líneas que te pueden señalar al azar

**Celdas 28 (Code #16), 31 (Code #18), 33 (Code #20), 35–36 (Code #21–#22), 39 (Code #24) y 41 (Code #26):**
```python
# Celda 28 (Code #16) — Validación cruzada estratificada (solo sobre X_train)
validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
accuracy_pliegues = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="accuracy")
f1_pliegues = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="f1")

# Celda 31 (Code #18) — Fábrica de pipelines para ablación del preprocesamiento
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

# Celda 35 (Code #21) — GridSearchCV sobre el Pipeline completo
parametros = {
    "red__hidden_layer_sizes": [(10,), (25,), (50, 25), (100, 50)],
    "red__learning_rate_init": [0.001, 0.01],
    "red__alpha": [0.0001, 0.01, 1.0],
}
busqueda = GridSearchCV(modelo, parametros, cv=validacion, scoring="f1", return_train_score=True)
busqueda.fit(X_train, y_train)

# Celda 36 (Code #22) — Extracción y exportación de resultados
resultados = pd.DataFrame(busqueda.cv_results_)
tabla_resultados = resultados[["combinacion", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]]
tabla_resultados = tabla_resultados.sort_values("rank_test_score")
tabla_resultados.to_csv("salidas/resultados_gridsearch.csv", index=False)

# Celda 39 (Code #24) — Evaluación final en X_test (intocable hasta aquí)
mejor_modelo = busqueda.best_estimator_
prediccion_train_final = mejor_modelo.predict(X_train)
prediccion_test_final = mejor_modelo.predict(X_test)

# Celda 41 (Code #26) — Análisis cualitativo de errores (sincronización índice vs posición)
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

| Línea crítica | Qué hace y por qué está ahí |
|---|---|
| `cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="f1")` | Clona el `Pipeline` 5 veces, ajusta `StandardScaler` y `OneHotEncoder` **dentro de cada pliegue** (cero fuga) y evalúa el F1 de legendarios sin tocar `X_test`. |
| `("numericas", "passthrough", columnas_numericas)` | Palabra reservada de `ColumnTransformer`: deja pasar las 6 stats crudas (`5–255`) sin escalar para aislar el efecto de `StandardScaler`. |
| `plt.yscale("log")` sobre `loss_curve_` | Como la pérdida (`log-loss`, [[funcion-de-perdida]]) va de `1.8` a `0.003`, la escala logarítmica evita que la zona baja quede aplastada y muestra el estancamiento sin escalar (~0.1). |
| `"red__hidden_layer_sizes": [(10,), (25,), ...]` | Sintaxis `paso__parametro` (doble guion bajo) para apuntar al paso `"red"` dentro del `Pipeline`. La coma en `(10,)` y `(25,)` define una tupla de 1 capa oculta. |
| `return_train_score=True` | Guarda `mean_train_score` en `cv_results_` para medir la brecha train vs validación ([[sobreajuste]]/[[subajuste]]). |
| `mean_test_score` en `cv_results_` | **Ojo con el nombre de sklearn:** representa el promedio sobre los 5 pliegues de **validación** dentro de `X_train`, NO el conjunto `X_test`. |
| `mejor_modelo = busqueda.best_estimator_` | Devuelve el `Pipeline` ganador **ya reentrenado** en los 640 datos de `X_train` (`refit=True` por defecto). |
| `y_test[indice]` vs `prediccion_test_final[posicion]` | `y_test` (Series de Pandas) conserva los índices originales de `df` (`0..799`), mientras `predict()` devuelve un array NumPy (`0..159`). `posicion` mantiene ambos alineados y `indice` permite rescatar `"Name"` desde `df.loc`. |

> Para las gráficas detalladas de CV pareada (Celda #17), boxplot de ablación (Celda #19), barras horizontales con `xerr` y `zorder=3` de `GridSearchCV` (Celda #23) y matriz de confusión final (Celda #25), ver [[practica2/GUIA_CODIGO|Guía de código — Celdas #16 a #26]].

### Si te pide modificarlo en vivo / "¿Qué pasa si...?"
- **Cambiar `n_splits=5` por `n_splits=10` (o `3`):** con `10` cada pliegue tiene solo ~5 legendarios (F1 aún más ruidoso y `GridSearchCV` pasa a 240 redes); con `3` cada pliegue entrena con menos datos (~35 legendarios). `5` es el equilibrio estándar con 52 positivos.
- **Cambiar `StratifiedKFold` por `KFold`:** reparte los 52 legendarios sin garantizar proporción; un pliegue puede quedar con 4 legendarios y otro con 16, disparando la desviación del F1.
- **Cambiar `shuffle=True` por `shuffle=False` dejando `random_state=SEMILLA`:** lanza `ValueError` inmediato en scikit-learn (`random_state` no tiene efecto si `shuffle=False`).
- **Quitar el `Pipeline` y preprocesar `X_train` fuera antes de `cross_val_score`:** **[[fuga-de-informacion]] entre pliegues** — las medias del escalador y las categorías del One-Hot verían el pliegue de validación en cada ronda, inflando optimistamente el F1.
- **Pasar `X, y` (800 filas) en vez de `X_train, y_train` a `cross_val_score` o `GridSearchCV`:** contamina el examen final `X_test` durante la selección de hiperparámetros.
- **Cambiar `"passthrough"` por `"drop"` en `armar_pipeline`:** borra las 6 estadísticas numéricas en vez de pasarlas sin escalar (cambia el experimento a "Sin numéricas").
- **Quitar el prefijo `red__` en `parametros` (`"hidden_layer_sizes"`):** lanza `ValueError: Invalid parameter` porque el estimador pasado a `GridSearchCV` es un `Pipeline`, no el `MLPClassifier` directo.
- **Cambiar `scoring="f1"` por `scoring="accuracy"` en `GridSearchCV`:** con 91.9 % de no legendarios puede premiar modelos conservadores (ej. `alpha=1.0`) que aciertan la clase mayoritaria pero detectan menos legendarios.
- **Quitar `return_train_score=True` o poner `refit=False`:** sin `return_train_score=True` salta `KeyError` en Celda 36 (`mean_train_score`); con `refit=False` salta `AttributeError` en Celda 39 (`best_estimator_` no existe).
- **Usar `prediccion_test_final[indice]` en vez de `[posicion]` en Celda 41:** lanza `IndexError` (porque `indice` llega hasta 799 y el array mide 160), o peor, cuando `indice < 160` toma la predicción de otro Pokémon.

---

## 5. Reporte y conclusiones (20 %)

### Qué responder y por qué
Las **4 conclusiones principales** respaldadas con cifras exactas (Celda 42 del notebook y §5 del informe):

1. **Importancia del preprocesamiento en Deep Learning:** fue el factor decisivo del experimento. Escalar con `StandardScaler` subió el F1 medio en CV de **0.435 a 0.699 (+26.4 pts)** y estabilizó la pérdida; codificar tipos y generación con `OneHotEncoder` sumó **+7.0 pts** (0.629 → 0.699). Ajustar hiperparámetros con `GridSearchCV` agregó **+6.1 pts** adicionales (0.699 → 0.760). Ningún ajuste de arquitectura compensa un mal preprocesamiento.
2. **Utilidad de los pipelines (`Pipeline` + `ColumnTransformer`):** encapsulan imputación, escalado, One-Hot y red neuronal en un único objeto reproducible (`SEMILLA = 42`), compatible directamente con `cross_val_score` y `GridSearchCV`, y eliminan la **[[fuga-de-informacion]]** de forma automática en cada pliegue.
3. **Valor de la [[validacion-cruzada]]:** un solo split 80/20 con 13 legendarios en test es frágil (F1 = 0.50–0.52). La CV estratificada de 5 pliegues entregó media y desviación confiables (F1 **0.699–0.760 ± 0.04–0.06**), desenmascaró el engaño de la exactitud (0.955) y permitió diagnosticar **[[sobreajuste]]** (train ≈ 1.0 vs val ≈ 0.75) frente a **[[subajuste]]** (redes chicas + `alpha=1.0`, train 0.865 / val 0.633).
4. **Limitaciones y mejoras concretas:** con 800 filas y 65 legendarios (52 en train), la red neuronal sobreajusta y existe **ruido de etiqueta** en especies míticas (*Mew, Manaphy, Cresselia*). Mejoras propuestas: ajustar el umbral de decisión (`predict_proba`) para subir el recall, aplicar manejo de desbalance (SMOTE dentro del pipeline o pesos de clase), activar `early_stopping=True` y comparar contra modelos tabulares clásicos (regresión logística regularizada o árboles).

### Dónde mostrarlo
- **Notebook:** Celda 42 (tabla comparativa final + interpretación + 4 conclusiones).
- **Informe PDF:** `informe/informe_practica2.pdf` (§1 Planteamiento y EDA, §2 Pipeline, §3 Validación simple/CV/ablación, §4 `GridSearchCV`/test/errores, §5 Conclusiones y mejoras; incluye 4 tablas y 5 figuras exportadas del notebook).
- **Salida reproducible:** `salidas/resultados_gridsearch.csv` (las 24 combinaciones con train, val, std y ranking).

### Resumen cuantitativo consolidado (evidencia de respaldo)

| Experimento / Modelo | F1 train (CV) | F1 val (CV 5 pliegues) | Acc. test | Prec. / Rec. / F1 test | Diagnóstico |
|---|---|---|---|---|---|
| Base `(50, 25)` — Sin escalar | — | 0.435 ± 0.158 | — | — | Convergencia estancada (132 ép., pérdida ~0.1) |
| Base `(50, 25)` — Sin categóricas | — | 0.629 ± 0.114 | — | — | Pérdida de señal de tipo/generación |
| Base `(50, 25)` — Completo (`alpha=0.0001`) | 1.000 | 0.699 ± 0.057 | 0.925 | 0.55 / 0.46 / 0.50 | Sobreajuste (142 VN, 5 FP, 7 FN, 6 VP) |
| Peor `GridSearchCV` `(10,) \| lr=0.001 \| alpha=1.0` | 0.865 | 0.633 ± 0.074 | — | — | **Subajuste** (capacidad + regularización excesiva) |
| **Mejor `GridSearchCV` `(25,) \| lr=0.001 \| alpha=0.01`** | **0.998** | **0.760 ± 0.036** | **0.9313** | **0.60 / 0.46 / 0.52** | Sobreajuste reducido, menor varianza (143 VN, 4 FP, 7 FN, 6 VP) |

### Si te pide probar una mejora en vivo sobre las conclusiones
- **Probar `early_stopping=True` en la red (Celda 19):** añadir `early_stopping=True` dentro de `MLPClassifier(...)`. Reserva internamente un 10 % de entrenamiento para detener antes de memorizar al 100 % (reduce sobreajuste, aunque con solo 52 legendarios la muestra interna de validación es muy chica).
- **Subir el recall ajustando el umbral (Celda 39):** cambiar `mejor_modelo.predict(X_test)` por `(mejor_modelo.predict_proba(X_test)[:, 1] >= 0.3).astype(int)`. Detecta más legendarios (sube recall, bajan FN) a costa de aceptar algún falso positivo extra (baja precisión).
- **Comparar contra un modelo clásico sin reescribir el pipeline (Celda 19):** reemplazar únicamente el paso `"red"` por `LogisticRegression(class_weight="balanced", max_iter=500)` reutilizando exactamente el mismo `preprocesador` y el mismo `cross_val_score`.

---

## Banco rápido de preguntas trampa

1. **"En la Celda 36 aparece `mean_test_score`, ¿entonces `GridSearchCV` usó `X_test`?"**
   No. Es terminología interna de scikit-learn: en `cv_results_`, `"test"` se refiere al pliegue de **validación** de cada vuelta de CV sobre `X_train`. `X_test` nunca entra a `busqueda.fit(X_train, y_train)` y solo se evalúa en la Celda 39.
2. **"Tu red sin escalar paró en 132 épocas y con escalado en 157: ¿entonces sin escalar convergió más rápido?"**
   Al revés: **se estancó prematuramente**. `MLPClassifier` para cuando la pérdida no mejora al menos `tol=1e-4` durante `n_iter_no_change=10` épocas seguidas; sin escalar quedó trabada en una pérdida ~0.1 (100× peor) y su F1 se desplomó a 0.435.
3. **"¿Por qué el F1 en prueba (0.52) es mucho menor que el de validación cruzada (0.760)? ¿Hay un bug?"**
   No hay bug. En `X_test` solo hay **13 legendarios** (cada fallo cuesta ~8 puntos de recall) y 3 de los 4 falsos positivos (*Mew, Manaphy, Cresselia*) son míticos mal etiquetados como `False` en el CSV. Además, elegir el ganador entre 24 configuraciones introduce un ligero sesgo optimista en CV.
4. **"El modelo base tiene 92.5 % de accuracy en prueba, ¿no es ya un excelente resultado?"**
   No: como el **91.88 %** de los Pokémon no son legendarios, predecir siempre `"No legendario"` ya da 91.88 % de accuracy con F1 = 0.0. El modelo base solo detecta 6 de 13 legendarios (recall 0.46, F1 0.50).
5. **"¿Por qué ganó una red más pequeña `(25,)` frente a `(50, 25)` o `(100, 50)`?"**
   Porque con solo 640 filas (52 legendarios) en entrenamiento, `(50, 25)` ya tiene 3 801 pesos y memoriza de sobra. Reducir a 1 capa de 25 neuronas con regularización L2 moderada (`alpha=0.01`) redujo la varianza y mejoró el F1 de CV de `0.699 ± 0.057` a `0.760 ± 0.036`.
6. **"¿Cuál es la diferencia exacta entre `Pipeline` y `ColumnTransformer`?"**
   `Pipeline` encadena pasos **en serie** (uno tras otro sobre los mismos datos: imputar → One-Hot → red). `ColumnTransformer` aplica pasos **en paralelo a subconjuntos distintos de columnas** (numéricas por un lado, categóricas por otro) y concatena el resultado.
7. **"¿Qué pasa si quitas `Pipeline` y escalas todo antes de hacer `StratifiedKFold`?"**
   Cometes **[[fuga-de-informacion]]**: en cada vuelta de validación cruzada, la media y desviación de `StandardScaler` habrían usado información del pliegue de validación, inflando artificialmente las métricas.
8. **"¿Por qué necesitaste un contador `posicion` además de `indice` en el bucle de errores de la Celda 41?"**
   Porque `X_test` e `y_test` (Pandas) conservan sus índices originales de `df` (`0..799`), mientras que `prediccion_test_final` (NumPy) está indexado `0..159`. `posicion` sincroniza la predicción y `indice` permite rescatar el `"Name"` en `df.loc`.

---

## Conceptos usados en esta práctica
[[aprendizaje-supervisado]] · [[clasificacion]] · [[caracteristicas-y-etiqueta]] · [[desbalance-de-clases]] · [[tipos-de-variables]] · [[valores-faltantes]] · [[outliers]] · [[mediana-y-cuartiles]] · [[histograma-y-boxplot]] · [[one-hot-encoding]] · [[estandarizacion-z-score]] · [[train-test-split]] · [[fuga-de-informacion]] · [[fit-y-transform]] · [[pipeline]] · [[column-transformer]] · [[mlp]] · [[red-neuronal]] · [[funciones-de-activacion]] · [[optimizador-adam]] · [[descenso-del-gradiente]] · [[funcion-de-perdida]] · [[epocas-y-lotes]] · [[curvas-de-aprendizaje]] · [[validacion-cruzada]] · [[grid-search]] · [[regularizacion-l2]] · [[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[sobreajuste]] · [[subajuste]]
