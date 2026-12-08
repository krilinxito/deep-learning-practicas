---
titulo: Guía línea por línea del código — Práctica 2
tags: [practica, guia, codigo, defensa]
categoria: practica
practica: practica2
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, tipos-de-variables, valores-faltantes, outliers, mediana-y-cuartiles, histograma-y-boxplot, one-hot-encoding, estandarizacion-z-score, train-test-split, fuga-de-informacion, fit-y-transform, pipeline, column-transformer, mlp, red-neuronal, funciones-de-activacion, optimizador-adam, descenso-del-gradiente, funcion-de-perdida, epocas-y-lotes, curvas-de-aprendizaje, validacion-cruzada, grid-search, regularizacion-l2, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste]
---

# Guía línea por línea del código — Práctica 2 (Pipelines, CV y MLPClassifier)

> **Para defensa oral:** esta guía explica **cada una de las 26 celdas de código** del notebook `practica2_pokemon.ipynb`, línea por línea y en español llano, junto con las preguntas trampa del tipo *"¿qué pasaría si cambiamos X por Y?"*.
> Si primero quieres la visión teórica general y el porqué del proyecto, consulta la [[practica2/GUIA_DUMMIES|Guía general de la Práctica 2]] (y la [[practica1/GUIA_CODIGO|Guía línea por línea de la Práctica 1]] para el detalle del preprocesamiento manual).

---

## Mapa mental y generalidades (para dummies)

Antes de entrar línea por línea, domina estas **8 piezas clave** sobre las que gira toda la Práctica 2:

1. **¿Qué es un [[pipeline|Pipeline]]? (Analogía de la fábrica en cadena)**
   - En la Práctica 1 escalábamos y codificábamos a mano en variables sueltas (`df_escalado`, `df_one_hot`...). Si haces eso en [[validacion-cruzada|validación cruzada]], es facilísimo cometer [[fuga-de-informacion|fuga de información]].
   - Un **`Pipeline`** encadena varios pasos en un **único objeto**: entra el `DataFrame` crudo → pasa por el preprocesamiento → entra a la red neuronal → sale la predicción.
   - Cuando llamas `modelo.fit(X_train, y_train)`, el `Pipeline` ejecuta `fit_transform` en cada paso intermedio y `fit` en el modelo final. Cuando llamas `modelo.predict(X_test)`, ejecuta **solo `transform`** en los pasos intermedios y `predict` en el modelo final. **Imposible cometer fuga sin querer.**

2. **¿Qué es un [[column-transformer|ColumnTransformer]]? (Analogía de la aduana con 2 carriles)**
   - Un `Pipeline` normal aplica los mismos pasos a **todas** las columnas. Pero aquí tenemos dos tipos de columnas que requieren trato distinto:
     - **Carril 1 (`numericas`)**: las 6 estadísticas → pasan por `StandardScaler`.
     - **Carril 2 (`categoricas`)**: `Type1`, `Type2`, `Generation` → pasan por un sub-pipeline (`SimpleImputer` → `OneHotEncoder`).
   - `ColumnTransformer` separa las columnas por carril, transforma cada grupo por su lado y **vuelve a pegar los resultados horizontalmente** en una sola matriz numérica de 49 columnas lista para la red.

3. **¿Qué es un [[mlp|MLPClassifier]]? (La red neuronal)**
   - Es un *Multi-Layer Perceptron* ([[red-neuronal]] totalmente conectada) para [[clasificacion]]:
     - `hidden_layer_sizes=(50, 25)`: 2 capas ocultas (50 neuronas en la primera, 25 en la segunda). Ojo: si es 1 sola capa se escribe como tupla de 1 elemento con coma: `(25,)`.
     - `activation="relu"`: [[funciones-de-activacion|función de activación]] $\max(0, x)$ que permite aprender patrones no lineales.
     - `solver="adam"`: [[optimizador-adam|optimizador Adam]], una versión inteligente del [[descenso-del-gradiente]] que ajusta el tamaño de paso por cada peso.
     - `learning_rate_init`: tamaño inicial de paso (ej. `0.001` vs `0.01`).
     - `alpha`: fuerza de la [[regularizacion-l2|regularización L2]] (penaliza pesos demasiado grandes para frenar el [[sobreajuste]]).
     - `max_iter=500`: máximo de [[epocas-y-lotes|épocas]] permitidas para entrenar antes de detenerse.

4. **[[validacion-cruzada|Validación cruzada estratificada]] (`StratifiedKFold` + `cross_val_score`)**
   - Como solo hay 65 legendarios en 800 Pokémon, en un único 80/20 solo caen **13 legendarios** en prueba: acertar o fallar 1 solo Pokémon cambia las métricas un montón.
   - Con `StratifiedKFold(n_splits=5)` partimos `X_train` (640 filas) en 5 trozos (pliegues) iguales, cada uno con ~8.1% de legendarios. Se entrena 5 veces (4 trozos entrenan, 1 valida) **ajustando el `Pipeline` desde cero en cada pliegue**, y obtenemos **media ± desviación estándar**.

5. **[[grid-search|GridSearchCV]] y la sintaxis del doble guion bajo (`__`)**
   - `GridSearchCV` prueba **todas las combinaciones** de hiperparámetros con validación cruzada (aquí $4 \times 2 \times 3 = 24$ combinaciones × 5 pliegues = **120 entrenamientos**) y al final **re-entrena automáticamente** la combinación ganadora sobre todo `X_train` (eso es `busqueda.best_estimator_`).
   - Como la red vive **dentro** del `Pipeline` bajo el nombre `"red"`, para apuntar a sus hiperparámetros se usa doble guion bajo: `"red__hidden_layer_sizes"`, `"red__learning_rate_init"`, `"red__alpha"`.

6. **Por qué usamos `F1` y no `Accuracy` ([[metricas-de-clasificacion]] + [[matriz-de-confusion]])**
   - Con 91.9% de no legendarios, decir siempre `"No legendario"` da **91.9% de accuracy** y **0% de utilidad**.
   - **Precisión (legendario):** de los que la red marcó como legendarios, ¿qué fracción realmente lo era? (mide falsos positivos).
   - **Recall (legendario):** de todos los legendarios reales, ¿qué fracción atrapó la red? (mide falsos negativos).
   - **F1:** media armónica entre precisión y recall; solo es alto si **ambas** son altas. Por eso optimizamos `scoring="f1"`.

7. **Atributos de scikit-learn terminados en guion bajo (`_`)**
   - En scikit-learn, todo atributo que termina en `_` (`n_iter_`, `loss_curve_`, `best_params_`, `best_score_`, `best_estimator_`, `cv_results_`) **solo existe después de llamar a `.fit()`**.

8. **Separación sagrada de `X_test`**
   - Durante toda la Fase 3 (validación cruzada, experimento de ablación y `GridSearchCV`) **jamás tocamos `X_test`**. Solo se toca al final para la evaluación definitiva, evitando sobreajustar nuestras decisiones al conjunto de prueba.

---

## Celda de código #1 — Imports, silenciamiento de advertencia y constantes (Celda 2 del notebook)

**¿Qué hace esta celda en cristiano?**
Importa todas las herramientas de Pandas, Matplotlib y scikit-learn necesarias para construir el `Pipeline`, entrenar la red `MLPClassifier`, hacer validación cruzada y búsqueda en rejilla (`GridSearchCV`). También silencia únicamente la advertencia `ConvergenceWarning`, crea la carpeta `salidas/` y fija colores y semilla global `SEMILLA = 42`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `import os` | Módulo estándar del sistema operativo para crear la carpeta `salidas`. |
| 2 | `import warnings` | Módulo estándar de Python para controlar qué mensajes de advertencia (*warnings*) se muestran u ocultan. |
| 4 | `import pandas as pd` | Librería para manejar tablas (`DataFrame`). |
| 5 | `import matplotlib.pyplot as plt` | Librería para dibujar gráficas. |
| 7 | `from sklearn.compose import ColumnTransformer` | Permite aplicar distintas transformaciones a distintas columnas en paralelo ([[column-transformer]]). |
| 8 | `from sklearn.pipeline import Pipeline` | Permite encadenar preprocesamiento y modelo en un único estimador seguro contra fuga ([[pipeline]]). |
| 9 | `from sklearn.impute import SimpleImputer` | Rellena [[valores-faltantes]] (`Type2` → `"None"`). |
| 10 | `from sklearn.preprocessing import OneHotEncoder, StandardScaler` | Codifica categorías en columnas `0/1` ([[one-hot-encoding]]) y estandariza numéricas con Z-score ([[estandarizacion-z-score]]). |
| 11 | `from sklearn.neural_network import MLPClassifier` | Implementación de la red neuronal [[mlp|Perceptrón Multicapa]] para clasificación en scikit-learn. |
| 12 | `from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV` | Herramientas de partición y evaluación: división train/test, pliegues estratificados, evaluación cruzada y búsqueda de hiperparámetros. |
| 13 | `from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay` | Métricas de clasificación: exactitud, reporte de precisión/recall/F1 y visualizador de [[matriz-de-confusion]]. |
| 14 | `from sklearn.exceptions import ConvergenceWarning` | Importa específicamente la clase de advertencia que lanza `MLPClassifier` cuando alcanza `max_iter` sin haber terminado de converger. |
| 16 | `warnings.filterwarnings("ignore", category=ConvergenceWarning)` | Oculta solo `ConvergenceWarning` (por ejemplo cuando `GridSearchCV` entrena 120 redes y algunas no convergen en 500 épocas, evitando 100 líneas rojas en pantalla). Deja visibles todos los demás warnings importantes. |
| 17 | `os.makedirs("salidas", exist_ok=True)` | Crea la carpeta `salidas` si no existe (sin error si ya existe). |
| 19 | `COLOR_AZUL = "#2a78d6"` | Constante hexadecimal azul para las gráficas. |
| 20 | `COLOR_NARANJA = "#eb6834"` | Constante hexadecimal naranja para destacar la clase legendaria, entrenamiento o comparaciones. |
| 21 | `SEMILLA = 42` | Semilla aleatoria única usada en `train_test_split`, `StratifiedKFold` y `MLPClassifier` para que toda la práctica sea 100% reproducible. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `category=ConvergenceWarning` y ponemos `warnings.filterwarnings("ignore")` a secas?**
   - Silenciaríamos **absolutamente todas** las advertencias de Python/Pandas/Sklearn (incluso avisos de funciones obsoletas o divisiones por cero en F1). Filtrar solo `ConvergenceWarning` es mucho más limpio y seguro.
2. **¿Qué pasa si cambiamos `SEMILLA = 42` por `SEMILLA = 7` (o `None`)?**
   - Con `7`: todo sigue siendo reproducible, pero cambiaría ligeramente qué 13 legendarios caen en prueba y los pesos iniciales de la red, variando en unos puntos las métricas (de hecho por eso existe la validación cruzada, para no depender de una sola semilla).
   - Con `None`: cada ejecución daría números distintos.

---

## Celda de código #2 — Carga del dataset y primer vistazo (Celda 4 del notebook)

**¿Qué hace esta celda en cristiano?**
Carga `PokemonData.csv` en el DataFrame `df` eliminando el BOM invisible, imprime las dimensiones `(800, 12)` y muestra las primeras 5 filas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `df = pd.read_csv("PokemonData.csv", encoding="utf-8-sig")` | Lee el CSV en una tabla de Pandas; `utf-8-sig` remueve el BOM inicial para que la primera columna se llame `"Num"` limpiamente. |
| 2 | `print("Filas y columnas:", df.shape)` | Muestra `(800, 12)`: 800 Pokémon y 12 columnas. |
| 3 | `df.head()` | Muestra las primeras 5 filas como tabla visual en Jupyter. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `encoding="utf-8"` en vez de `encoding="utf-8-sig"`?**
   - La primera columna quedaría nombrada `"\ufeffNum"`. Aunque aquí en la Práctica 2 no seleccionamos `Num` dentro de `X`, seguiría contaminando el nombre en `df.info()` y `df.head()`, y fallaría cualquier código que referencie `df["Num"]`.

---

## Celda de código #3 — Resumen estructural con `df.info()` (Celda 5 del notebook)

**¿Qué hace esta celda en cristiano?**
Muestra el tipo de dato (`int64`, `object`, `bool`) y el conteo de valores no nulos de cada una de las 12 columnas, confirmando rápidamente que solo `Type2` tiene valores faltantes (414 de 800).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `df.info()` | Imprime en pantalla el esquema de `df`: nombres de columnas, conteo de no nulos, `dtype` y uso de memoria. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué muestra `df.info()` sobre `Generation` que debemos corregir conceptualmente?**
   - `df.info()` dice que `Generation` es `int64` (número entero), pero conceptualmente es una **variable categórica** (la Gen 6 no vale el doble que la Gen 3), por eso la meteremos en `columnas_categoricas` y no en `columnas_numericas`.

---

## Celda de código #4 — Estadísticas descriptivas con `df.describe()` (Celda 6 del notebook)

**¿Qué hace esta celda en cristiano?**
Muestra conteo, media, desviación estándar, mínimo, cuartiles y máximo de todas las columnas numéricas del dataset.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `df.describe()` | Devuelve una tabla resumen con estadísticas descriptivas básicas para cada columna numérica; evidencia que las estadísticas tienen escalas y dispersiones distintas (ej. HP 1–255, Attack 5–190) y justifica usar `StandardScaler`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si llamamos `df.describe(include="object")`?**
   - Mostraría el resumen solo de las columnas de texto (`Name`, `Type1`, `Type2`): cuántos no nulos, cuántos valores únicos (`Name`: 800, `Type1`: 18, `Type2`: 18), el valor más frecuente (`top`) y su frecuencia (`freq`).

---

## Celda de código #5 — Conteo y porcentaje de valores faltantes (Celda 8 del notebook)

**¿Qué hace esta celda en cristiano?**
Calcula cuántos nulos (`NaN`) hay en cada columna y qué porcentaje de los 800 Pokémon representan, mostrando en una tabla que únicamente `Type2` tiene 386 faltantes (48.25%).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `faltantes = df.isna().sum()` | Cuenta los `NaN` por columna (`axis=0` por defecto). |
| 2 | `porcentaje = faltantes / len(df) * 100` | Convierte el conteo en porcentaje sobre los 800 registros. |
| 4 | `tabla_faltantes = pd.DataFrame({"faltantes": faltantes, "porcentaje (%)": porcentaje.round(2)})` | Une ambas `Series` en un `DataFrame` de 2 columnas con porcentaje redondeado a 2 decimales. |
| 5 | `tabla_faltantes` | Muestra la tabla en la salida de la celda. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si no imputáramos esos 386 faltantes de `Type2` antes de pasarlos a la red?**
   - Si `SimpleImputer` no estuviera en el `Pipeline`, `OneHotEncoder` (en versiones recientes de sklearn) crearía una columna `Type2_nan` automáticamente, pero **en otras herramientas o transformadores un `NaN` hace fallar el entrenamiento** o no queda explícito el significado de `"None"`. Poner `SimpleImputer(strategy="constant", fill_value="None")` hace el tratamiento explícito, portable y documentado.

---

## Celda de código #6 — Detección de outliers con el método IQR (Celda 10 del notebook)

**¿Qué hace esta celda en cristiano?**
Define `columnas_numericas` (las 6 estadísticas base) y aplica la regla de Tukey ($[Q_1 - 1.5\cdot \text{IQR},\; Q_3 + 1.5\cdot \text{IQR}]$) a cada una para contar cuántos [[outliers]] existen y justificar por qué se conservan.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `columnas_numericas = ["HP", "Attack", "Defense", "SpAtk", "SpDef", "Speed"]` | Define la lista de las 6 características numéricas reales que se reutilizará en el `ColumnTransformer` y el resto del notebook. |
| 3 | `for columna in columnas_numericas:` | Recorre cada una de las 6 estadísticas. |
| 4 | `    q1 = df[columna].quantile(0.25)` | Primer cuartil (25% de los datos debajo). |
| 5 | `    q3 = df[columna].quantile(0.75)` | Tercer cuartil (75% de los datos debajo). |
| 6 | `    iqr = q3 - q1` | Rango intercuartílico ([[mediana-y-cuartiles]]). |
| 7 | `    limite_inferior = q1 - 1.5 * iqr` | Umbral inferior para considerar un dato atípico. |
| 8 | `    limite_superior = q3 + 1.5 * iqr` | Umbral superior para considerar un dato atípico. |
| 10 | `    cantidad_outliers = 0` | Reinicia a 0 el contador para esta columna. |
| 11 | `    for valor in df[columna]:` | Recorre los 800 valores de la columna actual. |
| 12 | `        if valor < limite_inferior or valor > limite_superior:` | Comprueba si el valor se sale por abajo **o** por arriba. |
| 13 | `            cantidad_outliers = cantidad_outliers + 1` | Incrementa el contador en 1. |
| 15 | `    print(columna, "\| límites:", limite_inferior, "a", limite_superior, "\| outliers:", cantidad_outliers)` | Muestra los límites y la cantidad de outliers de esa columna. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si elimináramos las filas con outliers antes de entrenar `MLPClassifier`?**
   - Empeoraría el modelo en la vida real: muchos de esos outliers son justamente **Pokémon legendarios** (que tienen estadísticas altísimas por diseño). Borrarlos recortaría aún más la clase minoritaria (65 ejemplos) y le impediría a la red aprender cómo se ve un legendario extremo.
2. **¿Qué pasa si cambiamos `or` por `and` en la línea 12?**
   - Ningún número puede ser menor que el límite inferior y mayor que el superior a la vez, así que imprimiría `0` outliers en todas las columnas (fallo silencioso).

---

## Celda de código #7 — Boxplot de las estadísticas base (Celda 11 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja el [[histograma-y-boxplot|boxplot]] de las 6 estadísticas juntas para visualizar sus medianas, cajas y los círculos correspondientes a los valores extremos reales.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `datos_boxplot = []` | Lista vacía para acumular las 6 columnas. |
| 2 | `for columna in columnas_numericas:` | Recorre cada nombre de estadística. |
| 3 | `    datos_boxplot.append(df[columna])` | Agrega la columna `df[columna]` a la lista. |
| 5 | `plt.figure(figsize=(10, 5))` | Crea el lienzo de 10×5 pulgadas. |
| 6 | `plt.boxplot(datos_boxplot, tick_labels=columnas_numericas)` | Dibuja las 6 cajas etiquetadas con sus nombres. |
| 7 | `plt.title("Boxplot de las estadísticas base")` | Coloca el título. |
| 8 | `plt.ylabel("Valor base")` | Etiqueta el eje vertical. |
| 9 | `plt.show()` | Renderiza el gráfico. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si pasamos `vert=False` a `plt.boxplot(...)`?**
   - Dibujaría las cajas en **horizontal** en vez de vertical (y habría que cambiar `plt.ylabel` por `plt.xlabel`). Solo cambia la orientación visual, los datos son idénticos.

---

## Celda de código #8 — Distribución de clases (`Legendary`) (Celda 13 del notebook)

**¿Qué hace esta celda en cristiano?**
Cuenta cuántos Pokémon son no legendarios (735 → 91.88%) y cuántos son legendarios (65 → 8.12%) y lo grafica en barras para justificar el uso de **estratificación** y la métrica **F1** en lugar de solo *accuracy*.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `conteo = df["Legendary"].value_counts()` | Cuenta cuántas filas tienen `False` (735) y cuántas `True` (65). |
| 2 | `total = len(df)` | Guarda el total de filas (`800`). |
| 4 | `print("No legendarios:", conteo[False], "->", round(conteo[False] / total * 100, 2), "%")` | Imprime cantidad y porcentaje de la clase mayoritaria (`0`). |
| 5 | `print("Legendarios   :", conteo[True], "->", round(conteo[True] / total * 100, 2), "%")` | Imprime cantidad y porcentaje de la clase minoritaria (`1`). |
| 7 | `plt.figure(figsize=(5, 4))` | Crea el lienzo de 5×4 pulgadas. |
| 8 | `plt.bar(["No legendario", "Legendario"], [conteo[False], conteo[True]], color=[COLOR_AZUL, COLOR_NARANJA])` | Dibuja las dos barras verticales, azul para no legendarios y naranja para legendarios. |
| 9 | `plt.title("Distribución de la clase Legendary")` | Coloca el título. |
| 10 | `plt.ylabel("Cantidad de Pokémon")` | Etiqueta el eje Y. |
| 11 | `plt.show()` | Muestra el gráfico. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué consecuencia directa tiene este 91.9% vs 8.1% sobre la evaluación del modelo?**
   - Que un clasificador inútil que prediga siempre `0` ("No legendario") logra **91.9% de accuracy** y **0.0 de F1**. Por eso, cualquier modelo base con 92.5% de accuracy apenas mejora 0.6 puntos sobre adivinar la clase mayoritaria: mirar solo accuracy engaña.

---

## Celda de código #9 — Separar características `X` y etiqueta `y` (Celda 15 del notebook)

**¿Qué hace esta celda en cristiano?**
Define qué 3 columnas son categóricas (`Type1`, `Type2`, `Generation`), construye la tabla de entradas `X` (solo 9 columnas: las 6 numéricas + las 3 categóricas, dejando fuera `Num`, `Name` y `Legendary`) y extrae el vector objetivo `y` convertido a `0` y `1`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `columnas_categoricas = ["Type1", "Type2", "Generation"]` | Define las 3 columnas que recibirán imputación + One-Hot dentro del `Pipeline`. |
| 3 | `X = df[columnas_numericas + columnas_categoricas]` | En Python, `lista1 + lista2` concatena las dos listas en una de 9 nombres. `df[...]` selecciona únicamente esas 9 columnas, dejando fuera `Num`, `Name` (identificadores) y `Legendary` (la respuesta). |
| 4 | `y = df["Legendary"].astype(int)` | Extrae la columna objetivo y convierte `False` → `0`, `True` → `1` (necesario para métricas como `f1` que esperan `0/1` claros). |
| 6 | `print("X:", X.shape, "\| y:", y.shape)` | Imprime `X: (800, 9) | y: (800,)`. |
| 7 | `print("Clases en y:", y.unique())` | Confirma que `y` contiene solo `[0, 1]`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si metiéramos `"Legendary"` por descuido dentro de `X`?**
   - **Fuga de información total (trampa involuntaria):** la red aprendería una regla trivial (`si columna Legendary == 1 → predice 1`), obteniendo **100% de accuracy y 1.0 de F1** en entrenamiento, validación y prueba, pero sería completamente inútil con Pokémon nuevos donde no conoces la respuesta.
2. **¿Qué pasa si metiéramos `"Num"` o `"Name"` dentro de `X`?**
   - `"Name"` tendría 800 categorías únicas: `OneHotEncoder` crearía 800 columnas extra donde cada Pokémon tiene su propio botón, facilitando la **memorización** sin generalizar jamás a Pokémon nuevos (`handle_unknown="ignore"` pondría todo ceros en test).
3. **¿Por qué aquí NO tuvimos que hacer `df["Generation"].astype(str)` como en la Práctica 1?**
   - Porque `SimpleImputer(strategy="constant", fill_value="None")` sobre el bloque `["Type1", "Type2", "Generation"]` (donde hay textos mezclados con enteros) devuelve un array de tipo `object`, y `OneHotEncoder` trata cada valor único (`1, 2, 3, 4, 5, 6`) como una categoría discreta sin problema.

---

## Celda de código #10 — Preprocesador automático (`Pipeline` + `ColumnTransformer`) (Celda 17 del notebook)

**¿Qué hace esta celda en cristiano?**
Construye la "aduana de preprocesamiento" sin tocar todavía los datos (¡aún no se llama a `fit`!). Crea un mini-pipeline para las columnas categóricas (`SimpleImputer` → `OneHotEncoder`) y lo combina con `StandardScaler` para las numéricas dentro de un [[column-transformer|`ColumnTransformer`]].

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `procesador_categorico = Pipeline([` | Inicia un sub-pipeline secuencial: lo que salga del paso 1 entra automáticamente al paso 2. |
| 2 | `    ("imputador", SimpleImputer(strategy="constant", fill_value="None")),` | Paso 1 (llamado `"imputador"`): rellena cualquier `NaN` en las columnas categóricas (es decir, `Type2`) con el texto `"None"`. |
| 3 | `    ("one_hot", OneHotEncoder(handle_unknown="ignore")),` | Paso 2 (llamado `"one_hot"`): convierte `Type1`, `Type2` y `Generation` en columnas binarias `0/1`. `handle_unknown="ignore"` es crucial: si en un pliegue de validación o en test apareciera una categoría nunca vista en train, pone todos ceros en vez de lanzar error. |
| 4 | `])` | Cierra el sub-pipeline categórico. |
| 6 | `preprocesador = ColumnTransformer([` | Crea el enrutador de columnas: recibe una lista de tuplas `(nombre_carril, transformador, lista_de_columnas)`. |
| 7 | `    ("numericas", StandardScaler(), columnas_numericas),` | Carril 1: envía las 6 estadísticas numéricas a `StandardScaler()` ([[estandarizacion-z-score]]). |
| 8 | `    ("categoricas", procesador_categorico, columnas_categoricas),` | Carril 2: envía las 3 columnas categóricas al sub-pipeline `procesador_categorico` (imputación + One-Hot). |
| 9 | `])` | Cierra el `ColumnTransformer`. Por defecto `remainder="drop"`, así que cualquier otra columna no listada se descartaría automáticamente. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `handle_unknown="ignore"` de `OneHotEncoder()`?**
   - Por defecto `handle_unknown="error"`. Si en algún pliegue de validación cruzada (especialmente con tipos muy raros como `Type1 = Flying`, que solo tiene 4 Pokémon en todo el dataset) todos los ejemplares de un tipo raro cayeran por azar en el pliegue de validación y ninguno en entrenamiento, `cross_val_score` o `GridSearchCV` **explotaría con `ValueError: Found unknown categories`**.
   - *Qué decir al profe:* "`handle_unknown='ignore'` protege contra categorías raras que puedan no aparecer en algún pliegue de entrenamiento durante la validación cruzada o en datos futuros."
2. **¿Qué pasa si invertimos el orden de los pasos dentro de `procesador_categorico` (ponemos `one_hot` antes que `imputador`)?**
   - `OneHotEncoder` ya habría convertido los `NaN` en columnas numéricas `0/1` (incluyendo una columna `Type2_nan`), así que `SimpleImputer` recibiría una matriz ya sin `NaN` y no haría absolutamente nada (incluso podría fallar por mezclar matriz dispersa con `fill_value="None"`). El orden **imputar → codificar** es obligatorio.
3. **¿Qué pasa si en `ColumnTransformer` añadimos `remainder="passthrough"` y pasamos `df` entero en vez de `X`?**
   - Dejaría pasar `Num`, `Name` y `Legendary` sin transformar hacia la red neuronal, rompiendo el entrenamiento (por el texto de `Name`) o causando fuga total (por `Legendary`). Con el valor por defecto `remainder="drop"`, solo pasa lo que declaramos explícitamente.

---

## Celda de código #11 — Pipeline completo: preprocesamiento + `MLPClassifier` (Celda 19 del notebook)

**¿Qué hace esta celda en cristiano?**
Une el `preprocesador` (Celda #10) con la red neuronal [[mlp|`MLPClassifier`]] en un solo objeto llamado `modelo`, con 2 capas ocultas de `(50, 25)` neuronas, activación `relu`, optimizador `adam`, tope de `500` épocas y semilla fija `42`. Al escribir `modelo` al final, Jupyter dibuja su diagrama interactivo.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `modelo = Pipeline([` | Crea el [[pipeline]] principal de extremo a extremo. |
| 2 | `    ("preprocesamiento", preprocesador),` | Paso 1 (llamado `"preprocesamiento"`): transforma el `DataFrame` de 9 columnas en una matriz limpia de 49 entradas numéricas. |
| 3 | `    ("red", MLPClassifier(hidden_layer_sizes=(50, 25), activation="relu", solver="adam",` | Paso 2 (llamado `"red"`): crea el MLP con 2 capas ocultas (50 neuronas → 25 neuronas), [[funciones-de-activacion|activación ReLU]] y [[optimizador-adam|optimizador Adam]] (continúa en la siguiente línea). |
| 4 | `                          max_iter=500, random_state=SEMILLA)),` | Permite hasta `500` épocas de entrenamiento (el defecto de sklearn es solo `200`) y fija `random_state=42` para que los pesos iniciales aleatorios y el barajado de mini-lotes sean reproducibles. |
| 5 | `])` | Cierra el `Pipeline`. |
| 6 | `modelo` | En Jupyter, mostrar un `Pipeline` al final de la celda despliega un diagrama visual clickable con cada etapa. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `activation="relu"` por `activation="identity"` (activación lineal)?**
   - Una red neuronal de varias capas con activación lineal colapsa matemáticamente a una **simple regresión logística lineal** (componer funciones lineales siempre da otra función lineal). Perdería toda la capacidad de aprender interacciones no lineales entre stats y tipos.
2. **¿Qué pasa si cambiamos `hidden_layer_sizes=(50, 25)` por `hidden_layer_sizes=(500, 500, 500)`?**
   - Tendría cientos de miles de pesos para solo 640 Pokémon de entrenamiento: tardaría muchísimo más, memorizaría todavía más fácil (peor [[sobreajuste]]) y no mejoraría la generalización.
3. **¿Qué pasa si cambiamos `max_iter=500` por `max_iter=10`?**
   - La red apenas daría 10 pasos de aprendizaje y se detendría muchísimo antes de converger: caería en **[[subajuste|subajuste (underfitting)]]** (mal rendimiento incluso en entrenamiento).
4. **¿Qué pasa si cambiamos `solver="adam"` por `solver="sgd"` (sin tocar nada más)?**
   - `sgd` (descenso del gradiente estocástico clásico) no adapta la tasa de aprendizaje por parámetro como [[optimizador-adam|Adam]], así que converge mucho más lento y es mucho más sensible al escalado y a `learning_rate_init`. (Por el contrario, `solver="lbfgs"` suele funcionar muy bien en datasets pequeños como 640 filas, aunque no produce `loss_curve_`).

---

## Celda de código #12 — División estratificada 80% entrenamiento / 20% prueba (Celda 21 del notebook)

**¿Qué hace esta celda en cristiano?**
Parte las 800 filas crudas (`X`, `y`) en 640 filas para entrenar y validar (`X_train`, `y_train`) y 160 filas reservadas bajo llave para el examen final (`X_test`, `y_test`), conservando el 8.12% de legendarios en ambos conjuntos.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `X_train, X_test, y_train, y_test = train_test_split(` | Divide `X` e `y` en 4 subconjuntos alineados ([[train-test-split]]). |
| 2 | `    X, y, test_size=0.2, stratify=y, random_state=SEMILLA` | `test_size=0.2` deja 20% (160 filas) para test y 80% (640) para train; `stratify=y` obliga a mantener la misma proporción de legendarios (52 en train, 13 en test); `random_state=SEMILLA` (42) fija el reparto. |
| 3 | `)` | Cierra la llamada. |
| 5 | `print("Entrenamiento:", X_train.shape, "\| % legendarios:", round(y_train.mean() * 100, 2))` | Muestra `(640, 9) | % legendarios: 8.12`. |
| 6 | `print("Prueba       :", X_test.shape, "\| % legendarios:", round(y_test.mean() * 100, 2))` | Muestra `(160, 9) | % legendarios: 8.12`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `test_size=0.5`?**
   - Dejarías solo 400 Pokémon (≈32 legendarios) para entrenar la red neuronal y 400 para evaluar. Con tan pocos ejemplos positivos en entrenamiento, la red aprendería peor los patrones de los legendarios.
2. **¿Qué pasa si ponemos `test_size=0.05` (5% = 40 filas)?**
   - Solo caerían **3 legendarios** en todo el conjunto de prueba: fallar 1 solo legendario desplomaría el recall en 33 puntos porcentuales, haciendo la evaluación totalmente ruidosa. `80/20` es el equilibrio estándar.
3. **¿Qué pasa si quitamos `stratify=y`?**
   - La proporción de legendarios en prueba podría variar al azar (ej. 5% o 12%) respecto al entrenamiento, sesgando el entrenamiento y la prueba.

---

## Celda de código #13 — Entrenar el `Pipeline` base y evaluar con reporte de clasificación (Celda 23 del notebook)

**¿Qué hace esta celda en cristiano?**
Entrena el pipeline completo (`preprocesamiento` + `red`) en una sola línea sobre `X_train`, genera predicciones en entrenamiento y prueba, imprime cuántas épocas tardó la red, compara la exactitud de entrenamiento (100% → señal de [[sobreajuste]]) vs prueba (92.5%) y muestra el reporte detallado de precisión, recall y F1.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `modelo.fit(X_train, y_train)` | **Magia del Pipeline:** primero hace `fit_transform` del `preprocesador` SOLO sobre `X_train`, y con esa matriz de `640 × 49` entrena (`fit`) la red `MLPClassifier` contra `y_train`. |
| 3 | `prediccion_train = modelo.predict(X_train)` | Aplica `transform` (sin re-ajustar) a `X_train` y predice `0/1` sobre los mismos datos de entrenamiento (sirve para diagnosticar sobreajuste). |
| 4 | `prediccion_test = modelo.predict(X_test)` | Aplica `transform` a `X_test` (usando media, desviación y categorías de `X_train` → cero fuga) y predice `0/1` sobre los 160 Pokémon de prueba. |
| 6 | `print("Iteraciones de la red:", modelo.named_steps["red"].n_iter_)` | Accede al paso `"red"` dentro del `Pipeline` mediante el diccionario `.named_steps["red"]` y lee `.n_iter_` (cuántas épocas ejecutó antes de converger o llegar a `max_iter`). |
| 7 | `print("Accuracy entrenamiento:", round(accuracy_score(y_train, prediccion_train), 4))` | Calcula el porcentaje de aciertos en entrenamiento (`1.0` = 100%, memorizó por completo las 640 filas). |
| 8 | `print("Accuracy prueba       :", round(accuracy_score(y_test, prediccion_test), 4))` | Calcula el porcentaje de aciertos en prueba (`0.925` = 92.5%). |
| 9 | `print()` | Imprime una línea en blanco para separar visualmente el reporte siguiente. |
| 10 | `print(classification_report(y_test, prediccion_test, target_names=["No legendario", "Legendario"]))` | Imprime la tabla completa de [[metricas-de-clasificacion|precisión, recall, F1-score y soporte]] por cada clase en prueba, sustituyendo `0` y `1` por nombres legibles con `target_names`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si llamamos `modelo.predict(X_test)` ANTES de `modelo.fit(X_train, y_train)`?**
   - Lanza **`NotFittedError`**: ni el escalador, ni el One-Hot, ni la red han aprendido nada todavía.
2. **¿Qué pasa si en la línea 6 escribimos `modelo.n_iter_` en vez de `modelo.named_steps["red"].n_iter_`?**
   - Lanza **`AttributeError: 'Pipeline' object has no attribute 'n_iter_'`**, porque `n_iter_` pertenece al `MLPClassifier`, no al `Pipeline` contenedor. Hay que bajar un nivel con `.named_steps["red"]` (o `modelo[-1]`).
3. **¿Qué pasa si invertimos el orden de argumentos en `classification_report(prediccion_test, y_test)` (ponemos predicho primero y real después)?**
   - **Fallo silencioso gravísimo:** no da error, pero **intercambia precisión por recall** (lo que antes era falso positivo ahora se cuenta como falso negativo) y el `support` mostraría cuántos predijo la red en vez de cuántos legendarios reales hay. En scikit-learn siempre va primero `y_true` (real) y segundo `y_pred` (predicho).

---

## Celda de código #14 — Matriz de confusión del modelo base (Celda 24 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja la [[matriz-de-confusion|matriz de confusión]] 2×2 sobre el conjunto de prueba para ver exactamente los 4 conteos: verdaderos negativos (142), falsos positivos (5 normales marcados como legendarios), falsos negativos (7 legendarios que se escaparon) y verdaderos positivos (6 legendarios atrapados).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `ConfusionMatrixDisplay.from_predictions(` | Método rápido de scikit-learn que calcula la matriz de confusión y la dibuja directamente a partir de `y_true` e `y_pred`. |
| 2 | `    y_test, prediccion_test, display_labels=["No legendario", "Legendario"], cmap="Blues"` | `y_test` va en el eje vertical (etiqueta real), `prediccion_test` en el horizontal (etiqueta predicha); `display_labels` nombra los ejes; `cmap="Blues"` usa escala de azules. |
| 3 | `)` | Cierra la llamada. |
| 4 | `plt.title("Matriz de confusión — modelo base (prueba)")` | Pone el título al gráfico generado. |
| 5 | `plt.show()` | Muestra la figura. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si añadimos `normalize="true"` dentro de `from_predictions(...)`?**
   - En vez de conteos enteros (ej. `6` y `7`), mostraría proporciones por fila (la diagonal mostraría el **recall** de cada clase: `0.46` en legendarios). Es útil, pero con solo 13 legendarios ver los números absolutos (`6` atrapados vs `7` perdidos) es mucho más informativo.

---

## Celda de código #15 — Inspeccionar qué matriz recibe la red neuronal (Celda 26 del notebook)

**¿Qué hace esta celda en cristiano?**
Abre la "caja negra" del `Pipeline` ya entrenado para comprobar que el `preprocesamiento` convirtió las 9 columnas originales de `X_train` en exactamente **49 columnas numéricas** (6 escaladas + 43 One-Hot), igual que en la Práctica 1, e imprime los primeros 10 nombres generados.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `preprocesador_ajustado = modelo.named_steps["preprocesamiento"]` | Extrae el objeto `ColumnTransformer` ya ajustado de dentro del `Pipeline` `modelo`. |
| 2 | `matriz_procesada = preprocesador_ajustado.transform(X_train)` | Pasa `X_train` (640 × 9) por el preprocesador para ver la matriz final que entra a la primera capa de la red neuronal. |
| 3 | `nombres_columnas = preprocesador_ajustado.get_feature_names_out()` | Recupera los 49 nombres de columna con prefijo de carril (ej. `'numericas__HP'`, `'categoricas__Type1_Bug'`). |
| 5 | `print("Dimensiones de entrada a la red:", matriz_procesada.shape)` | Confirma `(640, 49)` → la red tiene 49 neuronas en la capa de entrada. |
| 6 | `print("Primeras columnas:", list(nombres_columnas[:10]))` | Imprime las primeras 10 columnas usando *slicing* `[:10]` (las 6 numéricas + las 4 primeras de `Type1`). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué aquí llamamos a `.transform(X_train)` y NO a `.fit_transform(X_train)`?**
   - Porque `preprocesador_ajustado` **ya fue ajustado** dentro de `modelo.fit(X_train, y_train)`. Solo queremos inspeccionar su salida sin re-entrenar nada.
2. **¿Por qué `matriz_procesada.shape` tiene 49 columnas y no 50 como en la Práctica 1?**
   - Porque en la Práctica 1 guardamos en el CSV las 49 características **+ 1 columna de etiqueta `Legendary`** (50 total). Aquí `X_train` contiene solo las características (`6 + 43 = 49`), y `y_train` va aparte.

---

## Celda de código #16 — Validación cruzada estratificada de 5 pliegues (Celda 28 del notebook)

**¿Qué hace esta celda en cristiano?**
Configura una [[validacion-cruzada|validación cruzada estratificada]] de 5 pliegues (`StratifiedKFold`) sobre los 640 datos de entrenamiento y evalúa el `Pipeline` completo midiendo tanto `accuracy` como `f1` en cada pliegue, para obtener media y desviación estándar sin tocar jamás `X_test`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)` | Crea el divisor en 5 pliegues (`n_splits=5`) estratificados (mismo ~8.1% de legendarios en cada pliegue). `shuffle=True` baraja las filas antes de repartirlas (evitando que queden agrupadas por generación/orden de Pokédex) y `random_state=42` hace reproducible el reparto. |
| 3 | `accuracy_pliegues = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="accuracy")` | Clona el `Pipeline` `modelo` 5 veces, entrena cada copia en 4 pliegues (re-ajustando `StandardScaler` y `OneHotEncoder` desde cero en esos 4 pliegues → cero fuga) y calcula `accuracy` en el pliegue restante. Devuelve un array NumPy de 5 puntajes. |
| 4 | `f1_pliegues = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="f1")` | Repite exactamente la misma evaluación de 5 pliegues, pero midiendo el **F1 de la clase positiva (`1` = legendario)**, que es la métrica que realmente nos importa con desbalance. |
| 6 | `print("Accuracy por pliegue:", accuracy_pliegues.round(3))` | Muestra los 5 valores individuales de accuracy redondeados a 3 decimales. |
| 7 | `print("Accuracy media:", round(accuracy_pliegues.mean(), 3), "\| desviación:", round(accuracy_pliegues.std(), 3))` | Imprime la media y desviación estándar de accuracy (≈ `0.955 ± 0.008`). |
| 8 | `print("F1 por pliegue      :", f1_pliegues.round(3))` | Muestra los 5 valores individuales de F1 (varían mucho más: de ~0.59 a ~0.75). |
| 9 | `print("F1 media      :", round(f1_pliegues.mean(), 3), "\| desviación:", round(f1_pliegues.std(), 3))` | Imprime la media y desviación de F1 (≈ `0.699 ± 0.057`), revelando la alta variabilidad por haber solo ~10 legendarios por pliegue. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si pasamos `X` e `y` (los 800 datos completos) en vez de `X_train` e `y_train` a `cross_val_score`?**
   - Estaríamos **contaminando el examen final (`X_test`)**: usarías los datos de prueba durante la etapa de evaluación/selección del modelo, rompiendo la separación estricta entre validación y prueba final.
2. **¿Qué pasa si cambiamos `StratifiedKFold` por `KFold` normal (sin estratificación)?**
   - Con solo 52 legendarios en `X_train`, un `KFold` normal podría dejar un pliegue con apenas 4 legendarios y otro con 16, disparando artificialmente la varianza del F1 entre pliegues.
3. **¿Qué pasa si cambiamos `shuffle=True` por `shuffle=False` (con `random_state=SEMILLA`)?**
   - Primero, scikit-learn lanzaría **`ValueError: Setting a random_state has no effect since shuffle is False`**. Segundo, si además quitaras `random_state`, los pliegues se cortarían en bloques contiguos; si `X_train` estuviera ordenado por generación, cada pliegue vería generaciones distintas.
4. **¿Qué pasa si en `cross_val_score` pasamos el `MLPClassifier` solo sobre datos ya preprocesados afuera, en vez de pasar el `Pipeline` entero?**
   - **Fuga de información en validación cruzada:** el `StandardScaler` habría calculado media y desviación viendo también el pliegue de validación de cada ronda, inflando optimistamente los puntajes. Al pasar el `Pipeline`, `cross_val_score` ajusta el preprocesador **dentro** de cada pliegue.

---

## Celda de código #17 — Gráfico de barras pareadas: Accuracy vs F1 por pliegue (Celda 29 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja dos barras juntas (azul = Accuracy, naranja = F1) para cada uno de los 5 pliegues, más dos líneas horizontales punteadas con sus promedios, haciendo obvio visualmente que Accuracy es altísimo y plano (~0.955) mientras F1 es más bajo y oscila bastante (~0.70).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `nombres_pliegues = ["Pliegue 1", "Pliegue 2", "Pliegue 3", "Pliegue 4", "Pliegue 5"]` | Etiquetas de texto para el eje X. |
| 2 | `posiciones = range(5)` | Secuencia de posiciones centrales `[0, 1, 2, 3, 4]` donde irá cada pareja de barras. |
| 4 | `posiciones_accuracy = []` | Lista vacía para la coordenada X de cada barra azul. |
| 5 | `posiciones_f1 = []` | Lista vacía para la coordenada X de cada barra naranja. |
| 6 | `for posicion in posiciones:` | Recorre `0, 1, 2, 3, 4`. |
| 7 | `    posiciones_accuracy.append(posicion - 0.2)` | Desplaza la barra de Accuracy `0.2` a la izquierda del centro (con ancho `0.4`, ocupa de `-0.4` a `0.0`). |
| 8 | `    posiciones_f1.append(posicion + 0.2)` | Desplaza la barra de F1 `0.2` a la derecha del centro (con ancho `0.4`, ocupa de `0.0` a `+0.4`, quedando pegada justo al lado de la azul). |
| 10 | `plt.figure(figsize=(9, 5))` | Crea el lienzo de 9×5 pulgadas. |
| 11 | `plt.bar(posiciones_accuracy, accuracy_pliegues, width=0.4, color=COLOR_AZUL, label="Accuracy")` | Dibuja las 5 barras azules de Accuracy con ancho `0.4` y etiqueta para la leyenda. |
| 12 | `plt.bar(posiciones_f1, f1_pliegues, width=0.4, color=COLOR_NARANJA, label="F1 (legendario)")` | Dibuja las 5 barras naranjas de F1 al lado derecho de cada barra azul. |
| 13 | `plt.axhline(accuracy_pliegues.mean(), color=COLOR_AZUL, linestyle="--")` | Traza una línea horizontal punteada (`--`) azul a la altura del Accuracy medio. |
| 14 | `plt.axhline(f1_pliegues.mean(), color=COLOR_NARANJA, linestyle="--")` | Traza una línea horizontal punteada naranja a la altura del F1 medio. |
| 15 | `plt.xticks(posiciones, nombres_pliegues)` | Coloca las etiquetas `"Pliegue 1"`..`"Pliegue 5"` exactamente en el punto medio (`0..4`) entre cada pareja de barras. |
| 16 | `plt.ylim(0, 1)` | Fija el eje vertical de `0` a `1` (rango completo de ambas métricas, para no exagerar diferencias visuales). |
| 17 | `plt.title("Validación cruzada del modelo base (líneas = media)")` | Pone el título. |
| 18 | `plt.ylabel("Puntaje")` | Etiqueta el eje Y. |
| 19 | `plt.legend(loc="lower right")` | Muestra la leyenda en la esquina inferior derecha (donde no tapa las barras altas). |
| 20 | `plt.show()` | Renderiza el gráfico. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en las líneas 11 y 12 usamos `posiciones` directamente en vez de `posiciones_accuracy` y `posiciones_f1`?**
   - Las barras naranjas de F1 se dibujarían **exactamente encima** de las barras azules de Accuracy, tapándolas parcialmente en vez de mostrarse lado a lado.
2. **¿Qué pasa si cambiamos `width=0.4` por `width=0.8` manteniendo el desplazamiento `±0.2`?**
   - Las barras se solaparían entre sí porque cada barra mediría `0.8` de ancho y sus centros solo están separados por `0.4`. La regla geométrica limpia es `desplazamiento = width / 2`.

---

## Celda de código #18 — Estudio de ablación: impacto del escalado y las categóricas (Celda 31 del notebook)

**¿Qué hace esta celda en cristiano?**
Demuestra experimentalmente **cuánto aporta cada pieza del preprocesamiento**. Crea una función `armar_pipeline(escalar, usar_categoricas)` y compara con la misma validación cruzada de 5 pliegues tres variantes: (1) **Completo** (escalado + categóricas → F1 ≈ 0.70), (2) **Sin escalar** (numéricas crudas con `"passthrough"` → F1 se desploma a ≈ 0.44), y (3) **Sin categóricas** (solo las 6 stats → F1 baja a ≈ 0.63).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def armar_pipeline(escalar, usar_categoricas):` | Define una fábrica de pipelines parametrizada por dos booleanos (`True`/`False`): si escalar las numéricas y si incluir las categóricas. |
| 2 | `    transformaciones = []` | Lista vacía que guardará los carriles del `ColumnTransformer`. |
| 3 | `    if escalar:` | Si pedimos escalar las 6 estadísticas... |
| 4 | `        transformaciones.append(("numericas", StandardScaler(), columnas_numericas))` | ...añade el carril numérico con `StandardScaler()`. |
| 5 | `    else:` | Si NO queremos escalar... |
| 6 | `        transformaciones.append(("numericas", "passthrough", columnas_numericas))` | ...usa la palabra reservada `"passthrough"` de scikit-learn, que deja pasar las 6 columnas numéricas **tal cual (sin escalar, en rango 1–255)**. |
| 7 | `    if usar_categoricas:` | Si queremos incluir `Type1`, `Type2`, `Generation`... |
| 8 | `        transformaciones.append(("categoricas", procesador_categorico, columnas_categoricas))` | ...añade el carril categórico (imputación + One-Hot). Si es `False`, simplemente no se agrega y esas 3 columnas se descartan (`remainder="drop"`). |
| 10 | `    return Pipeline([` | Devuelve el `Pipeline` armado con la combinación elegida y la misma red neuronal base. |
| 11 | `        ("preprocesamiento", ColumnTransformer(transformaciones)),` | Paso 1: el `ColumnTransformer` con las transformaciones elegidas. |
| 12 | `        ("red", MLPClassifier(hidden_layer_sizes=(50, 25), activation="relu", solver="adam",` | Paso 2: exactamente el mismo `MLPClassifier` para que la comparación sea justa (*ceteris paribus*). |
| 13 | `                              max_iter=500, random_state=SEMILLA)),` | Mismos hiperparámetros y misma semilla `42` para que cualquier diferencia en F1 se deba **únicamente** al preprocesamiento. |
| 14 | `    ])` | Cierra y retorna el `Pipeline`. |
| 17 | `variantes = {` | Diccionario con los 3 experimentos a comparar. |
| 18 | `    "Completo": armar_pipeline(True, True),` | Escalado SÍ + Categóricas SÍ (nuestro pipeline original). |
| 19 | `    "Sin escalar": armar_pipeline(False, True),` | Escalado NO (`"passthrough"`) + Categóricas SÍ. |
| 20 | `    "Sin categóricas": armar_pipeline(True, False),` | Escalado SÍ + Categóricas NO (solo las 6 stats). |
| 21 | `}` | Cierra el diccionario `variantes`. |
| 23 | `resultados_variantes = {}` | Diccionario vacío para guardar los 5 puntajes F1 de cada variante (se graficarán en la Celda #19). |
| 24 | `for nombre in variantes:` | Recorre `"Completo"`, `"Sin escalar"`, `"Sin categóricas"`. |
| 25 | `    puntajes = cross_val_score(variantes[nombre], X_train, y_train, cv=validacion, scoring="f1")` | Evalúa cada variante con **exactamente los mismos 5 pliegues** (`cv=validacion`) usando F1. |
| 26 | `    resultados_variantes[nombre] = puntajes` | Guarda el array de 5 puntajes en el diccionario de resultados. |
| 27 | `    print(nombre, "-> F1 medio:", round(puntajes.mean(), 3), "\| desviación:", round(puntajes.std(), 3))` | Muestra media ± desviación de cada variante (demuestra que quitar el escalado hunde el F1 de 0.70 a 0.44). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en la línea 6 ponemos `"drop"` en vez de `"passthrough"`?**
   - En vez de dejar pasar las estadísticas sin escalar, **borraría las 6 estadísticas numéricas** y la red solo vería tipos y generación (sería el experimento "Sin numéricas", no "Sin escalar").
2. **¿Por qué cae tanto el F1 en `"Sin escalar"` (de 0.70 a 0.44) aunque matemáticamente una red podría "re-escalar" sus pesos internos?**
   - Porque el [[descenso-del-gradiente]] (incluso con Adam) se vuelve muy inestable cuando unas entradas miden `100–255` y otras miden `0–1`: la superficie de la [[funcion-de-perdida|función de pérdida]] queda estirada como un cañón estrecho, los gradientes oscilan en zigzag y la red se estanca antes de aprender bien.
3. **¿Por qué aquí fijamos `cv=validacion` y `random_state=SEMILLA` en las tres variantes?**
   - Para que sea un **experimento controlado**: todas las variantes ven exactamente las mismas particiones y los mismos pesos iniciales, así que la diferencia en F1 se atribuye al 100% al preprocesamiento.

---

## Celda de código #19 — Boxplot comparativo de las 3 variantes de preprocesamiento (Celda 32 del notebook)

**¿Qué hace esta celda en cristiano?**
Toma los 5 puntajes F1 de cada una de las tres variantes guardadas en `resultados_variantes` y dibuja un [[histograma-y-boxplot|boxplot]] comparativo que muestra visualmente no solo que `"Completo"` tiene mayor mediana, sino también que `"Sin escalar"` es caótico (caja gigante con enorme dispersión).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `datos_variantes = []` | Lista vacía para juntar los 3 arrays de 5 puntajes F1. |
| 2 | `for nombre in resultados_variantes:` | Recorre las 3 claves en orden (`"Completo"`, `"Sin escalar"`, `"Sin categóricas"`). |
| 3 | `    datos_variantes.append(resultados_variantes[nombre])` | Agrega el array de 5 F1 de esa variante a la lista. |
| 5 | `plt.figure(figsize=(8, 5))` | Crea el lienzo de 8×5 pulgadas. |
| 6 | `plt.boxplot(datos_variantes, tick_labels=list(resultados_variantes.keys()))` | Dibuja las 3 cajas con sus nombres en el eje X (`list(...)` convierte la vista de claves del diccionario en lista). |
| 7 | `plt.title("F1 de legendarios en validación cruzada según el preprocesamiento")` | Coloca el título. |
| 8 | `plt.ylabel("F1 (5 pliegues)")` | Etiqueta el eje Y. |
| 9 | `plt.ylim(0, 1)` | Fija la escala vertical completa de 0 a 1. |
| 10 | `plt.show()` | Muestra el gráfico. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué muestra este boxplot que una simple gráfica de barras de medias ocultaría?**
   - La **estabilidad (varianza)**: `"Sin escalar"` no solo tiene un F1 promedio mucho peor (0.44), sino una caja anchísima (desviación 0.16), mostrando que el entrenamiento sin escalar es impredecible de un pliegue a otro.

---

## Celda de código #20 — Curvas de pérdida (`loss_curve_`): con escalado vs sin escalar (Celda 33 del notebook)

**¿Qué hace esta celda en cristiano?**
Entrena el pipeline `"Sin escalar"` sobre `X_train` y grafica su [[curvas-de-aprendizaje|curva de pérdida]] (`loss_curve_`) en escala logarítmica junto a la del modelo base con `StandardScaler`, para ver **por dentro** cómo desciende la [[funcion-de-perdida|pérdida (log-loss)]] época por época (suave y continua con escalado vs ruidosa y estancada sin escalar).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `modelo_sin_escalar = armar_pipeline(False, True)` | Construye una instancia nueva del pipeline sin `StandardScaler`. |
| 2 | `modelo_sin_escalar.fit(X_train, y_train)` | Lo entrena sobre `X_train` para generar sus atributos `.loss_curve_` y `.n_iter_`. |
| 4 | `plt.figure(figsize=(8, 5))` | Crea el lienzo de 8×5 pulgadas. |
| 5 | `plt.plot(modelo.named_steps["red"].loss_curve_, color=COLOR_AZUL, label="Con StandardScaler")` | Grafica la lista `loss_curve_` (un valor de pérdida por cada [[epocas-y-lotes|época]]) de la red del `modelo` base ya entrenado en la Celda #13. |
| 6 | `plt.plot(modelo_sin_escalar.named_steps["red"].loss_curve_, color=COLOR_NARANJA, label="Sin escalar")` | Grafica la curva de pérdida de la red sin escalar en naranja sobre el mismo eje. |
| 7 | `plt.yscale("log")` | Cambia el eje Y a **escala logarítmica** (`10⁰, 10⁻¹, 10⁻²...`), lo que permite ver con claridad tanto el arranque alto (~1.8) como las diferencias finas cerca de `0.001` donde una escala lineal aplastaría toda la parte baja. |
| 8 | `plt.title("Curva de pérdida durante el entrenamiento")` | Coloca el título. |
| 9 | `plt.xlabel("Época")` | Etiqueta el eje horizontal (número de pasada completa por `X_train`). |
| 10 | `plt.ylabel("Pérdida (log-loss, escala log)")` | Etiqueta el eje vertical indicando que `MLPClassifier` minimiza entropía cruzada (*log-loss*). |
| 11 | `plt.legend()` | Muestra la leyenda para distinguir azul vs naranja. |
| 12 | `plt.show()` | Muestra la gráfica. |
| 14 | `print("Épocas con escalado:", modelo.named_steps["red"].n_iter_)` | Imprime cuántas épocas entrenó la red con `StandardScaler`. |
| 15 | `print("Épocas sin escalar :", modelo_sin_escalar.named_steps["red"].n_iter_)` | Imprime cuántas épocas entrenó la red sin escalar (se frena antes, ~132 épocas, porque deja de mejorar por más de `n_iter_no_change=10` épocas seguidas y se estanca en una pérdida alta). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `plt.yscale("log")`?**
   - En escala lineal, como la curva naranja arranca cerca de `1.8`, toda la zona entre `0.001` y `0.1` quedaría aplastada pegada al piso y no se apreciaría lo bien que sigue bajando la curva azul con `StandardScaler` frente al estancamiento naranja en ~`0.1`.
2. **¿Por qué la red `"Sin escalar"` se detuvo en ~132 épocas si `max_iter=500`? ¿Significa que "convergió más rápido y es mejor"?**
   - **¡Pregunta trampa clásica!** NO significa que sea mejor: `MLPClassifier` detiene el entrenamiento cuando la pérdida no mejora al menos `tol=1e-4` durante `n_iter_no_change=10` épocas seguidas. Sin escalar se **estancó prematuramente** en una pérdida ~100 veces peor (~0.1 vs ~0.001), dando un F1 pésimo (0.44).
3. **¿Qué pasa si hubiéramos usado `solver="lbfgs"` en `MLPClassifier` e intentáramos leer `.loss_curve_`?**
   - Lanza **`AttributeError: 'MLPClassifier' object has no attribute 'loss_curve_'`** porque en scikit-learn solo los optimizadores iterativos estocásticos (`adam` y `sgd`) guardan `loss_curve_`.

---

## Celda de código #21 — Búsqueda de hiperparámetros con `GridSearchCV` (Celda 35 del notebook)

**¿Qué hace esta celda en cristiano?**
Define una rejilla de 24 combinaciones de hiperparámetros para el `MLPClassifier` (4 arquitecturas × 2 tasas de aprendizaje × 3 niveles de [[regularizacion-l2|regularización L2]] `alpha`), ejecuta [[grid-search|`GridSearchCV`]] con los 5 pliegues estratificados (**$24 \times 5 = 120$ redes entrenadas**), elige la combinación ganadora según el **F1 medio** y la re-entrena automáticamente sobre todo `X_train`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `parametros = {` | Inicia el diccionario de la rejilla de hiperparámetros a explorar. |
| 2 | `    "red__hidden_layer_sizes": [(10,), (25,), (50, 25), (100, 50)],` | El prefijo `red__` (con **doble guion bajo**) apunta al paso `"red"` dentro del `Pipeline` y modifica `hidden_layer_sizes`. Prueba 4 tamaños: desde 1 capa chica `(10,)` hasta 2 capas grandes `(100, 50)`. **Ojo con la coma en `(10,)` y `(25,)`:** en Python `(10)` es solo el entero `10`, mientras `(10,)` es una tupla de 1 capa oculta. |
| 3 | `    "red__learning_rate_init": [0.001, 0.01],` | Prueba 2 tasas de aprendizaje iniciales para Adam: `0.001` (paso fino, valor por defecto) y `0.01` (paso 10× más agresivo). |
| 4 | `    "red__alpha": [0.0001, 0.01, 1.0],` | Prueba 3 fuerzas de [[regularizacion-l2|regularización L2]]: casi nula (`0.0001`, defecto), moderada (`0.01`) y fuerte (`1.0`). |
| 5 | `}` | Cierra el diccionario (total $4 \times 2 \times 3 = 24$ combinaciones). |
| 7 | `busqueda = GridSearchCV(modelo, parametros, cv=validacion, scoring="f1", return_train_score=True)` | Crea el buscador: usa `modelo` (el `Pipeline` entero → cero fuga), la rejilla `parametros`, los 5 pliegues `cv=validacion`, optimiza `scoring="f1"`, y activa `return_train_score=True` para guardar también el F1 de entrenamiento de cada combinación (indispensable para ver [[sobreajuste]] en la Celda #23). |
| 8 | `busqueda.fit(X_train, y_train)` | Ejecuta las $24 \times 5 = 120$ corridas de validación cruzada y, al terminar (por defecto `refit=True`), vuelve a entrenar la combinación ganadora sobre los 640 datos de `X_train` guardándola en `busqueda.best_estimator_`. |
| 10 | `print("Mejores hiperparámetros:", busqueda.best_params_)` | Muestra el diccionario ganador: `(25,)`, `lr=0.001`, `alpha=0.01`. |
| 11 | `print("Mejor F1 medio en validación:", round(busqueda.best_score_, 3))` | Muestra el F1 medio en validación cruzada del ganador (`0.760`, superando al base `0.699`). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si escribimos `"hidden_layer_sizes"` en vez de `"red__hidden_layer_sizes"` (sin el prefijo `red__`)?**
   - **Error inmediato (`ValueError: Invalid parameter 'hidden_layer_sizes' for estimator Pipeline`):** porque `GridSearchCV` recibe un `Pipeline`, no el `MLPClassifier` suelto. El doble guion bajo `nombre_paso__nombre_parametro` le dice a scikit-learn a qué paso interno inyectar el parámetro.
   - *Qué decir al profe:* "La sintaxis `paso__parametro` con doble guion bajo es la forma oficial de scikit-learn para configurar hiperparámetros de estimadores anidados dentro de un `Pipeline`."
2. **¿Qué pasa si quitamos `return_train_score=True` (su defecto es `False`)?**
   - `GridSearchCV` funcionaría igual y un poquito más rápido, **pero** en la Celda #22 lanzaría **`KeyError: "['mean_train_score'] not in index"`** y no podríamos comparar entrenamiento vs validación para diagnosticar sobreajuste/subajuste.
3. **¿Qué pasa si cambiamos `scoring="f1"` por `scoring="accuracy"`?**
   - Con un 91.9% de no legendarios, `GridSearchCV` podría premiar modelos demasiado conservadores (por ejemplo con `alpha=1.0` fuerte) que aciertan casi todos los no legendarios pero dejan escapar muchos legendarios, bajando el F1.
4. **¿Qué pasa si ponemos `refit=False` dentro de `GridSearchCV(...)`?**
   - Buscaría los mejores hiperparámetros en CV, pero **NO entrenaría el modelo final** sobre `X_train`: en la Celda #24 (`busqueda.best_estimator_`) saltaría **`AttributeError: 'GridSearchCV' object has no attribute 'best_estimator_'`**.
5. **¿Qué pasa si quitamos `alpha=0.01` y solo dejamos `alpha=1.0` (regularización muy fuerte) con `(10,)` neuronas?**
   - La red perdería demasiada capacidad y caería hacia **[[subajuste|subajuste]]**: bajaría tanto el F1 de entrenamiento (a ~0.87) como el de validación.

---

## Celda de código #22 — Construir, ordenar y guardar la tabla de resultados de `GridSearchCV` (Celda 36 del notebook)

**¿Qué hace esta celda en cristiano?**
Convierte el diccionario gigante `busqueda.cv_results_` en un `DataFrame` limpio con una columna legible `combinacion` (ej. `"(25,) | lr=0.001 | alpha=0.01"`), selecciona solo las 5 columnas clave (combinación, F1 train, F1 validación, desviación en validación y ranking), ordena del #1 al #24 y guarda la tabla en `salidas/resultados_gridsearch.csv`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `resultados = pd.DataFrame(busqueda.cv_results_)` | Convierte el diccionario `cv_results_` (24 filas, una por combinación, con tiempos, puntajes de cada pliegue, medias, desviaciones y rankings) en una tabla de Pandas. |
| 3 | `etiquetas = []` | Lista vacía para armar los nombres legibles de cada combinación. |
| 4 | `for parametros_fila in resultados["params"]:` | Recorre la columna `"params"`, donde cada celda es el diccionario de hiperparámetros de esa fila. |
| 5 | `    texto = (str(parametros_fila["red__hidden_layer_sizes"]) + " \| lr=" + str(parametros_fila["red__learning_rate_init"])` | Construye el texto compacto con la arquitectura y la tasa de aprendizaje (continúa en la siguiente línea). |
| 6 | `             + " \| alpha=" + str(parametros_fila["red__alpha"]))` | Añade el valor de `alpha` al texto de la etiqueta. |
| 7 | `    etiquetas.append(texto)` | Guarda la etiqueta armada en la lista. |
| 8 | `resultados["combinacion"] = etiquetas` | Añade esa lista como una columna nueva llamada `"combinacion"` al `DataFrame` `resultados`. |
| 10 | `tabla_resultados = resultados[["combinacion", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]]` | Filtra las 5 columnas importantes. **¡Ojo con el nombre engañoso de sklearn!:** `mean_test_score` y `std_test_score` son de los pliegues de **validación** dentro de `X_train` (NO son del conjunto `X_test` final). |
| 11 | `tabla_resultados = tabla_resultados.sort_values("rank_test_score")` | Ordena las 24 filas desde el rango 1 (mejor F1 de validación) hasta el 24 (peor). |
| 12 | `tabla_resultados.to_csv("salidas/resultados_gridsearch.csv", index=False)` | Guarda la tabla ordenada en disco sin el índice numérico extra. |
| 13 | `tabla_resultados.round(3)` | Muestra la tabla completa redondeada a 3 decimales en la salida de la celda. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¡Pregunta trampa del profe!: "Veo que dice `mean_test_score` en la línea 10, ¿eso significa que `GridSearchCV` usó `X_test`?"**
   - **NO.** En `GridSearchCV`, scikit-learn llama internamente `"test"` al pliegue de **validación** en cada una de las 5 vueltas de CV. Como llamamos `busqueda.fit(X_train, y_train)`, `X_test` jamás tocó `GridSearchCV`.
   - *Qué decir al profe:* "Es solo terminología interna de scikit-learn: en `cv_results_`, `mean_test_score` es el promedio sobre los 5 pliegues de validación extraídos de `X_train`; nuestro `X_test` sigue intocable hasta la Celda #24."

---

## Celda de código #23 — Gráfica horizontal de `GridSearchCV`: entrenamiento vs validación (Celda 37 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja las 24 combinaciones ordenadas de peor (abajo) a mejor (arriba): barras azules con el F1 medio de validación, bigotes horizontales (`xerr`) con la desviación estándar entre pliegues, y puntos naranjas con el F1 de entrenamiento. De un solo vistazo se ve la enorme brecha entre los puntos naranjas (casi todos en `1.0`) y las barras azules (`0.63–0.76`), probando visualmente el [[sobreajuste]].

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `tabla_grafica = tabla_resultados.sort_values("mean_test_score")` | Ordena de menor a mayor F1 de validación, para que al dibujar con `barh` (de abajo hacia arriba) la combinación ganadora quede **arriba del todo**. |
| 2 | `posiciones = range(len(tabla_grafica))` | Posiciones verticales `0..23` para las 24 combinaciones. |
| 4 | `plt.figure(figsize=(10, 9))` | Crea un lienzo alto (10×9 pulgadas) para que las 24 etiquetas se lean sin apretarse. |
| 5 | `plt.barh(posiciones, tabla_grafica["mean_test_score"], xerr=tabla_grafica["std_test_score"],` | Dibuja las 24 barras horizontales azules con su F1 de validación y añade **barras de error horizontales** (`xerr`) iguales a ±1 desviación estándar (continúa en la siguiente línea). |
| 6 | `         color=COLOR_AZUL, label="Validación (media ± desviación)")` | Color azul y leyenda de las barras de validación. |
| 7 | `plt.scatter(tabla_grafica["mean_train_score"], posiciones, color=COLOR_NARANJA, zorder=3, label="Entrenamiento (media)")` | Coloca un punto naranja en `(x = F1_train, y = posicion)` para cada combinación. `zorder=3` fuerza a que los puntos se dibujen **por encima** de las barras y bigotes para que nunca queden tapados. |
| 8 | `plt.yticks(posiciones, tabla_grafica["combinacion"])` | Pone las 24 etiquetas descriptivas (`(25,) | lr=0.001 | alpha=0.01`, etc.) en el eje Y. |
| 9 | `plt.xlim(0, 1.05)` | Extiende el eje X hasta `1.05` para que los puntos naranjas en `x = 1.0` no queden cortados a la mitad en el borde derecho. |
| 10 | `plt.xlabel("F1 de legendarios")` | Etiqueta el eje X. |
| 11 | `plt.title("GridSearchCV: entrenamiento vs validación")` | Pone el título del gráfico. |
| 12 | `plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)` | Coloca la leyenda en 2 columnas (`ncol=2`), centrada **debajo** del gráfico (`bbox_to_anchor=(0.5, -0.06)`) para que no tape ninguna barra ni punto. |
| 13 | `plt.tight_layout()` | Reajusta márgenes para que no se corten ni las etiquetas largas de la izquierda ni la leyenda de abajo. |
| 14 | `plt.show()` | Muestra el gráfico final. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `xerr=tabla_grafica["std_test_score"]`?**
   - Solo verías los promedios y creerías falsamente que la combinación #1 (`0.760`) aplasta a la #2 (`0.75`) o la #3 (`0.74`). Al ver los bigotes de desviación estándar (±0.036 a ±0.06), se nota que las mejores configuraciones **se solapan** y son estadísticamente muy parecidas.
2. **¿Qué pasa si quitamos `zorder=3` en `plt.scatter`?**
   - Los puntos naranjas podrían dibujarse **detrás** de las barras de error negras o de las barras azules, quedando parcialmente ocultos.

---

## Celda de código #24 — Evaluación definitiva del mejor modelo en `X_test` (Celda 39 del notebook)

**¿Qué hace esta celda en cristiano?**
Saca de `GridSearchCV` el modelo ganador ya re-entrenado en todo `X_train` (`busqueda.best_estimator_`, que es el `Pipeline` con `(25,)`, `lr=0.001`, `alpha=0.01`), y ahora sí lo evalúa en el conjunto de prueba intocable `X_test` mostrando accuracy y reporte de clasificación (precisión de legendarios sube de 0.55 a 0.60, recall se mantiene en 0.46, F1 pasa de 0.50 a 0.52).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `mejor_modelo = busqueda.best_estimator_` | Recupera el `Pipeline` completo con los mejores hiperparámetros **ya entrenado** sobre las 640 filas de `X_train` (gracias a `refit=True` por defecto en `GridSearchCV`). |
| 3 | `prediccion_train_final = mejor_modelo.predict(X_train)` | Predice sobre entrenamiento para comprobar si aún memoriza (`Accuracy entrenamiento = 1.0`). |
| 4 | `prediccion_test_final = mejor_modelo.predict(X_test)` | Predice sobre los 160 Pokémon de prueba que el `GridSearchCV` **nunca vio** (aplica automáticamente `.transform()` del preprocesador + `.predict()` de la red). |
| 6 | `print("Accuracy entrenamiento:", round(accuracy_score(y_train, prediccion_train_final), 4))` | Imprime la exactitud en train (1.0000). |
| 7 | `print("Accuracy prueba       :", round(accuracy_score(y_test, prediccion_test_final), 4))` | Imprime la exactitud en prueba (0.9313, ligeramente superior al 0.9250 del modelo base). |
| 8 | `print()` | Línea en blanco de separación. |
| 9 | `print(classification_report(y_test, prediccion_test_final, target_names=["No legendario", "Legendario"]))` | Muestra precisión, recall y F1 del modelo final sobre `X_test`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Hace falta volver a llamar `mejor_modelo.fit(X_train, y_train)` después de `mejor_modelo = busqueda.best_estimator_`?**
   - **No hace falta**, porque `GridSearchCV` tiene `refit=True` por defecto y ya re-entrenó `best_estimator_` sobre todo `(X_train, y_train)`. Si llamaras a `fit` otra vez no rompería nada, solo perderías tiempo re-entrenando lo mismo.
2. **¿Por qué el F1 en validación cruzada fue `0.760` y en `X_test` dio `0.52`? ¿Significa que hubo un bug en el código?**
   - **No hay ningún bug.** Hay dos razones estadísticas totalmente reales: (1) en `X_test` solo hay **13 legendarios** (si 1 o 2 legendarios atípicos o formas Mega difíciles cayeron en esa partición, el F1 cae fuerte por tamaño de muestra pequeño), y (2) elegir el mejor entre 24 modelos en CV siempre tiene un pequeño *sesgo de selección optimista*. Por eso siempre se reportan **ambos** (F1 de CV y F1 de prueba).

---

## Celda de código #25 — Matriz de confusión del mejor modelo en prueba (Celda 40 del notebook)

**¿Qué hace esta celda en cristiano?**
Dibuja la [[matriz-de-confusion|matriz de confusión]] 2×2 del modelo ganador sobre `X_test` para compararla directamente con la del modelo base (Celda #14): los falsos positivos bajan de 5 a 4, los falsos negativos siguen en 7, y los verdaderos positivos en 6.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `ConfusionMatrixDisplay.from_predictions(` | Calcula y grafica la matriz de confusión del modelo final. |
| 2 | `    y_test, prediccion_test_final, display_labels=["No legendario", "Legendario"], cmap="Blues"` | Compara etiquetas reales (`y_test`) contra las predicciones del `mejor_modelo` (`prediccion_test_final`). |
| 3 | `)` | Cierra la llamada. |
| 4 | `plt.title("Matriz de confusión — mejor modelo (prueba)")` | Pone el título al gráfico. |
| 5 | `plt.show()` | Muestra la matriz de confusión. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Cómo leerías esta matriz en voz alta si el profe te señala una casilla?**
   - Arriba-izquierda (**TN = 143**): normales correctamente clasificados como normales.
   - Arriba-derecha (**FP = 4**): normales que la red confundió con legendarios (suelen ser formas Mega o pseudo-legendarios con estadísticas altísimas).
   - Abajo-izquierda (**FN = 7**): legendarios reales que se escaparon como normales.
   - Abajo-derecha (**TP = 6**): legendarios reales correctamente detectados.

---

## Celda de código #26 — Análisis cualitativo de errores: quiénes son los falsos negativos y falsos positivos (Celda 41 del notebook)

**¿Qué hace esta celda en cristiano?**
En lugar de quedarse solo con números fríos (`FN=7`, `FP=4`), busca **los nombres y estadísticas exactas** de cada Pokémon donde el modelo se equivocó. Recorre los índices originales de `X_test` en paralelo con el vector de predicciones, separa los índices de falsos negativos y falsos positivos, y los consulta en `df` original (que sí tiene la columna `Name`).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `columnas_mostrar = ["Name"] + columnas_numericas` | Lista de 7 columnas para imprimir el perfil de cada error: el nombre del Pokémon + sus 6 estadísticas base. |
| 2 | `falsos_negativos = []` | Lista vacía para guardar los índices (en `df`) de legendarios reales (`real == 1`) que la red predijo como normales (`predicho == 0`). |
| 3 | `falsos_positivos = []` | Lista vacía para guardar los índices de normales (`real == 0`) que la red predijo como legendarios (`predicho == 1`). |
| 5 | `posicion = 0` | Contador secuencial (`0, 1, ..., 159`) para indexar el array NumPy `prediccion_test_final`, que **NO** conserva los índices originales del DataFrame (0..799). |
| 6 | `for indice in X_test.index:` | Recorre los 160 índices originales que tenían esos Pokémon en `df` (por ejemplo `538`, `42`, `794`...). |
| 7 | `    real = y_test[indice]` | Como `y_test` es una `Series` de Pandas que **sí conserva** el índice original de `df`, se accede con `y_test[indice]`. |
| 8 | `    predicho = prediccion_test_final[posicion]` | Como `prediccion_test_final` es un array NumPy (`0..159`), se accede con el contador secuencial `posicion`. |
| 9 | `    if real == 1 and predicho == 0:` | Condición exacta de **Falso Negativo (FN)**: era legendario, pero la red dijo que no. |
| 10 | `        falsos_negativos.append(indice)` | Guarda el índice original de ese Pokémon en `falsos_negativos`. |
| 11 | `    if real == 0 and predicho == 1:` | Condición exacta de **Falso Positivo (FP)**: era normal, pero la red dijo que sí era legendario. |
| 12 | `        falsos_positivos.append(indice)` | Guarda el índice original de ese Pokémon en `falsos_positivos`. |
| 13 | `    posicion = posicion + 1` | Avanza el contador secuencial para ir sincronizado con la siguiente fila de `X_test.index`. |
| 15 | `print("Legendarios NO detectados (falsos negativos):")` | Encabezado para los FN. |
| 16 | `print(df.loc[falsos_negativos, columnas_mostrar].to_string())` | Usa `.loc` sobre `df` original (que tiene `"Name"`) para traer solo esas filas y las 7 columnas; `.to_string()` imprime toda la tabla completa en texto sin truncar columnas ni filas con `...`. |
| 17 | `print()` | Línea en blanco de separación. |
| 18 | `print("Normales marcados como legendarios (falsos positivos):")` | Encabezado para los FP. |
| 19 | `print(df.loc[falsos_positivos, columnas_mostrar].to_string())` | Imprime la tabla completa de Pokémon normales confundidos con legendarios. |

### Conceptos y generalidades
- **¿Por qué necesitábamos `posicion` ADEMÁS de `indice`?** Este es un detalle muy sutil de Pandas vs NumPy: tras `train_test_split`, `X_test` e `y_test` mantienen sus índices originales del dataset completo (`0..799` desordenados), mientras que `mejor_modelo.predict(X_test)` devuelve un array NumPy numerado `0..159`. Por eso `y_test` se consulta con `indice` y `prediccion_test_final` con `posicion`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en la línea 8 escribimos `prediccion_test_final[indice]` en vez de `prediccion_test_final[posicion]`?**
   - **Error inmediato (`IndexError: index ... is out of bounds for axis 0 with size 160`):** porque `indice` llega hasta `799`, mientras que `prediccion_test_final` solo tiene tamaño `160` (`0..159`). Y si por casualidad `indice` fuera `< 160`, ¡tomaría la predicción de **otro Pokémon completamente distinto**!
   - *Qué decir al profe:* "`y_test` conserva los índices originales de `df` (hasta 799), pero `.predict()` devuelve un array NumPy de 0 a 159; usar `posicion` mantiene ambos sincronizados fila a fila."
2. **¿Qué pasa si olvidamos la línea 13 (`posicion = posicion + 1`)?**
   - **Fallo silencioso:** `posicion` se quedaría pegado en `0`, comparando a los 160 Pokémon de prueba contra la predicción del **primer** Pokémon únicamente.
3. **¿Por qué usamos `df.loc[...]` en las líneas 16 y 19 y NO `X_test.loc[...]`?**
   - Porque `X_test` **no tiene la columna `"Name"`** (la excluimos a propósito en la Celda #9). Como `X_test.index` guarda los índices originales de `df`, podemos consultar `df.loc[...]` directamente para rescatar los nombres reales de cada error.
4. **¿Qué nos enseña este análisis de errores sobre el problema?**
   - Muchos falsos positivos son **formas Mega o pseudo-legendarios** (estadísticas brutales muy parecidas a un legendario), y muchos falsos negativos son legendarios con estadísticas moderadas o distribuciones menos típicas. Es decir, el solapamiento entre ambos grupos es un límite real de los datos, no solo del modelo.

---

## Cheat-sheet de defensa oral ("¿Qué pasaría si...?")

### Tabla rápida de cambios trampa

| Si cambiamos... | Por... | ¿Qué pasa? | Tipo de fallo |
|---|---|---|---|
| `OneHotEncoder(handle_unknown="ignore")` | Omitirlo (`handle_unknown="error"`) | Si un tipo raro (ej. `Flying`) cae solo en validación/test, explota con `ValueError` | Error en CV / producción |
| En `procesador_categorico`: imputar → one-hot | Invertirlo (one-hot → imputar) | One-Hot ya quita los `NaN` (o falla); `SimpleImputer` no sirve de nada | Error de orden / lógico |
| `Pipeline` dentro de `cross_val_score` | Preprocesar fuera y pasar solo `MLPClassifier` | **Fuga de información** entre pliegues de validación (métricas infladas) | Error metodológico grave |
| `activation="relu"` | `activation="identity"` | La red multicapa colapsa a un modelo lineal simple (pierde no linealidad) | Pérdida de capacidad |
| `max_iter=500` | `max_iter=10` | La red se corta antes de aprender → **subajuste (underfitting)** | Subajuste |
| `StratifiedKFold(n_splits=5, shuffle=True, ...)` | `KFold` (sin estratificar) | Los 52 legendarios se reparten desparejos entre pliegues → F1 muy ruidoso | Mala evaluación |
| `cross_val_score(..., X_train, y_train)` | Pasar `X, y` completos | Contamina `X_test` durante la selección del modelo (fuga del test) | Error metodológico grave |
| `"passthrough"` en `"Sin escalar"` | `"drop"` | Borra las 6 stats numéricas en vez de pasarlas sin escalar | Experimento equivocado |
| `StandardScaler()` en el pipeline | Quitarlo (`"passthrough"`) | El F1 cae de **0.70 a 0.44**, la desviación se dispara y la pérdida se estanca | Degradación severa |
| `"red__hidden_layer_sizes"` en `GridSearchCV` | `"hidden_layer_sizes"` (sin `red__`) | `ValueError: Invalid parameter` porque el estimador externo es un `Pipeline` | Error inmediato |
| `(25,)` en `hidden_layer_sizes` | `(25)` (sin coma) | Python lo trata como entero `25` (funciona en sklearn solo por excepción de 1 capa, pero rompe consistencia de tuplas) | Detalle de sintaxis |
| `scoring="f1"` en `GridSearchCV` | `scoring="accuracy"` | Con 91.9% desbalance, puede elegir modelos que casi no detectan legendarios | Mala métrica objetivo |
| `return_train_score=True` | `False` (defecto) | `KeyError` al leer `mean_train_score` y no puedes ver la brecha train vs val | Error / sin diagnóstico |
| `classification_report(y_test, pred)` | `classification_report(pred, y_test)` | Intercambia precisión con recall y falsa columna `support` sin avisar | Fallo silencioso grave |
| `prediccion_test_final[posicion]` | `prediccion_test_final[indice]` | `IndexError` (índices de `df` llegan a 799, el array solo tiene 160) o Pokémon equivocado | Error / fallo silencioso |

### 15 preguntas rápidas tipo examen oral (respuestas listas para decir en voz alta)

1. **Profe: ¿Por qué usaste un `Pipeline` junto con `ColumnTransformer` en vez de preprocesar todo antes como en la Práctica 1?**
   - *"Porque el `Pipeline` garantiza que en cada pliegue de la validación cruzada y en `train_test_split`, el imputador, el One-Hot y el `StandardScaler` se ajusten (`fit`) únicamente con los datos de entrenamiento y solo se apliquen (`transform`) a validación o prueba, eliminando por diseño la fuga de información."*

2. **Profe: ¿Cuál es la diferencia exacta entre `Pipeline` y `ColumnTransformer`?**
   - *"`Pipeline` ejecuta pasos **en serie** (uno después del otro sobre los mismos datos, como imputar → One-Hot → red neuronal). `ColumnTransformer` ejecuta pasos **en paralelo sobre columnas distintas** (numéricas por un carril y categóricas por otro) y luego concatena la salida."*

3. **Profe: ¿Por qué pusiste `handle_unknown="ignore"` en `OneHotEncoder`?**
   - *"Porque algunos tipos de Pokémon son muy raros (como `Type1 = Flying` con solo 4 ejemplos). Si en algún pliegue de validación cruzada o en producción aparece una categoría que no estuvo en entrenamiento, `ignore` pone ceros en lugar de lanzar `ValueError`."*

4. **Profe: ¿Por qué `modelo.fit(X_train, y_train)` no necesita que hagamos `fit_transform` a mano?**
   - *"Porque internamente `Pipeline.fit` llama `fit_transform` en todos los transformadores intermedios (`preprocesamiento`) y `fit` en el estimador final (`red`). Y `Pipeline.predict` llama solo `transform` en los pasos intermedios y `predict` en la red."*

5. **Profe: ¿Cómo supiste que a la red neuronal le llegan exactamente 49 entradas?**
   - *"Accediendo al paso ya ajustado con `modelo.named_steps["preprocesamiento"].transform(X_train).shape`, que dio `(640, 49)`: las 6 estadísticas numéricas estandarizadas más las 43 columnas One-Hot (18 de `Type1` + 19 de `Type2` con `"None"` + 6 de `Generation`)."*

6. **Profe: Tu modelo base tiene 92.5% de accuracy en prueba, ¿es un buen resultado?**
   - *"No por sí solo: como el 91.9% de los Pokémon no son legendarios, un modelo tonto que siempre diga 'No legendario' ya saca 91.9%. Al mirar la clase minoritaria vemos que el F1 es solo 0.50 (atrapa 6 de 13 legendarios y se le escapan 7), así que accuracy sola engaña."*

7. **Profe: ¿Por qué usaste `StratifiedKFold` de 5 pliegues sobre `X_train` y no te quedaste con un único `train_test_split`?**
   - *"Porque en un solo 80/20 solo caen 13 legendarios en prueba y el resultado depende mucho de la suerte de qué 13 tocaron. La validación cruzada estratificada de 5 pliegues evalúa sobre todo `X_train` manteniendo el 8.1% de legendarios en cada pliegue y nos da media **y desviación estándar**."*

8. **Profe: En el experimento de ablación (`armar_pipeline`), ¿qué demostró `"Sin escalar"`?**
   - *"Al reemplazar `StandardScaler()` por `"passthrough"`, el F1 cayó de 0.70 a 0.44 y la desviación estándar se disparó a 0.16. La curva de pérdida confirmó que sin escalado el descenso del gradiente oscila y se estanca cerca de pérdida 0.1 alrededor de la época 132."*

9. **Profe: ¿Y qué demostró `"Sin categóricas"`?**
   - *"Que al quitar `Type1`, `Type2` y `Generation` el F1 bajó de 0.70 a 0.63, probando que el tipo y la generación sí aportan señal útil (por ejemplo, tipos como Dragon y Psychic tienen mucha mayor proporción de legendarios), aunque menos crítica que el escalado."*

10. **Profe: ¿Qué significa el doble guion bajo en `"red__hidden_layer_sizes"` dentro de `GridSearchCV`?**
    - *"Es la convención de scikit-learn para referirse a un hiperparámetro dentro de un paso del `Pipeline`: primero el nombre del paso (`red`), luego `__`, y luego el nombre exacto del parámetro de `MLPClassifier` (`hidden_layer_sizes`)."*

11. **Profe: ¿Cuántas redes entrenó en total tu `GridSearchCV` y qué hizo al terminar?**
    - *"Probó $4 \times 2 \times 3 = 24$ combinaciones de hiperparámetros por 5 pliegues de validación cruzada, es decir **120 redes**. Al terminar, como `refit=True` por defecto, re-entrenó automáticamente la combinación ganadora (`(25,)`, `lr=0.001`, `alpha=0.01`) sobre todo `X_train` y la guardó en `busqueda.best_estimator_`."*

12. **Profe: ¿Por qué en `GridSearchCV` ganó una red más pequeña `(25,)` con `alpha=0.01` frente a `(50, 25)` o `(100, 50)`?**
    - *"Porque con solo 640 filas de entrenamiento (52 legendarios), las redes más grandes tienen capacidad de sobra y sobreajustan más. Una sola capa oculta de 25 neuronas con regularización L2 moderada (`alpha=0.01`) generalizó mejor y con menor varianza (0.760 ± 0.036 vs 0.699 ± 0.057)."*

13. **Profe: ¿Tu modelo final sufre sobreajuste o subajuste? ¿Cómo lo ves en los números?**
    - *"**Sobreajuste**: tanto el accuracy como el F1 en entrenamiento llegan a `1.0` (memoriza perfectamente las 640 filas), mientras que en validación cruzada el F1 es `0.76` y en prueba `0.52`. En la gráfica de `GridSearchCV` se ve la brecha clara entre los puntos naranjas (train ≈ 1.0) y las barras azules (validación)."*

14. **Profe: ¿Por qué en la Celda #26 usaste dos variables (`indice` y `posicion`) para recorrer los errores de prueba?**
    - *"Porque `X_test` e `y_test` son objetos de Pandas que conservan sus índices originales de `df` (del 0 al 799), mientras que `prediccion_test_final` es un array NumPy indexado del 0 al 159. Usar `posicion` permite alinearlos y conservar `indice` para rescatar el `"Name"` desde `df.loc`."*

15. **Profe: Si quisieras mejorar el F1 de legendarios más allá de lo logrado aquí, ¿qué probarías siguiente?**
    - *"Como el cuello de botella es el desbalance (8.1%) y el sobreajuste con solo 640 filas: ajustaría el umbral de decisión sobre `predict_proba` (en vez de 0.5 fijo), probaría pesos de clase o técnicas de sobremuestreo (solo dentro del entrenamiento) o `early_stopping=True` en `MLPClassifier`."*
