---
titulo: Guía de defensa y revisión — Práctica 1
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica1
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, tipos-de-variables, valores-faltantes, one-hot-encoding, estandarizacion-z-score, normalizacion-min-max, outliers, media, desviacion-estandar, mediana-y-cuartiles, asimetria, distribucion-normal, correlacion-de-pearson, histograma-y-boxplot, train-test-split, fuga-de-informacion, fit-y-transform, sobreajuste, red-neuronal, mlp, funciones-de-activacion, descenso-del-gradiente, cnn, weka]
---

# Guía de defensa y revisión — Práctica 1 (Pokémon)

**Referencias directas:** [[practica1/GUIA_DUMMIES|Guía conceptual completa]] · [[practica1/GUIA_CODIGO|Guía línea por línea completa]] · `practica1_pokemon.ipynb` · `informe/informe_practica1.pdf`

> [!NOTE] Referencia de estructura
> Esta guía cubre los **8 criterios de la Práctica 1** en el orden de la rúbrica de referencia, fusionando decisiones conceptuales, celdas exactas del notebook, líneas críticas de código y pruebas en vivo.

---

## Ficha rápida para el formulario y Mapa de navegación del notebook

### Resumen de la rúbrica (orden exacto)

| # | Criterio de la rúbrica | Peso | Sección de esta guía | Celdas en `practica1_pokemon.ipynb` | Sección en `informe_practica1.pdf` |
|---|---|---:|---|---|---|
| 1 | Selección adecuada del dataset y enlace a Kaggle | 10 % | [[#1. Selección adecuada del dataset y enlace a Kaggle (10 %)]] | Celda 3 (MD), Celda 6 (código #2) | Sec. 1 (pág. 1) |
| 2 | Análisis y Justificación del Tipo de Aprendizaje | 10 % | [[#2. Análisis y Justificación del Tipo de Aprendizaje (10 %)]] | Celda 4 (MD), Celda 14 (código #7), Celda 22 (código #12) | Sec. 1 (pág. 1) |
| 3 | Descripción detallada del dataset e Identificación de Candidatas a Clase | 10 % | [[#3. Descripción detallada del dataset e Identificación de Candidatas a Clase (10 %)]] | Celdas 5–26 (códigos #2–#14 + tablas en Celda 26) | Sec. 2 (págs. 1–2, Tablas 1–2, Figs. 1–2) |
| 4 | Identificación y Justificación de 3 técnicas de Preprocesamiento *(aplicamos 4)* | 20 % | [[#4. Identificación y Justificación de 3 técnicas de Preprocesamiento (20 %)]] | Celda 27 (MD) + Celda 51 (código #30, anti-fuga) | Sec. 3 (pág. 3, Tabla 3) |
| 5 | Implementación correcta de Preprocesamiento en Weka | 10 % | [[#5. Implementación correcta de Preprocesamiento en Weka (10 %)]] | Celdas 52–58 (códigos #31–#34 + capturas Celda 54) | Sec. 4 (págs. 3–4, Tabla 4, Fig. 3) |
| 6 | Implementación correcta de Preprocesamiento sin Scikit-learn | 10 % | [[#6. Implementación correcta de Preprocesamiento sin Scikit-learn (10 %)]] | Celdas 28–41 (códigos #15–#23) + Celda 49 (código #29) | Sec. 4 (pág. 3, Tabla 4) |
| 7 | Implementación correcta de Preprocesamiento con Scikit-learn | 10 % | [[#7. Implementación correcta de Preprocesamiento con Scikit-learn (10 %)]] | Celdas 42–51 (códigos #24–#30) | Sec. 3–4 (pág. 3, Tabla 4) |
| 8 | Informe detallado | 20 % | [[#8. Informe detallado (20 %)]] | Celda 59 (Conclusiones) + todo el notebook | `informe/informe_practica1.pdf` (Sec. 1–5) |

### Mapa rápido: "¿Dónde haces X?"

| Si te pregunta dónde está… | Celda del notebook (código #) | Variables / funciones clave | Archivo de salida / evidencia |
|---|---|---|---|
| Carga del CSV con manejo de BOM | Celda 6 (#2) | `df = pd.read_csv("PokemonData.csv", encoding="utf-8-sig")` | `(800, 12)` |
| Faltantes (`Type2`: 386 / 48.25 %) | Celda 10 (#5) | `faltantes`, `porcentaje`, `tabla_faltantes` | Tabla en salida |
| Duplicados en IDs (`Num`: 79, `Name`: 0) | Celda 12 (#6) | `df["Num"].duplicated().sum()`, `df[df["Num"] == 3]` | Venusaur + Mega Venusaur |
| Desbalance de `Legendary` (735 vs 65) | Celda 14 (#7) | `conteo = df["Legendary"].value_counts()` | `informe/figuras/distribucion_clase.png` |
| Histogramas y Boxplot de 6 stats | Celdas 16–17 (#8–#9) | `columnas_numericas`, `datos_boxplot` | `informe/figuras/boxplot_estadisticas.png` |
| Outliers (IQR 1.5) + asimetría + extremos | Celdas 19–20 (#10–#11) | `q1`, `q3`, `iqr`, `idxmax()`, `idxmin()` | Blissey (255 HP), Shedinja (1 HP), Shuckle (230 Def/SpDef) |
| Señal predictiva por clase y correlación | Celdas 22–23 (#12–#13) | `groupby("Legendary")`, `correlacion = df[...].corr()` | `informe/figuras/correlacion.png` (máx. 0.51) |
| Descripción técnica y candidatas a clase | Celda 26 (MD) | Secciones 3.8 y 3.9 | Tabla de 12 columnas + tabla de 4 candidatas |
| Justificación de las 4 técnicas | Celda 27 (MD) | Fase 4 | Tabla de 4 técnicas + notas de outliers/fuga |
| **Preprocesamiento nativo (sin sklearn)** | Celdas 29–41 (#15–#23) | `csv.DictReader`, `filas_limpias`, `categorias`, `filas_codificadas`, `medias`, `desviaciones`, `math.sqrt` | `salidas/pokemon_preprocesado_nativo.csv` (`800 × 50`) |
| **Preprocesamiento con scikit-learn** | Celdas 43–47 (#24–#28) | `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `df_sklearn` | `salidas/pokemon_preprocesado_sklearn.csv` (`800 × 50`) |
| Verificación Nativo vs scikit-learn | Celda 49 (#29) | `mismas_columnas` (`True`), `diferencia_maxima` (`5.33e-15`) | Confirmación numérica en salida |
| Split estratificado sin fuga de datos | Celda 51 (#30) | `train_test_split(..., stratify=y, random_state=42)`, `escalador_train` | `(640, 49)` y `(160, 49)`, ambos 8.12 % leg. |
| **Exportar ARFF y filtros en Weka** | Celdas 53–54 (#31 + MD) | `texto_arff()`, `lista_tipos`, `?` para faltantes | `salidas/pokemon_weka.arff`, `salidas/pokemon_weka_preprocessed.arff`, `imagenes/weka_resultado_inicio.png`, `imagenes/weka_resultado_final.png` |
| Verificación Weka vs scikit-learn ($n$ vs $n-1$) | Celdas 55–57 (#32–#34) | `df_weka`, `factor = math.sqrt(n / (n - 1))` | One-Hot `0.0`, numéricas `4.55e-3` → `4.99e-7` |

---

## 1. Selección adecuada del dataset y enlace a Kaggle (10 %)

### Qué responder y por qué
- **Dataset y enlace:** *Pokémon with Stats* en Kaggle — `https://www.kaggle.com/datasets/abcsds/pokemon` (versión modificada del repositorio *Exploring-Data*, archivo `PokemonData.csv`).
- **Dimensiones y diferencias respecto al original de Kaggle:** **800 filas × 12 columnas** (generaciones 1 a 6, incluidas formas Mega y alternativas). Respecto al CSV original de Kaggle, se limpiaron los nombres de columnas (`#` → `Num`, `Sp. Atk` → `SpAtk`, `Sp. Def` → `SpDef`) y se eliminó `Total` (que era redundante por ser la suma exacta de las 6 estadísticas).
- **Por qué es adecuado:** es un dataset **tabular mixto** (enteros, texto categórico, booleano y [[valores-faltantes|valores faltantes]] reales), tiene una etiqueta clara (`Legendary`) y un [[desbalance-de-clases]] realista (**8.12 %** positivos). Permite ejercitar todas las técnicas de preparación que exige una [[red-neuronal]].
- **Potencial y limitación honesta para Deep Learning:** una [[mlp|MLP]] puede modelar combinaciones no lineales entre estadísticas y tipos, y el dominio puede extenderse a modelos multimodales añadiendo imágenes (*sprites*) con una [[cnn|CNN]]. Honestamente, **800 muestras es poco para Deep Learning** (en tablas pequeñas los modelos clásicos suelen rendir igual o mejor), pero es ideal para dominar el pipeline de preprocesamiento.

### Dónde mostrarlo
- **Notebook:** Celda 3 (Fase 1, enlace y análisis teórico) y Celda 6 (código #2, verificación de dimensiones `(800, 12)` y primeras filas).
- **Informe:** Sección 1 (*Selección del dataset y tipo de aprendizaje*, pág. 1) y encabezado con el enlace a Kaggle.

### Código clave y líneas que te pueden señalar al azar
*Celda 6 del notebook (código #2):*
```python
df = pd.read_csv("PokemonData.csv", encoding="utf-8-sig")
print("Filas y columnas:", df.shape)
df.head()
```

| Línea | Qué hace | Por qué es crítica |
|---|---|---|
| `pd.read_csv("PokemonData.csv", encoding="utf-8-sig")` | Lee el CSV eliminando el carácter invisible **BOM** (`\ufeff`) del inicio del archivo. | Sin `utf-8-sig`, la primera columna quedaría nombrada `"\ufeffNum"` y rompería todos los accesos por nombre (`df["Num"]`, `drop`). |
| `df.shape` | Atributo (sin paréntesis) que devuelve `(800, 12)`. | Confirma el tamaño real antes de cualquier transformación. |

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #2 — Carga del dataset y primer vistazo (Celda 6 del notebook)|GUIA_CODIGO — Celda #2]].)*

### Si te pide modificarlo en vivo / "¿Qué pasa si…?"
- **Cambiar `encoding="utf-8-sig"` por `encoding="utf-8"`:** la primera columna pasa a llamarse `"\ufeffNum"` → en Celda 12 (`df["Num"]`) y Celda 44 (`drop(columns=["Num", "Name"])`) lanza `KeyError: 'Num'`. En Python nativo (Celda 31) es peor: **fallo silencioso**, `"\ufeffNum"` no coincide con `"Num"` y el ID no se elimina.
- **Si preguntan por la columna `Total` que aparece en Kaggle:** en nuestra versión fue removida a propósito porque es combinación lineal exacta de las 6 estadísticas ($Total = HP + \dots + Speed$); mantenerla metería multicolinealidad perfecta sin aportar información nueva.

---

## 2. Análisis y Justificación del Tipo de Aprendizaje (10 %)

### Qué responder y por qué
- **Tipo elegido:** [[aprendizaje-supervisado|Aprendizaje Supervisado]] → [[clasificacion|Clasificación binaria]].
- **Por qué supervisado:** existe una columna con la respuesta correcta por cada registro (`Legendary`: `False`/`True`), es decir, pares $(\text{características } X, \text{etiqueta } y)$ ([[caracteristicas-y-etiqueta]]).
- **Por qué clasificación binaria y no regresión:** la salida a predecir es una categoría discreta de solo dos valores (0 = no legendario, 1 = legendario), no una magnitud continua ([[regresion]]).
- **Por qué no [[aprendizaje-no-supervisado|no supervisado]]:** hacer *clustering* para agrupar Pokémon por perfil de combate es viable solo como exploración complementaria, pero desperdiciaría una etiqueta existente que responde a una pregunta concreta del dominio.
- **Respaldo empírico:** los legendarios tienen medias entre **+25.5 y +53.7 puntos** mayores en las 6 estadísticas (ej. `SpAtk`: 122.2 vs 68.5; `Attack`: 116.7 vs 75.7) → hay señal clara para clasificar.

### Dónde mostrarlo
- **Notebook:** Celda 4 (Fase 2), Celda 14 (código #7, distribución de `Legendary`) y Celda 22 (código #12, medias por clase).
- **Informe:** Sección 1 (último párrafo, pág. 1) y Tabla 2 (columnas *Media No leg.* vs *Media Leg.*, pág. 2).

### Código clave y líneas que te pueden señalar al azar
*Celda 14 (código #7, extracto sustantivo) y Celda 22 (código #12):*
```python
conteo = df["Legendary"].value_counts()
total = len(df)
print("No legendarios:", conteo[False], "->", round(conteo[False] / total * 100, 2), "%")
print("Legendarios   :", conteo[True], "->", round(conteo[True] / total * 100, 2), "%")
```
```python
df.groupby("Legendary")[columnas_numericas].mean().round(1)
```

| Línea | Qué hace | Por qué es crítica |
|---|---|---|
| `df["Legendary"].value_counts()` | Cuenta `False` (735 → **91.88 %**) y `True` (65 → **8.12 %**). | Evidencia el [[desbalance-de-clases]]: un modelo trivial que siempre diga `False` tendría 91.88 % de *accuracy* sin aprender nada. |
| `df.groupby("Legendary")[columnas_numericas].mean()` | Calcula la [[media]] de las 6 stats separada por clase. | Confirma señal discriminativa en las 6 variables numéricas (`HP` 67.2 vs 92.7; `SpAtk` 68.5 vs 122.2). |

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #7 — Distribución de la clase `Legendary` (Celda 14 del notebook)|GUIA_CODIGO — Celdas #7 y #12]].)*

### Si te pide modificarlo en vivo / "¿Qué pasa si…?"
- **Cambiar `.mean()` por `.median()` en Celda 22:** muestra la [[mediana-y-cuartiles|mediana]] por clase, más robusta frente a [[outliers]] como Blissey (255 HP), confirmando la misma separación entre clases.
- **Quitar `[columnas_numericas]` en `df.groupby("Legendary").mean()`:** en Pandas 2.x lanza `TypeError` al intentar promediar texto (`Name`, `Type1`, `Type2`).
- **Usar `value_counts(normalize=True)` en Celda 14:** devuelve proporciones (`0.91875`, `0.08125`); si no quitas `/ total`, dividiría dos veces por 800.

---

## 3. Descripción detallada del dataset e Identificación de Candidatas a Clase (10 %)

### Qué responder y por qué
- **Origen y "medición" de las variables:** las 6 estadísticas (`HP`, `Attack`, `Defense`, `SpAtk`, `SpDef`, `Speed`) son *base stats* adimensionales fijadas por los diseñadores del juego (recopiladas de Bulbapedia/Serebii) y almacenadas en **1 byte** (rango teórico válido **1–255**). En combate escalan con nivel, IV y EV: $\text{Stat} = \lfloor((2\cdot\text{Base} + IV + EV/4)\cdot\text{Nivel})/100\rfloor + 5$ (para `HP` se suma $\text{Nivel}+10$).
- **Umbrales de referencia del dominio (*Base Stat Total*, suma de las 6):** no evolucionados 200–350, completamente evolucionados 450–540, legendarios **580–680** (ningún legendario del dataset baja de 580; los de 600 no legendarios son *pseudo-legendarios* o formas Mega).
- **[[tipos-de-variables|Tipos de variables]] y hallazgos clave del EDA:**
  - **Identificadores (2):** `Num` (1–721, **79 repetidos** porque las formas Mega comparten número, ej. `Num == 3` es Venusaur y `VenusaurMega Venusaur`) y `Name` (**800 únicos**, 0 repetidos).
  - **Categóricas nominales (3):** `Type1` (**18 valores**, 0 % NA; Water = 112, Normal = 98, Flying = 4), `Type2` (18 valores + **386 faltantes = 48.25 %**, [[valores-faltantes|faltante estructural]] = Pokémon de un solo tipo) y `Generation` (1–6: aunque viene como `int64`, semánticamente es **categórica nominal**, Gen 6 no vale el doble que Gen 3).
  - **Numéricas discretas (6):** medias entre 68.3 (`Speed`) y 79.0 (`Attack`), desviaciones poblacionales entre 25.52 (`HP`) y 32.70 (`SpAtk`). [[asimetria|Asimetría]] positiva fuerte en `HP` (1.57) y `Defense` (1.16); `Speed` es la más simétrica (0.36).
  - **[[outliers|Outliers]] (regla $1.5 \times \text{IQR}$):** `HP` 19 (máx. Blissey = 255, mín. Shedinja = 1), `Defense` 13 (máx. `SteelixMega Steelix` / Shuckle = 230), `SpAtk` 10 (máx. `MewtwoMega Mewtwo Y` = 194), `Attack` 7 (máx. `MewtwoMega Mewtwo X` = 190), `SpDef` 7 (máx. Shuckle = 230), `Speed` 2 (máx. `DeoxysSpeed Forme` = 180). **Decisión: se conservan** porque son reales y muchos son legendarios/Megas.
  - **[[correlacion-de-pearson|Correlación de Pearson]]:** todas positivas y moderadas (**0.02** `Defense`–`Speed` a **0.51** `Defense`–`SpDef` y `SpAtk`–`SpDef`). Ninguna > 0.90 → no hay columnas numéricas redundantes que eliminar.
- **Identificación de candidatas a clase ([[caracteristicas-y-etiqueta]]):**
  1. **`Legendary` (✅ Elegida — clasificación binaria):** pregunta más natural del dominio, fuerte señal numérica (+25 a +54 pts), reto realista de desbalance (8.12 %).
  2. **`Type1` (Alternativa — multiclase 18 clases):** mucho más difícil; clases con apenas 4 muestras (`Flying`) y poca separabilidad solo desde estadísticas.
  3. **`Generation` (Descartada — multiclase 6 clases):** las estadísticas no siguen un patrón consistente por generación.
  4. **Regresión sobre una estadística (ej. `Attack`, Descartada):** técnicamente posible, menos informativa para el dominio.

### Dónde mostrarlo
- **Notebook:** Celdas 7–8 (`info`/`describe`), Celda 10 (faltantes), Celda 12 (duplicados ID), Celdas 16–17 ([[histograma-y-boxplot|histogramas y boxplot]]), Celdas 19–20 (IQR + extremos por nombre), Celda 23 (matriz de correlación), Celda 25 (barras `Type1`), **Celda 26** (tablas completas de descripción técnica 3.8 y candidatas 3.9).
- **Informe:** Sección 2 (págs. 1–2): Tabla 1 (12 columnas), Tabla 2 (estadísticos, IQR, asimetría, medias por clase), Figura 1 (clase + correlación) y Figura 2 (boxplot).

### Código clave y líneas que te pueden señalar al azar
*Celda 10 (código #5) — Faltantes:*
```python
faltantes = df.isna().sum()
porcentaje = faltantes / len(df) * 100
tabla_faltantes = pd.DataFrame({"faltantes": faltantes, "porcentaje (%)": porcentaje.round(2)})
```
*Celda 12 (código #6) — IDs repetidos:*
```python
print("Valores repetidos en Num :", df["Num"].duplicated().sum())
print("Valores repetidos en Name:", df["Name"].duplicated().sum())
df[df["Num"] == 3]
```
*Celdas 19 y 20 (códigos #10 y #11) — Outliers por IQR y extremos por nombre:*
```python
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

    asimetria = round(df[columna].skew(), 2)
```
```python
for columna in columnas_numericas:
    nombre_max = df.loc[df[columna].idxmax(), "Name"]
    nombre_min = df.loc[df[columna].idxmin(), "Name"]
```
*Celda 23 (código #13, extracto sustantivo) — Matriz de correlación:*
```python
correlacion = df[columnas_numericas].corr()
plt.imshow(correlacion, cmap="RdBu_r", vmin=-1, vmax=1)
```

| Línea | Qué hace | Por qué es crítica |
|---|---|---|
| `df.isna().sum()` | Suma `True=1` por columna (`axis=0`). | Detecta los **386 nulos** exclusivos de `Type2` (48.25 %). |
| `df["Num"].duplicated().sum()` | Cuenta apariciones repetidas de `Num` (`keep="first"`). | Prueba que `Num` tiene **79 repetidos** (formas Mega) pero NO son filas duplicadas por error. |
| `q1 - 1.5 * iqr` / `q3 + 1.5 * iqr` | Límites de Tukey ([[mediana-y-cuartiles]]). | Identifica cuantitativamente los outliers de cada stat (ej. 19 en `HP`, 13 en `Defense`). |
| `df.loc[df[columna].idxmax(), "Name"]` | `idxmax()` devuelve el **índice de fila** del máximo; `.loc` lee su `"Name"`. | Confirma que los extremos son reales (Blissey, Mega Mewtwo, Shuckle), justificando conservarlos. |
| `vmin=-1, vmax=1` en `plt.imshow` | Fija la escala de color al rango teórico de Pearson. | Sin esto, correlaciones pequeñas positivas (`0.02`) se pintarían azul oscuro como si fueran negativas. |

*(Detalle completo de todas las gráficas y celdas de EDA en [[practica1/GUIA_CODIGO#Celda de código #3 — Estructura, tipos de datos y nulos con `df.info()` (Celda 7 del notebook)|GUIA_CODIGO — Celdas #3 a #14]].)*

### Si te pide modificarlo en vivo / "¿Qué pasa si…?"
- **Cambiar `df.isna().sum()` por `df.isna().sum(axis=1)`:** cuenta nulos por **fila** (800 valores: 0 o 1 por Pokémon) en vez de por columna (12 valores).
- **Hacer `df.drop_duplicates(subset=["Num"])` porque `Num` tiene 79 repetidos:** **error conceptual grave**; borraría 79 Pokémon reales (formas Mega y alternativas, muchos fuertes o legendarios). Lo correcto es borrar la *columna* `Num`, no las filas.
- **Cambiar `or` por `and` en `if valor < limite_inferior or valor > limite_superior:`:** **fallo silencioso**; ningún número cumple ambas condiciones a la vez → devuelve siempre `0` outliers sin dar error.
- **Cambiar `1.5 * iqr` por `3.0 * iqr`:** detecta solo outliers extremos (bigotes el doble de largos), reduciendo el conteo.
- **Usar `.max()` en vez de `.idxmax()` dentro de `df.loc[...]`:** busca el *valor* (ej. `255` de HP) como número de fila y devuelve un Pokémon equivocado (o `KeyError` si supera 799).

---

## 4. Identificación y Justificación de 3 técnicas de Preprocesamiento (20 %)

### Qué responder y por qué
La rúbrica exige al menos 3 técnicas; justificamos **4 técnicas** encadenadas a partir de la evidencia del EDA para dejar una matriz **100 % numérica, sin nulos, sin órdenes ficticios y en escalas comparables** apta para una [[red-neuronal|MLP]]:

| # | Técnica | Columnas | Evidencia del EDA | Justificación (y qué se evitó) |
|---|---|---|---|---|
| **1** | **Eliminación de identificadores** | `Num`, `Name` | `Name`: 800 únicos; `Num`: ID secuencial por Pokédex/generación (79 repetidos en Megas). | No describen propiedades de combate. Causarían memorización ([[sobreajuste]]) y fuga indirecta por orden de Pokédex ([[fuga-de-informacion]]). |
| **2** | **Imputación con constante (`"None"`)** | `Type2` | **386 nulos (48.25 %)**, faltante *estructural* (Pokémon de 1 solo tipo). | Una red no opera con `NaN`. **No borrar filas** (perdería casi la mitad del dataset); **no usar la moda (`Flying`)** (inventaría un segundo tipo falso a 386 Pokémon). `"None"` preserva el significado real ([[valores-faltantes]]). |
| **3** | **[[one-hot-encoding|One-Hot Encoding]] + binarización de etiqueta** | `Type1` (18), `Type2` (19), `Generation` (6) → **43 cols**; `Legendary` → `0/1` | Variables categóricas nominales (incluida `Generation`). | **No usar Label Encoding (`1, 2, 3…`)** porque inventa un orden inexistente (`Grass > Water > Fire` o `Gen 6 = 2 × Gen 3`). One-Hot da distancias equidistantes. `Legendary` pasa a `0/1` para salida sigmoide ([[funciones-de-activacion]]). |
| **4** | **[[estandarizacion-z-score|Estandarización Z-score]]** ($z = \frac{x-\mu}{\sigma}$) | `HP`, `Attack`, `Defense`, `SpAtk`, `SpDef`, `Speed` | Rango 1–255, DE 25.5–32.7 mezcladas con 43 columnas binarias 0/1 y outliers reales. | Centra en $\mu=0, \sigma=1$ para acelerar y estabilizar el [[descenso-del-gradiente]] y evitar saturación en [[funciones-de-activacion]]. **Se prefiere a [[normalizacion-min-max|Min-Max]]** porque outliers reales (Blissey HP = 255 → $z \approx 7.3$) comprimirían al resto en un rango estrecho con Min-Max. |

**Tres decisiones clave de "no hacer" / buenas prácticas:**
1. **No eliminar outliers:** son reales y concentran legendarios; Z-score convive con ellos sin aplastar la distribución central.
2. **No estandarizar columnas One-Hot ni `Legendary`:** rompería la etiqueta y distorsionaría indicadores binarios raros.
3. **Prevención de [[fuga-de-informacion]]:** se aplica al dataset completo en 5.1, 5.2 y 5.5 **solo para verificar equivalencia exacta entre herramientas**; antes de entrenar un modelo real (Celda 51 / código #30), primero se hace [[train-test-split]] estratificado (`stratify=y`) y `StandardScaler` hace `fit` **únicamente en `X_train`** ([[fit-y-transform]]).

### Dónde mostrarlo
- **Notebook:** Celda 27 (Fase 4 — tabla de las 4 técnicas y consideraciones adicionales) y Celda 51 (código #30 — demostración práctica anti-fuga).
- **Informe:** Sección 3 (*Decisiones de preprocesamiento*, pág. 3, Tabla 3 + párrafo de prevención de fuga y desbalance).

### Código clave y líneas que te pueden señalar al azar
*(Evidencia ejecutable de prevención de fuga y desbalance — Celda 51 / código #30):*
```python
from sklearn.model_selection import train_test_split

X = pd.concat([pd.DataFrame(datos[columnas_numericas]), df_one_hot], axis=1)
y = datos["Legendary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

escalador_train = StandardScaler()
X_train[columnas_numericas] = escalador_train.fit_transform(X_train[columnas_numericas])
X_test[columnas_numericas] = escalador_train.transform(X_test[columnas_numericas])
```

| Línea | Qué hace | Por qué es crítica |
|---|---|---|
| `datos[columnas_numericas]` en `X` | Toma las 6 stats **sin escalar** todavía. | Si usáramos `df_escalado` (ya ajustado con los 800), habría [[fuga-de-informacion]]. |
| `stratify=y` | Mantiene exactamente **8.12 %** de legendarios en train `(640, 49)` y test `(160, 49)`. | Evita particiones desproporcionadas por azar en una clase minoritaria de solo 65 ejemplos. |
| `fit_transform(X_train[...])` vs `transform(X_test[...])` | Aprende $(\mu_{\text{train}}, \sigma_{\text{train}})$ solo en train y aplica esos mismos parámetros a test. | Regla de oro contra la fuga de información; en producción (1 Pokémon nuevo) es imposible hacer `fit`. |

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #30 — Forma correcta antes de entrenar: split estratificado sin fuga de información (Celda 51 del notebook)|GUIA_CODIGO — Celda #30]].)*

### Si te pide modificarlo en vivo / "¿Qué pasa si…?"
- **Cambiar `escalador_train.transform(X_test[...])` por `.fit_transform(X_test[...])`:** error metodológico grave (**fuga + desalineación de escala**): recalcula una media y desviación distinta para `X_test`, distorsionando lo que la red espera en inferencia.
- **Quitar `stratify=y`:** en un dataset con 8.12 % positivos, la proporción en test puede variar bruscamente por azar y volver inestable la evaluación.
- **Imputar una variable numérica con media vs mediana (si pregunta en general):** si una columna numérica faltante tiene fuerte asimetría/outliers (como `HP`), la **mediana** es más robusta que la **media**; en nuestro dataset ninguna numérica tiene nulos, solo la categórica `Type2` (donde se usa constante `"None"`).

---

## 5. Implementación correcta de Preprocesamiento en Weka (10 %)

### Qué responder y por qué
- **Por qué exportar primero a `.arff` (`salidas/pokemon_weka.arff`):** el CSV crudo tiene **BOM invisible** (rompe el nombre del primer atributo en [[weka|Weka]]) y celdas vacías `""` (Weka exige `?` para faltantes). Además, nombres como `Mr. Mime`, `Farfetch'd` o `Zygarde50% Forme` requieren comillas simples y escape de apóstrofos (`texto_arff`). `Generation` se declara a propósito como `numeric` para demostrar `NumericToNominal` en Weka.
- **Cadena exacta de 5 filtros en Weka Explorer** (`filters.unsupervised.attribute.*`):
  1. `Remove` (`attributeIndices = 1,2`) → elimina `Num` y `Name`. *(Ojo: tras esto los índices se recorren: `Type1=1`, `Type2=2`, `HP=3…Speed=8`, `Generation=9`, `Legendary=10`.)*
  2. `ReplaceMissingWithUserConstant` (`attributes = 2`, `nominalStringReplacementValue = None`) → imputa solo `Type2`.
  3. `NumericToNominal` (`attributeIndices = 9`) → convierte `Generation` de numérico a nominal.
  4. `Standardize` (por defecto) → estandariza Z-score **solo las 6 numéricas** (`HP…Speed`).
  5. `NominalToBinary` (`attributeIndices = 1,2,9`, `transformAllValues = False`) → aplica One-Hot dejando intacta la etiqueta `Legendary`.
- **Por qué `Standardize` va ANTES de `NominalToBinary`:** `Standardize` transforma *todos* los atributos numéricos presentes; si se ejecutara después del One-Hot, estandarizaría las 43 columnas binarias 0/1.
- **Verificación cuantitativa contra scikit-learn (Celda 57):**
  - El encabezado `@relation` de `salidas/pokemon_weka_preprocessed.arff` guarda automáticamente el historial exacto de los filtros aplicados (`Remove-R1,2` → `ReplaceMissingWithUserConstant-A2-NNone` → `NumericToNominal-R9` → `Standardize` → `NominalToBinary-R1,2,9`).
  - **43 One-Hot + `Legendary`:** diferencia máxima = **`0.0`** (idénticos bit a bit).
  - **6 numéricas sin corregir:** diferencia máxima = **`0.00455`**, porque Weka usa [[desviacion-estandar|desviación muestral]] ($\div (n-1)$) y `StandardScaler` usa **poblacional** ($\div n$).
  - **6 numéricas corrigiendo con $\sqrt{n/(n-1)} = \sqrt{800/799} \approx 1.0006256$:** la diferencia cae a **`4.99e-7`**, atribuible únicamente a que Weka exporta con **6 decimales**.

### Dónde mostrarlo
- **Notebook:** Celda 53 (código #31, generador ARFF), Celda 54 (tabla de filtros + capturas `imagenes/weka_resultado_inicio.png` y `imagenes/weka_resultado_final.png` con 50 atributos y 800 instancias), Celdas 55–57 (códigos #32–#34, lectura y verificación contra sklearn) y Celda 58 (lectura de resultados).
- **Archivos:** `salidas/pokemon_weka.arff` y `salidas/pokemon_weka_preprocessed.arff`.
- **Informe:** Sección 4 (viñeta Weka, Tabla 4 y Figura 3 con `informe/figuras/weka_resultado_inicio.png`, págs. 3–4).

### Código clave y líneas que te pueden señalar al azar
*Celda 53 (código #31, extracto sustantivo) — Generación de ARFF:*
```python
def texto_arff(texto):
    texto = texto.replace("\\", "\\\\")
    texto = texto.replace("'", "\\'")
    return "'" + texto + "'"

tipos = sorted(df["Type1"].unique())
lista_tipos = ",".join(tipos)
...
for fila in filas:
    tipo2 = fila["Type2"]
    if tipo2 == "":
        tipo2 = "?"
    valores = [fila["Num"], texto_arff(fila["Name"]), fila["Type1"], tipo2]
```
*Celdas 55, 56 y 57 (códigos #32–#34, bloques críticos) — Parser ARFF, alineación y corrección $n$ vs $n-1$:*
```python
for linea in archivo:
    linea = linea.strip()
    if linea == "":
        continue
    if linea.startswith("@attribute"):
        partes = linea.split(" ")
        nombres_weka.append(partes[1])
    elif linea.startswith("@data"):
        en_datos = True
    elif en_datos:
        filas_weka.append(linea.split(","))
```
```python
for nombre in df_weka.columns:
    nuevos_nombres.append(nombre.replace("=", "_"))
df_weka.columns = nuevos_nombres

df_weka["Legendary"] = df_weka["Legendary"].replace({"FALSE": "0", "TRUE": "1"})
df_weka = df_weka.astype(float)
df_weka = df_weka[df_sklearn.columns]
```
```python
factor = math.sqrt(n / (n - 1))
diferencia_corregida = (df_weka[columnas_numericas] * factor - df_sklearn[columnas_numericas]).abs().max().max()
```

| Línea | Qué hace | Por qué es crítica |
|---|---|---|
| `texto_arff(texto)` | Escapa `\` y `'` y rodea el nombre con comillas simples. | Sin esto, nombres como `Farfetch'd` o `Mr. Mime` causan error de sintaxis al abrir el ARFF en Weka. |
| `if tipo2 == "": tipo2 = "?"` | Convierte vacíos del CSV en el marcador oficial de faltantes de Weka. | Sin `?`, Weka falla al leer o no detecta los 386 nulos en `ReplaceMissingWithUserConstant`. |
| `if linea == "": continue` | Salta líneas vacías del ARFF. | Sin esto, una línea en blanco tras `@data` agregaría una fila 801 corrupta (`[""]`). |
| `replace("=", "_")` y `df_weka[df_sklearn.columns]` | Homologa `Type1=Bug` → `Type1_Bug` y reordena las 50 columnas igual que sklearn. | Weka deja los One-Hot donde estaba cada atributo original y usa `=` como separador. |
| `factor = math.sqrt(n / (n - 1))` | Compensa $s_{n-1} = \sigma_n \sqrt{n/(n-1)}$ multiplicando los Z-scores de Weka. | Demuestra matemáticamente que Weka y sklearn aplican el mismo preprocesamiento (error cae de `4.55e-3` a `4.99e-7`). |

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #31 — Generar el archivo ARFF para Weka (Celda 53 del notebook)|GUIA_CODIGO — Celdas #31 a #34]].)*

### Si te pide modificarlo en vivo / "¿Qué pasa si…?"
- **Dejar `attributes` por defecto en `ReplaceMissingWithUserConstant`:** Weka añade la categoría `None` a **todos** los nominales → crea una columna basura `Type1=None` llena de ceros y convierte `Legendary` en 3 clases (`{None, FALSE, TRUE}`), generando 51+ atributos. Solución: limitar siempre a `attributes = 2`.
- **Aplicar `NominalToBinary` con `first-last` y `transformAllValues = True`:** parte la etiqueta en dos columnas (`Legendary=FALSE` y `Legendary=TRUE`, 51 atributos). Solución: **Undo** y fijar `attributeIndices = 1,2,9` con `transformAllValues = False`.
- **Invertir el orden y poner `NominalToBinary` antes de `Standardize`:** `Standardize` estandariza las 43 columnas binarias 0/1 convirtiéndolas en decimales Z-score.
- **Invertir el factor a `math.sqrt((n - 1) / n)` en Celda 57:** duplica la discrepancia (~`0.0091`) en lugar de cancelarla, porque $s_{n-1} > \sigma_n \implies |z_{\text{weka}}| < |z_{\text{sklearn}}|$ y hay que multiplicar por un factor $> 1$.
- **Intercambiar `replace({"FALSE":"0","TRUE":"1"})` y `astype(float)` en Celda 56:** lanza `ValueError: could not convert string to float: 'FALSE'`.

---

## 6. Implementación correcta de Preprocesamiento sin Scikit-learn (10 %)

### Qué responder y por qué
- **Qué significa "nativo":** implementado con **solo librería estándar de Python** (`csv` y `math`), sin `pandas`, `numpy` ni `scikit-learn`. Los datos viven como una **lista de diccionarios** (800 diccionarios, uno por Pokémon).
- **Flujo exacto de las 4 técnicas a mano:**
  1. **Lectura (`csv.DictReader`):** todo entra como texto (`"45"`, `"TRUE"`, `""`). Se preserva `filas` intacta (porque luego la usa la exportación ARFF en Celda 53).
  2. **Técnica 1 (Eliminar IDs):** copia cada diccionario a `filas_limpias` excluyendo `"Num"` y `"Name"` (12 → 10 columnas).
  3. **Técnica 2 (Imputar `Type2`):** reemplaza `""` por `"None"` y cuenta **386** imputaciones (coincide con el EDA).
  4. **Técnica 3 (Etiqueta 0/1 + One-Hot):** pasa `"TRUE"`→`1`, `"FALSE"`→`0`. En **Paso A** (equivale a `.fit()`) encuentra valores únicos de `Type1` (18), `Type2` (19) y `Generation` (6) y los ordena alfabéticamente con `.sort()` para igualar el orden de `OneHotEncoder`. En **Paso B** (equivale a `.transform()`) convierte las 6 stats a `float`, crea las 43 columnas `columna + "_" + categoria` con `1`/`0`, y añade `Legendary` al final → **50 columnas**.
  5. **Técnica 4 (Z-score a mano):** calcula $\mu = \frac{1}{n}\sum x_i$ y desviación **poblacional** $\sigma = \sqrt{\frac{1}{n}\sum (x_i-\mu)^2}$ (dividiendo entre `n` para igualar exactamente a `StandardScaler`), guarda `medias` y `desviaciones` en diccionarios, aplica $z=(x-\mu)/\sigma$ y comprueba que todas las medias nuevas sean `0.0` (o `-0.0` por punto flotante).
- **Verificación contra scikit-learn (Celda 49):** mismas 50 columnas en el mismo orden (`True`) y diferencia máxima = **`5.33e-15`** (error mínimo de punto flotante IEEE-754 → matemáticamente idénticos).

### Dónde mostrarlo
- **Notebook:** Celdas 29–41 (códigos #15–#23) y verificación en Celda 49 (código #29).
- **Salida generada:** `salidas/pokemon_preprocesado_nativo.csv` (`800 × 50`).
- **Informe:** Sección 4 (viñeta Python nativo + Tabla 4, pág. 3).

### Código clave y líneas que te pueden señalar al azar
*Celdas 29, 31, 33 y 35 (códigos #15–#18, bloques clave) — Lectura, eliminación, imputación y etiqueta:*
```python
filas = []
archivo = open("PokemonData.csv", "r", encoding="utf-8-sig")
lector = csv.DictReader(archivo)
for fila in lector:
    filas.append(fila)
archivo.close()
```
```python
columnas_a_eliminar = ["Num", "Name"]
filas_limpias = []
for fila in filas:
    nueva_fila = {}
    for columna in fila:
        if columna not in columnas_a_eliminar:
            nueva_fila[columna] = fila[columna]
    filas_limpias.append(nueva_fila)
```
```python
cantidad_imputados = 0
for fila in filas_limpias:
    if fila["Type2"] == "":
        fila["Type2"] = "None"
        cantidad_imputados = cantidad_imputados + 1
```
```python
for fila in filas_limpias:
    if fila["Legendary"] == "TRUE":
        fila["Legendary"] = 1
    else:
        fila["Legendary"] = 0
```
*Celdas 36 y 37 (códigos #19–#20) — One-Hot manual (fit + transform):*
```python
columnas_categoricas = ["Type1", "Type2", "Generation"]
categorias = {}
for columna in columnas_categoricas:
    valores_unicos = []
    for fila in filas_limpias:
        valor = fila[columna]
        if valor not in valores_unicos:
            valores_unicos.append(valor)
    valores_unicos.sort()
    categorias[columna] = valores_unicos
```
```python
filas_codificadas = []
for fila in filas_limpias:
    nueva_fila = {}
    for columna in columnas_numericas:
        nueva_fila[columna] = float(fila[columna])
    for columna in columnas_categoricas:
        for categoria in categorias[columna]:
            nombre_columna = columna + "_" + categoria
            if fila[columna] == categoria:
                nueva_fila[nombre_columna] = 1
            else:
                nueva_fila[nombre_columna] = 0
    nueva_fila["Legendary"] = fila["Legendary"]
    filas_codificadas.append(nueva_fila)
```
*Celdas 39, 40 y 41 (códigos #21–#23, extracto) — Z-score manual y guardado:*
```python
n = len(filas_codificadas)
medias = {}
desviaciones = {}
for columna in columnas_numericas:
    suma = 0
    for fila in filas_codificadas:
        suma = suma + fila[columna]
    media = suma / n

    suma_cuadrados = 0
    for fila in filas_codificadas:
        suma_cuadrados = suma_cuadrados + (fila[columna] - media) ** 2
    desviacion = math.sqrt(suma_cuadrados / n)

    medias[columna] = media
    desviaciones[columna] = desviacion
```
```python
for fila in filas_codificadas:
    for columna in columnas_numericas:
        fila[columna] = (fila[columna] - medias[columna]) / desviaciones[columna]
```
```python
archivo = open("salidas/pokemon_preprocesado_nativo.csv", "w", encoding="utf-8", newline="")
escritor = csv.DictWriter(archivo, fieldnames=nombres_columnas)
escritor.writeheader()
```

| Línea | Qué hace | Por qué es crítica |
|---|---|---|
| `filas_limpias = []` (copia nueva) | No muta `filas`. | Preserva `filas` con `Num` y `Name` intactos para exportar `pokemon_weka.arff` en Celda 53. |
| `if fila["Type2"] == "":` | Detecta celdas vacías tal como las lee `csv.DictReader`. | `DictReader` entrega `""`, nunca `None` ni `NaN`. |
| `valores_unicos.sort()` | Ordena alfabéticamente las categorías. | Garantiza el mismo orden de columnas que `OneHotEncoder` de sklearn. |
| `float(fila[columna])` | Convierte texto `"45"` a número `45.0`. | Sin esto, sumar en Z-score falla con `TypeError`. |
| `math.sqrt(suma_cuadrados / n)` | Desviación estándar **poblacional** (`ddof=0`). | Coincide con `StandardScaler`; usar `n - 1` (`ddof=1`) igualaría a Weka y diferiría `~0.00455` de sklearn. |
| `newline=""` en `open(..., "w")` | Evita doble salto de línea `\r\r\n` en Windows con el módulo `csv`. | Sin esto, el CSV guardado tendría una fila en blanco entre cada Pokémon. |

*(Detalle completo línea por línea en [[practica1/GUIA_CODIGO#Celda de código #15 — Lectura del CSV en Python nativo (Celda 29 del notebook)|GUIA_CODIGO — Celdas #15 a #23]].)*

### Si te pide modificarlo en vivo / "¿Qué pasa si…?"
- **Cambiar `suma_cuadrados / n` por `suma_cuadrados / (n - 1)` (`ddof=0` → `ddof=1`):** calcula la desviación muestral; en Celda 49 la diferencia contra sklearn sube de `5.33e-15` a `~0.00455` (pero pasa a coincidir con Weka sin corrección).
- **Cambiar `if fila["Type2"] == "":` por `is None`:** fallo silencioso → imputa `0` filas y genera una columna rota `"Type2_"`.
- **Poner `fila["Type2"] = None` (sin comillas) en vez de `"None"`:** falla en `valores_unicos.sort()` con `TypeError` (no puede comparar `NoneType` con `str`).
- **Ejecutar Celda 35 (`Legendary` → 0/1) dos veces seguidas:** la segunda vez `1 == "TRUE"` es `False` y **sobrescribe todos los legendarios con `0`**. Solución si pide hacerla idempotente: `if fila["Legendary"] in ("TRUE", 1):`.
- **Quitar `valores_unicos.sort()` en Celda 36:** las columnas salen en orden de aparición (`Grass`, `Fire`…); `mismas_columnas` en Celda 49 da `False`.
- **Quitar paréntesis en `(fila[columna] - medias[columna]) / desviaciones[columna]`:** calcula $x - \mu/\sigma$ por precedencia; la verificación de media `~0` en la misma celda delata el error al instante.

---

## 7. Implementación correcta de Preprocesamiento con Scikit-learn (10 %)

### Qué responder y por qué
- **Patrón central:** [[fit-y-transform]] de scikit-learn (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`), recargando el CSV en una variable nueva (`datos`) para dejar intacto `df`.
- **Correspondencia 1 a 1 con las 4 técnicas:**
  1. `datos = datos.drop(columns=["Num", "Name"])` → elimina IDs.
  2. `SimpleImputer(strategy="constant", fill_value="None")` sobre `datos[["Type2"]]` (2D) → 0 faltantes.
  3. `datos["Generation"] = datos["Generation"].astype(str)` + `OneHotEncoder(sparse_output=False, dtype=int)` → **43 columnas** (`get_feature_names_out`), más `datos["Legendary"].astype(int)` → `0/1`.
  4. `StandardScaler()` sobre `datos[columnas_numericas]` → aprende `.mean_` y `.scale_` (poblacional, $\div n$), idénticas al nativo (`[69.259, 79.001, 73.842, 72.82, 71.902, 68.278]` y `[25.519, 32.437, 31.164, 32.702, 27.812, 29.042]`).
  5. `pd.concat([df_escalado, df_one_hot, datos[["Legendary"]]], axis=1)` → **`(800, 50)`**, guardado con `index=False` en `salidas/pokemon_preprocesado_sklearn.csv`.
- **Verificación y flujo anti-fuga:**
  - Celda 49 (código #29): `mismas_columnas = True`, `diferencia_maxima = 5.329e-15`.
  - Celda 51 (código #30): flujo listo para entrenar con `train_test_split(..., test_size=0.2, stratify=y, random_state=42)` + `fit_transform` solo en `X_train` y `transform` en `X_test`.

### Dónde mostrarlo
- **Notebook:** Celdas 43–47 (códigos #24–#28), verificación en Celda 49 (código #29) y flujo anti-fuga en Celda 51 (código #30).
- **Salida generada:** `salidas/pokemon_preprocesado_sklearn.csv` (`800 × 50`).
- **Informe:** Sección 3 (párrafo anti-fuga) y Sección 4 (viñeta scikit-learn + Tabla 4, pág. 3).

### Código clave y líneas que te pueden señalar al azar
*Celdas 44, 45, 46, 47 y 49 (códigos #25–#29):*
```python
datos = datos.drop(columns=["Num", "Name"])

imputador = SimpleImputer(strategy="constant", fill_value="None")
datos[["Type2"]] = imputador.fit_transform(datos[["Type2"]])
```
```python
datos["Generation"] = datos["Generation"].astype(str)

codificador = OneHotEncoder(sparse_output=False, dtype=int)
matriz_one_hot = codificador.fit_transform(datos[columnas_categoricas])
nombres_one_hot = codificador.get_feature_names_out(columnas_categoricas)
df_one_hot = pd.DataFrame(matriz_one_hot, columns=nombres_one_hot)

datos["Legendary"] = datos["Legendary"].astype(int)
```
```python
escalador = StandardScaler()
matriz_escalada = escalador.fit_transform(datos[columnas_numericas])
df_escalado = pd.DataFrame(matriz_escalada, columns=columnas_numericas)
```
```python
df_sklearn = pd.concat([df_escalado, df_one_hot, datos[["Legendary"]]], axis=1)
df_sklearn.to_csv("salidas/pokemon_preprocesado_sklearn.csv", index=False)
```
```python
df_nativo = pd.read_csv("salidas/pokemon_preprocesado_nativo.csv")
mismas_columnas = list(df_nativo.columns) == list(df_sklearn.columns)
diferencia_maxima = (df_nativo - df_sklearn).abs().max().max()
```

| Línea | Qué hace | Por qué es crítica |
|---|---|---|
| `datos[["Type2"]]` (doble corchete) | Devuelve un `DataFrame` 2D `(800, 1)`. | Todos los transformadores de sklearn exigen entrada 2D; un solo corchete (`Series` 1D) lanza `ValueError`. |
| `datos["Generation"].astype(str)` | Pasa `1..6` a `"1".."6"`. | Garantiza nombres `"Generation_1"` consistentes con Python nativo y evita interpretarlo como numérico. |
| `OneHotEncoder(sparse_output=False, dtype=int)` | Devuelve array denso de enteros `0`/`1`. | Por defecto `sparse_output=True` entrega una matriz dispersa CSR que falla al pasarse directa a `pd.DataFrame(...)`. |
| `escalador.mean_` / `escalador.scale_` | Atributos aprendidos tras `fit` (convención `_` final). | Confirman numéricamente coincidencia al tercer decimal con Python nativo. |
| `pd.concat([...], axis=1)` y `index=False` | Pega bloques lado a lado (`800 × 50`) y guarda sin columna extra `Unnamed: 0`. | `axis=0` apilaría 2400 filas llenas de `NaN`; sin `index=False` se guardarían 51 columnas. |
| `(df_nativo - df_sklearn).abs().max().max()` | Valor absoluto de diferencias → máximo por columna → máximo global. | Sin `.abs()` las diferencias negativas se esconderían; el segundo `.max()` reduce las 50 columnas a 1 escalar (`5.33e-15`). |

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #24 — Imports de scikit-learn y carga limpia del dataset (Celda 43 del notebook)|GUIA_CODIGO — Celdas #24 a #29]].)*

### Si te pide modificarlo en vivo / "¿Qué pasa si…?"
- **Quitar doble corchete `datos[["Type2"]]` → `datos["Type2"]`:** lanza inmediatamente `ValueError: Expected 2D array, got 1D array instead`.
- **Cambiar `strategy="constant", fill_value="None"` por `strategy="most_frequent"`:** imputa `"Flying"` en los 386 Pokémon de un solo tipo (error conceptual grave).
- **Agregar `drop="first"` en `OneHotEncoder(...)`:** elimina la primera categoría de cada variable (`Type1_Bug`, `Type2_Bug`, `Generation_1`), bajando de 43 a **40 columnas** (total 47). Útil en regresión lineal para evitar multicolinealidad exacta, pero innecesario en redes neuronales y rompería la comparación 1 a 1 con nativo y Weka.
- **Si aparece una categoría nueva en test (ej. `"Generation_7"`):** `OneHotEncoder` por defecto usa `handle_unknown="error"` y falla; en producción/pipelines se agrega `handle_unknown="ignore"`.
- **Cambiar `StandardScaler()` por `MinMaxScaler()`:** comprime a `[0, 1]`, pero los outliers reales (Blissey 255 HP, Shuckle 230 Def) aplastan a la mayoría de Pokémon en una franja angosta.
- **Quitar `sparse_output=False`:** `pd.DataFrame(matriz_one_hot, ...)` falla salvo que añadas `.toarray()`.

---

## 8. Informe detallado (20 %)

### Qué responder y por qué
El informe (`informe/informe_practica1.pdf`, compilado desde `informe/informe_practica1.tex`, 4 páginas) sintetiza de manera autocontenida **toda la práctica** con cifras verificadas, tablas técnicas, figuras de soporte y conclusiones trazables al notebook:

| Sección del informe | Qué contiene exactamente | Evidencia visual / tabulada |
|---|---|---|
| **Encabezado** | Referencia al notebook local y URL de Kaggle (`abcsds/pokemon`). | Enlace directo |
| **Sec. 1 — Selección y tipo de aprendizaje** | Justificación del dataset (800×12, tabular mixto, desbalance 8.1 %, potencial MLP/CNN y limitación honesta de tamaño) + justificación de clasificación binaria supervisada frente a no supervisado. | Texto técnico conciso |
| **Sec. 2 — Exploración y descripción técnica** | Explicación de *base stats* (1 byte, 1–255), fórmula real de combate, umbrales BST (580–680 legendarios), caracterización de las 12 columnas, análisis de outliers (conservados), correlación (0.02–0.51), separación por clase y candidatas a etiqueta. | **Tabla 1** (12 cols), **Tabla 2** (stats + IQR + asimetría + medias por clase), **Fig. 1** (desbalance + correlación), **Fig. 2** (boxplot) |
| **Sec. 3 — Decisiones de preprocesamiento** | Las 4 técnicas con evidencia y justificación + prevención de fuga de información con `train_test_split` estratificado (640/160, 8.12 % en ambos). | **Tabla 3** (4 técnicas) |
| **Sec. 4 — Implementación comparativa y verificación** | Resumen técnico de Python nativo, scikit-learn y cadena de 5 filtros de Weka + validación cuantitativa cruzada entre los 3 entornos. | **Tabla 4** (`5.33e-15` nativo vs sklearn; `0.0` / `4.55e-3` / `4.99e-7` Weka vs sklearn) + **Fig. 3** (captura Weka Explorer, `HP` $\mu=0, \sigma=1$, rango `-2.673` a `7.274`) |
| **Sec. 5 — Conclusiones** | 4 conclusiones cuantitativas cerrando el problema, hallazgos del EDA, equivalencia demostrada de las 3 herramientas y matriz final `800 × 50` lista para MLP. | Coincide con Celda 59 del notebook |

### Dónde mostrarlo
- **PDF entregable:** `informe/informe_practica1.pdf` (fuente: `informe/informe_practica1.tex`, figuras en `informe/figuras/`).
- **Cierre equivalente en notebook:** Celda 58 (lectura comparativa) y Celda 59 (Conclusiones).

### Código clave / verificación que respalda la Tabla 4 del informe
*Celda 49 (código #29) y Celda 57 (código #34):*
- Nativo vs scikit-learn → `mismas_columnas = True`, `diferencia_maxima = 5.329070518200751e-15`.
- Weka vs scikit-learn → `diferencia_one_hot = 0.0`, `diferencia_numericas = 0.004550533942031976`, `diferencia_corregida = 4.99042081880674e-07`.

*(Si el docente pide abrir una figura o comprobar un número del informe contra el notebook, usa el [[#Mapa rápido: "¿Dónde haces X?"]] arriba para saltar directo a la celda.)*

### Si te pide modificarlo en vivo / "¿Qué pasa si…?"
- **Si detecta diferencia entre la DE de `df.describe()` (Celda 8: `HP std = 25.535`) y la de Tabla 2 / Celda 39 / Celda 46 (`25.519`):** explicar que `pandas.describe()` usa desviación **muestral** ($n-1$, `ddof=1`), mientras que `StandardScaler`, nuestro código nativo y la columna `DE (n)` de la Tabla 2 usan desviación **poblacional** ($n$, `ddof=0`).
- **Si pregunta por qué el informe tiene `800 × 50` pero en la sección anti-fuga dice `(640, 49)` y `(160, 49)`:** porque `50` incluye las 49 características de entrada (`X`) **más** la columna etiqueta `Legendary` (`y`); al separar `X` e `y` para entrenar, `X` tiene 49 columnas y `y` va aparte.

---

## Banco rápido de preguntas trampa

1. **¿Por qué no borraste las 386 filas con `Type2` vacío ni las imputaste con la moda?**
   Borrar perdería **48.25 %** del dataset, e imputar con la moda inventaría que 386 Pokémon de un solo tipo son `"Flying"`. Es un faltante **estructural** → se imputa con la constante `"None"`.
2. **¿Por qué eliminaste la columna `Num` pero NO las 79 filas con `Num` repetido?**
   Esas 79 filas no son duplicados erróneos, son formas Mega y alternativas con estadísticas distintas (ej. `Num == 3`: Venusaur y Mega Venusaur). `Num` se elimina como **columna** porque es un ID que además filtra el orden de Pokédex/generación.
3. **Si detectaste outliers con IQR (Blissey 255 HP, Shuckle 230 Def), ¿por qué los dejaste y por qué Z-score en vez de Min-Max?**
   Son Pokémon reales y muchos outliers son legendarios (la clase minoritaria que queremos detectar). Se elige **Z-score** porque [[normalizacion-min-max|Min-Max]] usaría el máximo extremo (255) y aplastaría al resto de Pokémon en una franja angosta.
4. **Si `Generation` ya tiene números del 1 al 6, ¿por qué le aplicaste One-Hot?**
   Es una variable **categórica nominal** disfrazada de entero: la Generación 6 no vale el doble que la 3. Con One-Hot la red aprende pesos independientes por generación sin asumir relación lineal.
5. **¿Por qué en Weka aplicaste `Standardize` ANTES que `NominalToBinary` y limitaste `ReplaceMissingWithUserConstant` a `attributes = 2`?**
   `Standardize` escala todos los atributos numéricos presentes; si va después del One-Hot, arruina las 43 columnas binarias 0/1. Y sin `attributes = 2`, Weka agrega `None` a todos los nominales (creando `Type1=None` y volviendo `Legendary` de 3 clases).
6. **¿Por qué Python nativo vs sklearn dio `5.33e-15`, mientras Weka vs sklearn dio `0.00455` y luego `4.99e-7`?**
   `5.33e-15` es solo precisión de punto flotante IEEE-754 (son idénticos). Weka difería en `0.00455` porque usa desviación **muestral** ($n-1$) y sklearn **poblacional** ($n$); al multiplicar Weka por $\sqrt{800/799}$, el residuo `4.99e-7` es solo el redondeo a 6 decimales del archivo ARFF.
7. **Si ya estandarizaste los 800 datos en 5.1/5.2/5.5, ¿no hay fuga de información?**
   En 5.1, 5.2 y 5.5 se aplica sobre los 800 registros **solo para comparar exactamente las tres implementaciones**. En la Celda 51 (5.4) se muestra el flujo obligatorio antes de entrenar: `train_test_split(..., stratify=y)` primero, `fit_transform` solo en `X_train` y `transform` en `X_test`.
8. **¿Por qué `y_train.mean() * 100` devuelve el porcentaje de legendarios y por qué `datos[["Type2"]]` lleva doble corchete?**
   Como `y_train` es binario (`0`/`1`), su media aritmética es exactamente la proporción de `1`s (`0.08125` → 8.12 %). Y `datos[["Type2"]]` entrega un DataFrame 2D `(800, 1)`, que es el formato que exige `SimpleImputer` (un corchete sería una `Series` 1D y da `ValueError`).
