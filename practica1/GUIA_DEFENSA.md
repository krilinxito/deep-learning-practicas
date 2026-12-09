---
titulo: Guía de defensa y revisión — Práctica 1
tags: [practica, guia, defensa, revision]
categoria: practica
practica: practica1
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, tipos-de-variables, valores-faltantes, one-hot-encoding, estandarizacion-z-score, normalizacion-min-max, outliers, media, desviacion-estandar, mediana-y-cuartiles, asimetria, distribucion-normal, correlacion-de-pearson, histograma-y-boxplot, train-test-split, fuga-de-informacion, fit-y-transform, sobreajuste, red-neuronal, mlp, funciones-de-activacion, descenso-del-gradiente, cnn, weka]
---

# Guía de defensa y revisión — Práctica 1 (Pokémon)

**Referencias directas:** [[practica1/GUIA_DUMMIES|Guía conceptual completa]] · [[practica1/GUIA_CODIGO|Guía línea por línea completa]] · `practica1_pokemon.ipynb` · `informe/informe_practica1.pdf`

> [!NOTE] Cómo estudiar esta guía (sin memorizar)
> Cubre los **8 criterios de la Práctica 1** en el orden exacto de la rúbrica, pero explicando primero la lógica en cristiano para que puedas reconstruir cualquier respuesta razonando en voz alta.

---

## La película completa en 1 minuto (para no memorizar nada)

Si tuvieras que contarle toda la Práctica 1 a un amigo en un ascensor:
1. **El problema:** tenemos una tabla de **800 Pokémon** con sus 6 estadísticas de combate, sus tipos y su generación, y queremos preparar los datos para que una [[red-neuronal]] aprenda a responder: **¿este Pokémon es `Legendary` o no?** ([[aprendizaje-supervisado|supervisado]], [[clasificacion|clasificación binaria]]).
2. **Qué nos dijo mirar los datos (EDA):**
   - Hay muy pocos legendarios (**65 de 800 = 8.12 %**), pero sus estadísticas son claramente más altas (+25 a +54 puntos en promedio).
   - Casi la mitad (**386 = 48.25 %**) tiene `Type2` vacío porque simplemente son Pokémon de un solo tipo (no es un dato roto).
   - Hay valores extremos reales (como Blissey con 255 HP o Shuckle con 230 Defense), y muchos extremos son justamente legendarios/Megas → **no se borran**.
   - `Num` se repite 79 veces por las formas Mega (no son errores), y `Num`/`Name` son solo etiquetas de identificación.
3. **Las 4 limpiezas que caen por sentido común:** una red neuronal solo come **números**, **sin huecos**, **sin órdenes inventados** y **en escalas parecidas**. Por eso:
   - Quitamos `Num` y `Name` (si no, memorizaría nombres/números de Pokédex).
   - Rellenamos `Type2` vacío con `"None"` (significa "sin segundo tipo").
   - Pasamos `Type1`, `Type2` y `Generation` a [[one-hot-encoding|One-Hot]] (`0/1`) y `Legendary` a `0/1` (para no inventar que Generación 6 vale el doble que Generación 3).
   - Escalamos las 6 stats con [[estandarizacion-z-score|Z-score]] (y no Min-Max, para que Blissey con 255 HP no aplaste al resto).
4. **La prueba de fuego:** hicimos exactamente esas 4 limpiezas en **3 herramientas** (Python puro a mano, scikit-learn y Weka) y demostramos numéricamente que producen la misma tabla `800 × 50` (solo difiere Weka en un pelito por dividir entre $n-1$ en vez de $n$, que comprobamos y corregimos). Y al final mostramos la regla de oro antes de entrenar: **primero separar train/test estratificado, y luego ajustar el escalador solo con train** (cero [[fuga-de-informacion]]).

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

### La idea en cristiano
Elegimos el dataset de Pokémon porque es un **gimnasio completo en chiquito**: tiene números, texto, huecos reales (`Type2`), valores extremos reales y desbalance de clases. Eso nos permite practicar todas las técnicas de limpieza sin inventar problemas falsos. Además, somos honestos: con solo 800 filas una red neuronal es un poco "matar moscas a cañonazos", pero el preprocesamiento que requiere es exactamente el mismo que el de un proyecto grande.

> [!TIP] Cómo deducirlo si te quedas en blanco
> Pregúntate *"¿qué tiene este CSV que lo hace buen ejemplo para practicar preprocesamiento?"* → tiene **números + categorías + faltantes + desbalance + una pregunta clara (`Legendary`)**.

### Qué responder con tus datos reales
- **Dataset y enlace:** *Pokémon with Stats* en Kaggle — `https://www.kaggle.com/datasets/abcsds/pokemon` (versión modificada del repositorio *Exploring-Data*, archivo `PokemonData.csv`).
- **Tamaño y cambios frente al Kaggle original:** **800 filas × 12 columnas** (generaciones 1 a 6, incluidas formas Mega y alternativas). Frente al original, se limpiaron nombres (`#` → `Num`, `Sp. Atk` → `SpAtk`, `Sp. Def` → `SpDef`) y se quitó `Total` porque era literalmente la suma exacta de las otras 6 estadísticas (información duplicada / multicolinealidad perfecta).
- **Por qué encaja y cuál es su límite honesto:** permite entrenar una [[mlp|MLP]] (y hasta combinarlo luego con *sprites* en una [[cnn|CNN]]), aunque con **800 muestras** en la vida real un árbol clásico suele empatar o ganar.

### Dónde mostrarlo
- **Notebook:** Celda 3 (Fase 1) y Celda 6 (código #2, dimensiones `(800, 12)` y primeras filas).
- **Informe:** Sección 1 (*Selección del dataset y tipo de aprendizaje*, pág. 1) y cabecera con el enlace a Kaggle.

### Código clave explicado sin jerga
*Celda 6 del notebook (código #2):*
```python
df = pd.read_csv("PokemonData.csv", encoding="utf-8-sig")
print("Filas y columnas:", df.shape)
df.head()
```
- `encoding="utf-8-sig"`: algunos archivos guardados desde Excel/Windows traen una marca invisible de 3 bytes al principio llamada **BOM** (`\ufeff`). Sin `-sig`, la primera columna no se llamaría `"Num"` sino `"\ufeffNum"` y cualquier `df["Num"]` se rompería.
- `df.shape`: sin paréntesis porque es un dato guardado del DataFrame; confirma `(800, 12)`.

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #2 — Carga del dataset y primer vistazo (Celda 6 del notebook)|GUIA_CODIGO — Celda #2]].)*

### ¿Qué pasa si cambiamos esto en vivo?
- **Quitar `-sig` y dejar `encoding="utf-8"`:** como el archivo sí tiene BOM, la columna 1 queda contaminada (`"\ufeffNum"`). En Pandas lanza `KeyError: 'Num'` (Celdas 12 y 44); en Python nativo (Celda 31) es todavía más traicionero: falla en silencio y **no elimina `Num`** porque `"\ufeffNum" != "Num"`.
- **Si preguntan dónde está la columna `Total` de Kaggle:** *"Se quitó a propósito porque es la suma exacta de `HP + Attack + Defense + SpAtk + SpDef + Speed`; no aporta información nueva y crea redundancia lineal perfecta."*

---

## 2. Análisis y Justificación del Tipo de Aprendizaje (10 %)

### La idea en cristiano
Para elegir el tipo de aprendizaje solo hay que hacerse **dos preguntas de sentido común**:
1. **¿Tengo la columna con la respuesta correcta?** Sí (`Legendary`) → [[aprendizaje-supervisado|Supervisado]].
2. **¿La respuesta es una categoría o un número continuo?** Es sí/no (`False`/`True`) → [[clasificacion|Clasificación binaria]] (no [[regresion]]).

> [!TIP] Cómo deducirlo si te quedas en blanco
> Etiqueta presente = supervisado. Etiqueta de sí/no = clasificación binaria. Y para probar que sí se puede predecir, miras si los legendarios tienen estadísticas distintas a los normales (¡y les sacan +25 a +54 puntos en todas!).

### Qué responder con tus datos reales
- **Tipo elegido:** [[aprendizaje-supervisado|Aprendizaje Supervisado]] → [[clasificacion|Clasificación binaria]] sobre `Legendary` (`0` = no legendario, `1` = legendario).
- **Por qué no [[aprendizaje-no-supervisado|no supervisado]]:** agrupar Pokémon por perfil (*clustering*) solo sirve como exploración extra, pero desperdiciaría una etiqueta real que ya responde una pregunta útil.
- **Evidencia real:** hay **735 no legendarios (91.88 %)** y **65 legendarios (8.12 %)** ([[desbalance-de-clases]]), y los legendarios superan a los normales entre **+25.5 y +53.7 puntos** en las 6 estadísticas (ej. `SpAtk`: 122.2 vs 68.5; `Attack`: 116.7 vs 75.7).

### Dónde mostrarlo
- **Notebook:** Celda 4 (Fase 2), Celda 14 (código #7, conteo de `Legendary`) y Celda 22 (código #12, medias por clase).
- **Informe:** Sección 1 (último párrafo, pág. 1) y Tabla 2 (medias No leg. vs Leg., pág. 2).

### Código clave explicado sin jerga
*Celda 14 (código #7) y Celda 22 (código #12):*
```python
conteo = df["Legendary"].value_counts()
total = len(df)
print("No legendarios:", conteo[False], "->", round(conteo[False] / total * 100, 2), "%")
print("Legendarios   :", conteo[True], "->", round(conteo[True] / total * 100, 2), "%")
```
```python
df.groupby("Legendary")[columnas_numericas].mean().round(1)
```
- `value_counts()` destapa el desbalance: un modelo tonto que siempre diga `False` sacaría **91.88 % de accuracy** sin haber aprendido nada.
- `groupby("Legendary")[columnas_numericas].mean()` separa la tabla en dos grupos (`False` y `True`) y promedia las 6 estadísticas para probar que hay señal real (`HP` 67.2 vs 92.7; `SpAtk` 68.5 vs 122.2).

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #7 — Distribución de la clase `Legendary` (Celda 14 del notebook)|GUIA_CODIGO — Celdas #7 y #12]].)*

### ¿Qué pasa si cambiamos esto en vivo?
- **Cambiar `.mean()` por `.median()` (Celda 22):** usa la [[mediana-y-cuartiles|mediana]] (el valor del medio, inmune a extremos como Blissey 255 HP) y sigue confirmando la brecha clara entre clases.
- **Quitar `[columnas_numericas]` en `groupby("Legendary").mean()`:** Pandas 2.x lanza `TypeError` porque no se puede promediar texto (`Name`, `Type1`, `Type2`).
- **Poner `value_counts(normalize=True)` en Celda 14:** ya devuelve proporciones (`0.91875`, `0.08125`); si además dejas `/ total`, dividirías entre 800 dos veces.

---

## 3. Descripción detallada del dataset e Identificación de Candidatas a Clase (10 %)

### La idea en cristiano
Antes de tocar los datos hay que conocerlos como si fueras un mecánico revisando un auto:
- **¿De dónde salen los números?** Las 6 stats son *base stats* diseñadas para el juego en **1 byte** (`1–255`), que luego escalan en combate con nivel, IV y EV. Como referencia rápida del juego, la suma de las 6 (*Base Stat Total*) ronda `200–350` en no evolucionados, `450–540` en evolucionados y **`580–680` en legendarios** (ningún legendario baja de 580).
- **¿Qué tipo es cada una de las 12 columnas?** 2 identificadores (`Num`, `Name`), 3 categóricas (`Type1`, `Type2`, `Generation`), 6 numéricas (`HP…Speed`) y 1 etiqueta binaria (`Legendary`).
- **¿Por qué los "outliers" NO se borran aquí?** Porque en Pokémon no son errores de tipeo: Blissey *de verdad* tiene 255 de HP, Shedinja *de verdad* tiene 1 de HP, Shuckle *de verdad* tiene 230 de defensa, y muchos extremos son justamente los legendarios/Megas que queremos detectar.

> [!TIP] Cómo deducirlo si te quedas en blanco
> Para recordar las 4 candidatas a etiqueta, mira los 4 tipos de columna útil: `Legendary` (binaria ✅), `Type1` (18 clases, algunas con solo 4 ejemplos → muy difícil), `Generation` (6 clases sin patrón claro en stats) y una stat numérica como `Attack` (regresión, menos interesante para el dominio).

### Qué responder con tus datos reales
- **Fórmula de combate del dominio:** $\text{Stat} = \lfloor((2\cdot\text{Base} + IV + EV/4)\cdot\text{Nivel})/100\rfloor + 5$ (para `HP` se suma $\text{Nivel}+10$).
- **Hallazgos clave del EDA ([[tipos-de-variables]]):**
  - **Identificadores (2):** `Num` (`1–721`, **79 repetidos** porque las formas Mega comparten número, ej. `Num == 3` es Venusaur y `VenusaurMega Venusaur`) y `Name` (**800 únicos**, 0 repetidos).
  - **Categóricas nominales (3):** `Type1` (**18 valores**, 0 % NA; Water = 112, Normal = 98, Flying = 4), `Type2` (18 valores + **386 faltantes = 48.25 %**, [[valores-faltantes|faltante estructural]]) y `Generation` (`1–6`, viene como `int64` pero es nominal: Gen 6 no vale el doble que Gen 3).
  - **Numéricas discretas (6):** medias entre `68.3` (`Speed`) y `79.0` (`Attack`), desviaciones poblacionales entre `25.52` (`HP`) y `32.70` (`SpAtk`). [[asimetria|Asimetría]] positiva fuerte en `HP` (`1.57`) y `Defense` (`1.16`); `Speed` es la más simétrica (`0.36`).
  - **[[outliers|Outliers]] (regla $1.5 \times \text{IQR}$):** `HP` 19 (máx. Blissey = 255, mín. Shedinja = 1), `Defense` 13 (máx. `SteelixMega Steelix` / Shuckle = 230), `SpAtk` 10 (máx. `MewtwoMega Mewtwo Y` = 194), `Attack` 7 (máx. `MewtwoMega Mewtwo X` = 190), `SpDef` 7 (máx. Shuckle = 230), `Speed` 2 (máx. `DeoxysSpeed Forme` = 180). **Se conservan todos.**
  - **[[correlacion-de-pearson|Correlación]]:** todas positivas y moderadas (**`0.02`** `Defense`–`Speed` hasta **`0.51`** `Defense`–`SpDef` y `SpAtk`–`SpDef`). Ninguna pasa de `0.90` → no sobra ninguna columna numérica.

### Dónde mostrarlo
- **Notebook:** Celdas 7–8 (`info`/`describe`), Celda 10 (faltantes), Celda 12 (duplicados ID), Celdas 16–17 ([[histograma-y-boxplot|histogramas y boxplot]]), Celdas 19–20 (IQR + extremos por nombre), Celda 23 (correlación), Celda 25 (barras `Type1`), **Celda 26** (tablas completas 3.8 y 3.9).
- **Informe:** Sección 2 (págs. 1–2): Tablas 1–2 y Figuras 1–2.

### Código clave explicado sin jerga
*Celdas 10, 12, 19, 20 y 23 (códigos #5, #6, #10, #11 y #13):*
```python
faltantes = df.isna().sum()
porcentaje = faltantes / len(df) * 100
tabla_faltantes = pd.DataFrame({"faltantes": faltantes, "porcentaje (%)": porcentaje.round(2)})
```
```python
print("Valores repetidos en Num :", df["Num"].duplicated().sum())
print("Valores repetidos en Name:", df["Name"].duplicated().sum())
df[df["Num"] == 3]
```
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
```python
correlacion = df[columnas_numericas].corr()
plt.imshow(correlacion, cmap="RdBu_r", vmin=-1, vmax=1)
```
- `q1 - 1.5 * iqr` y `q3 + 1.5 * iqr`: la caja del boxplot contiene el 50 % central de los datos (`IQR = Q3 - Q1`); todo lo que se aleje más de `1.5` cajas hacia arriba o abajo se marca como outlier.
- `idxmax()` devuelve el **número de fila** del máximo (no el número `255`), para que `.loc[..., "Name"]` nos diga quién es (`Blissey`).
- `vmin=-1, vmax=1` en `imshow`: fija los colores al rango real de correlación `[-1, 1]`; si no lo pones, `0.02` se pintaría azul oscuro como si fuera correlación negativa fuerte.

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #3 — Estructura, tipos de datos y nulos con `df.info()` (Celda 7 del notebook)|GUIA_CODIGO — Celdas #3 a #14]].)*

### ¿Qué pasa si cambiamos esto en vivo?
- **Cambiar `df.isna().sum()` por `axis=1`:** cuenta nulos por **fila** (800 resultados: 0 o 1 por Pokémon) en vez de por columna (12 resultados).
- **Hacer `df.drop_duplicates(subset=["Num"])`:** error grave → borraría 79 Pokémon reales (formas Mega y alternativas). Hay que quitar la *columna* `Num`, nunca las filas.
- **Cambiar `or` por `and` en la condición IQR:** nadie puede ser menor que el piso y mayor que el techo a la vez → devuelve `0` outliers en silencio.
- **Cambiar `1.5 * iqr` por `3.0 * iqr`:** solo marca extremos muy lejanos (bigotes al doble de largo) y baja el conteo.
- **Poner `.max()` en vez de `.idxmax()` en `df.loc[...]`:** busca la fila #255 en vez de la fila donde está Blissey (devuelve otro Pokémon o `KeyError` si pasa de 799).

---

## 4. Identificación y Justificación de 3 técnicas de Preprocesamiento (20 %)

### La idea en cristiano
Una [[red-neuronal]] es básicamente una calculadora gigante de sumas y multiplicaciones. Si le das la tabla cruda, pasan 4 desastres; nuestras **4 técnicas** (la rúbrica pedía al menos 3) arreglan exactamente esos 4 desastres:

| #     | Desastre si NO lo haces                                                                                                                                                          | Técnica aplicada                                         | Qué hace con tus datos reales                                |                                                                                                                                    |
| ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| **1** | La red memoriza el nombre o el número de Pokédex ([[sobreajuste]] / [[fuga-de-informacion]]).                                                                                    | **Eliminar identificadores** (`Num`, `Name`)             | Quita esas 2 columnas; no describen cómo pelea el Pokémon.   |                                                                                                                                    |
| **2** | Los `NaN` de `Type2` rompen las cuentas (386 huecos = 48.25 %). Borrar filas tiraría casi la mitad del dataset; poner la moda (`Flying`) mentiría.                               | **Imputar `Type2` con `"None"`** ([[valores-faltantes]]) | Preserva la verdad: `"None"` significa "tiene un solo tipo". |                                                                                                                                    |
| **3** | La red no lee palabras (`Water`, `Fire`) y si les pones `1, 2, 3…` creerá que `Gen 6 = 2 × Gen 3`.                                                                               | **[[one-hot-encoding                                     | One-Hot Encoding]] + binarizar `Legendary`**                 | `Type1` (18) + `Type2` (19) + `Generation` (6) → **43 columnas `0/1`**; `Legendary` → `0/1`.                                       |
| **4** | Mezclar stats de `1–255` con columnas `0/1` desequilibra el [[descenso-del-gradiente]]. Con Min-Max, Blissey (`255 HP`) aplastaría a casi todos los demás en una franja angosta. | **[[estandarizacion-z-score                              | Estandarización Z-score]]** ($z = \frac{x-\mu}{\sigma}$)     | Deja las 6 stats centradas en $\mu=0, \sigma=1$ sin que los outliers reales aplasten el centro (Blissey queda en $z \approx 7.3$). |

> [!TIP] Cómo deducirlo si te quedas en blanco
> Recuerda las **3 cosas que NO hacemos** y por qué: (1) **no borramos outliers** porque son reales y muchos son legendarios; (2) **no escalamos One-Hot ni `Legendary`** porque arruinaría los `0/1`; (3) **antes de entrenar de verdad**, primero partimos train/test con `stratify=y` y solo hacemos `fit` del escalador en `X_train` (Celda 51). En 5.1/5.2/5.5 escalamos los 800 juntos *solo* para comparar 1 a 1 Python puro vs sklearn vs Weka.

### Dónde mostrarlo
- **Notebook:** Celda 27 (Fase 4) y Celda 51 (código #30, demostración anti-fuga).
- **Informe:** Sección 3 (*Decisiones de preprocesamiento*, pág. 3, Tabla 3).

### Código clave explicado sin jerga
*Celda 51 (código #30) — Flujo correcto sin fuga antes de entrenar:*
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
- Toma `datos[columnas_numericas]` **sin escalar** todavía (si usara `df_escalado` habría fuga).
- `stratify=y` mantiene exacto el **8.12 %** de legendarios tanto en train `(640, 49)` como en test `(160, 49)`.
- `fit_transform` en train aprende $(\mu_{\text{train}}, \sigma_{\text{train}})$; `transform` en test reutiliza **esa misma regla** sin espiar el examen ([[fit-y-transform]]).

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #30 — Forma correcta antes de entrenar: split estratificado sin fuga de información (Celda 51 del notebook)|GUIA_CODIGO — Celda #30]].)*

### ¿Qué pasa si cambiamos esto en vivo?
- **Cambiar `escalador_train.transform(X_test[...])` por `.fit_transform(X_test[...])`:** recalcula otra media y otra desviación distinta en test → desalinea la escala que espera la red y comete fuga (y en producción con 1 Pokémon nuevo ni siquiera podrías calcular desviación).
- **Quitar `stratify=y`:** con solo 65 legendarios, al azar podrían caer muy pocos o demasiados en test, volviendo inestable la nota.
- **Si preguntan media vs mediana para imputar una columna numérica con huecos:** si tiene outliers/asimetría (como `HP`), mejor la **mediana** porque no se deja arrastrar por extremos; aquí ninguna numérica tenía huecos, solo `Type2` (categórica → `"None"`).

---

## 5. Implementación correcta de Preprocesamiento en Weka (10 %)

### La idea en cristiano
[[weka|Weka]] es exigente con los archivos de entrada: no tolera el BOM invisible, exige `?` en vez de celdas vacías y se atora con apóstrofos o espacios en nombres (`Farfetch'd`, `Mr. Mime`, `Zygarde50% Forme`). Por eso primero exportamos un `.arff` prolijo (`salidas/pokemon_weka.arff`) declarando `Generation` como `numeric` a propósito para luego demostrar `NumericToNominal` en Weka Explorer.

> [!TIP] Cómo deducirlo si te quedas en blanco (las 2 trampas clásicas de Weka)
> 1. **¿Por qué `Standardize` va ANTES de `NominalToBinary`?** Porque `Standardize` escala *todo* lo numérico que ve; si ya creaste las 43 columnas `0/1` de One-Hot, ¡te las estandarizaría a decimales!
> 2. **¿Por qué Weka difería en `0.00455` de sklearn?** Por una sola diferencia de fórmula: Weka divide la desviación estándar entre **$n-1$** (muestral) y sklearn entre **$n$** (poblacional). Al multiplicar Weka por $\sqrt{800/799} \approx 1.0006256$, la diferencia cae a **`4.99e-7`** (puro redondeo a 6 decimales del archivo ARFF).

### Qué responder con tus datos reales
- **Cadena exacta de 5 filtros** (`filters.unsupervised.attribute.*`):
  1. `Remove` (`attributeIndices = 1,2`) → quita `Num` y `Name` *(ojo: tras borrarlos se corren los números: `Type1=1`, `Type2=2`, `HP=3…Speed=8`, `Generation=9`, `Legendary=10`)*.
  2. `ReplaceMissingWithUserConstant` (`attributes = 2`, `nominalStringReplacementValue = None`) → rellena **solo** `Type2`.
  3. `NumericToNominal` (`attributeIndices = 9`) → pasa `Generation` a nominal.
  4. `Standardize` → Z-score solo a las 6 numéricas (`HP…Speed`).
  5. `NominalToBinary` (`attributeIndices = 1,2,9`, `transformAllValues = False`) → One-Hot dejando intacta `Legendary`.
- **Evidencia automática y verificación (Celda 57):**
  - El `@relation` de `salidas/pokemon_weka_preprocessed.arff` registra el historial exacto: `Remove-R1,2` → `ReplaceMissingWithUserConstant-A2-NNone` → `NumericToNominal-R9` → `Standardize` → `NominalToBinary-R1,2,9`.
  - **43 One-Hot + `Legendary`:** diferencia máxima = **`0.0`** (idénticos).
  - **6 numéricas:** sin corregir **`0.00455`**; corrigiendo con $\sqrt{n/(n-1)}$ baja a **`4.99e-7`**.

### Dónde mostrarlo
- **Notebook:** Celda 53 (generador ARFF), Celda 54 (tabla de filtros + capturas `imagenes/weka_resultado_inicio.png` y `imagenes/weka_resultado_final.png`, 50 atributos × 800 instancias), Celdas 55–57 (verificación) y Celda 58 (lectura).
- **Archivos:** `salidas/pokemon_weka.arff` y `salidas/pokemon_weka_preprocessed.arff`.
- **Informe:** Sección 4 (Tabla 4 y Fig. 3, págs. 3–4).

### Código clave explicado sin jerga
*Celdas 53, 55, 56 y 57 (códigos #31–#34):*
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
- `texto_arff` envuelve nombres con comillas simples y escapa apóstrofos (`Farfetch'd`).
- `if tipo2 == "": tipo2 = "?"` traduce celdas vacías al formato de faltantes de Weka.
- `replace("=", "_")` y `df_weka[df_sklearn.columns]` homologan `Type1=Bug → Type1_Bug` y ponen las 50 columnas en el mismo orden que sklearn para poder restarlas celda por celda.

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #31 — Generar el archivo ARFF para Weka (Celda 53 del notebook)|GUIA_CODIGO — Celdas #31 a #34]].)*

### ¿Qué pasa si cambiamos esto en vivo?
- **Dejar `attributes` por defecto en `ReplaceMissingWithUserConstant`:** Weka mete `"None"` en **todos** los nominales → crea `Type1=None` llena de ceros y convierte `Legendary` en 3 clases (`{None, FALSE, TRUE}`), generando 51+ columnas.
- **Usar `first-last` y `transformAllValues = True` en `NominalToBinary`:** parte `Legendary` en dos columnas (`FALSE` y `TRUE`, 51 atributos). Solución: **Undo** y fijar `attributeIndices = 1,2,9` con `transformAllValues = False`.
- **Poner `NominalToBinary` antes de `Standardize`:** `Standardize` convierte las 43 columnas binarias `0/1` en decimales Z-score.
- **Invertir el factor a `math.sqrt((n - 1) / n)` (Celda 57):** duplica el error (`~0.0091`) porque $s_{n-1} > \sigma_n$ hace los Z-scores de Weka ligeramente más chicos, así que hay que multiplicarlos por algo $> 1$.
- **Poner `astype(float)` antes de reemplazar `"FALSE"/"TRUE"` (Celda 56):** `ValueError: could not convert string to float: 'FALSE'`.

---

## 6. Implementación correcta de Preprocesamiento sin Scikit-learn (10 %)

### La idea en cristiano
Aquí quitamos todas las rueditas auxiliares (ni `pandas`, ni `numpy`, ni `sklearn`) y hacemos las 4 técnicas con **Python puro** (`csv` y `math`) usando una **lista de 800 diccionarios** (una ficha por Pokémon). Sirve para demostrar que entiendes de verdad qué hace un `SimpleImputer`, un `OneHotEncoder` y un `StandardScaler` por debajo: primero recorren los datos para aprender (`.fit()`), y luego los transforman (`.transform()`).

> [!TIP] Cómo deducirlo si te quedas en blanco
> Con `csv.DictReader` **todo entra como texto** (`"45"`, `"TRUE"`, `""`). Por eso: los huecos se buscan con `== ""`, los números se convierten con `float(...)`, las categorías se ordenan con `.sort()` para igualar a `OneHotEncoder`, y la desviación se divide entre `n` (`ddof=0`) para igualar a `StandardScaler`.

### Qué responder con tus datos reales
- **Las 4 técnicas a mano (Celdas 29–41):**
  1. Leer CSV con `csv.DictReader` en `filas` (dejando `filas` intacta porque Celda 53 la usa para Weka).
  2. Copiar a `filas_limpias` saltándose `"Num"` y `"Name"` (12 → 10 cols).
  3. Imputar `""` → `"None"` en `Type2` (**386** imputaciones).
  4. Pasar `"TRUE"`/`"FALSE"` a `1`/`0`, descubrir categorías únicas de `Type1` (18), `Type2` (19) y `Generation` (6) ordenándolas con `.sort()` (equivale a `fit`), y expandir a **43 columnas `0/1`** + 6 floats + `Legendary` = **50 columnas** (equivale a `transform`).
  5. Calcular $\mu = \frac{1}{n}\sum x_i$ y $\sigma = \sqrt{\frac{1}{n}\sum (x_i-\mu)^2}$ (dividiendo entre `n`), aplicar $z=(x-\mu)/\sigma$ y verificar medias `0.0`.
- **Prueba de exactitud (Celda 49):** mismas 50 columnas en el mismo orden (`True`) y diferencia máxima contra sklearn = **`5.33e-15`** (puro redondeo binario de 64 bits → matemáticamente idénticos).

### Dónde mostrarlo
- **Notebook:** Celdas 29–41 (códigos #15–#23) y verificación en Celda 49 (código #29).
- **Salida:** `salidas/pokemon_preprocesado_nativo.csv` (`800 × 50`).
- **Informe:** Sección 4 (Tabla 4, pág. 3).

### Código clave explicado sin jerga
*Celdas 29, 31, 33, 35, 36, 37, 39, 40 y 41 (extractos clave):*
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
- `newline=""` en `open(..., "w")`: truco de Windows para que el módulo `csv` no meta una línea en blanco extra entre cada Pokémon (`\r\r\n`).

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #15 — Lectura del CSV en Python nativo (Celda 29 del notebook)|GUIA_CODIGO — Celdas #15 a #23]].)*

### ¿Qué pasa si cambiamos esto en vivo?
- **Cambiar `suma_cuadrados / n` por `suma_cuadrados / (n - 1)`:** pasa a desviación muestral → la diferencia con sklearn sube de `5.33e-15` a `~0.00455`, pero pasaría a empatar con Weka sin corrección.
- **Poner `is None` en vez de `== ""` para `Type2`:** `DictReader` lee celdas vacías como `""`, nunca `None` → imputa `0` filas en silencio y crea una columna rota `"Type2_"`.
- **Poner `None` sin comillas en vez de `"None"`:** `.sort()` falla con `TypeError` (no puede ordenar `NoneType` junto a textos).
- **Correr dos veces seguidas Celda 35 (`Legendary` → 0/1):** la segunda vez `1 == "TRUE"` es `False` y **borra todos los legendarios poniéndolos en `0`**. Solución idempotente: `if fila["Legendary"] in ("TRUE", 1):`.
- **Quitar `.sort()` en Celda 36:** las columnas salen en orden de aparición (`Grass`, `Fire`…) y `mismas_columnas` en Celda 49 da `False`.
- **Quitar paréntesis en `(fila[columna] - medias[columna]) / desviaciones[columna]`:** divide antes de restar ($x - \mu/\sigma$); la media final ya no da `0.0`.

---

## 7. Implementación correcta de Preprocesamiento con Scikit-learn (10 %)

### La idea en cristiano
Ahora hacemos exactamente las mismas 4 transformaciones pero con las piezas listas de scikit-learn (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`), recargando el CSV en una variable aparte (`datos`) para dejar `df` intacto. Lo bueno de haberlo hecho primero a mano es que ves que scikit-learn no hace magia negra: calcula los mismos números (`mean_` y `scale_` idénticos al tercer decimal).

> [!TIP] Cómo deducirlo si te quedas en blanco (3 detalles de sintaxis de sklearn)
> 1. **Doble corchete `datos[["Type2"]]`:** sklearn exige siempre una **tabla 2D** `(800, 1)`, no una columna suelta 1D.
> 2. **`sparse_output=False`:** si no, `OneHotEncoder` devuelve una matriz comprimida (*sparse*) que no entra directa en `pd.DataFrame(...)`.
> 3. **`axis=1` en `pd.concat` + `index=False` en `to_csv`:** pegar bloques **lado a lado** (horizontal) y guardar sin columna basura `Unnamed: 0`.

### Qué responder con tus datos reales
- `datos.drop(columns=["Num", "Name"])` → elimina IDs.
- `SimpleImputer(strategy="constant", fill_value="None")` sobre `datos[["Type2"]]` → 0 faltantes.
- `datos["Generation"].astype(str)` + `OneHotEncoder(sparse_output=False, dtype=int)` → **43 columnas** (`get_feature_names_out`), más `Legendary` a `int` (`0/1`).
- `StandardScaler()` sobre las 6 numéricas → `.mean_` = `[69.259, 79.001, 73.842, 72.82, 71.902, 68.278]` y `.scale_` = `[25.519, 32.437, 31.164, 32.702, 27.812, 29.042]`.
- `pd.concat([df_escalado, df_one_hot, datos[["Legendary"]]], axis=1)` → **`(800, 50)`**, guardado en `salidas/pokemon_preprocesado_sklearn.csv`.
- **Verificación (Celda 49):** `mismas_columnas = True`, `diferencia_maxima = 5.329e-15`. **Flujo anti-fuga (Celda 51):** split 80/20 estratificado `(640, 49)` / `(160, 49)`.

### Dónde mostrarlo
- **Notebook:** Celdas 43–47 (códigos #24–#28), verificación en Celda 49 (#29) y flujo anti-fuga en Celda 51 (#30).
- **Salida:** `salidas/pokemon_preprocesado_sklearn.csv` (`800 × 50`).
- **Informe:** Secciones 3 y 4 (Tabla 4, pág. 3).

### Código clave explicado sin jerga
*Celdas 44–47 y 49 (códigos #25–#29):*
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
- `(df_nativo - df_sklearn).abs().max().max()`: resta celda por celda, quita signos negativos con `.abs()`, saca el máximo de cada una de las 50 columnas (primer `.max()`) y luego el máximo global de los 50 (segundo `.max()` → `5.33e-15`).

*(Detalle completo en [[practica1/GUIA_CODIGO#Celda de código #24 — Imports de scikit-learn y carga limpia del dataset (Celda 43 del notebook)|GUIA_CODIGO — Celdas #24 a #29]].)*

### ¿Qué pasa si cambiamos esto en vivo?
- **Quitar un corchete (`datos["Type2"]`):** `ValueError: Expected 2D array, got 1D array instead`.
- **Cambiar `strategy="constant"` por `"most_frequent"`:** rellena 386 Pokémon con `"Flying"` (falso).
- **Añadir `drop="first"` en `OneHotEncoder`:** quita 1 categoría por variable (`43 → 40` cols, total `47`). Útil en regresión lineal clásica por multicolinealidad, innecesario en redes neuronales y rompería la comparación 1 a 1 con nativo y Weka.
- **Si llega una categoría nueva en test (ej. `"Generation_7"`):** por defecto `handle_unknown="error"` falla; en producción/pipelines (P2) usamos `handle_unknown="ignore"`.
- **Cambiar `StandardScaler()` por `MinMaxScaler()`:** aplasta al grueso de los Pokémon contra la parte baja por culpa de extremos reales como Blissey (255 HP) o Shuckle (230 Def).
- **Quitar `sparse_output=False`:** `pd.DataFrame(...)` falla salvo que agregues `.toarray()`.

---

## 8. Informe detallado (20 %)

### Qué responder y dónde mostrarlo
El informe (`informe/informe_practica1.pdf`, compilado desde `informe/informe_practica1.tex`, 4 páginas) resume toda la práctica de forma trazable al notebook:

| Sección del informe | Qué cubre | Evidencia |
|---|---|---|
| **Encabezado** | Notebook local y URL de Kaggle (`abcsds/pokemon`) | Enlace directo |
| **Sec. 1 — Selección y tipo de aprendizaje** | Dataset 800×12, desbalance 8.1 %, potencial MLP/CNN y límite de tamaño + por qué clasificación binaria supervisada | Texto conciso |
| **Sec. 2 — Exploración y descripción técnica** | *Base stats* (1 byte, 1–255), fórmula de combate, umbrales BST (580–680), 12 columnas, outliers conservados, correlación (0.02–0.51), candidatas a etiqueta | **Tablas 1–2**, **Figs. 1–2** |
| **Sec. 3 — Decisiones de preprocesamiento** | 4 técnicas justificadas + split estratificado anti-fuga (640/160, 8.12 %) | **Tabla 3** |
| **Sec. 4 — Implementación comparativa y verificación** | Nativo vs sklearn (`5.33e-15`) y Weka vs sklearn (`0.0` / `4.55e-3` / `4.99e-7`) | **Tabla 4** + **Fig. 3** (Weka Explorer, `HP` $\mu=0, \sigma=1$, `-2.673` a `7.274`) |
| **Sec. 5 — Conclusiones** | 4 conclusiones cerrando EDA, equivalencia de 3 herramientas y matriz `800 × 50` lista para MLP | Coincide con Celda 59 |

- **Cifras exactas de respaldo (Celdas 49 y 57):** Nativo vs sklearn `5.329070518200751e-15`; Weka vs sklearn One-Hot `0.0`, numéricas `0.004550533942031976`, corregidas `4.99042081880674e-07`.
- **Dos preguntas de consistencia que pueden surgir mirando el PDF:**
  - *¿Por qué `df.describe()` da `HP std = 25.535` y la Tabla 2 / Celda 39 da `25.519`?* Porque Pandas `describe()` divide entre **$n-1$** (`ddof=1`, muestral) y `StandardScaler`/nativo/Tabla 2 dividen entre **$n$** (`ddof=0`, poblacional).
  - *¿Por qué el CSV tiene `50` columnas y en la Celda 51 `X_train` tiene `49`?* Porque `50` = `49` entradas (`X`) + `1` etiqueta (`Legendary = y`); al entrenar, `y` va separada.

*(Para saltar rápido a cualquier celda desde el informe, usa el [[#Mapa rápido: "¿Dónde haces X?"]] arriba.)*

---

## Banco rápido de preguntas trampa (razonando la respuesta)

1. **¿Por qué no borraste las 386 filas con `Type2` vacío ni las imputaste con la moda?**
   - *Cómo decirlo:* "Borrar perdería el 48.25 % del dataset, y poner la moda inventaría que 386 Pokémon de un solo tipo son `Flying`. Es un faltante estructural, así que le ponemos `"None"`."
2. **¿Por qué quitaste la columna `Num` pero NO las 79 filas con `Num` repetido?**
   - *Cómo decirlo:* "Porque esas 79 filas no son basura repetida: son formas Mega y alternativas con stats reales (como Venusaur y Mega Venusaur en `Num == 3`). Se borra la *columna* porque es un ID que filtra orden de Pokédex."
3. **¿Por qué dejaste los outliers (Blissey 255 HP, Shuckle 230 Def) y elegiste Z-score sobre Min-Max?**
   - *Cómo decirlo:* "Son Pokémon reales y muchos extremos son justamente legendarios. Con [[normalizacion-min-max|Min-Max]], el 255 de Blissey aplastaría a casi todos los demás en una franja angosta; Z-score mantiene el centro bien distribuido."
4. **Si `Generation` ya son números 1 al 6, ¿por qué One-Hot?**
   - *Cómo decirlo:* "Porque es una etiqueta disfrazada de número: Generación 6 no vale el doble que Generación 3. Con One-Hot cada generación tiene su propio peso independiente."
5. **¿Por qué en Weka `Standardize` va ANTES de `NominalToBinary` y `ReplaceMissingWithUserConstant` solo en `attributes = 2`?**
   - *Cómo decirlo:* "`Standardize` escala todo lo numérico que encuentre: después del One-Hot arruinaría las 43 columnas `0/1`. Y sin limitar `attributes = 2`, Weka mete `"None"` en todos los nominales, creando `Type1=None` y volviendo `Legendary` de 3 clases."
6. **¿Por qué Nativo vs sklearn dio `5.33e-15`, y Weka vs sklearn dio `0.00455` y luego `4.99e-7`?**
   - *Cómo decirlo:* "`5.33e-15` es puro redondeo de coma flotante: son idénticos. Weka difería en `0.00455` porque usa desviación muestral ($n-1$) y sklearn poblacional ($n$); al corregir por $\sqrt{800/799}$, el `4.99e-7` que queda es solo que Weka guarda 6 decimales."
7. **Si escalaste los 800 datos juntos en 5.1/5.2/5.5, ¿hay fuga de información?**
   - *Cómo decirlo:* "Eso se hizo sobre los 800 solo para comprobar que las 3 herramientas dan exactamente lo mismo. En la Celda 51 mostramos el flujo real antes de entrenar: primero `train_test_split(..., stratify=y)` y luego `fit_transform` solo en `X_train` y `transform` en `X_test`."
8. **¿Por qué `y_train.mean() * 100` da el porcentaje de legendarios y por qué `datos[["Type2"]]` lleva doble corchete?**
   - *Cómo decirlo:* "Porque `y_train` solo tiene ceros y unos, así que su promedio es exactamente la proporción de unos (`0.08125` → 8.12 %). Y doble corchete entrega una tabla 2D `(800, 1)`, que es lo que exige `SimpleImputer` (un corchete sería 1D y da `ValueError`)."
