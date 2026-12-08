---
titulo: Guía línea por línea del código — Práctica 1
tags: [practica, guia, codigo, defensa]
categoria: practica
practica: practica1
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, tipos-de-variables, valores-faltantes, one-hot-encoding, estandarizacion-z-score, normalizacion-min-max, outliers, media, desviacion-estandar, mediana-y-cuartiles, asimetria, distribucion-normal, correlacion-de-pearson, histograma-y-boxplot, train-test-split, fuga-de-informacion, fit-y-transform, sobreajuste, red-neuronal, descenso-del-gradiente, weka]
---

# Guía línea por línea del código — Práctica 1 (Pokémon)

> **Para defensa oral:** esta guía explica **cada una de las 34 celdas de código** del notebook `practica1_pokemon.ipynb`, línea por línea y en español llano, junto con las preguntas trampa del tipo *"¿qué pasaría si cambiamos X por Y?"*.
> Si primero quieres la visión teórica general y el porqué del proyecto, consulta la [[practica1/GUIA_DUMMIES|Guía general de la Práctica 1]].

---

## Mapa mental y generalidades (para dummies)

Antes de mirar línea por línea, ten claras estas **8 piezas de Lego** que se repiten en todo el notebook:

1. **Lista (`[...]`) vs Diccionario (`{clave: valor}`) en Python puro**
   - Una **lista** es una fila ordenada de cosas numeradas desde `0`: `["HP", "Attack", "Defense"]`. Se accede por posición (`lista[0]` → `"HP"`).
   - Un **diccionario** es como una ficha con etiquetas: `{"Name": "Pikachu", "HP": "35"}`. Se accede por nombre (`fila["HP"]` → `"35"`).
   - En la sección 5.1 (Python nativo), todo el dataset es una **lista de diccionarios** (800 fichas, una por Pokémon).

2. **`DataFrame` vs `Series` en Pandas (`pd`)**
   - Un **`DataFrame`** es una tabla completa tipo Excel (filas y columnas). Se crea al hacer `pd.read_csv(...)` o `pd.DataFrame(...)`.
   - Una **`Series`** es **una sola columna** de esa tabla: `df["HP"]` (un par de corchetes).
   - **Ojo con los dobles corchetes `df[["Type2"]]`**: con **un** corchete (`df["Type2"]`) obtienes una `Series` (1 dimensión, como una lista). Con **dos** corchetes (`df[["Type2"]]`) obtienes un `DataFrame` de 1 columna (2 dimensiones, como una tabla angosta). Herramientas de scikit-learn como `SimpleImputer` exigen tablas 2D, por eso a veces verás `[["Type2"]]`.

3. **`axis=0` vs `axis=1` (filas vs columnas)**
   - Piensa en una tabla de Excel:
     - `axis=0` mueve la acción **hacia abajo** (a lo largo de las filas; ej. apilar tablas una debajo de otra).
     - `axis=1` mueve la acción **hacia la derecha** (a lo largo de las columnas; ej. pegar tablas lado a lado, como en `pd.concat([...], axis=1)`).

4. **`.loc[fila, columna]` vs `.iloc[pos_fila, pos_col]`**
   - `.loc` busca por **nombre/etiqueta** (como `"Name"` o el índice que devolvió `idxmax()`).
   - `.iloc` busca por **posición numérica pura** (`0, 1, 2...`), como en la matriz de correlación `correlacion.iloc[i, j]`.

5. **En CSV todo entra como texto (`str`) cuando usas Python puro**
   - `pandas.read_csv` adivina automáticamente si una columna es entero, decimal o booleano (`True`/`False`).
   - En cambio, `csv.DictReader` en Python puro lee **todo como texto**: `"35"`, `"TRUE"`, `""` (vacío para faltantes). Por eso en la parte nativa hay que convertir con `float(...)`, comparar con `== ""` y transformar `"TRUE"` → `1`.

6. **`fit` vs `transform` vs `fit_transform` ([[fit-y-transform]])**
   - `fit`: **aprende** parámetros de los datos (por ejemplo, calcula la media y desviación en `StandardScaler`, o descubre qué categorías existen en `OneHotEncoder`), pero todavía no modifica la tabla.
   - `transform`: **aplica** la transformación usando lo que ya aprendió en `fit`.
   - `fit_transform`: hace ambos en un solo paso. **Regla de oro para evitar [[fuga-de-informacion|fuga de información]]:** en entrenamiento (`X_train`) se usa `fit_transform`, pero en prueba (`X_test`) **SOLO** se usa `transform`.

7. **Media poblacional ($n$) vs muestral ($n - 1$) ([[desviacion-estandar]])**
   - Al calcular la desviación estándar:
     - `StandardScaler` de scikit-learn (y nuestro código nativo) divide entre $n$ (desviación **poblacional**).
     - [[weka|Weka]] (y `pandas.std()`) divide entre $n - 1$ (desviación **muestral**, corrección de Bessel).
   - Con $n = 800$, la diferencia es diminuta ($\sqrt{800/799} \approx 1.000625$), pero existe y la verificamos al final del notebook.

8. **Las 4 técnicas de preprocesamiento de esta práctica**
   1. **Eliminar identificadores** (`Num`, `Name`): no describen al Pokémon y provocan [[sobreajuste|memorización]].
   2. **Imputar `Type2` con `"None"`** ([[valores-faltantes]]): el hueco significa "tiene un solo tipo", no es un dato perdido al azar.
   3. **[[one-hot-encoding|One-Hot Encoding]]** en `Type1`, `Type2`, `Generation`, y `Legendary` a `0/1`: la [[red-neuronal]] solo entiende números y no debe creer que Generación 6 vale el doble que Generación 3.
   4. **[[estandarizacion-z-score|Estandarización Z-score]]** en las 6 estadísticas numéricas: deja todas en media 0 y desviación 1 para que el [[descenso-del-gradiente]] funcione bien.

---

## Celda de código #1 — Imports, carpeta de salidas y colores (Celda 2 del notebook)

**¿Qué hace esta celda en cristiano?**
Carga las librerías necesarias para leer archivos, hacer cálculos matemáticos, manejar tablas y dibujar gráficas. Además crea la carpeta `salidas/` (si no existe) y guarda dos códigos de color para que todas las gráficas tengan el mismo estilo visual.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `import csv` | Importa el módulo estándar de Python para leer y escribir archivos `.csv` a mano (se usa en la Fase 5.1 sin Pandas). |
| 2 | `import math` | Importa funciones matemáticas básicas de Python estándar; aquí lo usaremos para `math.sqrt()` (raíz cuadrada) al calcular la desviación estándar a mano y corregir la diferencia con Weka. |
| 3 | `import os` | Importa el módulo del sistema operativo para manipular carpetas y rutas de archivos. |
| 5 | `import pandas as pd` | Importa la librería Pandas con el alias estándar `pd` para cargar y manipular tablas (`DataFrame`). |
| 6 | `import matplotlib.pyplot as plt` | Importa el módulo de gráficos de Matplotlib con el alias `plt` para dibujar barras, histogramas, boxplots y mapas de calor. |
| 8 | `# Carpeta donde guardaremos los resultados` | Comentario informativo (Python lo ignora). Explica el propósito de la línea siguiente. |
| 9 | `os.makedirs("salidas", exist_ok=True)` | Crea la carpeta `salidas` en el directorio actual. El parámetro `exist_ok=True` le dice: *"si ya existe, no lances error, sigue tranquilo"*. |
| 11 | `COLOR_AZUL = "#2a78d6"` | Guarda una constante (por convención en MAYÚSCULAS) con un color azul en formato hexadecimal RGB para reutilizarlo en los gráficos. |
| 12 | `COLOR_NARANJA = "#eb6834"` | Guarda el color naranja en hexadecimal para resaltar la clase minoritaria (`Legendario`) y mantener consistencia visual. |

### Conceptos y generalidades
- **Librería estándar vs externa:** `csv`, `math` y `os` ya vienen instaladas con Python. `pandas` y `matplotlib` se instalaron aparte mediante `requirements.txt`.
- **Colores hexadecimales (`#RRGGBB`):** los primeros 2 dígitos son rojo, los 2 del medio verde y los 2 últimos azul (de `00` a `ff`).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `exist_ok=True` (o lo ponemos en `False`)?**
   - La primera vez funcionaría bien, pero la **segunda vez** que ejecutes el notebook Python lanzaría `FileExistsError` porque la carpeta `salidas` ya existe.
   - *Qué decir al profe:* "Usamos `exist_ok=True` para que el notebook sea **idempotente**, es decir, que pueda re-ejecutarse de arriba a abajo sin fallar si la carpeta ya fue creada."
2. **¿Qué pasa si borramos la línea `os.makedirs("salidas", exist_ok=True)`?**
   - Las celdas de exploración correrían bien, pero al llegar a guardar `salidas/pokemon_preprocesado_nativo.csv` (Celda #23) fallaría con `FileNotFoundError` si la carpeta no existiera todavía.

---

## Celda de código #2 — Carga del dataset y primer vistazo (Celda 6 del notebook)

**¿Qué hace esta celda en cristiano?**
Abre el archivo `PokemonData.csv`, lo mete en una tabla de Pandas llamada `df`, imprime cuántas filas y columnas tiene (800 × 12) y muestra las primeras 5 filas para verificar que se leyó bien.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `df = pd.read_csv("PokemonData.csv", encoding="utf-8-sig")` | Lee el archivo CSV y lo guarda en el `DataFrame` llamado `df`. El argumento `encoding="utf-8-sig"` indica codificación UTF-8 **eliminando el carácter invisible BOM** (`\ufeff`) que a veces traen archivos guardados desde Excel/Windows al inicio del texto. |
| 2 | `print("Filas y columnas:", df.shape)` | Imprime `df.shape`, que es una tupla `(numero_filas, numero_columnas)` → `(800, 12)`. Nota que `.shape` no lleva paréntesis porque es un **atributo**, no un método. |
| 3 | `df.head()` | Devuelve las primeras 5 filas del `DataFrame` (por defecto `n=5`). Al ser la última expresión de la celda en Jupyter, se renderiza como tabla HTML bonita sin necesidad de `print()`. |

### Conceptos y generalidades
- **¿Qué es el BOM (`utf-8-sig`)?** Es una marca invisible de 3 bytes (*Byte Order Mark*) que algunos programas ponen al principio del archivo para decir "esto es UTF-8". Si no la quitas, la primera columna no se llamaría `"Num"` sino `"\ufeffNum"`, y más adelante `df["Num"]` fallaría con `KeyError`.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `encoding="utf-8-sig"` por `encoding="utf-8"`?**
   - Como este archivo `PokemonData.csv` trae BOM al inicio, la primera columna quedaría nombrada `'\ufeffNum'` en vez de `'Num'`. En la Celda #6 (`df["Num"]`) y en `drop(columns=["Num", "Name"])` saltaría un **`KeyError: 'Num'`**.
   - *Qué decir al profe:* "`utf-8-sig` quita el BOM invisible del encabezado; con `utf-8` normal el nombre de la primera columna quedaría contaminado y rompería las selecciones por nombre."
2. **¿Qué pasa si ponemos `df.head(10)` o `df.tail()`?**
   - `df.head(10)` mostraría 10 filas; `df.tail()` mostraría las últimas 5 filas (útil para ver si hay basura al final del CSV). Ninguno cambia el contenido de `df`.

---

## Celda de código #3 — Estructura, tipos de datos y nulos con `df.info()` (Celda 7 del notebook)

**¿Qué hace esta celda en cristiano?**
Muestra una ficha técnica de las 12 columnas: el nombre de cada una, cuántos valores **no nulos** tiene, el tipo de dato que detectó Pandas (`int64`, `object`, `bool`) y cuánta memoria ocupa la tabla.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `df.info()` | Imprime el resumen estructural del `DataFrame`: rango de índices (0 a 799), conteo de valores no nulos por columna (aquí salta a la vista que `Type2` solo tiene 414 no nulos de 800) y el `dtype` de cada columna (`object` = texto, `int64` = entero, `bool` = True/False). |

### Conceptos y generalidades
- Relacionado con [[tipos-de-variables]] y [[valores-faltantes]]. Ojo: `df.info()` muestra qué detectó la computadora (`Generation` aparece como `int64`), pero **tú como humano** debes decidir si semánticamente es numérica o categórica (en este caso, `Generation` es categórica nominal aunque tenga números del 1 al 6).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si hacemos `resumen = df.info()` e intentamos usar `resumen` después?**
   - `df.info()` **imprime en pantalla y devuelve `None`** (no devuelve una tabla). Por tanto `resumen` valdría `None`, a diferencia de `df.describe()` que sí devuelve un `DataFrame`.
   - *Qué decir al profe:* "`info()` es solo para inspección visual porque retorna `None`; si quiero operar programáticamente con tipos o nulos uso `df.dtypes` o `df.isna().sum()`."

---

## Celda de código #4 — Resumen estadístico con `df.describe()` (Celda 8 del notebook)

**¿Qué hace esta celda en cristiano?**
Calcula automáticamente estadísticas descriptivas (conteo, [[media]], [[desviacion-estandar|desviación estándar]], mínimo, [[mediana-y-cuartiles|cuartiles 25%, 50%, 75%]] y máximo) para todas las columnas numéricas de la tabla.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `df.describe()` | Genera y muestra un `DataFrame` con el resumen estadístico de las columnas numéricas (`Num`, `HP`, `Attack`, `Defense`, `SpAtk`, `SpDef`, `Speed`, `Generation`). Sirve para detectar de un vistazo rangos (ej. HP de 1 a 255) y escalas distintas. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si llamamos `df.describe(include="all")`?**
   - Incluiría también las columnas de texto (`Name`, `Type1`, `Type2`) y booleanas (`Legendary`), mostrando para ellas `unique` (cuántos valores distintos hay), `top` (el más frecuente/moda) y `freq` (cuántas veces aparece la moda), con `NaN` en estadísticas que no aplican (como la media de un texto).
2. **¿Por qué `Num` y `Generation` aparecen en `df.describe()` aunque no sean variables numéricas reales?**
   - Porque Pandas solo mira el `dtype` (`int64`), no el significado. Por eso sacar la media de `Num` o de `Generation` no tiene sentido analítico, aunque Pandas lo calcule igual.

---

## Celda de código #5 — Conteo y porcentaje de valores faltantes (Celda 10 del notebook)

**¿Qué hace esta celda en cristiano?**
Cuenta exactamente cuántos valores vacíos (`NaN`) hay en cada columna, calcula qué porcentaje del total de 800 Pokémon representan y arma una tabla ordenada con ambos datos.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `faltantes = df.isna().sum()` | `df.isna()` crea una tabla de `True`/`False` (`True` donde hay `NaN`). Al encadenar `.sum()`, Python suma columna por columna tratando `True=1` y `False=0`, devolviendo una `Series` con la cantidad de faltantes por columna (solo `Type2` da 386). |
| 2 | `porcentaje = faltantes / len(df) * 100` | Divide la `Series` `faltantes` entre `len(df)` (800 filas) y multiplica por 100 para obtener el porcentaje de faltantes de cada columna (`Type2` → 48.25%). |
| 4 | `tabla_faltantes = pd.DataFrame({"faltantes": faltantes, "porcentaje (%)": porcentaje.round(2)})` | Construye una tabla nueva a partir de un diccionario donde cada clave es el nombre de columna y cada valor es una `Series`. `.round(2)` redondea los porcentajes a 2 decimales. |
| 5 | `tabla_faltantes` | Al poner la variable al final de la celda, Jupyter la muestra como tabla HTML. |

### Conceptos y generalidades
- **[[valores-faltantes|Faltante estructural]]:** aquí descubrimos que el 48.25% de `Type2` falta. No es un error de captura: significa que ese Pokémon tiene un solo tipo (como Pikachu, solo Electric).

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `df.isna().sum(axis=1)` en vez de `df.isna().sum()`?**
   - Por defecto `sum()` usa `axis=0` (suma hacia abajo, dando 12 valores: uno por columna). Con `axis=1` sumaría hacia la derecha, dando **800 valores**: cuántos datos le faltan a cada Pokémon individual (0 o 1).
   - *Qué decir al profe:* "Cambiar a `axis=1` contaría nulos por fila en lugar de por columna, lo que rompería el cálculo de porcentaje sobre `len(df)` y ya no nos diría qué columnas tienen huecos."
2. **¿Qué pasa si en vez de `df.isna()` usamos `df.isnull()`?**
   - Nada: en Pandas `isnull()` es un alias exacto de `isna()`. Hacen exactamente lo mismo.

---

## Celda de código #6 — Detección de identificadores repetidos (Celda 12 del notebook)

**¿Qué hace esta celda en cristiano?**
Revisa si los identificadores `Num` y `Name` tienen duplicados. Descubre que `Name` es único (0 repetidos), pero `Num` tiene 79 repetidos porque las formas Mega/alternativas comparten el mismo número de Pokédex (y muestra el ejemplo del número 3: Venusaur y Mega Venusaur).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `print("Valores repetidos en Num :", df["Num"].duplicated().sum())` | `df["Num"].duplicated()` marca `True` cada vez que un número de Pokédex vuelve a aparecer después de la primera vez. `.sum()` cuenta esos `True` (da 79). |
| 2 | `print("Valores repetidos en Name:", df["Name"].duplicated().sum())` | Hace lo mismo sobre `Name`; da `0`, demostrando que cada fila tiene un nombre único (identificador puro). |
| 4 | `# Ejemplo: Venusaur y su forma Mega comparten número` | Comentario que explica el propósito del filtro siguiente. |
| 5 | `df[df["Num"] == 3]` | **Filtrado booleano:** `df["Num"] == 3` produce una columna de `True`/`False`, y pasarla dentro de `df[...]` deja solo las filas donde `Num` es exactamente 3 (Venusaur y VenusaurMega Venusaur). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `duplicated()` por `duplicated(keep=False)`?**
   - Por defecto `keep="first"` marca como duplicado solo a partir de la segunda aparición (Mega Venusaur sí, Venusaur normal no → 79). Con `keep=False` marcaría **todas** las apariciones que se repiten (tanto Venusaur como Mega Venusaur), dando un conteo mucho mayor.
2. **¿Qué pasa si alguien dice: "como `Num` tiene repetidos, hay que hacer `df.drop_duplicates(subset=['Num'])`"?**
   - **Error de análisis:** eliminaríamos 79 Pokémon reales (las formas Mega y formas alternativas, muchas de ellas muy fuertes o legendarias). No son filas duplicadas por error, son criaturas distintas con estadísticas distintas que comparten número de Pokédex. Lo correcto es eliminar la *columna* `Num`, no las *filas*.

---

## Celda de código #7 — Distribución de la clase `Legendary` (Celda 14 del notebook)

**¿Qué hace esta celda en cristiano?**
Cuenta cuántos Pokémon son legendarios (65 → 8.12%) y cuántos no (735 → 91.88%), imprime esos conteos/porcentajes y dibuja un gráfico de barras para hacer evidente el fuerte [[desbalance-de-clases|desbalance de clases]].

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `conteo = df["Legendary"].value_counts()` | Cuenta cuántas veces aparece cada valor único en `Legendary`. Devuelve una `Series` indexada por los valores `False` (735) y `True` (65). |
| 2 | `total = len(df)` | Guarda el total de filas del dataset (`800`) para calcular porcentajes. |
| 4 | `print("No legendarios:", conteo[False], "->", round(conteo[False] / total * 100, 2), "%")` | Accede al conteo de `False`, calcula su porcentaje sobre 800, redondea a 2 decimales y lo imprime. |
| 5 | `print("Legendarios   :", conteo[True], "->", round(conteo[True] / total * 100, 2), "%")` | Hace lo mismo para `True` (legendarios). Los espacios extra antes de `:` solo alinean visualmente los dos puntos en consola. |
| 7 | `plt.figure(figsize=(5, 4))` | Crea un lienzo nuevo de 5 pulgadas de ancho por 4 de alto para el gráfico. |
| 8 | `plt.bar(["No legendario", "Legendario"], [conteo[False], conteo[True]], color=[COLOR_AZUL, COLOR_NARANJA])` | Dibuja 2 barras verticales: eje X = etiquetas de texto, eje Y = alturas `[735, 65]`, y un color diferente para cada barra. |
| 9 | `plt.title("Distribución de la clase Legendary")` | Coloca el título arriba del gráfico. |
| 10 | `plt.ylabel("Cantidad de Pokémon")` | Etiqueta el eje vertical (Y). |
| 11 | `plt.show()` | Renderiza y muestra el gráfico terminado en la celda del notebook. |

### Conceptos y generalidades
- **[[desbalance-de-clases]]:** con 91.9% vs 8.1%, un modelo tonto que siempre responda "No legendario" tendría casi 92% de exactitud sin haber aprendido nada. Por eso en la Celda #30 necesitaremos división **estratificada**.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si usamos `df["Legendary"].value_counts(normalize=True)`?**
   - En lugar de conteos (735 y 65), devolvería directamente las proporciones (`0.91875` y `0.08125`). Si dejáramos las líneas 4-5 sin cambiar, dividiría otra vez por `800` y los porcentajes saldrían mal; habría que quitar `/ total`.
2. **¿Qué pasa si accediéramos con `conteo[0]` y `conteo[1]` en vez de `conteo[False]` y `conteo[True]`?**
   - En Python `False == 0` y `True == 1`, así que funcionaría de casualidad, **pero es mala práctica** porque en versiones nuevas de Pandas el indexado posicional con enteros sobre índices de etiqueta genera advertencias (`FutureWarning`) o confusiones si el orden cambia. Usar `conteo[False]` y `conteo[True]` es explícito y seguro.

---

## Celda de código #8 — Histogramas de las 6 estadísticas numéricas (Celda 16 del notebook)

**¿Qué hace esta celda en cristiano?**
Define la lista de las 6 estadísticas base de combate y dibuja una cuadrícula de 2 filas × 3 columnas con el [[histograma-y-boxplot|histograma]] de cada una para ver su forma, rango y si se parecen a una [[distribucion-normal|campana normal]] o tienen colas largas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `columnas_numericas = ["HP", "Attack", "Defense", "SpAtk", "SpDef", "Speed"]` | Guarda la lista de las 6 variables numéricas reales del Pokémon (excluyendo `Num` que es ID y `Generation` que es categórica). Esta variable se reutiliza en todo el notebook. |
| 3 | `fig, ejes = plt.subplots(2, 3, figsize=(14, 7))` | Crea una figura (`fig`) dividida en una cuadrícula de **2 filas y 3 columnas** (6 subgráficos) de 14×7 pulgadas. `ejes` es una matriz 2×3 donde cada casilla es un gráfico individual. |
| 4 | `for i in range(len(columnas_numericas)):` | Recorre los índices `i = 0, 1, 2, 3, 4, 5` (porque `len(columnas_numericas)` es 6). |
| 5 | `    columna = columnas_numericas[i]` | Obtiene el nombre de la columna correspondiente al turno `i` (ej. `i=0` → `"HP"`). |
| 6 | `    fila = i // 3` | División entera por 3: para `i = 0, 1, 2` da `fila = 0` (primera fila); para `i = 3, 4, 5` da `fila = 1` (segunda fila). |
| 7 | `    col = i % 3` | Módulo (resto de dividir por 3): produce `0, 1, 2, 0, 1, 2`, ubicando cada gráfico en su columna de la cuadrícula. |
| 8 | `    ejes[fila][col].hist(df[columna], bins=30, color=COLOR_AZUL, edgecolor="white")` | Dibuja el histograma en esa casilla: divide el rango de valores en `bins=30` barras, las pinta de azul y pone borde blanco (`edgecolor="white"`) para distinguir visualmente una barra de la vecina. |
| 9 | `    ejes[fila][col].set_title(columna)` | Pone el nombre de la estadística como título de ese subgráfico. |
| 10 | `    ejes[fila][col].set_xlabel("Valor base")` | Etiqueta el eje X del subgráfico. |
| 11 | `    ejes[fila][col].set_ylabel("Frecuencia")` | Etiqueta el eje Y (cuántos Pokémon caen en cada barra). |
| 12 | `plt.tight_layout()` | Ajusta automáticamente los márgenes entre subgráficos para que los títulos y etiquetas no se monten unos encima de otros. |
| 13 | `plt.show()` | Muestra la cuadrícula completa de 6 histogramas. |

### Conceptos y generalidades
- **Truco clásico `i // 3` y `i % 3`:** convierte un contador lineal (`0..5`) en coordenadas `(fila, columna)` de una matriz de 3 columnas.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `bins=30` por `bins=3` o `bins=200`?**
   - Con `bins=3` la gráfica queda demasiado gruesa (3 bloques gigantes) y escondes la forma real, picos y [[asimetria]].
   - Con `bins=200` hay demasiadas barras finitas y muchos huecos vacíos (ruido visual), lo que impide ver la distribución general. `bins=30` es un buen punto medio para 800 datos.
2. **¿Qué pasa si cambiamos `plt.subplots(2, 3)` por `plt.subplots(3, 2)` sin tocar las líneas 6 y 7?**
   - En la iteración `i = 2`, `col = 2 % 3 = 2`, pero una matriz 3×2 solo tiene columnas `0` y `1` → **`IndexError`**. Habría que cambiar ambos `3` por `2` (`i // 2` y `i % 2`).

---

## Celda de código #9 — Boxplot comparativo de las 6 estadísticas (Celda 17 del notebook)

**¿Qué hace esta celda en cristiano?**
Reúne las 6 columnas numéricas y dibuja un [[histograma-y-boxplot|diagrama de caja y bigotes (boxplot)]] en un mismo eje para comparar medianas, dispersión y ver visualmente los puntitos de [[outliers|valores atípicos]].

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `datos_boxplot = []` | Crea una lista vacía que guardará las 6 columnas (una `Series` por estadística). |
| 2 | `for columna in columnas_numericas:` | Recorre cada nombre de las 6 estadísticas numéricas. |
| 3 | `    datos_boxplot.append(df[columna])` | Agrega la columna completa (`df[columna]`) a la lista `datos_boxplot`. |
| 5 | `plt.figure(figsize=(10, 5))` | Crea un lienzo ancho (10×5 pulgadas) para que las 6 cajas quepan cómodas lado a lado. |
| 6 | `plt.boxplot(datos_boxplot, tick_labels=columnas_numericas)` | Dibuja los 6 boxplots juntos y coloca los nombres de `columnas_numericas` debajo de cada caja usando `tick_labels`. Cada caja muestra Q1–Q3, la línea naranja es la mediana y los círculos fuera de los bigotes son candidatos a outliers. |
| 7 | `plt.title("Boxplot de las estadísticas base")` | Coloca el título del gráfico. |
| 8 | `plt.ylabel("Valor base")` | Etiqueta el eje Y. |
| 9 | `plt.show()` | Muestra el gráfico en pantalla. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `labels=columnas_numericas` en vez de `tick_labels=columnas_numericas`?**
   - En Matplotlib ≥ 3.9 `labels` quedó obsoleto y lanza una advertencia (`MatplotlibDeprecationWarning`), y en versiones futuras dará error. `tick_labels` es el nombre moderno correcto.
2. **¿Qué pasa si agregamos `showfliers=False` dentro de `plt.boxplot(...)`?**
   - Ocultaría todos los círculos de outliers (los puntos extremos como Blissey o Shuckle). **Peligroso en EDA** porque oculta visualmente valores extremos que justo queremos inspeccionar.

---

## Celda de código #10 — Detección matemática de outliers (regla IQR) y asimetría (Celda 19 del notebook)

**¿Qué hace esta celda en cristiano?**
Para cada una de las 6 estadísticas calcula los cuartiles Q1 y Q3, el rango intercuartílico ([[mediana-y-cuartiles|IQR]]), los límites inferior y superior de la regla de Tukey ($1.5 \times \text{IQR}$), cuenta cuántos Pokémon se salen de esos límites ([[outliers]]) y calcula la [[asimetria|asimetría (skewness)]].

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `for columna in columnas_numericas:` | Repite todo el cálculo una vez por cada estadística (`HP`, `Attack`, `Defense`, `SpAtk`, `SpDef`, `Speed`). |
| 2 | `    q1 = df[columna].quantile(0.25)` | Calcula el primer cuartil (percentil 25%): el 25% de los Pokémon está por debajo de `q1`. |
| 3 | `    q3 = df[columna].quantile(0.75)` | Calcula el tercer cuartil (percentil 75%): el 75% de los Pokémon está por debajo de `q3`. |
| 4 | `    iqr = q3 - q1` | Calcula el **rango intercuartílico** (ancho de la caja central donde vive el 50% del medio de los datos). |
| 5 | `    limite_inferior = q1 - 1.5 * iqr` | Define el bigote inferior de Tukey: todo valor por debajo se marca como outlier bajo. |
| 6 | `    limite_superior = q3 + 1.5 * iqr` | Define el bigote superior de Tukey: todo valor por encima se marca como outlier alto. |
| 8 | `    cantidad_outliers = 0` | Inicializa en 0 el contador de outliers para esta columna. |
| 9 | `    for valor in df[columna]:` | Recorre uno por uno los 800 valores de esa estadística. |
| 10 | `        if valor < limite_inferior or valor > limite_superior:` | Comprueba si el valor está fuera del intervalo válido (demasiado bajo **o** demasiado alto). |
| 11 | `            cantidad_outliers = cantidad_outliers + 1` | Si está fuera de límites, suma 1 al contador. |
| 13 | `    asimetria = round(df[columna].skew(), 2)` | Calcula la [[asimetria|asimetría]] de la distribución y la redondea a 2 decimales (`> 0` significa cola derecha más larga, `≈ 0` es simétrica). |
| 14 | `    print(columna, "\| límites:", limite_inferior, "a", limite_superior,` | Imprime el nombre de la columna y el rango de límites normales (continúa en la línea siguiente porque está dentro del paréntesis de `print`). |
| 15 | `          "\| outliers:", cantidad_outliers, "\| asimetría:", asimetria)` | Termina de imprimir el total de outliers encontrados y el valor de asimetría. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `or` por `and` en la línea 10 (`valor < limite_inferior and valor > limite_superior`)?**
   - **Fallo silencioso:** ningún número puede ser al mismo tiempo menor que el límite inferior y mayor que el límite superior. Siempre daría `0 outliers` en todas las columnas sin lanzar error.
   - *Qué decir al profe:* "Usamos `or` porque basta con violar uno de los dos extremos para ser atípico; con `and` la condición sería imposible y ocultaría todos los outliers."
2. **¿Qué pasa si cambiamos `1.5 * iqr` por `3.0 * iqr`?**
   - Pasarías de detectar outliers "moderados" a solo outliers "extremos" (bigotes el doble de largos), así que contarías muchos menos outliers.
3. **¿Por qué después de detectar estos outliers NO los eliminamos del dataset?**
   - Porque no son errores de sensor ni de tipeo: son Pokémon legítimos (y muchos son legendarios o formas Mega). Borrarlos destruiría precisamente ejemplos valiosos de la clase minoritaria `Legendary`.

---

## Celda de código #11 — Identificar qué Pokémon tienen el máximo y mínimo de cada stat (Celda 20 del notebook)

**¿Qué hace esta celda en cristiano?**
Busca quién es el Pokémon más alto y quién es el más bajo en cada estadística (por ejemplo Blissey con 255 de HP, Shedinja con 1 de HP, Shuckle con 230 de Defense) para confirmar con nombres reales que los extremos no son errores de captura.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# ¿Quiénes son los extremos?` | Comentario descriptivo. |
| 2 | `for columna in columnas_numericas:` | Recorre las 6 estadísticas base una por una. |
| 3 | `    nombre_max = df.loc[df[columna].idxmax(), "Name"]` | `df[columna].idxmax()` devuelve el **índice (número de fila)** donde está el valor máximo de esa columna; luego `df.loc[indice, "Name"]` busca el nombre del Pokémon en esa fila. |
| 4 | `    nombre_min = df.loc[df[columna].idxmin(), "Name"]` | Igual pero buscando el índice del valor mínimo con `idxmin()` y trayendo su `"Name"`. |
| 5 | `    print(columna, "-> máximo:", df[columna].max(), "(", nombre_max, ")",` | Imprime el nombre de la stat, el valor numérico máximo (`.max()`) y el nombre de ese Pokémon (continúa en la siguiente línea). |
| 6 | `          "\| mínimo:", df[columna].min(), "(", nombre_min, ")")` | Termina imprimiendo el valor mínimo (`.min()`) y el Pokémon correspondiente. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si usamos `df[columna].max()` en lugar de `df[columna].idxmax()` dentro de `df.loc[...]`?**
   - `max()` devuelve el **valor** (por ejemplo `255` en HP), NO la posición de la fila de Blissey (que es otro índice). `df.loc[255, "Name"]` te daría un Pokémon totalmente equivocado (el que está en la fila 255) o un `KeyError` si el máximo supera 799.
   - *Qué decir al profe:* "`.max()` da cuánto vale el máximo; `.idxmax()` da **dónde** (en qué índice) está ese máximo, que es lo que necesita `.loc` para rescatar el nombre correcto."

---

## Celda de código #12 — Promedio de estadísticas por clase `Legendary` (Celda 22 del notebook)

**¿Qué hace esta celda en cristiano?**
Agrupa los 800 Pokémon en dos grupos (`False` = no legendarios y `True` = legendarios) y calcula el promedio de cada una de las 6 estadísticas en cada grupo para ver si realmente existe diferencia (señal predictiva) entre ambas clases.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `df.groupby("Legendary")[columnas_numericas].mean().round(1)` | Paso a paso: `df.groupby("Legendary")` divide la tabla en 2 grupos (`False` y `True`); `[columnas_numericas]` selecciona solo las 6 stats; `.mean()` calcula la [[media]] de cada grupo; `.round(1)` redondea a 1 decimal para leerlo limpio. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `.mean()` por `.median()`?**
   - Mostraría la [[mediana-y-cuartiles|mediana]] de cada grupo en vez de la media. Como hay outliers altos (Blissey, Shuckle), la mediana es más robusta a extremos y confirmaría igualmente que los legendarios tienen estadísticas mucho más altas en las 6 columnas.
2. **¿Qué pasa si quitamos `[columnas_numericas]` y hacemos `df.groupby("Legendary").mean()`?**
   - En Pandas 2.x lanzaría un **`TypeError`** porque intentaría sacar el promedio de columnas de texto (`Name`, `Type1`, `Type2`). Tendrías que pasar `numeric_only=True` (y aun así mezclaría `Num` y `Generation`, que no tienen sentido promediar).

---

## Celda de código #13 — Matriz de correlación y mapa de calor (Celda 23 del notebook)

**¿Qué hace esta celda en cristiano?**
Calcula la [[correlacion-de-pearson|correlación de Pearson]] entre todas las parejas de estadísticas numéricas (tabla 6×6) y dibuja un mapa de calor con colores de azul (-1) a rojo (+1) y el número escrito en el centro de cada casilla. Sirve para verificar si alguna columna es redundante (correlación > 0.9).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `correlacion = df[columnas_numericas].corr()` | Calcula la matriz 6×6 de correlaciones de Pearson (valores entre -1 y +1; la diagonal siempre es 1.0 porque cada columna correlaciona perfecto consigo misma). |
| 3 | `plt.figure(figsize=(7, 6))` | Crea un lienzo cuadrado de 7×6 pulgadas. |
| 4 | `plt.imshow(correlacion, cmap="RdBu_r", vmin=-1, vmax=1)` | Pinta la matriz como una imagen de cuadraditos de colores. `cmap="RdBu_r"` es la paleta Rojo-Azul invertida (azul = negativo, blanco = 0, rojo = positivo). `vmin=-1, vmax=1` fija los extremos de color en el rango teórico real de la correlación. |
| 5 | `plt.colorbar(label="Correlación de Pearson")` | Añade la barra lateral que traduce cada color a su número. |
| 6 | `plt.xticks(range(len(columnas_numericas)), columnas_numericas, rotation=45)` | Pone los nombres de las 6 stats en las posiciones `0..5` del eje X y los gira 45° para que no se superpongan. |
| 7 | `plt.yticks(range(len(columnas_numericas)), columnas_numericas)` | Pone los nombres de las 6 stats en el eje Y. |
| 8 | `for i in range(len(columnas_numericas)):` | Bucle externo: recorre las filas `i = 0..5` de la matriz. |
| 9 | `    for j in range(len(columnas_numericas)):` | Bucle interno: recorre las columnas `j = 0..5` de la matriz (total 36 casillas). |
| 10 | `        valor = round(correlacion.iloc[i, j], 2)` | Extrae por posición el valor de correlación en fila `i`, columna `j`, redondeado a 2 decimales. |
| 11 | `        # Texto blanco sobre celdas oscuras` | Comentario que explica el `if` siguiente. |
| 12 | `        if abs(valor) > 0.7:` | Si el valor absoluto supera 0.7 (rojo muy oscuro o azul muy oscuro, como la diagonal `1.0`), el texto negro apenas se leería. |
| 13 | `            color_texto = "white"` | Por eso elige texto blanco para buen contraste. |
| 14 | `        else:` | Para cualquier casilla más clara (`-0.7` a `+0.7`)... |
| 15 | `            color_texto = "black"` | ...elige texto negro. |
| 16 | `        plt.text(j, i, valor, ha="center", va="center", color=color_texto)` | Escribe el número en la coordenada `(x=j, y=i)` — **ojo al orden `(j, i)`**: en gráficos `x` es la columna `j` e `y` es la fila `i` — centrado horizontal (`ha="center"`) y verticalmente (`va="center"`). |
| 17 | `plt.title("Matriz de correlación")` | Coloca el título del gráfico. |
| 18 | `plt.show()` | Muestra el mapa de calor. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `vmin=-1, vmax=1` de `plt.imshow`?**
   - Matplotlib ajustaría la escala automáticamente al mínimo y máximo reales de esta matriz (que son `0.02` y `1.0`). Entonces `0.02` se pintaría de **azul intenso** como si fuera una correlación negativa fuerte (-1), engañando al lector. Fijar `vmin=-1, vmax=1` garantiza honestidad visual.
2. **¿Qué pasa si invertimos `(j, i)` por `(i, j)` en `plt.text(i, j, valor, ...)`?**
   - Como la matriz de correlación es **simétrica** (`corr(A, B) == corr(B, A)`), aquí daría lo mismo por pura suerte, **pero en cualquier matriz no simétrica** (como una matriz de confusión) te pondría los números traspuestos en las casillas equivocadas. En `plt.text(x, y, ...)` siempre va primero la columna `j` (`x`) y luego la fila `i` (`y`).
3. **¿Qué pasaría si encontráramos dos columnas con correlación `0.98`?**
   - Tendrían información casi duplicada (multicolinealidad); evaluaríamos eliminar una de ellas. Aquí la máxima fue `0.51`, así que conservamos las 6.

---

## Celda de código #14 — Gráfico de barras horizontales de `Type1` (Celda 25 del notebook)

**¿Qué hace esta celda en cristiano?**
Cuenta cuántos Pokémon existen de cada tipo primario (`Type1`), los ordena de menor a mayor frecuencia y dibuja un gráfico de barras horizontales para ver fácilmente cuáles son los tipos más comunes (Water, Normal) y los más raros (Flying).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `conteo_tipos = df["Type1"].value_counts().sort_values()` | Cuenta las apariciones de cada tipo en `Type1` (18 categorías) y las ordena de menor a mayor (`.sort_values()` ascendente). Se ordena ascendente porque `plt.barh` dibuja desde abajo hacia arriba, así el tipo más grande queda **arriba**. |
| 3 | `plt.figure(figsize=(7, 6))` | Crea el lienzo de 7×6 pulgadas (alto suficiente para 18 barras legibles). |
| 4 | `plt.barh(conteo_tipos.index, conteo_tipos.values, color=COLOR_AZUL)` | Dibuja barras horizontales (`barh` = *bar horizontal*): eje Y = nombres de tipos (`.index`), largo de cada barra = cantidad de Pokémon (`.values`). |
| 5 | `plt.title("Cantidad de Pokémon por tipo primario (Type1)")` | Pone el título. |
| 6 | `plt.xlabel("Cantidad")` | Etiqueta el eje X (en barras horizontales la cantidad va en X). |
| 7 | `plt.show()` | Muestra el gráfico. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `.sort_values()`?**
   - `value_counts()` devuelve de mayor a menor; como `barh` empieza a dibujar desde abajo (`y=0`), el tipo más frecuente (`Water`) quedaría abajo del todo y el más raro (`Flying`) arriba, que visualmente se lee al revés de lo habitual.
2. **¿Qué pasa si usamos `plt.bar(...)` en vez de `plt.barh(...)`?**
   - Las 18 etiquetas de texto (`Water`, `Normal`, `Electric`, `Fighting`...) quedarían amontonadas y chocando en el eje X. Las barras horizontales son ideales cuando tienes muchas categorías con texto.

---

## Celda de código #15 — Lectura del CSV en Python nativo (Celda 29 del notebook)

**¿Qué hace esta celda en cristiano?**
Empieza la implementación **sin Pandas y sin scikit-learn**. Abre `PokemonData.csv` usando solo el módulo `csv` de Python, convierte cada fila en un diccionario `{nombre_columna: valor_en_texto}` y guarda los 800 diccionarios en la lista `filas`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Leer el CSV: cada fila es un diccionario {columna: valor}` | Comentario que resume el formato de salida. |
| 2 | `filas = []` | Crea una lista vacía donde iremos guardando cada Pokémon como un diccionario. |
| 3 | `archivo = open("PokemonData.csv", "r", encoding="utf-8-sig")` | Abre el archivo en modo lectura (`"r"`), quitando el BOM con `"utf-8-sig"` para que la primera clave sea `"Num"` y no `"\ufeffNum"`. |
| 4 | `lector = csv.DictReader(archivo)` | Envuelve el archivo en un `DictReader`: lee la primera línea del CSV como encabezados y entrega cada fila siguiente como un diccionario `{columna: texto}`. |
| 5 | `for fila in lector:` | Recorre una por una las 800 filas que va entregando el `lector`. |
| 6 | `    filas.append(fila)` | Añade el diccionario de esa fila a nuestra lista `filas` en memoria. |
| 7 | `archivo.close()` | Cierra el archivo para liberar el recurso del sistema operativo (buena práctica obligatoria cuando se usa `open()` sin `with`). |
| 9 | `print("Filas leídas:", len(filas))` | Verifica que se hayan cargado exactamente 800 filas. |
| 10 | `print("Primera fila:", filas[0])` | Muestra el primer Pokémon (`Bulbasaur`) como diccionario para ver que todo llegó como texto (`'45'`, `'FALSE'`, etc.). |

### Conceptos y generalidades
- **`csv.DictReader` vs `csv.reader`:** `csv.reader` devuelve cada fila como una lista (`['1', 'Bulbasaur', 'Grass', ...]`), lo que te obliga a recordar qué número de columna era cada cosa (`fila[4]`). `DictReader` permite escribir `fila["HP"]`, mucho más claro y menos propenso a errores.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `"r"` por `"w"` en `open("PokemonData.csv", "w", ...)`?**
   - **DESASTRE:** el modo `"w"` (write) **borra por completo** el contenido de `PokemonData.csv` dejándolo vacío (0 bytes) y además fallaría al intentar leerlo. Siempre `"r"` para leer.
2. **¿Qué pasa si quitamos `encoding="utf-8-sig"` y dejamos `encoding="utf-8"`?**
   - Igual que en Pandas, la clave del primer campo sería `"\ufeffNum"` en lugar de `"Num"`. Luego en la Celda #16 `"Num"` no coincidiría con `"\ufeffNum"`, ¡así que `Num` NO se eliminaría! (un fallo silencioso gravísimo).

---

## Celda de código #16 — Técnica 1 nativa: eliminar `Num` y `Name` (Celda 31 del notebook)

**¿Qué hace esta celda en cristiano?**
Recorre los 800 diccionarios de `filas` y crea una lista nueva `filas_limpias` donde cada diccionario copia todas las columnas **excepto** los identificadores `Num` y `Name`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `columnas_a_eliminar = ["Num", "Name"]` | Define la lista de identificadores que no deben entrar a la red neuronal (evitan [[sobreajuste]] y fuga por orden de Pokédex). |
| 3 | `filas_limpias = []` | Crea una lista nueva para guardar las filas sin `Num` ni `Name` (dejando intacta la lista original `filas`, que volveremos a necesitar en Weka, Celda #31). |
| 4 | `for fila in filas:` | Recorre cada Pokémon original. |
| 5 | `    nueva_fila = {}` | Crea un diccionario vacío para la versión limpia de ese Pokémon. |
| 6 | `    for columna in fila:` | Recorre cada nombre de columna (clave) del diccionario `fila`. |
| 7 | `        if columna not in columnas_a_eliminar:` | Pregunta: *"¿esta columna NO está en la lista negra (`Num`, `Name`)?"*. |
| 8 | `            nueva_fila[columna] = fila[columna]` | Si no está prohibida, copia la clave y su valor a `nueva_fila`. |
| 9 | `    filas_limpias.append(nueva_fila)` | Guarda el diccionario limpio (ya con 10 columnas) en `filas_limpias`. |
| 11 | `print("Columnas restantes:", list(filas_limpias[0].keys()))` | Imprime las claves del primer diccionario para confirmar que quedan 10 columnas y ya no están `Num` ni `Name`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en lugar de crear `filas_limpias` borráramos con `del fila["Num"]` directamente sobre `filas`?**
   - Modificaría `filas` en sitio (*in-place*). Cuando llegaras a la Celda #31 (generar el archivo ARFF de Weka que **sí necesita** `fila["Num"]` y `fila["Name"]` para que Weka sea quien los elimine), saltaría un **`KeyError: 'Num'`**.
   - *Qué decir al profe:* "Construir una copia limpia (`filas_limpias`) preserva `filas` intacto para poder reutilizar los datos crudos al exportar a Weka, y evita efectos secundarios si re-ejecutas la celda."
2. **¿Qué pasa si cambiamos `not in` por `in` en la línea 7?**
   - Haría justo lo contrario: se quedaría **solo** con `Num` y `Name` y borraría todas las estadísticas, tipos y etiqueta.

---

## Celda de código #17 — Técnica 2 nativa: imputar `Type2` con `"None"` (Celda 33 del notebook)

**¿Qué hace esta celda en cristiano?**
Recorre los 800 Pokémon y, cada vez que encuentra un `Type2` vacío (`""`), lo reemplaza por el texto `"None"` para representar explícitamente *"no tiene segundo tipo"*, contando cuántos valores imputó (debe dar 386).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# En el CSV, un valor faltante llega como texto vacío ""` | Comentario clave: en `csv.DictReader` los huecos NO son `None` ni `NaN`, son el string vacío `""`. |
| 2 | `cantidad_imputados = 0` | Contador para verificar que imputamos exactamente los 386 huecos detectados en el EDA. |
| 3 | `for fila in filas_limpias:` | Recorre cada Pokémon de `filas_limpias`. |
| 4 | `    if fila["Type2"] == "":` | Comprueba si la celda `Type2` llegó vacía desde el CSV. |
| 5 | `        fila["Type2"] = "None"` | Rellena ese hueco con la constante de texto `"None"` (ojo: el string `"None"`, NO el objeto nulo `None` de Python). |
| 6 | `        cantidad_imputados = cantidad_imputados + 1` | Suma 1 al contador de imputaciones. |
| 8 | `print("Valores imputados en Type2:", cantidad_imputados)` | Imprime `386`, confirmando que coincide con `df.isna().sum()`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos `if fila["Type2"] is None:` en vez de `if fila["Type2"] == "":`?**
   - **Fallo silencioso:** `csv.DictReader` guarda celdas vacías como `""` (string vacío), nunca como `None`. La condición jamás se cumpliría, `cantidad_imputados` sería `0`, y luego One-Hot crearía una columna con nombre roto `"Type2_"` en vez de `"Type2_None"`.
2. **¿Qué pasa si ponemos `fila["Type2"] = None` (sin comillas) en vez de `"None"` (con comillas)?**
   - En la Celda #19 al hacer `valores_unicos.sort()`, Python intentaría comparar `None` con textos (`"Fire"`, `"Water"`) y lanzaría **`TypeError: '<' not supported between instances of 'NoneType' and 'str'`**. Y aunque no ordenaras, `columna + "_" + categoria` también fallaría al concatenar texto con `None`.
3. **¿Qué pasa si imputáramos `Type2` con la moda (`"Flying"`) en vez de `"None"`?**
   - Inventaríamos que 386 Pokémon de un solo tipo (como Pikachu o Charmander) son tipo Volador, metiendo ruido masivo y destruyendo la señal real de "tiene un solo tipo".

---

## Celda de código #18 — Convertir la etiqueta `Legendary` a `0/1` en Python nativo (Celda 35 del notebook)

**¿Qué hace esta celda en cristiano?**
Transforma la columna objetivo `Legendary` del texto `"TRUE"`/`"FALSE"` (como viene en el CSV) a números binarios `1` y `0` que una [[red-neuronal]] pueda procesar.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Etiqueta: TRUE -> 1, FALSE -> 0` | Comentario que resume el mapeo binario. |
| 2 | `for fila in filas_limpias:` | Recorre cada Pokémon. |
| 3 | `    if fila["Legendary"] == "TRUE":` | Revisa si el texto en la columna es exactamente `"TRUE"` (en mayúsculas, tal como viene en `PokemonData.csv`). |
| 4 | `        fila["Legendary"] = 1` | Si es legendario, asigna el entero `1` (clase positiva). |
| 5 | `    else:` | Si no era `"TRUE"` (es `"FALSE"`)... |
| 6 | `        fila["Legendary"] = 0` | ...asigna el entero `0` (clase negativa). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ejecutamos esta celda DOS veces seguidas sin re-ejecutar las celdas anteriores?**
   - **Trampa clásica de notebooks:** la primera vez `"TRUE"` se convierte en el entero `1`. La segunda vez, `1 == "TRUE"` es `False`, ¡así que cae al `else` y convierte **TODOS** los legendarios en `0`! (destruiría toda la etiqueta silenciosamente).
   - *Qué decir al profe:* "Como sobrescribe `fila["Legendary"]` in-place, si se corre dos veces seguidas `1 == 'TRUE'` da falso y borra todos los 1s. Para evitarlo habría que chequear `in ('TRUE', 1)` o ejecutar el notebook en orden."
2. **¿Qué pasa si ponemos `if fila["Legendary"] == "True":` (solo T mayúscula)?**
   - Como el CSV trae `"TRUE"` en mayúsculas completas, nunca coincidiría y todos los Pokémon quedarían marcados como `0` (0% legendarios).

---

## Celda de código #19 — Técnica 3 nativa (Paso A): descubrir categorías únicas (Celda 36 del notebook)

**¿Qué hace esta celda en cristiano?**
Este es el equivalente manual del **`.fit()`** de `OneHotEncoder`. Para cada una de las 3 columnas categóricas (`Type1`, `Type2`, `Generation`), busca todos sus valores únicos sin repetir, los ordena alfabéticamente y los guarda en el diccionario `categorias`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `columnas_categoricas = ["Type1", "Type2", "Generation"]` | Define qué columnas se codificarán con [[one-hot-encoding|One-Hot]]. Incluye `Generation` porque aunque son dígitos (`"1"`..`"6"`), son etiquetas sin orden aritmético. |
| 3 | `# Paso A: encontrar las categorías únicas de cada columna` | Comentario que marca esta fase como el "aprendizaje" de categorías. |
| 4 | `categorias = {}` | Diccionario vacío donde guardaremos `{nombre_columna: lista_ordenada_de_categorias}`. |
| 5 | `for columna in columnas_categoricas:` | Recorre `Type1`, luego `Type2`, luego `Generation`. |
| 6 | `    valores_unicos = []` | Lista temporal para juntar los valores distintos de esta columna. |
| 7 | `    for fila in filas_limpias:` | Recorre los 800 Pokémon. |
| 8 | `        valor = fila[columna]` | Lee el valor de la columna en ese Pokémon (ej. `"Grass"`). |
| 9 | `        if valor not in valores_unicos:` | Si todavía no habíamos visto esa categoría... |
| 10 | `            valores_unicos.append(valor)` | ...la agregamos a `valores_unicos`. |
| 11 | `    valores_unicos.sort()` | Ordena alfabéticamente la lista (`Bug`, `Dark`, ..., `Water`). Esto es clave para que el orden de columnas sea **idéntico** al de `OneHotEncoder` de scikit-learn. |
| 12 | `    categorias[columna] = valores_unicos` | Guarda la lista ordenada en el diccionario `categorias` bajo la clave de esa columna. |
| 13 | `    print(columna, "->", len(valores_unicos), "categorías:", valores_unicos)` | Muestra cuántas categorías encontró (18 en `Type1`, 19 en `Type2` incluyendo `"None"`, 6 en `Generation` → total 43). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `valores_unicos.sort()`?**
   - Las categorías quedarían en el orden en que aparecieron en el CSV (`Grass`, `Fire`, `Water`...). El modelo entrenaría igual, **pero** en la verificación de la Celda #29 (`list(df_nativo.columns) == list(df_sklearn.columns)`) daría **`False`** porque scikit-learn ordena las categorías alfabéticamente.
2. **¿Por qué `Type2` tiene 19 categorías mientras `Type1` tiene 18?**
   - Porque existen 18 tipos de Pokémon, y en `Type2` añadimos la categoría artificial `"None"` para los 386 Pokémon de un solo tipo ($18 + 1 = 19$).

---

## Celda de código #20 — Técnica 3 nativa (Paso B): construir las columnas One-Hot (Celda 37 del notebook)

**¿Qué hace esta celda en cristiano?**
Este es el equivalente manual del **`.transform()`** de `OneHotEncoder` (además de convertir los números de texto a `float`). Reconstruye los 800 Pokémon en `filas_codificadas`: primero pone las 6 stats como números decimales, luego crea 43 columnas binarias `0/1` (una por cada categoría) y al final agrega la etiqueta `Legendary`. Total: $6 + 43 + 1 = 50$ columnas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Paso B: construir las filas nuevas con una columna 0/1 por categoría` | Comentario descriptivo. |
| 2 | `filas_codificadas = []` | Lista vacía donde guardaremos las 800 filas ya numéricas y codificadas. |
| 3 | `for fila in filas_limpias:` | Recorre cada Pokémon limpio. |
| 4 | `    nueva_fila = {}` | Crea el nuevo diccionario que tendrá 50 claves numéricas para ese Pokémon. |
| 6 | `    # Numéricas: de texto a número` | Comentario de sección. |
| 7 | `    for columna in columnas_numericas:` | Recorre las 6 estadísticas base (`HP`, `Attack`, ..., `Speed`). |
| 8 | `        nueva_fila[columna] = float(fila[columna])` | Convierte el texto (ej. `"45"`) a número decimal (`45.0`) para poder hacer aritmética en el Z-score. |
| 10 | `    # Categóricas: 1 en su categoría, 0 en las demás` | Comentario que resume el [[one-hot-encoding]]. |
| 11 | `    for columna in columnas_categoricas:` | Recorre `Type1`, `Type2`, `Generation`. |
| 12 | `        for categoria in categorias[columna]:` | Recorre cada categoría posible de esa columna (18 + 19 + 6 = 43 vueltas). |
| 13 | `            nombre_columna = columna + "_" + categoria` | Arma el nombre exacto de la columna binaria, igual que scikit-learn (ej. `"Type1_Grass"`, `"Generation_1"`). |
| 14 | `            if fila[columna] == categoria:` | Pregunta si este Pokémon pertenece exactamente a esa categoría. |
| 15 | `                nueva_fila[nombre_columna] = 1` | Si coincide, enciende ese interruptor con `1`. |
| 16 | `            else:` | Para todas las demás categorías... |
| 17 | `                nueva_fila[nombre_columna] = 0` | ...deja el interruptor apagado con `0`. |
| 19 | `    nueva_fila["Legendary"] = fila["Legendary"]` | Coloca la etiqueta `0`/`1` al final de la fila. |
| 20 | `    filas_codificadas.append(nueva_fila)` | Guarda la fila terminada de 50 columnas en `filas_codificadas`. |
| 22 | `print("Columnas después de One-Hot:", len(filas_codificadas[0]))` | Confirma que ahora cada fila tiene **50 columnas** (6 numéricas + 43 One-Hot + 1 etiqueta). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `float(...)` en la línea 8 y dejamos `nueva_fila[columna] = fila[columna]`?**
   - Los números seguirían siendo texto (`"45"`). En la siguiente celda (Celda #21, línea 9: `suma = suma + fila[columna]`) Python lanzaría **`TypeError: unsupported operand type(s) for +: 'int' and 'str'`**.
2. **¿Qué pasa si usáramos `Label Encoding` (Water=1, Fire=2, Grass=3...) en vez de One-Hot?**
   - La red neuronal asumiría un orden y una distancia falsa: que `Grass (3)` es "más grande" que `Water (1)` y que `Fire (2)` es el punto medio entre ambos. Con [[one-hot-encoding|One-Hot]] todos los tipos están a la misma distancia matemática.
3. **¿Por qué aquí NO quitamos una categoría por columna (como `drop_first=True`)?**
   - En regresión lineal pura quitar una columna evita multicolinealidad exacta (*dummy variable trap*), pero en redes neuronales (y cuando comparamos 1 a 1 con `OneHotEncoder()` por defecto y con Weka) conservar todas las categorías mantiene simetría y no perjudica a una red regularizada.

---

## Celda de código #21 — Técnica 4 nativa (Paso A): calcular media y desviación estándar (Celda 39 del notebook)

**¿Qué hace esta celda en cristiano?**
Es el equivalente manual del **`.fit()`** de `StandardScaler`. Calcula a mano la [[media]] ($\mu$) y la [[desviacion-estandar|desviación estándar poblacional]] ($\sigma$, dividiendo entre $n$) de cada una de las 6 estadísticas numéricas y las guarda en dos diccionarios.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `n = len(filas_codificadas)` | Guarda la cantidad total de filas (`800`). |
| 2 | `medias = {}` | Diccionario vacío donde guardaremos la media $\mu$ de cada columna numérica. |
| 3 | `desviaciones = {}` | Diccionario vacío donde guardaremos la desviación estándar $\sigma$ de cada columna numérica. |
| 5 | `for columna in columnas_numericas:` | Recorre solo las 6 estadísticas numéricas (¡NO las columnas 0/1 de One-Hot ni `Legendary`!). |
| 6 | `    # Media` | Comentario de sección. |
| 7 | `    suma = 0` | Inicializa el acumulador de la suma en `0`. |
| 8 | `    for fila in filas_codificadas:` | Recorre los 800 Pokémon. |
| 9 | `        suma = suma + fila[columna]` | Va sumando todos los valores de esa estadística ($\sum x_i$). |
| 10 | `    media = suma / n` | Divide la suma entre 800 para obtener la media $\mu = \frac{1}{n}\sum x_i$. |
| 12 | `    # Desviación estándar poblacional` | Comentario clave: aquí dividimos entre `n`, no `n - 1`. |
| 13 | `    suma_cuadrados = 0` | Inicializa en `0` el acumulador de desviaciones al cuadrado. |
| 14 | `    for fila in filas_codificadas:` | Recorre otra vez los 800 Pokémon. |
| 15 | `        suma_cuadrados = suma_cuadrados + (fila[columna] - media) ** 2` | Acumula $(x_i - \mu)^2$: eleva al cuadrado para que las diferencias negativas y positivas no se cancelen entre sí. |
| 16 | `    desviacion = math.sqrt(suma_cuadrados / n)` | Divide entre `n` (varianza poblacional) y saca raíz cuadrada con `math.sqrt` para volver a las unidades originales ($\sigma = \sqrt{\frac{1}{n}\sum (x_i - \mu)^2}$). |
| 18 | `    medias[columna] = media` | Guarda la media calculada en el diccionario `medias`. |
| 19 | `    desviaciones[columna] = desviacion` | Guarda la desviación calculada en el diccionario `desviaciones`. |
| 20 | `    print(columna, "-> media:", round(media, 3), "\| desviación:", round(desviacion, 3))` | Muestra $\mu$ y $\sigma$ redondeadas a 3 decimales para compararlas luego con `StandardScaler`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en la línea 16 dividimos entre `n - 1` en vez de `n`?**
   - Calcularíamos la desviación estándar **muestral** (igual que Weka y `pandas.std()`), pero ligeramente diferente a `StandardScaler` de scikit-learn (que divide entre `n`). En la Celda #29 la diferencia máxima entre nativo y sklearn subiría de $10^{-15}$ a ~`0.005`.
   - *Qué decir al profe:* "Dividimos entre `n` (poblacional) para igualar exactamente a `StandardScaler` de scikit-learn; si dividiéramos entre `n - 1` igualaríamos a Weka."
2. **¿Qué pasa si quitamos el `** 2` en la línea 15 (`fila[columna] - media`)?**
   - Por definición matemática, la suma de las diferencias respecto a la media siempre da **0** (los positivos cancelan a los negativos). Entonces `desviacion` sería `0.0` y en la siguiente celda saltaría `ZeroDivisionError` al dividir entre 0.
3. **¿Qué pasa si estandarizáramos también las columnas One-Hot (`0/1`) o `Legendary`?**
   - Estandarizar `Legendary` destruiría la etiqueta de clasificación (dejaría de ser 0 y 1 y ya no podrías entrenar un clasificador). Y estandarizar columnas One-Hot raras les daría valores enormes y perderían su interpretación limpia de "presencia/ausencia (0/1)".

---

## Celda de código #22 — Técnica 4 nativa (Paso B): aplicar Z-score y verificar media ~0 (Celda 40 del notebook)

**¿Qué hace esta celda en cristiano?**
Es el equivalente manual del **`.transform()`** de `StandardScaler`. Aplica la fórmula [[estandarizacion-z-score|$z = \frac{x - \mu}{\sigma}$]] a cada valor de las 6 estadísticas numéricas y luego comprueba que la nueva media de cada columna haya quedado prácticamente en `0.0`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Aplicar z = (x - media) / desviación` | Comentario con la fórmula de estandarización Z-score. |
| 2 | `for fila in filas_codificadas:` | Recorre los 800 Pokémon. |
| 3 | `    for columna in columnas_numericas:` | Recorre las 6 estadísticas numéricas de cada Pokémon. |
| 4 | `        fila[columna] = (fila[columna] - medias[columna]) / desviaciones[columna]` | Resta la media de esa columna (centra en 0) y divide entre su desviación estándar (deja la dispersión en 1). Sobrescribe el valor en la fila. |
| 6 | `# Comprobación: ahora la media debe ser ~0` | Comentario de verificación. |
| 7 | `for columna in columnas_numericas:` | Recorre cada una de las 6 estadísticas ya estandarizadas. |
| 8 | `    suma = 0` | Inicializa el acumulador en 0. |
| 9 | `    for fila in filas_codificadas:` | Recorre todos los Pokémon. |
| 10 | `        suma = suma + fila[columna]` | Suma los nuevos valores estandarizados $z$. |
| 11 | `    print(columna, "-> nueva media:", round(suma / n, 6))` | Imprime la nueva media redondeada a 6 decimales (debe salir `0.0` o `-0.0`, confirmando que el Z-score funcionó). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si olvidamos los paréntesis en la línea 4 y escribimos `fila[columna] - medias[columna] / desviaciones[columna]`?**
   - Por precedencia matemática de operadores, Python haría primero la división y luego la resta ($x - \frac{\mu}{\sigma}$ en vez de $\frac{x - \mu}{\sigma}$). Los valores seguirían estando en escala ~50–250 y la nueva media NO sería 0 (¡la comprobación de las líneas 7–11 nos delataría de inmediato!).
2. **¿Qué pasa si una columna tuviera todos sus valores iguales (constante, $\sigma = 0$)?**
   - Aquí lanzaría `ZeroDivisionError`. En cambio `StandardScaler` de scikit-learn protege ese caso sustituyendo internamente $\sigma = 0$ por $1$ para no dividir entre cero.
3. **¿Por qué aquí aplicamos Z-score sobre los 800 datos juntos y en la Celda #30 decimos que antes de entrenar hay que hacerlo solo con `X_train`?**
   - En las secciones 5.1, 5.2 y 5.5 el objetivo pedagógico es **comparar de forma exacta** las tres herramientas (nativo, sklearn y Weka) sobre el mismo dataset completo. En la sección 5.4 (Celda #30) mostramos el procedimiento correcto previo a entrenar una red neuronal para evitar [[fuga-de-informacion]].

---

## Celda de código #23 — Guardar el CSV preprocesado de Python nativo (Celda 41 del notebook)

**¿Qué hace esta celda en cristiano?**
Escribe la lista `filas_codificadas` (800 filas × 50 columnas) en el archivo `salidas/pokemon_preprocesado_nativo.csv` usando solo el módulo `csv` de Python, para tener el resultado guardado y poder compararlo luego con scikit-learn.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Guardar el resultado` | Comentario descriptivo. |
| 2 | `nombres_columnas = list(filas_codificadas[0].keys())` | Extrae la lista ordenada de los 50 nombres de columna desde el primer diccionario (todos tienen las mismas 50 claves). |
| 4 | `archivo = open("salidas/pokemon_preprocesado_nativo.csv", "w", encoding="utf-8", newline="")` | Abre/crea el archivo en modo escritura (`"w"`), codificación UTF-8 limpia (sin BOM). `newline=""` es **obligatorio** con el módulo `csv` en Windows para que no inserte líneas en blanco extra entre cada fila. |
| 5 | `escritor = csv.DictWriter(archivo, fieldnames=nombres_columnas)` | Crea el escritor de CSV indicando el orden exacto de las 50 columnas con `fieldnames`. |
| 6 | `escritor.writeheader()` | Escribe la primera línea del CSV con los 50 nombres de columna. |
| 7 | `for fila in filas_codificadas:` | Recorre cada uno de los 800 diccionarios codificados. |
| 8 | `    escritor.writerow(fila)` | Escribe los valores de esa fila separados por comas en el orden de `fieldnames`. |
| 9 | `archivo.close()` | Cierra y vacía el búfer al disco (sin cerrar, el archivo podría quedar incompleto o bloqueado en Windows). |
| 11 | `print("Guardado: salidas/pokemon_preprocesado_nativo.csv")` | Confirma la ruta guardada. |
| 12 | `print("Dimensiones:", n, "filas x", len(nombres_columnas), "columnas")` | Muestra `800 filas x 50 columnas`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `newline=""` en Windows?**
   - El módulo `csv` escribe `\r\n` al final de cada fila, y Python en Windows traduce `\n` a `\r\n` otra vez → terminaría escribiendo `\r\r\n`, dejando una **línea vacía entre cada fila** del CSV.
2. **¿Qué pasa si quitamos `escritor.writeheader()`?**
   - El CSV se guardaría sin fila de encabezados. Cuando en la Celda #29 lo leas con `pd.read_csv(...)`, Pandas tomaría al **primer Pokémon (Bulbasaur)** como si fueran los nombres de las columnas, perderías una fila (799 en vez de 800) y la comparación con sklearn fallaría por completo.

---

## Celda de código #24 — Imports de scikit-learn y carga limpia del dataset (Celda 43 del notebook)

**¿Qué hace esta celda en cristiano?**
Inicia la sección 5.2 (preprocesamiento con **scikit-learn**). Importa las tres herramientas de preprocesamiento (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`) y vuelve a cargar `PokemonData.csv` en una tabla fresca llamada `datos` para partir desde cero igual que en la versión nativa.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `from sklearn.impute import SimpleImputer` | Importa el imputador de scikit-learn para rellenar [[valores-faltantes]]. |
| 2 | `from sklearn.preprocessing import OneHotEncoder, StandardScaler` | Importa el codificador [[one-hot-encoding|One-Hot]] y el estandarizador [[estandarizacion-z-score|Z-score]]. |
| 4 | `datos = pd.read_csv("PokemonData.csv", encoding="utf-8-sig")` | Carga de nuevo el archivo original en una variable distinta (`datos`, en vez de modificar `df`), eliminando el BOM con `"utf-8-sig"`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué volvemos a leer `PokemonData.csv` en `datos` en lugar de usar `df`?**
   - Para mantener `df` original limpio e intacto (se vuelve a usar en la Celda #31 para Weka). Si modificáramos `df` directamente, `df["Type2"]` ya no tendría `NaN` y perderíamos los datos crudos originales.

---

## Celda de código #25 — Técnicas 1 y 2 con scikit-learn: eliminar IDs e imputar `Type2` (Celda 44 del notebook)

**¿Qué hace esta celda en cristiano?**
Elimina las columnas identificadoras `Num` y `Name` con Pandas y rellena los 386 valores faltantes de `Type2` con la constante `"None"` usando `SimpleImputer`. Luego verifica que queden 0 faltantes.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Técnica 1: eliminar identificadores` | Comentario descriptivo. |
| 2 | `datos = datos.drop(columns=["Num", "Name"])` | Devuelve un `DataFrame` nuevo sin las columnas `Num` y `Name`, y lo vuelve a asignar a `datos`. |
| 4 | `# Técnica 2: imputar Type2 con "None"` | Comentario descriptivo. |
| 5 | `imputador = SimpleImputer(strategy="constant", fill_value="None")` | Crea el objeto imputador configurado con `strategy="constant"` (rellenar con un valor fijo) y `fill_value="None"` (el texto que irá en cada `NaN`). |
| 6 | `datos[["Type2"]] = imputador.fit_transform(datos[["Type2"]])` | Aplica [[fit-y-transform|`fit_transform`]] pasando `datos[["Type2"]]` con **dobles corchetes** (tabla 2D de 800×1, que es lo que exige scikit-learn) y guarda el resultado de vuelta en la columna `Type2`. |
| 7 | `print("Faltantes en Type2 después de imputar:", datos["Type2"].isna().sum())` | Comprueba que el conteo de nulos en `Type2` ahora sea `0`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si ponemos UN solo corchete `datos["Type2"]` en vez de DOBLE corchete `datos[["Type2"]]` dentro de `fit_transform(...)`?**
   - **Error inmediato (`ValueError: Expected 2D array, got 1D array instead`):** `datos["Type2"]` es una `Series` 1D, pero todos los transformadores de scikit-learn exigen una tabla 2D (`filas × columnas`), aunque sea de 1 sola columna.
   - *Qué decir al profe:* "Los dobles corchetes devuelven un DataFrame 2D de forma `(800, 1)`, que es el formato que exige `SimpleImputer`; con un corchete sería una Series 1D y lanzaría `ValueError`."
2. **¿Qué pasa si cambiamos `strategy="constant", fill_value="None"` por `strategy="most_frequent"`?**
   - Rellenaría los 386 huecos con la moda de `Type2` (`"Flying"`). No daría error de código, pero sería un **error conceptual grave**: inventaría un segundo tipo falso para casi la mitad del dataset.
3. **¿Qué pasa si olvidamos asignar `datos = ...` en `datos.drop(columns=["Num", "Name"])`?**
   - `drop()` por defecto **no modifica la tabla original**, solo devuelve una copia modificada. Sin `datos = ...` (o sin `inplace=True`), `Num` y `Name` seguirían estando dentro de `datos`.

---

## Celda de código #26 — Técnica 3 con scikit-learn: `OneHotEncoder` y etiqueta `0/1` (Celda 45 del notebook)

**¿Qué hace esta celda en cristiano?**
Convierte `Generation` a texto para asegurar que se trate como categoría, aplica `OneHotEncoder` sobre `Type1`, `Type2` y `Generation` generando 43 columnas de `0` y `1`, arma un `DataFrame` con sus nombres limpios y convierte `Legendary` de `True/False` a `1/0`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Técnica 3: One-Hot (Generation como texto para tratarla como categoría)` | Comentario explicativo. |
| 2 | `datos["Generation"] = datos["Generation"].astype(str)` | Convierte los números `1..6` en textos `"1".."6"` para que al nombrar columnas resulte `"Generation_1"` (y no `"Generation_1.0"` o confusión con entero) y quede explícito que es categórica. |
| 4 | `codificador = OneHotEncoder(sparse_output=False, dtype=int)` | Configura `OneHotEncoder`: `sparse_output=False` devuelve una matriz NumPy normal (densa) en lugar de matriz dispersa comprimida; `dtype=int` guarda enteros `0` y `1` en vez de decimales `0.0` y `1.0`. |
| 5 | `matriz_one_hot = codificador.fit_transform(datos[columnas_categoricas])` | Descubre las categorías únicas (`fit`) y crea la matriz de `800 × 43` llena de 0s y 1s (`transform`). |
| 6 | `nombres_one_hot = codificador.get_feature_names_out(columnas_categoricas)` | Pide al codificador los 43 nombres generados automáticamente en formato `columna_categoria` (ej. `"Type1_Bug"`, `"Type2_None"`, `"Generation_1"`). |
| 7 | `df_one_hot = pd.DataFrame(matriz_one_hot, columns=nombres_one_hot)` | Convierte la matriz NumPy en un `DataFrame` de Pandas con esos 43 encabezados. |
| 9 | `# Etiqueta a 0/1` | Comentario descriptivo. |
| 10 | `datos["Legendary"] = datos["Legendary"].astype(int)` | Convierte booleanos de Python/Pandas (`False` → `0`, `True` → `1`). |
| 12 | `print("Columnas One-Hot creadas:", len(nombres_one_hot))` | Imprime `43` (18 de `Type1` + 19 de `Type2` + 6 de `Generation`). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `sparse_output=False` (o lo dejamos en su valor por defecto `True`)?**
   - `matriz_one_hot` sería una **matriz dispersa (CSR sparse matrix)** de SciPy (que ahorra RAM cuando hay miles de ceros). Al intentar pasarla directo a `pd.DataFrame(matriz_one_hot, columns=nombres_one_hot)` fallaría con **`ValueError`** porque Pandas espera un array 2D normal (habría que convertirla con `.toarray()`).
2. **¿Qué pasa si añadimos `drop="first"` dentro de `OneHotEncoder(...)`?**
   - Eliminaría la primera categoría de cada columna (`Type1_Bug`, `Type2_Bug`, `Generation_1`), creando 40 columnas en vez de 43. En la Celda #29 ya NO coincidirían las columnas con Python nativo ni con Weka.
3. **¿Qué pasa si en producción/test apareciera una categoría nueva (por ejemplo un Pokémon de `"Generation_7"`) con este `OneHotEncoder` por defecto?**
   - Por defecto `handle_unknown="error"`, así que lanzaría un **`ValueError`** en tiempo de predicción. En la Práctica 2 verás que dentro del `Pipeline` usamos `handle_unknown="ignore"` para evitar que el modelo explote si aparece una categoría inédita en validación o prueba.

---

## Celda de código #27 — Técnica 4 con scikit-learn: `StandardScaler` (Celda 46 del notebook)

**¿Qué hace esta celda en cristiano?**
Estandariza las 6 estadísticas numéricas usando `StandardScaler` ([[estandarizacion-z-score|Z-score]]), guarda el resultado en `df_escalado` e imprime las medias (`.mean_`) y desviaciones estándar (`.scale_`) aprendidas para ver que coinciden con las calculadas a mano en la Celda #21.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Técnica 4: estandarización Z-score` | Comentario descriptivo. |
| 2 | `escalador = StandardScaler()` | Crea el objeto escalador vacío (todavía no ha visto datos). |
| 3 | `matriz_escalada = escalador.fit_transform(datos[columnas_numericas])` | Calcula media y desviación estándar poblacional ($\div n$) de las 6 stats (`fit`) y aplica $(x - \mu)/\sigma$ (`transform`), devolviendo un array NumPy de `800 × 6`. |
| 4 | `df_escalado = pd.DataFrame(matriz_escalada, columns=columnas_numericas)` | Envuelve ese array NumPy en un `DataFrame` con los nombres `["HP", "Attack", "Defense", "SpAtk", "SpDef", "Speed"]`. |
| 6 | `print("Medias aprendidas:", escalador.mean_.round(3))` | Muestra el atributo `.mean_` (el guion bajo final `_` es la convención de scikit-learn para atributos que solo existen **después** de hacer `fit`). |
| 7 | `print("Desviaciones aprendidas:", escalador.scale_.round(3))` | Muestra `.scale_` (la desviación estándar poblacional usada como divisor para cada una de las 6 columnas). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si usamos `MinMaxScaler()` ([[normalizacion-min-max]]) en lugar de `StandardScaler()`?**
   - Comprimiría cada columna al rango `[0, 1]` usando el mínimo y el máximo. **Problema en este dataset:** como hay outliers reales muy extremos (Blissey con 255 de HP, Shuckle con 230 de Defense), casi todos los demás Pokémon quedarían aplastados en una franja angosta (ej. 0.15 a 0.45). `StandardScaler` maneja mucho mejor los outliers reales porque no depende de los extremos absolutos.
2. **¿Qué pasa si consultamos `escalador.mean_` ANTES de llamar a `fit` o `fit_transform`?**
   - Lanza **`AttributeError: 'StandardScaler' object has no attribute 'mean_'`** porque todavía no ha aprendido nada de los datos.

---

## Celda de código #28 — Unir bloques en `df_sklearn` y guardar CSV (Celda 47 del notebook)

**¿Qué hace esta celda en cristiano?**
Pega lado a lado las 3 piezas procesadas (6 numéricas escaladas + 43 One-Hot + 1 etiqueta `Legendary`) para formar el `DataFrame` final de `800 × 50`, lo guarda en `salidas/pokemon_preprocesado_sklearn.csv` y muestra sus primeras 5 filas.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Unir todo en un solo DataFrame y guardar` | Comentario descriptivo. |
| 2 | `df_sklearn = pd.concat([df_escalado, df_one_hot, datos[["Legendary"]]], axis=1)` | Concatena las 3 tablas **por columnas** (`axis=1`, lado a lado) en el mismo orden exacto que la versión nativa (6 + 43 + 1 = 50 columnas). |
| 3 | `df_sklearn.to_csv("salidas/pokemon_preprocesado_sklearn.csv", index=False)` | Guarda la tabla en disco como CSV. `index=False` evita que Pandas escriba una columna extra inútil `0, 1, 2, ...` al principio del archivo. |
| 5 | `print("Dimensiones:", df_sklearn.shape)` | Imprime `(800, 50)`. |
| 6 | `df_sklearn.head()` | Muestra las primeras 5 filas ya listas para una red neuronal. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si cambiamos `axis=1` por `axis=0` (o quitamos `axis=1`, ya que el defecto es `0`)?**
   - En vez de pegar las tablas lado a lado (`800 × 50`), las apilaría **una debajo de otra** (`2400 × 50`), llenando casi toda la tabla de `NaN` donde las columnas no coinciden.
   - *Qué decir al profe:* "`axis=0` apila filas; `axis=1` pega columnas lado a lado. Sin `axis=1` obtendríamos 2400 filas llenas de `NaN`."
2. **¿Qué pasa si quitamos `index=False` en `to_csv(...)`?**
   - El archivo CSV se guardaría con 51 columnas (una primera columna sin nombre `Unnamed: 0` con `0..799`), desalineándolo respecto a `pokemon_preprocesado_nativo.csv`.

---

## Celda de código #29 — Verificación: Python nativo vs scikit-learn (Celda 49 del notebook)

**¿Qué hace esta celda en cristiano?**
Carga el CSV creado por nuestro código en Python puro (`df_nativo`) y lo compara celda por celda contra `df_sklearn`, verificando dos cosas: (1) que tengan exactamente las mismas 50 columnas en el mismo orden, y (2) cuál es la mayor diferencia numérica en las $800 \times 50 = 40\,000$ casillas (da $\sim 10^{-15}$, o sea idénticos).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `df_nativo = pd.read_csv("salidas/pokemon_preprocesado_nativo.csv")` | Lee el archivo guardado por nuestra implementación nativa en la Celda #23. |
| 3 | `mismas_columnas = list(df_nativo.columns) == list(df_sklearn.columns)` | Compara la lista de nombres de columna de ambas tablas **respetando el orden**. Devuelve `True` solo si los 50 nombres y sus posiciones son idénticos. |
| 4 | `diferencia_maxima = (df_nativo - df_sklearn).abs().max().max()` | Resta las dos tablas casilla a casilla (`800 × 50`); `.abs()` toma el valor absoluto; el primer `.max()` saca el máximo de cada una de las 50 columnas; el segundo `.max()` saca el máximo global de toda la matriz. |
| 6 | `print("¿Mismas columnas y en el mismo orden?:", mismas_columnas)` | Imprime `True`. |
| 7 | `print("Diferencia máxima entre ambos resultados:", diferencia_maxima)` | Imprime un número cercano a `1e-15` (error mínimo de aritmética de punto flotante IEEE-754). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Por qué hay DOS `.max()` seguidos (`.max().max()`) y qué pasa si ponemos solo uno?**
   - Un solo `.max()` sobre un `DataFrame` devuelve una `Series` con 50 valores (el error máximo de cada columna). El segundo `.max()` reduce esos 50 números a **un único número global** para toda la tabla.
2. **¿Qué pasa si quitamos `.abs()` antes de `.max().max()`?**
   - **Fallo silencioso:** si todas las diferencias fueran negativas (por ejemplo `-5.0` por un signo invertido) y hubiera un `0.0`, `.max().max()` devolvería `0.0` haciéndote creer que no hay error. `.abs()` garantiza medir la magnitud real de la discrepancia sin importar el signo.

---

## Celda de código #30 — Forma correcta antes de entrenar: split estratificado sin fuga de información (Celda 51 del notebook)

**¿Qué hace esta celda en cristiano?**
Demuestra el flujo profesional obligatorio antes de entrenar una red neuronal: separa entradas `X` y etiqueta `y`, parte los datos en 80% entrenamiento (640 filas) y 20% prueba (160 filas) con [[train-test-split|división estratificada]] (`stratify=y`), y luego ajusta el `StandardScaler` **SOLO sobre `X_train`** (`fit_transform`) y aplica esos mismos parámetros a `X_test` (`transform`) para evitar [[fuga-de-informacion|fuga de información]].

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `from sklearn.model_selection import train_test_split` | Importa la función de scikit-learn que divide el dataset en entrenamiento y prueba. |
| 3 | `X = pd.concat([pd.DataFrame(datos[columnas_numericas]), df_one_hot], axis=1)` | Arma la matriz de [[caracteristicas-y-etiqueta|características `X`]] (800 × 49) uniendo las 6 stats numéricas **SIN escalar todavía** (`datos[columnas_numericas]`) y las 43 columnas One-Hot. Nota que `Legendary` NO está en `X`. |
| 4 | `y = datos["Legendary"]` | Extrae la variable objetivo `y` (0/1, 800 valores). |
| 6 | `X_train, X_test, y_train, y_test = train_test_split(` | Llama a `train_test_split` y desempaqueta las 4 piezas resultantes: entradas de entrenamiento, entradas de prueba, etiquetas de entrenamiento y etiquetas de prueba. |
| 7 | `    X, y, test_size=0.2, stratify=y, random_state=42` | `test_size=0.2` reserva 20% para prueba (160 filas) y 80% para entrenamiento (640); `stratify=y` mantiene el mismo ~8.1% de legendarios en ambos conjuntos; `random_state=42` fija la semilla aleatoria para reproducibilidad. |
| 8 | `)` | Cierra la llamada a `train_test_split`. |
| 10 | `escalador_train = StandardScaler()` | Crea un nuevo escalador limpio que SOLO verá datos de entrenamiento. |
| 11 | `X_train[columnas_numericas] = escalador_train.fit_transform(X_train[columnas_numericas])` | **Paso clave 1:** aprende $\mu_{\text{train}}$ y $\sigma_{\text{train}}$ SOLO de las 640 filas de entrenamiento y transforma `X_train`. |
| 12 | `X_test[columnas_numericas] = escalador_train.transform(X_test[columnas_numericas])` | **Paso clave 2:** transforma `X_test` usando `.transform()` (¡NO `fit_transform`!), aplicando la media y desviación aprendidas en `X_train`. |
| 14 | `print("Entrenamiento:", X_train.shape, "\| % legendarios:", round(y_train.mean() * 100, 2))` | Imprime `(640, 49)` y el porcentaje de legendarios en train (~8.12%). Truco: como `y` es 0 y 1, `y.mean() * 100` es directamente el porcentaje de 1s. |
| 15 | `print("Prueba       :", X_test.shape, "\| % legendarios:", round(y_test.mean() * 100, 2))` | Imprime `(160, 49)` y el porcentaje de legendarios en test (~8.12%), demostrando que `stratify=y` funcionó. |

### Conceptos y generalidades
- **¿Por qué `y.mean() * 100` da el porcentaje de legendarios?** Porque `y` solo tiene `0` y `1`. La suma de todos los valores es exactamente la cantidad de legendarios, y al dividir por el total (`.mean()`) obtienes su proporción.
- **¡Ojo de examen sobre `df_one_hot`!** Aquí las categorías posibles de los 18 tipos de Pokémon son un dominio fijo conocido de antemano, pero en la Práctica 2 metemos también `SimpleImputer` y `OneHotEncoder` dentro de un `Pipeline` para que ni siquiera las categorías se aprendan antes del split.

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en la línea 12 ponemos `escalador_train.fit_transform(X_test[...])` en vez de `escalador_train.transform(X_test[...])`?**
   - **ERROR GRAVÍSIMO ([[fuga-de-informacion|data leakage]] + cambio de escala):** primero, calcularía una media y desviación **distintas** solo con los 160 Pokémon de prueba; segundo, la red fue entrenada esperando datos escalados con $(\mu_{\text{train}}, \sigma_{\text{train}})$, así que evaluar con otra escala distorsiona las predicciones (y en producción, cuando llega **1 solo Pokémon nuevo**, ni siquiera puedes hacer `fit_transform` porque su desviación sería 0).
   - *Qué decir al profe:* "En test jamás se hace `fit_transform`, siempre solo `transform`, porque el test simula datos futuros desconocidos y deben transformarse con exactamente la misma regla aprendida en entrenamiento."
2. **¿Qué pasa si quitamos `stratify=y`?**
   - Con un dataset desbalanceado (solo 65 legendarios de 800), una división al azar podría meter, por pura mala suerte, 20 legendarios en prueba y solo 45 en train (o casi ninguno en prueba), haciendo poco fiable la evaluación.
3. **¿Qué pasa si quitamos `random_state=42`?**
   - Cada vez que ejecutes el notebook te tocará una partición distinta de Pokémon en entrenamiento y prueba, y tus resultados/métricas cambiarían en cada corrida (no sería reproducible).
4. **¿Qué pasa si en la línea 3 usamos `df_escalado` (que ya se escaló con los 800 datos) en vez de `datos[columnas_numericas]`?**
   - Incurriríamos en **fuga de información**: las medias y desviaciones ya habrían visto a los 160 Pokémon de prueba antes de dividir.

---

## Celda de código #31 — Generar el archivo ARFF para Weka (Celda 53 del notebook)

**¿Qué hace esta celda en cristiano?**
Convierte el dataset crudo (`filas`, el original que guardamos en la Celda #15 sin modificar) al formato nativo **ARFF** de [[weka|Weka]] (`salidas/pokemon_weka.arff`): declara el encabezado `@relation` y cada `@attribute` con su tipo (`numeric`, `string` o lista nominal `{Bug,Dark,...}`), protege las comillas en los nombres de Pokémon (como `Farfetch'd`), reemplaza los `Type2` vacíos por `?` (el símbolo de faltante en Weka) y escribe las 800 filas bajo `@data`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `def texto_arff(texto):` | Define una función auxiliar para envolver textos (como `Name`) en el formato seguro que exige ARFF cuando hay espacios o apóstrofos. |
| 2 | `    # Encierra el texto entre comillas simples y escapa las comillas internas` | Comentario que explica la función. |
| 3 | `    texto = texto.replace("\\", "\\\\")` | Primero escapa cualquier barra invertida `\` convirtiéndola en `\\` para que Weka no la malinterprete como carácter de escape. |
| 4 | `    texto = texto.replace("'", "\\'")` | Escapa apóstrofos internos como en `Farfetch'd` → `Farfetch\'d`, para que Weka no crea que el nombre terminó a la mitad. |
| 5 | `    return "'" + texto + "'"` | Rodea el nombre con comillas simples (ej. `'Mr. Mime'`, `'Farfetch\'d'`), porque en ARFF los strings con espacios deben ir entre comillas. |
| 8 | `tipos = sorted(df["Type1"].unique())` | Saca los 18 tipos únicos de Pokémon desde `df` y los ordena alfabéticamente (`['Bug', 'Dark', ..., 'Water']`). |
| 9 | `lista_tipos = ",".join(tipos)` | Une los 18 tipos en una sola cadena separada por comas: `"Bug,Dark,Dragon,...,Water"`. |
| 11 | `archivo = open("salidas/pokemon_weka.arff", "w", encoding="utf-8")` | Crea el archivo ARFF en modo escritura UTF-8 limpia (¡sin BOM!, porque el BOM confunde a Weka). |
| 12 | `archivo.write("@relation pokemon\n\n")` | Escribe el nombre obligatorio de la relación (tabla) en ARFF seguido de dos saltos de línea. |
| 13 | `archivo.write("@attribute Num numeric\n")` | Declara `Num` como atributo numérico. |
| 14 | `archivo.write("@attribute Name string\n")` | Declara `Name` como texto libre (`string`). |
| 15 | `archivo.write("@attribute Type1 {" + lista_tipos + "}\n")` | Declara `Type1` como atributo **nominal** con los 18 valores permitidos entre llaves `{...}`. |
| 16 | `archivo.write("@attribute Type2 {" + lista_tipos + "}\n")` | Declara `Type2` como atributo nominal con los mismos 18 tipos (Weka añadirá `"None"` cuando apliquemos el filtro de imputación). |
| 17 | `for columna in columnas_numericas:` | Recorre las 6 estadísticas numéricas (`HP`..`Speed`). |
| 18 | `    archivo.write("@attribute " + columna + " numeric\n")` | Declara cada una de las 6 stats como `numeric`. |
| 19 | `archivo.write("@attribute Generation numeric\n")` | Declara `Generation` como `numeric` tal como viene en el CSV (luego en Weka se convierte a nominal con `NumericToNominal` antes del One-Hot). |
| 20 | `archivo.write("@attribute Legendary {FALSE,TRUE}\n\n")` | Declara la clase objetivo `Legendary` como atributo nominal con dos valores `{FALSE,TRUE}`. |
| 21 | `archivo.write("@data\n")` | Marca el inicio de la sección de filas de datos en el archivo ARFF. |
| 23 | `for fila in filas:` | Recorre las 800 filas crudas originales cargadas en la Celda #15. |
| 24 | `    tipo2 = fila["Type2"]` | Toma el valor de `Type2` de ese Pokémon. |
| 25 | `    if tipo2 == "":` | Si venía vacío en el CSV... |
| 26 | `        tipo2 = "?"` | ...lo reemplaza por `?`, que es el símbolo oficial de **valor faltante** en Weka. |
| 27 | `    valores = [fila["Num"], texto_arff(fila["Name"]), fila["Type1"], tipo2]` | Empieza la lista de valores de la fila en el mismo orden exacto que los `@attribute` declarados arriba, protegiendo `Name` con `texto_arff(...)`. |
| 28 | `    for columna in columnas_numericas:` | Recorre las 6 estadísticas numéricas. |
| 29 | `        valores.append(fila[columna])` | Añade cada estadística a la lista `valores`. |
| 30 | `    valores.append(fila["Generation"])` | Añade la generación. |
| 31 | `    valores.append(fila["Legendary"])` | Añade `FALSE` o `TRUE`. |
| 32 | `    archivo.write(",".join(valores) + "\n")` | Une los 12 valores con comas y escribe la fila terminada en el archivo ARFF. |
| 33 | `archivo.close()` | Cierra el archivo para guardar todo en disco. |
| 35 | `print("Guardado: salidas/pokemon_weka.arff")` | Confirma que el archivo para Weka fue creado con éxito. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `texto_arff(...)` y escribimos `fila["Name"]` crudo?**
   - Al abrir el ARFF en Weka lanzaría un error de sintaxis (*parse error*) por nombres con espacios (`Mr. Mime`, `Mega Venusaur`) o con apóstrofo (`Farfetch'd`).
2. **¿Qué pasa si dejamos `""` (vacío) en vez de `"?"` cuando falta `Type2`?**
   - Weka no reconoce celdas vacías en ARFF (`Grass,,45,...`) y daría error de lectura o no lo detectaría como valor faltante al aplicar `ReplaceMissingWithUserConstant`.
3. **¿Por qué en Weka hay que aplicar `Standardize` ANTES que `NominalToBinary` (One-Hot)?**
   - Porque el filtro `Standardize` de Weka estandariza **todos los atributos numéricos** que existan en ese momento. Si hicieras One-Hot primero, las 43 columnas 0/1 ya serían numéricas y `Standardize` las destrozaría convirtiéndolas en decimales Z-score.

---

## Celda de código #32 — Leer el archivo ARFF ya preprocesado por Weka (Celda 55 del notebook)

**¿Qué hace esta celda en cristiano?**
Después de aplicar los filtros en Weka Explorer y guardar `salidas/pokemon_weka_preprocessed.arff`, esta celda lee ese archivo línea por línea a mano: extrae los nombres de columna de las líneas `@attribute`, activa una bandera `en_datos = True` al llegar a `@data`, parte cada fila por comas y construye el DataFrame `df_weka`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Leer el ARFF de Weka línea por línea` | Comentario descriptivo. |
| 2 | `nombres_weka = []` | Lista vacía para acumular los 50 nombres de columna que aparecen en las líneas `@attribute`. |
| 3 | `filas_weka = []` | Lista vacía para acumular las 800 filas de datos (cada una como lista de 50 textos). |
| 4 | `en_datos = False` | Bandera booleana (interruptor): empieza en `False` porque las primeras líneas del ARFF son encabezados, no datos. |
| 6 | `archivo = open("salidas/pokemon_weka_preprocessed.arff", "r", encoding="utf-8")` | Abre el archivo exportado por Weka en modo lectura. |
| 7 | `for linea in archivo:` | Lee el archivo línea por línea. |
| 8 | `    linea = linea.strip()` | Quita espacios en blanco y saltos de línea (`\n`, `\r`) al principio y al final de la línea. |
| 9 | `    if linea == "":` | Si la línea quedó vacía (línea en blanco del archivo)... |
| 10 | `        continue` | ...la salta y pasa inmediatamente a la siguiente iteración del `for`. |
| 11 | `    if linea.startswith("@attribute"):` | Si la línea empieza con `@attribute` (ej. `@attribute Type1=Bug numeric`)... |
| 12 | `        partes = linea.split(" ")` | ...la divide por espacios en una lista: `["@attribute", "Type1=Bug", "numeric"]`. |
| 13 | `        nombres_weka.append(partes[1])` | Toma el segundo elemento (`partes[1]`, el nombre del atributo) y lo añade a `nombres_weka`. |
| 14 | `    elif linea.startswith("@data"):` | Si llegamos a la marca `@data`... |
| 15 | `        en_datos = True` | ...enciende la bandera: a partir de la próxima línea todo serán filas de Pokémon. |
| 16 | `    elif en_datos:` | Si ya pasamos `@data` (y no era línea vacía ni encabezado)... |
| 17 | `        filas_weka.append(linea.split(","))` | ...divide la fila por comas en sus 50 valores y la guarda en `filas_weka`. |
| 18 | `archivo.close()` | Cierra el archivo. |
| 20 | `df_weka = pd.DataFrame(filas_weka, columns=nombres_weka)` | Construye la tabla `df_weka` con las 800 filas y los 50 nombres de columna extraídos. |
| 21 | `print("Dimensiones Weka:", df_weka.shape)` | Confirma `(800, 50)`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si quitamos `if linea == "": continue`?**
   - Cuando el lector estuviera ya en `en_datos = True` y encontrara una línea en blanco al final del ARFF, `"".split(",")` devolvería `[""]` (una fila con 1 columna vacía en vez de 50) y `pd.DataFrame` la agregaría como una **fila 801 llena de `None`**, rompiendo la comparación con `df_sklearn`.
2. **¿Qué pasa si Weka hubiera dejado un atributo con espacio en su nombre (ej. `@attribute 'Type1=Mr Mime' numeric`)?**
   - `linea.split(" ")` partiría el nombre a la mitad y `partes[1]` quedaría cortado. Aquí funciona perfecto porque ninguno de los tipos de Pokémon ni las estadísticas tienen espacios.

---

## Celda de código #33 — Alinear nombres, tipos y orden de columnas de `df_weka` con `df_sklearn` (Celda 56 del notebook)

**¿Qué hace esta celda en cristiano?**
Weka nombra sus columnas One-Hot con `=` (`Type1=Bug`) en vez de `_` (`Type1_Bug`), deja `Legendary` como `"FALSE"`/`"TRUE"`, lee todo como texto y pone las columnas en su propio orden. Esta celda estandariza el formato de `df_weka` para poder restarlo casilla por casilla contra `df_sklearn`.

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `# Mismo formato que sklearn: nombres con "_" y etiqueta 0/1` | Comentario descriptivo. |
| 2 | `nuevos_nombres = []` | Lista vacía para guardar los nombres corregidos. |
| 3 | `for nombre in df_weka.columns:` | Recorre cada uno de los 50 nombres de columna de Weka. |
| 4 | `    nuevos_nombres.append(nombre.replace("=", "_"))` | Cambia `=` por `_` (ej. `"Type1=Bug"` → `"Type1_Bug"`, `"Generation=1"` → `"Generation_1"`). |
| 5 | `df_weka.columns = nuevos_nombres` | Reemplaza los nombres de columna del `DataFrame` por la lista nueva. |
| 7 | `df_weka["Legendary"] = df_weka["Legendary"].replace({"FALSE": "0", "TRUE": "1"})` | Sustituye los textos `"FALSE"` y `"TRUE"` por `"0"` y `"1"` para poder convertir toda la tabla a número en la línea siguiente. |
| 8 | `df_weka = df_weka.astype(float)` | Convierte las 50 columnas (que venían como texto desde el archivo ARFF) a números decimales `float`. |
| 10 | `# Mismo orden de columnas que sklearn` | Comentario descriptivo. |
| 11 | `df_weka = df_weka[df_sklearn.columns]` | Reordena las columnas de `df_weka` para que sigan **exactamente el mismo orden** que `df_sklearn` (y además verifica indirectamente que no falte ninguna columna). |
| 12 | `print("¿Mismas columnas?:", list(df_weka.columns) == list(df_sklearn.columns))` | Confirma `True`. |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si intercambiamos las líneas 7 y 8 (hacemos `df_weka.astype(float)` ANTES de reemplazar `"FALSE"`/`"TRUE"`)?**
   - Lanza inmediatamente **`ValueError: could not convert string to float: 'FALSE'`**. Primero hay que convertir los textos `"FALSE"`/`"TRUE"` a `"0"`/`"1"`, y recién después pasar todo a `float`.
2. **¿Qué pasa si quitamos la línea 11 (`df_weka = df_weka[df_sklearn.columns]`)?**
   - En Pandas la resta `df_weka - df_sklearn` alinea por nombre de columna automáticamente, **pero** `list(df_weka.columns) == list(df_sklearn.columns)` daría `False` si Weka dejó las columnas categóricas antes que las numéricas (que de hecho es lo que hace Weka porque `Type1` y `Type2` estaban antes que `HP`).

---

## Celda de código #34 — Comparación numérica final: Weka vs scikit-learn (y corrección $n$ vs $n-1$) (Celda 57 del notebook)

**¿Qué hace esta celda en cristiano?**
Mide qué tan diferentes son los resultados de Weka y scikit-learn en dos partes: primero en las 43 columnas One-Hot + `Legendary` (da **0.0 exacto**), y luego en las 6 estadísticas numéricas (da ~0.005 antes de corregir y baja a ~10⁻⁷ al multiplicar Weka por $\sqrt{n/(n-1)}$, demostrando que la única diferencia es que Weka usa desviación muestral $n-1$ y sklearn usa poblacional $n$).

### Tabla línea por línea

| L | Código | Explicación para dummies (qué hace y por qué) |
|---|---|---|
| 1 | `columnas_one_hot_y_etiqueta = []` | Crea una lista vacía para separar las columnas no numéricas (las 43 One-Hot + `Legendary`). |
| 2 | `for columna in df_sklearn.columns:` | Recorre las 50 columnas totales. |
| 3 | `    if columna not in columnas_numericas:` | Filtra fuera las 6 estadísticas numéricas (`HP`..`Speed`). |
| 4 | `        columnas_one_hot_y_etiqueta.append(columna)` | Guarda las 44 columnas restantes en la lista. |
| 6 | `diferencia_one_hot = (df_weka[columnas_one_hot_y_etiqueta] - df_sklearn[columnas_one_hot_y_etiqueta]).abs().max().max()` | Calcula la diferencia máxima absoluta entre Weka y sklearn en todas las columnas 0/1. |
| 7 | `print("Diferencia en One-Hot y etiqueta:", diferencia_one_hot)` | Imprime `0.0`: Weka y sklearn produjeron exactamente los mismos 0s y 1s en las 800 filas. |
| 9 | `diferencia_numericas = (df_weka[columnas_numericas] - df_sklearn[columnas_numericas]).abs().max().max()` | Calcula la diferencia máxima absoluta en las 6 columnas Z-score **sin corregir** la fórmula de desviación. |
| 10 | `print("Diferencia en numéricas (sin corregir):", diferencia_numericas)` | Imprime ~`0.005` (pequeña discrepancia sistemática). |
| 12 | `# Weka divide entre n-1 y sklearn entre n: se corrige con raíz(n / (n-1))` | Comentario matemático clave. |
| 13 | `factor = math.sqrt(n / (n - 1))` | Calcula $\sqrt{800 / 799} \approx 1.0006256$. Como $z_{\text{weka}} = \frac{x - \mu}{s_{n-1}}$ y $s_{n-1} = \sigma_n \sqrt{\frac{n}{n-1}}$, multiplicar $z_{\text{weka}}$ por $\sqrt{\frac{n}{n-1}}$ cancela ese factor y recupera $z_{\text{sklearn}}$. |
| 14 | `diferencia_corregida = (df_weka[columnas_numericas] * factor - df_sklearn[columnas_numericas]).abs().max().max()` | Multiplica los Z-scores de Weka por `factor` y vuelve a calcular la mayor diferencia contra sklearn. |
| 15 | `print("Diferencia en numéricas (corrigiendo n-1):", diferencia_corregida)` | Imprime ~`1e-7` (solo el redondeo de 6 decimales con que Weka guarda su archivo ARFF). |

### 🔥 ¿Qué pasaría si cambiamos esto por aquello?
1. **¿Qué pasa si en la línea 13 invertimos la fracción y ponemos `math.sqrt((n - 1) / n)`?**
   - En vez de cancelar el factor entre Weka y sklearn, lo **duplicaríamos**: la diferencia subiría al doble (~`0.010`) en lugar de bajar a `1e-7`.
   - *Qué decir al profe:* "La desviación muestral de Weka ($n-1$) es **más grande** que la poblacional de sklearn ($n$); al dividir por un número más grande, el Z-score de Weka es ligeramente más pequeño, así que para igualarlo a sklearn debemos **multiplicarlo** por $\sqrt{n/(n-1)} > 1$."
2. **¿Por qué después de corregir aún queda `~1e-7` y no `~1e-15` como entre nativo y sklearn?**
   - Porque Weka exporta los números del ARFF redondeados a **6 decimales** (ej. `0.415823`), mientras que Python nativo y sklearn trabajan en precisión doble completa (`float64`, ~15–17 dígitos).

---

## Cheat-sheet de defensa oral ("¿Qué pasaría si...?")

### Tabla rápida de cambios trampa

| Si cambiamos... | Por... | ¿Qué pasa? | Tipo de fallo |
|---|---|---|---|
| `encoding="utf-8-sig"` | `encoding="utf-8"` | La primera columna queda como `"\ufeffNum"` y falla `df["Num"]` (o en nativo NO elimina `Num`) | Error (`KeyError`) / Fuga silenciosa |
| `exist_ok=True` | `exist_ok=False` | Falla en la segunda ejecución del notebook con `FileExistsError` | Error en re-ejecución |
| `df.isna().sum()` | `df.isna().sum(axis=1)` | Cuenta faltantes por Pokémon (800 valores) en vez de por columna (12 valores) | Fallo lógico |
| `valor < lim_inf or valor > lim_sup` | `... and ...` | Siempre devuelve `0` outliers (condición imposible) | Fallo silencioso |
| `df.loc[df[col].idxmax(), "Name"]` | `df.loc[df[col].max(), "Name"]` | Busca el valor (ej. 255) como número de fila y devuelve un Pokémon incorrecto | Fallo silencioso / `KeyError` |
| `vmin=-1, vmax=1` en `imshow` | Omitirlo | Correlaciones pequeñas positivas (`0.02`) se pintan azules como si fueran negativas | Gráfica engañosa |
| `fila["Type2"] == ""` (nativo) | `fila["Type2"] is None` | Nunca coincide (CSV lee `""`); no imputa ninguno de los 386 huecos | Fallo silencioso |
| `fill_value="None"` | `strategy="most_frequent"` | Rellena 386 Pokémon de un solo tipo con `"Flying"` (dato inventado) | Error conceptual / ruido |
| `datos[["Type2"]]` | `datos["Type2"]` | `SimpleImputer` rechaza entrada 1D (`ValueError: Expected 2D array`) | Error inmediato |
| `OneHotEncoder(sparse_output=False)` | `sparse_output=True` | Devuelve matriz dispersa SciPy; `pd.DataFrame(...)` falla sin `.toarray()` | Error inmediato |
| `StandardScaler()` | `MinMaxScaler()` | Outliers reales (Blissey 255, Shuckle 230) aplastan a los demás Pokémon en un rango estrecho | Peor escalado |
| `pd.concat([...], axis=1)` | `axis=0` (o sin `axis`) | Apila las tablas verticalmente (2400 filas llenas de `NaN`) en vez de lado a lado | Fallo lógico |
| `escalador_train.transform(X_test)` | `.fit_transform(X_test)` | **Fuga de información** y cambia la escala de prueba respecto a entrenamiento | Error metodológico grave |
| `stratify=y` en `train_test_split` | Omitirlo | Puede quedar distinta proporción de legendarios (8.1%) en train y test | Evaluación poco fiable |
| `math.sqrt(suma_cuadrados / n)` | `... / (n - 1)` | Calcula desviación muestral (Weka) en vez de poblacional (sklearn); difiere ~0.005 | Discrepancia matemática |
| En Weka: `Standardize` antes de `NominalToBinary` | Al revés (`NominalToBinary` antes) | `Standardize` estandarizaría las 43 columnas One-Hot 0/1 | Error de orden de filtros |

### 15 preguntas rápidas tipo examen oral (respuestas listas para decir en voz alta)

1. **Profe: ¿Por qué usaste `encoding="utf-8-sig"` al leer `PokemonData.csv`?**
   - *"Porque el archivo trae un carácter invisible BOM al inicio. Si usara `utf-8` normal, la primera columna se llamaría `\ufeffNum` en lugar de `Num` y fallarían los accesos por nombre."*

2. **Profe: ¿Por qué no borraste las 79 filas con `Num` repetido usando `drop_duplicates`?**
   - *"Porque no son filas repetidas por error: son formas Mega y formas alternativas (como Mega Venusaur) que comparten número de Pokédex pero tienen estadísticas distintas. Lo que hay que eliminar es la columna `Num`, no las filas."*

3. **Profe: ¿Por qué imputaste `Type2` con `"None"` y no con la moda o borrando esas filas?**
   - *"Porque falta en el 48.25% de los datos y es un faltante estructural: significa que el Pokémon tiene un solo tipo. Borrar filas perdería casi medio dataset, y poner la moda (`Flying`) inventaría un tipo falso. La constante `'None'` preserva el significado real."*

4. **Profe: ¿Por qué eliminaste `Num` y `Name` si `Num` es numérico?**
   - *"Porque son identificadores, no propiedades de combate del Pokémon. `Name` es único por fila y provocaría memorización (sobreajuste); `Num` además codifica el orden de la Pokédex y la generación, introduciendo fuga de información."*

5. **Profe: Si `Generation` ya tiene números del 1 al 6, ¿por qué le aplicaste One-Hot?**
   - *"Porque es una variable categórica nominal disfrazada de número: la Generación 6 no vale el doble que la Generación 3. Con One-Hot la red puede aprender pesos independientes para cada generación sin asumir una relación lineal."*

6. **Profe: Detectaste outliers con la regla del IQR, ¿por qué no los eliminaste?**
   - *"Porque al inspeccionarlos por nombre vimos que son Pokémon reales del juego (Blissey, Shuckle, legendarios y Megas), no errores de medición. Borrarlos eliminaría justamente muchos legendarios de la clase minoritaria."*

7. **Profe: ¿Por qué elegiste `StandardScaler` (Z-score) en vez de `MinMaxScaler`?**
   - *"Porque `MinMaxScaler` usa el mínimo y el máximo absolutos; con outliers reales tan extremos como 255 de HP, aplastaría al resto de Pokémon en un rango muy angosto. Z-score centra en media 0 y desviación 1 sin comprimir al grupo principal."*

8. **Profe: ¿Por qué en `datos[["Type2"]]` usaste dobles corchetes con `SimpleImputer`?**
   - *"Porque con un corchete obtengo una `Series` 1D y scikit-learn exige un arreglo 2D de filas por columnas; los dobles corchetes devuelven un `DataFrame` de forma `(800, 1)`."*

9. **Profe: ¿Qué significa `sparse_output=False` en `OneHotEncoder`?**
   - *"Por defecto scikit-learn devuelve una matriz dispersa comprimida para ahorrar RAM; con `sparse_output=False` devuelve una matriz NumPy normal para poder convertirla directamente en `DataFrame` de Pandas."*

10. **Profe: ¿Por qué en la Celda #30 hiciste `fit_transform` en `X_train` y solo `transform` en `X_test`?**
    - *"Para evitar fuga de información. El escalador solo puede aprender media y desviación del entrenamiento; `X_test` simula datos futuros y debe escalarse exactamente con los parámetros aprendidos en train."*

11. **Profe: ¿Por qué pusiste `stratify=y` en `train_test_split`?**
    - *"Porque la clase está muy desbalanceada (solo 8.1% legendarios). `stratify=y` garantiza que tanto el 80% de entrenamiento como el 20% de prueba conserven exactamente ese 8.1%."*

12. **Profe: ¿Por qué `y_train.mean() * 100` te da el porcentaje de legendarios?**
    - *"Porque `y_train` contiene solo ceros y unos: la media de una columna binaria 0/1 es directamente la proporción de unos."*

13. **Profe: ¿Por qué en la comparación entre Python nativo y sklearn dio `~1e-15` y no `0.0` exacto?**
    - *"Por precisión de punto flotante (IEEE-754): el orden en que se suman decimales en memoria cambia el último bit alrededor del dígito 15, lo que confirma que matemáticamente son idénticos."*

14. **Profe: ¿Por qué Weka difería en ~0.005 en las columnas numéricas respecto a scikit-learn?**
    - *"Porque Weka usa la desviación estándar muestral dividiendo entre $n - 1$, mientras que `StandardScaler` de scikit-learn usa la poblacional dividiendo entre $n$. Al multiplicar Weka por $\sqrt{n/(n-1)}$ la diferencia cae a $10^{-7}$, que es solo el redondeo de 6 decimales del ARFF."*

15. **Profe: ¿Por qué en la celda de Weka creaste la función `texto_arff` y reemplazaste `""` por `"?"`?**
    - *"Porque el formato ARFF de Weka marca los valores faltantes con `?` (no con celdas vacías) y exige entrecomillar y escapar apóstrofos en strings como `Mr. Mime` o `Farfetch'd` para no romper el parser."*
