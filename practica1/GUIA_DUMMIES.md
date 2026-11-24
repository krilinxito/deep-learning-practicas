---
titulo: Guía para dummies — Práctica 1
tags: [practica, guia]
categoria: practica
practica: practica1
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, tipos-de-variables, valores-faltantes, one-hot-encoding, estandarizacion-z-score, normalizacion-min-max, outliers, media, desviacion-estandar, mediana-y-cuartiles, asimetria, distribucion-normal, correlacion-de-pearson, histograma-y-boxplot, train-test-split, fuga-de-informacion, fit-y-transform, sobreajuste, red-neuronal, mlp, funciones-de-activacion, descenso-del-gradiente, cnn, weka]
---

# Guía para dummies — Práctica 1: Exploración y preprocesamiento (Pokémon)

> Esta guía acompaña al notebook `practica1_pokemon.ipynb`. Sigue el mismo orden. Cada vez que aparece un concepto
> enlazado como [[estandarizacion-z-score|así]], tiene su nota detallada en la carpeta `../conceptos/`.

---

## 0. Antes de empezar

### ¿Qué pide la práctica, en cristiano?
Antes de entrenar cualquier red neuronal hay que **entender los datos** y **dejarlos en un formato que la red pueda comer**.
Una [[red-neuronal]] solo acepta una tabla de **números**, **sin huecos** y con **escalas parecidas**. La práctica consiste en:

1. Elegir un dataset (Fase 1).
2. Decidir qué tipo de problema es (Fase 2).
3. Describir cada columna a fondo y elegir qué columna predecir (Fase 3).
4. Decidir qué arreglos necesitan los datos y por qué (Fase 4).
5. Hacer esos arreglos tres veces: con Python “a mano”, con scikit-learn y con Weka (Fase 5).

### Archivos de la práctica
| Archivo | Qué es |
|---|---|
| `PokemonData.csv` | Datos originales (800 Pokémon, 12 columnas) |
| `practica1_pokemon.ipynb` | El notebook con todo: informe + código |
| `requirements.txt` | Librerías y versiones exactas usadas |
| `salidas/pokemon_preprocesado_nativo.csv` | Resultado del preprocesamiento en Python puro |
| `salidas/pokemon_preprocesado_sklearn.csv` | Resultado con scikit-learn (idéntico al anterior) |
| `salidas/pokemon_weka.arff` | Datos originales en formato de Weka, para la parte de Weka |
| `salidas/pokemon_weka_preprocessed.arff` | Resultado del preprocesamiento hecho en Weka |
| `GUIA_DUMMIES.md` | Esta guía |

### Cómo ejecutarlo
```powershell
cd C:\Users\barry\maxi\u\deep\practicas\practica1
.venv\Scripts\activate            # activa el entorno virtual
jupyter lab                       # abre el notebook en el navegador
```
En VS Code: abre el `.ipynb` y elige el kernel `.venv`.

**¿Qué es un venv y por qué usarlo?** Un *entorno virtual* es una carpeta (`.venv`) con su propia copia de Python y sus propias
librerías. Así esta práctica tiene sus versiones fijas y no choca con otras prácticas o proyectos. Si borras `.venv`, se
recrea con:
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

### Decisiones de estilo del código
- **Código explícito, no “pythónico”:** se usan `for` normales en vez de *list comprehensions*, `open()`/`close()` en vez de
  `with`, y nombres largos en español. Es más largo pero se lee de arriba a abajo sin trucos.
- **Comentarios escuetos:** el “por qué” largo vive en esta guía, no en el código.

---

## 1. Celda de imports

```python
import csv
import math
import os

import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("salidas", exist_ok=True)

COLOR_AZUL = "#2a78d6"
COLOR_NARANJA = "#eb6834"
```

| Línea | Qué hace | Por qué |
|---|---|---|
| `import csv` | Librería estándar para leer/escribir CSV | Se usa en la versión **nativa** (sin pandas ni sklearn) |
| `import math` | Funciones matemáticas (`math.sqrt`) | Para calcular la desviación estándar a mano |
| `import os` | Funciones del sistema operativo | Para crear la carpeta de salidas |
| `import pandas as pd` | Librería de tablas (*DataFrames*) | Para la exploración y la versión con sklearn. `pd` es el alias universal |
| `import matplotlib.pyplot as plt` | Librería de gráficas | Histogramas, boxplots, barras. `plt` es el alias universal |
| `os.makedirs("salidas", exist_ok=True)` | Crea la carpeta `salidas` | `exist_ok=True` evita error si ya existe |
| `COLOR_AZUL = ...` | Constantes de color | Mismos colores en todas las gráficas: azul = no legendario / general, naranja = legendario. En MAYÚSCULAS por convención de “constante” |

---

## 2. Fase 1 — ¿Por qué este dataset?

**Decisión:** usar el dataset de Pokémon de Kaggle (`abcsds/pokemon`), versión modificada.

**Por qué es bueno para la práctica:**
- Tiene de todo: números, categorías de texto, un booleano y **valores faltantes** → podemos aplicar varias técnicas.
- Tiene una pregunta clara (¿es legendario?) → problema [[aprendizaje-supervisado|supervisado]].
- Tiene [[desbalance-de-clases]] → un problema realista.

**Lo honesto (y que suma puntos):** 800 filas es poco para Deep Learning. Las redes brillan con miles o millones de datos,
sobre todo imágenes, texto o audio. Para tablas pequeñas, un árbol de decisión suele ganar. Aun así, una [[mlp|MLP]] funciona,
y el preprocesamiento que aprendemos es exactamente el que exige una red. Además, se puede extender con imágenes de los
Pokémon usando una [[cnn|CNN]].

---

## 3. Fase 2 — ¿Supervisado o no supervisado?

**La pregunta mágica:** *¿hay una columna que sea la respuesta que quiero predecir?*

- Sí: `Legendary`. → [[aprendizaje-supervisado|Supervisado]].
- La respuesta es una categoría (True/False), no un número continuo → [[clasificacion|Clasificación]], no [[regresion]].
- Solo dos valores → **binaria**.

**¿Por qué no [[aprendizaje-no-supervisado|no supervisado]]?** Se podría agrupar Pokémon parecidos (clustering), pero
estaríamos ignorando una etiqueta que ya existe y que responde una pregunta concreta.

---

## 4. Fase 3 — Explorar el dataset

### 4.1 Cargar
```python
df = pd.read_csv("PokemonData.csv", encoding="utf-8-sig")
print("Filas y columnas:", df.shape)
df.head()
```
| Pieza | Explicación |
|---|---|
| `pd.read_csv(...)` | Lee el archivo y lo convierte en un DataFrame (una tabla). `df` es el nombre típico |
| `encoding="utf-8-sig"` | El CSV empieza con un carácter invisible llamado **BOM**. Sin esto, la primera columna se llamaría `"\ufeffNum"` en vez de `"Num"`. `utf-8-sig` lo elimina |
| `df.shape` | Tupla (filas, columnas) → `(800, 12)` |
| `df.head()` | Muestra las primeras 5 filas. Al ser la última línea de la celda, Jupyter la dibuja como tabla |

### 4.2 `df.info()` y `df.describe()`
- `info()` muestra, por columna: tipo de dato y cuántos valores **no nulos** tiene. Ahí se ve que `Type2` tiene 414 no nulos
  de 800 → hay faltantes.
- `describe()` calcula, para cada columna numérica: cantidad, [[media]], desviación estándar
  ([[desviacion-estandar|std]]), mínimo, [[mediana-y-cuartiles|cuartiles]] (25 %, 50 %, 75 %) y máximo.
  - Truco de lectura: si la **media** es bastante mayor que la **mediana (50 %)**, hay una cola hacia valores altos
    ([[asimetria]]). Pasa con HP: media 69.3, mediana 65.

### 4.3 Valores faltantes
```python
faltantes = df.isna().sum()
porcentaje = faltantes / len(df) * 100

tabla_faltantes = pd.DataFrame({"faltantes": faltantes, "porcentaje (%)": porcentaje.round(2)})
tabla_faltantes
```
| Línea | Explicación |
|---|---|
| `df.isna()` | Tabla del mismo tamaño con `True` donde falta un dato |
| `.sum()` | Suma por columna. `True` cuenta como 1 → número de faltantes por columna |
| `faltantes / len(df) * 100` | Convierte a porcentaje. `len(df)` = 800 filas |
| `pd.DataFrame({...})` | Arma una tabla con las dos cosas juntas para verlas bonito |
| `.round(2)` | Redondea a 2 decimales |

**Resultado:** solo `Type2` tiene faltantes: 386 (48.25 %).
**Interpretación clave:** no son errores; el Pokémon **tiene un solo tipo**. Es un faltante *estructural* → ver
[[valores-faltantes]]. Esta observación decide la Técnica 2.

### 4.4 Identificadores repetidos
```python
print("Valores repetidos en Num :", df["Num"].duplicated().sum())
print("Valores repetidos en Name:", df["Name"].duplicated().sum())
df[df["Num"] == 3]
```
- `.duplicated()` marca `True` cada valor que ya apareció antes. Sumado → cuántos repetidos.
- `Num` tiene 79 repetidos (las formas Mega comparten número con su forma normal). `Name` tiene 0 → es único por fila.
- `df[df["Num"] == 3]` es un **filtro**: “dame las filas donde Num vale 3”. Muestra Venusaur y VenusaurMega Venusaur.

**Para qué sirve:** demuestra que `Num` y `Name` son **identificadores**, no características. Justifica la Técnica 1.

### 4.5 Distribución de la clase
```python
conteo = df["Legendary"].value_counts()
total = len(df)
print("No legendarios:", conteo[False], "->", round(conteo[False] / total * 100, 2), "%")
...
plt.figure(figsize=(5, 4))
plt.bar(["No legendario", "Legendario"], [conteo[False], conteo[True]], color=[COLOR_AZUL, COLOR_NARANJA])
plt.title(...); plt.ylabel(...); plt.show()
```
| Línea | Explicación |
|---|---|
| `value_counts()` | Cuenta cuántas veces aparece cada valor: False → 735, True → 65 |
| `conteo[False]` | Accede al conteo de la clase False |
| `round(x, 2)` | Redondea a 2 decimales |
| `plt.figure(figsize=(5, 4))` | Crea una figura nueva de 5×4 pulgadas |
| `plt.bar(etiquetas, alturas, color=...)` | Gráfica de barras: una barra por clase |
| `plt.show()` | Dibuja la figura |

**Resultado:** 91.9 % vs 8.1 % → [[desbalance-de-clases]]. Consecuencias: dividir con estratificación y no fiarse solo del
*accuracy*.

### 4.6 Histogramas
```python
columnas_numericas = ["HP", "Attack", "Defense", "SpAtk", "SpDef", "Speed"]

fig, ejes = plt.subplots(2, 3, figsize=(14, 7))
for i in range(len(columnas_numericas)):
    columna = columnas_numericas[i]
    fila = i // 3
    col = i % 3
    ejes[fila][col].hist(df[columna], bins=30, color=COLOR_AZUL, edgecolor="white")
    ...
plt.tight_layout()
plt.show()
```
| Línea | Explicación |
|---|---|
| `columnas_numericas = [...]` | Lista que reutilizaremos en todo el notebook |
| `plt.subplots(2, 3, ...)` | Crea una cuadrícula de 2 filas × 3 columnas de gráficas. `ejes` es la cuadrícula |
| `for i in range(len(...))` | Recorre los índices 0 a 5 |
| `fila = i // 3` | División entera: 0,1,2 → fila 0; 3,4,5 → fila 1 |
| `col = i % 3` | Residuo: da la columna 0, 1 o 2 |
| `.hist(datos, bins=30)` | [[histograma-y-boxplot|Histograma]] con 30 intervalos |
| `edgecolor="white"` | Borde blanco entre barras para distinguirlas |
| `plt.tight_layout()` | Ajusta márgenes para que los títulos no se encimen |

**Qué buscar:** la forma. HP y Defense tienen una cola larga a la derecha ([[asimetria]] positiva); Speed es casi simétrica.

### 4.7 Boxplot
```python
datos_boxplot = []
for columna in columnas_numericas:
    datos_boxplot.append(df[columna])

plt.figure(figsize=(10, 5))
plt.boxplot(datos_boxplot, tick_labels=columnas_numericas)
```
- Se arma una lista con las 6 columnas (una caja por columna).
- `tick_labels` pone el nombre debajo de cada caja.
- Lectura: la caja es el 50 % central, la línea es la mediana, los puntos sueltos son [[outliers]]. Ver
  [[histograma-y-boxplot]].

### 4.8 Outliers con la regla IQR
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
    print(...)
```
| Línea | Explicación |
|---|---|
| `quantile(0.25)` | Primer cuartil Q1: 25 % de los datos están por debajo |
| `quantile(0.75)` | Tercer cuartil Q3 |
| `iqr = q3 - q1` | Rango intercuartílico: ancho del 50 % central |
| `q1 - 1.5 * iqr` / `q3 + 1.5 * iqr` | Límites de Tukey. ¿Por qué 1.5? Es una convención: en datos normales deja fuera ~0.7 % |
| bucle `for valor in ...` | Cuenta, uno por uno, los valores fuera de los límites |
| `.skew()` | [[asimetria|Asimetría]]: > 1 fuerte, ≈ 0 simétrica |

**Concepto:** [[mediana-y-cuartiles]] y [[outliers]].
**Decisión importante:** los outliers **se conservan**. HP = 255 (Blissey) es un valor válido del juego, no un error, y
muchos outliers son legendarios (justo la clase que queremos detectar).

### 4.9 ¿Quiénes son los extremos?
```python
nombre_max = df.loc[df[columna].idxmax(), "Name"]
```
- `idxmax()` da el **índice de la fila** con el valor máximo.
- `df.loc[fila, "Name"]` lee la celda de esa fila en la columna `Name`.

Sirve para la descripción de columnas: poder decir “el máximo de HP es Blissey (255)”.

### 4.10 Promedios por clase
```python
df.groupby("Legendary")[columnas_numericas].mean().round(1)
```
- `groupby("Legendary")` separa la tabla en dos grupos: legendarios y no legendarios.
- `[columnas_numericas]` se queda con las 6 estadísticas.
- `.mean()` calcula la [[media]] de cada estadística en cada grupo.

**Resultado:** los legendarios superan a los demás en las 6 estadísticas (p. ej. SpAtk 122 vs 69). **Hay señal** para
clasificar → la elección de `Legendary` como etiqueta tiene sentido.

### 4.11 Matriz de correlación
```python
correlacion = df[columnas_numericas].corr()
plt.imshow(correlacion, cmap="RdBu_r", vmin=-1, vmax=1)
plt.colorbar(label="Correlación de Pearson")
plt.xticks(range(...), columnas_numericas, rotation=45)
for i in range(...):
    for j in range(...):
        valor = round(correlacion.iloc[i, j], 2)
        if abs(valor) > 0.7:
            color_texto = "white"
        else:
            color_texto = "black"
        plt.text(j, i, valor, ha="center", va="center", color=color_texto)
```
| Línea | Explicación |
|---|---|
| `.corr()` | Calcula la [[correlacion-de-pearson]] entre cada par de columnas → tabla 6×6 |
| `plt.imshow(...)` | Dibuja la tabla como imagen de colores (mapa de calor) |
| `cmap="RdBu_r"` | Paleta divergente: rojo = correlación positiva, azul = negativa, blanco = 0 |
| `vmin=-1, vmax=1` | Fija la escala de colores al rango real de la correlación |
| `plt.colorbar` | Barra lateral que traduce color → número |
| `iloc[i, j]` | Lee la celda en la fila *i*, columna *j* por posición |
| `if abs(valor) > 0.7` | En celdas muy oscuras se escribe en blanco para que se lea |
| `plt.text(j, i, ...)` | Escribe el número en el centro de cada celda (ojo: x = columna j, y = fila i) |

**Lectura:** todas positivas y moderadas (máx. 0.51). Ninguna > 0.9 → no hay columnas redundantes → no se elimina ninguna
numérica.

### 4.12 Conteo de tipos
`value_counts().sort_values()` + `plt.barh` (barras horizontales, mejor para muchas categorías con nombres largos).
Se ve que Water y Normal dominan y que Flying casi no aparece como tipo primario (4).

### 4.13 Descripción de columnas y candidatas a clase
Esta parte es texto (en el notebook). Lo que se hizo, y por qué:
- Para cada columna: **tipo de dato**, **rango observado y válido**, **cómo se “mide”** y **qué significan los extremos**.
  La práctica pide nivel “frecuencia cardíaca”: el equivalente aquí es explicar que las estadísticas son *base stats* fijas
  del juego, guardadas en 1 byte (rango teórico 1–255), y la fórmula con la que se convierten en la estadística real.
- `Generation` se clasifica como **categórica** aunque tenga números. Ver [[tipos-de-variables]].
- **Candidatas a etiqueta** ([[caracteristicas-y-etiqueta]]): `Legendary` (elegida), `Type1` (alternativa más difícil),
  `Generation` y regresión sobre una estadística (descartadas), cada una con su razón.

---

## 5. Fase 4 — Las 4 técnicas y su porqué

| # | Técnica | En una línea |
|---|---|---|
| 1 | Eliminar `Num` y `Name` | Son IDs: la red los memorizaría ([[sobreajuste]], [[fuga-de-informacion]]) |
| 2 | Imputar `Type2` con `"None"` | La red no acepta huecos; `"None"` es la verdad (“sin segundo tipo”). Ver [[valores-faltantes]] |
| 3 | One-Hot de `Type1`, `Type2`, `Generation` + `Legendary` a 0/1 | La red solo acepta números y no debe inventar un orden entre tipos. Ver [[one-hot-encoding]] |
| 4 | Estandarizar (Z-score) las 6 estadísticas | Escalas comparables → la red converge más rápido. Ver [[estandarizacion-z-score]], [[descenso-del-gradiente]], [[funciones-de-activacion]] |

**Decisiones de “no hacer”:**
- No eliminar [[outliers]] (son reales).
- No usar [[normalizacion-min-max|Min-Max]] (los outliers aplastarían al resto).
- No imputar con la moda (inventaría tipos falsos).
- No usar Label Encoding (0, 1, 2…) en los tipos (orden falso).

**Sobre la fuga de información:** en la práctica se estandariza con los 800 datos para comparar las tres implementaciones.
Cuando se entrene un modelo, la media y la desviación se calculan **solo con entrenamiento**. El notebook lo muestra en la
sección 5.4. Ver [[fuga-de-informacion]] y [[fit-y-transform]].

---

## 6. Fase 5.1 — Python nativo, línea por línea

“Nativo” = solo librería estándar: `csv` y `math`. Nada de pandas ni sklearn. Los datos viven en una **lista de
diccionarios**: cada fila es un diccionario `{"Type1": "Grass", "HP": "45", ...}`.

### Leer el CSV
```python
filas = []
archivo = open("PokemonData.csv", "r", encoding="utf-8-sig")
lector = csv.DictReader(archivo)
for fila in lector:
    filas.append(fila)
archivo.close()
```
| Línea | Explicación |
|---|---|
| `filas = []` | Lista vacía donde guardaremos cada fila |
| `open(..., "r", ...)` | Abre el archivo en modo lectura (`"r"` = *read*) |
| `csv.DictReader(archivo)` | Lee el CSV usando la primera línea como nombres de columna; cada fila sale como diccionario |
| `for fila in lector: filas.append(fila)` | Mete cada fila a la lista |
| `archivo.close()` | Cierra el archivo (buena práctica: libera el recurso) |

⚠️ **Todo llega como texto**: `"45"`, no `45`; `"TRUE"`, no `True`; un faltante llega como `""` (texto vacío).

### Técnica 1 — Eliminar columnas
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
Para cada fila se crea un diccionario nuevo y se copian **solo** las columnas que no están en la lista negra. Se construye
una lista nueva en vez de borrar de la original para no modificar los datos crudos (por si se necesitan después, como en la
parte de Weka).

### Técnica 2 — Imputar
```python
cantidad_imputados = 0
for fila in filas_limpias:
    if fila["Type2"] == "":
        fila["Type2"] = "None"
        cantidad_imputados = cantidad_imputados + 1
```
Recorre las filas; si `Type2` está vacío, lo reemplaza por `"None"` y suma 1 al contador. El contador (386) confirma que
coincide con lo que encontró pandas en la exploración.

### Técnica 3a — Etiqueta a 0/1
```python
for fila in filas_limpias:
    if fila["Legendary"] == "TRUE":
        fila["Legendary"] = 1
    else:
        fila["Legendary"] = 0
```
**Por qué 0/1:** la salida de la red para [[clasificacion]] binaria es una neurona sigmoide que da un número entre 0 y 1
(probabilidad de “legendario”). La etiqueta tiene que estar en esa misma escala. Aquí sí vale usar 0/1 porque solo hay dos
valores (no hay orden falso que inventar).

### Técnica 3b — One-Hot, paso A: encontrar categorías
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
| Línea | Explicación |
|---|---|
| `categorias = {}` | Diccionario: nombre de columna → lista de sus categorías |
| `if valor not in valores_unicos` | Solo agrega el valor si no lo había visto → lista sin repetidos |
| `valores_unicos.sort()` | Orden alfabético. **Por qué:** scikit-learn también las ordena; así ambas versiones generan las columnas en el mismo orden y se pueden comparar |

Resultado: Type1 → 18, Type2 → 19 (las 18 + `"None"`), Generation → 6. Total 43 columnas nuevas.

### Técnica 3b — One-Hot, paso B: construir columnas 0/1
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
| Línea | Explicación |
|---|---|
| `float(fila[columna])` | Convierte `"45"` (texto) en `45.0` (número). Necesario para poder hacer cuentas |
| `nombre_columna = columna + "_" + categoria` | Crea nombres como `Type1_Fire`. Mismo formato que usa sklearn |
| `if fila[columna] == categoria: 1 else 0` | La esencia del One-Hot: 1 solo en la categoría de esa fila |
| `nueva_fila["Legendary"] = ...` | La etiqueta va al final, por convención |

Orden final de columnas: 6 numéricas → 43 One-Hot → etiqueta = **50 columnas**.

### Técnica 4 — Estandarización: calcular media y desviación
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
Es literalmente la fórmula escrita en código:

- **[[media|Media]]:** $\mu = \frac{1}{n}\sum x_i$ → sumar todo y dividir entre `n`.
- **[[desviacion-estandar|Desviación estándar]]:** $\sigma = \sqrt{\frac{1}{n}\sum (x_i-\mu)^2}$ → sumar las distancias a
  la media al cuadrado (`** 2` es “elevar al cuadrado”), dividir entre `n` y sacar raíz (`math.sqrt`).
- **¿Por qué entre `n` y no `n − 1`?** Porque `StandardScaler` de sklearn usa `n` (desviación *poblacional*). Si
  usáramos `n − 1`, los resultados no coincidirían exactamente. (Por eso `describe()` de pandas, que usa `n − 1`, muestra
  25.53 y nosotros 25.52.)
- Se guardan en diccionarios para **reutilizar** μ y σ después (en un proyecto real, para transformar datos nuevos).

### Técnica 4 — Aplicar y comprobar
```python
for fila in filas_codificadas:
    for columna in columnas_numericas:
        fila[columna] = (fila[columna] - medias[columna]) / desviaciones[columna]
```
Aplica $z = \frac{x-\mu}{\sigma}$ a cada celda numérica. Después se recalcula la media de cada columna: sale ~0 (aparece
`-0.0` por redondeo de números decimales, es normal).

### Guardar
```python
nombres_columnas = list(filas_codificadas[0].keys())
archivo = open("salidas/pokemon_preprocesado_nativo.csv", "w", encoding="utf-8", newline="")
escritor = csv.DictWriter(archivo, fieldnames=nombres_columnas)
escritor.writeheader()
for fila in filas_codificadas:
    escritor.writerow(fila)
archivo.close()
```
| Línea | Explicación |
|---|---|
| `filas_codificadas[0].keys()` | Los nombres de columna salen de las llaves de la primera fila |
| `"w"` | Modo escritura (*write*): crea o sobrescribe el archivo |
| `newline=""` | En Windows evita que aparezca una línea en blanco entre cada fila |
| `DictWriter(..., fieldnames=...)` | Escritor que recibe diccionarios y sabe en qué orden poner las columnas |
| `writeheader()` | Escribe la primera línea con los nombres |
| `writerow(fila)` | Escribe una fila |

---

## 7. Fase 5.2 — scikit-learn, línea por línea

Mismas 4 técnicas, ahora con herramientas hechas. Todas siguen el patrón [[fit-y-transform]]: `fit` aprende algo de los
datos, `transform` lo aplica.

```python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
datos = pd.read_csv("PokemonData.csv", encoding="utf-8-sig")
```
Se importan las tres herramientas y se recarga el CSV desde cero (para no arrastrar cambios de otras secciones).

### Técnicas 1 y 2
```python
datos = datos.drop(columns=["Num", "Name"])

imputador = SimpleImputer(strategy="constant", fill_value="None")
datos[["Type2"]] = imputador.fit_transform(datos[["Type2"]])
```
| Línea | Explicación |
|---|---|
| `drop(columns=[...])` | Elimina columnas. Devuelve una tabla nueva, por eso se reasigna a `datos` |
| `SimpleImputer(strategy="constant", fill_value="None")` | Configura el imputador: rellenar con el texto `"None"`. Otras estrategias: `"mean"`, `"median"`, `"most_frequent"` |
| `datos[["Type2"]]` | **Doble corchete** = tabla de una columna (2D). sklearn exige 2D. Con un solo corchete sería una serie (1D) y da error |
| `fit_transform` | Aprende el valor de relleno (aquí ya lo dimos) y lo aplica |

### Técnica 3
```python
datos["Generation"] = datos["Generation"].astype(str)

codificador = OneHotEncoder(sparse_output=False, dtype=int)
matriz_one_hot = codificador.fit_transform(datos[columnas_categoricas])
nombres_one_hot = codificador.get_feature_names_out(columnas_categoricas)
df_one_hot = pd.DataFrame(matriz_one_hot, columns=nombres_one_hot)

datos["Legendary"] = datos["Legendary"].astype(int)
```
| Línea | Explicación |
|---|---|
| `astype(str)` | Convierte Generation (1…6) a texto ("1"…"6") para que se trate como categoría, igual que en la versión nativa |
| `sparse_output=False` | Por defecto sklearn devuelve una matriz “dispersa” (guarda solo los 1s para ahorrar memoria). Con `False` devuelve una matriz normal, más fácil de ver |
| `dtype=int` | Que los valores sean 0/1 enteros, no 0.0/1.0 |
| `fit_transform(...)` | `fit` encuentra las categorías (y las ordena); `transform` crea las columnas 0/1 |
| `get_feature_names_out(...)` | Devuelve los nombres: `Type1_Bug`, `Type1_Dark`, … |
| `pd.DataFrame(matriz, columns=...)` | Convierte la matriz a tabla con nombres |
| `astype(int)` | `True` → 1, `False` → 0 |

### Técnica 4
```python
escalador = StandardScaler()
matriz_escalada = escalador.fit_transform(datos[columnas_numericas])
df_escalado = pd.DataFrame(matriz_escalada, columns=columnas_numericas)
print(escalador.mean_, escalador.scale_)
```
- `fit` calcula μ y σ de cada columna y los guarda en `escalador.mean_` y `escalador.scale_` (el guion bajo final es la
  convención de sklearn para “atributo aprendido”).
- `transform` aplica $z = (x-\mu)/\sigma$.
- Los valores impresos coinciden con los de la versión nativa → buena señal.

### Unir y guardar
```python
df_sklearn = pd.concat([df_escalado, df_one_hot, datos[["Legendary"]]], axis=1)
df_sklearn.to_csv("salidas/pokemon_preprocesado_sklearn.csv", index=False)
```
- `pd.concat([...], axis=1)` pega tablas **lado a lado** (`axis=1` = por columnas; `axis=0` sería una debajo de otra).
  Mismo orden que la versión nativa: numéricas → One-Hot → etiqueta.
- `index=False` evita guardar la columna de índice (0, 1, 2…) que pandas agrega.

---

## 8. Fase 5.3 — Verificar que nativo = sklearn

```python
df_nativo = pd.read_csv("salidas/pokemon_preprocesado_nativo.csv")
mismas_columnas = list(df_nativo.columns) == list(df_sklearn.columns)
diferencia_maxima = (df_nativo - df_sklearn).abs().max().max()
```
| Línea | Explicación |
|---|---|
| `list(...) == list(...)` | ¿Mismos nombres de columna en el mismo orden? → `True` |
| `df_nativo - df_sklearn` | Resta celda por celda |
| `.abs()` | Valor absoluto (que no importe el signo) |
| `.max().max()` | El primer `max` da el máximo por columna; el segundo, el máximo de todos |

**Resultado:** ~5 × 10⁻¹⁵. No es cero exacto porque las computadoras representan decimales con precisión limitada
(*punto flotante*) y las sumas en distinto orden acumulan errores minúsculos. A efectos prácticos: **son idénticos**. Esta
celda demuestra que la versión nativa está bien hecha.

---

## 9. Fase 5.4 — La forma correcta antes de entrenar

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
| Línea | Explicación |
|---|---|
| `X = ...` | Características **sin estandarizar** (numéricas originales + One-Hot). Ver [[caracteristicas-y-etiqueta]] |
| `y = datos["Legendary"]` | La etiqueta |
| `test_size=0.2` | 20 % para prueba (160 filas), 80 % para entrenamiento (640) |
| `stratify=y` | Mantiene 8.12 % de legendarios en ambos lados. Sin esto, por azar la prueba podría quedar con muy pocos. Ver [[desbalance-de-clases]] |
| `random_state=42` | Semilla del azar: misma división cada vez que se ejecuta (reproducible). 42 es un chiste de *La guía del autoestopista galáctico*; cualquier número sirve |
| `fit_transform(X_train[...])` | μ y σ se aprenden **solo** con entrenamiento |
| `transform(X_test[...])` | Prueba se transforma con la μ y σ de entrenamiento. **Nunca** `fit` con prueba |

**Por qué importa:** si la media se calcula con todos los datos, información de la prueba “se cuela” en el entrenamiento y
la evaluación sale optimista. Eso es [[fuga-de-informacion]]. Detalle en [[train-test-split]] y [[fit-y-transform]].

---

## 10. Fase 5.5 — Weka

### Por qué generar un ARFF
El CSV original tiene dos problemas para Weka:
1. El **BOM** invisible al inicio → Weka leería mal el nombre de la primera columna.
2. Los faltantes son celdas **vacías**; Weka espera **`?`**.

Por eso el notebook escribe `salidas/pokemon_weka.arff`, el formato nativo de [[weka]], con los tipos declarados.

### El código que genera el ARFF
```python
def texto_arff(texto):
    texto = texto.replace("\\", "\\\\")
    texto = texto.replace("'", "\\'")
    return "'" + texto + "'"
```
Función para poner los nombres entre comillas simples. Algunos nombres tienen apóstrofo (`Farfetch'd`) o `%`
(`Zygarde50% Forme`), que en ARFF romperían la línea. Se “escapan” poniendo una diagonal invertida antes del apóstrofo.

```python
tipos = sorted(df["Type1"].unique())
lista_tipos = ",".join(tipos)
```
Lista de los 18 tipos, ordenada, unida con comas: `Bug,Dark,Dragon,...`. En ARFF un atributo **nominal** se declara con
sus valores posibles entre llaves.

```python
archivo.write("@relation pokemon\n\n")
archivo.write("@attribute Num numeric\n")
archivo.write("@attribute Name string\n")
archivo.write("@attribute Type1 {" + lista_tipos + "}\n")
...
archivo.write("@attribute Generation numeric\n")
archivo.write("@attribute Legendary {FALSE,TRUE}\n\n")
archivo.write("@data\n")
```
Encabezado: nombre del dataset (`@relation`) y cada columna con su tipo. `\n` es salto de línea. `Generation` se declara
como `numeric` a propósito, para luego demostrar el filtro `NumericToNominal` en Weka.

```python
for fila in filas:
    tipo2 = fila["Type2"]
    if tipo2 == "":
        tipo2 = "?"
    valores = [fila["Num"], texto_arff(fila["Name"]), fila["Type1"], tipo2]
    ...
    archivo.write(",".join(valores) + "\n")
```
Usa `filas` (los datos **crudos** leídos al principio de la sección nativa), reemplaza faltantes por `?` y escribe cada
fila separada por comas.

### Los filtros en Weka y su porqué
| Paso | Filtro | Configuración | Equivale a |
|---|---|---|---|
| 1 | `Remove` | `attributeIndices = 1,2` | Técnica 1 |
| 2 | `ReplaceMissingWithUserConstant` | `attributes = 2`, `nominalStringReplacementValue = None` | Técnica 2 (`SimpleImputer` constante) |
| 3a | `NumericToNominal` | `attributeIndices = 9` | `astype(str)` de Generation |
| 4 | `Standardize` | por defecto | Técnica 4 (`StandardScaler`) |
| 3b | `NominalToBinary` | `attributeIndices = 1,2,9`, `transformAllValues = False` | Técnica 3 (`OneHotEncoder`) |

**Dos detalles que hay que entender:**
1. **Los índices cambian** después de `Remove`: al quitar las columnas 1 y 2, Type1 pasa a ser la 1, Type2 la 2, …,
   Generation la 9, Legendary la 10.
2. **El orden importa:** `Standardize` estandariza **todos** los atributos numéricos. Si se hiciera el One-Hot antes, las
   columnas 0/1 también serían numéricas y quedarían estandarizadas (mal). Por eso se estandariza **antes** del One-Hot.
   Además, `NominalToBinary` lleva `1,2,9` explícito para no tocar `Legendary` (la etiqueta).
3. **Error típico: aparece `Type1=None`.** En `ReplaceMissingWithUserConstant`, si `attributes` se deja por defecto
   (todas las columnas), Weka agrega la categoría `None` a la **lista de valores posibles** de todos los atributos
   nominales, aunque no tengan faltantes. Resultado: una columna `Type1=None` llena de ceros (inútil) y, peor, la etiqueta
   `Legendary` pasa a tener 3 clases `{None, FALSE, TRUE}`. Por eso se limita a `attributes = 2`. Moraleja: en Weka,
   **siempre limitar cada filtro a las columnas que deben cambiar**.
4. **Error típico: 51 atributos con `Legendary=FALSE` y `Legendary=TRUE`.** Si `attributeIndices` se deja en `first-last` (valor por defecto) y
   `transformAllValues = True`, la etiqueta también se parte en `Legendary=FALSE` y `Legendary=TRUE`. Eso está mal:
   la etiqueta no es una entrada de la red, debe quedarse como una sola columna. Solución: **Undo**, corregir la
   configuración y volver a aplicar. (`transformAllValues = True` crea una columna por valor incluso en atributos de solo
   2 valores; con `False`, un atributo binario queda en una sola columna 0/1.)

**Diferencias esperadas con Python:** Weka usa desviación **muestral** (÷ n−1), así que sus valores difieren en el
4.º decimal (ver [[desviacion-estandar]]); y nombra las columnas `Type1=Fire` en vez de `Type1_Fire`.

**Para el informe:** toma una captura después de cada **Apply** (lista de atributos a la izquierda) y una final. Pégalas
en la celda marcada con 📸 del notebook.

### 10.1 Verificar Weka contra scikit-learn (sección 5.6 del notebook)

**Dato curioso:** Weka escribe en la línea `@relation` del archivo guardado **todo el historial de filtros** con sus
opciones (`Remove-R1,2`, `ReplaceMissingWithUserConstant-A2-NNone`, …). Es una prueba de qué se aplicó, sirve como
evidencia en el informe.

**Leer el ARFF a mano:**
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
| Línea | Explicación |
|---|---|
| `linea.strip()` | Quita espacios y el salto de línea del final |
| `continue` | Si la línea está vacía, salta a la siguiente sin hacer nada más |
| `startswith("@attribute")` | Línea de encabezado: `@attribute Type1=Bug numeric` |
| `split(" ")[1]` | Parte por espacios y toma la 2.ª pieza: el nombre (`Type1=Bug`) |
| `en_datos = True` | A partir de `@data`, cada línea es una fila de datos |
| `linea.split(",")` | Separa los valores de la fila |

**Igualar formatos:** Weka nombra `Type1=Bug` y sklearn `Type1_Bug` → `replace("=", "_")`. La etiqueta llega como
`FALSE`/`TRUE` → se pasa a `0`/`1`. `astype(float)` convierte todo el texto a números. `df_weka[df_sklearn.columns]`
reordena las columnas de Weka en el mismo orden que sklearn (Weka pone las One-Hot donde estaba la columna original).

**Comparar:**
- **One-Hot y etiqueta:** diferencia **0** → idénticas.
- **Numéricas sin corregir:** diferencia ~0.005. ¿Por qué? Weka estandariza con la desviación **muestral**
  $s = \sqrt{\frac{1}{n-1}\sum(x-\mu)^2}$ y sklearn con la **poblacional** $\sigma = \sqrt{\frac{1}{n}\sum(x-\mu)^2}$.
  Ver [[desviacion-estandar]].
- **La corrección:** como $s = \sigma\sqrt{\frac{n}{n-1}}$, entonces $z_{weka} = \frac{x-\mu}{s} = z_{sklearn}\cdot\sqrt{\frac{n-1}{n}}$.
  Despejando: $z_{sklearn} = z_{weka}\cdot\sqrt{\frac{n}{n-1}}$. Eso hace `factor = math.sqrt(n / (n - 1))`.
- **Numéricas corregidas:** diferencia ~$5\times10^{-7}$, que es solo porque Weka guarda 6 decimales.

**Conclusión:** las tres herramientas producen el mismo preprocesamiento. 🎉

---

## 11. Resumen visual del pipeline

```
PokemonData.csv (800 × 12)
   │
   ├─ 1. Eliminar Num, Name ............................ (800 × 10)
   ├─ 2. Type2 vacío → "None" .......................... sin faltantes
   ├─ 3. One-Hot Type1(18) + Type2(19) + Generation(6)
   │     Legendary → 0/1 ................................ (800 × 50)
   └─ 4. Z-score en HP, Attack, Defense, SpAtk, SpDef, Speed
         │
         ▼
   Tabla 100 % numérica, sin huecos, sin orden falso, escalas comparables
         │
         ▼
   Lista para una MLP: 49 entradas → capas ocultas → 1 salida sigmoide
```

## 12. Preguntas que te pueden hacer (y respuestas cortas)

- **¿Por qué no borraste las filas con Type2 vacío?** Perdería el 48 % de los datos, y el vacío significa algo.
- **¿Por qué no rellenaste con la moda?** Inventaría que 386 Pokémon son tipo Flying.
- **¿Por qué One-Hot y no números 1, 2, 3?** Los tipos no tienen orden; con números la red creería que sí.
- **¿Por qué estandarizar si todas las estadísticas van de 1 a 255?** Tienen dispersiones distintas, se mezclan con columnas
  0/1, y las redes convergen mejor con entradas centradas en 0 y escala 1 ([[descenso-del-gradiente]]).
- **¿Por qué Z-score y no Min-Max?** Hay outliers reales (Blissey); Min-Max aplastaría al resto de los datos.
- **¿Por qué no eliminaste outliers?** Son reales y muchos son legendarios: la clase que queremos detectar.
- **¿Generation es numérica?** No, es categórica: “Gen 6” no es el doble de “Gen 3”.
- **¿Qué es la fuga de información?** Usar información de prueba al preparar entrenamiento. Se evita con `fit` solo en
  entrenamiento.

## Conceptos usados en esta práctica
[[aprendizaje-supervisado]] · [[aprendizaje-no-supervisado]] · [[clasificacion]] · [[regresion]] ·
[[caracteristicas-y-etiqueta]] · [[desbalance-de-clases]] · [[tipos-de-variables]] · [[valores-faltantes]] ·
[[one-hot-encoding]] · [[estandarizacion-z-score]] · [[normalizacion-min-max]] · [[outliers]] · [[media]] ·
[[desviacion-estandar]] · [[mediana-y-cuartiles]] · [[asimetria]] · [[distribucion-normal]] · [[correlacion-de-pearson]] ·
[[histograma-y-boxplot]] · [[train-test-split]] · [[fuga-de-informacion]] · [[fit-y-transform]] · [[sobreajuste]] ·
[[red-neuronal]] · [[mlp]] · [[funciones-de-activacion]] · [[descenso-del-gradiente]] · [[cnn]] · [[weka]]
