---
titulo: Guía para dummies — Práctica 2
tags: [practica, guia]
categoria: practica
practica: practica2
conceptos: [aprendizaje-supervisado, clasificacion, caracteristicas-y-etiqueta, desbalance-de-clases, tipos-de-variables, valores-faltantes, outliers, mediana-y-cuartiles, histograma-y-boxplot, one-hot-encoding, estandarizacion-z-score, train-test-split, fuga-de-informacion, fit-y-transform, pipeline, column-transformer, mlp, red-neuronal, funciones-de-activacion, optimizador-adam, descenso-del-gradiente, funcion-de-perdida, validacion-cruzada, grid-search, regularizacion-l2, metricas-de-clasificacion, matriz-de-confusion, sobreajuste, subajuste]
---

# Guía para dummies — Práctica 2: Pipelines, validación cruzada y MLPClassifier (Pokémon)

> Esta guía acompaña al notebook `practica2_pokemon.ipynb`. Sigue el mismo orden. Cada vez que aparece un concepto
> enlazado como [[pipeline|así]], tiene su nota detallada en la carpeta `../conceptos/`. Lo que ya se explicó en la
> [[practica1/GUIA_DUMMIES|Práctica 1]] no se repite: se enlaza.

---

## 0. Antes de empezar

### ¿Qué pide la práctica, en cristiano?
En la Práctica 1 preparamos los datos **a mano**, paso por paso. Ahora toca:

1. Volver a explorar el dataset rápido (EDA) y separar X e y (Fase 1).
2. Meter **todo el preprocesamiento + la red neuronal en un solo objeto**: un [[pipeline]] (Fase 2).
3. Evaluar la red de forma **seria**: con [[validacion-cruzada|validación cruzada]], buscando los mejores
   hiperparámetros con [[grid-search|GridSearchCV]] y mirando precisión, recall, F1 y [[matriz-de-confusion]] (Fase 3).
4. Sacar conclusiones: ¿[[sobreajuste|sobreajusta]]? ¿cuánto ayudó el preprocesamiento? (Fase 4).

### Archivos de la práctica
| Archivo | Qué es |
|---|---|
| `PRACTICA2.docx` | Enunciado |
| `PokemonData.csv` | Datos originales (los mismos de la Práctica 1: 800 Pokémon, 12 columnas) |
| `practica2_pokemon.ipynb` | El notebook con todo: informe + código |
| `requirements.txt` | Librerías y versiones exactas usadas (las mismas de la Práctica 1) |
| `salidas/resultados_gridsearch.csv` | Tabla con las 24 combinaciones probadas por `GridSearchCV` |
| `GUIA_DUMMIES.md` | Esta guía |

### Cómo ejecutarlo
```powershell
cd C:\Users\barry\maxi\u\deep\practicas\practica2
.venv\Scripts\activate
jupyter lab
```
Si no existe la carpeta `.venv`:
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
La celda de `GridSearchCV` entrena 120 redes; tarda alrededor de un minuto.

### Decisiones de estilo del código
Las mismas de la Práctica 1: `for` normales en vez de *list comprehensions*, nombres largos en español y comentarios
escuetos. El “por qué” vive en esta guía.

---

## 1. Celda de imports

```python
import os
import warnings

import pandas as pd
import matplotlib.pyplot as plt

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

COLOR_AZUL = "#2a78d6"
COLOR_NARANJA = "#eb6834"
SEMILLA = 42
```

| Import | Para qué |
|---|---|
| `ColumnTransformer` | Aplicar un tratamiento distinto a cada grupo de columnas → [[column-transformer]] |
| `Pipeline` | Encadenar pasos (preprocesar → modelo) en un solo objeto → [[pipeline]] |
| `SimpleImputer` | Rellenar `Type2` vacío con `"None"` → [[valores-faltantes]] |
| `OneHotEncoder`, `StandardScaler` | Las mismas técnicas de la Práctica 1 → [[one-hot-encoding]], [[estandarizacion-z-score]] |
| `MLPClassifier` | La red neuronal de scikit-learn → [[mlp]] |
| `train_test_split` | Separar entrenamiento y prueba → [[train-test-split]] |
| `StratifiedKFold`, `cross_val_score` | Validación cruzada estratificada → [[validacion-cruzada]] |
| `GridSearchCV` | Probar combinaciones de hiperparámetros con validación cruzada → [[grid-search]] |
| `accuracy_score`, `classification_report` | Métricas → [[metricas-de-clasificacion]] |
| `ConfusionMatrixDisplay` | Dibujar la [[matriz-de-confusion]] |
| `ConvergenceWarning` | El tipo de aviso que se silencia (ver abajo) |

**¿Por qué silenciar `ConvergenceWarning`?** Cuando `MLPClassifier` llega a `max_iter=500` épocas sin estabilizarse, lanza
ese aviso. En `GridSearchCV` se entrenan 120 redes y algunas combinaciones (por ejemplo, sin escalar) lo disparan muchas
veces, llenando la salida de texto rojo. No es un error: el modelo igual se entrena y se evalúa.

**`SEMILLA = 42`:** se usa en todos los `random_state`. Así la división, los pliegues y los pesos iniciales de la red son
siempre los mismos y los resultados se pueden **reproducir** exactamente.

---

## 2. Fase 1 — Exploración del dataset

### 2.1 Por qué el mismo dataset
El enunciado pide un dataset de clasificación. Pokémon ya cumple y ya lo conocemos a fondo (descripción de columnas en la
Práctica 1, sección 3.8). Además, tiene **numéricas + categóricas + faltantes + desbalance**: justo lo que necesita un
`ColumnTransformer` para tener sentido.

### 2.2 `head`, `info`, `describe`, faltantes
Idénticos a la Práctica 1 (ver [[practica1/GUIA_DUMMIES|guía P1, sección 4]]). Lo importante que confirman:
- 800 filas × 12 columnas.
- `Type2` tiene 386 faltantes (48.25 %) → faltante estructural, se imputa con `"None"` ([[valores-faltantes]]).
- Detalle nuevo: `df.info()` muestra el tipo `str` para las columnas de texto (pandas 3 ya no usa `object`).

### 2.3 Outliers con IQR + boxplot
El mismo bucle de la Práctica 1 ([[mediana-y-cuartiles|regla IQR]], [[histograma-y-boxplot|boxplot]]). Resultado: HP 19,
Defense 13, SpAtk 10, Attack 7, SpDef 7, Speed 2 outliers. **Se conservan** porque son reales ([[outliers]]).

### 2.4 Distribución de clases
735 no legendarios (91.88 %) vs 65 legendarios (8.12 %) → [[desbalance-de-clases]].
**Consecuencias en esta práctica:**
- `stratify=y` en la división y `StratifiedKFold` en la validación cruzada.
- La métrica para elegir el mejor modelo es el **F1** de la clase legendaria, no la exactitud.

### 2.5 Separar X e y
```python
columnas_categoricas = ["Type1", "Type2", "Generation"]

X = df[columnas_numericas + columnas_categoricas]
y = df["Legendary"].astype(int)
```
| Línea | Explicación |
|---|---|
| `columnas_numericas + columnas_categoricas` | Suma de listas = una lista con las 9 columnas que entran a la red |
| `df[lista]` | Selecciona solo esas columnas. `Num` y `Name` quedan fuera (son identificadores) |
| `astype(int)` | `True` → 1, `False` → 0 |

**Diferencia clave con la Práctica 1:** aquí X todavía está **“crudo”** (texto, NaN, escalas distintas). No se transforma
nada a mano: eso lo hará el pipeline. Ver [[caracteristicas-y-etiqueta]].

---

## 3. Fase 2 — El pipeline

### 3.1 La idea
En la Práctica 1 hicimos: imputar → One-Hot → escalar → (luego dividir y cuidar la fuga a mano). Eran muchos objetos
sueltos (`imputador`, `codificador`, `escalador`) y había que acordarse del orden y de hacer `fit` solo en entrenamiento.

Un **[[pipeline]]** es una “cadena de montaje”: le das los datos crudos y por dentro pasan por cada estación. Un solo
`fit`, un solo `predict`.

```
X crudo (9 columnas)
   │
   ▼
ColumnTransformer ─┬─ numéricas (6)  ──► StandardScaler ───────────────────► 6 columnas
                   └─ categóricas (3) ─► SimpleImputer ─► OneHotEncoder ───► 43 columnas
   │                                                                  (unidas: 49)
   ▼
MLPClassifier (49 → 50 → 25 → 1)
   │
   ▼
predicción 0 / 1
```

### 3.2 El `ColumnTransformer`
```python
procesador_categorico = Pipeline([
    ("imputador", SimpleImputer(strategy="constant", fill_value="None")),
    ("one_hot", OneHotEncoder(handle_unknown="ignore")),
])

preprocesador = ColumnTransformer([
    ("numericas", StandardScaler(), columnas_numericas),
    ("categoricas", procesador_categorico, columnas_categoricas),
])
```
| Pieza | Explicación |
|---|---|
| `Pipeline([...])` | Lista de pasos `(nombre, objeto)`. Se ejecutan en orden |
| `("imputador", SimpleImputer(...))` | Paso 1 de las categóricas: NaN → `"None"`. El nombre `"imputador"` lo elegimos nosotros |
| `("one_hot", OneHotEncoder(...))` | Paso 2: una columna 0/1 por categoría |
| `handle_unknown="ignore"` | Si en prueba (o en un pliegue) aparece una categoría que no se vio al entrenar, se codifica como todo ceros en vez de dar error. **Importante:** `Type1 = Flying` solo tiene 4 Pokémon; en algún pliegue puede no aparecer en entrenamiento |
| `ColumnTransformer([...])` | Lista de `(nombre, transformador, columnas)`. Cada transformador recibe **solo** sus columnas |
| `("numericas", StandardScaler(), columnas_numericas)` | A las 6 estadísticas: Z-score |
| `("categoricas", procesador_categorico, columnas_categoricas)` | A `Type1`, `Type2`, `Generation`: imputar + One-Hot |

**Un pipeline dentro de otro:** `procesador_categorico` es un pipeline pequeño metido en el `ColumnTransformer`, que a su
vez irá dentro del pipeline grande. Se pueden anidar sin límite. Ver [[column-transformer]].

**¿Y `Generation`?** Es un número (1–6), pero al estar en la lista de categóricas el `OneHotEncoder` trata cada valor como
una categoría distinta. No hace falta convertirla a texto como en la Práctica 1. Pasa también por el imputador, que no hace
nada porque no tiene faltantes.

**¿Las columnas que no se nombran?** Por defecto (`remainder="drop"`) se descartan. Como X ya solo tiene las 9 columnas
útiles, no se pierde nada.

### 3.3 El pipeline completo
```python
modelo = Pipeline([
    ("preprocesamiento", preprocesador),
    ("red", MLPClassifier(hidden_layer_sizes=(50, 25), activation="relu", solver="adam",
                          max_iter=500, random_state=SEMILLA)),
])
```
| Parámetro | Significado |
|---|---|
| `hidden_layer_sizes=(50, 25)` | Dos capas ocultas: 50 neuronas y luego 25. La entrada (49) y la salida (1) las deduce sola → [[mlp]] |
| `activation="relu"` | Activación de las capas ocultas: `max(0, x)` → [[funciones-de-activacion]]. La salida usa sigmoide (logística) automáticamente porque es binaria |
| `solver="adam"` | El algoritmo que ajusta los pesos → [[optimizador-adam]] (variante de [[descenso-del-gradiente]]) |
| `max_iter=500` | Máximo de **épocas** (pasadas completas por los datos) |
| `random_state=SEMILLA` | Pesos iniciales reproducibles |

Otros valores por defecto que conviene conocer: `alpha=0.0001` ([[regularizacion-l2]]), `learning_rate_init=0.001`,
`batch_size=min(200, n)`, y la red **se detiene antes** de 500 épocas si la pérdida no mejora más de `tol=1e-4` durante
10 épocas seguidas (`n_iter_no_change=10`).

**Número de parámetros:** 49·50 + 50 = 2 500; 50·25 + 25 = 1 275; 25·1 + 1 = 26 → **3 801 pesos** para aprender con solo
640 filas. Spoiler: [[sobreajuste]].

Al escribir `modelo` solo en la última línea de la celda, Jupyter dibuja un diagrama interactivo del pipeline.

### 3.4 División train / test
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEMILLA
)
```
Igual que en la Práctica 1 ([[train-test-split]]): 640 / 160 filas, ambas con 8.12 % de legendarios. La prueba tiene
**solo 13 legendarios**: tenlo presente al leer las métricas.

### 3.5 Entrenar y evaluar
```python
modelo.fit(X_train, y_train)
prediccion_train = modelo.predict(X_train)
prediccion_test = modelo.predict(X_test)
```
**Qué pasa por dentro de `modelo.fit(X_train, y_train)`:**
1. `preprocesador.fit_transform(X_train)`: el escalador **aprende** medias y desviaciones de X_train; el imputador y el
   One-Hot aprenden las categorías de X_train; se transforma X_train → matriz 640 × 49.
2. `red.fit(matriz, y_train)`: la red entrena con esa matriz.

**Qué pasa dentro de `modelo.predict(X_test)`:**
1. `preprocesador.transform(X_test)`: **solo aplica** lo aprendido (medias de entrenamiento). Nunca vuelve a aprender.
2. `red.predict(...)`.

Eso es exactamente la regla de [[fit-y-transform]] para evitar [[fuga-de-informacion]], pero automática.

| Línea | Explicación |
|---|---|
| `modelo.named_steps["red"].n_iter_` | Accede al paso `"red"` del pipeline y lee cuántas épocas entrenó (157: paró antes de 500 por el criterio de parada) |
| `accuracy_score(real, predicho)` | Proporción de aciertos |
| `classification_report(...)` | Tabla de precisión, recall, F1 y soporte por clase → [[metricas-de-clasificacion]] |
| `target_names=[...]` | Nombres bonitos para las clases 0 y 1 |
| `ConfusionMatrixDisplay.from_predictions(...)` | Calcula y dibuja la [[matriz-de-confusion]] |
| `cmap="Blues"` | Escala de color: más oscuro = más casos |

**Resultado del modelo base:**

| | Valor |
|---|---|
| Accuracy entrenamiento | **1.000** |
| Accuracy prueba | 0.925 |
| Precisión / Recall / F1 (legendario) | 0.55 / 0.46 / 0.50 |
| Matriz de confusión | 142 VN, 5 FP, 7 FN, 6 VP |

**Cómo leerlo:**
- 92.5 % de exactitud suena bien… pero decir siempre “no legendario” da 91.9 %. La exactitud **engaña** con clases
  desbalanceadas.
- Recall 0.46: de 13 legendarios solo detecta 6.
- 100 % en entrenamiento vs 92.5 % en prueba → [[sobreajuste]].

### 3.6 ¿Qué recibe la red?
```python
preprocesador_ajustado = modelo.named_steps["preprocesamiento"]
matriz_procesada = preprocesador_ajustado.transform(X_train)
nombres_columnas = preprocesador_ajustado.get_feature_names_out()
```
Sirve para **abrir la caja**: 640 × 49, igual que en la Práctica 1. Los nombres llevan como prefijo el nombre del
transformador: `numericas__HP`, `categoricas__Type1_Bug`… (doble guion bajo).

---

## 4. Fase 3 — Validación cruzada

### 4.1 ¿Por qué no basta con train/test?
Con 13 legendarios en prueba, un acierto más o menos mueve el recall ~8 puntos. Otra semilla daría otra partición y otro
número. La [[validacion-cruzada]] repite el experimento varias veces y da **media ± desviación**.

```
Entrenamiento (640 filas) dividido en 5 pliegues de 128:
Ronda 1: [VAL][ent][ent][ent][ent]
Ronda 2: [ent][VAL][ent][ent][ent]
Ronda 3: [ent][ent][VAL][ent][ent]
Ronda 4: [ent][ent][ent][VAL][ent]
Ronda 5: [ent][ent][ent][ent][VAL]
→ 5 puntajes → media y desviación
```
El conjunto de **prueba (160)** no participa: se reserva para el final.

### 4.2 `cross_val_score`
```python
validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

accuracy_pliegues = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="accuracy")
f1_pliegues = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="f1")
```
| Pieza | Explicación |
|---|---|
| `StratifiedKFold(n_splits=5)` | 5 pliegues, cada uno con la misma proporción de legendarios (~10–11 por pliegue) |
| `shuffle=True` | Mezcla antes de cortar (si no, los pliegues seguirían el orden de la Pokédex) |
| `cross_val_score(modelo, X, y, cv, scoring)` | Para cada ronda: clona el pipeline, lo entrena con 4 pliegues y lo evalúa en el quinto. Devuelve 5 números |
| `scoring="f1"` | F1 de la clase positiva (1 = legendario) |
| `.mean()`, `.std()` | Media y desviación de los 5 puntajes |

**Por qué el pipeline es clave aquí:** en cada ronda el `StandardScaler` se ajusta **solo con los 4 pliegues de
entrenamiento**. Si hubiéramos escalado todo X antes, el pliegue de validación habría “contaminado” las medias
([[fuga-de-informacion]]).

**Resultado:** accuracy **0.955 ± 0.008** (muy estable) y F1 **0.699 ± 0.057** (de 0.59 a 0.75). El F1 varía mucho más
porque depende de ~10 legendarios por pliegue.

**La gráfica de barras:** para poner dos barras lado a lado, cada barra de accuracy se corre 0.2 a la izquierda y cada una
de F1 0.2 a la derecha (por eso los dos `for` que arman `posiciones_accuracy` y `posiciones_f1`). `plt.axhline` dibuja
una línea horizontal en la media.

### 4.3 Impacto del preprocesamiento
```python
def armar_pipeline(escalar, usar_categoricas):
    transformaciones = []
    if escalar:
        transformaciones.append(("numericas", StandardScaler(), columnas_numericas))
    else:
        transformaciones.append(("numericas", "passthrough", columnas_numericas))
    if usar_categoricas:
        transformaciones.append(("categoricas", procesador_categorico, columnas_categoricas))
    ...
```
| Pieza | Explicación |
|---|---|
| `"passthrough"` | Palabra especial del `ColumnTransformer`: deja pasar las columnas **sin tocarlas** |
| Si `usar_categoricas` es falso | No se agrega el transformador de categóricas → esas columnas se descartan |
| `variantes = {...}` | Diccionario nombre → pipeline, para recorrerlo con un `for` |

| Variante | F1 medio | Desviación |
|---|---|---|
| Completo | **0.699** | 0.057 |
| Sin escalar | 0.435 | 0.158 |
| Sin categóricas | 0.629 | 0.114 |

**La curva de pérdida** (`loss_curve_` guarda la pérdida de cada época → [[funcion-de-perdida]]):
- Con escalado: baja suave y continua hasta ~0.003.
- Sin escalar: empieza más alta (~1.8), es ruidosa, se estanca cerca de 0.1 y para en la época 132 porque no mejora.
- Se usa escala logarítmica en Y (`plt.yscale("log")`) porque las pérdidas van de 1.8 a 0.003; en escala normal la parte
  final se vería plana.

**Por qué pasa:** sin escalar, las estadísticas valen 5–255 y las One-Hot 0–1. Los gradientes de unas y otras tienen
tamaños muy distintos y el [[descenso-del-gradiente]] avanza en zigzag ([[estandarizacion-z-score]]). Quitar las categóricas
quita información útil (37.5 % de los Dragon y 24.6 % de los Psychic son legendarios).

### 4.4 `GridSearchCV`
```python
parametros = {
    "red__hidden_layer_sizes": [(10,), (25,), (50, 25), (100, 50)],
    "red__learning_rate_init": [0.001, 0.01],
    "red__alpha": [0.0001, 0.01, 1.0],
}

busqueda = GridSearchCV(modelo, parametros, cv=validacion, scoring="f1", return_train_score=True)
busqueda.fit(X_train, y_train)
```
| Pieza | Explicación |
|---|---|
| `"red__alpha"` | **Paso + dos guiones bajos + parámetro**. Así se le dice al pipeline “el `alpha` del paso llamado `red`” |
| `(10,)` | Tupla de un elemento: una sola capa oculta de 10 neuronas. La coma es obligatoria (`(10)` sería solo el número 10) |
| 4 × 2 × 3 = 24 combinaciones | × 5 pliegues = **120 entrenamientos** |
| `scoring="f1"` | Elige la combinación con mejor F1 medio (por el desbalance) |
| `return_train_score=True` | Guarda también el puntaje en entrenamiento → permite ver el sobreajuste |
| `busqueda.best_params_` | La mejor combinación |
| `busqueda.best_estimator_` | El pipeline con esa combinación, **reentrenado con todo X_train** (`refit=True` por defecto) |

Qué es cada hiperparámetro: capacidad de la red ([[mlp]]), tamaño del paso ([[optimizador-adam]]) y fuerza de la
[[regularizacion-l2]]. Ver [[grid-search]].

**La tabla `cv_results_`:** un diccionario con una fila por combinación. Las columnas que usamos:
`mean_train_score`, `mean_test_score` (en realidad es **validación**, sklearn lo llama *test*), `std_test_score` y
`rank_test_score` (1 = la mejor). El `for` arma un texto legible por combinación (`"(25,) | lr=0.001 | alpha=0.01"`) y se
guarda en `salidas/resultados_gridsearch.csv`.

**La gráfica:** barras = F1 medio de validación, rayita negra (`xerr`) = ± desviación, punto naranja = F1 de entrenamiento.
La distancia entre el punto y la barra **es el sobreajuste**.

**Resultado:**
- Mejor: **una capa de 25 neuronas, `lr=0.001`, `alpha=0.01` → F1 0.760 ± 0.036**.
- La arquitectura pedida `(50, 25)` con valores por defecto queda en 0.699.
- Las 5 mejores están entre 0.73 y 0.76, diferencias **menores que su desviación**: son prácticamente empates.
- Casi todas tienen entrenamiento = 1.0 → memorizan.
- Las de menor capacidad (10 neuronas con `lr=0.001`, o `alpha=1.0` con redes chicas) tienen entrenamiento 0.87–0.94 y
  validación 0.63–0.71 → [[subajuste]].

### 4.5 Evaluación final en prueba
| Modelo | Accuracy prueba | Precisión | Recall | F1 | F1 en validación cruzada |
|---|---|---|---|---|---|
| Base `(50, 25)` | 0.925 | 0.55 | 0.46 | 0.50 | 0.699 ± 0.057 |
| Mejor `(25,)` | 0.931 | 0.60 | 0.46 | 0.52 | 0.760 ± 0.036 |

Matriz del mejor: 143 VN, 4 FP, 7 FN, 6 VP. Un falso positivo menos que el base.

**¿Por qué el F1 de prueba (0.52) es menor que el de validación (0.76)?** La prueba son 13 legendarios: cada fallo resta
~8 puntos de recall. La validación cruzada promedia 5 particiones; es la estimación más confiable. La prueba solo confirma
que no hay un desastre.

### 4.6 Mirar los errores
```python
posicion = 0
for indice in X_test.index:
    real = y_test[indice]
    predicho = prediccion_test_final[posicion]
    ...
    posicion = posicion + 1
```
| Pieza | Explicación |
|---|---|
| `X_test.index` | Los números de fila **originales** (de `df`) que cayeron en prueba |
| `y_test[indice]` | La etiqueta real de esa fila (se accede por índice original) |
| `prediccion_test_final[posicion]` | La predicción es un arreglo sin índices: se accede por posición 0, 1, 2… Por eso se lleva el contador `posicion` |
| `df.loc[lista, columnas]` | Recupera nombre y estadísticas de esas filas para verlas |

**Hallazgo interesante:**
- **No detectados (FN):** Articuno, Moltres, Regirock, Cobalion, Darkrai, Diancie, Zygarde 50 %. Todos suman 580–600: el
  **mínimo** de los legendarios.
- **Falsas alarmas (FP):** Mega Gardevoir (618) y **Mew, Manaphy y Cresselia** (600). Estos tres son míticos/legendarios
  en los juegos, pero el dataset los marca como `False`.

Es decir, parte del “error” es **ruido en la etiqueta**. La red no está tan equivocada; el dataset sí.

---

## 5. ¿Sobreajuste o subajuste?

| Situación | Entrenamiento | Validación | Diagnóstico |
|---|---|---|---|
| Casi todas las combinaciones | 1.00 | 0.70–0.76 | **Sobreajuste** (memoriza) |
| Red chica + `alpha=1.0` | 0.87–0.92 | 0.63–0.71 | **Subajuste** (no le alcanza) |
| Mejor `(25,)`, `alpha=0.01` | 0.998 | 0.760 | Sobreajuste reducido, no eliminado |

**Respuesta para el informe:** el modelo **sobreajusta**. 3 801 parámetros para 640 filas y 52 legendarios en
entrenamiento es demasiada capacidad. Reducir la red y regularizar ayudó un poco; regularizar demasiado lleva al subajuste.
Ver [[sobreajuste]] y [[subajuste]].

---

## 6. Resumen visual

```
PokemonData.csv (800 × 12)
   │  X = 9 columnas crudas, y = Legendary (0/1)
   │  train_test_split estratificado → 640 / 160
   ▼
Pipeline ─────────────────────────────────────────────────────────────
│ ColumnTransformer                                                   │
│   numéricas  → StandardScaler                         (6)           │
│   categóricas → SimpleImputer("None") → OneHotEncoder (43)          │
│ MLPClassifier (relu, adam)                            49 → … → 1    │
───────────────────────────────────────────────────────────────────────
   │
   ├─ cross_val_score (5 pliegues estratificados) → F1 0.699 ± 0.057
   ├─ variantes: sin escalar 0.435 | sin categóricas 0.629
   ├─ GridSearchCV (24 combinaciones × 5) → (25,), lr 0.001, alpha 0.01 → F1 0.760 ± 0.036
   └─ prueba final → accuracy 0.931, F1 legendario 0.52
```

## 7. Preguntas que te pueden hacer (y respuestas cortas)

- **¿Para qué sirve el pipeline si el resultado es el mismo que a mano?** Evita la fuga de información en cada pliegue, junta
  todo en un objeto que se entrena y aplica a datos nuevos con una línea, y permite usar `GridSearchCV` sobre todo el proceso.
- **¿Por qué `ColumnTransformer`?** Porque numéricas y categóricas necesitan tratamientos distintos; sin él habría que
  separar, transformar y volver a unir a mano.
- **¿Por qué `handle_unknown="ignore"`?** Para que una categoría rara que no aparece en un pliegue de entrenamiento no rompa
  la validación.
- **¿Por qué F1 y no accuracy para elegir?** Con 92 % de una clase, la accuracy premia al modelo que ignora a los
  legendarios.
- **¿Qué es `alpha`?** Regularización L2: castiga pesos grandes para que la red no memorice.
- **¿Por qué `StratifiedKFold` y no `KFold`?** Para que cada pliegue tenga ~10 legendarios; sin estratificar alguno podría
  tener muy pocos.
- **¿La validación cruzada reemplaza al conjunto de prueba?** No. La validación cruzada sirve para **elegir**; la prueba,
  que nunca se tocó, para **confirmar** al final.
- **¿Qué impacto tuvo el preprocesamiento?** Sin escalar el F1 cae de 0.70 a 0.44; sin categóricas a 0.63. Pesa más que
  cualquier ajuste de hiperparámetros (+0.06).
- **¿Es Deep Learning de verdad?** Es una red neuronal pequeña (MLP). Con 800 filas tabulares un modelo clásico puede
  rendir igual; aquí lo importante es el proceso.

## Conceptos usados en esta práctica
[[aprendizaje-supervisado]] · [[clasificacion]] · [[caracteristicas-y-etiqueta]] · [[desbalance-de-clases]] ·
[[tipos-de-variables]] · [[valores-faltantes]] · [[outliers]] · [[mediana-y-cuartiles]] · [[histograma-y-boxplot]] ·
[[one-hot-encoding]] · [[estandarizacion-z-score]] · [[train-test-split]] · [[fuga-de-informacion]] · [[fit-y-transform]] ·
[[pipeline]] · [[column-transformer]] · [[mlp]] · [[red-neuronal]] · [[funciones-de-activacion]] · [[optimizador-adam]] ·
[[descenso-del-gradiente]] · [[funcion-de-perdida]] · [[validacion-cruzada]] · [[grid-search]] · [[regularizacion-l2]] ·
[[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[sobreajuste]] · [[subajuste]]
