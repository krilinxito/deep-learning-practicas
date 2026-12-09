---
titulo: Índice de referencia rápida de código (Defensa P1–P7)
tags: [referencia, indice, defensa]
categoria: referencia
---

# Tutoriales de código desde 0 — Defensa Deep Learning (Prácticas 1 a 7)

> Estas 4 guías están pensadas como **tutoriales completos desde cero**: no asumen que ya sabes usar NumPy, scikit-learn, Keras ni PyTorch. Primero te explican **qué es cada herramienta con ejemplos chiquititos paso a paso**, después te muestran **cómo aparece eso mismo en tus notebooks (P1 a P7)**, y al final de cada guía tienes un **⚡ Resumen exprés de 2 minutos** para repasar rápido antes de entrar a defender.

---

## Mapa mental: ¿por qué existen 4 herramientas distintas?

Imagina que estás cocinando un plato complejo. No usas el mismo utensilio para cortar verduras, mezclar masa y hornear. En tus 7 prácticas pasa igual:

| Orden de lectura | Herramienta | Qué es en 1 frase (desde 0) | Analogía |
|---|---|---|---|
| **1.º** | **Python, NumPy y Pandas** | El idioma base y las cajas para guardar tablas, listas de números y fotos antes de pasárselas a cualquier IA. | 🔪 **Cuchillo, tabla de picar y tuppers** |
| **2.º** | **Scikit-learn (+ XGBoost / SHAP / LIME)** | La librería que limpia tablas sin hacer trampa, parte datos en train/test, entrena modelos clásicos/árboles y calcula métricas. | 🏭 **Fábrica automática de tablas** |
| **3.º** | **TensorFlow / Keras** | Librería de redes neuronales de alto nivel: apilas capas en una lista y `.fit()` entrena y evalúa casi todo solo. | 🚗 **Auto automático** |
| **4.º** | **PyTorch (+ Hugging Face)** | Librería de redes neuronales donde tú controlas cada paso a mano (gradientes, ejes, memoria); el estándar moderno para Transformers y XAI. | 🔧 **Auto con caja manual / taller** |

> [!TIP] Cómo estudiar sin perder tiempo ni memorizar
> - **Primera pasada (aprender de verdad):** lee los 4 tutoriales en el orden `1 → 2 → 3 → 4`. Cada uno empieza desde 0 con ejemplos de juguete y luego los conecta con tu código real.
> - **Segunda pasada (antes de la defensa):** salta directo al **⚡ Resumen exprés** al final de cada guía para refrescar todo en 2 minutos por herramienta.

---

## 1. Los 4 tutoriales desde cero (léelos en este orden)

1. [[referencia_codigo/python_numpy_sintaxis|1. Python, NumPy y Pandas desde 0]] — listas, tuplas, diccionarios, funciones, clases, copias vs referencias, qué es un array/tensor 1D–4D, slicing (`[:, -1, :]`, `[:, :-1]`), máscaras (`~`), `axis`/`dim`, `reshape` vs `transpose`, broadcasting y Pandas + **⚡ Resumen exprés**.
2. [[referencia_codigo/scikit_learn|2. Scikit-learn (+ XGBoost, SHAP y LIME) desde 0]] — filosofía `fit`/`transform`/`predict`, splits sin fuga (`train_test_split`, `StratifiedKFold`, `StratifiedGroupKFold`), `ColumnTransformer` y `Pipeline`, texto (`CountVectorizer`/`TfidfVectorizer`), modelos clásicos y árboles, métricas (`F1`, `ROC-AUC`, `RMSE`) y XAI tabular + **⚡ Resumen exprés**.
3. [[referencia_codigo/tensorflow_keras|3. TensorFlow y Keras desde 0 (+ Tabla Keras ↔ PyTorch)]] — qué es una red neuronal en código, tu primera red paso a paso, `Sequential` vs API Funcional, NHWC, `.compile()`/`.fit()`/`EarlyStopping`, pérdidas vs activaciones, conteo de parámetros sin memorizar, **tabla oro Keras ↔ PyTorch** + **⚡ Resumen exprés**.
4. [[referencia_codigo/pytorch|4. PyTorch y Hugging Face desde 0 (P3–P7)]] — qué es un tensor y cómo funciona `autograd` con números chiquitos, cómo escribir un `nn.Module`, catálogo de capas, los 5 pasos del bucle de entrenamiento, `eval()` vs `no_grad()`, logits + `CrossEntropyLoss`, `state_dict`, XAI con `autograd.grad`/hooks y BERT mini + **⚡ Resumen exprés**.

---

## 2. Guías de defensa por práctica (Prácticas 1 a 7)

- [[practica1/GUIA_DEFENSA|Práctica 1 — Exploración y preprocesamiento (Pokémon: Python puro, sklearn, Weka)]]
- [[practica2/GUIA_DEFENSA|Práctica 2 — Pipeline, validación cruzada y MLP (Pokémon, scikit-learn)]]
- [[practica3/GUIA_DEFENSA|Práctica 3 — DNN (Fashion-MNIST, Keras + PyTorch)]]
- [[practica4/GUIA_DEFENSA|Práctica 4 — CNN + Convolución manual (CIFAR-10 y SVHN, Keras + PyTorch)]]
- [[practica5/GUIA_DEFENSA|Práctica 5 — RNN / LSTM / GRU (Jena, IMDB, ICBHI, Keras + PyTorch)]]
- [[practica6/GUIA_DEFENSA|Práctica 6 — Seq2Seq y Transformers (Tatoeba y SNLI, PyTorch + HF)]]
- [[practica7/GUIA_DEFENSA|Práctica 7 — Explicabilidad XAI (CIFAR-10, ECG5000, PubMed 20k RCT, Adult)]]

---

## 3. Semáforo de ejecución en vivo en CPU (qué SÍ correr y qué NO)

> [!WARNING] Regla de supervivencia en vivo
> En una defensa en CPU local, **nunca** relances un entrenamiento de 40 minutos ni de 5 horas. Si el profesor te pide cambiar algo y probarlo, haz una prueba quirúrgica (1 lote o 1–2 épocas con un subconjunto) o recarga los pesos `.pt`/`.keras` ya guardados en `salidas/`.

| Práctica | 🟢 SÍ correr en vivo (< 10 s) | 🔴 NO correr completo en CPU | 🛠️ Truco si te pide modificar y probar |
|---|---|---|---|
| **P1** | Todo el notebook (~3–5 s): imputación, one-hot, Z-score, split | Nada (todo es rápido) | Edita y ejecuta directo |
| **P2** | Todo excepto `GridSearchCV` completo (~2–5 s por celda) | `GridSearchCV` de 120 redes (~1 min) | Recorta `param_grid` a 2 combinaciones (~3 s) |
| **P3** | EDA, preprocesamiento, recarga de `.keras`/`.pt`, evaluación | Las 6 redes completas (~5 min) | Para 1 cambio (ej. `ReLU→GELU`), baja `epochs=2` o `3` (~5–8 s) |
| **P4** | **Convolución/pooling manual (< 1 s)**, EDA, filtros/mapas, recarga `.keras`/`.pt` | Entrenamiento completo (~40 min en CPU) | Edita capa y prueba *forward pass* con `X[:8]` o `epochs=1` con `X[:1000]` (~4 s) |
| **P5** | Gráficas/CSVs guardados; en Colab con T4: bloques puntuales | Reentrenar los 18 modelos en CPU local | Muestra el cambio en código; si corre en Colab, recorta a 1 arquitectura + `epochs=2` |
| **P6** | Cargar `.pt` y **traducir frase nueva / predecir SNLI (< 2 s)**, BPE/WordPiece, máscaras, `LogisticRegression` solo-hipótesis | Entrenamiento completo (~5 h 15 min CPU) | Haz *forward pass* de 1 lote para demostrar shapes/máscaras o usa `PRACTICA6_PRUEBA=1` |
| **P7** | **Todo Adult (Árbol, RF, XGBoost, SHAP, contrafactual, equidad: ~3–8 s)**; Grad-CAM / IG / Oclusión / Rollout / LIME cargando los `.pt` de `salidas/` | Reentrenar CNN / BiLSTM / BERT desde cero (~56 min CPU) | **No borres los `.pt` de `salidas/`**: el notebook los carga automático y solo re-ejecuta la explicación nueva |

---

## 4. Checklist 15 minutos antes de las 14:00

- [ ] **Todos los notebooks (P1–P7) abiertos** en VS Code / Jupyter **con las salidas ya cargadas** (NO presiones "Run All" antes de entrar).
- [ ] **Todos los informes PDF (`informe_practica1.pdf` a `informe_practica7.pdf`) abiertos** en pestañas ordenadas del 1 al 7.
- [ ] **Respaldo de `salidas/` intacto** (`.pt`, `.keras`, `.csv`) para poder recargar modelos e inferir en `< 2 s`.
- [ ] Si decides llevar el formulario impreso como referencia propia, llénalo desde las fichas rápidas de cada `GUIA_DEFENSA.md`.
