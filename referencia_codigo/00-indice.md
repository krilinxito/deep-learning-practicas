---
titulo: Índice de referencia rápida de código (Defensa P1–P7)
tags: [referencia, indice, defensa]
categoria: referencia
---

# Referencia rápida de código — Defensa Deep Learning (Prácticas 1 a 7)

> Guías transversales construidas **exclusivamente con las APIs, capas y líneas reales** de tus notebooks (`practica1` a `practica7`), pensadas para defender preguntas rápidas de código (*"¿qué hace esta línea?"*, *"¿por qué usas esto y no lo otro?"*, *"¿cómo se hace en el otro framework?"*).

## 1. Guías por herramienta (léelas en este orden)

1. [[referencia_codigo/pytorch|PyTorch + Hugging Face (P3–P7)]] — los 10 mandamientos, NCHW, `nn.Module`, catálogo de capas, los 5 pasos del bucle, `eval()` vs `no_grad()`, logits + `CrossEntropyLoss`, `state_dict`, hooks/autograd y BERT.
2. [[referencia_codigo/tensorflow_keras|TensorFlow / Keras + Tabla Keras ↔ PyTorch (P3–P5)]] — `Sequential` vs Funcional, NHWC, `.compile()`/`.fit()`/`EarlyStopping`, pérdidas vs activaciones, `get_weights()`, y **tabla oro de equivalencias Keras ↔ PyTorch**.
3. [[referencia_codigo/scikit_learn|Scikit-learn + XGBoost / SHAP / LIME (P1–P7)]] — regla sagrada `fit`/`transform`, splits sin fuga (`train_test_split`, `StratifiedGroupKFold`), `ColumnTransformer`/`Pipeline`, `CountVectorizer`/`TfidfVectorizer`, métricas (`macro` vs `weighted`, `roc_auc_score`) y XAI tabular.
4. [[referencia_codigo/python_numpy_sintaxis|Sintaxis intermedia de Python, NumPy y Pandas]] — slicing (`[:, -1, :]`, `[:, :-1]`), `axis`/`dim`, `reshape`/`transpose`, `deepcopy`, `with`, `super().__init__()`, Pandas.

## 2. Guías de defensa por práctica (Prácticas 1 a 7)

- [[practica1/GUIA_DEFENSA|Práctica 1 — Exploración y preprocesamiento (Pokémon: Python puro, sklearn, Weka)]]
- [[practica2/GUIA_DEFENSA|Práctica 2 — Pipeline, validación cruzada y MLP (Pokémon, scikit-learn)]]
- [[practica3/GUIA_DEFENSA|Práctica 3 — DNN (Fashion-MNIST, Keras + PyTorch)]]
- [[practica4/GUIA_DEFENSA|Práctica 4 — CNN + Convolución manual (CIFAR-10 y SVHN, Keras + PyTorch)]]
- [[practica5/GUIA_DEFENSA|Práctica 5 — RNN / LSTM / GRU (Jena, IMDB, ICBHI, Keras + PyTorch)]]
- [[practica6/GUIA_DEFENSA|Práctica 6 — Seq2Seq y Transformers (Tatoeba y SNLI, PyTorch + HF)]]
- [[practica7/GUIA_DEFENSA|Práctica 7 — Explicabilidad XAI (CIFAR-10, ECG5000, PubMed 20k RCT, Adult)]]

## 3. Semáforo de ejecución en vivo en CPU (qué SÍ correr y qué NO)

| Práctica | 🟢 SÍ correr en vivo (< 10 s) | 🔴 NO correr completo en CPU | 🛠️ Truco si te pide modificar y probar |
|---|---|---|---|
| **P1** | Todo el notebook (~3–5 s): imputación, one-hot, Z-score, split | Nada (todo es rápido) | Edita y ejecuta directo |
| **P2** | Todo excepto `GridSearchCV` completo (~2–5 s por celda) | `GridSearchCV` de 120 redes (~1 min) | Recorta `param_grid` a 2 combinaciones (~3 s) |
| **P3** | EDA, preprocesamiento, recarga de `.keras`/`.pt`, evaluación | Las 6 redes completas (~5 min) | Para 1 cambio (ej. `ReLU→GELU`), baja `epochs=2` o `3` (~5–8 s) |
| **P4** | **Convolución/pooling manual (< 1 s)**, EDA, filtros/mapas, recarga `.keras`/`.pt` | Entrenamiento completo (~40 min en CPU) | Edita capa y prueba *forward pass* con `X[:8]` o `epochs=1` con `X[:1000]` (~4 s) |
| **P5** | Gráficas/CSVs guardados; en Colab con T4: bloques puntuales | Reentrenar los 18 modelos en CPU local | Muestra el cambio en código; si corre en Colab, recorta a 1 arquitectura + `epochs=2` |
| **P6** | Cargar `.pt` y **traducir frase nueva / predecir SNLI (< 2 s)**, BPE/WordPiece, máscaras, `LogisticRegression` solo-hipótesis | Entrenamiento completo (~5 h 15 min CPU) | Haz *forward pass* de 1 lote para demostrar shapes/máscaras o usa `PRACTICA6_PRUEBA=1` |
| **P7** | **Todo Adult (Árbol, RF, XGBoost, SHAP, contrafactual, equidad: ~3–8 s)**; Grad-CAM / IG / Oclusión / Rollout / LIME cargando los `.pt` de `salidas/` | Reentrenar CNN / BiLSTM / BERT desde cero (~56 min CPU) | **No borres los `.pt` de `salidas/`**: el notebook los carga automático y solo re-ejecuta la explicación nueva |

## 4. Checklist 15 minutos antes de las 14:00

- [ ] **Todos los notebooks (P1–P7) abiertos** en VS Code / Jupyter **con las salidas ya cargadas** (NO presiones "Run All" antes de entrar).
- [ ] **Todos los informes PDF (`informe_practica1.pdf` a `informe_practica7.pdf`) abiertos** en pestañas ordenadas del 1 al 7.
- [ ] **Respaldo de `salidas/` intacto** (`.pt`, `.keras`, `.csv`) para poder recargar modelos e inferir en `< 2 s`.
- [ ] Si decides llevar el formulario impreso como referencia propia, llénalo desde las fichas rápidas de cada `GUIA_DEFENSA.md`.
