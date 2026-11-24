---
titulo: Función de pérdida y curva de pérdida
aliases: [Loss, Pérdida, Log-loss, Entropía cruzada, Cross-entropy, loss_curve_, Época, categorical_crossentropy, CrossEntropyLoss, Entropía cruzada categórica]
tags: [deep-learning, entrenamiento]
categoria: deep-learning
practicas: [practica2, practica3, practica4, practica5, practica6]
---

# Función de pérdida y curva de pérdida

## En una frase
Un número que mide **qué tan equivocadas** están las predicciones de la red; entrenar es hacerlo lo más pequeño posible.

## Intuición
Es la “nota de error” que el [[descenso-del-gradiente]] intenta bajar. La **curva de pérdida** es la gráfica de esa nota
época tras época: debería bajar.

## Cómo funciona
Para clasificación binaria, `MLPClassifier` usa la **log-loss** (entropía cruzada binaria):
$$L = -\frac{1}{n}\sum \big[y\log(p) + (1-y)\log(1-p)\big]$$
donde $p$ es la probabilidad que da la red. Castiga mucho estar **seguro y equivocado**.

- **Época:** una pasada completa por todos los datos de entrenamiento.
- `modelo.loss_curve_`: lista con la pérdida de cada época.
- `MLPClassifier` para antes de `max_iter` si la pérdida no mejora más de `tol` durante `n_iter_no_change` (10) épocas.

## Cómo leer la curva
- Baja suave y sigue bajando → aprende bien.
- Ruidosa o se estanca alta → problema de escala de entradas o tasa de aprendizaje.
- Pérdida de entrenamiento casi 0 → probablemente memorizó ([[sobreajuste]]); hay que compararla con validación.

## Ejemplo
Práctica 2: con [[estandarizacion-z-score|StandardScaler]] la pérdida baja de 0.7 a ~0.003 en 157 épocas. Sin escalar,
empieza en ~1.8, oscila y se estanca en ~0.1, deteniéndose en la época 132.

## Multiclase: entropía cruzada categórica
Con $K$ clases y salida softmax $p_1, …, p_K$:
$$L = -\log(p_{\text{clase correcta}})$$
(promediada en el lote). Si la red da 0.9 a la clase correcta, la pérdida es 0.105; si da 0.01, es 4.6.

| Librería | Nombre | Formato de la etiqueta |
|---|---|---|
| Keras | `categorical_crossentropy` | one-hot |
| Keras | `sparse_categorical_crossentropy` | entero |
| PyTorch | `nn.CrossEntropyLoss` | entero `long`; recibe **logits** (aplica softmax dentro) |

Práctica 3: la pérdida de validación bajó de 0.41 a ≈ 0.29–0.30. Sin Dropout llegó a subir a 0.35–0.40 aunque la exactitud
casi no cambiaba: la red se volvía demasiado segura en sus errores. Ver [[curvas-de-aprendizaje]].

## Relacionado
[[descenso-del-gradiente]] · [[optimizador-adam]] · [[regularizacion-l2]] · [[funciones-de-activacion]] · [[sobreajuste]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — curva de pérdida con y sin escalado.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — entropía cruzada categórica (Keras) y `nn.CrossEntropyLoss` (PyTorch) con 10 clases.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — entropía cruzada (`categorical_crossentropy` / `nn.CrossEntropyLoss`).
- [[practica5/GUIA_DUMMIES|Práctica 5]] — MSE (regresión), entropía cruzada binaria (IMDB) y categórica con pesos de clase (ICBHI).
- [[practica6/GUIA_DUMMIES|Práctica 6]] — entropía cruzada **enmascarada** (`ignore_index=0`) por pieza en traducción.
