---
titulo: TensorFlow y Keras
aliases: [TensorFlow, Keras, tf.keras, Sequential, compile, fit, model.summary]
tags: [herramientas, deep-learning]
categoria: herramientas
practicas: [practica3, practica4, practica5, practica6]
---

# TensorFlow y Keras

## En una frase
**TensorFlow** es la librería de Google para Deep Learning; **Keras** es su interfaz de alto nivel, que permite armar,
entrenar y evaluar una red en pocas líneas.

## Intuición
Keras es como armar un mueble con piezas prefabricadas: eliges las capas, las apilas, y `fit` hace todo el entrenamiento
por ti (lotes, épocas, gradientes, métricas, validación). Cómodo y rápido, a cambio de ver menos lo que pasa por dentro.

## Cómo funciona
El flujo siempre tiene **tres pasos**:

```python
# 1. Definir (enfoque Sequential: una capa detrás de otra)
modelo = keras.Sequential([
    keras.Input(shape=(784,)),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax"),
])

# 2. Compilar: optimizador + pérdida + métricas
modelo.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# 3. Entrenar
historial = modelo.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=128)
```

| Método | Qué hace |
|---|---|
| `summary()` | Tabla de capas, forma de salida y número de parámetros |
| `fit(...)` | Entrena; devuelve un `History` con `history.history["loss"]`, `["val_loss"]`, `["accuracy"]`, `["val_accuracy"]` |
| `evaluate(X, y)` | Pérdida y métricas sobre un conjunto, con [[dropout]] apagado |
| `predict(X)` | Probabilidades (salida de la [[funciones-de-activacion|softmax]]) |
| `save("x.keras")` | Guarda arquitectura + pesos en un archivo |
| `count_params()` | Total de parámetros |

- `Sequential` sirve cuando la red es una **cadena lineal** de capas. Para redes con ramas o varias entradas existe la API
  funcional (`keras.Model(entradas, salidas)`).
- `keras.utils.set_random_seed(42)` fija las semillas de Python, NumPy y TensorFlow → resultados reproducibles.
- `keras.utils.to_categorical(y, 10)` convierte etiquetas 0–9 a [[one-hot-encoding|one-hot]], que es lo que espera
  `categorical_crossentropy`. Con etiquetas enteras se usa `sparse_categorical_crossentropy`.

## Errores comunes
- Usar `categorical_crossentropy` con etiquetas enteras (o `sparse_...` con one-hot): error de forma o pérdida absurda.
- Leer el `accuracy` de entrenamiento que imprime `fit` como si fuera el real: se calcula **con Dropout encendido** y
  promediado durante la época; el valor real se obtiene con `evaluate`.
- Olvidar la capa `Input` o el `input_shape`: Keras no sabe cuántos parámetros crear hasta ver datos.

## Relacionado
[[pytorch]] · [[mlp]] · [[dropout]] · [[epocas-y-lotes]] · [[curvas-de-aprendizaje]] · [[funcion-de-perdida]] ·
[[optimizador-adam]]

## Aparece en
- [[practica3/GUIA_DUMMIES|Práctica 3]] — DNN con `Sequential` sobre Fashion-MNIST.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — `Conv2D`, `MaxPooling2D`, `Flatten` en `Sequential`; `tf.nn.conv2d` y `tf.nn.max_pool` para verificar la convolución manual.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — `SimpleRNN`, `LSTM`, `GRU`, `Embedding`; `class_weight`, `clipnorm` y `EarlyStopping`; ejecutado en GPU (Colab).
- [[practica6/GUIA_DUMMIES|Práctica 6]] — no se usó (por tiempo en CPU); la comparación de frameworks se apoya en la Práctica 5.
