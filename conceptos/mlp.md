---
titulo: Perceptrón Multicapa (MLP)
aliases: [MLP, Multilayer Perceptron, Red densa, Fully connected, Feedforward, DNN, Deep Neural Network, Red neuronal profunda, Dense, nn.Linear]
tags: [deep-learning, arquitecturas]
categoria: deep-learning
practicas: [practica1, practica2, practica3, practica4, practica7]
---

# Perceptrón Multicapa (MLP)

## En una frase
La [[red-neuronal]] más básica: capas de neuronas donde **cada neurona se conecta con todas** las de la capa siguiente.

## Estructura
```
Capa de entrada  →  Capas ocultas  →  Capa de salida
(1 neurona por      (ej. 32 y 16      (1 neurona sigmoide
 columna de X)       neuronas, ReLU)    para clasificación binaria)
```
- **Entrada:** tantas neuronas como columnas tenga X. En la Práctica 1: 49 (50 columnas − la etiqueta).
- **Ocultas:** aprenden combinaciones de las entradas. Usan [[funciones-de-activacion|ReLU]] normalmente.
- **Salida:** depende del problema — 1 sigmoide ([[clasificacion]] binaria), *k* softmax (multiclase), 1 lineal
  ([[regresion]]).

## Por qué “multicapa” importa
Un solo perceptrón solo puede separar clases con una **línea recta** (no resuelve ni el XOR). Al apilar capas con activaciones
no lineales, el MLP puede aprender fronteras curvas y complejas (teorema de aproximación universal).

## Número de parámetros
Entre dos capas con $a$ y $b$ neuronas hay $a \cdot b$ pesos + $b$ sesgos. Ej.: 49 → 32 = 49·32 + 32 = 1 600 parámetros.
Con 800 filas, una red muy grande [[sobreajuste|sobreajusta]] fácilmente.

## Ejemplo (adelanto de lo que haremos)
```python
# Keras
modelo = Sequential([
    Dense(32, activation="relu", input_shape=(49,)),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid"),
])
```

## MLP profundo = DNN
Cuando un MLP tiene **dos o más capas ocultas** se le suele llamar **red neuronal profunda (DNN)**. En la Práctica 3:
`784 → Dense 256 (ReLU) → Dropout → Dense 128 (ReLU) → Dropout → Dense 10 (softmax)`:
784·256+256 + 256·128+128 + 128·10+10 = **235 146 parámetros**. Con 50 000 imágenes el sobreajuste fue leve (2 puntos de
brecha con [[dropout]]). Su límite: al aplanar la imagen pierde la información de vecindad entre píxeles y se estanca
cerca del 90 % → [[cnn]].

## Relacionado
[[red-neuronal]] · [[funciones-de-activacion]] · [[descenso-del-gradiente]] · [[estandarizacion-z-score]] · [[sobreajuste]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — modelo para el que se preparan los datos.
- [[practica2/GUIA_DUMMIES|Práctica 2]] — `MLPClassifier(hidden_layer_sizes=(50, 25))` entrenado y optimizado.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — DNN 784 → 256 → 128 → 10 (235 146 parámetros) en Keras y PyTorch.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — la DNN densa sobre CIFAR-10 aplanado se queda en 41.5 % (subajuste) frente a 74 % de la CNN.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — línea base 3 072 → 512 → 256 → 10 sobre CIFAR-10 aplanado, comparada con la CNN explicable.
