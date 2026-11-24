---
titulo: Funciones de activación
aliases: [Activación, Sigmoide, Sigmoid, ReLU, Tanh, Softmax, Saturación, Logits]
tags: [deep-learning]
categoria: deep-learning
practicas: [practica1, practica2, practica3, practica4, practica5]
---

# Funciones de activación

## En una frase
La función $f$ que cada neurona aplica a su suma ponderada; le da a la red la capacidad de aprender relaciones **no lineales**.

## Sin activación no hay Deep Learning
Apilar capas lineales sigue siendo una función lineal (una recta). La no linealidad entre capas es lo que permite curvas.

## Las principales
| Función | Fórmula | Rango | Uso típico |
|---|---|---|---|
| **Sigmoide** | $\frac{1}{1+e^{-x}}$ | (0, 1) | Salida de [[clasificacion]] binaria (da una probabilidad) |
| **Tanh** | $\frac{e^x - e^{-x}}{e^x + e^{-x}}$ | (−1, 1) | Capas ocultas (antiguo), RNNs |
| **ReLU** | $\max(0, x)$ | [0, ∞) | Capas ocultas (por defecto hoy) |
| **Softmax** | $\frac{e^{x_k}}{\sum_j e^{x_j}}$ | (0, 1), suma 1 | Salida multiclase |

## Saturación (por qué importa el preprocesamiento)
Para entradas grandes (p. ej. x = 200), la sigmoide da ≈ 1 y su **derivada ≈ 0**. Si la derivada es casi cero, el
[[descenso-del-gradiente]] casi no mueve los pesos: la neurona “deja de aprender” (*vanishing gradient*). Por eso conviene que
las entradas estén en una escala pequeña → [[estandarizacion-z-score]].

## Softmax en la práctica (Práctica 3)
- Keras: `Dense(10, activation="softmax")`; `predict` devuelve 10 probabilidades que suman 1.
- PyTorch: la red devuelve **logits** (sin softmax) porque `nn.CrossEntropyLoss` aplica `LogSoftmax` por dentro. Poner
  además `nn.Softmax` en `forward` aplicaría la softmax **dos veces** y debilitaría los gradientes. Para obtener
  probabilidades al predecir: `torch.softmax(logits, dim=1)`.
- La clase predicha es `argmax` de las probabilidades (o de los logits: el orden es el mismo).

## Relacionado
[[red-neuronal]] · [[mlp]] · [[descenso-del-gradiente]] · [[estandarizacion-z-score]] · [[clasificacion]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — justificación de la estandarización y de codificar la etiqueta como 0/1.
- [[practica2/GUIA_DUMMIES|Práctica 2]] — `activation="relu"` en las capas ocultas.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — ReLU en capas ocultas y softmax en la salida de 10 clases (logits + `CrossEntropyLoss` en PyTorch).
- [[practica4/GUIA_DUMMIES|Práctica 4]] — ReLU tras cada convolución (también en la convolución manual) y softmax de salida.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — tanh en las celdas recurrentes, sigmoide en las compuertas y en la salida binaria, softmax en ICBHI.
