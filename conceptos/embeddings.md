---
titulo: Embeddings
aliases: [Embedding, Word embedding, layers.Embedding, nn.Embedding, Vector de palabra, GloVe, Word2Vec]
tags: [deep-learning, texto]
categoria: deep-learning
practicas: [practica5, practica6]
---

# Embeddings

## En una frase
Una tabla aprendida que convierte cada número de token en un **vector denso** de pocas dimensiones (p. ej. 64), donde
palabras parecidas terminan con vectores parecidos.

## Intuición
El [[one-hot-encoding|one-hot]] de una palabra con 20 000 palabras posibles es un vector de 20 000 ceros con un solo 1:
enorme y sin noción de parecido (*good* y *great* están igual de lejos que *good* y *awful*). El embedding le da a cada
palabra 64 “coordenadas” que la red ajusta durante el entrenamiento; las que sirven para lo mismo quedan cerca.

## Cómo funciona
- Es una matriz `(tamaño_vocabulario, dimensión)`. Entrada `(lote, pasos)` de enteros → salida `(lote, pasos, dimensión)`.
- Equivale a multiplicar el one-hot por una matriz de pesos, pero sin construir el one-hot (solo se busca la fila).
- Se entrena junto con el resto de la red, o se carga **preentrenado** (GloVe, Word2Vec, fastText) → [[transfer-learning]].

| Keras | PyTorch |
|---|---|
| `layers.Embedding(20000, 64)` | `nn.Embedding(20000, 64)` |

## Ejemplo
Práctica 5 (IMDB): `Embedding(20 000, 64)` = **1 280 000 parámetros**, el 97 % del modelo. Con 20 000 reseñas de
entrenamiento la red sobreajustó desde la época 2–3 (entrenamiento 0.96–0.98, validación ≈ 0.86): demasiados parámetros
para tan pocos datos. Embeddings preentrenados reducirían ese problema.

## Errores comunes
- Pasarle floats en vez de enteros (`long`).
- Índices ≥ tamaño del vocabulario → error “index out of range”.
- Olvidar que el relleno (0) también tiene un vector que se entrena si no se usa máscara o `padding_idx`.

## Relacionado
[[tokenizacion]] · [[padding-de-secuencias]] · [[one-hot-encoding]] · [[red-neuronal-recurrente]] · [[sobreajuste]] ·
[[transfer-learning]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — embedding de 64 dimensiones entrenado desde cero en IMDB.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — embeddings de 256 + posición (+ segmento); en PyTorch hubo que iniciarlos con desviación $d^{-1/2}$ → [[codificacion-posicional]].
