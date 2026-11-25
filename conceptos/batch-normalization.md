---
titulo: Batch Normalization
aliases: [Batch Normalization, BatchNorm, BatchNorm2d, Normalización por lotes, Global average pooling, GAP]
tags: [deep-learning, capas]
categoria: deep-learning
practicas: [practica7]
---

# Batch Normalization

## En una frase
Una capa que, en cada lote, normaliza la salida de la capa anterior a media 0 y desviación 1 (por canal) y luego la
reescala con dos parámetros aprendidos.

## Intuición
Mientras la red aprende, la escala de lo que sale de cada capa cambia todo el tiempo, y la capa siguiente tiene que
“perseguir” ese cambio. BatchNorm le entrega siempre números en una escala estable. Resultado: se puede usar una tasa
de aprendizaje más alta, entrena más rápido y depende menos de la inicialización. Es la misma idea que
[[estandarizacion-z-score|estandarizar]] la entrada, pero en el medio de la red.

## Cómo funciona
Para cada canal, con la media $\mu_B$ y varianza $\sigma_B^2$ del lote:

$$\hat x = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma \hat x + \beta$$

- En **entrenamiento** usa las estadísticas del lote y va guardando un promedio móvil.
- En **evaluación** (`modelo.eval()`) usa ese promedio móvil: la salida ya no depende del resto del lote.
- Se pone típicamente entre la convolución y la activación: Conv → BN → ReLU.

**Global average pooling (GAP):** promediar cada mapa de características en todo el espacio (8×8 → 1 número). Reemplaza
el aplanado + capa densa grande, tiene 0 parámetros y deja la red lista para [[grad-cam|CAM / Grad-CAM]].

## Ejemplo
Práctica 7: CNN de 3 bloques (Conv → BatchNorm → ReLU, dos veces por bloque) con *global average pooling*: 289 k
parámetros, 85.5 % en CIFAR-10 en 23 épocas de ~9 s en GPU. El MLP, con 1.7 M parámetros, se queda en 53.4 %.

## Errores comunes
- Olvidar `modelo.eval()` al predecir: las predicciones cambian según qué otras fotos haya en el lote.
- Lotes muy chicos (2–4): la media del lote es ruidosa; en esos casos se usa LayerNorm ([[layer-norm-y-residuales]]).

## Relacionado
[[cnn]] · [[estandarizacion-z-score]] · [[layer-norm-y-residuales]] · [[grad-cam]] · [[mapa-de-caracteristicas]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — CNN de 3 bloques con BatchNorm y GAP en CIFAR-10.
