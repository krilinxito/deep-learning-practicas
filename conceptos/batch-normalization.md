---
titulo: Batch Normalization (Normalización por lotes)
aliases: [Batch Normalization, BatchNorm, BatchNorm2d, BatchNorm1d, Normalización por lotes, train vs eval]
tags: [deep-learning, arquitecturas, regularizacion]
categoria: deep-learning
practicas: [practica7]
---

# Batch Normalization (Normalización por lotes)

## En una frase
Capa que **estandariza las activaciones intermedias** de cada canal/característica usando la media y varianza del lote actual, acelerando y estabilizando el entrenamiento de redes profundas (especialmente [[cnn|CNN]]).

## Intuición
Si cada capa de una red cambia los pesos en cada paso, la distribución de números que recibe la capa siguiente se desplaza constantemente (como intentar caminar sobre un suelo que se mueve). BatchNorm “re-centra” la salida de cada capa a media 0 y desviación 1 antes de pasar a la siguiente, y luego deja que la red aprenda la escala y el desplazamiento ideales.

## Cómo funciona
Para un lote de activaciones $x$ (en `BatchNorm2d`, por cada canal $c$ promediando sobre el lote $N$ y los ejes espaciales $H, W$):

$$\hat{x} = \frac{x - \mu_{\mathcal{B}}}{\sqrt{\sigma^2_{\mathcal{B}} + \varepsilon}}, \qquad y = \gamma\,\hat{x} + \beta$$

- $\mu_{\mathcal{B}}$ y $\sigma^2_{\mathcal{B}}$: media y varianza del lote actual.
- $\gamma$ y $\beta$: parámetros **aprendibles** (escala y desplazamiento) para no quitarle capacidad expresiva a la red.
- $\varepsilon$ (p. ej. `1e-5`): constante pequeña para evitar divisiones por cero.

### Diferencia clave entre `train()` y `eval()`
BatchNorm se comporta **distinto** según el modo del modelo en [[pytorch]]:
- **En entrenamiento (`model.train()`):** normaliza con la media y varianza del **lote actual** y actualiza un promedio móvil exponencial (`running_mean`, `running_var`). El ruido de cada lote aporta además un ligero efecto regularizador.
- **En evaluación (`model.eval()`):** usa los `running_mean` y `running_var` **fijos** acumulados durante el entrenamiento. Así la predicción para una sola foto es determinista y no depende de qué otras fotos vayan en el mismo lote (ni falla con lote de tamaño 1).

### Comparación con Layer Normalization (`[[layer-norm-y-residuales]]`)
| Aspecto | BatchNorm | LayerNorm |
|---|---|---|
| **Sobre qué ejes normaliza** | Sobre el **lote** (y $H, W$ en 2D), por cada canal | Sobre las **características** de **un solo ejemplo/token** |
| **Depende del tamaño de lote** | Sí (sufre con lotes muy chicos) | No (funciona igual con lote = 1) |
| **Comportamiento `train()` vs `eval()`** | Distinto (usa estadísticas móviles en `eval()`) | Idéntico en entrenamiento y evaluación |
| **Dónde brilla** | Visión por computadora ([[cnn]]) | Secuencias y [[transformer|Transformers]] (texto con padding) |

## Ejemplo
Práctica 7 (CIFAR-10, Parte A): la CNN de 3 bloques usa `nn.Conv2d(...) → nn.BatchNorm2d(salida) → nn.ReLU()` dos veces por bloque (32, 64 y 128 canales) seguido de *global average pooling*. Antes de evaluar en prueba o calcular [[grad-cam]] y la prueba de borrado, el modelo se coloca obligatoriamente en `modelo.eval()` para fijar las estadísticas de BatchNorm y [[dropout]].

## Errores comunes
- **Olvidar `model.eval()`** al validar, predecir o calcular explicaciones ([[grad-cam]]): con lotes pequeños o de tamaño 1 en modo `train()`, las predicciones se vuelven inestables o erráticas.
- Usar BatchNorm en secuencias de largo variable con [[padding-de-secuencias|relleno]] o con lotes muy pequeños: en esos casos conviene [[layer-norm-y-residuales|LayerNorm]].
- Poner `bias=True` en una `Conv2d` justo antes de `BatchNorm2d`: el sesgo de la convolución se cancela al restar $\mu_{\mathcal{B}}$ (aunque no rompe el modelo, es redundante; lo absorbe $\beta$).

## Relacionado
[[layer-norm-y-residuales]] · [[estandarizacion-z-score]] · [[cnn]] · [[dropout]] · [[gradiente-desvaneciente]] · [[pytorch]] · [[grad-cam]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — bloques `Conv2d + BatchNorm2d + ReLU` de la CNN en CIFAR-10.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — definición de la CNN y cambio `train()` / `eval()` en la Parte A.
