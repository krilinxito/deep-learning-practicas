---
titulo: Descenso del gradiente
aliases: [Gradient descent, Gradiente, Tasa de aprendizaje, Learning rate, SGD, Optimización, Retropropagación, Backpropagation, backward]
tags: [deep-learning, optimizacion]
categoria: deep-learning
practicas: [practica1, practica2, practica3, practica4, practica5]
---

# Descenso del gradiente

## En una frase
El algoritmo con el que una [[red-neuronal]] aprende: ajusta los pesos poco a poco **en la dirección en que el error baja más
rápido**.

## Intuición
Estás en una montaña con niebla y quieres bajar al valle. No ves el valle, pero sí sientes la inclinación bajo tus pies. Das
un paso hacia donde más baja, vuelves a sentir, otro paso… El **gradiente** es esa inclinación; el **tamaño del paso** es la
*tasa de aprendizaje*.

## Cómo funciona
$$w_{nuevo} = w_{actual} - \eta \cdot \frac{\partial \text{Error}}{\partial w}$$
- $\frac{\partial \text{Error}}{\partial w}$: el gradiente (cuánto cambia el error si muevo un poco ese peso).
- $\eta$ (eta): tasa de aprendizaje. Muy grande → saltas el valle; muy pequeña → tardas siglos.
- Variantes: **SGD** (por mini-lotes), **Adam** (ajusta el paso por peso automáticamente; el más usado).

## Por qué las escalas importan
Si una entrada va de 0 a 255 y otra de 0 a 1, el valle del error queda **alargado** como una zanja: el gradiente apunta
casi siempre hacia las paredes y el algoritmo avanza en **zigzag**. Con entradas [[estandarizacion-z-score|estandarizadas]],
el valle es más redondo y se baja casi en línea recta → **converge más rápido y estable**.

## Por mini-lotes y retropropagación (Práctica 3)
En la práctica no se calcula el gradiente con todos los datos, sino con **lotes** (128 imágenes) → [[epocas-y-lotes]]. En
[[pytorch|PyTorch]] cada paso se ve explícito:
1. `optimizador.zero_grad()` — borrar gradientes anteriores.
2. `salidas = modelo(x)` y `perdida = funcion_perdida(salidas, y)` — propagación hacia adelante.
3. `perdida.backward()` — **retropropagación**: la regla de la cadena calcula $\partial L / \partial w$ para cada peso.
4. `optimizador.step()` — aplicar la fórmula de actualización (aquí con [[optimizador-adam|Adam]]).

## Relacionado
[[red-neuronal]] · [[mlp]] · [[funciones-de-activacion]] · [[estandarizacion-z-score]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — justificación de la estandarización.
- [[practica2/GUIA_DUMMIES|Práctica 2]] — con `solver="adam"`; curva de pérdida con y sin escalado.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — bucle explícito de PyTorch: `zero_grad` → `backward` (retropropagación) → `step`.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — los kernels de la CNN se aprenden con retropropagación.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — retropropagación a través del tiempo y recorte del gradiente.
