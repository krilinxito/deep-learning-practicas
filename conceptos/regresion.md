---
titulo: Regresión
aliases: [Regression]
tags: [fundamentos, machine-learning]
categoria: fundamentos
practicas: [practica1, practica5]
---

# Regresión

## En una frase
Tarea de [[aprendizaje-supervisado]] donde la etiqueta es un **número continuo**.

## Intuición
El modelo responde “¿cuánto?”: precio de una casa, temperatura de mañana, puntos de ataque de un Pokémon.

## Cómo funciona
La red termina en 1 neurona **sin** función de activación (salida lineal) para poder dar cualquier número. El error se mide,
por ejemplo, con el error cuadrático medio: $\text{MSE} = \frac{1}{n}\sum (y - \hat y)^2$.

## Ejemplo
En la Práctica 1 se podría predecir `Attack` a partir de las demás columnas. Se descartó porque no responde una pregunta
interesante del dominio.

## Errores comunes
- Confundir un número que en realidad es una categoría (como `Generation`) con un valor continuo. Ver [[tipos-de-variables]].

## Relacionado
[[clasificacion]] · [[aprendizaje-supervisado]] · [[tipos-de-variables]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — como alternativa descartada.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — predicción de la temperatura a 6 h (Jena); RMSE 1.61 °C frente a 3.99 de la persistencia.
