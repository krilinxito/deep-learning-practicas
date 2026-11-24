---
titulo: Media (promedio)
aliases: [Promedio, Media aritmética, Mean, μ]
tags: [estadistica, tendencia-central]
categoria: estadistica
practicas: [practica1]
---

# Media (promedio)

## En una frase
La suma de todos los valores dividida entre cuántos son: el “centro de gravedad” de los datos.

## Intuición
Si todos los Pokémon repartieran sus puntos de HP en partes iguales, cada uno tendría la media.

## Cómo funciona
$$\mu = \frac{1}{n}\sum_{i=1}^{n} x_i$$

En código nativo: recorrer la columna, ir sumando y al final dividir entre `n`.

## Ejemplo
Media de HP en la Práctica 1 ≈ **69.26**. Media de Attack en legendarios = 116.7 vs 75.7 en no legendarios.

## Cuidado
- Es **sensible a [[outliers]]**: un Blissey con 255 de HP jala la media hacia arriba. La [[mediana-y-cuartiles|mediana]]
  es más robusta.
- Si la media y la mediana son muy distintas, la distribución es **asimétrica** (ver [[asimetria]]).

## Relacionado
[[desviacion-estandar]] · [[mediana-y-cuartiles]] · [[estandarizacion-z-score]] · [[asimetria]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — se calcula a mano para estandarizar.
