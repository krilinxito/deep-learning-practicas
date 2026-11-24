---
titulo: Aprendizaje no supervisado
aliases: [Unsupervised learning, No supervisado, Clustering]
tags: [fundamentos, machine-learning]
categoria: fundamentos
practicas: [practica1]
---

# Aprendizaje no supervisado

## En una frase
El modelo busca **estructura oculta** en datos que **no tienen etiqueta**.

## Intuición
Te dan una caja de fotos sin nombres y te piden ordenarlas. Nadie te dice qué grupos existen: tú descubres que hay “fotos de
playa”, “fotos de fiestas”, etc., agrupando las que se parecen.

## Cómo funciona (tareas típicas)
- **Clustering (agrupamiento):** formar grupos de filas parecidas. Ej.: K-Means.
- **Reducción de dimensionalidad:** resumir muchas columnas en pocas sin perder mucha información. Ej.: PCA, autoencoders
  (una [[red-neuronal]] que aprende a comprimir y reconstruir).
- **Detección de anomalías:** encontrar filas raras (ver [[outliers]]).

## Ejemplo
En la Práctica 1 podríamos ignorar la columna `Legendary` y agrupar Pokémon por sus estadísticas: probablemente saldrían
grupos como “tanques” (mucha defensa), “barredores” (mucha velocidad y ataque), etc. No se eligió porque ya existía una
etiqueta útil.

## Errores comunes
- Usar no supervisado cuando sí hay una etiqueta clara: desperdicias información.
- Agrupar sin [[estandarizacion-z-score|estandarizar]]: las columnas con números grandes dominan la distancia.

## Relacionado
[[aprendizaje-supervisado]] · [[outliers]] · [[estandarizacion-z-score]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — como alternativa descartada.
