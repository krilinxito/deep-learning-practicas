---
titulo: Normalización Min-Max
aliases: [Min-Max, MinMaxScaler, Normalize, Normalización, Reescalado, / 255]
tags: [preprocesamiento, escalado]
categoria: preprocesamiento
practicas: [practica1, practica3, practica4]
---

# Normalización Min-Max

## En una frase
Reescala una columna para que sus valores queden entre **0 y 1**.

## Cómo funciona
$$x' = \frac{x - x_{min}}{x_{max} - x_{min}}$$
El mínimo pasa a 0, el máximo a 1, el resto queda en proporción.

## Cuándo usarla
- Cuando el rango tiene límites naturales y no hay [[outliers]]: **píxeles de una imagen** (0–255 → 0–1) es el caso clásico
  en [[cnn|CNNs]].
- Cuando el algoritmo exige valores no negativos.

## Por qué no se eligió en la Práctica 1
HP va de 1 a 255, pero casi todos los Pokémon están entre 50 y 80. Con Min-Max, el 50 % central quedaría apretado entre
0.19 y 0.31 por culpa de un solo Blissey. La [[estandarizacion-z-score]] maneja mejor esos outliers.

## Ejemplo: imágenes (Práctica 3)
Los píxeles de Fashion-MNIST van de 0 a 255, un rango **fijo y conocido** y sin outliers: el caso ideal. Se usa el mínimo y
máximo teóricos, así que basta con `X / 255.0`. Como no se calcula nada a partir de los datos, no hay riesgo de
[[fuga-de-informacion]] aunque se aplique antes de dividir. Ver [[imagenes-como-datos]].

## Relacionado
[[estandarizacion-z-score]] · [[outliers]] · [[cnn]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — como alternativa descartada.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — píxeles 0–255 → 0–1 dividiendo entre 255 antes de la DNN.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — píxeles RGB / 255 → 0–1, sin aplanar.
