---
titulo: Tipos de variables
aliases: [Variable nominal, Variable ordinal, Variable numérica, Variable categórica, Variable continua, Variable discreta]
tags: [estadistica, preprocesamiento]
categoria: preprocesamiento
practicas: [practica1, practica2, practica4, practica5]
---

# Tipos de variables

## En una frase
Antes de transformar una columna hay que saber **qué tipo de información** guarda, porque cada tipo se preprocesa distinto.

## Clasificación

| Tipo | ¿Tiene orden? | ¿Se puede sumar/promediar? | Ejemplo | Preprocesamiento típico |
|---|---|---|---|---|
| **Categórica nominal** | No | No | Tipo de Pokémon (Fire, Water) | [[one-hot-encoding]] |
| **Categórica ordinal** | Sí | No (las distancias no son iguales) | Talla S < M < L | Codificar 0, 1, 2 respetando el orden |
| **Binaria** | — | — | Legendario sí/no | 0 / 1 |
| **Numérica discreta** | Sí | Sí | HP (enteros) | [[estandarizacion-z-score]] |
| **Numérica continua** | Sí | Sí | Estatura en cm | [[estandarizacion-z-score]] |
| **Identificador** | — | — | Num, Name | Eliminar |

## La trampa: números que no son números
Que una columna tenga dígitos no la hace numérica. Pregunta: **¿tiene sentido promediarla?**
- `Generation` = 1…6: ¿“Gen 6 es el doble que Gen 3”? No → es **categórica**.
- Código postal, número de teléfono, `Num` de la Pokédex → identificadores/categorías, no cantidades.

## Relacionado
[[one-hot-encoding]] · [[estandarizacion-z-score]] · [[caracteristicas-y-etiqueta]] · [[regresion]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — numéricas y categóricas separadas en el `ColumnTransformer`.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — píxeles numéricos 0–255 y etiqueta categórica de 10 clases.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — variables cíclicas (hora, día del año, dirección del viento) codificadas con seno/coseno.
