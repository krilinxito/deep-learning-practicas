---
titulo: Weka
aliases: [Weka Explorer, ARFF, Filtros de Weka]
tags: [herramientas]
categoria: herramientas
practicas: [practica1]
---

# Weka

## En una frase
Programa gratuito (Java, Universidad de Waikato) para hacer Machine Learning **con interfaz gráfica**, sin programar.

## Formato ARFF
Su formato nativo. Un encabezado declara cada atributo y su tipo, luego vienen los datos:
```
@relation pokemon
@attribute Name string
@attribute Type1 {Bug,Dark,Fire,...}   % nominal: lista de valores posibles
@attribute HP numeric
@attribute Legendary {FALSE,TRUE}
@data
'Bulbasaur',Grass,45,FALSE
'Charmander',Fire,39,FALSE
```
- Faltantes se escriben con **`?`**.
- Textos con espacios o comillas van entre comillas simples, escapando `'` como `\'`.
- `%` inicia un comentario.

## Filtros más usados (pestaña *Preprocess*)
Ruta base: `weka.filters.unsupervised.attribute.*`

| Filtro | Qué hace | Concepto |
|---|---|---|
| `Remove` | Elimina atributos por índice | Quitar identificadores |
| `ReplaceMissingValues` | Rellena con media (numéricos) / moda (nominales) | [[valores-faltantes]] |
| `ReplaceMissingWithUserConstant` | Rellena con un valor que tú eliges | [[valores-faltantes]] |
| `NumericToNominal` | Convierte un número a categoría | [[tipos-de-variables]] |
| `NominalToBinary` | One-Hot | [[one-hot-encoding]] |
| `Standardize` | Z-score (usa desviación **muestral**, n−1) | [[estandarizacion-z-score]] |
| `Normalize` | Min-Max a [0, 1] | [[normalizacion-min-max]] |

**Nota:** `unsupervised` = el filtro no mira la etiqueta; `supervised` = sí la usa (p. ej. para balancear clases).

## Flujo
*Open file* → *Filter → Choose* → clic en el nombre del filtro para configurarlo → **Apply** → repetir → **Save**.

## Relacionado
[[one-hot-encoding]] · [[estandarizacion-z-score]] · [[valores-faltantes]] · [[tipos-de-variables]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
