---
titulo: Mediana, cuartiles e IQR
aliases: [Mediana, Cuartiles, Percentiles, IQR, Rango intercuartílico, Q1, Q3]
tags: [estadistica, tendencia-central, dispersion]
categoria: estadistica
practicas: [practica1, practica2]
---

# Mediana, cuartiles e IQR

## En una frase
Si ordenas los datos de menor a mayor, los **cuartiles** los cortan en 4 partes iguales; la **mediana** es el corte del medio.

## Intuición
Formas a 100 Pokémon por estatura. El que queda en la posición 25 es Q1, el de la 50 es la mediana (Q2), el de la 75 es Q3.

## Cómo funciona
- **Q1 (percentil 25):** 25 % de los datos está por debajo.
- **Q2 = mediana (percentil 50):** la mitad está por debajo.
- **Q3 (percentil 75):** 75 % está por debajo.
- **IQR = Q3 − Q1:** el ancho del 50 % central de los datos. Es una medida de dispersión **robusta** (no le afectan los
  [[outliers]]).

En pandas: `df["HP"].quantile(0.25)`.

## Ejemplo
HP en la Práctica 1: Q1 = 50, mediana = 65, Q3 = 80 → IQR = 30. La media (69.3) es mayor que la mediana (65): señal de
[[asimetria]] a la derecha.

## Uso principal
Detectar [[outliers]] con la regla de Tukey: fuera de $[Q1 - 1.5\cdot IQR,\; Q3 + 1.5\cdot IQR]$. Es lo que dibuja el
[[histograma-y-boxplot|boxplot]].

## Relacionado
[[media]] · [[outliers]] · [[histograma-y-boxplot]] · [[asimetria]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — regla IQR para detectar outliers en el EDA.
