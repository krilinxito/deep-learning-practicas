---
titulo: Correlación de Pearson
aliases: [Correlación, Pearson, r, Matriz de correlación]
tags: [estadistica, relaciones]
categoria: estadistica
practicas: [practica1, practica5]
---

# Correlación de Pearson

## En una frase
Número entre −1 y 1 que mide qué tan bien se relacionan **linealmente** dos variables numéricas.

## Intuición
- **r ≈ 1:** cuando una sube, la otra sube (estatura y peso).
- **r ≈ −1:** cuando una sube, la otra baja (velocidad y tiempo de llegada).
- **r ≈ 0:** no hay relación lineal (estatura y día de nacimiento).

## Cómo funciona
$$r = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum (x_i - \bar x)^2}\,\sqrt{\sum (y_i - \bar y)^2}}$$
Es la covarianza dividida entre el producto de las [[desviacion-estandar|desviaciones estándar]]; dividir la normaliza a [−1, 1].
Equivale al promedio del producto de los [[estandarizacion-z-score|z-scores]] de ambas variables.

Interpretación práctica de |r|: < 0.3 débil, 0.3–0.7 moderada, > 0.7 fuerte.

## Ejemplo
Práctica 1: Defense–SpDef = 0.51 y SpAtk–SpDef = 0.51 (moderadas); Defense–Speed = 0.02 (nula). Ninguna > 0.9, así que no
hay columnas redundantes que eliminar.

## Cuidado
- **Correlación no implica causalidad.**
- Solo mide relaciones **lineales**: una relación en forma de U puede dar r ≈ 0.
- Es sensible a [[outliers]].

## Relacionado
[[desviacion-estandar]] · [[media]] · [[estandarizacion-z-score]] · [[outliers]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — mapa de calor de correlaciones.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — matriz de correlación de las variables meteorológicas de Jena (T vs rho −0.96).
