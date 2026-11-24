---
titulo: Distribución normal
aliases: [Normal, Gaussiana, Campana de Gauss, N(0,1)]
tags: [estadistica, distribuciones]
categoria: estadistica
practicas: [practica1]
---

# Distribución normal (campana de Gauss)

## En una frase
Distribución simétrica con forma de campana, definida por su [[media]] μ y su [[desviacion-estandar|desviación estándar]] σ.

## Intuición
Estaturas de las personas: la mayoría cerca del promedio, cada vez menos gente conforme te alejas hacia muy bajos o muy altos.

## Propiedades clave
- Media = mediana = moda; [[asimetria]] = 0.
- **Regla 68–95–99.7:** ~68 % de los datos cae a ±1σ de la media, ~95 % a ±2σ, ~99.7 % a ±3σ.
- La **normal estándar** N(0, 1) tiene media 0 y σ = 1. Eso es lo que imita la [[estandarizacion-z-score]].

## Por qué importa en Deep Learning
- Los pesos de una red se inicializan con números aleatorios pequeños alrededor de 0; si las entradas también están centradas
  en 0 con escala ~1, las primeras capas trabajan en una zona “cómoda”.
- Un valor con |z| > 3 es raro en una normal → candidato a [[outliers|outlier]].

## Ojo
Estandarizar **no** convierte una distribución en normal: solo la mueve y la escala. Si era asimétrica, sigue asimétrica.

## Relacionado
[[media]] · [[desviacion-estandar]] · [[estandarizacion-z-score]] · [[asimetria]] · [[outliers]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
