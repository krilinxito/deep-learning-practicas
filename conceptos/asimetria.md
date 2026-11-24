---
titulo: Asimetría (skewness)
aliases: [Skewness, Sesgo de la distribución, Cola larga]
tags: [estadistica, forma]
categoria: estadistica
practicas: [practica1]
---

# Asimetría (skewness)

## En una frase
Mide si una distribución tiene una **“cola” más larga** hacia un lado.

## Intuición
Los sueldos de un país: la mayoría gana parecido, pero unos pocos millonarios estiran la cola hacia la derecha.

## Cómo se interpreta
- **≈ 0:** simétrica (como la [[distribucion-normal]]).
- **> 0 (asimetría positiva / a la derecha):** cola larga hacia valores altos. Media > mediana.
- **< 0 (negativa / a la izquierda):** cola larga hacia valores bajos. Media < mediana.
- Regla práctica: |asimetría| < 0.5 leve; 0.5–1 moderada; > 1 fuerte.

Fórmula (momento estandarizado de orden 3):
$$\text{asimetría} = \frac{1}{n}\sum \left(\frac{x_i - \mu}{\sigma}\right)^3$$
(pandas usa una versión con corrección para muestras.)

## Ejemplo
Práctica 1: HP = 1.57 (fuerte), Defense = 1.16 (fuerte), Speed = 0.36 (casi simétrica). Pocos Pokémon con HP o defensa
enormes estiran la cola.

## ¿Qué hacer?
- Para redes neuronales, una asimetría moderada no es grave si se [[estandarizacion-z-score|estandariza]].
- Con asimetría muy fuerte (p. ej. precios), se suele aplicar **logaritmo** antes de estandarizar.

## Relacionado
[[media]] · [[mediana-y-cuartiles]] · [[distribucion-normal]] · [[outliers]] · [[histograma-y-boxplot]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
