---
titulo: Varianza y desviación estándar
aliases: [Desviación estándar, Varianza, Standard deviation, σ, std, ddof]
tags: [estadistica, dispersion]
categoria: estadistica
practicas: [practica1, practica4]
---

# Varianza y desviación estándar

## En una frase
Miden **qué tan dispersos** están los datos alrededor de la [[media]].

## Intuición
Dos salones con promedio 8: en uno todos sacaron 8; en el otro la mitad sacó 6 y la mitad 10. Misma media, distinta
dispersión. La desviación estándar es, más o menos, “a cuánto queda un dato típico de la media”.

## Cómo funciona
1. Restar la media a cada valor: $(x_i - \mu)$ (la desviación de cada dato).
2. Elevar al cuadrado (para que negativos y positivos no se cancelen y castigar más las desviaciones grandes).
3. Promediar → **varianza**: $\sigma^2 = \frac{1}{n}\sum (x_i - \mu)^2$
4. Sacar raíz cuadrada → **desviación estándar** $\sigma$, que vuelve a estar en las mismas unidades que los datos.

### Poblacional (÷ n) vs muestral (÷ n − 1)
- **Poblacional (`ddof=0`)**: divide entre $n$. La usa `StandardScaler` de scikit-learn y numpy por defecto.
- **Muestral (`ddof=1`)**: divide entre $n-1$ (corrección de Bessel). Se usa cuando los datos son una muestra y quieres estimar
  la varianza de la población sin sesgo. La usan pandas (`.std()`) y Weka por defecto.
- Con muchos datos la diferencia es mínima: con 800 filas el factor es $\sqrt{799/800} \approx 0.9994$.

## Ejemplo
Práctica 1: σ de HP ≈ 25.52, σ de SpAtk ≈ 32.70. Por eso `describe()` de pandas muestra 25.53 (muestral) y nuestro cálculo
a mano 25.52 (poblacional).

## Relacionado
[[media]] · [[estandarizacion-z-score]] · [[distribucion-normal]] · [[correlacion-de-pearson]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica4/GUIA_DUMMIES|Práctica 4]] — contraste de cada imagen = desviación estándar de sus píxeles.
