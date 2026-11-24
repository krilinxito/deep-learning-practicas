---
titulo: Regularización L2
aliases: [L2, Ridge, Weight decay, alpha, Decaimiento de pesos]
tags: [deep-learning, entrenamiento]
categoria: deep-learning
practicas: [practica2, practica3]
---

# Regularización L2

## En una frase
Agregar a la pérdida un **castigo por tener pesos grandes**, para que la red prefiera soluciones simples y memorice menos.

## Intuición
Una red que memoriza suele necesitar pesos enormes para “doblar” la frontera alrededor de cada punto. Si cada peso grande
cuesta, la red solo lo usa cuando de verdad vale la pena.

## Cómo funciona
$$\text{Pérdida total} = \text{Pérdida de los datos} + \frac{\alpha}{2n}\sum w^2$$

- En `MLPClassifier` la fuerza la controla `alpha` (por defecto 0.0001).
- `alpha` pequeño → casi sin castigo → riesgo de [[sobreajuste]].
- `alpha` grande → pesos muy chicos → riesgo de [[subajuste]].
- Por eso se busca con [[grid-search]].

## Ejemplo
Práctica 2: el mejor modelo usó `alpha=0.01`. Con `alpha=1.0` y redes chicas, el F1 de entrenamiento bajó de 1.0 a
0.87–0.92, pero la validación también cayó (subajuste).

## Errores comunes
- Pensar que más regularización siempre es mejor.
- Regularizar sin escalar las entradas: el castigo afecta distinto a cada columna ([[estandarizacion-z-score]]).

## Relacionado
[[sobreajuste]] · [[subajuste]] · [[funcion-de-perdida]] · [[mlp]] · [[grid-search]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — hiperparámetro `alpha` en `GridSearchCV`.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — no se usa; se usa [[dropout]] como regularización alternativa.
