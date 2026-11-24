---
titulo: Conexiones residuales y Layer Normalization
aliases: [Conexión residual, Residual, Skip connection, Layer normalization, LayerNorm, Pre-LN, Post-LN, Add & Norm]
tags: [deep-learning, arquitecturas]
categoria: deep-learning
practicas: [practica6]
---

# Conexiones residuales y Layer Normalization

## En una frase
Dos piezas que hacen entrenable una red profunda: la **residual** suma la entrada de una capa a su salida ($x + f(x)$) y **LayerNorm** normaliza cada vector a media 0 y desviación 1.

## Intuición
La residual es un “atajo”: si una capa no aporta, basta con que $f(x) \approx 0$ y la información pasa intacta (y el gradiente también). LayerNorm mantiene los números en una escala razonable capa tras capa.

## Cómo funciona
- **Residual:** `x = x + subcapa(x)`. El gradiente tiene un camino directo hacia atrás → combate el
  [[gradiente-desvaneciente]] (la misma idea de ResNet).
- **LayerNorm:** para cada posición, $\hat x = (x - \mu)/\sigma \cdot \gamma + \beta$, con $\mu, \sigma$ calculados
  sobre las $d$ dimensiones de **ese** vector (no sobre el lote, a diferencia de BatchNorm). Funciona igual con
  cualquier tamaño de lote y largo de secuencia.
- **Post-LN** (original): `norma(x + subcapa(x))`. **Pre-LN** (GPT-2 en adelante): `x + subcapa(norma(x))` → más
  estable, no necesita *warmup*; se agrega una LayerNorm final.

## Ejemplo
Práctica 6: todos los bloques de Transformer son Pre-LN (`nn.LayerNorm(256, eps=1e-6)` antes de la atención y de la FF, más una al final).

## Errores comunes
- Usar BatchNorm en secuencias con relleno: las estadísticas se mezclan con el relleno y dependen del lote.
- Post-LN profundo con tasa alta y sin calentamiento: diverge.

## Relacionado
[[transformer]] · [[auto-atencion]] · [[gradiente-desvaneciente]] · [[estandarizacion-z-score]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — bloques Pre-LN del Transformer.
