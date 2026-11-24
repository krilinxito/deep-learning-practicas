---
titulo: Codificación posicional
aliases: [Codificación posicional, Positional encoding, Positional embedding, Embedding posicional, Codificación sinusoidal]
tags: [deep-learning, arquitecturas, secuencias]
categoria: deep-learning
practicas: [practica6]
---

# Codificación posicional

## En una frase
Vector que se **suma** al embedding de cada pieza para indicar su posición, porque la atención por sí sola no distingue el orden.

## Intuición
La atención es un promedio ponderado: si se barajan las palabras, el resultado es el mismo. “El perro muerde al hombre” y “el hombre muerde al perro” serían iguales. Se le pone a cada palabra una “etiqueta de asiento”.

## Cómo funciona
**Sinusoidal** (Transformer original, la usada en la práctica):
$$PE_{(pos,\,2i)} = \sin\!\big(pos/10000^{2i/d}\big) \qquad PE_{(pos,\,2i+1)} = \cos\!\big(pos/10000^{2i/d}\big)$$
Cada par de columnas es un “reloj” de distinta velocidad: las primeras cambian rápido, las últimas muy lento. Así cada
posición tiene una huella única y las posiciones cercanas se parecen. No tiene parámetros.

**Aprendida** (BERT): una tabla `nn.Embedding(largo_maximo, d)` entrenada. **Relativas / RoPE** (modelos modernos):
codifican la distancia entre posiciones.

Entrada al primer bloque: `embedding(token) · √d + PE[pos]` (+ embedding de segmento en BERT).

## Ejemplo
Práctica 6: `codificacion_posicional(largo, dimension)` arma la matriz con dos bucles `for`. Se descubrió que si el embedding tiene valores de ±16 (desviación 1 × √256) la posición (±1) queda tapada y el Transformer rinde mucho peor; se inicializó el embedding con desviación $d^{-1/2}$.

## Errores comunes
- Olvidar sumarla: el modelo funciona “a medias” (sabe qué palabras hay, no en qué orden).
- Escalas desbalanceadas entre embedding y posición (ver ejemplo).

## Relacionado
[[transformer]] · [[auto-atencion]] · [[embeddings]] · [[codificacion-ciclica]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — posición sinusoidal en los Transformers de traducción y de SNLI.
