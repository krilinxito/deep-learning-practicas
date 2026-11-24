---
titulo: Decodificación voraz y búsqueda en haz
aliases: [Decodificación voraz, Greedy decoding, Greedy, Beam search, Búsqueda en haz, Generación autoregresiva, Autorregresivo]
tags: [deep-learning, secuencias]
categoria: deep-learning
practicas: [practica6]
---

# Decodificación voraz y búsqueda en haz

## En una frase
Generar la salida pieza por pieza eligiendo en cada paso **la más probable** (voraz) o manteniendo las $k$ mejores frases parciales (búsqueda en haz).

## Intuición
Al traducir no hay respuesta correcta que darle al decoder: hay que escribir y releer lo escrito. La versión voraz es como elegir siempre el camino que parece mejor ahora, sin mirar adelante: rápida, pero puede meterse en un callejón (repetir).

## Cómo funciona
**Voraz:**
1. `destino = [BOS]`.
2. Pasar fuente + destino por el modelo; tomar el `argmax` de la última posición.
3. Agregarlo a `destino`; repetir hasta `[EOS]` o un largo máximo.

**Búsqueda en haz** (beam search, k = 4–5): en cada paso se expanden las k mejores frases parciales y se guardan las k
con mayor probabilidad acumulada. Mejora 1–2 puntos de BLEU y reduce repeticiones.

Para generar texto “creativo” (chatbots) se usa **muestreo** (temperatura, top-k, top-p) en vez del argmax.

## Ejemplo
Práctica 6: `traducir_voraz` por lotes de 500 frases (las terminadas se rellenan con `[PAD]`). El Transformer generó *“el reporte para el reporte para el reporte para mañana”*: bucle típico del voraz.

## Errores comunes
- No cortar por largo máximo: un modelo que nunca genera `[EOS]` no termina.
- Recalcular todo el prefijo en cada paso es simple pero lento (cuadrático); en producción se guarda el estado o la caché de claves/valores.

## Relacionado
[[teacher-forcing]] · [[seq2seq]] · [[transformer]] · [[bleu]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — traducción de la prueba (10 286 frases) con los tres modelos.
