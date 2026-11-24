---
titulo: Padding y truncado de secuencias
aliases: [Padding de secuencias, pad_sequences, Relleno, Truncado, Longitud fija, maxlen, Masking]
tags: [preprocesamiento, secuencias, texto]
categoria: preprocesamiento
practicas: [practica5, practica6]
---

# Padding y truncado de secuencias

## En una frase
Llevar todas las secuencias a la **misma longitud**: las cortas se rellenan (con 0 o silencio) y las largas se recortan,
para poder agruparlas en lotes.

## Intuición
Un lote es una matriz: todas las filas tienen que tener el mismo número de columnas. Una reseña de 10 palabras y otra de
2 000 no caben en la misma matriz sin rellenar una y cortar la otra.

## Cómo funciona
| Decisión | Opciones | Qué se eligió y por qué |
|---|---|---|
| Longitud | Un percentil de la distribución | 250 palabras (mediana 174, p90 458): equilibrio entre información y costo |
| Dónde rellenar | Al inicio (`pre`) o al final (`post`) | **Al inicio**: la red recurrente termina de leer en datos reales y su último estado no se “diluye” con ceros |
| Dónde truncar | Quitar el inicio o el final | **El inicio**: en las reseñas la conclusión suele estar al final |

- El relleno es un valor que no significa nada: `0` en texto (reservado en el [[tokenizacion|vocabulario]]), silencio
  (ceros) en audio.
- Alternativa: **masking** (`Embedding(mask_zero=True)` en Keras, `pack_padded_sequence` en PyTorch) para que la red
  ignore el relleno.

## Ejemplo
Práctica 5: IMDB a 250 tokens (30.2 % de las reseñas truncadas); ICBHI a 5 s de audio rellenando con silencio al inicio
(un ciclo típico de 2.5 s queda mitad silencio). La exactitud bajó en las reseñas de más de 500 palabras (LSTM 0.82 frente
a 0.87 en las cortas), en parte por el truncado.

## Errores comunes
- Rellenar al final y usar el último estado de una RNN sin masking.
- Elegir la longitud máxima (2 473): lotes enormes casi llenos de ceros.
- Truncar las secuencias de prueba de forma distinta a las de entrenamiento.

## Relacionado
[[tokenizacion]] · [[embeddings]] · [[red-neuronal-recurrente]] · [[mfcc]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — IMDB (250 tokens, `pre`) e ICBHI (5 s, silencio al inicio).
- [[practica6/GUIA_DUMMIES|Práctica 6]] — relleno **al final** con máscaras y recorte del relleno sobrante por lote → [[mascaras-de-atencion]].
