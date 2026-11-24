---
titulo: Seq2Seq (encoder–decoder)
aliases: [Seq2Seq, Sequence to sequence, Encoder-decoder, Codificador-decodificador, Cuello de botella]
tags: [deep-learning, arquitecturas, secuencias]
categoria: deep-learning
practicas: [practica6]
---

# Seq2Seq (encoder–decoder)

## En una frase
Arquitectura de dos redes: un **encoder** lee la secuencia de entrada y un **decoder** genera la de salida pieza a pieza, con largos que pueden ser distintos (traducción, resumen, chatbots).

## Intuición
Como un intérprete que escucha la frase completa, se la guarda en la cabeza y luego la dice en otro idioma. En la versión básica todo lo que “se guarda” es un único vector: si la frase es larga, se olvida de detalles.

## Cómo funciona
1. **Encoder** (una RNN, p. ej. [[gru]]) lee la frase de entrada; su **último estado** resume la frase.
2. **Decoder** (otra RNN) arranca desde ese estado, recibe `[BOS]` y predice la primera pieza; luego recibe esa pieza y
   predice la siguiente… hasta `[EOS]`.
3. Se entrena con [[teacher-forcing]] y entropía cruzada por pieza (ignorando el relleno).
4. Al usarlo se genera paso a paso ([[decodificacion-voraz]] o búsqueda en haz).

**Cuello de botella:** toda la información pasa por un vector de tamaño fijo. Lo resuelve el [[mecanismo-de-atencion]].

## Ejemplo
Práctica 6, Tatoeba en→es con GRU de 256: BLEU 21.1. El BLEU cae de 29.6 en frases de 1–4 palabras a **7.1** en las de 15+: el cuello de botella en acción.

## Errores comunes
- Medir la calidad con la exactitud de teacher forcing: no es lo mismo que traducir de verdad (hay que generar).
- Olvidar `pack_padded_sequence`: el último estado del encoder sería el de después de leer relleno.

## Relacionado
[[mecanismo-de-atencion]] · [[transformer]] · [[teacher-forcing]] · [[decodificacion-voraz]] · [[gru]] · [[red-neuronal-recurrente]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — traductor GRU→GRU (sin atención) como punto de partida.
