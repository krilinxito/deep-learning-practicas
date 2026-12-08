---
titulo: Mecanismo de atención
aliases: [Atención, Attention, Atención de Bahdanau, Atención aditiva, Atención de Luong, Vector de contexto, Atención cruzada, Cross-attention, Mapa de atención]
tags: [deep-learning, arquitecturas, secuencias]
categoria: deep-learning
practicas: [practica6, practica7]
---

# Mecanismo de atención

## En una frase
En cada paso, el decoder calcula **cuánto mirar** cada posición de la entrada y usa un promedio ponderado de ellas (vector de contexto), en vez de depender de un único resumen.

## Intuición
Al traducir “report” no hace falta recordar toda la frase: basta con volver a mirar esa palabra. La atención le da al decoder un “dedo” que señala la parte relevante de la entrada en cada momento.

## Cómo funciona
Con el estado del decoder $s_i$ (la **consulta**) y los estados del encoder $h_j$ (**claves** y **valores**):
1. **Puntaje** de cada posición: Bahdanau (aditiva) $e_{ij} = v^\top\tanh(W_q s_i + W_k h_j)$; Luong
   (multiplicativa) $e_{ij} = s_i^\top W h_j$; Transformer: producto punto escalado $q\cdot k/\sqrt{d_k}$.
2. **Pesos:** $\alpha_{ij} = \mathrm{softmax}_j(e_{ij})$ — suman 1. El relleno se enmascara con $-\infty$.
3. **Contexto:** $c_i = \sum_j \alpha_{ij} h_j$, que se combina con $s_i$ para predecir la pieza.

La matriz $\alpha$ (pasos del decoder × posiciones de la entrada) es el **mapa de atención** y se puede graficar.
Cuando la consulta viene de otra secuencia (decoder → encoder) se llama **atención cruzada**.

## Ejemplo
Práctica 6: agregar atención Bahdanau al Seq2Seq (+4 % de parámetros) subió BLEU de 21.1 a **34.3**, y en frases de 15+ palabras de 7.1 a 22.4. El mapa de atención mostró una alineación casi diagonal (*no↔don't*, *terminar↔finish*) aprendida sin supervisión.

## Errores comunes
- No enmascarar el relleno: parte de la atención se va a posiciones vacías.
- Interpretar el mapa de atención como “explicación” exacta: es una pista, no una prueba (sobre todo en Transformers con muchas capas y cabezas).

## Relacionado
[[seq2seq]] · [[auto-atencion]] · [[transformer]] · [[mascaras-de-atencion]] · [[gru]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — atención Bahdanau en el Seq2Seq (calculada con la salida de la GRU, al estilo Luong) y mapas de atención.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — capa de atención temporal sobre la BiLSTM en ECG5000 y atención de BERT en PubMed 20k RCT, contrastadas con [[gradientes-integrados]], [[attention-rollout]] y [[lime]] en la prueba de borrado.
