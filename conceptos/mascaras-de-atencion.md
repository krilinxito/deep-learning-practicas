---
titulo: Máscaras de atención (relleno y causal)
aliases: [Máscara de atención, Attention mask, Máscara de relleno, Padding mask, key_padding_mask, Máscara causal, Look-ahead mask, attn_mask]
tags: [deep-learning, secuencias]
categoria: deep-learning
practicas: [practica6]
---

# Máscaras de atención (relleno y causal)

## En una frase
Matrices de verdadero/falso que le dicen a la atención **qué posiciones no puede mirar**: el relleno, y en el decoder, las palabras futuras.

## Intuición
Si la atención mira el relleno, mezcla “ceros” en el significado de la frase. Y si el decoder, al entrenar con la frase completa delante, pudiera mirar la palabra siguiente, aprendería a copiarla en vez de predecirla.

## Cómo funciona
- **Máscara de relleno:** `mascara = tokens != 0` (forma `(lote, largo)`). Las posiciones falsas reciben puntaje
  $-\infty$ antes de la softmax → peso 0.
- **Máscara causal** (decoder): matriz triangular `(T, T)`; la posición $i$ solo ve $j \le i$.
  En PyTorch: `torch.triu(torch.ones(T, T, dtype=bool), diagonal=1)` (True = prohibido).
- También se usan en la **pérdida**: `CrossEntropyLoss(ignore_index=0)` no cuenta el relleno.
- En RNN la alternativa es `pack_padded_sequence` (la red se detiene en el último token real).

## Ejemplo
Práctica 6: `key_padding_mask=~mascara` en todos los bloques, máscara causal en el decoder del Transformer, `masked_fill(-1e9)` en la atención de Bahdanau y `attention_mask` de BERT.

## Errores comunes
- Confundir la convención: en `nn.MultiheadAttention` **True = ignorar**; en Hugging Face `attention_mask` **1 = mirar**.
- Olvidar la máscara causal: la pérdida de entrenamiento baja muchísimo y al traducir el modelo no sirve.

## Relacionado
[[auto-atencion]] · [[transformer]] · [[padding-de-secuencias]] · [[teacher-forcing]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — máscaras de relleno y causal en Seq2Seq con atención, Transformer y BERT.
