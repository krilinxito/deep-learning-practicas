---
titulo: Transformer
aliases: [Transformer, Transformers, Attention is all you need, Encoder-only, Decoder-only, BERT, GPT]
tags: [deep-learning, arquitecturas, secuencias]
categoria: deep-learning
practicas: [practica6, practica7]
---

# Transformer

## En una frase
Arquitectura (Vaswani et al., 2017) que procesa secuencias **solo con atención**, sin recurrencia: bloques de auto-atención multi-cabeza + red feed-forward, con conexiones residuales y normalización.

## Intuición
Una RNN lee palabra por palabra como quien lee con el dedo. Un Transformer ve toda la frase a la vez y, en cada capa, cada palabra “conversa” con todas las demás. Al no tener bucle en el tiempo se entrena en paralelo y escala a modelos enormes.

## Cómo funciona
- **Embedding + [[codificacion-posicional]]** (el orden hay que agregarlo).
- **Bloque de encoder:** [[auto-atencion]] multi-cabeza → suma residual + LayerNorm → FF ($d \to d_{ff} \to d$, ReLU)
  → suma residual + LayerNorm ([[layer-norm-y-residuales]]).
- **Bloque de decoder:** auto-atención con **máscara causal** → atención cruzada al encoder → FF
  ([[mascaras-de-atencion]]).
- Tres familias: **encoder–decoder** (traducción: T5, MarianMT), **solo encoder** (clasificación: BERT, usa `[CLS]`),
  **solo decoder** (generación: GPT).
- Casi siempre se usa **preentrenado** + [[fine-tuning]].

## Ejemplo
Práctica 6: encoder–decoder 3+3 bloques (10.1 M parámetros) en Tatoeba → BLEU **42.7** (Seq2Seq+atención 34.3). Encoder de 4 bloques en SNLI → 70.6 %; BERT mini preentrenado, mismos tamaños → **81.1 %**. Costo: ~2× tiempo por época en CPU.

## Errores comunes
- Inicializar mal los embeddings: en PyTorch `nn.Embedding` tiene desviación 1; multiplicado por √d tapa la codificación posicional (pasó en la práctica: val_loss 2.26 en vez de 1.6).
- Tasa de aprendizaje alta sin calentamiento: los Transformers (sobre todo Post-LN) divergen.
- Esperar que gane siempre con pocos datos y desde cero: su ventaja grande viene del preentrenamiento.

## Relacionado
[[auto-atencion]] · [[mecanismo-de-atencion]] · [[codificacion-posicional]] · [[mascaras-de-atencion]] · [[layer-norm-y-residuales]] · [[fine-tuning]] · [[seq2seq]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — Transformer encoder–decoder (traducción), encoder clasificador y BERT mini (SNLI).
- [[practica7/GUIA_DUMMIES|Práctica 7]] — BERT mini (`google/bert_uncased_L-4_H-256_A-4`) en PubMed 20k RCT con análisis de atención, [[attention-rollout]] y [[lime]].
