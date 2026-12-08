---
titulo: Auto-atención y atención multi-cabeza
aliases: [Auto-atención, Self-attention, Atención multi-cabeza, Multi-head attention, MultiheadAttention, Q K V, Consulta clave valor, Producto punto escalado]
tags: [deep-learning, arquitecturas, secuencias]
categoria: deep-learning
practicas: [practica6, practica7]
---

# Auto-atención y atención multi-cabeza

## En una frase
Atención de una secuencia **consigo misma**: cada posición construye su nueva representación mirando a todas las demás; varias “cabezas” hacen esto en paralelo con distintos criterios.

## Intuición
En “el animal no cruzó la calle porque **estaba** cansado”, para entender “estaba” hay que mirar “animal”. La auto-atención deja que cada palabra consulte directamente a cualquier otra, sin importar la distancia (una RNN tendría que pasar la información paso a paso).

## Cómo funciona
Cada posición genera tres vectores con matrices aprendidas: **consulta** $Q = XW_Q$ (qué busco), **clave**
$K = XW_K$ (qué ofrezco) y **valor** $V = XW_V$ (qué entrego).
$$\mathrm{Atención}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
- $\sqrt{d_k}$ evita que los productos punto sean enormes y la softmax se sature.
- **Multi-cabeza:** se divide $d$ en $h$ cabezas ($d$ = 256, $h$ = 4 → 64 por cabeza), cada una con sus $W$;
  los resultados se concatenan y pasan por una capa lineal.
- Costo: cuadrático en el largo (cada posición con todas), pero **paralelo**: no hay bucle en el tiempo.
- No sabe el orden por sí sola → [[codificacion-posicional]].

## Ejemplo
Práctica 6: `nn.MultiheadAttention(256, 4, batch_first=True)` en los bloques del Transformer (traducción y SNLI). En SNLI la hipótesis puede mirar directamente cada palabra de la premisa: el Transformer superó a la BiLSTM sobre todo en pares de solapamiento alto (76 % contra 67 %).

## Errores comunes
- En PyTorch `key_padding_mask=True` significa **ignorar** (al revés que una máscara de “token real”).
- Olvidar `batch_first=True`: PyTorch espera `(largo, lote, d)` por defecto.

## Relacionado
[[mecanismo-de-atencion]] · [[transformer]] · [[codificacion-posicional]] · [[mascaras-de-atencion]] · [[layer-norm-y-residuales]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — bloques de encoder y decoder del Transformer (4 cabezas, d = 256).
- [[practica7/GUIA_DUMMIES|Práctica 7]] — extracción de las 4 capas × 4 cabezas de atención de BERT mini (`attn_implementation="eager"`) en PubMed 20k RCT y análisis con [[attention-rollout]].
