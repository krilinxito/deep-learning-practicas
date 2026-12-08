---
titulo: Attention Rollout
aliases: [Attention Rollout, Rollout de atención, Flujo de atención, Propagación de atención]
tags: [deep-learning, explicabilidad, transformer, atencion]
categoria: deep-learning
practicas: [practica7]
---

# Attention Rollout

## En una frase
Técnica de [[explicabilidad]] para [[transformer|Transformers]] que rastrea cuánta información fluye desde cada token de entrada hasta la salida **multiplicando las matrices de atención de todas las capas**, incluyendo las conexiones residuales.

## Intuición
Mirar solo la atención de la última capa es como preguntar únicamente al jefe final a quién escuchó, sin saber con quién hablaron sus asistentes en las capas anteriores: para la última capa, cada vector ya es una mezcla de toda la frase. *Attention rollout* sigue la cadena completa desde el principio hasta el token `[CLS]`, recordando también que en cada capa cada token conserva parte de sí mismo gracias a la conexión residual.

## Cómo funciona
En un Transformer de $L$ capas con secuencia de longitud $T$:
1. **Promediar cabezas:** en cada capa $\ell \in \{1, \dots, L\}$, promediar las matrices de [[auto-atencion]] $A^{(\ell, h)} \in \mathbb{R}^{T \times T}$ de todas las cabezas para obtener $\bar{A}^{(\ell)}$.
2. **Sumar la conexión residual:** como cada bloque calcula $x + \mathrm{Attn}(x)$ ([[layer-norm-y-residuales]]), se mezcla con la matriz identidad $I$ y se renormaliza cada fila:
   $$\hat{A}^{(\ell)} = 0.5\,\bar{A}^{(\ell)} + 0.5\,I$$
3. **Multiplicar de la primera capa a la última:**
   $$R = \hat{A}^{(L)} \, \hat{A}^{(L-1)} \cdots \hat{A}^{(1)}$$
4. **Leer la fila de decisión:** para clasificación con BERT, la fila correspondiente al token `[CLS]` ($R_{0, :}$) indica el peso acumulado que llegó desde cada token de entrada. Si el modelo usa [[tokenizacion-subword]], las puntuaciones de subpalabras se suman por palabra original.

## Ejemplo
Práctica 7 (PubMed 20k RCT): sobre **BERT mini** (4 capas × 4 cabezas, cargado con `attn_implementation="eager"` para exponer las matrices), se comparan dos mapas basados en atención —la fila de `[CLS]` en la última capa y el *attention rollout* de las 4 capas— contra [[lime]]. La prueba de borrado (quitando las 3 palabras más relevantes en 150 frases) permite comprobar empíricamente el debate *“Attention is not explanation”*: si *rollout* o la atención cruda señalan realmente las palabras decisivas para clasificar `METHODS`, `RESULTS` o `CONCLUSIONS`.

## Errores comunes
- Olvidar sumar la matriz identidad $I$: sin ella, se ignora que la información viaja directo por las conexiones residuales.
- Suponer que *attention rollout* es infalible: asume una combinación puramente lineal entre capas e ignora las capas densas no lineales (FFN) y los signos de los vectores valor $V$ (una atención alta puede multiplicar un vector casi nulo o negativo).
- En `transformers` moderno, usar atención optimizada (SDPA/FlashAttention) sin pasar `attn_implementation="eager"`: las matrices de atención no se devuelven o salen vacías.

## Relacionado
[[explicabilidad]] · [[auto-atencion]] · [[mecanismo-de-atencion]] · [[transformer]] · [[layer-norm-y-residuales]] · [[lime]] · [[fine-tuning]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — seguimiento de atención a través de las 4 capas de BERT mini en PubMed 20k RCT.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — cálculo de `rollout` y agregación de subtokens a palabras en la Parte C.
