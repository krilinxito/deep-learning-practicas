---
titulo: Attention rollout (y atención como explicación)
aliases: [Attention rollout, Rollout, Mapas de atención, Atención como explicación, Attention is not explanation]
tags: [deep-learning, explicabilidad, nlp]
categoria: deep-learning
practicas: [practica7]
---

# Attention rollout (y atención como explicación)

## En una frase
Una forma de seguir el flujo de la atención a través de **todas** las capas de un Transformer, multiplicando las
matrices de atención, para estimar cuánto aporta cada palabra de la entrada al token `[CLS]` que decide la clase.

## Intuición
En la última capa, `[CLS]` mira posiciones que **ya mezclaron** información de toda la frase en las capas anteriores:
mirar la atención de una sola capa es como preguntar a quién le habló alguien al final de una cadena de chismes, sin
saber quién le contó a quién antes. *Rollout* reconstruye la cadena completa.

## Cómo funciona
Con $A^{(l)}$ = atención de la capa *l* promediada entre cabezas (matriz T × T):
1. Sumar la identidad por la **conexión residual** y renormalizar: $\hat A^{(l)} = \tfrac12 A^{(l)} + \tfrac12 I$.
2. Encadenar: $R = \hat A^{(L)} \cdots \hat A^{(2)} \hat A^{(1)}$.
3. La fila de `[CLS]` en $R$ da la importancia de cada pieza; se suman las piezas `##` de cada palabra.

(Abnar y Zuidema, 2020.)

**¿La atención es una explicación?** Debate de Jain y Wallace (2019) *“Attention is not explanation”* contra Wiegreffe
y Pinter (2019) *“Attention is not not explanation”*: los pesos de atención dicen **de dónde** se copia información, no
**cuánto influye** en la decisión. Hay que medirlo (prueba de borrado, ver [[explicabilidad]]).

## Ejemplo
Práctica 7 (BERT mini en PubMed RCT): quitar las 3 palabras con más atención de `[CLS]` baja la confianza 0.156,
con *rollout* 0.157 y con LIME **0.343** (al azar: 0.035). La atención señala palabras relevantes (*aimed*,
*significantly*, *p = @*) pero LIME, que pregunta al modelo, es el doble de fiel. En la BiLSTM de ECG pasó lo mismo:
atención 0.357 contra oclusión 0.665.

## Errores comunes
- Interpretar la atención a `[SEP]` o a signos de puntuación como “importancia”: muchas cabezas la usan como un “no
  mirar nada” (sumidero).
- Olvidar la conexión residual: sin la identidad el producto se diluye y todas las palabras parecen iguales.
- Con `attn_implementation="sdpa"` (por defecto en `transformers`) no se devuelven los pesos: cargar con `"eager"`.

## Relacionado
[[mecanismo-de-atencion]] · [[auto-atencion]] · [[transformer]] · [[layer-norm-y-residuales]] · [[lime]] · [[explicabilidad]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — atención [CLS] y rollout de BERT mini en PubMed RCT, comparados con LIME.
