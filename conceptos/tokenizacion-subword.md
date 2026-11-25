---
titulo: Tokenización subword (BPE y WordPiece)
aliases: [Tokenización subword, Subword, BPE, Byte Pair Encoding, WordPiece, SentencePiece, Metaspace, Piezas, ##]
tags: [preprocesamiento, texto]
categoria: preprocesamiento
practicas: [practica6, practica7]
---

# Tokenización subword (BPE y WordPiece)

## En una frase
Partir el texto en **trozos de palabra** aprendidos de los datos: las palabras frecuentes quedan enteras y las raras se arman con piezas, así el vocabulario es fijo y no hay palabras desconocidas.

## Intuición
Con palabras enteras, “hablaríamos” sería `[UNK]` si no estaba en el vocabulario. Con subwords es `hablar + ía + mos`: el modelo reconoce la raíz y la terminación. Es un punto medio entre letras (secuencias larguísimas) y palabras (vocabulario gigante).

## Cómo funciona
**BPE** (Byte Pair Encoding):
1. Empezar con caracteres.
2. Contar todos los pares de piezas vecinas y **unir el más frecuente** en una pieza nueva.
3. Repetir hasta llegar al tamaño de vocabulario deseado (p. ej. 8 000).
Al tokenizar se aplican las mismas uniones en el mismo orden.

**WordPiece** (BERT): igual, pero une el par que más **aumenta la probabilidad** del texto
(≈ frecuencia del par / (frecuencia de A × frecuencia de B)). Las piezas que continúan una palabra llevan `##`.

**Metaspace / SentencePiece:** el espacio se convierte en “▁” y forma parte de la pieza, así se reconstruye el texto
exacto al decodificar.

El tokenizador se entrena **solo con el conjunto de entrenamiento**, como cualquier preprocesamiento.

## Ejemplo
Práctica 6: BPE de 8 000 por idioma en Tatoeba (*“entendieron”* → `▁entend ieron`; 1.18 piezas por palabra en español) y WordPiece de 10 000 en SNLI (*snowdrift* → `snow ##dr ##ift`). BERT trae el suyo (30 522 piezas).

## Errores comunes
- Usar un tokenizador propio con un modelo preentrenado: los embeddings de BERT solo tienen sentido con **su** vocabulario.
- Entrenar el tokenizador con validación/prueba: [[fuga-de-informacion]] (leve, pero existe).

## Relacionado
[[tokenizacion]] · [[embeddings]] · [[padding-de-secuencias]] · [[transformer]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — BPE con la librería `tokenizers` para traducción y WordPiece para SNLI.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — WordPiece de BERT en PubMed; las piezas `##` se juntan en palabras para comparar atención y [[lime]].
