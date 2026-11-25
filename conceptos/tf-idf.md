---
titulo: TF-IDF
aliases: [TF-IDF, TfidfVectorizer, Bolsa de palabras, Bag of words, n-gramas, Bigramas]
tags: [preprocesamiento, nlp]
categoria: preprocesamiento
practicas: [practica7]
---

# TF-IDF

## En una frase
Convierte un texto en un vector con un peso por palabra: alto si la palabra aparece mucho **en ese texto** pero poco
**en el resto** de los textos.

## Intuición
“the” aparece en todas las frases: no distingue nada. “randomized” aparece en pocas y, cuando aparece, dice mucho (es
de métodos). TF-IDF premia las palabras frecuentes en el documento y raras en la colección.

## Cómo funciona
- **TF** (frecuencia del término): cuántas veces aparece la palabra en el texto; con `sublinear_tf=True`, $1 + \log(tf)$.
- **IDF** (frecuencia inversa de documento): $\log\frac{1 + N}{1 + df} + 1$ (*N* textos, *df* textos que la contienen).
- Peso = TF · IDF, y cada vector se normaliza a largo 1.
- `ngram_range=(1, 2)`: además de palabras sueltas, pares de palabras seguidas (*“compared with”*).
- `min_df=3`: se descartan n-gramas que aparecen en menos de 3 textos.

Pierde el **orden** (es una bolsa de palabras) pero es rápido, y con una regresión logística encima cada coeficiente
queda pegado a una palabra legible: un modelo de texto **interpretable por sí mismo**.

## Ejemplo
Práctica 7 (PubMed 20k RCT): 190 137 uni y bigramas; con una regresión logística, accuracy 0.823 y F1 macro 0.760 en
menos de un minuto (BERT mini: 0.855 / 0.797). Los coeficientes son legibles: RESULTS = *ci, significantly, vs,
respectively*; OBJECTIVE = *compare, whether, to evaluate*; CONCLUSIONS = *should, may, can, future*.

## Errores comunes
- Ajustar el vectorizador con todos los datos (incluida la prueba): [[fuga-de-informacion]].
- Esperar que entienda negaciones o sinónimos: “not effective” y “effective” comparten casi todo el vector.

## Relacionado
[[tokenizacion]] · [[embeddings]] · [[fit-y-transform]] · [[clasificacion]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — línea base TF-IDF + regresión logística en PubMed RCT.
