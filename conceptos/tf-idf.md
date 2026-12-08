---
titulo: TF-IDF (Frecuencia de término – Frecuencia inversa de documento)
aliases: [TF-IDF, TfidfVectorizer, Term Frequency, Inverse Document Frequency, Bolsa de palabras, Bag of Words, N-gramas, Bigramas]
tags: [preprocesamiento, texto, nlp]
categoria: preprocesamiento
practicas: [practica7]
---

# TF-IDF (Frecuencia de término – Frecuencia inversa de documento)

## En una frase
Forma clásica de convertir textos en vectores numéricos dando **más peso** a las palabras frecuentes en una frase pero **raras en el resto del corpus**.

## Intuición
Si la palabra *“patients”* o *“the”* aparece en casi todos los resúmenes médicos, no ayuda mucho a saber si una frase es de *Métodos* o de *Conclusiones*. En cambio, *“randomized”* o *“significantly”* aparecen en pocos tipos de frases y son pistas muy fuertes. TF-IDF premia las palabras específicas y atenúa las genéricas.

## Cómo funciona
Para un término $t$ en un documento $d$ dentro de un corpus de $N$ documentos:

$$\mathrm{TF\text{-}IDF}(t, d) = \mathrm{TF}(t, d) \times \mathrm{IDF}(t)$$

- **TF (Term Frequency):** cuántas veces aparece $t$ en $d$. Con `sublinear_tf=True` en scikit-learn se usa $1 + \log(\text{conteo})$ para que repetir una palabra 10 veces no pese 10 veces más que repetirla 1 vez.
- **IDF (Inverse Document Frequency):** penaliza términos que aparecen en muchos documentos ($\mathrm{df}_t$):
  $$\mathrm{IDF}(t) = \log\!\left(\frac{1 + N}{1 + \mathrm{df}_t}\right) + 1$$
- **Normalización L2:** por defecto, cada fila (documento) se divide por su norma L2 para que frases largas no dominen sobre frases cortas.
- **N-gramas (`ngram_range=(1, 2)`):** además de palabras sueltas (*unigramas*), incluye pares consecutivos (*bigramas* como `"p <"` o `"in conclusion"`), capturando algo de orden local.

El resultado es una **matriz dispersa** (*sparse*): tiene decenas o cientos de miles de columnas, pero casi todas valen 0 en cada documento. Combinada con un modelo lineal (como regresión logística), da una línea base rapidísima e **intrínsecamente interpretable**: cada peso dice cuánto empuja esa palabra o bigrama hacia cada clase.

## Ejemplo
Práctica 7 (PubMed 20k RCT): `TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000)` vectoriza las 180 000 frases de entrenamiento y alimenta una regresión logística. Sus coeficientes globales revelan de inmediato el léxico de cada sección (*“randomized”*, *“double-blind”* → `METHODS`; *“conclude”*, *“suggest”* → `CONCLUSIONS`) y sirven de línea base interpretable frente a **BERT mini**.

## Errores comunes
- Hacer `fit_transform` sobre todo el dataset antes de separar entrenamiento y prueba: la frecuencia inversa `IDF` y el vocabulario se contaminan con prueba ([[fuga-de-informacion]]). Siempre `fit` solo en entrenamiento ([[fit-y-transform]]).
- Convertir la matriz dispersa a densa (`.toarray()`) con vocabulario grande: revienta la memoria RAM.
- Esperar que entienda sinónimos o contexto largo: para TF-IDF, *“heart”* y *“cardiac”* son dos columnas completamente independientes (a diferencia de [[embeddings]] o [[transformer|Transformers]]).

## Relacionado
[[tokenizacion]] · [[embeddings]] · [[fit-y-transform]] · [[fuga-de-informacion]] · [[pipeline]] · [[explicabilidad]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — línea base interpretable (TF-IDF + regresión logística) frente a BERT en PubMed 20k RCT.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — `TfidfVectorizer` con uni/bigramas y escala sublineal en la Parte C.
