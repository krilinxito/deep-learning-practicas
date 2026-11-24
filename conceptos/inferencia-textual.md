---
titulo: Inferencia textual (NLI) y sesgo de anotación
aliases: [Inferencia textual, NLI, Natural Language Inference, RTE, SNLI, MultiNLI, Implicación, Contradicción, Premisa, Hipótesis, Sesgo de anotación, Línea base solo hipótesis]
tags: [texto, tareas]
categoria: deep-learning
practicas: [practica6]
---

# Inferencia textual (NLI) y sesgo de anotación

## En una frase
Tarea de decidir si una **premisa** implica, contradice o es neutral respecto de una **hipótesis**; se usa para medir si un modelo “entiende” el significado.

## Intuición
Premisa: “un hombre toca la guitarra en el escenario”. “Un hombre toca un instrumento” → **implicación**; “el hombre duerme” → **contradicción**; “el hombre es famoso” → **neutral** (no se puede saber).

## Cómo funciona
- Entrada: el par como una secuencia `[CLS] premisa [SEP] hipótesis [SEP]` + segmentos; salida: 3 clases
  ([[clasificacion]]).
- **SNLI** (Bowman et al., 2015): 570 k pares escritos por personas sobre descripciones de fotos de Flickr.
- **Sesgo de anotación** (Gururangan et al., 2018): los anotadores dejaron pistas en la hipótesis (negaciones →
  contradicción, palabras genéricas como *person/outdoors* → implicación). Un clasificador que **solo ve la hipótesis**
  supera ampliamente al azar.
- Buena práctica: reportar esa línea base y medir el acierto en los pares que ella **no** resuelve.

## Ejemplo
Práctica 6: solo hipótesis (regresión logística) 62.6 %. BiLSTM 65.7 %, Transformer 70.6 %, BERT mini 81.1 %. En los pares que la línea base falla: BiLSTM 34 % (azar), Transformer 46 %, BERT 67 %.

## Errores comunes
- Celebrar un 65 % sin comparar con la línea base solo-hipótesis.
- Usar los pares con etiqueta `-1` (sin consenso).

## Relacionado
[[transformer]] · [[fine-tuning]] · [[clasificacion]] · [[metricas-de-clasificacion]] · [[tokenizacion-subword]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — dataset de la parte de Transformers (SNLI, submuestra de 100 k pares).
