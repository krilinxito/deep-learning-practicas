---
titulo: Tokenización y vocabulario
aliases: [Tokenización, Tokenizer, Token, Vocabulario, OOV, Palabra desconocida, TextVectorization]
tags: [preprocesamiento, texto]
categoria: preprocesamiento
practicas: [practica5, practica6]
---

# Tokenización y vocabulario

## En una frase
Convertir un texto en una lista de **tokens** (palabras o trozos de palabra) y cada token en un **número** según un
vocabulario, para que la red pueda procesarlo.

## Intuición
Una red solo entiende números. Se arma un “diccionario” con las palabras más usadas (the = 2, and = 3, …) y cada reseña
pasa a ser una lista de números en el orden en que aparecen las palabras. El orden se conserva: es una **secuencia**.

## Cómo funciona
1. **Limpieza:** minúsculas, quitar HTML (`<br />`), etc.
2. **Separar en tokens:** por ejemplo con la expresión regular `[a-z0-9']+` (palabras con apóstrofo: *don't*).
3. **Vocabulario:** las *K* palabras más frecuentes **del entrenamiento** (`Counter.most_common`). Índices reservados:
   `0` = relleno ([[padding-de-secuencias]]), `1` = palabra desconocida (**OOV**, *out of vocabulary*).
4. **Codificar:** cada palabra → su número, o 1 si no está en el vocabulario.

Alternativas: `keras.layers.TextVectorization`, tokenizadores por subpalabras (BPE, WordPiece) que usan los Transformers.

## Ejemplo
Práctica 5 (IMDB): 87 171 palabras distintas → vocabulario de 20 000 que cubre el **97.2 %** de las palabras del texto.
El final de la primera reseña de entrenamiento queda como `… 1476 31 2 1 4517 1 5456`, que decodificado es “followed by
the <OOV> airport <OOV> 1979”: dos palabras poco frecuentes quedaron fuera del vocabulario.

## Errores comunes
- Construir el vocabulario con entrenamiento + prueba → [[fuga-de-informacion]].
- Usar el índice 0 para una palabra real: se confunde con el relleno.
- Vocabulario enorme: el [[embeddings|embedding]] crece (20 000 × 64 = 1.28 M de parámetros) y sobreajusta.

## Relacionado
[[embeddings]] · [[padding-de-secuencias]] · [[one-hot-encoding]] · [[red-neuronal-recurrente]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — tokenización manual de IMDB con vocabulario de 20 000 palabras.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — tokenización **subword** (BPE y WordPiece) → [[tokenizacion-subword]].
