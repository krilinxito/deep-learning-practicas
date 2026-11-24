---
titulo: Teacher forcing
aliases: [Teacher forcing, Forzado del profesor, Exposure bias, [BOS], [EOS], Desplazar la secuencia]
tags: [deep-learning, entrenamiento, secuencias]
categoria: deep-learning
practicas: [practica6]
---

# Teacher forcing

## En una frase
Al entrenar un decoder, darle como entrada la **palabra correcta** anterior (no la que él predijo), para que aprenda a predecir la siguiente.

## Intuición
Como un profesor que, cuando el alumno se equivoca en una palabra, le dice la correcta y lo deja seguir. Si no, un error al principio arruinaría toda la frase y al inicio del entrenamiento no aprendería nada.

## Cómo funciona
La frase destino se usa dos veces, corrida un paso:
```
entrada del decoder : [BOS] ve  .
salida esperada     : ve    .   [EOS]
```
- Toda la frase se procesa **en paralelo** (en el Transformer con [[mascaras-de-atencion|máscara causal]]).
- **Exposure bias:** al entrenar siempre ve palabras correctas; al usarlo ve sus propias predicciones, y un error
  puede arrastrar otros. Por eso la exactitud de entrenamiento no refleja la calidad real.

## Ejemplo
Práctica 6: `[BOS] + frase` / `frase + [EOS]` en Tatoeba. La “exactitud” por pieza con teacher forcing llegó a 54–69 %, pero la métrica real es BLEU sobre traducciones generadas con [[decodificacion-voraz]].

## Errores comunes
- Olvidar el desplazamiento: el modelo aprende a copiar la entrada.
- Reportar la exactitud con teacher forcing como si fuera la calidad de traducción.

## Relacionado
[[seq2seq]] · [[decodificacion-voraz]] · [[mascaras-de-atencion]] · [[transformer]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — entrenamiento de los tres traductores.
