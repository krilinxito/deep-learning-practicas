---
titulo: Transfer learning (aprendizaje por transferencia)
aliases: [Transfer learning, Aprendizaje por transferencia, Fine-tuning, Ajuste fino, Modelo preentrenado]
tags: [deep-learning, cnn]
categoria: deep-learning
practicas: [practica4, practica5, practica6]
---

# Transfer learning

## En una frase
Reutilizar una red ya entrenada con un dataset enorme (normalmente ImageNet) como punto de partida para un problema nuevo
con pocos datos.

## Intuición
Los primeros filtros de cualquier [[cnn]] aprenden cosas universales (bordes, colores, texturas). Una red que ya vio 14
millones de fotos los tiene muy bien aprendidos; para reconocer 102 especies de flores basta con reaprovecharlos y
entrenar solo la parte final.

## Cómo funciona
1. Se carga una red preentrenada (ResNet, EfficientNet, MobileNet…) sin su capa de salida.
2. Se **congelan** sus pesos y se agrega una cabeza nueva (densa + softmax con las clases propias).
3. Se entrena la cabeza; opcionalmente después se “descongelan” las últimas capas con una tasa de aprendizaje baja
   (*fine-tuning*).

## Ejemplo
En la Práctica 4 se descartaron Caltech 256, Oxford 102 Flowers, Stanford Cars y MIT Indoor porque tienen ≈ 30–100
imágenes por clase y de tamaño variable: entrenar una CNN **desde cero** con tan pocos ejemplos sobreajusta enseguida. Son
datasets pensados para transfer learning. Se eligieron CIFAR-10 y SVHN, que tienen miles de imágenes por clase.

## Errores comunes
- No usar el mismo preprocesamiento (tamaño, normalización) con el que se entrenó la red original.
- Descongelar todo desde el principio con una tasa alta: se “destruyen” los filtros preentrenados.

## Relacionado
[[cnn]] · [[sobreajuste]] · [[aumento-de-datos]] · [[mapa-de-caracteristicas]]

## Aparece en
- [[practica4/GUIA_DUMMIES|Práctica 4]] — motivo para descartar los datasets de pocas imágenes por clase.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — embeddings preentrenados (GloVe) propuestos como mejora para IMDB.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — *fine-tuning* de BERT mini en SNLI: +10 puntos sobre el mismo Transformer desde cero → [[fine-tuning]].
