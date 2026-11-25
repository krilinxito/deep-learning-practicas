---
titulo: Mapa de características (feature map)
aliases: [Feature map, Mapa de activación, Activation map, Mapa de características, Campo receptivo]
tags: [deep-learning, imagenes, cnn]
categoria: deep-learning
practicas: [practica4, practica7]
---

# Mapa de características

## En una frase
La “imagen” que produce un [[kernel-filtro|filtro]] al aplicar la [[convolucion]]: indica **dónde** de la entrada apareció
el patrón que ese filtro busca.

## Intuición
Si el filtro detecta bordes verticales, su mapa es una imagen oscura con líneas brillantes justo donde hay bordes
verticales. Una capa de 32 filtros genera 32 de estas “radiografías” de la imagen, cada una buscando algo distinto.

## Cómo funciona
- Forma de la salida de una capa: `(alto, ancho, número_de_filtros)` en Keras. Ej.: `Conv2D(32)` sobre 32 × 32 × 3 con
  `padding="same"` → **32 × 32 × 32**.
- Los mapas de una capa son la **entrada** de la siguiente: la segunda capa combina bordes en esquinas y texturas, la
  tercera en partes de objetos…
- **Campo receptivo:** la zona de la imagen original que influye en un píxel del mapa. Una conv 3 × 3 ve 3 × 3 píxeles;
  tras un pooling 2 × 2 y otra conv 3 × 3, cada píxel ya ve ≈ 8 × 8. Por eso las capas profundas detectan cosas más grandes.
- En Keras se pueden ver creando un modelo que corte en la capa deseada:
  `keras.Model(inputs=modelo.inputs, outputs=modelo.layers[0].output)`.

## Ejemplo
Práctica 4: el kernel manual sobre un avión de CIFAR-10 dio un mapa 30 × 30 con los bordes verticales del avión. En la
Fase 4 se mostraron 16 de los 32 mapas de la primera capa entrenada: unos resaltan el contorno, otros el fondo y otros
zonas de un color.

## Errores comunes
- Confundir número de filtros (profundidad del mapa) con canales de color de la imagen.
- Intentar interpretar a ojo los mapas de capas profundas: a 4 × 4 ya no se parecen a la imagen.

## Relacionado
[[convolucion]] · [[kernel-filtro]] · [[max-pooling]] · [[cnn]]

## Aparece en
- [[practica4/GUIA_DUMMIES|Práctica 4]] — mapas del kernel manual y de la primera capa entrenada.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — los 128 mapas de 8×8 del último bloque son la materia prima de [[grad-cam]].
