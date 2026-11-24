---
titulo: Max pooling
aliases: [Max pooling, Pooling, MaxPooling2D, nn.MaxPool2d, tf.nn.max_pool, Submuestreo, Agrupación máxima]
tags: [deep-learning, imagenes, cnn]
categoria: deep-learning
practicas: [practica4]
---

# Max pooling

## En una frase
Operación que divide el [[mapa-de-caracteristicas]] en bloques (normalmente 2 × 2) y se queda solo con el **máximo** de
cada uno, reduciendo el tamaño a la mitad.

## Intuición
Es un “resumen”: a la red le importa **si** apareció un borde en esa zona, no en qué píxel exacto. Quedarse con el máximo
conserva la detección más fuerte y descarta el resto. Como efecto secundario, si el objeto se mueve un píxel el resultado
casi no cambia (tolerancia a desplazamientos).

## Cómo funciona
- Ventana 2 × 2, paso 2 (bloques sin solaparse): un mapa 32 × 32 pasa a 16 × 16 → ver [[padding-y-stride]].
- **No tiene pesos**: aparece con 0 parámetros en `summary()`.
- Se aplica a cada mapa (canal) por separado: 32 mapas entran, 32 salen.
- Al reducir el tamaño, las capas siguientes son más baratas y cada píxel “ve” una zona mayor de la imagen original.
- Alternativas: *average pooling* (promedio) o convoluciones con paso 2.

| Librería | Llamada |
|---|---|
| Keras | `layers.MaxPooling2D(pool_size=2)` |
| PyTorch | `nn.MaxPool2d(kernel_size=2)` |
| TensorFlow bajo nivel | `tf.nn.max_pool(x, ksize=2, strides=2, padding="VALID")` |

## Ejemplo
Práctica 4, Fase 2: el mapa 4 × 4 tras la ReLU

```
10 21 | 7  0
 0  6 | 15 5
------+------
 0  0 | 6 13
 0  0 | 0 10
```
da `21 15 / 0 13` (2 × 2), igual que `tf.nn.max_pool` y `nn.MaxPool2d`. En la CNN, tres poolings llevan 32 × 32 → 16 → 8 → 4.

## Errores comunes
- Poner demasiados poolings: con imágenes de 32 × 32, cinco poolings dejarían 1 × 1 y se pierde toda la información
  espacial.
- Pensar que el pooling “aprende”: no tiene parámetros.

## Relacionado
[[convolucion]] · [[mapa-de-caracteristicas]] · [[padding-y-stride]] · [[cnn]]

## Aparece en
- [[practica4/GUIA_DUMMIES|Práctica 4]] — max pooling manual y en los tres bloques de la CNN.
