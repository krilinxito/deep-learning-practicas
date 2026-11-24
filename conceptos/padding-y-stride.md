---
titulo: Padding y stride
aliases: [Padding, Relleno, Stride, Paso, padding same, padding valid, Zero padding]
tags: [deep-learning, imagenes, cnn]
categoria: deep-learning
practicas: [practica4]
---

# Padding (relleno) y stride (paso)

## En una frase
Dos ajustes de una [[convolucion]] o un [[max-pooling]]: el **padding** dice si se rellena el borde de la imagen con ceros y
el **stride** cuántos píxeles salta el [[kernel-filtro|kernel]] entre una posición y la siguiente.

## Intuición
- Sin relleno, el kernel 3 × 3 no puede centrarse en los píxeles del borde (se saldría de la imagen), así que el resultado
  queda **más chico**. Con relleno de ceros alrededor, sí puede, y el tamaño se conserva.
- Con paso 1 el kernel se mueve de píxel en píxel; con paso 2 salta de dos en dos y la salida queda a la mitad.

## Cómo funciona
Tamaño de salida (por dimensión):

$$\text{salida} = \left\lfloor \frac{\text{entrada} + 2 \cdot \text{padding} - \text{kernel}}{\text{stride}} \right\rfloor + 1$$

| Ajuste | Keras | PyTorch | Ejemplo 32 × 32, kernel 3 × 3 |
|---|---|---|---|
| Sin relleno | `padding="valid"` | `padding=0` | 32 − 3 + 1 = **30** |
| Conservar tamaño | `padding="same"` | `padding=1` (con kernel 3) | **32** |
| Paso 2 | `strides=2` | `stride=2` | se reduce a la mitad |

- En la convolución lo habitual es **stride 1 + padding same**, y dejar que el pooling reduzca.
- En el max pooling 2 × 2 lo habitual es **stride 2** (bloques que no se solapan): cada dimensión se divide entre 2.

## Ejemplo
Práctica 4, Fase 2: imagen 6 × 6, kernel 3 × 3, `valid`, paso 1 → mapa 4 × 4; pooling 2 × 2 paso 2 → 2 × 2. Con la imagen
real de CIFAR-10 (32 × 32) la convolución `valid` dio 30 × 30. En la CNN se usó `same`: 32 → 32 tras la convolución y
32 → 16 → 8 → 4 solo por los tres poolings.

## Errores comunes
- Calcular mal el tamaño que llega a `Flatten` y poner un `nn.Linear` con un número de entradas equivocado (en PyTorch hay
  que escribirlo a mano: `128 * 4 * 4`).
- Pensar que `padding="same"` de Keras y `padding=1` de PyTorch son siempre lo mismo: solo coinciden con kernel 3 y paso 1.

## Relacionado
[[convolucion]] · [[kernel-filtro]] · [[max-pooling]] · [[mapa-de-caracteristicas]] · [[cnn]]

## Aparece en
- [[practica4/GUIA_DUMMIES|Práctica 4]] — `valid` en el cálculo manual, `same` en la CNN.
