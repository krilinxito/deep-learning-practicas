---
titulo: Orden de ejes NHWC / NCHW
aliases: [NHWC, NCHW, channels_last, channels_first, Canales, transpose]
tags: [deep-learning, imagenes, herramientas]
categoria: herramientas
practicas: [practica4, practica7]
---

# Orden de ejes: NHWC vs NCHW

## En una frase
Un lote de imágenes a color es un tensor de 4 ejes (**N**úmero de imágenes, **H** alto, **W** ancho, **C** canales), y cada
librería los espera en un orden distinto.

## Intuición
Es la misma información guardada en distinto orden, como una tabla con las filas y columnas intercambiadas. Si se le da a
una librería en el orden que no espera, interpreta los 3 canales como “alto” y todo se rompe (o, peor, entrena sin error
con basura).

## Cómo funciona
| Librería | Orden por defecto | Forma de un lote CIFAR-10 | Forma del kernel de una Conv |
|---|---|---|---|
| TensorFlow / Keras | **NHWC** (`channels_last`) | `(N, 32, 32, 3)` | `(alto, ancho, canales_entrada, filtros)` |
| PyTorch | **NCHW** (`channels_first`) | `(N, 3, 32, 32)` | `(filtros, canales_entrada, alto, ancho)` |
| matplotlib (`imshow`) | HWC | `(32, 32, 3)` | — |

Para pasar de NHWC a NCHW en NumPy: `X.transpose(0, 3, 1, 2)` (el eje 3 —canales— pasa a la posición 1).
`np.ascontiguousarray(...)` copia el resultado para que quede ordenado en memoria (si no, `torch.from_numpy` es más lento o
falla con algunos arreglos).

## Ejemplo
Práctica 4: SVHN llega de `torchvision` como `(N, 3, 32, 32)` y se transpone a `(N, 32, 32, 3)` para explorarlo igual que
CIFAR-10 y dárselo a Keras; para PyTorch se hace la copia NCHW `(N, 3, 32, 32)`. En la Fase 2 la imagen 6 × 6 se dio como
`(1, 6, 6, 1)` a TensorFlow y `(1, 1, 6, 6)` a PyTorch.

## Errores comunes
- Usar `reshape` en vez de `transpose` para cambiar el orden: `reshape` no mueve los datos, solo reinterpreta la forma, y
  mezcla píxeles de canales distintos.
- Mostrar con `imshow` una imagen NCHW sin transponerla.

## Relacionado
[[imagenes-como-datos]] · [[convolucion]] · [[tensorflow-keras]] · [[pytorch]] · [[cnn]]

## Aparece en
- [[practica4/GUIA_DUMMIES|Práctica 4]] — mismos datos en NHWC para Keras y NCHW para PyTorch.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — CIFAR-10 de NHWC a NCHW para la CNN de PyTorch.
