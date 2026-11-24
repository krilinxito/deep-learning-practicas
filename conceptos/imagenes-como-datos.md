---
titulo: Imágenes como datos
aliases: [Píxel, Pixel, Escala de grises, Aplanar, Flatten, Tensor, reshape, MNIST, Fashion-MNIST, RGB, Canales de color, CIFAR-10, SVHN]
tags: [preprocesamiento, imagenes]
categoria: preprocesamiento
practicas: [practica3, practica4]
---

# Imágenes como datos

## En una frase
Para una red neuronal una imagen es solo una **tabla de números**: un valor de brillo por píxel.

## Intuición
Una imagen en escala de grises de 28 × 28 es una hoja cuadriculada de 28 filas y 28 columnas donde cada casilla dice qué
tan clara es (0 = negro, 255 = blanco). Una imagen a color tiene tres hojas (rojo, verde, azul).

## Cómo funciona
- **Forma (shape):** un conjunto de imágenes en grises es un arreglo `(n_imágenes, alto, ancho)`, p. ej.
  `(60000, 28, 28)`. A color: `(n, alto, ancho, 3)`. A estos arreglos de varias dimensiones se les llama **tensores**.
- **Tipo:** suelen venir como `uint8` (enteros 0–255). Para la red se pasan a `float32`.
- **Normalizar:** dividir entre 255 → valores 0–1. Es la [[normalizacion-min-max]] con mínimo y máximo teóricos (0 y 255),
  por lo que no se aprende nada de los datos y no hay [[fuga-de-informacion]].
- **Aplanar (flatten):** una red densa ([[mlp]]) recibe vectores, así que cada imagen 28 × 28 se convierte en un vector de
  **784** valores con `reshape(-1, 784)`. Cada píxel pasa a ser una [[caracteristicas-y-etiqueta|característica]].
- Las imágenes **no tienen valores faltantes** ni variables categóricas: el preprocesamiento es mucho más simple que en
  datos tabulares.

## Lo que se pierde al aplanar
Al aplanar, la red ya no sabe qué píxeles son vecinos: el píxel (0, 0) y el (0, 1) son dos columnas cualquiera. Si se
desplaza la prenda unos píxeles, para la red es una imagen totalmente distinta. Las [[cnn|CNN]] resuelven esto mirando
vecindarios con filtros.

## Imágenes a color
- Tres canales (rojo, verde, azul): forma `(n, alto, ancho, 3)`. Cada píxel son 3 números 0–255.
- Una imagen 32 × 32 × 3 tiene **3 072** valores (4 veces una de 28 × 28 en grises).
- Cada librería ordena los ejes a su manera → [[orden-de-ejes-nchw-nhwc]].
- Se pueden explorar **por canal**: media, desviación e histograma de cada color; y la imagen promedio por clase revela
  sesgos de fondo (en CIFAR-10 aviones y barcos son azulados por el cielo y el agua).
- Para una [[cnn]] **no se aplanan**: las convoluciones necesitan la estructura 2D.

## Ejemplo
Práctica 4: CIFAR-10 y SVHN, `(N, 32, 32, 3)` `uint8` → `float32` 0–1 sin aplanar. SVHN viene de `torchvision` como
`(N, 3, 32, 32)` y se transpone. CIFAR-10 tiene desviación ≈ 63 por canal (colores vivos); SVHN ≈ 50 (fotos grises y
apagadas).

Práctica 3 (Fashion-MNIST): 70 000 imágenes 28 × 28 `uint8` → vectores de 784 `float32` entre 0 y 1. Cerca de la mitad de
los píxeles son fondo negro (0).

## Errores comunes
- Olvidar convertir a `float` antes de dividir (en algunas librerías `uint8 / 255` trunca).
- Normalizar entrenamiento y prueba de forma distinta.
- Mostrar una imagen aplanada sin volver a darle forma 28 × 28 (`reshape(28, 28)`).

## Relacionado
[[normalizacion-min-max]] · [[cnn]] · [[mlp]] · [[caracteristicas-y-etiqueta]] · [[clasificacion]] · [[orden-de-ejes-nchw-nhwc]] · [[convolucion]]

## Aparece en
- [[practica3/GUIA_DUMMIES|Práctica 3]] — aplanado y normalización de Fashion-MNIST.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — imágenes a color 32 × 32 × 3 (CIFAR-10 y SVHN) sin aplanar; exploración por canal.
