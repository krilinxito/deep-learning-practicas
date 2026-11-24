---
titulo: Convolución 2D
aliases: [Convolución, Conv2D, nn.Conv2d, tf.nn.conv2d, Capa convolucional, Correlación cruzada, Cross-correlation]
tags: [deep-learning, imagenes, cnn]
categoria: deep-learning
practicas: [practica4]
---

# Convolución 2D

## En una frase
Operación que desliza un [[kernel-filtro|kernel]] pequeño sobre la imagen y, en cada posición, multiplica elemento a
elemento, suma, agrega un sesgo y aplica una activación; el resultado es un [[mapa-de-caracteristicas]].

## Intuición
Una plantilla de 3 × 3 que se va apoyando sobre cada trocito de la imagen y pregunta “¿te pareces a mí?”. Donde el trocito
se parece a la plantilla sale un número grande; donde no, pequeño o negativo. Como **la misma plantilla** se usa en toda
la imagen, un patrón (un borde, una esquina) se detecta esté donde esté.

## Cómo funciona
Para cada posición (fila *f*, columna *c*) de la salida:

$$\text{salida}[f, c] = \text{ReLU}\left(\sum_{i}\sum_{j} \text{imagen}[f+i,\ c+j] \cdot \text{kernel}[i, j] + b\right)$$

1. **Multiplicación elemento a elemento** de la ventana por el kernel.
2. **Suma** de los 9 productos (kernel 3 × 3).
3. **+ sesgo** *b* y **activación** ([[funciones-de-activacion|ReLU]]).

- Con imagen a color, el kernel tiene **profundidad 3** (3 × 3 × 3 = 27 pesos) y suma sobre los tres canales.
- Una capa con 32 filtros produce 32 mapas. Parámetros = (alto · ancho · canales_entrada + 1) · filtros.
  Ej.: `Conv2D(32, 3)` sobre RGB → (3 · 3 · 3 + 1) · 32 = **896**.
- El tamaño de salida depende del [[padding-y-stride|padding y el stride]].
- **Detalle técnico:** las librerías calculan en realidad una **correlación cruzada** (no voltean el kernel como la
  convolución matemática). Como el kernel se aprende, da igual.

| | Capa densa ([[mlp]]) | Capa convolucional |
|---|---|---|
| Conexiones | Cada neurona con **todos** los píxeles | Cada salida solo con una **ventana** de vecinos |
| Pesos | Distintos para cada píxel | **Compartidos**: el mismo kernel en toda la imagen |
| Parámetros (entrada 32×32×3 → 32 salidas) | 3 072 · 32 + 32 = 98 336 | 896 |
| Sabe qué píxeles son vecinos | No (imagen aplanada) | Sí |

## Ejemplo
Práctica 4, Fase 2: imagen 6 × 6 con una banda diagonal clara, kernel de bordes verticales
(tres filas `1 0 −1`), sesgo −2. Posición (0, 0): (9 + 8 + 7) − (1 + 2 + 9) = 12 → + (−2) = 10 → ReLU = 10. El
mapa 4 × 4 resultante es idéntico (diferencia 0) al de `tf.nn.conv2d` y `nn.Conv2d`.

## Errores comunes
- Confundir el orden de ejes del kernel entre librerías → [[orden-de-ejes-nchw-nhwc]].
- Olvidar el sesgo al calcular a mano o al contar parámetros.
- Creer que la convolución reduce siempre el tamaño: con `padding="same"` no lo hace.

## Relacionado
[[kernel-filtro]] · [[mapa-de-caracteristicas]] · [[max-pooling]] · [[padding-y-stride]] · [[cnn]] · [[funciones-de-activacion]]

## Aparece en
- [[practica4/GUIA_DUMMIES|Práctica 4]] — convolución manual paso a paso y comparación con TensorFlow y PyTorch.
