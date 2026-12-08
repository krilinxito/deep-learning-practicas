---
titulo: Red neuronal convolucional (CNN)
aliases: [CNN, ConvNet, Red convolucional, Conv2D, Sequential CNN]
tags: [deep-learning, arquitecturas, imagenes]
categoria: deep-learning
practicas: [practica1, practica3, practica4, practica7]
---

# Red neuronal convolucional (CNN)

## En una frase
Una [[red-neuronal]] especializada en **imágenes**: en lugar de conectar todo con todo como un [[mlp]], usa pequeños
[[kernel-filtro|filtros]] que recorren la imagen buscando patrones (bordes, texturas, formas) y luego decide con unas pocas
capas densas.

## Intuición
Una lupa que pasas por toda la foto: la misma lupa detecta “bordes verticales” en cualquier parte de la imagen. Las capas
se apilan: la primera ve bordes y colores, la segunda combina bordes en esquinas y texturas, la tercera en partes de
objetos. Entre capa y capa el [[max-pooling]] achica la imagen, así cada capa siguiente “ve” una zona más grande.

## Cómo funciona
Estructura típica (la de la Práctica 4):

```
Entrada 32×32×3
  [Conv 3×3 + ReLU → MaxPool 2×2 → Dropout] × 3    (32 → 64 → 128 filtros; 32 → 16 → 8 → 4 píxeles)
  Flatten (4·4·128 = 2 048)
  Dense 128 + ReLU → Dropout 0.5
  Dense 10 + Softmax
```

| Pieza | Qué hace | Nota |
|---|---|---|
| [[convolucion|Conv2D]] | Aplica N kernels → N [[mapa-de-caracteristicas|mapas]] | Pesos **compartidos**: pocos parámetros |
| ReLU | Deja pasar solo las detecciones positivas | → [[funciones-de-activacion]] |
| [[max-pooling|MaxPooling]] | Reduce a la mitad quedándose con el máximo | Sin parámetros |
| [[dropout|Dropout]] | Apaga al azar mapas / neuronas en entrenamiento | 0.25 tras convoluciones, 0.5 en la densa |
| Flatten | Convierte los mapas finales en un vector | Recién aquí se “aplana” |
| Dense + Softmax | Decide la clase | Concentra la mayoría de parámetros |

- **Más filtros a medida que la imagen se achica:** se pierde resolución pero se ganan tipos de patrones.
- **Pocos parámetros:** las tres convoluciones de la Práctica 4 suman 93 248; la capa densa sola 262 272.
- En Keras: `layers.Conv2D(32, 3, padding="same", activation="relu")`. En PyTorch: `nn.Conv2d(3, 32, 3, padding=1)` y hay que
  calcular a mano la entrada del `nn.Linear` → [[padding-y-stride]], [[orden-de-ejes-nchw-nhwc]].

## Ejemplo
Práctica 4 (356 810 parámetros, 15 épocas, CPU):

| | CIFAR-10 (prueba) | SVHN (prueba) |
|---|---|---|
| Keras | 0.747 | 0.918 |
| PyTorch | 0.740 | 0.907 |

Comparación en CIFAR-10 (validación):

| Modelo | Parámetros | Acc. val | Diagnóstico |
|---|---|---|---|
| DNN densa (como la Práctica 3) | 820 874 | 0.415 | [[subajuste]] |
| CNN sin Dropout | 356 810 | 0.718 | [[sobreajuste]] (brecha 15.6 puntos) |
| CNN con Dropout | 356 810 | 0.742 | Brecha 5.9 puntos |

Con 2.3 veces menos parámetros la CNN gana 33 puntos a la DNN: en fotos reales, respetar la vecindad de los píxeles es
lo que importa.

## Por qué hace falta (visto en la Práctica 3)
La DNN densa aplana cada imagen y pierde qué píxeles son vecinos. En Fashion-MNIST (prendas centradas en fondo negro) aún
llegaba a ≈ 89 %; en CIFAR-10 (objetos en cualquier posición, a color y con fondo) se hunde al 41 %.

## Errores comunes
- Aplanar la imagen antes de las convoluciones (se pierde todo lo que aportan).
- Demasiados poolings para imágenes pequeñas (32 × 32 aguanta 3–4).
- No regularizar: la capa densa tras el Flatten memoriza enseguida → [[dropout]], [[aumento-de-datos]].
- Entrenar desde cero con pocas imágenes por clase en vez de usar [[transfer-learning]].

## Relacionado
[[convolucion]] · [[kernel-filtro]] · [[max-pooling]] · [[mapa-de-caracteristicas]] · [[padding-y-stride]] ·
[[orden-de-ejes-nchw-nhwc]] · [[red-neuronal]] · [[mlp]] · [[dropout]] · [[aumento-de-datos]] · [[transfer-learning]] ·
[[normalizacion-min-max]] · [[imagenes-como-datos]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — mencionada como extensión (sprites de Pokémon).
- [[practica3/GUIA_DUMMIES|Práctica 3]] — propuesta como siguiente paso: la DNN densa se estanca cerca del 90 % en Fashion-MNIST.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — CNN de 3 bloques en Keras y PyTorch sobre CIFAR-10 y SVHN; comparación con la DNN.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — CNN de 3 bloques con [[batch-normalization|BatchNorm]] y *global average pooling* en CIFAR-10, explicada con [[grad-cam]] y prueba de “tapar el centro”.
