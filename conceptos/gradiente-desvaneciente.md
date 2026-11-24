---
titulo: Gradiente desvaneciente y explosivo
aliases: [Vanishing gradient, Exploding gradient, Gradiente desvaneciente, Gradiente explosivo, Recorte del gradiente, Gradient clipping, clipnorm, clip_grad_norm_]
tags: [deep-learning, entrenamiento, secuencias]
categoria: deep-learning
practicas: [practica5, practica6]
---

# Gradiente desvaneciente y explosivo

## En una frase
Al retropropagar a través de muchos pasos (o capas), el gradiente se multiplica muchas veces: si los factores son < 1
**se desvanece** (los pasos lejanos no aprenden) y si son > 1 **explota** (los pesos saltan a valores enormes).

## Intuición
Un teléfono descompuesto de 250 personas: si cada una susurra un poco más bajo, al final no llega nada (desvaneciente); si
cada una grita un poco más fuerte, al final es un alarido (explosivo). En una [[red-neuronal-recurrente]] cada palabra de
la reseña es “una persona” de la cadena.

## Cómo funciona
- En una RNN simple, $\partial h_T / \partial h_1$ es un producto de T matrices (pesos recurrentes × derivada de `tanh`,
  que es ≤ 1). Con T = 250 ese producto tiende a 0: **la red no aprende de las primeras palabras**.
- **Soluciones al desvaneciente:** [[lstm]] y [[gru]] (la memoria se actualiza con sumas controladas por compuertas),
  ReLU en redes profundas, inicialización ortogonal de la matriz recurrente (la que usa Keras en `SimpleRNN`).
- **Solución al explosivo: recorte del gradiente (*gradient clipping*).** Si la norma del gradiente supera un umbral se
  reescala para que valga ese umbral; la dirección se mantiene.

| Keras | PyTorch |
|---|---|
| `keras.optimizers.Adam(..., clipnorm=1.0)` | `torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)` entre `backward()` y `step()` |

## Ejemplo
Práctica 5 (IMDB, 250 pasos): la RNN simple quedó 2.5–6 puntos por debajo de LSTM/GRU y fue la que más empeoró con
reseñas largas. En Jena (48 pasos) la diferencia fue mínima: con secuencias cortas el desvanecimiento importa poco. La RNN
simple de Keras (pesos recurrentes ortogonales) fue mejor que la de PyTorch (0.831 vs 0.796).

## Errores comunes
- Llamar a `clip_grad_norm_` después de `optimizador.step()` (ya no sirve).
- Pensar que el recorte arregla el desvaneciente: solo evita la explosión.

## Relacionado
[[red-neuronal-recurrente]] · [[lstm]] · [[gru]] · [[descenso-del-gradiente]] · [[funciones-de-activacion]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — recorte a norma 1 en todos los modelos; RNN simple vs LSTM/GRU en IMDB.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — motivación del cuello de botella del Seq2Seq y de las conexiones residuales → [[layer-norm-y-residuales]].
