---
titulo: GRU (Gated Recurrent Unit)
aliases: [GRU, Gated Recurrent Unit, layers.GRU, nn.GRU, Compuerta de reinicio, Compuerta de actualización]
tags: [deep-learning, arquitecturas, secuencias]
categoria: deep-learning
practicas: [practica5, practica6]
---

# GRU

## En una frase
Una versión simplificada de la [[lstm]]: dos compuertas (actualización y reinicio) y sin celda de memoria separada, con
un 25 % menos de parámetros y rendimiento similar.

## Intuición
La LSTM tiene un cuaderno aparte y tres compuertas; la GRU usa directamente el estado oculto como memoria y decide con
una sola compuerta “cuánto actualizo y cuánto conservo” (si conserva el 100 %, el recuerdo pasa intacto).

## Cómo funciona
$$z_t = \sigma(W_z[x_t, h_{t-1}]) \quad r_t = \sigma(W_r[x_t, h_{t-1}])$$
$$\tilde h_t = \tanh(W_h[x_t,\ r_t \odot h_{t-1}]) \qquad h_t = (1 - z_t)\odot h_{t-1} + z_t \odot \tilde h_t$$

- $z_t$ (**actualización**): mezcla entre el estado viejo y el candidato nuevo.
- $r_t$ (**reinicio**): cuánto del pasado usar para calcular el candidato.
- Parámetros: 3 bloques en vez de 4. Con 19 entradas y 64 unidades → 16 385 (Keras) frente a 21 569 de la LSTM.
- Keras usa por defecto `reset_after=True`, la misma variante que PyTorch y cuDNN: **mismo número de parámetros** en los
  dos frameworks.

## Ejemplo
Práctica 5: **mejor modelo en Jena** (RMSE 1.61 °C en PyTorch, 1.63 en Keras) y empate con la LSTM en IMDB (0.857 / 0.856)
con un 24 % menos de parámetros.

## Errores comunes
- Comparar parámetros de GRU entre librerías con `reset_after=False` (versión antigua de Keras): no coinciden.
- Elegir LSTM “por defecto”: en problemas medianos conviene probar GRU primero, por ser más barata.

## Relacionado
[[red-neuronal-recurrente]] · [[lstm]] · [[gradiente-desvaneciente]] · [[series-de-tiempo]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — GRU de 64 unidades; la mejor en la serie de tiempo.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — encoder y decoder del Seq2Seq de traducción (con y sin atención).
