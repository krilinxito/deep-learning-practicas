---
titulo: Red neuronal recurrente (RNN)
aliases: [RNN, Red recurrente, SimpleRNN, nn.RNN, Estado oculto, Hidden state, Recurrent neural network]
tags: [deep-learning, arquitecturas, secuencias]
categoria: deep-learning
practicas: [practica5, practica6]
---

# Red neuronal recurrente (RNN)

## En una frase
Una [[red-neuronal]] que procesa una **secuencia paso a paso** y lleva una “memoria” (el **estado oculto**) que se
actualiza en cada paso con la entrada nueva y el estado anterior.

## Intuición
Leer una frase palabra por palabra: no la entiendes mirando cada palabra por separado, sino acumulando lo que llevas
leído. La RNN hace lo mismo: después de leer la última palabra (o la última hora de una serie), su estado oculto es un
resumen de toda la secuencia, y con él decide.

## Cómo funciona
En cada paso *t*, con entrada $x_t$ y estado anterior $h_{t-1}$:

$$h_t = \tanh(W_x\, x_t + W_h\, h_{t-1} + b)$$

- **Los mismos pesos** $W_x$, $W_h$ en todos los pasos (como el [[kernel-filtro|kernel]] de una CNN se comparte en el
  espacio, aquí se comparten en el **tiempo**). Por eso sirve para secuencias de cualquier largo.
- Para clasificar o predecir un valor se usa el **último estado** $h_T$ → capa densa de salida.
- Parámetros con *n* entradas y *u* unidades: $u\,(n + u) + u$ (Keras) — PyTorch agrega un segundo sesgo: $+u$.
- Se entrena con **retropropagación a través del tiempo** (BPTT): la red se “desenrolla” en T copias y el gradiente viaja
  hacia atrás por todos los pasos → de ahí el problema del [[gradiente-desvaneciente]].

| Familia | Celda | Memoria larga |
|---|---|---|
| RNN simple | Una `tanh` | Mala (gradiente desvaneciente) |
| [[lstm]] | 3 compuertas + celda de memoria | Buena |
| [[gru]] | 2 compuertas | Buena, con menos parámetros |

| Keras | PyTorch |
|---|---|
| `layers.SimpleRNN(64)` → devuelve el último estado | `nn.RNN(entradas, 64, batch_first=True)` → devuelve **todos** los estados; se toma `salida[:, -1, :]` |

## Ejemplo
Práctica 5, misma capa (64 unidades) en los tres datasets:

| | RNN simple | LSTM | GRU |
|---|---|---|---|
| Jena (RMSE °C, 48 pasos) | 1.71–1.79 | 1.64–1.73 | **1.61–1.63** |
| IMDB (accuracy, 250 pasos) | 0.80–0.83 | **0.86** | **0.86** |

Con 48 pasos la RNN simple casi alcanza a las otras; con 250 se queda claramente atrás.

## Errores comunes
- En PyTorch olvidar `batch_first=True` (por defecto espera `(pasos, lote, variables)`).
- Usar la salida de **todos** los pasos en vez de la del último para clasificar.
- Secuencias rellenadas con ceros **al final**: el último estado “lee” solo relleno → [[padding-de-secuencias]].
- No recortar el gradiente: las RNN pueden tener gradientes explosivos.

## Relacionado
[[lstm]] · [[gru]] · [[gradiente-desvaneciente]] · [[series-de-tiempo]] · [[embeddings]] · [[mfcc]] ·
[[funciones-de-activacion]] · [[red-neuronal]] · [[cnn]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — RNN simple, LSTM y GRU sobre series de tiempo, texto y sonido, en Keras y PyTorch.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — Seq2Seq con GRU y BiLSTM como “generación RNN” frente a los Transformers.
