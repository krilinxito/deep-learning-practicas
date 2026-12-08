---
titulo: LSTM (Long Short-Term Memory)
aliases: [LSTM, Long Short-Term Memory, layers.LSTM, nn.LSTM, Celda de memoria, Compuerta de olvido]
tags: [deep-learning, arquitecturas, secuencias]
categoria: deep-learning
practicas: [practica5, practica6, practica7]
---

# LSTM

## En una frase
Una [[red-neuronal-recurrente]] con una **celda de memoria** y tres **compuertas** que deciden qué olvidar, qué guardar y
qué mostrar, lo que le permite recordar información de muchos pasos atrás.

## Intuición
Una RNN simple reescribe toda su memoria en cada paso, como una pizarra que se borra un poco cada vez. La LSTM tiene
además un “cuaderno” (la celda $c_t$) donde solo se escribe o borra lo que las compuertas permiten. Si nada lo borra, el
dato viaja intacto de la palabra 3 a la palabra 240.

## Cómo funciona
Con $\sigma$ = sigmoide (0–1, “cuánto dejar pasar”):

| Compuerta | Fórmula | Rol |
|---|---|---|
| Olvido $f_t$ | $\sigma(W_f[x_t, h_{t-1}] + b_f)$ | Cuánto conservar de la celda anterior |
| Entrada $i_t$ | $\sigma(W_i[x_t, h_{t-1}] + b_i)$ | Cuánto escribir de lo nuevo |
| Candidato $\tilde c_t$ | $\tanh(W_c[x_t, h_{t-1}] + b_c)$ | Qué se escribiría |
| Salida $o_t$ | $\sigma(W_o[x_t, h_{t-1}] + b_o)$ | Cuánto mostrar |

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t \qquad h_t = o_t \odot \tanh(c_t)$$

La clave es la **suma** en $c_t$: el gradiente puede atravesar muchos pasos sin multiplicarse una y otra vez por números
pequeños → mitiga el [[gradiente-desvaneciente]].

- Parámetros: **4 veces** los de una RNN simple: $4\,[u(n+u) + u]$. Con 19 entradas y 64 unidades: 21 504 (+ la capa de
  salida = 21 569 en Keras). PyTorch tiene dos sesgos por compuerta → 256 parámetros más.
- En GPU, Keras y PyTorch usan la implementación **cuDNN** (muy rápida) si se dejan las activaciones por defecto.

## Ejemplo
Práctica 5: mejor modelo de IMDB (accuracy 0.858 Keras / 0.856 PyTorch frente a 0.80–0.83 de la RNN simple). En Jena
quedó segunda, detrás de la [[gru]].

## Errores comunes
- Usar `recurrent_dropout` en Keras: desactiva cuDNN y el entrenamiento se vuelve mucho más lento.
- Creer que la LSTM siempre gana: con secuencias cortas o pocos datos rinde igual que una [[gru]] o incluso que una RNN
  simple (en ICBHI empataron).

## Relacionado
[[red-neuronal-recurrente]] · [[gru]] · [[gradiente-desvaneciente]] · [[funciones-de-activacion]] · [[embeddings]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — LSTM de 64 unidades en Jena, IMDB e ICBHI.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — BiLSTM en SNLI → [[rnn-bidireccional]].
- [[practica7/GUIA_DUMMIES|Práctica 7]] — BiLSTM de 2 capas con atención sobre latidos ECG5000, explicada con [[gradientes-integrados]], oclusión y pesos de atención.
