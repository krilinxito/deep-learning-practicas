---
titulo: Red neuronal
aliases: [Neural network, Red neuronal artificial, RNA, ANN, Neurona artificial, Perceptrón, DNN]
tags: [deep-learning, fundamentos]
categoria: deep-learning
practicas: [practica1, practica2, practica3, practica4, practica5]
---

# Red neuronal artificial

## En una frase
Un modelo formado por muchas **neuronas** simples conectadas en capas, que aprende ajustando los **pesos** de sus conexiones.

## Intuición
Cada neurona es un pequeño “votante”: mira las entradas, le da más importancia a unas que a otras (pesos), suma y decide qué
tan fuerte “se activa”. Muchas neuronas en capas pueden aprender patrones muy complejos.

## Una neurona
$$\text{salida} = f\left(w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b\right)$$
- $x_i$: entradas (columnas del dataset ya preprocesadas).
- $w_i$: **pesos** (lo que se aprende).
- $b$: **sesgo** (*bias*), desplaza la decisión.
- $f$: [[funciones-de-activacion|función de activación]], introduce no linealidad.

La neurona más simple (una sola, activación escalón) es el **perceptrón** de Rosenblatt (1958).

## Cómo aprende
1. **Propagación hacia adelante:** las entradas atraviesan las capas y sale una predicción.
2. **Pérdida:** se mide el error contra la etiqueta.
3. **Retropropagación (backpropagation):** se calcula cuánto contribuyó cada peso al error (derivadas, regla de la cadena).
4. **Actualización:** se mueven los pesos en la dirección que reduce el error → [[descenso-del-gradiente]].

## Qué exige de los datos (→ preprocesamiento)
- **Todo numérico** → [[one-hot-encoding]].
- **Sin NaN** → [[valores-faltantes]].
- **Escalas comparables** → [[estandarizacion-z-score]].

## Tipos que veremos
- [[mlp]] — datos tabulares.
- [[cnn]] — imágenes.
- RNN / LSTM / Transformers — secuencias, texto, series de tiempo.

## Relacionado
[[mlp]] · [[funciones-de-activacion]] · [[descenso-del-gradiente]] · [[cnn]] · [[sobreajuste]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — destino final de los datos preprocesados.
- [[practica2/GUIA_DUMMIES|Práctica 2]] — `MLPClassifier` de scikit-learn.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — DNN implementada en Keras y en PyTorch (mismo resultado, ≈ 88.5 %).
- [[practica4/GUIA_DUMMIES|Práctica 4]] — CNN en Keras y PyTorch (356 810 parámetros).
- [[practica5/GUIA_DUMMIES|Práctica 5]] — redes recurrentes (RNN simple, LSTM, GRU).
