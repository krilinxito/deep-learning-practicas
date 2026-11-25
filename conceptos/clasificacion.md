---
titulo: Clasificación
aliases: [Classification, Clasificación binaria, Clasificación multiclase, Softmax multiclase]
tags: [fundamentos, machine-learning]
categoria: fundamentos
practicas: [practica1, practica2, practica3, practica4, practica5, practica7]
---

# Clasificación

## En una frase
Tarea de [[aprendizaje-supervisado]] donde la etiqueta es una **categoría** (una clase de un conjunto finito).

## Intuición
El modelo responde preguntas del tipo “¿a qué cajón pertenece esto?”: spam/no spam, perro/gato/pájaro, legendario/no legendario.

## Cómo funciona
- **Binaria:** 2 clases. La red termina en 1 neurona con [[funciones-de-activacion|sigmoide]] que da una probabilidad entre 0 y 1;
  si es > 0.5 se dice “clase 1”. Por eso la etiqueta se codifica como **0/1**.
- **Multiclase:** más de 2 clases. La red termina en tantas neuronas como clases, con **softmax** (probabilidades que suman 1).
  La etiqueta se codifica con [[one-hot-encoding]].

## Ejemplo
- `Legendary` (True/False) → binaria. Es la elegida en la Práctica 1.
- `Type1` (18 tipos) → multiclase. Candidata alternativa.

## Errores comunes
- Medir solo con *accuracy* cuando hay [[desbalance-de-clases]]: con 92 % de no legendarios, un modelo que siempre dice “no”
  tiene 92 % de accuracy y no sirve para nada. Mejor usar precisión, recall, F1.

## Ejemplo multiclase (Práctica 3)
Fashion-MNIST: 10 clases (Camiseta, Pantalón, …, Botín). La red termina en `Dense(10, activation="softmax")` y la
predicción es la clase con mayor probabilidad (`argmax`). Con clases balanceadas el azar acierta 10 %, así que la
*accuracy* sí es informativa; aun así se miran las métricas **por clase** (macro) para ver cuáles fallan.

## Relacionado
[[regresion]] · [[aprendizaje-supervisado]] · [[desbalance-de-clases]] · [[one-hot-encoding]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — `MLPClassifier` para predecir `Legendary`.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — clasificación **multiclase** (10 prendas) con salida softmax.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — dos problemas multiclase de 10 clases: objetos (CIFAR-10) y dígitos (SVHN).
- [[practica5/GUIA_DUMMIES|Práctica 5]] — binaria de sentimiento (IMDB) y multiclase de sonidos respiratorios (ICBHI).
- [[practica7/GUIA_DUMMIES|Práctica 7]] — cuatro dominios: 10 clases (CIFAR-10), 5 (ECG5000, PubMed RCT) y binaria (Adult).
