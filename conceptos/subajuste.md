---
titulo: Subajuste (underfitting)
aliases: [Underfitting, Modelo demasiado simple]
tags: [fundamentos, evaluacion]
categoria: fundamentos
practicas: [practica2, practica3, practica4]
---

# Subajuste (underfitting)

## En una frase
El modelo es **demasiado simple** (o está demasiado restringido) y no logra aprender ni siquiera los datos de
entrenamiento.

## Intuición
El alumno que estudió solo el índice del libro: le va mal en la guía **y** en el examen. Es lo opuesto al
[[sobreajuste]].

## Señales
| | Entrenamiento | Validación |
|---|---|---|
| Subajuste | bajo | bajo (parecido) |
| Buen ajuste | alto | alto (cercano) |
| [[sobreajuste|Sobreajuste]] | muy alto | claramente menor |

## Causas típicas
- Red con muy pocas neuronas o capas.
- Regularización demasiado fuerte ([[regularizacion-l2|alpha]] grande).
- Pocas épocas o tasa de aprendizaje inadecuada.
- Faltan variables informativas (p. ej. quitar las categóricas).

## Soluciones
Más capacidad (neuronas/capas), menos regularización, más épocas, mejores características.

## Ejemplo
Práctica 2, en `GridSearchCV`: una capa de 10 neuronas con `alpha=1.0` y `lr=0.001` → F1 entrenamiento 0.87, validación
0.63. Ni siquiera aprende el entrenamiento y es la peor combinación.

## Relacionado
[[sobreajuste]] · [[regularizacion-l2]] · [[grid-search]] · [[mlp]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — combinaciones con regularización fuerte.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — la red de una sola capa de 64 neuronas tiene la peor validación (0.892): le falta capacidad.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — DNN densa en CIFAR-10: 43.7 % en entrenamiento y 41.5 % en validación.
