---
titulo: División entrenamiento / prueba
aliases: [Train test split, Conjunto de entrenamiento, Conjunto de prueba, Estratificación, train_test_split]
tags: [fundamentos, evaluacion]
categoria: fundamentos
practicas: [practica1, practica2, practica3, practica4, practica5, practica7]
---

# División entrenamiento / prueba

## En una frase
Separar los datos en una parte para **aprender** (entrenamiento) y otra, que el modelo nunca ve, para **evaluar** (prueba).

## Intuición
Si un profesor pone en el examen exactamente los mismos ejercicios de la tarea, no sabe si aprendiste o memorizaste. El
conjunto de prueba son “ejercicios nuevos”.

## Cómo funciona
- Se reserva típicamente 20–30 % de las filas para prueba (`test_size=0.2`).
- Se mezclan al azar con una **semilla** (`random_state=42`) para que el resultado sea reproducible.
- **Estratificar** (`stratify=y`) asegura que la proporción de cada clase sea igual en ambos conjuntos. Es clave con
  [[desbalance-de-clases]].
- En Deep Learning se suele hacer una tercera división: **validación**, para ajustar hiperparámetros y decidir cuándo parar.

## Ejemplo
Práctica 1: 800 filas → 640 entrenamiento + 160 prueba, ambos con 8.12 % de legendarios gracias a la estratificación.

## Errores comunes
- Calcular la media/desviación para estandarizar con **todos** los datos antes de dividir → [[fuga-de-informacion]].
- No estratificar con clases desbalanceadas: la prueba podría quedarse sin legendarios.

## Relacionado
[[fuga-de-informacion]] · [[fit-y-transform]] · [[desbalance-de-clases]] · [[sobreajuste]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — división estratificada 640 / 160 antes de la validación cruzada.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — 50 000 entrenamiento / 10 000 validación (estratificado) + 10 000 de prueba que ya venían separadas.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — validación del 10 % estratificada (CIFAR-10 45 000 / 5 000; SVHN 65 931 / 7 326).
- [[practica5/GUIA_DUMMIES|Práctica 5]] — división cronológica en Jena, estratificada en IMDB y por paciente en ICBHI.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — divisiones estratificadas en CIFAR-10, ECG5000 (70/15/15) y Adult.
