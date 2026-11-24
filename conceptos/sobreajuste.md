---
titulo: Sobreajuste (overfitting)
aliases: [Overfitting, Sobreentrenamiento, Memorizar]
tags: [fundamentos, evaluacion]
categoria: fundamentos
practicas: [practica1, practica2, practica3, practica4, practica5, practica6]
---

# Sobreajuste (overfitting)

## En una frase
El modelo **memoriza** los datos de entrenamiento (incluido su ruido) en lugar de aprender el patrón general, y falla con
datos nuevos.

## Intuición
El alumno que se aprende de memoria las respuestas de la guía: perfecto en la guía, reprobado en el examen.

## Señales
- Error de entrenamiento muy bajo, error de prueba/validación alto.
- En una red, la curva de pérdida de validación empieza a **subir** mientras la de entrenamiento sigue bajando.

## Causas típicas
- Pocos datos para un modelo muy grande (muchas neuronas/capas).
- Columnas identificadoras (IDs, nombres) que permiten “reconocer” cada fila.
- Entrenar demasiadas épocas.

## Soluciones (se verán con redes)
Más datos, quitar columnas inútiles, *dropout*, regularización L2, *early stopping*, modelos más pequeños.

## Ejemplo con curvas (Práctica 3)
Red 256-128 sin Dropout: exactitud de entrenamiento 0.927 vs validación 0.893, y la pérdida de validación toca fondo en
la época 7 (0.308) y sube a 0.352 en la 20. Con [[dropout]] 0.3: 0.917 vs 0.896 y la pérdida de validación se mantiene en
≈ 0.29–0.30. Ver [[curvas-de-aprendizaje]] y [[early-stopping]].

## Relacionado
[[train-test-split]] · [[fuga-de-informacion]] · [[mlp]] · [[red-neuronal]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — razón para eliminar `Num` y `Name`.
- [[practica2/GUIA_DUMMIES|Práctica 2]] — F1 de entrenamiento 1.0 vs ~0.75 en validación cruzada.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — sin Dropout la pérdida de validación sube desde la época 5–7; con Dropout la brecha baja de 3.4 a 2 puntos.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — CNN sin Dropout: brecha de 15.6 puntos y val_loss 0.79 → 1.02.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — IMDB (embedding de 1.28 M parámetros) e ICBHI (memoriza pacientes) sobreajustan en pocas épocas.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — brecha grande entre pérdida de entrenamiento y validación en traducción (muchas traducciones posibles).
