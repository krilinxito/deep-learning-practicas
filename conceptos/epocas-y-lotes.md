---
titulo: Épocas y lotes (epochs y batches)
aliases: [Época, Epoch, Lote, Batch, Mini-batch, batch_size, Iteración, Paso de entrenamiento]
tags: [deep-learning, entrenamiento]
categoria: deep-learning
practicas: [practica2, practica3, practica4, practica5]
---

# Épocas y lotes

## En una frase
Una **época** es una pasada completa por todos los datos de entrenamiento; un **lote** es el grupito de ejemplos con el
que se calcula **una** actualización de los pesos.

## Intuición
Estudiar un libro de 50 000 páginas: no relees el libro entero antes de corregir lo que entendiste (demasiado lento) ni
corriges después de cada página (demasiado nervioso). Lees de 128 en 128 páginas, corriges, y sigues. Terminar el libro
es una época; repasarlo 20 veces son 20 épocas.

## Cómo funciona
- **Pasos por época** = `ceil(n_ejemplos / batch_size)`. Con 50 000 imágenes y lotes de 128 → 391 actualizaciones por
  época; 20 épocas → 7 820 actualizaciones.
- En cada lote: predicción → [[funcion-de-perdida|pérdida]] promedio del lote → gradiente → paso del
  [[optimizador-adam|optimizador]]. Es el [[descenso-del-gradiente]] **por mini-lotes**.
- Al empezar cada época los datos se **barajan** (`shuffle=True`) para que los lotes no salgan siempre iguales.

| Tamaño de lote | Efecto |
|---|---|
| Pequeño (8–32) | Gradiente ruidoso (a veces ayuda a generalizar), muchas actualizaciones, más lento por época |
| Mediano (64–256) | Equilibrio habitual |
| Grande (1000+) | Gradiente estable, aprovecha GPU, puede generalizar algo peor y necesita ajustar la tasa de aprendizaje |

**¿Cuántas épocas?** Hasta que la pérdida de **validación** deja de bajar. Más allá, la red empieza a memorizar
([[sobreajuste]]) → [[early-stopping]].

## Ejemplo
- Práctica 2: `MLPClassifier` usaba lotes de `min(200, n)` y paraba solo (157 épocas).
- Práctica 3: 20 épocas, lotes de 128 → 391 pasos por época tanto en Keras (`epochs=20, batch_size=128`) como en
  PyTorch (`DataLoader(batch_size=128, shuffle=True)` dentro de un `for` de 20 vueltas).

## Errores comunes
- Confundir época con iteración (paso): Keras muestra `391/391` = pasos de la época actual.
- Elegir el número de épocas mirando la prueba: eso se hace con el [[conjunto-de-validacion]].

## Relacionado
[[descenso-del-gradiente]] · [[optimizador-adam]] · [[curvas-de-aprendizaje]] · [[early-stopping]] · [[pytorch]] ·
[[tensorflow-keras]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — `max_iter` y criterio de parada del `MLPClassifier`.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — `EPOCAS = 20`, `TAMANO_LOTE = 128`.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — 15 épocas, lotes de 128; predicción por partes de 1 000 imágenes para no agotar la memoria.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — lotes de 128; en PyTorch los datos se suben una vez a la GPU y se recortan los lotes ahí (sin DataLoader).
