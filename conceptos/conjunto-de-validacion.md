---
titulo: Conjunto de validación (hold-out)
aliases: [Validación, Validation set, Hold-out, validation_data, validation_split, Entrenamiento / validación / prueba]
tags: [fundamentos, evaluacion]
categoria: fundamentos
practicas: [practica3, practica4, practica5, practica6, practica7]
---

# Conjunto de validación (hold-out)

## En una frase
Una parte de los datos de entrenamiento que se aparta para **tomar decisiones** (épocas, arquitectura, hiperparámetros)
sin tocar el conjunto de prueba.

## Intuición
- **Entrenamiento** = los ejercicios de la guía.
- **Validación** = los exámenes de práctica: sirven para decidir cuánto más estudiar y con qué método.
- **Prueba** = el examen final: se rinde una sola vez.

Si usas el examen final para decidir cómo estudiar, la nota final ya no mide lo que sabes.

## Cómo funciona
```
Datos ─┬─ entrenamiento (≈ 70–80 %) → ajustar pesos
       ├─ validación    (≈ 10–15 %) → vigilar sobreajuste, elegir modelo
       └─ prueba        (≈ 10–15 %) → estimación final, una sola vez
```
- En Keras: `fit(..., validation_data=(X_val, y_val))` mide la validación al final de cada época; también existe
  `validation_split=0.2`, que toma el último 20 % (¡sin barajar ni estratificar!).
- En PyTorch se programa: un `DataLoader` de validación y una función de evaluación con `model.eval()`.
- Estratificar la separación (`stratify=y`) mantiene la proporción de clases.

**Hold-out vs [[validacion-cruzada]]:**
| | Hold-out (una partición) | Validación cruzada (k particiones) |
|---|---|---|
| Costo | 1 entrenamiento | k entrenamientos |
| Estabilidad | Buena si la validación es grande | Mejor con pocos datos |
| Uso típico | Deep Learning con muchos datos | Datasets pequeños (Práctica 2: 640 filas) |

## Ejemplo
Práctica 3: 60 000 imágenes de entrenamiento → 50 000 entrenamiento + 10 000 validación (estratificado, 1 000 por clase);
las 10 000 de prueba no se usan hasta el final. Con 10 000 ejemplos y ~90 % de acierto, la incertidumbre de la estimación es
≈ ±0.3 puntos, suficiente sin validación cruzada. Resultado: validación 0.896, prueba 0.883 (la validación, usada para
decidir, quedó algo optimista).

## Errores comunes
- Usar la prueba como validación (elegir épocas o arquitectura mirándola) → la cifra final queda inflada.
- Aplicar escaladores ajustados con validación + entrenamiento → [[fuga-de-informacion]].
- `validation_split` de Keras con datos ordenados por clase: la validación quedaría con una sola clase.

## Relacionado
[[train-test-split]] · [[validacion-cruzada]] · [[curvas-de-aprendizaje]] · [[early-stopping]] · [[sobreajuste]]

## Aparece en
- [[practica3/GUIA_DUMMIES|Práctica 3]] — validación de 10 000 imágenes para curvas y comparación de arquitecturas.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — hold-out en dos datasets; la prueba confirmó la validación con diferencias ≤ 0.5 puntos.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — validación para early stopping en los 18 modelos; en ICBHI su distribución distinta confundió la primera ejecución.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — validación de SNLI (oficial) y 10 % de las frases inglesas en Tatoeba.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — CIFAR-10 (5 000), ECG5000 (15 %), PubMed (dev oficial) y Adult (15 %, para el early stopping de XGBoost).
