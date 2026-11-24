---
titulo: Búsqueda de hiperparámetros (GridSearchCV)
aliases: [GridSearchCV, Grid search, Búsqueda en rejilla, Hiperparámetros, Tuning]
tags: [fundamentos, evaluacion]
categoria: fundamentos
practicas: [practica2]
---

# Búsqueda de hiperparámetros (GridSearchCV)

## En una frase
Probar **todas las combinaciones** de una lista de hiperparámetros, evaluar cada una con [[validacion-cruzada]] y quedarse
con la mejor.

## Intuición
**Parámetros** son lo que la red aprende sola (pesos). **Hiperparámetros** son las perillas que tú decides antes de
entrenar (cuántas neuronas, qué tan grande el paso, cuánta regularización). GridSearch gira todas las perillas en todas
las posiciones y anota cuál sonó mejor.

## Cómo funciona
```python
parametros = {
    "red__hidden_layer_sizes": [(10,), (25,), (50, 25), (100, 50)],
    "red__learning_rate_init": [0.001, 0.01],
    "red__alpha": [0.0001, 0.01, 1.0],
}
busqueda = GridSearchCV(modelo, parametros, cv=validacion, scoring="f1", return_train_score=True)
busqueda.fit(X_train, y_train)
```
- Combinaciones = producto de las listas: 4 × 2 × 3 = 24; con 5 pliegues → 120 entrenamientos.
- Con un [[pipeline]], los nombres son `paso__parametro`.
- `best_params_`: la mejor combinación. `best_score_`: su puntaje medio.
- `best_estimator_`: el pipeline con esa combinación **reentrenado con todo el entrenamiento**, listo para predecir.
- `cv_results_`: tabla con media, desviación y ranking de cada combinación (`mean_test_score` es en realidad el puntaje de
  **validación**). Con `return_train_score=True` también da el de entrenamiento → sirve para ver [[sobreajuste]].

## Ejemplo
Práctica 2: mejor combinación = `(25,)`, `learning_rate_init=0.001`, `alpha=0.01` → F1 0.760 ± 0.036, frente a 0.699 de la
red `(50, 25)` por defecto.

## Errores comunes
- Rejillas enormes: el tiempo crece multiplicando. Alternativa: `RandomizedSearchCV`.
- Elegir con `accuracy` cuando hay [[desbalance-de-clases]]: usar F1 u otra métrica adecuada.
- Reportar `best_score_` como rendimiento final: está algo inflado porque se eligió mirando esos mismos pliegues. El
  rendimiento final se mide en el conjunto de prueba.

## Relacionado
[[validacion-cruzada]] · [[pipeline]] · [[regularizacion-l2]] · [[optimizador-adam]] · [[mlp]] · [[subajuste]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — 24 combinaciones de tamaño de red, tasa de aprendizaje y `alpha`.
