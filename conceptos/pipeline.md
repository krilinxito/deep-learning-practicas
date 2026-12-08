---
titulo: Pipeline (scikit-learn)
aliases: [Pipeline, Tubería, Cadena de montaje, make_pipeline]
tags: [preprocesamiento, herramientas]
categoria: preprocesamiento
practicas: [practica2, practica7]
---

# Pipeline (scikit-learn)

## En una frase
Un objeto que **encadena** pasos de preprocesamiento y un modelo, para entrenarlos y aplicarlos juntos con un solo `fit` y
un solo `predict`.

## Intuición
Una cadena de montaje: entra materia prima (datos crudos) y cada estación hace su trabajo en orden (imputar → codificar →
escalar → red). Quien usa la fábrica no necesita saber el orden; solo mete datos y recibe predicciones.

## Cómo funciona
```python
modelo = Pipeline([
    ("preprocesamiento", preprocesador),
    ("red", MLPClassifier(...)),
])
```
- Es una lista de pasos `(nombre, objeto)`. Todos menos el último deben ser **transformadores** (tienen `fit` y
  `transform`); el último puede ser un modelo.
- `modelo.fit(X, y)`: cada paso hace `fit_transform` y le pasa el resultado al siguiente; el último hace `fit`.
- `modelo.predict(X)`: cada paso hace **solo `transform`** con lo aprendido, y el último `predict`.
- Acceder a un paso: `modelo.named_steps["red"]`.
- Cambiar parámetros de un paso: `paso__parametro` (doble guion bajo), p. ej. `red__alpha`. Así lo usa [[grid-search]].

## Por qué importa
1. **Evita la [[fuga-de-informacion]]:** dentro de [[validacion-cruzada]], el escalador se ajusta solo con los pliegues de
   entrenamiento en cada ronda. Hacerlo a mano es fácil de olvidar.
2. **Reproducible:** todo el proceso vive en un objeto; se guarda, se comparte y se aplica a datos nuevos igual.
3. **Se puede optimizar entero:** `GridSearchCV` puede probar a la vez hiperparámetros del preprocesamiento y del modelo.

## Ejemplo
Práctica 2: X crudo (9 columnas, con texto y NaN) → [[column-transformer]] → 49 columnas numéricas → [[mlp|MLPClassifier]].

## Errores comunes
- Preprocesar todo X **antes** del pipeline y después hacer validación cruzada: la fuga vuelve a aparecer.
- Escribir `red_alpha` (un guion bajo) en lugar de `red__alpha`.
- Pasos con nombres repetidos.

## Relacionado
[[column-transformer]] · [[fit-y-transform]] · [[fuga-de-informacion]] · [[validacion-cruzada]] · [[grid-search]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — todo el preprocesamiento + la red en un solo objeto.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — `Pipeline` con `ColumnTransformer(StandardScaler)` + `LogisticRegression` en Adult Census Income.
