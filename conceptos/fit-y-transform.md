---
titulo: fit y transform
aliases: [fit, transform, fit_transform, Ajustar y transformar]
tags: [herramientas, scikit-learn, preprocesamiento]
categoria: herramientas
practicas: [practica1, practica2]
---

# fit y transform (patrón de scikit-learn)

## En una frase
`fit` **aprende** los parámetros a partir de los datos; `transform` **aplica** esos parámetros; `fit_transform` hace ambos.

## Intuición
`fit` es medir la tela; `transform` es cortarla con esas medidas. Las medidas se toman **una vez** (con entrenamiento) y se usan
para cortar todas las telas (entrenamiento, prueba y datos futuros).

## Qué aprende cada herramienta en `fit`
| Herramienta | Aprende en `fit` | Aplica en `transform` |
|---|---|---|
| `SimpleImputer` | El valor de relleno (media, moda o constante) | Reemplaza los NaN |
| `OneHotEncoder` | La lista de categorías de cada columna | Crea las columnas 0/1 |
| `StandardScaler` | Media y desviación de cada columna | $z = (x - \mu)/\sigma$ |

## Regla de oro
```python
escalador.fit_transform(X_train)   # aprende y aplica en entrenamiento
escalador.transform(X_test)        # SOLO aplica en prueba
```
Nunca `fit` con prueba → [[fuga-de-informacion]].

## Relacionado
[[fuga-de-informacion]] · [[train-test-split]] · [[estandarizacion-z-score]] · [[one-hot-encoding]] · [[valores-faltantes]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — lo que hace el pipeline por dentro en `fit` y `predict`.
