---
titulo: Métricas de regresión (RMSE, MAE, MSE)
aliases: [RMSE, MAE, MSE, Error cuadrático medio, Error absoluto medio, Raíz del error cuadrático medio, mean_squared_error]
tags: [fundamentos, evaluacion]
categoria: fundamentos
practicas: [practica5]
---

# Métricas de regresión

## En una frase
Miden cuánto se equivoca, en promedio, un modelo que predice **números**: el MAE promedia los errores absolutos y el RMSE
castiga más los errores grandes.

## Intuición
Si un día te equivocas 1 °C y otro 5 °C, el MAE dice “3 °C de error típico”; el RMSE dice ≈ 3.6 °C porque el error de 5
pesa más (se eleva al cuadrado). Si los errores grandes son graves (heladas no previstas), conviene mirar el RMSE.

## Cómo funciona
$$\text{MAE} = \frac{1}{n}\sum |y_i - \hat y_i| \qquad \text{MSE} = \frac{1}{n}\sum (y_i - \hat y_i)^2 \qquad \text{RMSE} = \sqrt{\text{MSE}}$$

- RMSE y MAE están en las **mismas unidades** que el objetivo (°C) → fáciles de interpretar. Siempre RMSE ≥ MAE.
- El MSE se usa como [[funcion-de-perdida|pérdida]] (derivable y suave); al final se reporta el RMSE.
- Si se entrenó con el objetivo **normalizado**, hay que **desnormalizar** las predicciones antes de calcular el error en
  unidades reales: `pred * desviación + media`.
- Siempre comparar con una referencia simple (persistencia, media) → [[series-de-tiempo]].

## Ejemplo
Práctica 5 (Jena, temperatura a 6 h): persistencia RMSE 3.99 / MAE 2.99 °C; GRU PyTorch RMSE **1.61** / MAE **1.23** °C.
El modelo, entrenado con MSE, **suaviza los extremos**: ante la duda conviene predecir valores intermedios.

## Errores comunes
- Reportar el RMSE en escala normalizada (0.2 “suena” bien pero no dice nada).
- Comparar RMSE entre problemas con unidades o escalas distintas.

## Relacionado
[[regresion]] · [[funcion-de-perdida]] · [[series-de-tiempo]] · [[metricas-de-clasificacion]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — RMSE y MAE en °C para la predicción de temperatura.
