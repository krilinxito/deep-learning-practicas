---
titulo: Series de tiempo y ventanas
aliases: [Serie de tiempo, Time series, Ventana deslizante, Sliding window, Horizonte, Persistencia, Forecasting, Pronóstico, Remuestreo, resample]
tags: [preprocesamiento, secuencias]
categoria: preprocesamiento
practicas: [practica5, practica7]
---

# Series de tiempo y ventanas

## En una frase
Datos medidos en orden temporal; para predecir con una red se cortan en **ventanas** (los últimos *N* pasos → el valor
*H* pasos después) y se dividen **en orden cronológico**.

## Intuición
Para pronosticar la temperatura de esta tarde miras cómo evolucionó en los últimos días. Cada ejemplo de entrenamiento es
“lo que pasó en 48 h” con su respuesta “lo que pasó 6 h después”; moviendo esa ventana una hora se obtiene el siguiente
ejemplo.

## Cómo funciona
1. **Regularizar el tiempo:** quitar fechas duplicadas, remuestrear a una frecuencia fija (`df.resample("1h").mean()`) e
   interpolar los huecos → [[valores-faltantes]].
2. **Variables de calendario:** hora del día y día del año como seno/coseno → [[codificacion-ciclica]].
3. **División cronológica:** entrenamiento = el pasado, validación = después, prueba = lo más reciente. **Nunca barajar
   antes de dividir**: sería entrenar con el futuro → [[fuga-de-informacion]].
4. **Normalizar** con media y desviación de entrenamiento → [[estandarizacion-z-score]].
5. **Ventanas:** `X[i] = datos[i : i+N]`, `y[i] = datos[i+N+H−1, objetivo]`. Forma final `(ejemplos, N, variables)`.
6. **Línea base de persistencia:** “el futuro = el último valor”. Si el modelo no la mejora, no sirve.

## Ejemplo
Práctica 5 (Weather Jena): 420 551 filas cada 10 min → 70 129 horas (88 interpoladas); 19 variables; ventanas de 48 h
para predecir la temperatura a 6 h. Entrenamiento 2009–ago 2014 (49 037 ventanas), validación hasta oct 2015, prueba hasta
2017. Persistencia: RMSE 3.99 °C; GRU: **1.61 °C**.

## Errores comunes
- Barajar y usar `train_test_split` al azar: ventanas casi idénticas (desplazadas 1 h) quedan en entrenamiento y prueba.
- Normalizar con estadísticas de toda la serie.
- Crear ventanas que crucen el límite entre entrenamiento y prueba.
- No comparar con la persistencia y celebrar un RMSE que en realidad es malo.

## Relacionado
[[red-neuronal-recurrente]] · [[codificacion-ciclica]] · [[metricas-de-regresion]] · [[valores-faltantes]] ·
[[fuga-de-informacion]] · [[regresion]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — Weather Jena: remuestreo horario, ventanas de 48 h, horizonte 6 h.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — clasificación de latidos de ECG (140 muestras por latido).
