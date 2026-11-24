---
titulo: Validación cruzada (cross-validation)
aliases: [Cross-validation, K-Fold, StratifiedKFold, cross_val_score, Pliegues, Folds]
tags: [fundamentos, evaluacion]
categoria: fundamentos
practicas: [practica2, practica3, practica4, practica5]
---

# Validación cruzada (cross-validation)

## En una frase
Evaluar un modelo **varias veces** con distintas particiones de los datos y reportar la **media y la desviación** de los
resultados.

## Intuición
Un solo examen puede salir bien o mal por suerte (justo preguntaron lo que estudiaste). Cinco exámenes distintos dan una
idea mucho más justa de cuánto sabes, y además dicen qué tan **constante** eres.

## Cómo funciona (K-Fold, K = 5)
```
Ronda 1: [VAL][ent][ent][ent][ent]
Ronda 2: [ent][VAL][ent][ent][ent]
...
Ronda 5: [ent][ent][ent][ent][VAL]
```
1. Se parte el conjunto de entrenamiento en K pliegues.
2. En cada ronda se entrena con K−1 pliegues y se evalúa en el restante.
3. Resultado: K puntajes → media (rendimiento esperado) y desviación (estabilidad).

**Estratificada** (`StratifiedKFold`): cada pliegue conserva la proporción de clases. Imprescindible con
[[desbalance-de-clases]].

```python
validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
puntajes = cross_val_score(modelo, X_train, y_train, cv=validacion, scoring="f1")
```

## Ejemplo
Práctica 2: el modelo base da F1 por pliegue `[0.75, 0.70, 0.588, 0.727, 0.727]` → **0.699 ± 0.057**. Con un solo
train/test había salido 0.50: la partición de prueba (13 legendarios) era poco representativa.

## Errores comunes
- Preprocesar todo antes de la validación cruzada → [[fuga-de-informacion]]. Solución: meter todo en un [[pipeline]].
- Usarla con el conjunto de **prueba** incluido: la prueba se reserva para el final.
- Mirar solo la media: dos modelos con 0.75 y 0.74 pero desviación 0.05 son, en la práctica, un empate.

## Relacionado
[[train-test-split]] · [[grid-search]] · [[pipeline]] · [[metricas-de-clasificacion]] · [[sobreajuste]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — `cross_val_score` con 5 pliegues estratificados.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — se descarta a favor de un [[conjunto-de-validacion]] grande (10 000 imágenes).
- [[practica4/GUIA_DUMMIES|Práctica 4]] — no se usa: hold-out por el costo de entrenar CNN en CPU.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — `StratifiedGroupKFold` usado para hacer una división por paciente estratificada.
