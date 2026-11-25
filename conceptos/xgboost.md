---
titulo: XGBoost (gradient boosting)
aliases: [XGBoost, XGBClassifier, Gradient boosting, Boosting, Árboles potenciados]
tags: [fundamentos, modelos, herramientas]
categoria: fundamentos
practicas: [practica7]
---

# XGBoost (gradient boosting)

## En una frase
Una suma de muchos árboles chicos entrenados **uno detrás de otro**, donde cada árbol nuevo corrige los errores que
dejaron los anteriores. Suele ser el mejor modelo para datos tabulares.

## Intuición
[[random-forest|Random Forest]] entrena árboles independientes y los promedia. *Boosting* es un trabajo en equipo
secuencial: el primer árbol da una respuesta gruesa, el segundo aprende “cuánto se equivocó el primero”, el tercero
corrige lo que quedó, y así. Es [[descenso-del-gradiente]] pero en el espacio de funciones: cada árbol es un paso.

## Cómo funciona
- Predicción en *log-odds*: $F(x) = \sum_{t=1}^{T} \eta \, f_t(x)$, con $\eta$ la **tasa de aprendizaje** (0.05).
- Cada árbol $f_t$ se ajusta al gradiente (y la curvatura) de la pérdida logística respecto de la predicción actual.
- Regularización: profundidad máxima (5), `subsample` y `colsample_bytree` (cada árbol ve 80 % de filas y columnas),
  penalización L2 de las hojas.
- **Early stopping**: con un conjunto de validación, se deja de agregar árboles cuando la pérdida no mejora en 50
  rondas (`early_stopping_rounds`) y se queda con la mejor ronda.

Es una caja negra (cientos de árboles): se explica con [[shap]] (`TreeExplainer`, exacto y rápido).

## Ejemplo
Práctica 7 (Adult): hasta 2 000 árboles de profundidad 5, tasa 0.05; el *early stopping* se quedó con 429. Mejor
modelo tabular: accuracy 0.874, F1 macro 0.815, ROC-AUC 0.928 (Random Forest 0.916, regresión logística 0.905).

## Errores comunes
- Tasa alta + muchos árboles sin early stopping: sobreajuste.
- En XGBoost 2+/3, `early_stopping_rounds` y `eval_metric` van en el **constructor**, no en `fit`.

## Relacionado
[[random-forest]] · [[arbol-de-decision]] · [[shap]] · [[early-stopping]] · [[descenso-del-gradiente]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — modelo principal de Adult, explicado con SHAP y LIME y auditado por sexo.
