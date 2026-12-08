---
titulo: XGBoost (Gradient Boosted Trees)
aliases: [XGBoost, Gradient Boosting, Boosting, XGBClassifier, GBDT, Árboles potenciados por gradiente]
tags: [fundamentos, modelos, arboles, ensambles, boosting]
categoria: fundamentos
practicas: [practica7]
---

# XGBoost (Gradient Boosted Trees)

## En una frase
Ensamble de [[arbol-de-decision|árboles de decisión]] entrenados **en secuencia**, donde cada árbol nuevo corrige los errores que dejó la suma de los árboles anteriores usando [[descenso-del-gradiente]] sobre la [[funcion-de-perdida]].

## Intuición
Mientras [[random-forest]] entrena 300 árboles independientes en paralelo y promedia sus votos, **gradient boosting** funciona como un equipo de relevos: el primer árbol hace una predicción aproximada, el segundo se especializa en los casos donde el primero falló, el tercero corrige lo que aún queda mal, y así sucesivamente con pasos pequeños (`learning_rate`) para no pasarse de largo.

## Cómo funciona
En cada ronda $t = 1, \dots, T$:
1. La predicción acumulada hasta la ronda anterior es $\hat{y}_i^{(t-1)} = \sum_{k=1}^{t-1} \eta \, f_k(x_i)$ (en clasificación binaria, en **log-odds** antes de la sigmoide).
2. Se calculan la primera y segunda derivada (gradiente $g_i$ y hessiano $h_i$) de la pérdida para cada ejemplo $i$: dicen en qué dirección y con qué fuerza hay que corregir cada caso.
3. Se entrena un árbol pequeño $f_t$ (p. ej. `max_depth=5`) para predecir esas correcciones, penalizando árboles con muchas hojas o pesos muy grandes ([[regularizacion-l2]] y L1 integradas).
4. Se suma el árbol escalado por la tasa de aprendizaje $\eta$ (`learning_rate`, p. ej. 0.05).

### Hiperparámetros clave
- `n_estimators` + `early_stopping_rounds`: poner un techo alto (p. ej. 2 000 árboles) y frenar automáticamente cuando la pérdida en validación deja de mejorar ([[early-stopping]]).
- `learning_rate` ($\eta$): más bajo generaliza mejor pero requiere más árboles.
- `max_depth`: controla el grado de interacciones (3–6 suele bastar).
- `subsample` y `colsample_bytree` (p. ej. 0.8): usan solo una fracción de filas y columnas por árbol, añadiendo regularización y velocidad.

En datos tabulares suele superar a redes neuronales y a Random Forest, pero es una caja negra que necesita explicadores como [[shap]] (`TreeExplainer`, exacto y rápido para XGBoost) o [[lime]].

## Ejemplo
Práctica 7 (Adult Census Income, Parte D): `XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8)` con *early stopping* de 50 rondas sobre el 15 % de validación. Se compara con regresión logística, árbol de profundidad 4 y Random Forest; luego se explica con [[shap]] y [[lime]], y se entrena un segundo **XGBoost “ciego”** sin las columnas `sexo` ni `raza` para auditar [[sesgo-y-equidad]].

## Errores comunes
- Entrenar demasiados árboles sin [[early-stopping]] ni `eval_set`: a diferencia de Random Forest, en boosting agregar más árboles **sí sobreajusta**.
- Usar el conjunto de **prueba** como `eval_set` para el *early stopping* ([[fuga-de-informacion]]): siempre se usa un [[conjunto-de-validacion]].
- Poner `learning_rate` muy alto (0.3–1.0) con árboles profundos: memoriza ruido en pocas rondas.

## Relacionado
[[arbol-de-decision]] · [[random-forest]] · [[descenso-del-gradiente]] · [[early-stopping]] · [[shap]] · [[explicabilidad]] · [[sobreajuste]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — modelo tabular principal en Adult, explicado con SHAP/LIME y auditado con versión “ciega”.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — entrenamiento de `XGBClassifier` y `modelo_ciego` con *early stopping* en la Parte D.
