---
titulo: LIME (Local Interpretable Model-agnostic Explanations)
aliases: [LIME, LimeTextExplainer, LimeTabularExplainer, Modelo sustituto local, Surrogate model]
tags: [fundamentos, explicabilidad, xai]
categoria: fundamentos
practicas: [practica7]
---

# LIME (Local Interpretable Model-agnostic Explanations)

## En una frase
Método de [[explicabilidad]] **local y agnóstico al modelo** que explica una predicción concreta entrenando un modelo lineal sencillo sobre muchas versiones ligeramente perturbadas de ese mismo ejemplo.

## Intuición
Aunque la superficie de la Tierra sea curva, un mapa plano funciona muy bien para tu barrio. Aunque una red neuronal o un [[xgboost|XGBoost]] sea muy complejo en todo el espacio, en la **vecindad** de una sola frase o una sola persona se puede aproximar con una recta: “si quito esta palabra o cambio este atributo, ¿cuánto baja la probabilidad?”.

## Cómo funciona
Para explicar la predicción $f(x)$ de cualquier caja negra $f$ sobre un ejemplo $x$:
1. **Generar perturbaciones:** crear $N$ muestras sintéticas $z_1, \dots, z_N$ alrededor de $x$:
   - En **texto:** apagar palabras al azar de la frase.
   - En **tablas:** muestrear columnas alrededor de los valores del conjunto de entrenamiento.
   - En **imágenes:** apagar “superpíxeles” (regiones homogéneas).
2. **Consultar a la caja negra:** obtener las probabilidades $f(z_k)$ para todas las perturbaciones.
3. **Ponderar por cercanía:** asignar un peso $\pi_x(z_k)$ mayor a las perturbaciones más parecidas a $x$ (mediante un núcleo exponencial sobre la distancia).
4. **Ajustar un sustituto interpretable:** entrenar una regresión lineal regularizada (Ridge/Lasso) ponderada por $\pi_x$ sobre las representaciones binarias o simplificadas $z'$. Sus **coeficientes** son la explicación local: positivos empujan a favor de la clase, negativos en contra.

## Ejemplo
Práctica 7 usa LIME en dos dominios distintos sin tocar los pesos internos de los modelos:
- **Texto (PubMed 20k RCT):** `LimeTextExplainer` con `bow=False` perturba frases quitando palabras y consulta a **BERT mini**, sirviendo de contraste frente a la atención y [[attention-rollout]] en la prueba de borrado (quitando las 3 palabras principales).
- **Tabular (Adult):** `LimeTabularExplainer` genera 1 000 vecinos por persona para explicar a **XGBoost** y se compara su fidelidad contra [[shap]] (TreeSHAP) borrando los 3 atributos más importantes.

## Errores comunes
- **Inestabilidad por muestreo:** al basarse en perturbaciones aleatorias, dos ejecuciones con pocas muestras (`num_samples` bajo) o sin semilla fija pueden dar explicaciones distintas para el mismo caso.
- Perturbaciones **fuera de distribución**: en datos tabulares, muestrear columnas de forma independiente genera personas imposibles (p. ej. edad 19 con 20 años de educación) donde la caja negra responde de forma errática.
- En texto, dejar `bow=True` cuando importa la posición: si una palabra aparece dos veces en la frase, LIME las apaga siempre juntas.

## Relacionado
[[explicabilidad]] · [[shap]] · [[attention-rollout]] · [[regularizacion-l2]] · [[xgboost]] · [[transformer]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — explicaciones locales en texto (BERT en PubMed) y tabular (XGBoost en Adult), evaluadas con la prueba de borrado.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — uso de `LimeTextExplainer` y `LimeTabularExplainer` en las Partes C y D.
